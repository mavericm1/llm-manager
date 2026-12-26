package modelstore

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"unicode"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

// RemoveResult reports what a removal did.
type RemoveResult struct {
	// Set is the removed model set.
	Set store.ModelSet
	// RemovedFiles lists the managed files (or managed symlinks) unlinked
	// from disk. An import-symlink member contributes ONLY its managed
	// symlink — the external target is never deleted.
	RemovedFiles []string
	// KeptSharedFiles lists member files that remain on disk because other
	// published sets still reference the same relative path (e.g. an mmproj
	// projector shared by another quant set).
	KeptSharedFiles []string
	// PrunedDirs lists empty parent directories pruned up to (but never
	// including) the models directory.
	PrunedDirs []string
}

// managedMemberPath validates the parent before any unlink. The final
// component may itself be a managed import link pointing outside the store.
func managedMemberPath(base, rel string) (string, error) {
	if !fs.ValidPath(rel) || rel == "." || strings.ContainsAny(rel, "\\\x00") || strings.IndexFunc(rel, unicode.IsControl) >= 0 {
		return "", fmt.Errorf("%w: invalid member path %q", config.ErrPathEscape, rel)
	}
	dir, err := managedDirectory(base, filepath.Dir(rel))
	if err != nil {
		return "", err
	}
	// Local GGUF imports preserve spaces in their original basename.
	return filepath.Join(dir, filepath.Base(rel)), nil
}

// otherMemberRefs counts only other sets in the same managed directory.
// It works both before and after the selected set leaves the inventory.
func otherMemberRefs(doc *store.ModelInventoryDoc, set store.ModelSet) map[string]int {
	siblings := store.NewModelInventoryDoc()
	for digest, other := range doc.Sets {
		if digest != set.SetDigest && filepath.Clean(other.BaseDir) == filepath.Clean(set.BaseDir) {
			siblings.Sets[digest] = other
		}
	}
	return siblings.SharedMemberRefCounts()
}

// RemovalPreview is advisory. Remove always rechecks leases and shared
// references under its own locks before applying any changes.
type RemovalPreview struct {
	SetDigest    string        `json:"set_digest"`
	Aliases      []string      `json:"aliases,omitempty"`
	Active       bool          `json:"active"`
	ManagedBytes int64         `json:"managed_bytes"`
	Files        []RemovalFile `json:"files"`
}

type RemovalFile struct {
	RelativePath string `json:"relative_path"`
	Action       string `json:"action"`
}

// inspectRemovalMember validates even shared members, without following the
// final link. A missing member is allowed so a damaged set can be forgotten.
func inspectRemovalMember(base, origin string, mem store.FileMember) (os.FileInfo, error) {
	path, err := managedMemberPath(base, mem.RelativePath)
	if err != nil {
		return nil, err
	}
	fi, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	linkOnly := origin == store.OriginImportSymlink && mem.SymlinkTarget != ""
	if !linkOnly && !fi.Mode().IsRegular() && fi.Mode()&os.ModeSymlink == 0 {
		return nil, fmt.Errorf("%q is not a regular file or symlink", mem.RelativePath)
	}
	return fi, nil
}

// PreviewRemoval computes logical file sizes, excluding external targets,
// shared members and missing files. Stale leases are filtered in memory only.
func (m *Manager) PreviewRemoval(ctx context.Context, query string) (RemovalPreview, error) {
	doc, err := m.stores.ModelInventory().Read(ctx)
	if err != nil {
		return RemovalPreview{}, err
	}
	set, err := LookupInDoc(*doc, query)
	if err != nil {
		return RemovalPreview{}, err
	}
	base, err := m.baseDirFor(set)
	if err != nil {
		return RemovalPreview{}, err
	}
	engines, err := m.stores.EngineInventory().Read(ctx)
	if err != nil {
		return RemovalPreview{}, err
	}
	if _, err := store.ReconcileStaleLeases(engines); err != nil {
		return RemovalPreview{}, err
	}
	plan := RemovalPreview{SetDigest: set.SetDigest, Aliases: set.Aliases}
	for _, lease := range engines.Leases {
		if lease.ModelSetDigest == set.SetDigest {
			plan.Active = true
			break
		}
	}
	refs := otherMemberRefs(doc, set)
	seen := make(map[string]bool)
	for _, mem := range set.Members {
		if err := ctx.Err(); err != nil {
			return RemovalPreview{}, err
		}
		fi, err := inspectRemovalMember(base, set.Origin, mem)
		if err != nil {
			return RemovalPreview{}, fmt.Errorf("preview removal: %w", err)
		}
		// Legacy sets can record one file under more than one role.
		if seen[mem.RelativePath] {
			continue
		}
		seen[mem.RelativePath] = true
		file := RemovalFile{RelativePath: mem.RelativePath}
		switch {
		case fi == nil && m.hasDefaultLink(set, mem):
			file.Action = "keep_default_link"
		case fi == nil:
			file.Action = "missing"
		case refs[mem.RelativePath] > 0:
			file.Action = "keep_shared"
		case fi.Mode()&os.ModeSymlink != 0:
			file.Action = "unlink"
		case set.Origin == store.OriginImportSymlink && mem.SymlinkTarget != "":
			file.Action = "keep_non_link"
		default:
			file.Action = "remove"
			plan.ManagedBytes += fi.Size()
		}
		plan.Files = append(plan.Files, file)
	}
	return plan, nil
}

// Remove deletes a model set lease-safely and shared-member-safely
// (ARCHITECTURE.md §3: "removing one quant cannot remove a projector still
// referenced by another. Reject removal of active sets"):
//
//  1. Look up the target set (see Lookup).
//  2. Acquire the per-model flock for "<org>/<repo>@<rev>" — serialized
//     against Pull of the same model — released on every exit path.
//  3. Reconcile stale leases in engineInventory.json (PID + process start
//     identity) and refuse with ErrModelSetActive when the set is still
//     leased, without touching state or disk.
//  4. Atomically update modelInventory.json in a short transaction: re-verify
//     the set exists, remove it, and compute the remaining
//     SharedMemberRefCounts in the same base directory.
//  5. Unlink each member ONLY when its remaining refcount is 0 (managed
//     files) — or unlink only the managed symlink for import-symlink members,
//     NEVER their targets. Shared files stay on disk.
//  6. Best-effort prune empty parent directories up to the models directory.
func (m *Manager) Remove(ctx context.Context, query string) (RemoveResult, error) {
	// 1. Look up the target set.
	set, err := m.Lookup(ctx, query)
	if err != nil {
		return RemoveResult{}, err
	}

	// 2. Per-model flock; released on EVERY exit path.
	lock, err := acquireModelLock(ctx, m.paths.LocksDir(), ModelLockKey(set.Org, set.Repo, set.Revision))
	if err != nil {
		return RemoveResult{}, fmt.Errorf("modelstore: remove %q: %w", query, err)
	}
	defer lock.Unlock()
	publication, err := m.lockPublication(ctx, set.SetDigest)
	if err != nil {
		return RemoveResult{}, fmt.Errorf("modelstore: remove %q: %w", query, err)
	}
	defer publication.Unlock()

	// Validate every path before changing either inventory. Missing files
	// are allowed so a damaged installation can still be forgotten.
	absBase, err := m.baseDirFor(set)
	if err != nil {
		return RemoveResult{}, err
	}
	for _, mem := range set.Members {
		if _, err := inspectRemovalMember(absBase, set.Origin, mem); err != nil {
			return RemoveResult{}, fmt.Errorf("modelstore: remove %q: %w", query, err)
		}
	}

	// 3. Reconcile stale leases (PID + process start identity), then refuse
	//    active sets without touching state or disk.
	if rerr := m.reconcileStaleLeases(ctx); rerr != nil {
		return RemoveResult{}, fmt.Errorf("modelstore: remove %q: %w", query, rerr)
	}
	// 4. Short atomic inventory transaction: re-verify, remove, and compute
	//    the remaining shared-member refcounts in the same base directory.
	var removedSet store.ModelSet
	var refCounts map[string]int
	if uerr := m.stores.UpdateModelForRemoval(ctx, set.SetDigest, func(doc *store.ModelInventoryDoc, active bool) error {
		if active {
			return fmt.Errorf("%w: set %s (%s/%s@%s) is leased by a live process", ErrModelSetActive, set.SetDigest, set.Org, set.Repo, set.Revision)
		}
		current, ok := doc.Sets[set.SetDigest]
		if !ok || current.BaseDir != set.BaseDir {
			return fmt.Errorf("%w: %s", ErrModelNotFound, set.SetDigest)
		}
		removedSet = current
		delete(doc.Sets, set.SetDigest)
		refCounts = otherMemberRefs(doc, current)
		return nil
	}); uerr != nil {
		return RemoveResult{}, fmt.Errorf("modelstore: remove %q: %w", query, uerr)
	}

	// 5. Delete managed files whose remaining refcount is 0; keep shared
	//    files. Import-symlink members: unlink ONLY the managed symlink.
	result := RemoveResult{Set: removedSet}
	pruneRoots := []string{absBase}
	seen := make(map[string]bool, len(removedSet.Members))
	for _, mem := range removedSet.Members {
		if seen[mem.RelativePath] {
			continue
		}
		seen[mem.RelativePath] = true
		path := filepath.Join(absBase, mem.RelativePath)
		if refCounts[mem.RelativePath] > 0 {
			// Still referenced by another published set: keep the file if present.
			if _, lerr := os.Lstat(path); lerr == nil {
				result.KeptSharedFiles = append(result.KeptSharedFiles, path)
			}
			continue
		}
		if removedSet.Origin == store.OriginImportSymlink && mem.SymlinkTarget != "" {
			// Never delete the external target — only the managed link.
			if fi, lerr := os.Lstat(path); lerr == nil && fi.Mode()&os.ModeSymlink != 0 {
				if rerr := os.Remove(path); rerr != nil && !errors.Is(rerr, fs.ErrNotExist) {
					return result, fmt.Errorf("modelstore: remove %q: unlink managed symlink %s: %w", query, path, rerr)
				}
				result.RemovedFiles = append(result.RemovedFiles, path)
				pruneRoots = append(pruneRoots, filepath.Dir(path))
			}
			continue
		}
		rerr := os.Remove(path)
		if rerr != nil && !errors.Is(rerr, fs.ErrNotExist) {
			return result, fmt.Errorf("modelstore: remove %q: delete %s: %w", query, path, rerr)
		}
		if rerr == nil {
			result.RemovedFiles = append(result.RemovedFiles, path)
			pruneRoots = append(pruneRoots, filepath.Dir(path))
		}
	}

	// 6. Best-effort prune of empty parent directories up to the models
	//    directory (never beyond it).
	result.PrunedDirs = m.pruneEmptyDirs(pruneRoots)
	return result, nil
}

// reconcileStaleLeases prunes engineInventory leases whose process is gone
// or whose PID has been recycled (start-time mismatch), persisting the
// result only when something actually changed.
func (m *Manager) reconcileStaleLeases(ctx context.Context) error {
	doc, err := m.stores.EngineInventory().Read(ctx)
	if err != nil {
		return err
	}
	removed, rerr := store.ReconcileStaleLeases(doc)
	if rerr != nil {
		return rerr
	}
	if len(removed) == 0 {
		return nil
	}
	// Persist the reconciliation under the engineInventory lock. The
	// transaction re-runs reconciliation on the freshly read document so a
	// concurrent lease change cannot be clobbered.
	return m.stores.EngineInventory().Update(ctx, func(d *store.EngineInventoryDoc) error {
		_, uerr := store.ReconcileStaleLeases(d)
		return uerr
	})
}

// pruneEmptyDirs removes empty directories bottom-up from the given roots,
// stopping at (but never removing) the models directory. It is best-effort:
// a non-empty or missing directory is simply skipped. Candidates from all
// roots are collected and removed deepest-first, so a shallow root that is
// still non-empty never blocks a deeper root from completing the chain.
func (m *Manager) pruneEmptyDirs(roots []string) []string {
	modelsDir := filepath.Clean(m.paths.ModelsDir())
	candidates := make(map[string]bool)
	for _, start := range roots {
		dir := filepath.Clean(start)
		for dir != modelsDir && strings.HasPrefix(dir, modelsDir+string(os.PathSeparator)) {
			candidates[dir] = true
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	dirs := make([]string, 0, len(candidates))
	for d := range candidates {
		dirs = append(dirs, d)
	}
	// Deepest first: removing the deepest empty directories can unblock
	// their parents.
	sort.Slice(dirs, func(i, j int) bool {
		return strings.Count(dirs[i], string(os.PathSeparator)) > strings.Count(dirs[j], string(os.PathSeparator))
	})
	var pruned []string
	for _, dir := range dirs {
		// A replaced parent must never be unlinked as a file or symlink.
		if err := syscall.Rmdir(dir); err == nil {
			pruned = append(pruned, dir)
		}
	}
	return pruned
}
