package modelstore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/fileidentity"
	"github.com/mavericm1/llm-manager/internal/store"
)

// knownPullDigest permits early reuse only when every file is identified
// by trusted metadata. Explicit companions still need their own download.
func knownPullDigest(plan aliases.MemberPlan) string {
	members := make([]store.FileMember, 0, len(plan.Members))
	for _, mem := range plan.Members {
		if mem.Role == aliases.RoleCompanion || mem.ExpectedSize <= 0 || !isSHA256Hex(mem.ExpectedSHA256) {
			return ""
		}
		members = append(members, store.FileMember{
			Role: mem.Role, RelativePath: mem.RelativePath, Size: mem.ExpectedSize, SHA256: mem.ExpectedSHA256,
		})
	}
	// Incomplete or invalid plans must go through normal validation.
	digest, _ := store.ComputeSetDigest(members)
	return digest
}

// The inventory key identifies content, independent of the repository.
// Check a known duplicate before downloading. A concurrent import or a
// plain Git blob can also reveal a duplicate only after the transfer.
func (m *Manager) pullPlanned(ctx context.Context, input string, plan aliases.MemberPlan, dests []string, emit func(PullProgress), label string) (store.ModelSet, error) {
	baseDir := filepath.Join("models", plan.Org, plan.Repo, plan.ResolvedCommit)
	var candidate store.ModelSet
	if digest := knownPullDigest(plan); digest != "" {
		doc, err := m.stores.ModelInventory().Read(ctx)
		if err != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: read inventory: %w", input, err)
		}
		candidate = doc.Sets[digest]
	}
	for attempts := 0; ; attempts++ {
		if candidate.SetDigest != "" && candidate.BaseDir != baseDir {
			// Never wait for another revision while holding the requested
			// revision lock. Re-read under the actual owner's lock.
			emit(PullProgress{Phase: PullPhaseChecking, MembersTotal: len(plan.Members)})
			set, found, err := m.reusePullOwner(ctx, candidate)
			if err != nil {
				return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %w", input, err)
			}
			if found {
				emit(PullProgress{Phase: PullPhaseComplete, MembersDone: len(plan.Members), MembersTotal: len(plan.Members)})
				return set, nil
			}
			// A concurrent removal won the race. Retry a late collision
			// once, without looping over downloads during repeated churn.
			if attempts >= 2 {
				return store.ModelSet{}, fmt.Errorf("%w: owner of %s repeatedly removed during pull", ErrModelNotFound, candidate.SetDigest)
			}
		}
		set, err := m.pullRevision(ctx, input, plan, dests, emit, label)
		if err != nil || set.SetDigest == "" || set.BaseDir == baseDir {
			return set, err
		}
		candidate = set
	}
}

func (m *Manager) reusePullOwner(ctx context.Context, candidate store.ModelSet) (store.ModelSet, bool, error) {
	key := ModelLockKey(candidate.Org, candidate.Repo, candidate.Revision)
	doc, release, err := m.lockSetOwner(ctx, candidate.SetDigest, key)
	if err != nil {
		return store.ModelSet{}, false, err
	}
	defer release()
	owner, ok := doc.Sets[candidate.SetDigest]
	if !ok {
		return store.ModelSet{}, false, nil
	}
	if err := m.checkPublishedFiles(ctx, owner); err != nil {
		return store.ModelSet{}, false, fmt.Errorf("existing set %s (%s) needs attention: %w", owner.SetDigest, owner.Source, err)
	}
	return owner, true, nil
}

// checkPullFiles revalidates the files used to construct the set digest.
// An unavailable identity cannot establish that the file is still verified.
func (m *Manager) checkPullFiles(ctx context.Context, set store.ModelSet, states map[string]pullMemberState) error {
	base, err := m.baseDirFor(set)
	if err != nil {
		return err
	}
	for _, mem := range set.Members {
		if err := ctx.Err(); err != nil {
			return err
		}
		_, current, err := statManagedFile(base, mem.RelativePath)
		if err != nil {
			return fmt.Errorf("recheck %q: %w", mem.RelativePath, err)
		}
		if !fileidentity.SameRegularFile(states[mem.RelativePath].verified, current) {
			return fmt.Errorf("member %q changed or could not be identified after verification", mem.RelativePath)
		}
	}
	return nil
}

// discardDuplicate runs under the requested revision and digest locks.
// Remove only new, unreferenced model files from this transfer. Files
// already present before the pull and optional companions stay in place.
func (m *Manager) discardDuplicate(ctx context.Context, set store.ModelSet, states map[string]pullMemberState) error {
	lock, err := m.lockSymlinkTargets(ctx)
	if err != nil {
		return err
	}
	defer lock.Unlock()
	// A link import may have published while waiting for the lock. Use a
	// fresh snapshot and keep the lock until the last unlink.
	doc, err := m.stores.ModelInventory().Read(ctx)
	if err != nil {
		return err
	}
	base, err := m.baseDirFor(set)
	if err != nil {
		return err
	}
	// A sibling shard can itself be a symlink. Protect both the recorded
	// path and the file it currently names, even through another alias.
	physicalBase, err := filepath.EvalSymlinks(base)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	targets := make(map[string]bool)
	var targetFiles []os.FileInfo
	for _, other := range doc.Sets {
		if other.Origin != store.OriginImportSymlink {
			continue
		}
		for _, mem := range other.Members {
			if err := ctx.Err(); err != nil {
				return err
			}
			targets[mem.SymlinkTarget] = true
			fi, err := os.Stat(mem.SymlinkTarget)
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				// Cleanup is optional. Keep the downloads if a target
				// cannot be checked.
				return nil
			}
			targetFiles = append(targetFiles, fi)
		}
	}
	refs := otherMemberRefs(doc, set)
	var roots []string
	for _, mem := range set.Members {
		if err := ctx.Err(); err != nil {
			return err
		}
		rel := mem.RelativePath
		state := states[rel]
		if !state.downloaded || refs[rel] != 0 || targets[filepath.Join(physicalBase, rel)] {
			continue
		}
		path, fi, err := statManagedFile(base, rel)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !fileidentity.SameRegularFile(state.verified, fi) ||
			slices.ContainsFunc(targetFiles, func(target os.FileInfo) bool { return os.SameFile(target, fi) }) {
			continue
		}
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		roots = append(roots, filepath.Dir(path))
	}
	m.pruneEmptyDirs(roots)
	return nil
}
