package installer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/store"
)

// InstalledView is one installed engine with its lifecycle status, as
// surfaced by List (ARCHITECTURE.md §6: active / last-known-good / pinned /
// revoked).
type InstalledView struct {
	// Install is the immutable install record.
	Install store.EngineInstall
	// Active is true when this digest is the family's active pointer.
	Active bool
	// LastKnownGood is true when this digest is the family's
	// last-known-good pointer.
	LastKnownGood bool
	// Pinned is true when this digest is the family's pinned digest.
	Pinned bool
	// Revoked is true when an archive, companion or executable is in the
	// persisted known revocations (ARCHITECTURE.md §6 step 3: revoked
	// digests are filtered everywhere, including pinned installs).
	Revoked bool
}

// List returns a deterministic (name, variant, version, digest sorted)
// view of all installed engines with their active / last-known-good /
// pinned / revoked status.
func (in *Installer) List(ctx context.Context) ([]InstalledView, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("installer: read engineInventory: %w", err)
	}
	var revokedSet index.Revocations
	if len(doc.Installs) > 0 {
		revokedSet, err = in.Index.Revocations(ctx)
		if err != nil {
			return nil, fmt.Errorf("installer: revocation check: %w", err)
		}
	}
	views := make([]InstalledView, 0, len(doc.Installs))
	for digest, install := range doc.Installs {
		// Keep damaged installs visible for inspection and removal. Only
		// an actual revocation gets the REVOKED label.
		revoked := errors.Is(CheckInstalledInputs(ctx, install, revokedSet), ErrArtifactRevoked)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		view := InstalledView{Install: install, Revoked: revoked}
		if ptr, ok := doc.Pointers[install.Name+"/"+install.Variant]; ok {
			view.Active = ptr.ActiveDigest == digest
			view.LastKnownGood = ptr.LastKnownGoodDigest == digest
			view.Pinned = ptr.PinnedDigest == digest
		}
		views = append(views, view)
	}
	sort.Slice(views, func(i, j int) bool {
		a, b := views[i].Install, views[j].Install
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		if a.Variant != b.Variant {
			return a.Variant < b.Variant
		}
		if a.Version != b.Version {
			return a.Version < b.Version
		}
		return a.Digest < b.Digest
	})
	return views, nil
}

// Deactivate clears the active pointer for the <name>/<variant> family so
// new workloads no longer select it. Existing running processes keep their
// leases until stopped. Idempotent when the family is already inactive.
func (in *Installer) Deactivate(ctx context.Context, name, variant string) error {
	name = strings.TrimSpace(name)
	variant = strings.TrimSpace(variant)
	if name == "" || variant == "" {
		return fmt.Errorf("installer: deactivate requires both name and variant")
	}
	return in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		key := name + "/" + variant
		ptr, ok := doc.Pointers[key]
		if !ok || ptr.ActiveDigest == "" {
			return nil // already inactive: idempotent no-op
		}
		ptr.ActiveDigest = ""
		if ptr.ActiveDigest == "" && ptr.LastKnownGoodDigest == "" && ptr.PinnedDigest == "" {
			delete(doc.Pointers, key)
		} else {
			doc.Pointers[key] = ptr
		}
		return nil
	})
}

// RemoveResult reports what Remove deleted.
type RemoveResult struct {
	Digest           string
	Name             string
	Variant          string
	Version          string
	RemovedDir       string
	LeasesReconciled int
}

// Remove deletes one installed engine package by exact 64-hex digest or
// unique digest prefix (>= 8 hex chars). Stale leases are reconciled first.
// Live process leases ALWAYS block removal (even with force=true). Without
// force, active and pinned digests are refused with an actionable error; with
// force=true, matching pointer references are cleared. The engineInventory.json
// update is committed atomically BEFORE any directory is deleted on disk.
func (in *Installer) Remove(ctx context.Context, digestQuery string, force bool) (RemoveResult, error) {
	digestQuery = strings.TrimSpace(digestQuery)
	if digestQuery == "" {
		return RemoveResult{}, fmt.Errorf("installer: remove requires an engine digest")
	}
	var result RemoveResult
	var removed store.EngineInstall
	err := in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		removedLeases, err := store.ReconcileStaleLeases(doc)
		if err != nil {
			return err
		}
		result.LeasesReconciled = len(removedLeases)

		digest, install, err := resolveInstalledDigest(doc, digestQuery)
		if err != nil {
			return err
		}
		for _, lease := range doc.Leases {
			if lease.EngineDigest == digest {
				return fmt.Errorf("engine %s is held by a running process lease (pid %d); stop it first", shortDigest(digest), lease.PID)
			}
		}
		if !force {
			for key, ptr := range doc.Pointers {
				if ptr.ActiveDigest == digest {
					return fmt.Errorf("engine %s is active for %s (deactivate first or pass --force)", shortDigest(digest), key)
				}
				if ptr.PinnedDigest == digest {
					return fmt.Errorf("engine %s is pinned for %s (unpin first or pass --force)", shortDigest(digest), key)
				}
			}
		}
		for key, ptr := range doc.Pointers {
			changed := false
			if ptr.ActiveDigest == digest {
				ptr.ActiveDigest = ""
				changed = true
			}
			if ptr.LastKnownGoodDigest == digest {
				ptr.LastKnownGoodDigest = ""
				changed = true
			}
			if ptr.PinnedDigest == digest {
				ptr.PinnedDigest = ""
				changed = true
			}
			if changed {
				if ptr.ActiveDigest == "" && ptr.LastKnownGoodDigest == "" && ptr.PinnedDigest == "" {
					delete(doc.Pointers, key)
				} else {
					doc.Pointers[key] = ptr
				}
			}
		}
		removed = install
		delete(doc.Installs, digest)
		result.Digest = digest
		result.Name = install.Name
		result.Variant = install.Variant
		result.Version = install.Version
		result.RemovedDir = install.InstallDir
		return nil
	})
	if err != nil {
		return RemoveResult{}, fmt.Errorf("installer: remove %s: %w", digestQuery, err)
	}
	if result.RemovedDir != "" {
		enginesDir := in.Paths.EnginesDir()
		if clean, werr := withinRoot(enginesDir, result.RemovedDir); werr == nil {
			if rerr := os.RemoveAll(clean); rerr != nil {
				return result, fmt.Errorf("installer: remove install dir %s: %w", clean, rerr)
			}
			pruneEmptyParents(enginesDir, filepath.Dir(clean))
		}
	}
	return result, in.reconcileRemovedVariant(ctx, removed)
}

// resolveInstalledDigest resolves an exact digest or unique >=8-char hex
// prefix against doc.Installs.
func resolveInstalledDigest(doc *store.EngineInventoryDoc, query string) (string, store.EngineInstall, error) {
	if install, ok := doc.Installs[query]; ok {
		return query, install, nil
	}
	if len(query) >= 8 {
		var matches []string
		for d := range doc.Installs {
			if strings.HasPrefix(d, query) {
				matches = append(matches, d)
			}
		}
		sort.Strings(matches)
		if len(matches) == 1 {
			d := matches[0]
			return d, doc.Installs[d], nil
		}
		if len(matches) > 1 {
			return "", store.EngineInstall{}, fmt.Errorf("digest prefix %q is ambiguous (%d matching installs)", query, len(matches))
		}
	}
	return "", store.EngineInstall{}, fmt.Errorf("%w: %s", ErrNotInstalled, query)
}

func shortDigest(d string) string {
	if len(d) > 12 {
		return d[:12]
	}
	return d
}

// Promote makes an installed, non-revoked, on-disk-verified digest the
// active engine of its family, shifting the previous active digest to
// last-known-good (ARCHITECTURE.md §6: promote after validated startup;
// retain the last-known-good for rollback). A pin on a different digest
// blocks promotion unless the family is repinned first.
func (in *Installer) Promote(ctx context.Context, digest string) error {
	install, err := in.verifiedInstall(ctx, digest)
	if err != nil {
		return err
	}
	digest = install.Digest
	err = in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		key := install.Name + "/" + install.Variant
		ptr := doc.Pointers[key]
		if ptr.PinnedDigest != "" && ptr.PinnedDigest != digest {
			return fmt.Errorf("%w: %s is pinned to %s", ErrPinnedConflict, key, ptr.PinnedDigest)
		}
		if ptr.ActiveDigest != "" && ptr.ActiveDigest != digest {
			ptr.LastKnownGoodDigest = ptr.ActiveDigest
		}
		ptr.ActiveDigest = digest
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		doc.Pointers[key] = ptr
		return nil
	})
	if err != nil {
		return fmt.Errorf("installer: promote %s: %w", digest, err)
	}
	return nil
}

// Pin marks digest as the pinned digest of its family: it blocks unforced
// activation of other digests and protects the install from Prune
// (ARCHITECTURE.md §6). Pinning a missing or revoked digest is refused.
func (in *Installer) Pin(ctx context.Context, name, variant, digest string) error {
	install, err := in.verifiedInstall(ctx, digest)
	if err != nil {
		return err
	}
	if install.Name != name || install.Variant != variant {
		return fmt.Errorf("installer: install %s belongs to %s/%s, not %s/%s", digest, install.Name, install.Variant, name, variant)
	}
	return in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		key := name + "/" + variant
		ptr := doc.Pointers[key]
		ptr.PinnedDigest = digest
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		doc.Pointers[key] = ptr
		return nil
	})
}

// Unpin clears the pinned digest of a family.
func (in *Installer) Unpin(ctx context.Context, name, variant string) error {
	return in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		key := name + "/" + variant
		ptr, ok := doc.Pointers[key]
		if !ok {
			return nil // nothing pinned: idempotent no-op
		}
		ptr.PinnedDigest = ""
		doc.Pointers[key] = ptr
		return nil
	})
}

// Rollback restores the family's last-known-good digest as active,
// swapping active ↔ last-known-good (ARCHITECTURE.md §6: retain the
// last-known-good installation for rollback). It refuses when the LKG
// digest is missing, no longer installed, revoked, or its on-disk
// executable no longer hashes to the recorded digest.
func (in *Installer) Rollback(ctx context.Context, name, variant string) (string, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return "", fmt.Errorf("installer: read engineInventory: %w", err)
	}
	key := name + "/" + variant
	ptr, ok := doc.Pointers[key]
	if !ok || ptr.LastKnownGoodDigest == "" {
		return "", fmt.Errorf("installer: %s has no last-known-good digest to roll back to", key)
	}
	lkg := ptr.LastKnownGoodDigest
	if _, err := in.verifiedInstall(ctx, lkg); err != nil {
		return "", fmt.Errorf("installer: rollback %s: %w", key, err)
	}
	newActive := ptr.ActiveDigest
	if err := in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		p := doc.Pointers[key]
		if p.LastKnownGoodDigest != lkg {
			return fmt.Errorf("installer: rollback %s: last-known-good changed concurrently", key)
		}
		p.ActiveDigest, p.LastKnownGoodDigest = lkg, newActive
		doc.Pointers[key] = p
		return nil
	}); err != nil {
		return "", fmt.Errorf("installer: rollback %s: %w", key, err)
	}
	return lkg, nil
}

// PruneResult reports what Prune removed.
type PruneResult struct {
	// Removed are the digests of the installs removed (unreferenced:
	// not active, not last-known-good, not pinned, not held by a live
	// lease — ARCHITECTURE.md §6).
	Removed []string
	// RemovedDirs are the install directories deleted from disk.
	RemovedDirs []string
	// LeasesReconciled counts stale leases pruned before pruning.
	LeasesReconciled int
}

// Prune removes installs that no pointer, pin or live process lease
// references (ARCHITECTURE.md §6: "Pruning respects active,
// last-known-good, pinned and running digests"). Stale leases are
// reconciled first (PID + process start identity). The engineInventory.json
// update is committed atomically BEFORE any directory is deleted, so an
// interrupted prune can never leave a dangling record pointing at removed
// files nor a removed record pointing at live files.
func (in *Installer) Prune(ctx context.Context) (PruneResult, error) {
	var result PruneResult
	err := in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		removedLeases, err := store.ReconcileStaleLeases(doc)
		if err != nil {
			return err
		}
		result.LeasesReconciled = len(removedLeases)
		// Protected = referenced by any lease or any pointer.
		protected := map[string]bool{}
		for _, lease := range doc.Leases {
			protected[lease.EngineDigest] = true
		}
		for _, ptr := range doc.Pointers {
			protected[ptr.ActiveDigest] = true
			protected[ptr.LastKnownGoodDigest] = true
			protected[ptr.PinnedDigest] = true
		}
		for digest, install := range doc.Installs {
			if protected[digest] || digest == "" {
				continue
			}
			delete(doc.Installs, digest)
			result.Removed = append(result.Removed, digest)
			result.RemovedDirs = append(result.RemovedDirs, install.InstallDir)
		}
		sort.Strings(result.Removed)
		return nil
	})
	if err != nil {
		return PruneResult{}, fmt.Errorf("installer: prune engineInventory: %w", err)
	}
	// Delete install directories only AFTER the inventory commit, and
	// prune empty parent directories up to engines/ (never beyond).
	enginesDir := in.Paths.EnginesDir()
	for _, dir := range result.RemovedDirs {
		clean, err := withinRoot(enginesDir, dir)
		if err != nil {
			continue // never delete outside engines/
		}
		if err := os.RemoveAll(clean); err != nil {
			return result, fmt.Errorf("installer: remove install dir %s: %w", clean, err)
		}
		pruneEmptyParents(enginesDir, filepath.Dir(clean))
	}
	sort.Strings(result.RemovedDirs)
	return result, nil
}

// ResolveExecutable returns the spawn-ready adapters.EngineRef for an
// installed engine digest. It enforces the full trust gate (ARCHITECTURE.md
// §6 steps 3–4): the archive AND executable digests must not be revoked
// (INCLUDING pinned installs), the executable must exist on disk and hash
// to the recorded executable_sha256.
func (in *Installer) ResolveExecutable(ctx context.Context, digest string) (adapters.EngineRef, error) {
	install, err := in.verifiedInstall(ctx, digest)
	if err != nil {
		return adapters.EngineRef{}, err
	}
	// The executable path comes from the install record's relative path
	// (validated + containment-checked by verifiedInstall →
	// verifyInstalledExecutable); upstream release archives may nest the
	// binary in a subdirectory of the install dir.
	rel, relErr := install.RelativeExecutablePath()
	if relErr != nil {
		return adapters.EngineRef{}, relErr
	}
	return adapters.EngineRef{
		Digest:           install.Digest,
		ExecutableSHA256: install.ExecutableSHA256,
		ExecutablePath:   filepath.Join(install.InstallDir, rel),
		Name:             install.Name,
		Variant:          install.Variant,
		Version:          install.Version,
		Adapter:          install.Adapter,
		AdapterVersion:   install.AdapterVersion,
		Backend:          install.Backend,
		Linkage:          install.Linkage,
		Origin:           install.Origin,
		// Features / SupportedArchitectures stay nil: engineInventory.json
		// does not carry them (UNKNOWN, not empty — adapters/workload.go).
	}, nil
}

// CheckLaunchRevocations rechecks the current registry immediately before
// spawn. A router can hold a resolved workload across registry refreshes.
// An external binary is operator-managed, and in-memory supervisors have
// no persistent trust state.
func CheckLaunchRevocations(ctx context.Context, stores *store.Manager, engine adapters.EngineRef) error {
	if stores == nil || engine.Origin == adapters.OriginExternal {
		return nil
	}
	install := store.EngineInstall{
		Digest:           engine.Digest,
		ExecutableSHA256: engine.ExecutableSHA256,
		Origin:           engine.Origin,
		Linkage:          engine.Linkage,
	}
	revoked, err := (&index.Client{Stores: stores}).Revocations(ctx)
	if err != nil {
		return fmt.Errorf("installer: revocation check: %w", err)
	}
	// Bootstrap dependencies and the package root are not in EngineRef.
	if engine.Linkage == store.LinkageManagedPython || (len(revoked.Digests) > 0 &&
		(engine.Origin == store.OriginPrebuiltUpstream || engine.Linkage == store.LinkagePrebuiltUpstream)) {
		doc, err := stores.EngineInventory().Read(ctx)
		if err != nil {
			return fmt.Errorf("installer: read engineInventory before launch: %w", err)
		}
		current, ok := doc.Installs[engine.Digest]
		if !ok {
			return fmt.Errorf("%w: %s", ErrNotInstalled, engine.Digest)
		}
		if current.ExecutableSHA256 != engine.ExecutableSHA256 || current.Origin != engine.Origin || current.Linkage != engine.Linkage {
			return fmt.Errorf("installer: cached engine identity changed for %s", engine.Digest)
		}
		install = current
	}
	return CheckInstalledInputs(ctx, install, revoked)
}

// verifiedInstall loads the install record for digest, verifies it and
// its inputs are not revoked and that its on-disk executable still hashes to
// the recorded executable_sha256. It is the shared gate for Promote, Pin,
// Rollback and ResolveExecutable.
func (in *Installer) verifiedInstall(ctx context.Context, digest string) (store.EngineInstall, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: read engineInventory: %w", err)
	}
	_, install, err := resolveInstalledDigest(doc, digest)
	if err != nil {
		return store.EngineInstall{}, err
	}
	if err := in.verifyExisting(ctx, install); err != nil {
		return store.EngineInstall{}, err
	}
	return install, nil
}

// Repeated installs can reuse a package whose original companions differ
// from the current listing. Verify the package on disk before reactivation.
func (in *Installer) verifyExisting(ctx context.Context, install store.EngineInstall) error {
	revoked, err := in.Index.Revocations(ctx)
	if err != nil {
		return fmt.Errorf("installer: revocation check: %w", err)
	}
	if err := CheckInstalledInputs(ctx, install, revoked); err != nil {
		return err
	}
	return verifyInstalledExecutable(install)
}

// withinRoot reports (cleaned) whether p lies within root, refusing any
// path that escapes root or passes through a symlink resolving outside
// (the 1A safe-path contract, config.EnsureWithinRoot).
func withinRoot(root, p string) (string, error) {
	return config.EnsureWithinRoot(root, p)
}

// pruneEmptyParents removes dir and its empty ancestors up to (but never
// including) stop, so pruned installs leave no stray empty directories.
func pruneEmptyParents(stop, dir string) {
	for {
		if dir == stop || len(dir) <= len(stop) {
			return
		}
		entries, err := os.ReadDir(dir)
		if err != nil || len(entries) > 0 {
			return
		}
		if err := os.Remove(dir); err != nil {
			return
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return
		}
		dir = parent
	}
}
