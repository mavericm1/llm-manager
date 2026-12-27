package modelstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"syscall"

	"github.com/mavericm1/llm-manager/internal/store"
)

// ModelLock is a per-model flock under
// <state>/locks/model-<sha256(org/repo@rev)>.lock. It serializes mutations
// (Pull and Remove) of the same "<org>/<repo>@<rev>" model, including sets
// that share member files (ARCHITECTURE.md §3 pull step 1: "Acquire a
// per-model flock keyed by repository and resolved revision ... Serialize
// mutations of shared members, including rm").
//
// The lock honors context cancellation while contended and MUST be released
// on every exit path (Unlock is idempotent).
type ModelLock struct {
	path string
	file *os.File
}

// ModelLockKey returns the canonical lock key for a model identity.
func ModelLockKey(org, repo, rev string) string {
	return org + "/" + repo + "@" + rev
}

// LockModel serializes cleanup of interrupted downloads with Pull and Remove.
// The caller must release the returned lock with Unlock.
func (m *Manager) LockModel(ctx context.Context, org, repo, rev string) (*ModelLock, error) {
	return acquireModelLock(ctx, m.paths.LocksDir(), ModelLockKey(org, repo, rev))
}

// Different repositories can publish the same inventory key. Always lock
// the revision first, then this digest, then the short store transaction.
// Neither lock is held while choosing a different revision.
func (m *Manager) lockPublication(ctx context.Context, digest string) (*ModelLock, error) {
	return acquireModelLock(ctx, m.paths.LocksDir(), "publish:"+digest)
}

// A link import can refer to a file in any other revision. Serialize only
// its final target check and publication with duplicate cleanup. Acquire
// after revision and digest locks and before a store transaction.
func (m *Manager) lockSymlinkTargets(ctx context.Context) (*ModelLock, error) {
	return acquireModelLock(ctx, m.paths.LocksDir(), "symlink-targets")
}

// lockSetOwner returns a snapshot read while holding the published model's
// lock, or the proposed revision lock if the digest is new. Recheck after
// every wait: removal can change which revision owns the digest.
func (m *Manager) lockSetOwner(ctx context.Context, digest, proposed string) (*store.ModelInventoryDoc, func(), error) {
	key := proposed
	for {
		model, err := acquireModelLock(ctx, m.paths.LocksDir(), key)
		if err != nil {
			return nil, nil, err
		}
		publication, err := m.lockPublication(ctx, digest)
		if err != nil {
			model.Unlock()
			return nil, nil, err
		}
		release := func() {
			publication.Unlock()
			model.Unlock()
		}
		doc, err := m.stores.ModelInventory().Read(ctx)
		if err != nil {
			release()
			return nil, nil, err
		}
		want := proposed
		if existing, ok := doc.Sets[digest]; ok {
			want = ModelLockKey(existing.Org, existing.Repo, existing.Revision)
		}
		if key == want {
			return doc, release, nil
		}
		release()
		key = want
	}
}

// acquireModelLock acquires the exclusive per-model flock for key. The lock
// file is <locksDir>/model-<sha256(key)>.lock; the key is hashed so any
// safe or long identity maps to a fixed-size, filename-safe lock name.
func acquireModelLock(ctx context.Context, locksDir, key string) (*ModelLock, error) {
	path := modelLockPath(locksDir, key)
	f, err := store.AcquireFileLock(ctx, path, true)
	if err != nil {
		return nil, err
	}
	return &ModelLock{path: path, file: f}, nil
}

func modelLockPath(locksDir, key string) string {
	sum := sha256.Sum256([]byte(key))
	return filepath.Join(locksDir, "model-"+hex.EncodeToString(sum[:])+".lock")
}

// tryModelLock never waits while a verification batch holds other targets.
// On any failure the caller publishes the batch and retries through the
// regular context-aware lock path, which also handles missing directories.
func tryModelLock(locksDir, key string) *ModelLock {
	path := modelLockPath(locksDir, key)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0644)
	if err != nil {
		return nil
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil
	}
	return &ModelLock{path: path, file: f}
}

// Path returns the lock file path.
func (l *ModelLock) Path() string { return l.path }

// Unlock releases the flock and closes the lock file. It is safe to call
// multiple times; later calls are no-ops.
func (l *ModelLock) Unlock() {
	if l == nil || l.file == nil {
		return
	}
	store.ReleaseFileLock(l.file)
	l.file = nil
}
