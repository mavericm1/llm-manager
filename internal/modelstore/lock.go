package modelstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"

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

// acquireModelLock acquires the exclusive per-model flock for key. The lock
// file is <locksDir>/model-<sha256(key)>.lock; the key is hashed so any
// safe or long identity maps to a fixed-size, filename-safe lock name.
func acquireModelLock(ctx context.Context, locksDir, key string) (*ModelLock, error) {
	sum := sha256.Sum256([]byte(key))
	path := filepath.Join(locksDir, "model-"+hex.EncodeToString(sum[:])+".lock")
	f, err := store.AcquireFileLock(ctx, path, true)
	if err != nil {
		return nil, err
	}
	return &ModelLock{path: path, file: f}, nil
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
