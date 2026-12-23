package modelstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

// modelLockPollInterval is how often a contended model lock re-checks the
// context while waiting for the OS flock.
const modelLockPollInterval = 5 * time.Millisecond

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
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sum := sha256.Sum256([]byte(key))
	name := "model-" + hex.EncodeToString(sum[:]) + ".lock"
	if err := os.MkdirAll(locksDir, 0o755); err != nil {
		return nil, fmt.Errorf("modelstore: create locks dir: %w", err)
	}
	path := filepath.Join(locksDir, name)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("modelstore: open model lock %s: %w", path, err)
	}
	for {
		if err := ctx.Err(); err != nil {
			_ = f.Close()
			return nil, err
		}
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return &ModelLock{path: path, file: f}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return nil, fmt.Errorf("modelstore: flock %s: %w", path, err)
		}
		// Contended: wait briefly and re-check cancellation.
		select {
		case <-ctx.Done():
			_ = f.Close()
			return nil, fmt.Errorf("modelstore: acquire model lock %s: %w", path, ctx.Err())
		case <-time.After(modelLockPollInterval):
		}
	}
}

// Path returns the lock file path.
func (l *ModelLock) Path() string { return l.path }

// Unlock releases the flock and closes the lock file. It is safe to call
// multiple times; later calls are no-ops.
func (l *ModelLock) Unlock() {
	if l == nil || l.file == nil {
		return
	}
	_ = syscall.Flock(int(l.file.Fd()), syscall.LOCK_UN)
	_ = l.file.Close()
	l.file = nil
}
