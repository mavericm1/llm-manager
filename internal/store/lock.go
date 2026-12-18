package store

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

// lockRetryInterval is how often a blocking flock acquisition re-checks
// the context while waiting for the OS lock.
const lockRetryInterval = 5 * time.Millisecond

// MultiLock holds one or more per-file flock locks acquired in canonical
// order. Unlock releases them in reverse order, so lock acquisition is
// deadlock-free by construction (ARCHITECTURE.md §3).
type MultiLock struct {
	handles []lockHandle
}

type lockHandle struct {
	id   StoreID
	path string
	file *os.File
}

// acquireLock flocks a single lock file, honoring context cancellation.
func acquireLock(ctx context.Context, locksDir string, id StoreID, exclusive bool) (lockHandle, error) {
	if err := ctx.Err(); err != nil {
		return lockHandle{}, err
	}
	if err := os.MkdirAll(locksDir, 0o755); err != nil {
		return lockHandle{}, fmt.Errorf("store: create locks dir: %w", err)
	}
	path := filepath.Join(locksDir, id.LockFileName())
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return lockHandle{}, fmt.Errorf("store: open lock %s: %w", path, err)
	}
	how := syscall.LOCK_SH
	if exclusive {
		how = syscall.LOCK_EX
	}
	for {
		err := syscall.Flock(int(f.Fd()), how|syscall.LOCK_NB)
		if err == nil {
			return lockHandle{id: id, path: path, file: f}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return lockHandle{}, fmt.Errorf("store: flock %s: %w", path, err)
		}
		// Lock contended: wait briefly and re-check cancellation.
		select {
		case <-ctx.Done():
			_ = f.Close()
			return lockHandle{}, fmt.Errorf("store: acquire lock %s: %w", path, ctx.Err())
		case <-time.After(lockRetryInterval):
		}
	}
}

func releaseHandle(h lockHandle) {
	if h.file == nil {
		return
	}
	_ = syscall.Flock(int(h.file.Fd()), syscall.LOCK_UN)
	_ = h.file.Close()
}

// LockMany acquires flock locks for the given store IDs in canonical order
// (KnownRecipes → DownloadableModels → ModelInventory → EngineList →
// EngineInventory), deduplicating repeated IDs. On any failure (including
// context cancellation) every already-acquired lock is released before
// returning. Callers must Unlock via the returned *MultiLock; locks are
// never held across network I/O.
func LockMany(ctx context.Context, locksDir string, ids ...StoreID) (*MultiLock, error) {
	ordered := CanonicalOrder(ids)
	if len(ordered) == 0 {
		return nil, errors.New("store: LockMany requires at least one store ID")
	}
	ml := &MultiLock{}
	for _, id := range ordered {
		if !id.Valid() {
			ml.Unlock()
			return nil, fmt.Errorf("store: invalid store ID %d", int(id))
		}
		h, err := acquireLock(ctx, locksDir, id, true)
		if err != nil {
			ml.Unlock()
			return nil, err
		}
		ml.handles = append(ml.handles, h)
	}
	return ml, nil
}

// LockShared acquires shared (LOCK_SH) flock locks for the given store IDs
// in canonical order, for concurrent readers.
func LockShared(ctx context.Context, locksDir string, ids ...StoreID) (*MultiLock, error) {
	ordered := CanonicalOrder(ids)
	if len(ordered) == 0 {
		return nil, errors.New("store: LockShared requires at least one store ID")
	}
	ml := &MultiLock{}
	for _, id := range ordered {
		if !id.Valid() {
			ml.Unlock()
			return nil, fmt.Errorf("store: invalid store ID %d", int(id))
		}
		h, err := acquireLock(ctx, locksDir, id, false)
		if err != nil {
			ml.Unlock()
			return nil, err
		}
		ml.handles = append(ml.handles, h)
	}
	return ml, nil
}

// Unlock releases all held locks in reverse acquisition order (the exact
// inverse of canonical acquisition order). It is safe to call multiple
// times; later calls are no-ops.
func (ml *MultiLock) Unlock() {
	if ml == nil {
		return
	}
	for i := len(ml.handles) - 1; i >= 0; i-- {
		releaseHandle(ml.handles[i])
	}
	ml.handles = nil
}
