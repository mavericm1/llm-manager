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

// AcquireFileLock flocks path (creating it and its parent directory),
// honoring context cancellation while contended. Call ReleaseFileLock on the
// returned *os.File when done.
func AcquireFileLock(ctx context.Context, path string, exclusive bool) (*os.File, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("store: create lock dir: %w", err)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("store: open lock %s: %w", path, err)
	}
	how := syscall.LOCK_SH
	if exclusive {
		how = syscall.LOCK_EX
	}
	var timer *time.Timer
	defer func() {
		if timer != nil {
			timer.Stop()
		}
	}()
	for {
		err := syscall.Flock(int(f.Fd()), how|syscall.LOCK_NB)
		if err == nil {
			return f, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return nil, fmt.Errorf("store: flock %s: %w", path, err)
		}
		if timer == nil {
			timer = time.NewTimer(lockRetryInterval)
		} else {
			timer.Reset(lockRetryInterval)
		}
		select {
		case <-ctx.Done():
			_ = f.Close()
			return nil, fmt.Errorf("store: acquire lock %s: %w", path, ctx.Err())
		case <-timer.C:
		}
	}
}

// ReleaseFileLock unlocks and closes a lock file acquired via AcquireFileLock.
func ReleaseFileLock(f *os.File) {
	if f == nil {
		return
	}
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	_ = f.Close()
}

func lockStores(ctx context.Context, locksDir string, exclusive bool, ids ...StoreID) (*MultiLock, error) {
	ordered := CanonicalOrder(ids)
	if len(ordered) == 0 {
		return nil, errors.New("store: lock requires at least one store ID")
	}
	ml := &MultiLock{}
	for _, id := range ordered {
		if !id.Valid() {
			ml.Unlock()
			return nil, fmt.Errorf("store: invalid store ID %d", int(id))
		}
		path := filepath.Join(locksDir, id.LockFileName())
		f, err := AcquireFileLock(ctx, path, exclusive)
		if err != nil {
			ml.Unlock()
			return nil, err
		}
		ml.handles = append(ml.handles, lockHandle{id: id, path: path, file: f})
	}
	return ml, nil
}

func releaseHandle(h lockHandle) { ReleaseFileLock(h.file) }

// LockMany acquires exclusive flock locks for the given store IDs in canonical order.
func LockMany(ctx context.Context, locksDir string, ids ...StoreID) (*MultiLock, error) {
	return lockStores(ctx, locksDir, true, ids...)
}

// LockShared acquires shared (LOCK_SH) flock locks for the given store IDs in canonical order.
func LockShared(ctx context.Context, locksDir string, ids ...StoreID) (*MultiLock, error) {
	return lockStores(ctx, locksDir, false, ids...)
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
