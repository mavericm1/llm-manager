package installer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"syscall"
	"time"
)

// lockRetryInterval is how often a blocking flock acquisition re-checks
// the context while waiting (mirrors the 1A store locking protocol).
const lockRetryInterval = 5 * time.Millisecond

// acquireInstallLock takes the per-engine installation flock
// <LocksDir>/engine-install-<sha256(name/variant)>.lock, serializing
// installs of the same engine family. It is context-aware (non-blocking
// LOCK_NB polling with context checks) and returns the release function.
//
// This lock is DELIBERATELY separate from the engineInventory.json store
// lock: downloads and extraction run under it, while engineInventory.json
// is only ever touched by short store transactions — file locks are never
// held across network I/O (ARCHITECTURE.md §3).
func acquireInstallLock(ctx context.Context, locksDir, name, variant string) (func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(locksDir, 0o755); err != nil {
		return nil, fmt.Errorf("installer: create locks dir: %w", err)
	}
	sum := sha256.Sum256([]byte(name + "/" + variant))
	path := fmt.Sprintf("%s/engine-install-%x.lock", locksDir, sum)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("installer: open install lock %s: %w", path, err)
	}
	var timer *time.Timer
	defer func() {
		if timer != nil {
			timer.Stop()
		}
	}()
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return func() {
				_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
				_ = f.Close()
			}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return nil, fmt.Errorf("installer: flock %s: %w", path, err)
		}
		// Lock contended: wait briefly and re-check cancellation.
		if timer == nil {
			timer = time.NewTimer(lockRetryInterval)
		} else {
			timer.Reset(lockRetryInterval)
		}
		select {
		case <-ctx.Done():
			_ = f.Close()
			return nil, fmt.Errorf("installer: acquire install lock %s: %w", path, ctx.Err())
		case <-timer.C:
		}
	}
}

// hashFileSHA256 SHA-256 hashes the entire file at path and returns the
// lowercase hex digest.
func hashFileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	bufp := extractCopyBufPool.Get().(*[]byte)
	_, err = io.CopyBuffer(h, readerOnly{f}, *bufp)
	extractCopyBufPool.Put(bufp)
	if err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// isHex64 reports whether s is a 64-character lowercase hex SHA-256.
func isHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, c := range s {
		isDigit := c >= '0' && c <= '9'
		isLowerHex := c >= 'a' && c <= 'f'
		if !isDigit && !isLowerHex {
			return false
		}
	}
	return true
}
