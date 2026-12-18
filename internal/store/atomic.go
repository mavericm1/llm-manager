package store

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// MarshalCanonical encodes v as canonical store JSON: 2-space indentation,
// UTF-8, and exactly one trailing newline. Map keys are sorted by
// encoding/json, so the encoding is deterministic for identical content.
func MarshalCanonical(v any) ([]byte, error) {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("store: marshal document: %w", err)
	}
	return append(data, '\n'), nil
}

// WriteJSONAtomic atomically writes v as canonical JSON to path:
//
//  1. marshal canonical 2-space-indented JSON with a trailing newline
//  2. write a sibling temp file (<name>.json.tmp.<pid>.<rand>) in the same
//     directory
//  3. fsync the temp file, then close it
//  4. os.Rename over the target (atomic on one filesystem)
//  5. fsync the parent directory so the rename is durable
//
// The temp file is removed on any error, so no stray .tmp files survive.
func WriteJSONAtomic(path string, v any) error {
	data, err := MarshalCanonical(v)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("store: create dir %s: %w", dir, err)
	}
	tmp := fmt.Sprintf("%s.tmp.%d.%s", filepath.Base(path), os.Getpid(), randToken())
	f, err := os.OpenFile(filepath.Join(dir, tmp), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return fmt.Errorf("store: create temp file: %w", err)
	}
	tmpPath := filepath.Join(dir, tmp)
	err = func() error {
		if _, err := f.Write(data); err != nil {
			return fmt.Errorf("store: write temp file: %w", err)
		}
		if err := f.Sync(); err != nil {
			return fmt.Errorf("store: fsync temp file: %w", err)
		}
		return f.Close()
	}()
	if err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("store: rename %s -> %s: %w", tmp, path, err)
	}
	// fsync the directory so the rename itself is durable.
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("store: open dir %s for fsync: %w", dir, err)
	}
	if err := d.Sync(); err != nil {
		_ = d.Close()
		return fmt.Errorf("store: fsync dir %s: %w", dir, err)
	}
	if err := d.Close(); err != nil {
		return fmt.Errorf("store: close dir %s: %w", dir, err)
	}
	return nil
}

func randToken() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		// crypto/rand never fails on Linux; fall back to a timestamp so
		// uniqueness still holds in practice.
		return fmt.Sprintf("%d", os.Getpid())
	}
	return hex.EncodeToString(b[:])
}
