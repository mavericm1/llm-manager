package config

// Atomic TOML persistence for config.toml and aliases.toml (workstream:
// TUI). The documents carry NO secrets (Secrets are resolved separately
// from the environment), so serializing them is always safe.
//
// The write discipline mirrors internal/profiles/store.go SaveProfiles and
// internal/store WriteJSONAtomic: marshal → sibling temp file in the same
// directory → fsync the temp file → atomic rename over the target → fsync
// the parent directory. No stray .tmp files survive any error.

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/BurntSushi/toml"
)

// SaveConfig validates cfg (Schema must equal SchemaVersion and Validate
// must pass) and atomically writes it to path as TOML. The parent directory
// is created when missing. Secrets are never part of the document.
func SaveConfig(path string, cfg *Config) error {
	if cfg == nil {
		return fmt.Errorf("config: SaveConfig: nil document")
	}
	if cfg.Schema != SchemaVersion {
		return fmt.Errorf("config: %s: unsupported config schema %d (expected %d)", path, cfg.Schema, SchemaVersion)
	}
	if err := cfg.Validate(); err != nil {
		return fmt.Errorf("config: %s: %w", path, err)
	}
	data, err := toml.Marshal(cfg)
	if err != nil {
		return fmt.Errorf("config: marshal %s: %w", path, err)
	}
	return writeTOMLAtomic("config", path, data)
}

// SaveAliases validates al (Schema must equal SchemaVersion and Validate
// must pass) and atomically writes it to path as TOML with the same
// durability discipline as SaveConfig.
func SaveAliases(path string, al *Aliases) error {
	if al == nil {
		return fmt.Errorf("config: SaveAliases: nil document")
	}
	if al.Entries == nil {
		al.Entries = map[string]AliasEntry{}
	}
	if al.Schema != SchemaVersion {
		return fmt.Errorf("config: %s: unsupported aliases schema %d (expected %d)", path, al.Schema, SchemaVersion)
	}
	if err := al.Validate(); err != nil {
		return fmt.Errorf("config: %s: %w", path, err)
	}
	data, err := toml.Marshal(al)
	if err != nil {
		return fmt.Errorf("config: marshal %s: %w", path, err)
	}
	return writeTOMLAtomic("config", path, data)
}

// WriteFileAtomic writes data to path atomically with default 0644 permissions
// (narrowed by any more restrictive existing mode on path).
func WriteFileAtomic(label, path string, data []byte) error {
	return WriteFileAtomicMode(label, path, data, 0o644)
}

// WriteFileAtomicMode writes data to path atomically: sibling temp file in the
// same directory, explicit chmod to mode (or existing & mode when path already
// exists with a more restrictive permission mode), fsync the temp file, rename
// over the target, fsync the parent directory. The temp file is removed on any
// error.
func WriteFileAtomicMode(label, path string, data []byte, mode os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("%s: create dir %s: %w", label, dir, err)
	}
	perm := mode.Perm()
	if info, err := os.Stat(path); err == nil {
		perm &= info.Mode().Perm()
	}
	tmp := fmt.Sprintf("%s.tmp.%d.%s", filepath.Base(path), os.Getpid(), randToken())
	tmpPath := filepath.Join(dir, tmp)
	f, err := os.OpenFile(tmpPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, perm)
	if err != nil {
		return fmt.Errorf("%s: create temp file: %w", label, err)
	}
	err = func() error {
		if err := f.Chmod(perm); err != nil {
			return fmt.Errorf("%s: chmod temp file: %w", label, err)
		}
		if _, err := f.Write(data); err != nil {
			return fmt.Errorf("%s: write temp file: %w", label, err)
		}
		if err := f.Sync(); err != nil {
			return fmt.Errorf("%s: fsync temp file: %w", label, err)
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
		return fmt.Errorf("%s: rename %s -> %s: %w", label, tmp, path, err)
	}
	return FsyncDir(label, dir)
}

// FsyncDir fsyncs dir so prior renames inside it are durable.
func FsyncDir(label, dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("%s: open dir %s for fsync: %w", label, dir, err)
	}
	if err := d.Sync(); err != nil {
		_ = d.Close()
		return fmt.Errorf("%s: fsync dir %s: %w", label, dir, err)
	}
	if err := d.Close(); err != nil {
		return fmt.Errorf("%s: close dir %s: %w", label, dir, err)
	}
	return nil
}

// IsLowerHex reports whether s is a non-empty lowercase hexadecimal string.
func IsLowerHex(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// IsLowerHexN reports whether s is a lowercase hexadecimal string of length n.
func IsLowerHexN(s string, n int) bool {
	return len(s) == n && IsLowerHex(s)
}

func writeTOMLAtomic(label, path string, data []byte) error {
	return WriteFileAtomic(label, path, data)
}

func randToken() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		// crypto/rand never fails on Linux; fall back to a timestamp so
		// uniqueness still holds in practice.
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}