package bench

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/store"
)

// lockRetryInterval is how often a blocking flock acquisition re-checks
// the context while waiting for the OS lock (mirrors internal/store).
const lockRetryInterval = 5 * time.Millisecond

// Store persists regenerable benchmark records under the XDG cache
// directory: <CacheDir>/benchmarks/records.json, guarded by
// <CacheDir>/benchmarks/records.lock.
//
// Benchmark records are disposable local measurement data, so they live
// under the cache base (honoring XDG_CACHE_HOME via config.Paths.
// CacheHome) and NEVER under ~/.local/state/llm-manager/, which stays
// strictly limited to the five frozen JSON state files
// (ARCHITECTURE.md §3). Deleting the cache must never harm models,
// engines or trust history — benchmark records are regenerable by
// re-running `llmmgr bench`.
//
// Writes are read-modify-write under an exclusive flock: a sibling temp
// file, fsync, atomic rename and directory fsync (the same durability
// contract as the state stores, via store.WriteJSONAtomic). Readers take
// the shared lock. Unknown schema versions fail loudly.
type Store struct {
	dir string
}

// NewStore builds the benchmark store for the app's XDG layout:
// <CacheHome>/benchmarks.
func NewStore(paths config.Paths) *Store {
	return &Store{dir: filepath.Join(paths.CacheHome(), "benchmarks")}
}

// NewStoreAt builds a benchmark store rooted at an explicit directory
// (tests and future --root overrides).
func NewStoreAt(dir string) *Store {
	return &Store{dir: filepath.Clean(dir)}
}

// Dir is the benchmark records directory.
func (s *Store) Dir() string { return s.dir }

// RecordsPath is <dir>/records.json.
func (s *Store) RecordsPath() string { return filepath.Join(s.dir, "records.json") }

// lockPath is <dir>/records.lock.
func (s *Store) lockPath() string { return filepath.Join(s.dir, "records.lock") }

// Document is the persisted benchmark record document.
type Document struct {
	// Schema is the document schema version (1).
	Schema int `json:"schema"`
	// Records are the persisted records, in append order.
	Records []Record `json:"records"`
}

// QueryFilter narrows Store.List by comparability-key fields. Empty
// fields match everything.
type QueryFilter struct {
	// ModelSetDigest matches BenchmarkKey.ModelSetDigest.
	ModelSetDigest string
	// HardwareFingerprint matches BenchmarkKey.HardwareFingerprint.
	HardwareFingerprint string
	// ProfileFingerprint matches BenchmarkKey.ProfileFingerprint.
	ProfileFingerprint string
	// EngineDigest matches BenchmarkKey.EngineDigest.
	EngineDigest string
	// Method matches BenchmarkKey.Method ("server-api" or "llama-bench").
	Method string
}

// matches reports whether rec satisfies every non-empty filter field.
func (q QueryFilter) matches(rec Record) bool {
	if q.ModelSetDigest != "" && rec.Key.ModelSetDigest != q.ModelSetDigest {
		return false
	}
	if q.HardwareFingerprint != "" && rec.Key.HardwareFingerprint != q.HardwareFingerprint {
		return false
	}
	if q.ProfileFingerprint != "" && rec.Key.ProfileFingerprint != q.ProfileFingerprint {
		return false
	}
	if q.EngineDigest != "" && rec.Key.EngineDigest != q.EngineDigest {
		return false
	}
	if q.Method != "" && rec.Key.Method != q.Method {
		return false
	}
	return true
}

// Save appends one record to records.json under the exclusive lock. The
// record must carry SchemaVersion; the write is atomic (sibling temp
// file → fsync → rename → directory fsync).
func (s *Store) Save(ctx context.Context, rec Record) error {
	if rec.Schema != SchemaVersion {
		return fmt.Errorf("bench: record schema %d is unsupported (expected %d)", rec.Schema, SchemaVersion)
	}
	if rec.KeyHash == "" {
		return errors.New("bench: record has an empty key hash")
	}
	if err := rec.Key.validate(); err != nil {
		return err
	}
	if err := os.MkdirAll(s.dir, 0o755); err != nil {
		return fmt.Errorf("bench: create benchmark dir %s: %w", s.dir, err)
	}
	f, err := acquireLockFile(ctx, s.lockPath(), true)
	if err != nil {
		return err
	}
	defer releaseLockFile(f)

	doc, err := s.readDoc()
	if err != nil {
		return err
	}
	doc.Records = append(doc.Records, rec)
	if err := store.WriteJSONAtomic(s.RecordsPath(), doc); err != nil {
		return fmt.Errorf("bench: write %s: %w", s.RecordsPath(), err)
	}
	return nil
}

// List returns the persisted records matching filter, newest first
// (MeasuredAt descending; ties broken by key hash for determinism). An
// empty store yields an empty slice, never an error.
func (s *Store) List(ctx context.Context, filter QueryFilter) ([]Record, error) {
	// A store that was never written has no document: nothing to lock
	// or read.
	if _, err := os.Stat(s.RecordsPath()); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []Record{}, nil
		}
		return nil, fmt.Errorf("bench: stat %s: %w", s.RecordsPath(), err)
	}
	f, err := acquireLockFile(ctx, s.lockPath(), false)
	if err != nil {
		return nil, err
	}
	defer releaseLockFile(f)

	doc, err := s.readDoc()
	if err != nil {
		return nil, err
	}
	out := make([]Record, 0, len(doc.Records))
	for _, rec := range doc.Records {
		if filter.matches(rec) {
			out = append(out, rec)
		}
	}
	sort.SliceStable(out, func(i, j int) bool {
		ti, _ := parseMeasuredAt(out[i].MeasuredAt)
		tj, _ := parseMeasuredAt(out[j].MeasuredAt)
		if !ti.Equal(tj) {
			return ti.After(tj)
		}
		return out[i].KeyHash < out[j].KeyHash
	})
	return out, nil
}

// LatestMatching returns the newest record for the given model set digest,
// hardware fingerprint and profile fingerprint (the 2D optimizer seam:
// local preference ranking compares only matching workloads on matching
// hosts). found is false when no record matches.
func (s *Store) LatestMatching(ctx context.Context, modelDigest, hardwareFingerprint, profileFingerprint string) (rec Record, found bool, err error) {
	records, err := s.List(ctx, QueryFilter{
		ModelSetDigest:      modelDigest,
		HardwareFingerprint: hardwareFingerprint,
		ProfileFingerprint:  profileFingerprint,
	})
	if err != nil {
		return Record{}, false, err
	}
	if len(records) == 0 {
		return Record{}, false, nil
	}
	return records[0], true, nil
}

// readDoc reads and schema-validates records.json. A missing file yields
// the empty schema-versioned document; an unknown schema version fails
// loudly rather than guessing (ARCHITECTURE.md §3). Callers hold the lock.
func (s *Store) readDoc() (Document, error) {
	data, err := os.ReadFile(s.RecordsPath())
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return Document{Schema: SchemaVersion}, nil
		}
		return Document{}, fmt.Errorf("bench: read %s: %w", s.RecordsPath(), err)
	}
	var doc Document
	if err := json.Unmarshal(data, &doc); err != nil {
		return Document{}, fmt.Errorf("bench: parse %s: %w", s.RecordsPath(), err)
	}
	if doc.Schema != SchemaVersion {
		return Document{}, fmt.Errorf("bench: unknown benchmark record schema %d in %s (expected %d)", doc.Schema, s.RecordsPath(), SchemaVersion)
	}
	return doc, nil
}

// acquireLockFile flocks path (creating it and its directory), honoring
// context cancellation while contended.
func acquireLockFile(ctx context.Context, path string, exclusive bool) (*os.File, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("bench: create lock dir: %w", err)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("bench: open lock %s: %w", path, err)
	}
	how := syscall.LOCK_SH
	if exclusive {
		how = syscall.LOCK_EX
	}
	for {
		err := syscall.Flock(int(f.Fd()), how|syscall.LOCK_NB)
		if err == nil {
			return f, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return nil, fmt.Errorf("bench: flock %s: %w", path, err)
		}
		select {
		case <-ctx.Done():
			_ = f.Close()
			return nil, fmt.Errorf("bench: acquire lock %s: %w", path, ctx.Err())
		case <-time.After(lockRetryInterval):
		}
	}
}

// releaseLockFile unlocks and closes one lock file handle.
func releaseLockFile(f *os.File) {
	if f == nil {
		return
	}
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	_ = f.Close()
}

// parseMeasuredAt parses an RFC 3339 MeasuredAt timestamp; ok reports
// whether parsing succeeded.
func parseMeasuredAt(s string) (t time.Time, ok bool) {
	t, err := time.Parse(time.RFC3339, strings.TrimSpace(s))
	if err != nil {
		return time.Time{}, false
	}
	return t, true
}