package modelstore

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/fileidentity"
	"github.com/mavericm1/llm-manager/internal/store"
)

// symlinkVerifyCacheThreshold is the size at or above which an
// import-symlink target may skip the full byte-for-byte SHA-256
// re-validation when a verified cache entry matches the exact on-disk
// identity (target, size, dev, ino, mtime_ns, ctime_ns) AND the recorded
// member digest. Smaller targets (< 16 MiB) are ALWAYS fully re-hashed on
// every validation, so fast unit tests and small fixtures remain strict
// even against same-tick writes.
const symlinkVerifyCacheThreshold = 16 << 20 // 16 MiB

// symlinkVerifyCacheSchema is the schema version of symlink-verify.json.
// A read or parse failure requires a full re-hash. A failed write leaves
// verification intact but forces a recheck on the next use. Version 1 could
// pair an earlier digest with a later target's identity, so rebuild those
// entries from the file contents.
const symlinkVerifyCacheSchema = 2

const (
	cacheMissing     = "cache missing"
	cacheWriteFailed = "cache write failed, will recheck on next use"
)

// symlinkVerifyCacheFileName is the cache file name under the XDG cache
// home (<CacheHome>/symlink-verify.json). It NEVER lives under the state
// home: the five schema-versioned JSON state files remain the only state.
const symlinkVerifyCacheFileName = "symlink-verify.json"

// symlinkVerifyEntry is one cached verification of an import-symlink
// target: the exact on-disk identity observed when the target's full
// SHA-256 was computed and matched the recorded member digest.
type symlinkVerifyEntry struct {
	Target  string `json:"target"`
	Size    int64  `json:"size"`
	Dev     uint64 `json:"dev"`
	Ino     uint64 `json:"ino"`
	MtimeNs int64  `json:"mtime_ns"`
	CtimeNs int64  `json:"ctime_ns"`
	SHA256  string `json:"sha256"`
}

// symlinkVerifyCacheDoc is the on-disk shape of <CacheHome>/symlink-verify.json.
type symlinkVerifyCacheDoc struct {
	Schema  int                           `json:"schema"`
	Entries map[string]symlinkVerifyEntry `json:"entries"`
}

// A manager may check many members and catalog entries concurrently.
// Published maps are immutable. A new inode or any other version change
// invalidates the snapshot, including writes by a detached server.
type symlinkCacheView struct {
	mu   sync.Mutex
	info os.FileInfo
	doc  symlinkVerifyCacheDoc
}

// symlinkCachePath returns the disposable verification-cache path under
// the XDG cache home (NEVER under the state home).
func (m *Manager) symlinkCachePath() string {
	return filepath.Join(m.paths.CacheHome(), symlinkVerifyCacheFileName)
}

// read returns an immutable snapshot. Any error (missing file,
// unreadable, malformed, wrong schema) yields an empty document: the cache
// is disposable and never fatal.
func (c *symlinkCacheView) read(path string) (symlinkVerifyCacheDoc, string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.info != nil {
		current, err := os.Stat(path)
		if err == nil && fileidentity.SameRegularFile(c.info, current) {
			return c.doc, ""
		}
		c.info, c.doc = nil, symlinkVerifyCacheDoc{}
	}
	doc := symlinkVerifyCacheDoc{Schema: symlinkVerifyCacheSchema, Entries: map[string]symlinkVerifyEntry{}}
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return doc, cacheMissing
	}
	if err != nil {
		return doc, "cache unreadable"
	}
	defer func() { _ = f.Close() }()
	// Bind the parsed bytes to the descriptor that supplied them. A rename
	// during the read must not attach the old contents to a new inode.
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return doc, "cache unreadable"
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return doc, "cache unreadable"
	}
	var parsed symlinkVerifyCacheDoc
	if json.Unmarshal(data, &parsed) != nil {
		return doc, "invalid cache JSON"
	}
	if parsed.Schema != symlinkVerifyCacheSchema {
		return doc, fmt.Sprintf("cache schema %d requires rebuild for schema %d", parsed.Schema, symlinkVerifyCacheSchema)
	}
	if parsed.Entries == nil {
		return doc, "invalid cache entries"
	}
	c.info, c.doc = info, parsed
	return parsed, ""
}

// saveSymlinkCache atomically writes the cache (sibling temp file in the
// same directory → fsync → rename → directory fsync).
func saveSymlinkCache(path string, doc symlinkVerifyCacheDoc) error {
	data, err := json.Marshal(doc)
	if err != nil {
		return err
	}
	return config.WriteFileAtomic("modelstore", path, data)
}

// symlinkRecheckReason returns an empty string for a verified cache hit.
func (m *Manager) symlinkRecheckReason(current symlinkVerifyEntry) string {
	doc, reason := m.verification.read(m.symlinkCachePath())
	if reason != "" {
		return reason
	}
	entry, ok := doc.Entries[current.Target]
	if !ok {
		return "uncached file"
	}
	if entry != current {
		return "file identity or recorded digest changed"
	}
	return ""
}

func (m *Manager) warnCache(reason string) {
	if m.OnCacheWarning != nil {
		m.OnCacheWarning(reason)
	}
}

// Serialize the short read-modify-write across processes, including a
// separately launched TUI. Never hold this lock while hashing file data.
func (m *Manager) updateSymlinkCache(ctx context.Context, entries ...symlinkVerifyEntry) (string, error) {
	if len(entries) == 0 {
		return "", nil
	}
	lock, err := acquireModelLock(ctx, m.paths.LocksDir(), "symlink-verify-cache")
	if err != nil {
		return "", err
	}
	defer lock.Unlock()
	path := m.symlinkCachePath()
	doc, reason := m.verification.read(path)
	doc.Entries = maps.Clone(doc.Entries)
	for _, entry := range entries {
		doc.Entries[entry.Target] = entry
	}
	return reason, saveSymlinkCache(path, doc)
}

// symlinkCacheEntryFor builds the cache entry for a validated target and
// returns it with ok=false when the size is below the caching threshold
// or the identity is unavailable.
func symlinkCacheEntryFor(target string, fi os.FileInfo, sha string) (symlinkVerifyEntry, bool) {
	if fi.Size() < symlinkVerifyCacheThreshold {
		return symlinkVerifyEntry{}, false
	}
	id, ok := fileidentity.FromInfo(fi)
	if !ok {
		return symlinkVerifyEntry{}, false
	}
	return symlinkVerifyEntry{
		Target:  target,
		Size:    fi.Size(),
		Dev:     id.Dev,
		Ino:     id.Ino,
		MtimeNs: id.MtimeNs,
		CtimeNs: id.CtimeNs,
		SHA256:  sha,
	}, true
}

// hashSymlinkTarget binds a digest to the open file that supplied the
// bytes. Reject edits and replacements during the read.
func hashSymlinkTarget(ctx context.Context, target string, progress func(int64)) (string, os.FileInfo, error) {
	f, err := os.Open(target)
	if err != nil {
		return "", nil, err
	}
	defer func() { _ = f.Close() }()
	original, err := f.Stat()
	if err != nil {
		return "", nil, err
	}
	if !original.Mode().IsRegular() {
		return "", nil, fmt.Errorf("%w: target %q is not a regular file", ErrSymlinkTargetChanged, target)
	}
	sha, size, err := hashOpenFileProgress(ctx, f, progress)
	if err != nil {
		return "", nil, err
	}
	current, err := os.Stat(target)
	if err != nil {
		return "", nil, fmt.Errorf("%w: target %q: %w", ErrSymlinkTargetChanged, target, err)
	}
	if size != original.Size() || !fileidentity.SameRegularFile(original, current) {
		return "", nil, fmt.Errorf("%w: target %q changed while hashing", ErrSymlinkTargetChanged, target)
	}
	return sha, original, nil
}

// seedSymlinkCache uses only identities captured during hashing. A change
// after publication will then produce a cache miss on the next launch.
func (m *Manager) seedSymlinkCache(ctx context.Context, stage *importStage) {
	if len(stage.targets) == 0 {
		return
	}
	// Deliver diagnostics outside the cache lock. Import can be the first
	// operation to discover an obsolete cache, before any catalog lookup.
	var entries []symlinkVerifyEntry
	for _, mem := range stage.members {
		fi := stage.targets[mem.RelativePath]
		if entry, ok := symlinkCacheEntryFor(mem.SymlinkTarget, fi, mem.SHA256); ok {
			entries = append(entries, entry)
		}
	}
	reason, err := m.updateSymlinkCache(ctx, entries...)
	if ctx.Err() != nil {
		return
	}
	if reason != "" && reason != cacheMissing {
		m.warnCache(reason)
	}
	if err != nil {
		m.warnCache(cacheWriteFailed)
	}
}

// Publish verified shards together, within a single model set. Bound the
// amount of hashing that can delay another reader of a completed target.
// A multi-GB file is published immediately, and even at the minimum
// cacheable size there are at most 16 outstanding locks.
const maxVerificationBatchBytes = 256 << 20

type verifiedTarget struct {
	entry symlinkVerifyEntry
	lock  *ModelLock
	tick  func(int64)
}

type verificationBatch struct {
	manager *Manager
	cold    bool
	pending []verifiedTarget
	bytes   int64
}

func (b *verificationBatch) lockTarget(ctx context.Context, mem store.FileMember) (*ModelLock, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir, key := b.manager.paths.LocksDir(), "verify:"+mem.SymlinkTarget
	if len(b.pending) > 0 {
		// Sets may list shared targets in opposite orders. Never block on
		// a second target while retaining locks on the first batch.
		if mem.Size <= maxVerificationBatchBytes-b.bytes {
			if lock := tryModelLock(dir, key); lock != nil {
				return lock, nil
			}
		}
		b.flush(ctx)
	}
	return acquireModelLock(ctx, dir, key)
}

func (b *verificationBatch) flush(ctx context.Context) {
	if len(b.pending) == 0 {
		return
	}
	pending := b.pending
	b.pending, b.bytes = nil, 0
	entries := make([]symlinkVerifyEntry, len(pending))
	for i, target := range pending {
		entries[i] = target.entry
	}
	// A canceled scan can still have complete, identity-checked shards.
	// Give just their publication a bounded chance to acquire the cache
	// lock. The caller's context still governs hashing and progress.
	writeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Second)
	_, err := b.manager.updateSymlinkCache(writeCtx, entries...)
	cancel()
	for _, target := range pending {
		target.lock.Unlock()
	}
	if ctx.Err() != nil {
		return
	}
	if err != nil {
		b.manager.warnCache(cacheWriteFailed)
	}
	for _, target := range pending {
		if target.tick != nil && ctx.Err() == nil {
			target.tick(target.entry.Size)
		}
	}
}

// WarmVerificationCache verifies only the large, linked members of a local
// import. Returns true if this call encountered a cold target, including one
// being verified by another process. It never resolves or starts an engine.
func (m *Manager) WarmVerificationCache(ctx context.Context, set store.ModelSet) (bool, error) {
	if set.Origin != store.OriginImportSymlink {
		return false, nil
	}
	batch := verificationBatch{manager: m}
	defer batch.flush(ctx) // retain successful checks if a later file fails
	for _, member := range set.Members {
		if err := ctx.Err(); err != nil {
			return batch.cold, err
		}
		if member.Size < symlinkVerifyCacheThreshold || member.SymlinkTarget == "" {
			continue
		}
		if _, err := batch.validateSymlinkTarget(ctx, member, false); err != nil {
			return batch.cold, err
		}
	}
	batch.flush(ctx)
	return batch.cold, ctx.Err()
}
