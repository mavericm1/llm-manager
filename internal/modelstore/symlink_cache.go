package modelstore

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"syscall"

	"github.com/llm-manager/llm-manager/internal/store"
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
// The file is a DISPOSABLE best-effort cache (never state): any read or
// parse failure silently falls back to full re-hashing, and any write
// failure is ignored.
const symlinkVerifyCacheSchema = 1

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
	Schema  int                             `json:"schema"`
	Entries map[string]symlinkVerifyEntry   `json:"entries"`
}

// symlinkCacheMu serializes in-process cache read-modify-write cycles so
// concurrent validations cannot lose entries (the file itself is only a
// disposable cache; cross-process races are harmless last-writer-wins).
var symlinkCacheMu sync.Mutex

// symlinkCachePath returns the disposable verification-cache path under
// the XDG cache home (NEVER under the state home).
func (m *Manager) symlinkCachePath() string {
	return filepath.Join(m.paths.CacheHome(), symlinkVerifyCacheFileName)
}

// loadSymlinkCache reads the verification cache. Any error (missing file,
// unreadable, malformed, wrong schema) yields an empty document: the cache
// is disposable and never fatal.
func loadSymlinkCache(path string) symlinkVerifyCacheDoc {
	doc := symlinkVerifyCacheDoc{Schema: symlinkVerifyCacheSchema, Entries: map[string]symlinkVerifyEntry{}}
	data, err := os.ReadFile(path)
	if err != nil {
		return doc
	}
	var parsed symlinkVerifyCacheDoc
	if err := json.Unmarshal(data, &parsed); err != nil {
		return doc
	}
	if parsed.Schema != symlinkVerifyCacheSchema || parsed.Entries == nil {
		return doc
	}
	return parsed
}

// saveSymlinkCache atomically writes the cache (sibling temp file in the
// same directory → fsync → rename → directory fsync). Every failure is
// ignored: the cache is disposable.
func saveSymlinkCache(path string, doc symlinkVerifyCacheDoc) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return
	}
	data, err := json.Marshal(doc)
	if err != nil {
		return
	}
	tmp, err := os.CreateTemp(dir, symlinkVerifyCacheFileName+".tmp.*")
	if err != nil {
		return
	}
	tmpPath := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return
	}
	if err := os.Chmod(tmpPath, 0o644); err != nil {
		_ = os.Remove(tmpPath)
		return
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return
	}
	_ = fsyncDir(dir)
}

// lookupSymlinkCacheEntry returns the cached entry for target, if any.
func (m *Manager) lookupSymlinkCacheEntry(target string) (symlinkVerifyEntry, bool) {
	doc := loadSymlinkCache(m.symlinkCachePath())
	entry, ok := doc.Entries[target]
	return entry, ok
}

// updateSymlinkCacheEntry records (or refreshes) the verified identity of
// target. Best effort: every failure is ignored.
func (m *Manager) updateSymlinkCacheEntry(target string, entry symlinkVerifyEntry) {
	symlinkCacheMu.Lock()
	defer symlinkCacheMu.Unlock()
	path := m.symlinkCachePath()
	doc := loadSymlinkCache(path)
	doc.Entries[target] = entry
	saveSymlinkCache(path, doc)
}

// statIdentity extracts the cache-relevant on-disk identity of a stat
// result: device, inode and the exact modification/change nanosecond
// timestamps. ok is false when the platform does not expose them (the
// caller then always re-hashes).
func statIdentity(fi os.FileInfo) (dev, ino uint64, mtimeNs, ctimeNs int64, ok bool) {
	st, isStat := fi.Sys().(*syscall.Stat_t)
	if !isStat {
		return 0, 0, 0, 0, false
	}
	return uint64(st.Dev), uint64(st.Ino), st.Mtim.Sec*int64(1e9) + int64(st.Mtim.Nsec),
		st.Ctim.Sec*int64(1e9) + int64(st.Ctim.Nsec), true
}

// symlinkCacheEntryFor builds the cache entry for a validated target and
// returns it with ok=false when the size is below the caching threshold
// or the identity is unavailable.
func symlinkCacheEntryFor(target string, fi os.FileInfo, sha string) (symlinkVerifyEntry, bool) {
	if fi.Size() < symlinkVerifyCacheThreshold {
		return symlinkVerifyEntry{}, false
	}
	dev, ino, mtimeNs, ctimeNs, ok := statIdentity(fi)
	if !ok {
		return symlinkVerifyEntry{}, false
	}
	return symlinkVerifyEntry{
		Target:  target,
		Size:    fi.Size(),
		Dev:     dev,
		Ino:     ino,
		MtimeNs: mtimeNs,
		CtimeNs: ctimeNs,
		SHA256:  sha,
	}, true
}

// seedSymlinkCache records verified cache entries for every import-symlink
// member of a freshly published set (the member digests were computed from
// the target content moments ago, so the recorded identity is trusted).
// Best effort: every failure is ignored — the cache only ever saves future
// re-hash work.
func (m *Manager) seedSymlinkCache(set store.ModelSet) {
	if set.Origin != store.OriginImportSymlink {
		return
	}
	symlinkCacheMu.Lock()
	defer symlinkCacheMu.Unlock()
	path := m.symlinkCachePath()
	doc := loadSymlinkCache(path)
	changed := false
	for _, mem := range set.Members {
		if mem.SymlinkTarget == "" {
			continue
		}
		fi, err := os.Stat(mem.SymlinkTarget)
		if err != nil || !fi.Mode().IsRegular() || fi.Size() != mem.Size {
			continue
		}
		entry, ok := symlinkCacheEntryFor(mem.SymlinkTarget, fi, mem.SHA256)
		if !ok {
			continue
		}
		doc.Entries[entry.Target] = entry
		changed = true
	}
	if changed {
		saveSymlinkCache(path, doc)
	}
}