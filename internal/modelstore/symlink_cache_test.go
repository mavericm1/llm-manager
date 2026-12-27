package modelstore

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/fileidentity"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Model a sharded entry in a larger catalog without allocating model bytes.
func BenchmarkResolveCachedShards(b *testing.B) {
	paths := config.PathsFromRoot(b.TempDir())
	ms := NewManager(paths, store.NewManager(paths), nil, nil)
	set := store.ModelSet{Origin: store.OriginImportSymlink, BaseDir: "models"}
	doc := symlinkVerifyCacheDoc{Schema: symlinkVerifyCacheSchema, Entries: make(map[string]symlinkVerifyEntry)}
	dir := b.TempDir()
	for i := range 256 {
		name := fmt.Sprintf("shard-%04d.gguf", i)
		target := filepath.Join(dir, name)
		digest := strings.Repeat("a", 64)
		entry := symlinkVerifyEntry{Target: target, Size: symlinkVerifyCacheThreshold, SHA256: digest}
		if i < 16 {
			if err := os.WriteFile(target, nil, 0600); err != nil {
				b.Fatal(err)
			}
			if err := os.Truncate(target, entry.Size); err != nil {
				b.Fatal(err)
			}
			info, err := os.Stat(target)
			if err != nil {
				b.Fatal(err)
			}
			var ok bool
			if entry, ok = symlinkCacheEntryFor(target, info, digest); !ok {
				b.Skip("file identity unavailable")
			}
			set.Members = append(set.Members, store.FileMember{
				Role: "model", RelativePath: name, SymlinkTarget: target, Size: entry.Size, SHA256: digest,
			})
		}
		doc.Entries[target] = entry
	}
	if err := saveSymlinkCache(ms.symlinkCachePath(), doc); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := ms.ResolveCachedMembers(b.Context(), set); err != nil {
			b.Fatal(err)
		}
	}
}

// bigSyntheticGGUF builds a synthetic GGUF padded to exactly
// symlinkVerifyCacheThreshold bytes (16 MiB) so symlink cache rules apply.
func bigSyntheticGGUF(t *testing.T) []byte {
	t.Helper()
	head := buildSyntheticGGUF(t, "llama", 4, nil)
	if int64(len(head)) >= symlinkVerifyCacheThreshold {
		t.Fatalf("test fixture header alone exceeds the cache threshold")
	}
	data := make([]byte, symlinkVerifyCacheThreshold)
	copy(data, head)
	return data
}

// readVerifyCache reads the disposable verification cache document.
func readVerifyCache(t *testing.T, path string) symlinkVerifyCacheDoc {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read symlink verify cache: %v", err)
	}
	var doc symlinkVerifyCacheDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("parse symlink verify cache: %v", err)
	}
	return doc
}

func TestImportRejectsChangedSymlinkTarget(t *testing.T) {
	for _, operation := range []string{"import", "reimport", "reimport with alias"} {
		t.Run(operation, func(t *testing.T) {
			data := bigSyntheticGGUF(t)
			src := filepath.Join(realTempDir(t), "big.gguf")
			writeFile(t, src, data)
			ms, paths := newTestManager(t, "", nil)
			ctx := t.Context()
			var owner store.ModelSet
			if operation != "import" {
				var err error
				owner, err = ms.Import(ctx, src, ImportOptions{})
				if err != nil {
					t.Fatal(err)
				}
			}
			stage, err := ms.newImportStage(false)
			if err != nil {
				t.Fatal(err)
			}
			defer stage.cleanup()
			if err := stage.add(ctx, "model", "big.gguf", src); err != nil {
				t.Fatal(err)
			}
			// The target can change while waiting for the owner's lock.
			data[len(data)-1] ^= 1
			if operation != "import" {
				writeFile(t, src+".new", data)
				if err := os.Rename(src+".new", src); err != nil {
					t.Fatal(err)
				}
			} else {
				writeFile(t, src, data)
				past := time.Unix(100, 0)
				if err := os.Chtimes(src, past, past); err != nil {
					t.Fatal(err)
				}
			}
			var aliases []string
			if operation == "reimport with alias" {
				aliases = []string{"new-alias"}
			}
			_, err = ms.finishImport(ctx, stage, "big", "gguf", "", owner.Metadata, aliases)
			if !errors.Is(err, ErrSymlinkTargetChanged) {
				t.Errorf("changed target accepted: %v", err)
			}
			sets, err := ms.List(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if operation == "import" {
				if len(sets) != 0 {
					t.Errorf("published changed target: %+v", sets)
				}
				digest, err := store.ComputeSetDigest(stage.members)
				if err != nil {
					t.Fatal(err)
				}
				dir, err := paths.ModelDir(LocalOrg, "big", "sha256-"+digest[:12])
				if err != nil {
					t.Fatal(err)
				}
				if _, err := os.Lstat(filepath.Join(dir, "big.gguf")); !errors.Is(err, os.ErrNotExist) {
					t.Errorf("failed import did not roll back its managed link: %v", err)
				}
				return
			}
			if len(sets) != 1 || len(sets[0].Aliases) != 0 {
				t.Errorf("unexpected changes to published owner: %+v", sets)
			}
			if _, err := ms.ResolveMembers(ctx, owner); !errors.Is(err, ErrSymlinkTargetChanged) {
				t.Fatalf("launch trusted a changed target: %v", err)
			}
		})
	}
}

func TestSymlinkVerifyCacheRejectsReplacementAfterPublication(t *testing.T) {
	data := bigSyntheticGGUF(t)
	src := filepath.Join(realTempDir(t), "big.gguf")
	writeFile(t, src, data)
	ms, _ := newTestManager(t, "", nil)
	stage, err := ms.newImportStage(false)
	if err != nil {
		t.Fatal(err)
	}
	defer stage.cleanup()
	if err := stage.add(t.Context(), "model", "big.gguf", src); err != nil {
		t.Fatal(err)
	}
	set, err := ms.finishImport(t.Context(), stage, "big", "gguf", "", store.GGUFMetadata{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Replay a delayed cache write after publication. It must carry the
	// identity that supplied the digest, even if the target has changed.
	data[len(data)-1] ^= 1
	writeFile(t, src+".new", data)
	if err := os.Rename(src+".new", src); err != nil {
		t.Fatal(err)
	}
	ms.seedSymlinkCache(t.Context(), stage)
	if _, err := ms.ResolveMembers(t.Context(), set); !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("delayed cache write trusted replacement: %v", err)
	}

	// Older imports could bind the original digest to a replacement.
	fi, err := os.Stat(src)
	if err != nil {
		t.Fatal(err)
	}
	entry, ok := symlinkCacheEntryFor(src, fi, set.Members[0].SHA256)
	if !ok {
		t.Fatal("expected a cacheable target")
	}
	if err := saveSymlinkCache(ms.symlinkCachePath(), symlinkVerifyCacheDoc{Schema: 1, Entries: map[string]symlinkVerifyEntry{src: entry}}); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.ResolveMembers(t.Context(), set); !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("legacy cache bypassed revalidation: %v", err)
	}
}

// TestSymlinkVerifyCacheSkipsRehash verifies:
//   - Import in symlink mode seeds <CacheHome>/symlink-verify.json with the
//     verified identity of every >= 16 MiB target (NEVER under the state
//     home);
//   - validation of an exactly-matching large target takes the fast path
//     (proven by making the target unreadable: a re-hash would fail, the
//     cache hit must succeed);
//   - a same-size mutation invalidates the cache and the full re-hash
//     catches it with ErrSymlinkTargetChanged.
func TestSymlinkVerifyCacheSkipsRehash(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("the unreadable-target fast-path probe requires a non-root user")
	}
	data := bigSyntheticGGUF(t)
	src := filepath.Join(realTempDir(t), "big.gguf")
	writeFile(t, src, data)

	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, src, ImportOptions{}) // symlink mode
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	mem := set.Members[0]

	// The cache lives under the XDG cache home and holds the seeded entry.
	cachePath := filepath.Join(paths.CacheHome(), "symlink-verify.json")
	doc := readVerifyCache(t, cachePath)
	entry, ok := doc.Entries[src]
	if !ok {
		t.Fatalf("cache has no entry for %s (entries: %d)", src, len(doc.Entries))
	}
	if entry.SHA256 != mem.SHA256 || entry.Size != mem.Size || entry.Target != src {
		t.Errorf("cache entry = %+v, want the verified identity of %s", entry, src)
	}
	if entry.Dev == 0 && entry.Ino == 0 {
		t.Errorf("cache entry has no device/inode identity: %+v", entry)
	}
	// The state home must NOT carry the disposable cache.
	if _, serr := os.Stat(filepath.Join(paths.StateHome(), "symlink-verify.json")); !errors.Is(serr, os.ErrNotExist) {
		t.Error("symlink verify cache leaked into the state home")
	}

	// Fast path: make the target unreadable (chmod changes ctime, so the
	// cache entry is refreshed to the post-chmod identity first). A full
	// re-hash would fail with permission denied; the exact cache hit must
	// still resolve successfully — proving the multi-GB re-read is skipped.
	if err := os.Chmod(src, 0o000); err != nil {
		t.Fatalf("chmod: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(src, 0o644) })
	fi, serr := os.Stat(src) // stat works without read permission
	if serr != nil {
		t.Fatalf("stat after chmod: %v", serr)
	}
	id, ok := fileidentity.FromInfo(fi)
	if !ok {
		t.Fatal("stat identity unavailable on this platform")
	}
	if _, err := ms.updateSymlinkCache(t.Context(), symlinkVerifyEntry{
		Target: src, Size: mem.Size, Dev: id.Dev, Ino: id.Ino,
		MtimeNs: id.MtimeNs, CtimeNs: id.CtimeNs, SHA256: mem.SHA256,
	}); err != nil {
		t.Fatal(err)
	}
	if _, rerr := ms.ResolveMembers(ctx, set); rerr != nil {
		t.Fatalf("ResolveMembers with cached large target: %v (want the fast path)", rerr)
	}
	_ = os.Chmod(src, 0o644)

	// Same-size mutation: the cached identity no longer matches, the full
	// re-hash runs and catches the change.
	mutated := make([]byte, len(data))
	for i := range mutated {
		mutated[i] = data[i] ^ 0xff
	}
	if err := os.WriteFile(src, mutated, 0o644); err != nil {
		t.Fatalf("mutate target: %v", err)
	}
	if _, rerr := ms.ResolveMembers(ctx, set); !errors.Is(rerr, ErrSymlinkTargetChanged) {
		t.Fatalf("ResolveMembers(mutated target) = %v, want ErrSymlinkTargetChanged", rerr)
	}
}

// TestSymlinkVerifyCacheSmallFilesAlwaysRehash verifies that targets below
// the 16 MiB threshold never enter the cache (strict full re-hash on every
// validation, even same-tick writes).
func TestSymlinkVerifyCacheSmallFilesAlwaysRehash(t *testing.T) {
	fixture := readFixture(t) // small test fixture (< 16 MiB)
	src := filepath.Join(realTempDir(t), "small.gguf")
	writeFile(t, src, fixture)

	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, src, ImportOptions{})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	// Validation works and no cache entry is created for the small target.
	if _, rerr := ms.ResolveMembers(ctx, set); rerr != nil {
		t.Fatalf("ResolveMembers: %v", rerr)
	}
	cachePath := filepath.Join(paths.CacheHome(), "symlink-verify.json")
	if _, serr := os.Stat(cachePath); serr == nil {
		doc := readVerifyCache(t, cachePath)
		if _, ok := doc.Entries[src]; ok {
			t.Errorf("small target %s was cached, want strict re-hash", src)
		}
	}
}

// TestSymlinkVerifyCacheMissRehashes verifies a cache miss (deleted cache
// file) still validates correctly via the full re-hash and re-seeds the
// entry.
func TestSymlinkVerifyCacheMissRehashes(t *testing.T) {
	data := bigSyntheticGGUF(t)
	src := filepath.Join(realTempDir(t), "big2.gguf")
	writeFile(t, src, data)

	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, src, ImportOptions{})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	cachePath := filepath.Join(paths.CacheHome(), "symlink-verify.json")
	if err := os.Remove(cachePath); err != nil {
		t.Fatalf("remove cache: %v", err)
	}
	// Cache miss: the full re-hash validates and re-seeds the entry.
	if _, rerr := ms.ResolveMembers(ctx, set); rerr != nil {
		t.Fatalf("ResolveMembers(cache miss): %v", rerr)
	}
	doc := readVerifyCache(t, cachePath)
	if _, ok := doc.Entries[src]; !ok {
		t.Error("cache was not re-seeded after a full re-hash")
	}
}

func TestVerificationProgressOnCacheRebuild(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(realTempDir(t), "large.gguf")
	data := bigSyntheticGGUF(t)
	writeFile(t, src, data)
	set, err := ms.Import(t.Context(), src, ImportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	path := ms.symlinkCachePath()
	for _, tc := range []struct{ data, reason string }{
		{`{"schema":1,"entries":{}}`, "cache schema 1 requires rebuild for schema 2"},
		{"{", "invalid cache JSON"},
		{`{"schema":2}`, "invalid cache entries"},
		{`{"schema":2,"entries":{}}`, "uncached file"},
		{"", "cache missing"},
	} {
		t.Run(tc.reason, func(t *testing.T) {
			if err := os.Remove(path); err != nil {
				t.Fatal(err)
			}
			if tc.data != "" {
				writeFile(t, path, []byte(tc.data))
			}
			var counts []int64
			ms.OnVerification = func(reason string, total int64) func(int64) {
				if reason != tc.reason || total != int64(len(data)) {
					t.Errorf("got %q for %d bytes", reason, total)
				}
				return func(done int64) { counts = append(counts, done) }
			}
			if _, err := ms.ResolveMembers(t.Context(), set); err != nil {
				t.Fatal(err)
			}
			if len(counts) < 2 || counts[0] != 0 || counts[len(counts)-1] != int64(len(data)) {
				t.Fatal(counts)
			}
			counts = nil
			if _, err := ms.ResolveMembers(t.Context(), set); err != nil || len(counts) != 0 {
				t.Fatalf("warm lookup %v %v", err, counts)
			}
		})
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(path, 0700); err != nil {
		t.Fatal(err)
	}
	var reasons []string
	ms.OnVerification = func(reason string, _ int64) func(int64) {
		reasons = append(reasons, reason)
		return nil
	}
	ms.OnCacheWarning = func(reason string) { reasons = append(reasons, reason) }
	if _, err := ms.ResolveMembers(t.Context(), set); err != nil {
		t.Fatal(err)
	}
	if len(reasons) < 2 || reasons[0] != "cache unreadable" || reasons[len(reasons)-1] != "cache write failed, will recheck on next use" {
		t.Fatal(reasons)
	}
}

func TestImportReportsCacheReplacementAndWriteFailure(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	path := ms.symlinkCachePath()
	writeFile(t, path, []byte(`{"schema":1,"entries":{}}`))
	var warnings []string
	ms.OnCacheWarning = func(reason string) { warnings = append(warnings, reason) }
	dir := realTempDir(t)
	data := bigSyntheticGGUF(t)
	for _, name := range []string{"old-cache.gguf", "unwritable-cache.gguf"} {
		src := filepath.Join(dir, name)
		writeFile(t, src, data)
		if name == "unwritable-cache.gguf" {
			if err := os.Remove(path); err != nil {
				t.Fatal(err)
			}
			if err := os.Mkdir(path, 0700); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := ms.Import(t.Context(), src, ImportOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	if len(warnings) != 3 || warnings[0] != "cache schema 1 requires rebuild for schema 2" || warnings[1] != "cache unreadable" || warnings[2] != "cache write failed, will recheck on next use" {
		t.Fatal(warnings)
	}
}

func TestCancelDuringCacheWrite(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(realTempDir(t), "big.gguf")
	writeFile(t, src, bigSyntheticGGUF(t))
	set, err := ms.Import(t.Context(), src, ImportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(ms.symlinkCachePath()); err != nil {
		t.Fatal(err)
	}
	lock, err := acquireModelLock(t.Context(), ms.Paths().LocksDir(), "symlink-verify-cache")
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Unlock()
	ms.OnCacheWarning = func(reason string) { t.Errorf("spurious warning: %s", reason) }
	ms.OnVerification = func(_ string, total int64) func(int64) {
		return func(done int64) {
			if done == total {
				t.Error("reported completion after cancellation")
			}
		}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 250*time.Millisecond)
	defer cancel()
	if _, err := ms.ResolveMembers(ctx, set); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("canceled cache write returned %v", err)
	}
}

func TestColdChecksShareOneVerification(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	// A pre-existing symlink import remains a symlink import even when
	// its source is now located under the configured model directory.
	src := filepath.Join(ms.Paths().ModelsDir(), "original", "big.gguf")
	data := bigSyntheticGGUF(t)
	writeFile(t, src, data)
	set, err := ms.Import(t.Context(), src, ImportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(ms.symlinkCachePath()); err != nil {
		t.Fatal(err)
	}

	other := NewManager(ms.paths, ms.stores, nil, nil)
	started, release := make(chan struct{}), make(chan struct{})
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ms.OnVerification = func(string, int64) func(int64) {
		close(started)
		select {
		case <-ctx.Done():
		case <-release:
		}
		return nil
	}
	warmed := make(chan error, 1)
	go func() {
		_, err := ms.WarmVerificationCache(ctx, set)
		warmed <- err
	}()
	select {
	case <-started:
	case err := <-warmed:
		t.Fatalf("no verification started: %v", err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if members, err := other.ResolveCachedMembers(ctx, set); !errors.Is(err, ErrVerificationPending) || len(members) != 0 {
		t.Fatalf("cold lookup returned members: %v, %v", members, err)
	}
	other.OnVerification = func(string, int64) func(int64) {
		t.Error("second reader hashed the same file")
		return nil
	}
	short, stop := context.WithTimeout(ctx, 25*time.Millisecond)
	defer stop()
	if _, err := other.ResolveMembers(short, set); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("lock wait did not honor cancellation: %v", err)
	}
	resolved := make(chan error, 1)
	go func() {
		_, err := other.ResolveMembers(ctx, set)
		resolved <- err
	}()
	close(release)
	if err := <-warmed; err != nil {
		t.Fatal(err)
	}
	if err := <-resolved; err != nil {
		t.Fatal(err)
	}
	if _, err := other.ResolveCachedMembers(ctx, set); err != nil {
		t.Fatal(err)
	}

	data[len(data)-1] ^= 1
	writeFile(t, src+".new", data)
	if err := os.Rename(src+".new", src); err != nil {
		t.Fatal(err)
	}
	if _, err := other.ResolveCachedMembers(ctx, set); !errors.Is(err, ErrVerificationPending) {
		t.Fatalf("same-size replacement passed fast lookup: %v", err)
	}
	other.OnVerification = nil
	if _, err := other.WarmVerificationCache(ctx, set); !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("accepted replacement under model root: %v", err)
	}
	if _, err := other.ResolveCachedMembers(ctx, set); !errors.Is(err, ErrVerificationPending) {
		t.Fatalf("cached a failed verification: %v", err)
	}
}

func linkedShards(t *testing.T) (*Manager, store.ModelSet) {
	t.Helper()
	m, _ := newTestManager(t, "", nil)
	dir, data := realTempDir(t), bigSyntheticGGUF(t)
	digest := fmt.Sprintf("%x", sha256.Sum256(data))
	set := store.ModelSet{Origin: store.OriginImportSymlink, BaseDir: "models"}
	for _, name := range []string{"a.gguf", "b.gguf"} {
		path := filepath.Join(dir, name)
		writeFile(t, path, data)
		set.Members = append(set.Members, store.FileMember{
			Role: "model", RelativePath: name, SymlinkTarget: path, Size: int64(len(data)), SHA256: digest,
		})
	}
	return m, set
}

func TestVerificationPublishesShardsTogether(t *testing.T) {
	m, set := linkedShards(t)
	path := m.symlinkCachePath()
	var started, completed int
	m.OnVerification = func(_ string, total int64) func(int64) {
		started++
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("published cache before completing set: %v", err)
		}
		return func(done int64) {
			if done == total {
				completed++
				if got := len(readVerifyCache(t, path).Entries); got != len(set.Members) {
					t.Fatalf("saw only %d verified entries at completion", got)
				}
			}
		}
	}
	if cold, err := m.WarmVerificationCache(t.Context(), set); err != nil || !cold {
		t.Fatalf("first warm: cold=%v, err=%v", cold, err)
	}
	if started != 2 || completed != 2 {
		t.Fatalf("started=%d, completed=%d", started, completed)
	}
	if cold, err := m.WarmVerificationCache(t.Context(), set); err != nil || cold {
		t.Fatalf("reused cache: cold=%v, err=%v", cold, err)
	}
	if _, err := m.ResolveMembers(t.Context(), set); err != nil {
		t.Fatal(err)
	}
	// Even a valid replacement from a different writer must be visible
	// to a manager with an already populated in-memory snapshot.
	doc := readVerifyCache(t, path)
	delete(doc.Entries, set.Members[1].SymlinkTarget)
	if err := saveSymlinkCache(path, doc); err != nil {
		t.Fatal(err)
	}
	if _, err := m.ResolveCachedMembers(t.Context(), set); !errors.Is(err, ErrVerificationPending) {
		t.Fatalf("stale snapshot after external replacement: %v", err)
	}
}

func TestVerificationBatchesWithOppositeTargetOrder(t *testing.T) {
	m, set := linkedShards(t)
	other := NewManager(m.paths, m.stores, nil, nil)
	reverse := set
	reverse.Members = []store.FileMember{set.Members[1], set.Members[0]}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	var hashes atomic.Int32
	bothStarted := make(chan struct{})
	m.OnVerification = func(string, int64) func(int64) {
		// Each reader owns its first target before either can move on.
		if hashes.Add(1) == 2 {
			close(bothStarted)
		}
		select {
		case <-bothStarted:
		case <-ctx.Done():
		}
		return nil
	}
	other.OnVerification = m.OnVerification
	results := make(chan error, 2)
	go func() {
		_, err := m.ResolveMembers(ctx, set)
		results <- err
	}()
	go func() {
		_, err := other.WarmVerificationCache(ctx, reverse)
		results <- err
	}()
	for range 2 {
		if err := <-results; err != nil {
			t.Error(err)
		}
	}
	if hashes.Load() != 2 {
		t.Errorf("hashed %d files, want one check per target", hashes.Load())
	}
	if _, err := m.ResolveCachedMembers(t.Context(), set); err != nil {
		t.Fatalf("lost an update: %v", err)
	}
}

func TestVerificationRetainsCompletedShardsOnFailure(t *testing.T) {
	m, set := linkedShards(t)
	set.Members[1].SHA256 = strings.Repeat("0", 64)
	if _, err := m.ResolveMembers(t.Context(), set); !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("invalid second member accepted: %v", err)
	}
	doc := readVerifyCache(t, m.symlinkCachePath())
	if len(doc.Entries) != 1 || doc.Entries[set.Members[0].SymlinkTarget].SHA256 != set.Members[0].SHA256 {
		t.Fatalf("expected only the verified first member: %v", doc.Entries)
	}
}

func TestCancelPartialVerificationBatch(t *testing.T) {
	m, set := linkedShards(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	started := 0
	m.OnCacheWarning = func(reason string) { t.Errorf("spurious warning: %s", reason) }
	m.OnVerification = func(string, int64) func(int64) {
		started++
		if started == 2 {
			cancel()
		}
		return func(done int64) {
			if ctx.Err() != nil {
				t.Errorf("reported progress %d after cancellation", done)
			}
		}
	}
	if _, err := m.WarmVerificationCache(ctx, set); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled warm returned %v", err)
	}
	doc := readVerifyCache(t, m.symlinkCachePath())
	if len(doc.Entries) != 1 || doc.Entries[set.Members[0].SymlinkTarget].SHA256 != set.Members[0].SHA256 {
		t.Fatalf("expected only the completed first shard, got %v", doc.Entries)
	}
	// A fresh manager must be able to resume at the second shard.
	retry, stop := context.WithTimeout(t.Context(), 5*time.Second)
	defer stop()
	other := NewManager(m.paths, m.stores, nil, nil)
	hashes := 0
	other.OnVerification = func(string, int64) func(int64) {
		hashes++
		return nil
	}
	if _, err := other.ResolveMembers(retry, set); err != nil {
		t.Fatal(err)
	}
	if hashes != 1 {
		t.Fatalf("retry hashed %d targets, want only the interrupted shard", hashes)
	}
}
