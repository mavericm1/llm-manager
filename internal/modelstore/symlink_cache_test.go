package modelstore

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/fileidentity"
	"github.com/mavericm1/llm-manager/internal/store"
)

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
	ms.seedSymlinkCache(stage)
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
	saveSymlinkCache(ms.symlinkCachePath(), symlinkVerifyCacheDoc{Schema: 1, Entries: map[string]symlinkVerifyEntry{src: entry}})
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
	dev, ino, mtimeNs, ctimeNs, ok := fileidentity.FromInfo(fi)
	if !ok {
		t.Fatal("stat identity unavailable on this platform")
	}
	ms.updateSymlinkCacheEntry(src, symlinkVerifyEntry{
		Target: src, Size: mem.Size, Dev: dev, Ino: ino,
		MtimeNs: mtimeNs, CtimeNs: ctimeNs, SHA256: mem.SHA256,
	})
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
