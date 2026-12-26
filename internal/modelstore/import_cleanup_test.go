package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestPruneEmptyDirsKeepsReplacedPaths(t *testing.T) {
	ms, paths := newTestManager(t, "", nil)
	base := paths.ModelsDir()
	writeTestFile(t, base, "file", []byte("keep"))
	if err := os.Symlink("file", filepath.Join(base, "link")); err != nil {
		t.Fatal(err)
	}
	if removed := ms.pruneEmptyDirs([]string{filepath.Join(base, "file"), filepath.Join(base, "link")}); len(removed) != 0 {
		t.Fatalf("pruned non-directories: %v", removed)
	}
	if data, err := os.ReadFile(filepath.Join(base, "link")); err != nil || string(data) != "keep" {
		t.Fatalf("pruning damaged a replacement: %q %v", data, err)
	}
}

func TestCanceledImportWaitingForPublication(t *testing.T) {
	ms, paths := newTestManager(t, "", nil)
	src := filepath.Join(realTempDir(t), "model.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	stage, err := ms.newImportStage(false)
	if err != nil {
		t.Fatal(err)
	}
	defer stage.cleanup()
	if err := stage.add(t.Context(), "model", "model.gguf", src); err != nil {
		t.Fatal(err)
	}
	digest, err := store.ComputeSetDigest(stage.members)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(paths.ModelsDir(), LocalOrg, "canceled", "sha256-"+digest[:12], "model.gguf")
	// Permit the import's inventory reads but block its final write. Once
	// the link is visible, even a fast machine cannot publish before cancel.
	lock, err := store.LockShared(t.Context(), paths.LocksDir(), store.StoreModelInventory)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Unlock()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, err := ms.finishImport(ctx, stage, "canceled", "gguf", "", store.GGUFMetadata{}, nil)
		done <- err
	}()
	for {
		if target, err := os.Readlink(path); err == nil && target == src {
			break
		}
		select {
		case err := <-done:
			t.Fatalf("import ended before creating the link: %v", err)
		case <-time.After(time.Millisecond):
		}
	}
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation, got %v", err)
	}
	if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unpublished link survived: %v", err)
	}
	if _, err := os.Stat(src); err != nil {
		t.Fatalf("lost the external target: %v", err)
	}
	if sets, err := ms.List(t.Context()); err != nil || len(sets) != 0 {
		t.Fatalf("unexpected inventory: %v, %v", sets, err)
	}
}

func TestRollbackImportRechecksOwnershipAfterCancellation(t *testing.T) {
	t.Run("copy", func(t *testing.T) { checkRollbackOwnership(t, true) })
	t.Run("link", func(t *testing.T) { checkRollbackOwnership(t, false) })
}

func checkRollbackOwnership(t *testing.T, copyFiles bool) {
	t.Helper()
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	set, err := ms.Import(t.Context(), src, ImportOptions{Copy: copyFiles})
	if err != nil {
		t.Fatal(err)
	}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	created := map[string]os.FileInfo{}
	remember := func(name string) {
		t.Helper()
		fi, err := os.Lstat(filepath.Join(base, name))
		if err != nil {
			t.Fatal(err)
		}
		created[name] = fi
	}
	remember("model.gguf")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	// A post-rename error can leave a visible inventory entry.
	if err := ms.rollbackImport(ctx, set, created); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(base, "model.gguf")); err != nil {
		t.Fatalf("lost a published copy: %v", err)
	}
	// A different, unpublished set shares the first member. Someone
	// replaced a second member between its creation and the cleanup.
	set.SetDigest = strings.Repeat("a", 64)
	for _, name := range []string{"replaced", "unpublished", "replacement"} {
		if copyFiles {
			writeTestFile(t, base, name, []byte(name))
		} else {
			writeTestFile(t, filepath.Dir(src), name, []byte(name))
			if err := os.Symlink(filepath.Join(filepath.Dir(src), name), filepath.Join(base, name)); err != nil {
				t.Fatal(err)
			}
		}
		if name != "replacement" {
			remember(name)
		}
	}
	if err := os.Rename(filepath.Join(base, "replacement"), filepath.Join(base, "replaced")); err != nil {
		t.Fatal(err)
	}
	if err := ms.rollbackImport(ctx, set, created); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(base, "model.gguf")); err != nil {
		t.Fatalf("lost a shared copy: %v", err)
	}
	if got, err := os.ReadFile(filepath.Join(base, "replaced")); err != nil || string(got) != "replacement" {
		t.Fatalf("lost a replacement: %q %v", got, err)
	}
	if _, err := os.Lstat(filepath.Join(base, "unpublished")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("cancellation leaked an unpublished member: %v", err)
	}
	if !copyFiles {
		if _, err := os.Stat(filepath.Join(filepath.Dir(src), "unpublished")); err != nil {
			t.Errorf("lost external target: %v", err)
		}
	}
}

func TestRollbackImportContinuesAfterPathErrors(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	set := store.ModelSet{BaseDir: "models/local/test/revision"}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	created := map[string]os.FileInfo{}
	for _, dir := range []string{"first", "second", "safe"} {
		rel := filepath.Join(dir, "file")
		writeTestFile(t, base, rel, []byte(dir))
		fi, err := os.Lstat(filepath.Join(base, rel))
		if err != nil {
			t.Fatal(err)
		}
		created[rel] = fi
		if dir != "safe" {
			path := filepath.Join(base, dir)
			if err := os.Rename(path, path+".saved"); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(path+".saved", path); err != nil {
				t.Fatal(err)
			}
		}
	}
	err = ms.rollbackImport(t.Context(), set, created)
	if !errors.Is(err, config.ErrPathEscape) {
		t.Fatalf("missing path errors: %v", err)
	}
	for _, dir := range []string{"first", "second"} {
		if !strings.Contains(err.Error(), filepath.Join(base, dir)) {
			t.Errorf("missing cleanup error for %s: %v", dir, err)
		}
		if got, err := os.ReadFile(filepath.Join(base, dir, "file")); err != nil || string(got) != dir {
			t.Errorf("redirected file changed: %q %v", got, err)
		}
	}
	if _, err := os.Lstat(filepath.Join(base, "safe")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("safe file and its directory should have been removed: %v", err)
	}
}

func TestFailedImportCleansOnlyNewMembers(t *testing.T) {
	for _, mode := range []string{"copy", "link"} {
		t.Run(mode, func(t *testing.T) {
			ms, paths := newTestManager(t, "", nil)
			stage, err := ms.newImportStage(mode == "copy")
			if err != nil {
				t.Fatal(err)
			}
			defer stage.cleanup()
			source := realTempDir(t)
			for _, rel := range []string{"existing", "nested/new", "conflict"} {
				writeTestFile(t, source, rel, []byte(rel))
				if err := stage.add(t.Context(), "model", rel, filepath.Join(source, rel)); err != nil {
					t.Fatal(err)
				}
			}
			digest, err := store.ComputeSetDigest(stage.members)
			if err != nil {
				t.Fatal(err)
			}
			base := filepath.Join(paths.ModelsDir(), LocalOrg, "partial", "sha256-"+digest[:12])
			writeTestFile(t, base, "conflict", []byte("unrelated"))
			if mode == "copy" {
				writeTestFile(t, base, "existing", []byte("existing"))
			} else if err := os.Symlink(filepath.Join(source, "existing"), filepath.Join(base, "existing")); err != nil {
				t.Fatal(err)
			}
			_, err = ms.finishImport(t.Context(), stage, "partial", "gguf", "", store.GGUFMetadata{}, nil)
			if err == nil || !strings.Contains(err.Error(), "already exists with different content") {
				t.Fatalf("expected last member conflict, got %v", err)
			}
			if _, err := os.Lstat(filepath.Join(base, "nested/new")); !errors.Is(err, os.ErrNotExist) {
				t.Errorf("unpublished member left on disk: %v", err)
			}
			if _, err := os.Lstat(filepath.Join(base, "nested")); !errors.Is(err, os.ErrNotExist) {
				t.Errorf("empty directory left on disk: %v", err)
			}
			for path, want := range map[string]string{
				filepath.Join(base, "existing"):     "existing",
				filepath.Join(base, "conflict"):     "unrelated",
				filepath.Join(source, "nested/new"): "nested/new",
			} {
				if got, err := os.ReadFile(path); err != nil || string(got) != want {
					t.Errorf("%s: got %q, %v, want %q", path, got, err, want)
				}
			}
			if sets, err := ms.List(t.Context()); err != nil || len(sets) != 0 {
				t.Fatalf("unexpected inventory: %v, %v", sets, err)
			}
		})
	}
}
