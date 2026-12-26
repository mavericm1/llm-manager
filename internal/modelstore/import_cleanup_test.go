package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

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

func TestRollbackImportRechecksOwnershipAfterCancellation(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	set, err := ms.Import(t.Context(), src, ImportOptions{Copy: true})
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
	for _, name := range []string{"replaced", "unpublished"} {
		writeTestFile(t, base, name, []byte(name))
		remember(name)
	}
	writeTestFile(t, base, "replacement", []byte("keep me"))
	if err := os.Rename(filepath.Join(base, "replacement"), filepath.Join(base, "replaced")); err != nil {
		t.Fatal(err)
	}
	if err := ms.rollbackImport(ctx, set, created); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(base, "model.gguf")); err != nil {
		t.Fatalf("lost a shared copy: %v", err)
	}
	if got, err := os.ReadFile(filepath.Join(base, "replaced")); err != nil || string(got) != "keep me" {
		t.Fatalf("lost a replacement: %q %v", got, err)
	}
	if _, err := os.Lstat(filepath.Join(base, "unpublished")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("cancellation leaked an unpublished member: %v", err)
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
