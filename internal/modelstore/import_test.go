package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

// realTempDir returns a fresh temp directory with its symlinks resolved.
// On macOS t.TempDir() lives under /var/folders/..., which is a symlink to
// /private/var/folders/...; production code canonicalizes paths via
// filepath.EvalSymlinks, so any test that compares recorded paths
// (symlink targets, cache keys, scan output) against a temp path must
// canonicalize the same way or the comparison fails on Darwin.
func realTempDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	real, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return dir
	}
	return real
}

// TestImportCopyMode verifies managed-copy import: the content is streamed
// into the reserved local namespace, and deleting the original file leaves
// the imported copy fully valid.
func TestImportCopyMode(t *testing.T) {
	fixture := readFixture(t)
	// Work on a private copy so the "original" can be deleted safely.
	dir := t.TempDir()
	src := filepath.Join(dir, "my model.gguf")
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}

	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()

	set, err := ms.Import(ctx, src, ImportOptions{Quant: "f32", Copy: true, Aliases: []string{"stories"}})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}

	// Reserved local namespace + content-based revision.
	if set.Origin != store.OriginImportCopy {
		t.Errorf("Origin = %q, want import-copy", set.Origin)
	}
	if set.Org != "local" {
		t.Errorf("Org = %q, want local", set.Org)
	}
	if set.Repo != "my-model" {
		t.Errorf("Repo = %q, want sanitized stem my-model", set.Repo)
	}
	wantRev := "sha256-" + set.SetDigest[:12]
	if set.Revision != wantRev {
		t.Errorf("Revision = %q, want content-based %q", set.Revision, wantRev)
	}
	if set.VerifiedOrigin != VerifiedOriginLocalImport {
		t.Errorf("VerifiedOrigin = %q, want %q (never Hub auth)", set.VerifiedOrigin, VerifiedOriginLocalImport)
	}
	if set.Quant != "F32" {
		t.Errorf("Quant = %q, want normalized F32", set.Quant)
	}
	if len(set.Aliases) != 1 || set.Aliases[0] != "stories" {
		t.Errorf("Aliases = %v, want [stories]", set.Aliases)
	}
	if len(set.Members) != 1 {
		t.Fatalf("Members = %d, want 1", len(set.Members))
	}
	mem := set.Members[0]
	if mem.Role != "model" || mem.RelativePath != "my model.gguf" {
		t.Errorf("member = %+v, want model/my model.gguf", mem)
	}
	if mem.SHA256 != sha256Hex(fixture) || mem.Size != int64(len(fixture)) {
		t.Errorf("member identity = %s/%d", mem.SHA256, mem.Size)
	}
	if mem.SymlinkTarget != "" {
		t.Errorf("SymlinkTarget = %q, want empty for copy mode", mem.SymlinkTarget)
	}
	wantDigest, err := store.ComputeSetDigest(set.Members)
	if err != nil || set.SetDigest != wantDigest {
		t.Errorf("SetDigest = %q, want %q", set.SetDigest, wantDigest)
	}
	if set.Metadata.Architecture != "llama" {
		t.Errorf("Architecture = %q, want llama", set.Metadata.Architecture)
	}

	// Managed copy lives at models/local/<repo>/<rev>/<basename>.
	wantPath := filepath.Join(paths.ModelsDir(), "local", "my-model", wantRev, "my model.gguf")
	if set.BaseDir != filepath.Join("models", "local", "my-model", wantRev) {
		t.Errorf("BaseDir = %q", set.BaseDir)
	}
	data, rerr := os.ReadFile(wantPath)
	if rerr != nil {
		t.Fatalf("read imported copy: %v", rerr)
	}
	if sha256Hex(data) != sha256Hex(fixture) {
		t.Error("imported copy content mismatch")
	}
	// No stray .tmp files survive.
	entries, _ := os.ReadDir(filepath.Dir(wantPath))
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") {
			t.Errorf("stray temp file survived: %s", e.Name())
		}
	}

	// Deleting the original file leaves the imported copy valid.
	if err := os.Remove(src); err != nil {
		t.Fatalf("remove original: %v", err)
	}
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers after original deleted: %v", err)
	}
	if len(resolved) != 1 || resolved[0].Role != "weights" || resolved[0].AbsPath != wantPath {
		t.Errorf("ResolveMembers = %+v, want weights at %s", resolved, wantPath)
	}

	// Lookup by recorded alias and by digest.
	byAlias, err := ms.Lookup(ctx, "stories")
	if err != nil || byAlias.SetDigest != set.SetDigest {
		t.Fatalf("Lookup(alias): %v", err)
	}

	// Idempotent re-import: a deleted source fails; restoring it and
	// re-importing with the same options returns the identical published
	// set without touching the managed copy.
	if _, err := ms.Import(ctx, src, ImportOptions{}); err == nil {
		t.Fatal("re-import of deleted source succeeded, want error")
	}
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("re-write source: %v", err)
	}
	set3, err := ms.Import(ctx, src, ImportOptions{Quant: "f32", Copy: true, Aliases: []string{"stories"}})
	if err != nil {
		t.Fatalf("re-import: %v", err)
	}
	if set3.SetDigest != set.SetDigest {
		t.Errorf("re-import digest = %q, want %q", set3.SetDigest, set.SetDigest)
	}
	// The managed copy is still the original regular file (not replaced by
	// a symlink).
	li, err := os.Lstat(wantPath)
	if err != nil {
		t.Fatalf("lstat managed copy: %v", err)
	}
	if li.Mode()&os.ModeSymlink != 0 {
		t.Error("managed copy was replaced by a symlink on re-import")
	}
}

// TestImportSymlinkMode verifies managed-symlink import: the managed link
// records the canonical target; a modified target is caught by
// ResolveMembers with ErrSymlinkTargetChanged; Remove unlinks only the
// managed symlink and preserves the user's original file.
func TestImportSymlinkMode(t *testing.T) {
	fixture := readFixture(t)
	dir := realTempDir(t)
	src := filepath.Join(dir, "linked.gguf")
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}

	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()

	set, err := ms.Import(ctx, src, ImportOptions{})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if set.Origin != store.OriginImportSymlink {
		t.Errorf("Origin = %q, want import-symlink", set.Origin)
	}
	if len(set.Members) != 1 || set.Members[0].SymlinkTarget != src {
		t.Fatalf("members = %+v, want recorded symlink target %s", set.Members, src)
	}

	// The managed path is a symlink to the canonical absolute target.
	managed := filepath.Join(paths.DataHome(), set.BaseDir, set.Members[0].RelativePath)
	li, err := os.Lstat(managed)
	if err != nil {
		t.Fatalf("lstat managed link: %v", err)
	}
	if li.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("managed path %s is not a symlink", managed)
	}
	target, err := os.Readlink(managed)
	if err != nil || target != src {
		t.Fatalf("readlink = %q, %v; want %s", target, err, src)
	}

	// Resolution works while the target is intact.
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers: %v", err)
	}
	if resolved[0].AbsPath != src {
		t.Errorf("AbsPath = %q, want the canonical target %q", resolved[0].AbsPath, src)
	}

	// Modifying the target is caught before use.
	if err := os.Truncate(src, int64(len(fixture)/2)); err != nil {
		t.Fatalf("truncate target: %v", err)
	}
	if _, err := ms.ResolveMembers(ctx, set); !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("ResolveMembers(modified target) = %v, want ErrSymlinkTargetChanged", err)
	}

	// Removing the set unlinks ONLY the managed symlink: the user's
	// (modified) original file is preserved.
	result, err := ms.Remove(ctx, set.SetDigest)
	if err != nil {
		t.Fatalf("Remove: %v", err)
	}
	if len(result.RemovedFiles) != 1 || result.RemovedFiles[0] != managed {
		t.Errorf("RemovedFiles = %v, want [%s]", result.RemovedFiles, managed)
	}
	if _, err := os.Lstat(managed); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("managed symlink still exists: %v", err)
	}
	data, err := os.ReadFile(src)
	if err != nil {
		t.Fatalf("original file was deleted!: %v", err)
	}
	if int64(len(data)) != int64(len(fixture)/2) {
		t.Errorf("original file content unexpectedly changed: %d bytes", len(data))
	}
	// The set is gone from the inventory.
	if _, err := ms.Lookup(ctx, set.SetDigest); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("Lookup after remove = %v, want ErrModelNotFound", err)
	}
}

// TestImportSymlinkBrokenTarget verifies a broken (deleted) symlink target is
// reported as ErrSymlinkTargetChanged.
func TestImportSymlinkBrokenTarget(t *testing.T) {
	fixture := readFixture(t)
	dir := t.TempDir()
	src := filepath.Join(dir, "gone.gguf")
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, src, ImportOptions{})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if err := os.Remove(src); err != nil {
		t.Fatalf("remove target: %v", err)
	}
	if _, err := ms.ResolveMembers(ctx, set); !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("ResolveMembers(broken target) = %v, want ErrSymlinkTargetChanged", err)
	}
}

// TestImportRejectsNonGGUF verifies that a non-GGUF source is rejected
// before anything is published.
func TestImportRejectsNonGGUF(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "bad.gguf")
	if err := os.WriteFile(src, []byte("not a gguf"), 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}
	ms, _ := newTestManager(t, "", nil)
	if _, err := ms.Import(context.Background(), src, ImportOptions{}); err == nil {
		t.Fatal("Import(non-GGUF) succeeded, want GGUF verification failure")
	}
	doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
	if rerr != nil {
		t.Fatalf("read inventory: %v", rerr)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("inventory has %d sets, want 0", len(doc.Sets))
	}
}

// TestImportWithMMProj verifies the companion projector import in copy mode.
func TestImportWithMMProj(t *testing.T) {
	fixture := readFixture(t)
	mmproj := buildMMProjGGUF(t)
	dir := t.TempDir()
	src := filepath.Join(dir, "main.gguf")
	mm := filepath.Join(dir, "mmproj-f16.gguf")
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("write main: %v", err)
	}
	if err := os.WriteFile(mm, mmproj, 0o644); err != nil {
		t.Fatalf("write mmproj: %v", err)
	}
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, src, ImportOptions{Name: "Companion", MMProjPath: mm, Copy: true})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if set.Repo != "companion" {
		t.Errorf("Repo = %q, want companion (explicit name)", set.Repo)
	}
	if len(set.Members) != 2 {
		t.Fatalf("Members = %d, want 2", len(set.Members))
	}
	roles := map[string]bool{}
	for _, m := range set.Members {
		roles[m.Role] = true
	}
	if !roles["model"] || !roles["mmproj"] {
		t.Errorf("roles = %v, want model + mmproj", roles)
	}
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers: %v", err)
	}
	got := map[string]bool{}
	for _, r := range resolved {
		got[r.Role] = true
	}
	if !got["weights"] || !got["mmproj"] {
		t.Errorf("resolved roles = %v, want weights + mmproj", got)
	}
}

func TestImportOwnershipAndCleanup(t *testing.T) {
	for _, copyFirst := range []bool{true, false} {
		ms, paths := newTestManager(t, "", nil)
		src := filepath.Join(t.TempDir(), "model.gguf")
		if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
			t.Fatal(err)
		}
		sets := map[bool]store.ModelSet{}
		for _, mode := range []bool{copyFirst, !copyFirst} {
			set, err := ms.Import(t.Context(), src, ImportOptions{Copy: mode})
			if err != nil {
				t.Fatal(err)
			}
			sets[mode] = set
		}
		if sets[true].BaseDir == sets[false].BaseDir {
			t.Fatal("shared ownership")
		}
		if err := os.Remove(src); err != nil {
			t.Fatal(err)
		}
		if _, err := ms.ResolveMembers(t.Context(), sets[true]); err != nil {
			t.Fatal(err)
		}
		for _, mode := range []bool{copyFirst, !copyFirst} {
			set := sets[mode]
			if _, err := ms.Remove(t.Context(), set.SetDigest); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Lstat(filepath.Join(paths.DataHome(), set.BaseDir, "model.gguf")); !os.IsNotExist(err) {
				t.Errorf("managed file left behind: %v", err)
			}
		}
	}
}

func TestReimportAliases(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	for _, snapshot := range []bool{false, true} {
		importFile, path, prefix := ms.Import, src, "model"
		if snapshot {
			importFile, path, prefix = ms.ImportSnapshotDir, writeSnapshotDir(t), "snapshot"
		}
		first, err := importFile(t.Context(), path, ImportOptions{Aliases: []string{prefix}})
		if err != nil {
			t.Fatal(err)
		}
		again, err := importFile(t.Context(), path, ImportOptions{Aliases: []string{prefix, prefix + "2"}})
		if err != nil || len(again.Aliases) != 2 {
			t.Fatalf("aliases %v: %v", again.Aliases, err)
		}
		for _, name := range []string{prefix, prefix + "2"} {
			got, err := ms.Lookup(t.Context(), name)
			if err != nil || got.SetDigest != first.SetDigest {
				t.Fatalf("lookup %s: %v", name, err)
			}
		}
	}
	if _, err := ms.Import(t.Context(), src, ImportOptions{Aliases: []string{"snapshot"}}); !errors.Is(err, ErrAmbiguousModel) {
		t.Fatalf("alias conflict: %v", err)
	}
}

func TestImportRejectsDuplicateDestination(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(t.TempDir(), "weights.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	for _, copyFiles := range []bool{true, false} {
		if _, err := ms.Import(t.Context(), src, ImportOptions{Copy: copyFiles, MMProjPath: src}); err == nil || !strings.Contains(err.Error(), "duplicate member destination") {
			t.Fatalf("duplicate: %v", err)
		}
	}
	if sets, err := ms.List(t.Context()); err != nil || len(sets) != 0 {
		t.Fatalf("published duplicate: %v %v", sets, err)
	}
}

func TestLowSpaceReimportRequiresVerifiedCopy(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	data := readFixture(t)
	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, data, 0600); err != nil {
		t.Fatal(err)
	}
	retry := func(alias string) (store.ModelSet, error) {
		stage := &importStage{stores: ms.stores, origin: store.OriginImportCopy, spaceErr: syscall.ENOSPC}
		if err := stage.add(t.Context(), "model", "model.gguf", src); err != nil {
			return store.ModelSet{}, err
		}
		return ms.finishImport(t.Context(), stage, "repeat", "gguf", "F32", store.GGUFMetadata{}, []string{alias})
	}
	if _, err := retry("absent"); !errors.Is(err, syscall.ENOSPC) {
		t.Fatalf("missing copy: %v", err)
	}
	set, err := ms.Import(t.Context(), src, ImportOptions{Name: "repeat", Copy: true})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := retry("intact"); err != nil || got.SetDigest != set.SetDigest {
		t.Fatalf("reuse: %+v %v", got, err)
	}
	if got, err := ms.Lookup(t.Context(), "intact"); err != nil || got.SetDigest != set.SetDigest {
		t.Fatalf("alias after reuse: %+v %v", got, err)
	}
	// A different relative name cannot have the same identity. Decline
	// at the stage boundary, before hashing or finalizing the source.
	stage := &importStage{stores: ms.stores, origin: store.OriginImportCopy, spaceErr: syscall.ENOSPC}
	if err := stage.add(t.Context(), "model", "different.gguf", src); !errors.Is(err, syscall.ENOSPC) || len(stage.members) != 0 {
		t.Fatalf("impossible reuse: %+v, err %v", stage.members, err)
	}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)-1] ^= 1
	if err := os.WriteFile(filepath.Join(base, "model.gguf"), data, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := retry("damaged"); err == nil {
		t.Fatal("accepted a changed copy")
	}
	if _, err := ms.Lookup(t.Context(), "damaged"); !errors.Is(err, ErrModelNotFound) {
		t.Fatalf("alias published: %v", err)
	}
	if _, err := ms.Import(t.Context(), src, ImportOptions{Copy: true, Aliases: []string{"normal"}}); err == nil {
		t.Fatal("normal reimport accepted a changed copy")
	}
	if _, err := ms.Lookup(t.Context(), "normal"); !errors.Is(err, ErrModelNotFound) {
		t.Fatalf("normal reimport published alias: %v", err)
	}
}
