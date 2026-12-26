package modelstore

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Overridden-models-dir tests: a config.toml models_dir override
// INDEPENDENT of data_dir must work end-to-end — import materializes into
// the override, the inventory keeps the portable "models/<org>/<repo>/<rev>"
// BaseDir, and list/inspect/remove resolve against the override (the
// baseDirFor resolution must never trip EnsureWithinRoot into an
// ErrPathEscape).

// newOverrideManager builds a manager over an XDG base layout whose
// models_dir override points at a SEPARATE directory outside the data
// home. It returns the manager, the base layout and the models override.
func newOverrideManager(t *testing.T) (*Manager, config.Paths, string) {
	t.Helper()
	base := config.PathsFromRoot(realTempDir(t))
	modelsDir := filepath.Join(realTempDir(t), "big-models")
	eff := base.ApplyOverrides(config.PathsConfig{ModelsDir: modelsDir})

	hub, err := aliases.NewHubClient("", "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	dl := &download.Client{
		AllowInsecureLoopback: true,
		MaxRetries:            1,
		BaseBackoff:           time.Millisecond,
		MaxBackoff:            5 * time.Millisecond,
	}
	return NewManager(eff, store.NewManager(eff), aliases.NewResolver(nil, hub), dl), base, modelsDir
}

func TestImportWithOverriddenModelsDir(t *testing.T) {
	fixture := readFixture(t)
	dir := t.TempDir()
	src := filepath.Join(dir, "my model.gguf")
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}

	ms, base, modelsDir := newOverrideManager(t)
	ctx := context.Background()

	set, err := ms.Import(ctx, src, ImportOptions{Quant: "f32", Copy: true})
	if err != nil {
		t.Fatalf("Import with overridden models_dir: %v", err)
	}

	// BaseDir stays the portable "models/..." namespace (inventory
	// backward compatibility), NOT the absolute override.
	if !strings.HasPrefix(set.BaseDir, "models/") {
		t.Errorf("BaseDir = %q, want the models/... namespace", set.BaseDir)
	}

	// The content landed in the OVERRIDE directory ...
	wantPath := filepath.Join(modelsDir, "local", "my-model", set.Revision, "my model.gguf")
	data, rerr := os.ReadFile(wantPath)
	if rerr != nil {
		t.Fatalf("read imported copy under the override: %v", rerr)
	}
	if sha256Hex(data) != sha256Hex(fixture) {
		t.Error("imported copy content mismatch")
	}
	// ... and NOT under the XDG data home.
	if _, err := os.Stat(filepath.Join(base.DataHome(), "models")); err == nil {
		t.Error("import materialized under the XDG data home despite the override")
	}

	// List finds the set and resolves its members against the override.
	sets, err := ms.List(ctx)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(sets) != 1 || sets[0].SetDigest != set.SetDigest {
		t.Fatalf("List = %+v, want the imported set", sets)
	}
	members, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers with overridden models_dir: %v", err)
	}
	if len(members) != 1 || members[0].AbsPath != wantPath {
		t.Errorf("resolved member = %+v, want %s", members, wantPath)
	}

	// Inspect works over the override.
	report, err := ms.Inspect(ctx, set.SetDigest)
	if err != nil {
		t.Fatalf("Inspect with overridden models_dir: %v", err)
	}
	if len(report.Members) != 1 || !report.Members[0].Exists {
		t.Errorf("Inspect members = %+v, want one existing member", report.Members)
	}
}

func TestImportSymlinkModeWithOverriddenModelsDir(t *testing.T) {
	fixture := readFixture(t)
	dir := t.TempDir()
	src := filepath.Join(dir, "story.gguf")
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}
	wantSrc, err := filepath.EvalSymlinks(src)
	if err != nil {
		t.Fatalf("eval symlinks %q: %v", src, err)
	}

	ms, _, modelsDir := newOverrideManager(t)
	ctx := context.Background()

	set, err := ms.Import(ctx, src, ImportOptions{})
	if err != nil {
		t.Fatalf("Import (symlink mode) with overridden models_dir: %v", err)
	}
	if len(set.Members) != 1 || set.Members[0].SymlinkTarget == "" {
		t.Fatalf("members = %+v, want a symlink member", set.Members)
	}
	// The symlink TARGET is the canonicalized original source file ...
	if set.Members[0].SymlinkTarget != wantSrc {
		t.Errorf("symlink target = %q, want the source %q", set.Members[0].SymlinkTarget, wantSrc)
	}
	// ... while the managed symlink itself lives under the OVERRIDE.
	managed := filepath.Join(modelsDir, "local", set.Repo, set.Revision, set.Members[0].RelativePath)
	fi, lerr := os.Lstat(managed)
	if lerr != nil {
		t.Fatalf("managed symlink missing under the override: %v", lerr)
	}
	if fi.Mode()&os.ModeSymlink == 0 {
		t.Error("managed member is not a symlink")
	}
	if target, rerr := os.Readlink(managed); rerr != nil || target != wantSrc {
		t.Errorf("readlink = %q (%v), want %q", target, rerr, wantSrc)
	}
	// ResolveMembers returns the validated symlink target for runtime use.
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers with overridden models_dir: %v", err)
	}
	if len(resolved) != 1 || resolved[0].AbsPath != wantSrc {
		t.Errorf("resolved member = %+v, want the validated target %q", resolved, wantSrc)
	}
}

func TestRemoveWithOverriddenModelsDir(t *testing.T) {
	fixture := readFixture(t)
	dir := t.TempDir()
	src := filepath.Join(dir, "story.gguf")
	if err := os.WriteFile(src, fixture, 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}

	ms, _, modelsDir := newOverrideManager(t)
	ctx := context.Background()

	set, err := ms.Import(ctx, src, ImportOptions{Copy: true})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	setDir := filepath.Join(modelsDir, "local", "story", set.Revision)
	if _, err := os.Stat(setDir); err != nil {
		t.Fatalf("imported set dir missing: %v", err)
	}

	res, err := ms.Remove(ctx, set.SetDigest)
	if err != nil {
		t.Fatalf("Remove with overridden models_dir: %v", err)
	}
	if len(res.RemovedFiles) == 0 {
		t.Error("Remove removed no files")
	}
	if _, err := os.Stat(setDir); err == nil {
		t.Error("imported set dir survived removal")
	}
	sets, err := ms.List(ctx)
	if err != nil {
		t.Fatalf("List after remove: %v", err)
	}
	if len(sets) != 0 {
		t.Errorf("List after remove = %+v, want empty", sets)
	}
}

func TestBaseDirForResolvesAgainstModelsDirOverride(t *testing.T) {
	// The critical regression: with models_dir overridden INDEPENDENTLY of
	// data_dir, baseDirFor must resolve "models/..." against the override
	// (not DataHome), so EnsureWithinRoot never rejects the set.
	base := config.PathsFromRoot(realTempDir(t))
	modelsDir := filepath.Join(realTempDir(t), "big-models")
	eff := base.ApplyOverrides(config.PathsConfig{ModelsDir: modelsDir})

	hub, err := aliases.NewHubClient("", "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	dl := &download.Client{AllowInsecureLoopback: true}
	ms := NewManager(eff, store.NewManager(eff), aliases.NewResolver(nil, hub), dl)

	abs, err := ms.baseDirFor(store.ModelSet{SetDigest: "d", BaseDir: filepath.Join("models", "local", "story", "rev1")})
	if err != nil {
		t.Fatalf("baseDirFor with models_dir override: %v", err)
	}
	if want := filepath.Join(modelsDir, "local", "story", "rev1"); abs != want {
		t.Errorf("baseDirFor = %q, want %q", abs, want)
	}

	// Default layout stays byte-identical: ModelsDir() == DataHome/models.
	def := config.PathsFromRoot(realTempDir(t))
	hub2, err := aliases.NewHubClient("", "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	msDef := NewManager(def, store.NewManager(def), aliases.NewResolver(nil, hub2), dl)
	absDef, err := msDef.baseDirFor(store.ModelSet{SetDigest: "d", BaseDir: filepath.Join("models", "local", "story", "rev1")})
	if err != nil {
		t.Fatalf("baseDirFor default layout: %v", err)
	}
	if want := filepath.Join(def.DataHome(), "models", "local", "story", "rev1"); absDef != want {
		t.Errorf("baseDirFor default = %q, want %q", absDef, want)
	}

	// A base_dir outside the models namespace is still rejected.
	if _, err := ms.baseDirFor(store.ModelSet{SetDigest: "d", BaseDir: "../escape"}); err == nil {
		t.Error("baseDirFor accepted a base_dir outside the models directory")
	}
}

// Import before the operator moves models_dir. Only the original managed
// link and its external target exist after the configuration change.
func importBeforeOverride(t *testing.T) (*Manager, store.ModelSet, string) {
	t.Helper()
	ms, paths := newTestManager(t, "", nil)
	src := filepath.Join(t.TempDir(), "old.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	set, err := ms.Import(t.Context(), src, ImportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(paths.DataHome(), set.BaseDir, set.Members[0].RelativePath)
	ms.paths = paths.ApplyOverrides(config.PathsConfig{ModelsDir: filepath.Join(t.TempDir(), "moved")})
	return ms, set, old
}

func TestInspectImportBeforeModelsDirOverride(t *testing.T) {
	ms, set, old := importBeforeOverride(t)
	check := func(want bool) {
		t.Helper()
		report, err := ms.Inspect(t.Context(), set.SetDigest)
		if err != nil {
			t.Fatal(err)
		}
		member := report.Members[0]
		if member.Status != InspectStatusOK || member.DefaultLink != want {
			t.Fatalf("default link want %t, got %+v", want, member)
		}
	}
	check(true)
	if err := os.Remove(old); err != nil {
		t.Fatal(err)
	}
	check(false)
	if err := os.Symlink(old+".other", old); err != nil {
		t.Fatal(err)
	}
	check(false)
}

func TestDefaultImportLinkRejectsRedirectedParent(t *testing.T) {
	ms, set, old := importBeforeOverride(t)
	dir := filepath.Dir(old)
	if err := os.Rename(dir, dir+".saved"); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(dir+".saved", dir); err != nil {
		t.Fatal(err)
	}
	if ms.hasDefaultLink(set, set.Members[0]) {
		t.Fatal("accepted redirected default directory")
	}
}
