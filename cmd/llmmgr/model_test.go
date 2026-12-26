package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// copyModelFixture copies the tracked testdata GGUF into a temp file so the
// import tests never depend on or mutate the repository fixture.
func copyModelFixture(t *testing.T) string {
	t.Helper()
	src := realModelFixture(t)
	data, err := os.ReadFile(src)
	if err != nil {
		t.Fatalf("read model fixture: %v", err)
	}
	dst := filepath.Join(t.TempDir(), "stories260K-f32.gguf")
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		t.Fatalf("write model copy: %v", err)
	}
	return dst
}

// TestImportListInspectRm exercises the local model lifecycle end to end:
// import (managed copy), list, inspect and rm.
func TestImportListInspectRm(t *testing.T) {
	app := newTestApp(t)
	modelPath := copyModelFixture(t)

	// import --copy
	code := dispatchCLI(app, "import", "--copy", "--name", "stories", "--quant", "f32", modelPath)
	if code != 0 {
		t.Fatalf("import = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "imported") {
		t.Fatalf("import output unexpected: %s", out)
	}

	// list
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "list")
	if code != 0 {
		t.Fatalf("list = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	list := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(list, "stories") {
		t.Fatalf("list missing the imported set:\n%s", list)
	}

	// Resolve the set digest for inspect/rm.
	sets, err := mustModelManager(t, app).List(t.Context())
	if err != nil {
		t.Fatalf("list sets: %v", err)
	}
	if len(sets) != 1 {
		t.Fatalf("imported sets = %d, want 1", len(sets))
	}
	digest := sets[0].SetDigest

	// inspect
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "inspect", digest)
	if code != 0 {
		t.Fatalf("inspect = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	insp := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{"set:", "members:", "model", "gguf", "stories260K-f32.gguf", "[ok]"} {
		if !strings.Contains(insp, want) {
			t.Fatalf("inspect output missing %q:\n%s", want, insp)
		}
	}

	// rm --yes
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "rm", "--yes", digest)
	if code != 0 {
		t.Fatalf("rm = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	sets, err = mustModelManager(t, app).List(t.Context())
	if err != nil {
		t.Fatalf("list after rm: %v", err)
	}
	if len(sets) != 0 {
		t.Fatalf("sets after rm = %d, want 0", len(sets))
	}
}

// TestImportSymlinkDefault verifies that import without --copy/--symlink uses
// the managed-symlink mode (the documented default).
func TestImportSymlinkDefault(t *testing.T) {
	app := newTestApp(t)
	modelPath := copyModelFixture(t)

	code := dispatchCLI(app, "import", modelPath)
	if code != 0 {
		t.Fatalf("import (default) = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stdout.(*safeBuffer).String(), "symlink") {
		t.Fatalf("expected symlink mode in output: %s", app.Stdout.(*safeBuffer).String())
	}
	sets, err := mustModelManager(t, app).List(t.Context())
	if err != nil {
		t.Fatalf("list: %v", err)
	}
	if len(sets) != 1 {
		t.Fatalf("imported sets = %d, want 1", len(sets))
	}
}

// TestImportRejectsBothFlags verifies --copy and --symlink together are a
// contradiction and are rejected.
func TestImportRejectsBothFlags(t *testing.T) {
	app := newTestApp(t)
	modelPath := copyModelFixture(t)
	code := dispatchCLI(app, "import", "--copy", "--symlink", modelPath)
	if code == 0 {
		t.Fatalf("import with both --copy and --symlink = 0, want non-zero")
	}
}

// TestRmRequiresConfirmation verifies rm prompts and honours stdin; with an
// empty (non-interactive) stdin and no --yes it aborts.
func TestRmRequiresConfirmation(t *testing.T) {
	app := newTestApp(t)
	modelPath := copyModelFixture(t)
	if code := dispatchCLI(app, "import", "--copy", modelPath); code != 0 {
		t.Fatalf("import = %d", code)
	}
	sets, _ := mustModelManager(t, app).List(t.Context())
	if len(sets) != 1 {
		t.Fatalf("sets = %d, want 1", len(sets))
	}
	// Empty stdin => the confirmation read fails => abort (non-zero).
	app.Stdin = strings.NewReader("")
	code := dispatchCLI(app, "rm", sets[0].SetDigest)
	if code == 0 {
		t.Fatalf("rm without confirmation = 0, want non-zero")
	}
	// The set must still be present.
	sets, _ = mustModelManager(t, app).List(t.Context())
	if len(sets) != 1 {
		t.Fatalf("sets after aborted rm = %d, want 1", len(sets))
	}
}

func TestInspectSizeMismatch(t *testing.T) {
	app := newTestApp(t)
	src := copyModelFixture(t)
	if dispatchCLI(app, "import", src, "--alias", "sample") != 0 {
		t.Fatal("import failed")
	}
	if err := os.Truncate(src, 1); err != nil {
		t.Fatal(err)
	}
	if dispatchCLI(app, "inspect", "sample") != 0 || !strings.Contains(app.Stdout.(*safeBuffer).String(), "[mismatch]") {
		t.Fatal("expected size mismatch")
	}
}

func TestRemovalHelpDescribesPreview(t *testing.T) {
	for _, flag := range []string{"-h", "--help"} {
		app := newTestApp(t)
		code := dispatchCLI(app, "rm", flag)
		help := app.Stderr.(*safeBuffer).String()
		if code != 0 || !strings.Contains(help, "llmmgr rm <query> [--dry-run [--json] | --yes]") {
			t.Fatalf("rm %s: exit %d, %q", flag, code, help)
		}
	}
}

func TestRemovalPreviewLeavesLinkAndInventoryIntact(t *testing.T) {
	app := newTestApp(t)
	source := copyModelFixture(t)
	if code := dispatchCLI(app, "import", source, "--alias", "tiny"); code != 0 {
		t.Fatalf("import: %d %s", code, app.Stderr)
	}
	for _, args := range [][]string{{"--json"}, {"--dry-run", "--yes"}} {
		if code := dispatchCLI(app, append([]string{"rm", "tiny"}, args...)...); code != 2 {
			t.Fatalf("rm tiny %v: %d", args, code)
		}
	}
	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "rm", "tiny", "--dry-run", "--json"); code != 0 {
		t.Fatalf("preview: %d %s", code, app.Stderr)
	}
	var preview struct {
		ManagedBytes int64 `json:"managed_bytes"`
		Files        []struct {
			Action string `json:"action"`
		} `json:"files"`
		Aliases []string `json:"aliases"`
	}
	out := app.Stdout.(*safeBuffer).String()
	if err := json.Unmarshal([]byte(out), &preview); err != nil || strings.Contains(out, source) || len(preview.Files) != 1 || preview.Files[0].Action != "unlink" || preview.ManagedBytes != 0 || len(preview.Aliases) != 1 || preview.Aliases[0] != "tiny" {
		t.Fatalf("preview: %s (%v)", out, err)
	}
	report, err := mustModelManager(t, app).Inspect(t.Context(), "tiny")
	if err != nil {
		t.Fatal(err)
	}
	target, err := os.Readlink(filepath.Join(report.BaseDir, report.Members[0].RelativePath))
	if err != nil || target != report.Members[0].SymlinkTarget {
		t.Fatalf("managed link: %q, %v", target, err)
	}
	if _, err := os.Stat(source); err != nil {
		t.Fatalf("source modified: %v", err)
	}
}
