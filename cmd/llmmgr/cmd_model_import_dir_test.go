package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// buildTestSafetensorsFile builds one valid synthetic safetensors file: an
// 8-byte LE header length, a JSON header with a single F32 tensor and the
// raw payload bytes (same shape the modelstore tests use).
func buildTestSafetensorsFile(t *testing.T, tensorBytes int64) []byte {
	t.Helper()
	header := map[string]any{
		"model.layers.0.weight": map[string]any{
			"dtype":        "F32",
			"shape":        []int{int(tensorBytes / 4)},
			"data_offsets": []int{0, int(tensorBytes)},
		},
	}
	headerJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	var buf bytes.Buffer
	lenBuf := make([]byte, 8)
	binary.LittleEndian.PutUint64(lenBuf, uint64(len(headerJSON)))
	buf.Write(lenBuf)
	buf.Write(headerJSON)
	buf.Write(make([]byte, tensorBytes))
	return buf.Bytes()
}

// const cliTestConfigDoc = ... (kept local: the CLI tests own their fixture)
const cliTestConfigDoc = `{
  "model_type": "llama",
  "max_position_embeddings": 4096,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "hidden_size": 64,
  "torch_dtype": "bfloat16"
}`

const cliTestIndexDoc = `{
  "metadata": {"total_size": 1024},
  "weight_map": {
    "model.layers.0.weight": "model-00001-of-00002.safetensors",
    "model.layers.1.weight": "model-00002-of-00002.safetensors"
  }
}`

// writeCLITestSnapshotDir writes a complete 2-shard safetensors snapshot
// directory into a temp dir and returns its path.
func writeCLITestSnapshotDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string][]byte{
		"config.json":                      []byte(cliTestConfigDoc),
		"tokenizer.json":                   []byte(`{"version":"1.0"}`),
		"model.safetensors.index.json":     []byte(cliTestIndexDoc),
		"model-00001-of-00002.safetensors": buildTestSafetensorsFile(t, 512),
		"model-00002-of-00002.safetensors": buildTestSafetensorsFile(t, 512),
	}
	for rel, content := range files {
		if err := os.WriteFile(filepath.Join(dir, rel), content, 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}
	return dir
}

// TestImportSnapshotDirCLI exercises `llmmgr import <snapshot-dir>` end to
// end (workstream 3B): a safetensors snapshot directory imports as a
// managed-copy set, appears in list with format safetensors and is
// inspectable.
func TestImportSnapshotDirCLI(t *testing.T) {
	app := newTestApp(t)
	dir := writeCLITestSnapshotDir(t)

	code := dispatchCLI(app, "import", "--copy", "--name", "stories-st", dir)
	if code != 0 {
		t.Fatalf("import (dir) = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "imported snapshot") {
		t.Errorf("import output = %q, want it to report a snapshot import", out)
	}
	if !strings.Contains(out, "copy mode") {
		t.Errorf("import output = %q, want copy mode", out)
	}

	// list --json shows the set with format safetensors.
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "list", "--json")
	if code != 0 {
		t.Fatalf("list = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	listOut := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(listOut, "stories-st") {
		t.Errorf("list output missing the imported set: %s", listOut)
	}
	if !strings.Contains(listOut, "safetensors") {
		t.Errorf("list output missing format safetensors: %s", listOut)
	}

	// Resolve the set digest and inspect the imported set (inspect keys on
	// the digest, like the GGUF lifecycle test).
	sets, err := mustModelManager(t, app).List(t.Context())
	if err != nil {
		t.Fatalf("list sets: %v", err)
	}
	if len(sets) != 1 {
		t.Fatalf("imported sets = %d, want 1", len(sets))
	}
	if sets[0].Format != "safetensors" {
		t.Errorf("set format = %q, want safetensors", sets[0].Format)
	}
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "inspect", sets[0].SetDigest)
	if code != 0 {
		t.Fatalf("inspect = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	inspectOut := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(inspectOut, "config.json") {
		t.Errorf("inspect output missing config.json member: %s", inspectOut)
	}
}

// TestImportSnapshotDirSymlinkDefault verifies that import of a directory
// without --copy/--symlink uses the managed-symlink mode (the default).
func TestImportSnapshotDirSymlinkDefault(t *testing.T) {
	app := newTestApp(t)
	dir := writeCLITestSnapshotDir(t)

	code := dispatchCLI(app, "import", dir)
	if code != 0 {
		t.Fatalf("import (dir, default) = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "symlink mode") {
		t.Errorf("import output = %q, want symlink mode", out)
	}
}

// TestImportSnapshotDirRejectsMMProj verifies that --mmproj (a GGUF-only
// companion) is rejected for snapshot directory imports rather than
// silently dropped.
func TestImportSnapshotDirRejectsMMProj(t *testing.T) {
	app := newTestApp(t)
	dir := writeCLITestSnapshotDir(t)
	proj := filepath.Join(t.TempDir(), "mmproj.gguf")
	if err := os.WriteFile(proj, []byte("not-really-gguf"), 0o644); err != nil {
		t.Fatalf("write projector: %v", err)
	}

	code := dispatchCLI(app, "import", "--mmproj", proj, dir)
	if code == 0 {
		t.Fatal("import with --mmproj on a snapshot dir must fail")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "--mmproj") {
		t.Errorf("stderr should explain the --mmproj restriction: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestImportSnapshotDirIncompleteRejected verifies that a directory without
// a root config.json is rejected as an incomplete snapshot.
func TestImportSnapshotDirIncompleteRejected(t *testing.T) {
	app := newTestApp(t)
	dir := t.TempDir()
	// Only weights: no config.json, no tokenizer.
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buildTestSafetensorsFile(t, 512), 0o644); err != nil {
		t.Fatalf("write weights: %v", err)
	}
	code := dispatchCLI(app, "import", dir)
	if code == 0 {
		t.Fatal("import of an incomplete snapshot dir must fail")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "config.json") {
		t.Errorf("stderr should mention the missing config.json: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestImportFileStillWorksAfterDirBranch verifies the GGUF file import path
// is untouched by the directory branch.
func TestImportFileStillWorksAfterDirBranch(t *testing.T) {
	app := newTestApp(t)
	modelPath := copyModelFixture(t)

	code := dispatchCLI(app, "import", "--copy", "--name", "stories-file", modelPath)
	if code != 0 {
		t.Fatalf("import (file) = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "imported GGUF") {
		t.Errorf("import output = %q, want it to report a GGUF import", out)
	}
}
