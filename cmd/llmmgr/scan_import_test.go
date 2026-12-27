package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	workloads "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestImportErrorExplainsDiskShortfall(t *testing.T) {
	err := fmt.Errorf("copy shard: %w", &download.DiskSpaceError{Path: "/data/models", Required: 4 << 30, Available: 3 << 30})
	msg := importErrorMessage(err)
	for _, fragment := range []string{"/data/models", "1.00 GiB more", "4.00 GiB required", "3.00 GiB available", "--symlink"} {
		if !strings.Contains(msg, fragment) {
			t.Fatalf("missing %q in %q", fragment, msg)
		}
	}
	if got := importErrorMessage(os.ErrNotExist); got != os.ErrNotExist.Error() {
		t.Fatalf("unrelated error changed: %q", got)
	}
}

// ---------------------------------------------------------------------------
// Synthetic GGUF builder (test-local; the CLI tests own their fixtures).
// ---------------------------------------------------------------------------

// scanGGUFBuilder writes a minimal synthetic GGUF v3 file.
type scanGGUFBuilder struct {
	buf           bytes.Buffer
	kvCount       uint64
	kvCountOffset int
}

func newScanGGUF(t *testing.T, tensorCount uint64) *scanGGUFBuilder {
	t.Helper()
	b := &scanGGUFBuilder{}
	b.buf.WriteString("GGUF")
	putScanU32(b, 3)
	putScanU64(b, tensorCount)
	b.kvCountOffset = b.buf.Len()
	putScanU64(b, 0) // placeholder, patched in bytes()
	return b
}

func (b *scanGGUFBuilder) bytes() []byte {
	var x [8]byte
	binary.LittleEndian.PutUint64(x[:], b.kvCount)
	copy(b.buf.Bytes()[b.kvCountOffset:], x[:])
	return b.buf.Bytes()
}

func putScanU32(b *scanGGUFBuilder, v uint32) {
	var x [4]byte
	binary.LittleEndian.PutUint32(x[:], v)
	_, _ = b.buf.Write(x[:])
}

func putScanU64(b *scanGGUFBuilder, v uint64) {
	var x [8]byte
	binary.LittleEndian.PutUint64(x[:], v)
	_, _ = b.buf.Write(x[:])
}

func (b *scanGGUFBuilder) kvUint(key string, vt uint32, v uint64) {
	putScanU64(b, uint64(len(key)))
	_, _ = b.buf.WriteString(key)
	putScanU32(b, vt)
	switch vt {
	case 4: // uint32
		putScanU32(b, uint32(v))
	case 10: // uint64
		putScanU64(b, v)
	default:
		panic("scanGGUFBuilder: unsupported uint type")
	}
	b.kvCount++
}

// buildScanShardGGUF builds one minimal valid GGUF v3 file: architecture
// "llama", general.file_type when fileType != 0, and split.no/split.count
// when splitCount > 0 (splitNo 0-based).
func buildScanShardGGUF(t *testing.T, splitNo, splitCount uint32, fileType uint32) []byte {
	t.Helper()
	b := newScanGGUF(t, 4)
	// general.architecture = "llama" (string KV).
	s := "llama"
	putScanU64(b, uint64(len(s)))
	_, _ = b.buf.WriteString(s)
	putScanU32(b, 8) // gguf type string
	putScanU64(b, uint64(len(s)))
	_, _ = b.buf.WriteString(s)
	b.kvCount++
	if fileType != 0 {
		b.kvUint("general.file_type", 4, uint64(fileType))
	}
	if splitCount > 0 {
		b.kvUint("split.no", 4, uint64(splitNo))
		b.kvUint("split.count", 4, uint64(splitCount))
		b.kvUint("split.tensors.count", 10, 0)
	}
	return b.bytes()
}

// scanRealTempDir returns a fresh temp directory with its symlinks resolved
// (mirrors modelstore.realTempDir): on macOS t.TempDir() lives under
// /var/folders/..., a symlink to /private/var/folders/..., and ScanDirectory
// canonicalizes its root via filepath.EvalSymlinks — any test comparing scan
// output paths against temp paths must canonicalize the same way or the
// comparison fails on Darwin.
func scanRealTempDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	real, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return dir
	}
	return real
}

func writeScanFile(t *testing.T, path string, content []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// writeScanTestTree builds a small model library: a standalone Q4_K_M GGUF,
// a split 2-shard Q4_0 GGUF with an mmproj companion, an imatrix file and a
// hidden .cache directory.
func writeScanTestTree(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	writeScanFile(t, filepath.Join(root, "alpha.gguf"), buildScanShardGGUF(t, 0, 0, 15)) // Q4_K_M
	writeScanFile(t, filepath.Join(root, "beta", "Beta-Model-Q4_0-00001-of-00002.gguf"), buildScanShardGGUF(t, 0, 2, 0))
	writeScanFile(t, filepath.Join(root, "beta", "Beta-Model-Q4_0-00002-of-00002.gguf"), buildScanShardGGUF(t, 1, 2, 0))
	writeScanFile(t, filepath.Join(root, "beta", "mmproj-F16.gguf"), buildScanShardGGUF(t, 0, 0, 0))
	writeScanFile(t, filepath.Join(root, "junk", "imatrix.gguf"), []byte("calibration data"))
	writeScanFile(t, filepath.Join(root, ".cache", "hidden.gguf"), buildScanShardGGUF(t, 0, 0, 15))
	return root
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// TestScanImportDryRunJSON verifies `llmmgr import --scan <dir> --dry-run
// --json`: the discovered table is printed as JSON on stdout and NO store
// is modified.
func TestScanImportDryRunJSON(t *testing.T) {
	app := newTestApp(t)
	dir := writeScanTestTree(t)

	code := dispatchCLI(app, "import", "--scan", dir, "--dry-run", "--json")
	if code != 0 {
		t.Fatalf("scan --dry-run --json = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var scan modelstore.ScanResult
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &scan); err != nil {
		t.Fatalf("parse scan JSON: %v (output: %s)", err, app.Stdout.(*safeBuffer).String())
	}
	if len(scan.Candidates) != 2 {
		t.Fatalf("candidates = %d, want 2 (alpha + beta split group)", len(scan.Candidates))
	}
	byAlias := map[string]modelstore.ScannedCandidate{}
	for _, c := range scan.Candidates {
		byAlias[c.Alias] = c
	}
	alpha := byAlias["alpha"]
	if alpha.Quant != "Q4_K_M" || alpha.Format != "gguf" || len(alpha.ShardPaths) != 1 {
		t.Errorf("alpha candidate = %+v", alpha)
	}
	beta := byAlias["beta-model-q4_0"]
	if len(beta.ShardPaths) != 2 {
		t.Errorf("beta shards = %d, want 2", len(beta.ShardPaths))
	}
	if beta.MMProjPath == "" || !strings.HasSuffix(beta.MMProjPath, "mmproj-F16.gguf") {
		t.Errorf("beta mmproj = %q, want the auto-paired projector", beta.MMProjPath)
	}
	// Skipped: the imatrix file; .cache is never reported.
	foundImatrix := false
	for _, s := range scan.Skipped {
		if strings.HasSuffix(s.Path, "imatrix.gguf") {
			foundImatrix = true
		}
		if strings.Contains(s.Path, ".cache") {
			t.Errorf("hidden .cache content leaked into Skipped: %s", s.Path)
		}
	}
	if !foundImatrix {
		t.Errorf("imatrix file not reported as skipped: %+v", scan.Skipped)
	}
	// Dry-run touches NO store.
	doc, err := app.Stores().ModelInventory().Read(t.Context())
	if err != nil {
		t.Fatalf("read inventory: %v", err)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("dry-run modified the inventory: %d sets", len(doc.Sets))
	}
}

// TestScanImportDryRunTable verifies the human-readable dry-run table.
func TestScanImportDryRunTable(t *testing.T) {
	app := newTestApp(t)
	dir := writeScanTestTree(t)

	code := dispatchCLI(app, "import", "--scan", dir, "--dry-run")
	if code != 0 {
		t.Fatalf("scan --dry-run = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{"ALIAS", "QUANT", "SHARDS", "MMPROJ", "SIZE", "PATH", "alpha", "beta-model-q4_0", "Q4_K_M", "skipped"} {
		if !strings.Contains(out, want) {
			t.Errorf("dry-run table missing %q:\n%s", want, out)
		}
	}
}

// TestScanImportCatalog verifies `llmmgr import --scan <dir> --catalog`:
// modelInventory.json AND downloadableModels.json are both populated, and
// every catalog entry resolves exactly the way `llmmgr serve` resolves it
// (catalogModelRef → Lookup → ResolveMembers).
func TestScanImportCatalog(t *testing.T) {
	app := newTestApp(t)
	dir := writeScanTestTree(t)

	code := dispatchCLI(app, "import", "--scan", dir, "--catalog")
	if code != 0 {
		t.Fatalf("scan --catalog = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	errOut := app.Stderr.(*safeBuffer).String()
	for _, want := range []string{"[1/2] importing alpha", "[2/2] importing beta-model-q4_0", "imported 2, already-present 0, failed 0"} {
		if !strings.Contains(errOut, want) && !strings.Contains(app.Stdout.(*safeBuffer).String(), want) {
			t.Errorf("output missing %q:\nstderr: %s\nstdout: %s", want, errOut, app.Stdout.(*safeBuffer).String())
		}
	}

	// modelInventory.json: both sets published.
	invDoc, err := app.Stores().ModelInventory().Read(t.Context())
	if err != nil {
		t.Fatalf("read inventory: %v", err)
	}
	if len(invDoc.Sets) != 2 {
		t.Fatalf("inventory sets = %d, want 2", len(invDoc.Sets))
	}

	// downloadableModels.json: both entries registered, router-exposed.
	catDoc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	if len(catDoc.Models) != 2 {
		t.Fatalf("catalog entries = %d, want 2", len(catDoc.Models))
	}

	// Every catalog entry resolves exactly like serve resolves it.
	models := mustModelManager(t, app)
	for id, m := range catDoc.Models {
		if !m.RouterExposed {
			t.Errorf("catalog %s: router_exposed = false, want true", id)
		}
		if m.EnginePolicy != "auto" {
			t.Errorf("catalog %s: engine_policy = %q, want auto", id, m.EnginePolicy)
		}
		if m.Quant != strings.ToLower(m.Quant) {
			t.Errorf("catalog %s: quant %q is not lowercase", id, m.Quant)
		}
		// hf_ref must be the set's canonical source.
		var set store.ModelSet
		for _, s := range invDoc.Sets {
			if s.Source == m.HFRef {
				set = s
				break
			}
		}
		if set.SetDigest == "" {
			t.Errorf("catalog %s: hf_ref %q matches no imported set", id, m.HFRef)
			continue
		}
		// serve-resolution: catalogModelRef → Lookup → ResolveMembers.
		ref := workloads.CatalogModelRef(m)
		resolvedSet, lerr := models.Lookup(t.Context(), ref)
		if lerr != nil {
			t.Errorf("catalog %s: Lookup(%q): %v", id, ref, lerr)
			continue
		}
		if resolvedSet.SetDigest != set.SetDigest {
			t.Errorf("catalog %s: Lookup(%q) resolved %s, want %s", id, ref, resolvedSet.SetDigest, set.SetDigest)
		}
		if _, rerr := models.ResolveMembers(t.Context(), resolvedSet); rerr != nil {
			t.Errorf("catalog %s: ResolveMembers: %v", id, rerr)
		}
	}
}

// TestScanImportNestedQuantLayoutCatalog verifies the bug-report tree:
//
//	<root>/unsloth/Qwen4-35B-A3B-GGUF/<rev>/mmproj-F32.gguf
//	<root>/unsloth/Qwen4-35B-A3B-GGUF/<rev>/UD-Q4_K_XL/
//	    Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf
//
// `import --scan --catalog` discovers the split shard set as ONE candidate
// (shards never duplicated), pairs the ancestor mmproj-F32.gguf with it,
// imports the complete set (2 model shards + 1 mmproj member) and registers
// a catalog entry that resolves exactly the way `llmmgr serve` resolves it
// (catalogModelRef → Lookup → ResolveMembers).
func TestScanImportNestedQuantLayoutCatalog(t *testing.T) {
	app := newTestApp(t)
	root := scanRealTempDir(t)
	revDir := filepath.Join(root, "unsloth", "Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad")
	writeScanFile(t, filepath.Join(revDir, "mmproj-F32.gguf"), buildScanShardGGUF(t, 0, 0, 0))
	writeScanFile(t, filepath.Join(revDir, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), buildScanShardGGUF(t, 0, 2, 0))
	writeScanFile(t, filepath.Join(revDir, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"), buildScanShardGGUF(t, 1, 2, 0))

	// Dry run first: exactly one candidate with the ancestor mmproj paired.
	code := dispatchCLI(app, "import", "--scan", root, "--dry-run", "--json")
	if code != 0 {
		t.Fatalf("scan --dry-run --json = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var scan modelstore.ScanResult
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &scan); err != nil {
		t.Fatalf("parse scan JSON: %v", err)
	}
	if len(scan.Candidates) != 1 {
		t.Fatalf("candidates = %d, want 1 (the shard set is ONE model, never one per shard)", len(scan.Candidates))
	}
	cand := scan.Candidates[0]
	if cand.Alias != "qwen4-35b-a3b-ud-q4_k_xl" || cand.Quant != "Q4_K_XL" || len(cand.ShardPaths) != 2 {
		t.Errorf("candidate = %+v, want alias qwen4-35b-a3b-ud-q4_k_xl quant Q4_K_XL with 2 shards", cand)
	}
	if !strings.HasSuffix(cand.MMProjPath, "mmproj-F32.gguf") ||
		filepath.Dir(cand.MMProjPath) != revDir {
		t.Errorf("mmproj = %q, want the ancestor %s/mmproj-F32.gguf", cand.MMProjPath, revDir)
	}
	if len(scan.Skipped) != 0 {
		t.Errorf("skipped = %+v, want none (the paired projector is not skipped)", scan.Skipped)
	}

	// Real scan import with catalog registration.
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	code = dispatchCLI(app, "import", "--scan", root, "--catalog")
	if code != 0 {
		t.Fatalf("scan --catalog = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	invDoc, err := app.Stores().ModelInventory().Read(t.Context())
	if err != nil {
		t.Fatalf("read inventory: %v", err)
	}
	if len(invDoc.Sets) != 1 {
		t.Fatalf("inventory sets = %d, want 1", len(invDoc.Sets))
	}
	var set store.ModelSet
	for _, s := range invDoc.Sets {
		set = s
	}
	if len(set.Members) != 3 {
		t.Fatalf("set members = %d, want 3 (2 model shards + mmproj): %+v", len(set.Members), set.Members)
	}
	roles := map[string]int{}
	for _, mem := range set.Members {
		roles[mem.Role]++
	}
	if roles["model"] != 2 || roles["mmproj"] != 1 {
		t.Errorf("member roles = %v, want 2 model + 1 mmproj", roles)
	}

	// The catalog entry resolves exactly like serve resolves it.
	catDoc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	if len(catDoc.Models) != 1 {
		t.Fatalf("catalog entries = %d, want 1", len(catDoc.Models))
	}
	m := catDoc.Models["qwen4-35b-a3b-ud-q4_k_xl"]
	models := mustModelManager(t, app)
	ref := workloads.CatalogModelRef(m)
	resolvedSet, lerr := models.Lookup(t.Context(), ref)
	if lerr != nil {
		t.Fatalf("catalog %s: Lookup(%q): %v", m.ID, ref, lerr)
	}
	if resolvedSet.SetDigest != set.SetDigest {
		t.Errorf("Lookup(%q) resolved %s, want %s", ref, resolvedSet.SetDigest, set.SetDigest)
	}
	resolved, rerr := models.ResolveMembers(t.Context(), resolvedSet)
	if rerr != nil {
		t.Fatalf("ResolveMembers: %v", rerr)
	}
	if len(resolved) != 3 {
		t.Errorf("resolved members = %d, want 3", len(resolved))
	}
}

// TestScanImportIdempotent verifies a second scan import cleanly reports
// every set as already-present without failing.
func TestScanImportIdempotent(t *testing.T) {
	app := newTestApp(t)
	dir := writeScanTestTree(t)

	if code := dispatchCLI(app, "import", "--scan", dir); code != 0 {
		t.Fatalf("first scan import = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	app.Stderr = &safeBuffer{}
	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "import", "--scan", dir); code != 0 {
		t.Fatalf("second scan import = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "imported 0, already-present 2, failed 0") {
		t.Errorf("second run summary = %q, want 'imported 0, already-present 2, failed 0'", out)
	}
}

// TestScanImportDryRunRequiresScan verifies --dry-run without --scan is
// rejected.
func TestScanImportDryRunRequiresScan(t *testing.T) {
	app := newTestApp(t)
	f := filepath.Join(t.TempDir(), "m.gguf")
	writeScanFile(t, f, buildScanShardGGUF(t, 0, 0, 15))
	code := dispatchCLI(app, "import", "--dry-run", f)
	if code == 0 {
		t.Fatal("--dry-run without --scan must fail")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "--scan") {
		t.Errorf("stderr should mention --scan: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestSingleImportCatalog verifies --catalog on a single-file import
// registers the router-exposed entry too.
func TestSingleImportCatalog(t *testing.T) {
	app := newTestApp(t)
	f := filepath.Join(t.TempDir(), "solo.gguf")
	writeScanFile(t, f, buildScanShardGGUF(t, 0, 0, 15))

	code := dispatchCLI(app, "import", "--copy", "--alias", "solo", "--catalog", f)
	if code != 0 {
		t.Fatalf("import --catalog = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	catDoc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	m, ok := catDoc.Models["solo"]
	if !ok {
		t.Fatalf("catalog entry 'solo' missing: %+v", catDoc.Models)
	}
	if !m.RouterExposed || m.EnginePolicy != "auto" || !strings.HasPrefix(m.HFRef, "local:") {
		t.Errorf("catalog entry = %+v", m)
	}
	models := mustModelManager(t, app)
	if _, lerr := models.Lookup(t.Context(), workloads.CatalogModelRef(m)); lerr != nil {
		t.Errorf("Lookup(%q): %v", workloads.CatalogModelRef(m), lerr)
	}
}

func TestScanImportCatalogFailureDoesNotDoubleCount(t *testing.T) {
	app := newTestApp(t)
	dir := writeScanTestTree(t)

	// Corrupt downloadableModels.json so catalog registration fails after
	// each model set is imported into modelInventory.json.
	catPath := app.Paths.DownloadableModelsPath()
	if err := os.MkdirAll(filepath.Dir(catPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(catPath, []byte("{invalid-json"), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, run := range []string{"first", "second"} {
		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		code := dispatchCLI(app, "import", "--scan", "--catalog", "--json", dir)
		if code != 1 {
			t.Fatalf("%s run exit = %d, want 1; stdout=%s stderr=%s", run, code, app.Stdout.(*safeBuffer).String(), app.Stderr.(*safeBuffer).String())
		}
		var report struct {
			Imported       int                `json:"imported"`
			AlreadyPresent int                `json:"already_present"`
			Failed         int                `json:"failed"`
			Results        []scanImportResult `json:"results"`
		}
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &report); err != nil {
			t.Fatalf("%s run decode json: %v (raw=%s)", run, err, app.Stdout.(*safeBuffer).String())
		}
		if report.Imported != 0 || report.AlreadyPresent != 0 || report.Failed != 2 || len(report.Results) != 2 {
			t.Fatalf("%s run counts = imported:%d already_present:%d failed:%d results:%d, want 0/0/2/2",
				run, report.Imported, report.AlreadyPresent, report.Failed, len(report.Results))
		}
		for _, r := range report.Results {
			if r.Status != "failed" || !strings.Contains(r.Error, "catalog registration failed") {
				t.Errorf("%s run result = %+v, want failed catalog registration", run, r)
			}
		}
	}
}
