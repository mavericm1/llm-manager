package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
)

// ---------------------------------------------------------------------------
// Hugging Face search & quant browser CLI tests (hermetic: every Hub
// interaction runs against a local httptest server).
// ---------------------------------------------------------------------------

const (
	hfTestGitOID = "abcdef0123456789abcdef0123456789abcdef01"
	hfTestLFSOID = "abababababababababababababababababababababababababababababababab"
)

// newHFTestApp returns a test App whose Hub endpoint points at the given
// server (the config validation only guards load time; the App field is the
// test seam).
func newHFTestApp(t *testing.T, srvURL string) *App {
	t.Helper()
	app := newTestApp(t)
	app.Config.Download.HFEndpoint = srvURL
	return app
}

// TestSearchHelpExit0 verifies -h/--help at any position exits 0 with the
// usage on stdout.
func TestSearchHelpExit0(t *testing.T) {
	for _, args := range [][]string{
		{"search", "--help"},
		{"search", "-h"},
		{"search", "Qwen", "--help"},
		{"search", "--limit", "5", "-h"},
	} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, args...)
			if code != 0 {
				t.Fatalf("llmmgr %s = %d, want 0; stderr: %s",
					strings.Join(args, " "), code, app.Stderr.(*safeBuffer).String())
			}
			out := app.Stdout.(*safeBuffer).String()
			if !strings.Contains(out, "usage: llmmgr search") {
				t.Errorf("stdout missing the usage header:\n%s", out)
			}
			if !strings.Contains(out, "-format") || !strings.Contains(out, "-limit") || !strings.Contains(out, "-sort") {
				t.Errorf("usage missing the search options:\n%s", out)
			}
		})
	}
}

// TestQuantsHelpExit0 verifies the quants leaf help contract.
func TestQuantsHelpExit0(t *testing.T) {
	for _, args := range [][]string{
		{"quants", "--help"},
		{"quants", "-h"},
		{"quants", "hf:TestOrg/TestRepo", "--help"},
	} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, args...)
			if code != 0 {
				t.Fatalf("llmmgr %s = %d, want 0; stderr: %s",
					strings.Join(args, " "), code, app.Stderr.(*safeBuffer).String())
			}
			out := app.Stdout.(*safeBuffer).String()
			if !strings.Contains(out, "usage: llmmgr quants") {
				t.Errorf("stdout missing the usage header:\n%s", out)
			}
		})
	}
}

// TestSearchTableAndJSON verifies the search table and --json output
// against a local Hub fixture.
func TestSearchTableAndJSON(t *testing.T) {
	body := `[
	  {"id":"TestOrg/TestRepo-GGUF","downloads":1234,"likes":56,"tags":["gguf","qwen"],"gated":false,"lastModified":"2026-12-01T00:00:00.000Z"},
	  {"id":"OtherOrg/Model","downloads":7,"likes":2,"tags":["gguf","safetensors"],"gated":"manual"}
	]`
	var sawSearch, sawFilter string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/models" {
			t.Errorf("unexpected path %q", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		q := r.URL.Query()
		sawSearch = q.Get("search")
		sawFilter = q.Get("filter")
		_, _ = fmt.Fprint(w, body)
	}))
	defer srv.Close()

	app := newHFTestApp(t, srv.URL)
	code := dispatchCLI(app, "search", "qwen", "--limit", "5")
	if code != 0 {
		t.Fatalf("search = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if sawSearch != "qwen" || sawFilter != "gguf" {
		t.Errorf("hub saw search=%q filter=%q, want qwen/gguf", sawSearch, sawFilter)
	}
	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{
		"REPO", "FORMAT", "DOWNLOADS", "LIKES", "GATED", "PULL / QUANTS REF",
		"TestOrg/TestRepo-GGUF", "gguf", "hf:TestOrg/TestRepo-GGUF",
		"OtherOrg/Model", "mixed", "manual", "hf:OtherOrg/Model",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("search table missing %q:\n%s", want, out)
		}
	}

	// --json: the machine-readable surface carries the same data.
	app2 := newHFTestApp(t, srv.URL)
	code = dispatchCLI(app2, "search", "qwen", "--json", "--format", "all")
	if code != 0 {
		t.Fatalf("search --json = %d, want 0; stderr: %s", code, app2.Stderr.(*safeBuffer).String())
	}
	var results []map[string]any
	if err := json.Unmarshal([]byte(app2.Stdout.(*safeBuffer).String()), &results); err != nil {
		t.Fatalf("search --json output is not a JSON array: %v\n%s", err, app2.Stdout.(*safeBuffer).String())
	}
	if len(results) != 2 {
		t.Fatalf("JSON results = %+v, want 2", results)
	}
	if results[0]["canonical_ref"] != "hf:TestOrg/TestRepo-GGUF" ||
		results[0]["format"] != "gguf" ||
		results[1]["gated"] != true ||
		results[1]["gated_mode"] != "manual" {
		t.Errorf("JSON results = %+v", results)
	}
}

// TestSearchInvalidUsageExit2 verifies unknown flags and a missing query
// exit 2 (flag/usage errors never reach the network).
func TestSearchInvalidUsageExit2(t *testing.T) {
	cases := [][]string{
		{"search"},                 // missing query
		{"search", "a", "b"},       // too many positionals
		{"search", "q", "--bogus"}, // unknown flag
		{"search", "--limit"},      // value flag missing its argument
	}
	for _, args := range cases {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, args...)
			if code != 2 {
				t.Fatalf("llmmgr %s = %d, want 2; stdout: %s",
					strings.Join(args, " "), code, app.Stdout.(*safeBuffer).String())
			}
		})
	}
}

// TestSearchInvalidOptionValuesExit1 verifies option values rejected by the
// aliases package surface as exit 1 (a command failure, not a usage error).
func TestSearchInvalidOptionValuesExit1(t *testing.T) {
	cases := [][]string{
		{"search", "q", "--limit", "101"},
		{"search", "q", "--limit", "-1"},
		{"search", "q", "--format", "onnx"},
		{"search", "q", "--sort", "popularity"},
	}
	for _, args := range cases {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, args...)
			if code != 1 {
				t.Fatalf("llmmgr %s = %d, want 1; stderr: %s",
					strings.Join(args, " "), code, app.Stderr.(*safeBuffer).String())
			}
		})
	}
}

// TestQuantsTableAndJSON verifies the quants table, the --json surface and
// the alias expansion against a local Hub fixture.
func TestQuantsTableAndJSON(t *testing.T) {
	treeJSON := `[
	  {"type":"file","oid":"` + hfTestGitOID + `","size":300,"path":"test-Q4_K_M.gguf"},
	  {"type":"file","oid":"` + hfTestGitOID + `","size":100,"path":"test-Q2_K.gguf"},
	  {"type":"file","oid":"` + hfTestGitOID + `","size":10,"path":"dflash/head.gguf"},
   {"type":"file","oid":"` + hfTestGitOID + `","size":50,"path":"mmproj-F16.gguf","lfs":{"oid":"` + hfTestLFSOID + `","size":50}}
	]`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/TestOrg/TestRepo/revision/main":
			_, _ = fmt.Fprintf(w, `{"sha":%q}`, testCommit40)
		case "/api/models/TestOrg/TestRepo/tree/" + testCommit40:
			_, _ = fmt.Fprint(w, treeJSON)
		default:
			t.Errorf("unexpected request path %q", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	newAppWithAlias := func() *App {
		app := newHFTestApp(t, srv.URL)
		app.Aliases = &config.Aliases{
			Schema: config.SchemaVersion,
			Entries: map[string]config.AliasEntry{
				"tiny": {HFRef: "hf:TestOrg/TestRepo"},
			},
		}
		return app
	}

	// Table output via an alias.
	app := newAppWithAlias()
	code := dispatchCLI(app, "quants", "tiny")
	if code != 0 {
		t.Fatalf("quants = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{
		"repo:    TestOrg/TestRepo",
		"commit:  " + testCommit40[:12],
		"format:  gguf",
		"QUANT", "SHARDS", "SIZE", "HOST FIT", "REF",
		"Q2_K", "Q4_K_M",
		"hf:TestOrg/TestRepo:Q2_K", "hf:TestOrg/TestRepo:Q4_K_M",
		"VISION PROJECTORS (mmproj)", "mmproj-F16.gguf",
		"OPTIONAL COMPANIONS", "dflash/head.gguf",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("quants table missing %q:\n%s", want, out)
		}
	}
	// Deterministic order: smaller total first.
	if strings.Index(out, "Q2_K") > strings.Index(out, "Q4_K_M") {
		t.Errorf("quants are not sorted by size ascending:\n%s", out)
	}
	// The HOST FIT column carries a valid advisory label.
	validFit := map[string]bool{"vram": true, "ram": true, "tight": true, "no": true, "unknown": true}
	foundFit := false
	for _, line := range strings.Split(out, "\n") {
		for label := range validFit {
			if strings.Contains(line, " "+label+" ") || strings.HasSuffix(line, " "+label) {
				foundFit = true
			}
		}
	}
	if !foundFit {
		t.Errorf("quants table carries no HOST FIT label:\n%s", out)
	}

	// --json: report + host evidence + per-quant fit labels.
	app2 := newAppWithAlias()
	code = dispatchCLI(app2, "quants", "hf:TestOrg/TestRepo", "--json")
	if code != 0 {
		t.Fatalf("quants --json = %d, want 0; stderr: %s", code, app2.Stderr.(*safeBuffer).String())
	}
	var doc map[string]any
	if err := json.Unmarshal([]byte(app2.Stdout.(*safeBuffer).String()), &doc); err != nil {
		t.Fatalf("quants --json output is not JSON: %v\n%s", err, app2.Stdout.(*safeBuffer).String())
	}
	if doc["input_spelling"] != "hf:TestOrg/TestRepo" ||
		doc["resolved_commit"] != testCommit40 ||
		doc["format"] != "gguf" {
		t.Errorf("quants JSON report = %+v", doc)
	}
	quants, _ := doc["quants"].([]any)
	fits, _ := doc["host_fit"].([]any)
	if len(quants) != 2 || len(fits) != 2 {
		t.Errorf("quants/host_fit lengths = %d/%d, want 2/2", len(quants), len(fits))
	}
	if _, ok := doc["host"].(map[string]any); !ok {
		t.Errorf("quants JSON missing the host evidence: %+v", doc)
	}
	if c, _ := doc["companions"].([]any); len(c) != 1 {
		t.Errorf("companions = %v", c)
	}
	projectors, _ := doc["projectors"].([]any)
	if len(projectors) != 1 {
		t.Errorf("projectors = %+v, want 1", doc["projectors"])
	}
}

// TestQuantsInvalidUsageExit2 verifies unknown flags and a missing
// reference exit 2.
func TestQuantsInvalidUsageExit2(t *testing.T) {
	cases := [][]string{
		{"quants"},                      // missing reference
		{"quants", "a", "b"},            // too many positionals
		{"quants", "hf:o/r", "--bogus"}, // unknown flag
	}
	for _, args := range cases {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, args...)
			if code != 2 {
				t.Fatalf("llmmgr %s = %d, want 2; stdout: %s",
					strings.Join(args, " "), code, app.Stdout.(*safeBuffer).String())
			}
		})
	}
}

// TestHostFitTag unit-tests the advisory HOST FIT decision table:
// vram / ram / tight / no / unknown (memory unknown is never guessed).
func TestHostFitTag(t *testing.T) {
	t.Parallel()
	const gib = 1 << 30 // untyped: usable as both int64 (total) and uint64 (memory)
	cases := []struct {
		name       string
		totalBytes int64
		gpuVRAM    uint64
		hostRAM    uint64
		want       string
	}{
		{"memory unknown", 100, 0, 0, "unknown"},
		{"memory unknown despite a GPU", 100, gib, 0, "unknown"},
		{"fits 90% of GPU VRAM", 8 * gib, 10 * gib, 32 * gib, "vram"},
		{"VRAM boundary is inclusive", 9 * gib, 10 * gib, 32 * gib, "vram"},
		{"just above VRAM budget falls to RAM", 10 * gib, 10 * gib, 32 * gib, "ram"},
		{"within 85% of RAM", 20 * gib, 10 * gib, 32 * gib, "ram"},
		{"between 85% and 100% of RAM is tight", 30 * gib, 10 * gib, 32 * gib, "tight"},
		{"RAM boundary is inclusive", 32 * gib, 10 * gib, 32 * gib, "tight"},
		{"beyond RAM is no", 40 * gib, 10 * gib, 32 * gib, "no"},
		{"no GPU uses the RAM ladder", 8 * gib, 0, 32 * gib, "ram"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := hostFitTag(tc.totalBytes, tc.gpuVRAM, tc.hostRAM); got != tc.want {
				t.Errorf("hostFitTag(%d, %d, %d) = %q, want %q",
					tc.totalBytes, tc.gpuVRAM, tc.hostRAM, got, tc.want)
			}
		})
	}
}

// TestHumanBytes unit-tests the byte formatter.
func TestHumanBytes(t *testing.T) {
	t.Parallel()
	cases := []struct {
		in   int64
		want string
	}{
		{0, "0 B"},
		{512, "512 B"},
		{1024, "1.0 KiB"},
		{1536, "1.5 KiB"},
		{1 << 20, "1.0 MiB"},
		{1 << 30, "1.0 GiB"},
		{3 * (1 << 30), "3.0 GiB"},
		{-5, "-5 B"},
	}
	for _, tc := range cases {
		if got := humanBytes(tc.in); got != tc.want {
			t.Errorf("humanBytes(%d) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// TestShortCommitSHA verifies the pinned-commit short form.
func TestShortCommitSHA(t *testing.T) {
	t.Parallel()
	if got := shortCommitSHA(testCommit40); got != testCommit40[:12] {
		t.Errorf("shortCommitSHA = %q, want %q", got, testCommit40[:12])
	}
	if got := shortCommitSHA("abc"); got != "abc" {
		t.Errorf("shortCommitSHA(short) = %q, want the input verbatim", got)
	}
}

func TestPromptCompanions(t *testing.T) {
	files := []aliases.FileSummary{{RelativePath: "dflash/a.gguf", Size: 100}, {RelativePath: "mtp.gguf", Size: 200}}
	for input, want := range map[string]string{"all\n": "dflash/a.gguf mtp.gguf", "\n": "", "2,1 2\n": "mtp.gguf dflash/a.gguf", "0\n1\n": "dflash/a.gguf"} {
		app := newTestApp(t)
		app.Stdin = strings.NewReader(input)
		got, err := promptCompanions(app, files)
		if err != nil || strings.Join(got, " ") != want {
			t.Errorf("choice %q: %v %v", input, got, err)
		}
		if out := app.Stderr.(*safeBuffer).String(); !strings.Contains(out, "dflash/a.gguf") || !strings.Contains(out, "mtp.gguf") {
			t.Fatalf("missing offer: %s", out)
		}
	}
}
