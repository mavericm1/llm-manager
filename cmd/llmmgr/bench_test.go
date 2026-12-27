package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file is the workstream 2C CLI gate: `llmmgr bench` (both the
// llama-bench kernel method and — through the fake-loader seam — the
// server-API method) plus `llmmgr bench list` with its fingerprints and
// --json surface. The llama-bench fake is a plain executable script
// printing the realistic "llama-bench -o json" array; the implementation
// invokes it through exec.Command with explicit argv, never a shell.

// fakeLlamaBenchJSON is the realistic "llama-bench -o json" output the
// fake binary prints.
const fakeLlamaBenchJSON = `[
  {"model": "stories260K-f32.gguf", "test": "pp64", "backend": "CPU", "ngl": 0,
   "n_batch": 64, "n_prompt": 64, "n_gen": 0, "avg_ts": 123.5, "std_ts": 2.87},
  {"model": "stories260K-f32.gguf", "test": "tg32", "backend": "CPU", "ngl": 0,
   "n_batch": 32, "n_prompt": 0, "n_gen": 32, "avg_ts": 45.6, "std_ts": 0.52}
]`

// writeFakeLlamaBench writes an executable fake llama-bench binary.
func writeFakeLlamaBench(t *testing.T, dir string) string {
	t.Helper()
	script := filepath.Join(dir, "llama-bench")
	body := "#!/bin/sh\ncat <<'JSONEOF'\n" + fakeLlamaBenchJSON + "\nJSONEOF\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("write fake llama-bench: %v", err)
	}
	return script
}

// writeFakeEngineBin writes an executable stub standing in for an engine
// binary under --engine-bin (never spawned: the fake loader or
// llama-bench does the work).
func writeFakeEngineBin(t *testing.T, dir string) string {
	t.Helper()
	script := filepath.Join(dir, "engine-bin")
	if err := os.WriteFile(script, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatalf("write fake engine bin: %v", err)
	}
	return script
}

// importBenchModel imports the tracked stories fixture into the app's
// model store (the bench command measures locally available sets only).
func importBenchModel(t *testing.T, app *App) store.ModelSet {
	t.Helper()
	models, err := app.ModelManager()
	if err != nil {
		t.Fatalf("model manager: %v", err)
	}
	set, err := models.Import(context.Background(), realModelFixture(t), modelstore.ImportOptions{
		Copy: true,
		Name: "benchstories",
	})
	if err != nil {
		t.Fatalf("import model: %v", err)
	}
	return set
}

// listBenchRecords runs `bench list --json` on a fresh stdout buffer and
// decodes the records.
func listBenchRecords(t *testing.T, app *App, extraArgs ...string) []bench.Record {
	t.Helper()
	app.Stdout = &safeBuffer{}
	args := append([]string{"bench", "list", "--json"}, extraArgs...)
	if code := dispatchCLI(app, args...); code != 0 {
		t.Fatalf("bench list --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var records []bench.Record
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &records); err != nil {
		t.Fatalf("decode bench list JSON: %v\noutput: %s", err, app.Stdout.(*safeBuffer).String())
	}
	return records
}

// TestCLIBenchLlamaBenchAndList drives `llmmgr bench` through the
// llama-bench method (fake binary, hermetic) and inspects the saved
// comparable record with `bench list --json`.
func TestCLIBenchLlamaBenchAndList(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	benchBin := writeFakeLlamaBench(t, dir)
	engineBin := writeFakeEngineBin(t, dir)

	code := dispatchCLI(app, "bench", set.SetDigest,
		"--engine-bin", engineBin,
		"--llama-bench", benchBin,
		"--prompt-tokens", "64", "--gen-tokens", "32", "--runs", "3",
		"--ctx", "512", "--threads", "2")
	if code != 0 {
		t.Fatalf("bench = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{"MODEL", "ENGINE", "PROFILE FP", "HARDWARE FP", "COLD(ms)", "TTFT(ms)", "PREFILL(t/s)", "GEN(t/s)", "RSS(MiB)", "llama-bench"} {
		if !strings.Contains(out, want) {
			t.Errorf("bench table output lacks %q:\n%s", want, out)
		}
	}

	// The record persisted to the cache store and is listable.
	records := listBenchRecords(t, app)
	if len(records) != 1 {
		t.Fatalf("bench list = %d records, want 1", len(records))
	}
	rec := records[0]
	if rec.Key.Method != bench.MethodLlamaBench {
		t.Errorf("record method = %q, want %q", rec.Key.Method, bench.MethodLlamaBench)
	}
	if rec.KeyHash != rec.Key.KeyHash() {
		t.Error("record KeyHash does not match Key.KeyHash()")
	}
	if rec.Key.ModelSetDigest != set.SetDigest {
		t.Errorf("record model digest = %s, want %s", rec.Key.ModelSetDigest, set.SetDigest)
	}
	if rec.Key.PromptTokens != 64 || rec.Key.GenTokens != 32 {
		t.Errorf("record prompt/gen = %d/%d, want 64/32", rec.Key.PromptTokens, rec.Key.GenTokens)
	}
	if rec.Key.HardwareFingerprint == "" || rec.Key.ProfileFingerprint == "" {
		t.Error("record lacks hardware or profile fingerprints")
	}
	if rec.Metrics.PrefillTokensPerSec != 123.5 || rec.Metrics.GenTokensPerSec != 45.6 {
		t.Errorf("record metrics = %v/%v, want 123.5/45.6", rec.Metrics.PrefillTokensPerSec, rec.Metrics.GenTokensPerSec)
	}
	if rec.ModelRef == "" || rec.EngineName != "external" {
		t.Errorf("record identity = %q/%q, want a model ref and the external engine", rec.ModelRef, rec.EngineName)
	}

	// --model filtering: exact digest matches, non-matches return [].
	filtered := listBenchRecords(t, app, "--model", set.SetDigest)
	if len(filtered) != 1 {
		t.Errorf("bench list --model <digest> = %d records, want 1", len(filtered))
	}
	none := listBenchRecords(t, app, "--model", strings.Repeat("0", 64))
	if len(none) != 0 {
		t.Errorf("bench list --model <non-matching digest> = %d records, want 0", len(none))
	}
	byRef := listBenchRecords(t, app, "--model", "benchstories")
	if len(byRef) != 1 {
		t.Errorf("bench list --model <ref substring> = %d records, want 1", len(byRef))
	}
}

// TestCLIBenchServerAPIFakeLoader drives the server-API bench method
// through the fake-loader seam: cold load, TTFT and throughput are
// measured against the fake engine and recorded.
func TestCLIBenchServerAPIFakeLoader(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	engineBin := writeFakeEngineBin(t, dir)

	loader, err := fake.NewLoader(fake.LoaderConfig{
		Server:     fake.ServerConfig{ModelID: "bench"},
		StartDelay: 5 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })
	app.loaderOverride = loader

	code := dispatchCLI(app, "bench", set.SetDigest,
		"--engine-bin", engineBin,
		"--prompt-tokens", "16", "--gen-tokens", "8",
		"--runs", "2", "--warmup", "1",
		"--ctx", "512", "--threads", "2")
	if code != 0 {
		t.Fatalf("bench = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	records := listBenchRecords(t, app)
	if len(records) != 1 {
		t.Fatalf("bench list = %d records, want 1", len(records))
	}
	rec := records[0]
	if rec.Key.Method != bench.MethodServerAPI {
		t.Errorf("record method = %q, want %q", rec.Key.Method, bench.MethodServerAPI)
	}
	if rec.Metrics.ColdLoadMs <= 0 || rec.Metrics.TTFTMs <= 0 || rec.Metrics.GenTokensPerSec <= 0 {
		t.Errorf("record metrics = cold %v ttft %v gen %v, want all > 0",
			rec.Metrics.ColdLoadMs, rec.Metrics.TTFTMs, rec.Metrics.GenTokensPerSec)
	}
	if rec.Runs != 2 || len(rec.Samples) != 2 {
		t.Errorf("runs/samples = %d/%d, want 2/2", rec.Runs, len(rec.Samples))
	}
	// Warmup exclusion: 1 warmup + 2 measured completions.
	if got := loader.Handles()[0].Server().ChatRequests(); got != 3 {
		t.Errorf("chat requests = %d, want 3 (1 warmup + 2 measured)", got)
	}
}

// TestCLIBenchNoSave verifies --no-save keeps the record out of the
// cache store.
func TestCLIBenchNoSave(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	benchBin := writeFakeLlamaBench(t, dir)
	engineBin := writeFakeEngineBin(t, dir)

	code := dispatchCLI(app, "bench", set.SetDigest,
		"--engine-bin", engineBin,
		"--llama-bench", benchBin,
		"--no-save")
	if code != 0 {
		t.Fatalf("bench --no-save = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if records := listBenchRecords(t, app); len(records) != 0 {
		t.Errorf("bench --no-save persisted %d records, want 0", len(records))
	}
}

// TestCLIBenchJSONOutput verifies the --json surface of bench.
func TestCLIBenchJSONOutput(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	benchBin := writeFakeLlamaBench(t, dir)
	engineBin := writeFakeEngineBin(t, dir)

	code := dispatchCLI(app, "bench", set.SetDigest,
		"--engine-bin", engineBin,
		"--llama-bench", benchBin,
		"--ctx", "65536",
		"--json")
	if code != 0 {
		t.Fatalf("bench --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "trained context length") {
		t.Fatalf("expected context warning on stderr: %s", app.Stderr)
	}
	var rec bench.Record
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &rec); err != nil {
		t.Fatalf("decode bench --json output: %v\noutput: %s", err, app.Stdout.(*safeBuffer).String())
	}
	if rec.Key.Method != bench.MethodLlamaBench || rec.KeyHash == "" {
		t.Errorf("bench --json record = %+v, want a keyed llama-bench record", rec)
	}
}

// TestCLIBenchModelNotFound verifies bench never silently pulls: an
// unknown reference fails with an actionable message.
func TestCLIBenchModelNotFound(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "bench", "hf:Nope/Nope")
	if code != 1 {
		t.Errorf("bench <unknown> = %d, want 1", code)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "not available locally") {
		t.Errorf("stderr = %q, want an actionable not-found message", app.Stderr.(*safeBuffer).String())
	}
}

// TestCLIBenchValidation verifies the flag and argument gates.
func TestCLIBenchValidation(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "bench"); code != 2 {
		t.Errorf("bench without a model = %d, want 2", code)
	}
	if code := dispatchCLI(app, "bench", "a", "b"); code != 2 {
		t.Errorf("bench with two models = %d, want 2", code)
	}
	if code := dispatchCLI(app, "bench", "a", "--prompt-tokens", "0"); code != 2 {
		t.Errorf("bench --prompt-tokens 0 = %d, want 2", code)
	}
	if code := dispatchCLI(app, "bench", "a", "--gen-tokens", "0"); code != 2 {
		t.Errorf("bench --gen-tokens 0 = %d, want 2", code)
	}
	if code := dispatchCLI(app, "bench", "a", "--runs", "0"); code != 2 {
		t.Errorf("bench --runs 0 = %d, want 2", code)
	}
	if code := dispatchCLI(app, "bench", "a", "--warmup", "-1"); code != 2 {
		t.Errorf("bench --warmup -1 = %d, want 2", code)
	}
	if code := dispatchCLI(app, "bench", "list", "extra"); code != 2 {
		t.Errorf("bench list with a positional = %d, want 2", code)
	}
}

// TestCLIBenchListEmpty verifies the empty-store list message.
func TestCLIBenchListEmpty(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "bench", "list")
	if code != 0 {
		t.Fatalf("bench list = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stdout.(*safeBuffer).String(), "no benchmark records") {
		t.Errorf("stdout = %q, want the empty-store message", app.Stdout.(*safeBuffer).String())
	}
}
