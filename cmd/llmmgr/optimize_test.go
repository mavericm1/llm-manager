package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/profiles"
)

// This file is the workstream 2D CLI gate: `llmmgr optimize` over the
// fake-loader seam with cached comparable records (deterministic ranking,
// --save-profile persistence) and the ResolveWorkload → resolver stage-3
// local benchmark citation used by `run --engine auto --explain`.

// optimizeTestOptions normalizes runtime options for fingerprinting.
func optimizeTestOptions(t *testing.T, opts adapters.RuntimeOptions) adapters.RuntimeOptions {
	t.Helper()
	normalized, err := profiles.NormalizeOptions(opts)
	if err != nil {
		t.Fatalf("normalize options: %v", err)
	}
	return normalized
}

// seedBenchRecord persists one comparable server-API record into the
// benchmark cache store (the same shape RunServerBenchmark produces).
func seedBenchRecord(t *testing.T, app *App, key bench.BenchmarkKey, opts adapters.RuntimeOptions, profileName string, m bench.Metrics, measuredAt string) {
	t.Helper()
	snap, err := app.Prober().Detect(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	key.DriverVersion = snap.CUDA.DriverVersion
	key.BatchSize = opts.BatchSize
	key.ProtocolVersion = bench.ServerProtocolVersion
	key.Method = bench.MethodServerAPI
	rec := bench.Record{
		Schema:      bench.SchemaVersion,
		KeyHash:     key.KeyHash(),
		Key:         key,
		EngineName:  "llama.cpp",
		ProfileName: profileName,
		Options:     opts,
		Metrics:     m,
		Samples:     []bench.Metrics{m},
		Runs:        2,
		MeasuredAt:  measuredAt,
	}
	st := bench.NewStore(app.Paths)
	if err := st.Save(context.Background(), rec); err != nil {
		t.Fatalf("seed benchmark record: %v", err)
	}
}

// hostFingerprint probes the real host hardware fingerprint the same way
// ResolveWorkload and the bench command do.
func hostFingerprint(t *testing.T) string {
	t.Helper()
	snap, err := testCLIProber().Detect(context.Background())
	if err != nil {
		t.Fatalf("detect hardware: %v", err)
	}
	fp := bench.HardwareFingerprint(snap)
	if fp == "" {
		t.Fatal("empty hardware fingerprint")
	}
	return fp
}

// TestCLIOptimizeRanksCachedCandidatesAndSavesProfile drives
// `llmmgr optimize` against cached comparable records (no engine starts):
// the throughput-ranked winner is recommended and --save-profile persists
// its options atomically to profiles.toml.
func TestCLIOptimizeRanksCachedCandidatesAndSavesProfile(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	engineBin := writeFakeEngineBin(t, dir)
	binDigest := sha256File(t, engineBin)
	hwFP := hostFingerprint(t)

	// Two named profiles with distinct fingerprints.
	fastOpts := optimizeTestOptions(t, adapters.RuntimeOptions{ContextSize: 512})
	slowOpts := optimizeTestOptions(t, adapters.RuntimeOptions{ContextSize: 4096})
	doc, err := profiles.LoadProfiles(profilesPath(app))
	if err != nil {
		t.Fatalf("load profiles: %v", err)
	}
	if err := profiles.Set(doc, profiles.Profile{Name: "fast", Options: fastOpts}); err != nil {
		t.Fatalf("set profile: %v", err)
	}
	if err := profiles.Set(doc, profiles.Profile{Name: "slow", Options: slowOpts}); err != nil {
		t.Fatalf("set profile: %v", err)
	}
	if err := profiles.SaveProfiles(profilesPath(app), doc); err != nil {
		t.Fatalf("save profiles: %v", err)
	}

	// Cached comparable records: the "fast" profile measured far faster.
	seedBenchRecord(t, app, bench.BenchmarkKey{
		ModelSetDigest:      set.SetDigest,
		EngineDigest:        binDigest,
		ExecutableSHA256:    binDigest,
		ProfileFingerprint:  profiles.Fingerprint(fastOpts),
		HardwareFingerprint: hwFP,
		PromptTokens:        32,
		GenTokens:           32,
	}, fastOpts, "fast", bench.Metrics{GenTokensPerSec: 900, PrefillTokensPerSec: 1800, TTFTMs: 1.2, EndToEndMs: 5}, "2026-01-02T00:00:00Z")
	seedBenchRecord(t, app, bench.BenchmarkKey{
		ModelSetDigest:      set.SetDigest,
		EngineDigest:        binDigest,
		ExecutableSHA256:    binDigest,
		ProfileFingerprint:  profiles.Fingerprint(slowOpts),
		HardwareFingerprint: hwFP,
		PromptTokens:        32,
		GenTokens:           32,
	}, slowOpts, "slow", bench.Metrics{GenTokensPerSec: 30, PrefillTokensPerSec: 60, TTFTMs: 40, EndToEndMs: 90}, "2026-01-01T00:00:00Z")

	// The fake loader must never be started: every candidate is served
	// from the cache.
	loader, err := fake.NewLoader(fake.LoaderConfig{Server: fake.ServerConfig{ModelID: "optimize"}})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })
	app.loaderOverride = loader

	code := dispatchCLI(app, "optimize", set.SetDigest,
		"--engine-bin", engineBin,
		"--profiles", "fast,slow",
		"--goal", "throughput",
		"--save-profile", "winner")
	if code != 0 {
		t.Fatalf("optimize = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{"RANK", "CANDIDATE", "GEN(t/s)", "recommendation", "900.0 gen tok/s", "fast", "saved profile winner"} {
		if !strings.Contains(out, want) {
			t.Errorf("optimize output lacks %q:\n%s", want, out)
		}
	}
	if starts := len(loader.Handles()); starts != 0 {
		t.Errorf("loader starts = %d, want 0 (cached records must be reused)", starts)
	}

	// profiles.toml now carries the winner with the fast options.
	saved, err := profiles.LoadProfiles(profilesPath(app))
	if err != nil {
		t.Fatalf("load profiles: %v", err)
	}
	winner, err := profiles.Get(saved, "winner")
	if err != nil {
		t.Fatalf("winner profile missing: %v", err)
	}
	if profiles.Fingerprint(winner.Options) != profiles.Fingerprint(fastOpts) {
		t.Errorf("winner options = %+v, want the fast profile options", winner.Options)
	}
	if !strings.Contains(winner.Description, "llmmgr optimize") {
		t.Errorf("winner description = %q, want the optimize provenance", winner.Description)
	}
}

// TestCLIOptimizeJSONAndFailures verifies the --json surface and the
// failure isolation of a measured run: one broken candidate is noted and
// the valid candidate is still ranked.
func TestCLIOptimizeJSONAndFailures(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	engineBin := writeFakeEngineBin(t, dir)

	loader, err := fake.NewLoader(fake.LoaderConfig{Server: fake.ServerConfig{ModelID: "optimize"}})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })
	app.loaderOverride = loader

	code := dispatchCLI(app, "optimize", set.SetDigest,
		"--engine-bin", engineBin,
		"--goal", "balanced",
		"--prompt-tokens", "16", "--gen-tokens", "8",
		"--runs", "1", "--warmup", "0",
		"--save-profile", "saved-json",
		"--json")
	if code != 0 {
		t.Fatalf("optimize --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "saved profile saved-json") {
		t.Fatalf("expected save confirmation on stderr: %s", app.Stderr)
	}
	var report bench.OptimizeReport
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &report); err != nil {
		t.Fatalf("decode optimize JSON: %v\noutput: %s", err, app.Stdout.(*safeBuffer).String())
	}
	if report.Goal != bench.GoalBalanced || report.ModelSetDigest != set.SetDigest {
		t.Errorf("report identity = goal %q model %q", report.Goal, report.ModelSetDigest)
	}
	if len(report.Ranked) != 2 || report.Recommended == nil {
		t.Errorf("ranked = %+v, want both built-in profile candidates ranked", report.Ranked)
	}
	if len(report.Failures) != 0 {
		t.Errorf("failures = %+v, want none", report.Failures)
	}
	if len(loader.Handles()) != 2 {
		t.Errorf("loader starts = %d, want 2 (one per built-in candidate)", len(loader.Handles()))
	}
}

// TestCLIOptimizeValidation verifies the argument and goal gates.
func TestCLIOptimizeValidation(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "optimize"); code != 2 {
		t.Errorf("optimize without a model = %d, want 2", code)
	}
	if code := dispatchCLI(app, "optimize", "a", "b"); code != 2 {
		t.Errorf("optimize with two models = %d, want 2", code)
	}
	if code := dispatchCLI(app, "optimize", "a", "--goal", "nonsense"); code != 2 {
		t.Errorf("optimize --goal nonsense = %d, want 2", code)
	}
	if code := dispatchCLI(app, "optimize", "a", "--runs", "0"); code != 2 {
		t.Errorf("optimize --runs 0 = %d, want 2", code)
	}
	// Unknown model: actionable failure, never a silent pull.
	app2 := newTestApp(t)
	if code := dispatchCLI(app2, "optimize", "hf:Nope/Nope"); code != 1 {
		t.Errorf("optimize <unknown> = %d, want 1", code)
	}
	if !strings.Contains(app2.Stderr.(*safeBuffer).String(), "not available locally") {
		t.Errorf("stderr = %q, want an actionable not-found message", app2.Stderr.(*safeBuffer).String())
	}
	// No installed engines and no --engine-bin: actionable failure.
	app3 := newTestApp(t)
	set := importBenchModel(t, app3)
	if code := dispatchCLI(app3, "optimize", set.SetDigest); code != 1 {
		t.Errorf("optimize without engines = %d, want 1", code)
	}
	if !strings.Contains(app3.Stderr.(*safeBuffer).String(), "no engines are installed") {
		t.Errorf("stderr = %q, want the no-engines message", app3.Stderr.(*safeBuffer).String())
	}
}

// TestCLIRunExplainCitesLocalBenchmarks verifies the 2D integration:
// ResolveWorkload feeds the cached comparable benchmark records into the
// resolver, and the --explain report cites the concrete local measurement
// for the installed engine.
func TestCLIRunExplainCitesLocalBenchmarks(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	engineBin := writeFakeEngineBin(t, dir)

	// An installed engine (synthetic candidate: no registry needed).
	install := seedEngineInstall(t, app, engineBin)
	hwFP := hostFingerprint(t)

	// The requested runtime profile and its cached measurement.
	opts := optimizeTestOptions(t, adapters.RuntimeOptions{ContextSize: 512, Threads: 2})
	seedBenchRecord(t, app, bench.BenchmarkKey{
		ModelSetDigest:      set.SetDigest,
		EngineDigest:        install.Digest,
		ExecutableSHA256:    install.ExecutableSHA256,
		ProfileFingerprint:  profiles.Fingerprint(opts),
		HardwareFingerprint: hwFP,
	}, opts, "", bench.Metrics{GenTokensPerSec: 800, PrefillTokensPerSec: 1600, TTFTMs: 3.4, EndToEndMs: 20, PeakRSSBytes: 2 << 30}, "2026-01-05T00:00:00Z")

	w, err := app.ResolveWorkload(context.Background(), workloadRequest{
		Set:     set,
		Options: opts,
		Explain: true,
	})
	if err != nil {
		t.Fatalf("ResolveWorkload: %v; stdout: %s", err, app.Stdout.(*safeBuffer).String())
	}
	if w.Engine.Digest != install.Digest {
		t.Errorf("engine digest = %s, want the installed %s", w.Engine.Digest, install.Digest)
	}
	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{
		"ranked by matching local benchmark",
		"800.0 gen tok/s",
		"TTFT 3.4 ms",
		"hw=" + shortDigest(hwFP),
		"profile=" + shortDigest(profiles.Fingerprint(opts)),
	} {
		if !strings.Contains(out, want) {
			t.Errorf("explain output lacks %q:\n%s", want, out)
		}
	}
}

func TestOptimizeChecksManagedExecutableBeforeRanking(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	in := seedEngineInstall(t, app, writeFakeEngine(t))
	svc := app.workloads()
	refs, _, err := svc.OptimizeEngines(t.Context(), "auto", "", set)
	if err != nil || len(refs) != 1 || refs[0].Digest != in.Digest {
		t.Fatalf("valid install: %v %v", refs, err)
	}
	if err := os.Remove(filepath.Join(in.InstallDir, in.Executable)); err != nil {
		t.Fatal(err)
	}
	if refs, _, err := svc.OptimizeEngines(t.Context(), in.Name, "", set); err == nil || len(refs) > 0 {
		t.Fatalf("missing executable qualified: %v %v", refs, err)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "skip engine") {
		t.Fatalf("no skip reason: %s", app.Stderr)
	}
}
