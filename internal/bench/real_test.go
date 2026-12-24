package bench

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file is the workstream 2C real-binary gate: it drives the REAL
// Phase-0 llama-server binary (build/out/llama.cpp/*/b13449-r1/llama-server,
// gitignored — absent inside the Nix check sandbox, where the test skips
// cleanly) through the full server-API benchmark path: real cold load,
// real TTFT, real prefill/generation throughput, real peak RSS, record
// persistence and zero leaked engine leases.

// TestRealLlamaServerBench runs RunServerBenchmark against the real
// llama-server and the real stories260K fixture.
func TestRealLlamaServerBench(t *testing.T) {
	bin := findRealLlamaServerBench()
	if bin == "" {
		t.Skip("real llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	}
	modelPath := realModelFixtureBench(t)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	// Real supervisor over an isolated XDG root: the engineInventory
	// lease bookkeeping is part of the proof (zero leaked leases).
	paths := config.PathsFromRoot(t.TempDir())
	mgr := store.NewManager(paths)
	reg := adapters.NewRegistry()
	if err := llama.NewAdapter(nil).Register(reg); err != nil {
		t.Fatalf("register llama adapter: %v", err)
	}
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:    paths,
		Store:    mgr,
		Registry: reg,
	})
	if err != nil {
		t.Fatalf("new supervisor: %v", err)
	}

	w := realBenchWorkload(t, bin, modelPath)
	snap := hwdetect.Snapshot{
		OS:   "linux",
		Arch: "x86_64",
		CPU:  hwdetect.CPUInfo{ModelName: "synthetic-test-cpu", LogicalCores: 4, PhysicalCores: 4},
	}

	// The fixture is a 512-context model: 32 synthetic prompt
	// repetitions (~310 tokens) plus the 32-token generation cap fit
	// the context window with room to spare.
	rec, err := RunServerBenchmark(ctx, ServerConfig{
		Loader:       sup,
		Workload:     w,
		ProfileName:  "",
		Hardware:     snap,
		PromptTokens: 32,
		GenTokens:    32,
		Runs:         2,
		Warmup:       1,
	})
	if err != nil {
		t.Fatalf("RunServerBenchmark against the real engine: %v", err)
	}

	// Real measured metrics: everything positive.
	if rec.Metrics.ColdLoadMs <= 0 {
		t.Errorf("real ColdLoadMs = %v, want > 0", rec.Metrics.ColdLoadMs)
	}
	if rec.Metrics.TTFTMs <= 0 {
		t.Errorf("real TTFTMs = %v, want > 0", rec.Metrics.TTFTMs)
	}
	if rec.Metrics.PrefillTokensPerSec <= 0 {
		t.Errorf("real PrefillTokensPerSec = %v, want > 0", rec.Metrics.PrefillTokensPerSec)
	}
	if rec.Metrics.GenTokensPerSec <= 0 {
		t.Errorf("real GenTokensPerSec = %v, want > 0", rec.Metrics.GenTokensPerSec)
	}
	if rec.Metrics.EndToEndMs <= 0 {
		t.Errorf("real EndToEndMs = %v, want > 0", rec.Metrics.EndToEndMs)
	}
	if rec.Metrics.PeakRSSBytes == 0 {
		t.Error("real PeakRSSBytes = 0, want the sampled VmHWM of the engine process")
	}
	if len(rec.Samples) != 2 {
		t.Errorf("samples = %d, want 2", len(rec.Samples))
	}
	if rec.Key.Method != MethodServerAPI {
		t.Errorf("key method = %q, want %q", rec.Key.Method, MethodServerAPI)
	}
	t.Logf("real benchmark: cold=%.1fms ttft=%.1fms prefill=%.1ft/s gen=%.1ft/s rss=%dMiB key=%s",
		rec.Metrics.ColdLoadMs, rec.Metrics.TTFTMs,
		rec.Metrics.PrefillTokensPerSec, rec.Metrics.GenTokensPerSec,
		rec.Metrics.PeakRSSBytes/(1024*1024), shortDigestForTest(rec.KeyHash))

	// The record persists to the cache store and is retrievable through
	// the 2D optimizer seam (LatestMatching).
	st := NewStore(paths)
	if err := st.Save(ctx, rec); err != nil {
		t.Fatalf("save benchmark record: %v", err)
	}
	got, found, err := st.LatestMatching(ctx,
		w.ModelSet.SetDigest, rec.Key.HardwareFingerprint, rec.Key.ProfileFingerprint)
	if err != nil {
		t.Fatalf("LatestMatching: %v", err)
	}
	if !found {
		t.Fatal("LatestMatching did not find the saved record")
	}
	if got.KeyHash != rec.KeyHash {
		t.Errorf("LatestMatching key = %s, want %s", got.KeyHash, rec.KeyHash)
	}

	// Zero leaked engine leases: the supervised child was stopped cleanly
	// and its engineInventory lease released on reap.
	inv, err := mgr.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read engine inventory: %v", err)
	}
	if len(inv.Leases) != 0 {
		t.Errorf("leaked engine leases: %+v", inv.Leases)
	}
}

// realBenchWorkload builds the spawn-ready workload for the real engine:
// the external-binary identity (--engine-bin semantics) plus the real
// fixture model file.
func realBenchWorkload(t *testing.T, bin, modelPath string) adapters.Workload {
	t.Helper()
	st, err := os.Stat(modelPath)
	if err != nil {
		t.Fatalf("stat model fixture: %v", err)
	}
	modelDigest := sha256FileForTest(t, modelPath)
	engineDigest := sha256FileForTest(t, bin)
	setMembers := []store.FileMember{{
		Role:         "model",
		RelativePath: filepath.Base(modelPath),
		Size:         st.Size(),
		SHA256:       modelDigest,
	}}
	setDigest, err := store.ComputeSetDigest(setMembers)
	if err != nil {
		t.Fatalf("compute set digest: %v", err)
	}
	w := adapters.Workload{
		ID:       "real-bench",
		ModelSet: store.ModelSet{SetDigest: setDigest, Org: "local", Repo: "stories", Quant: "f32", Format: "gguf"},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: filepath.Base(modelPath),
			AbsPath:      modelPath,
			Size:         st.Size(),
			SHA256:       modelDigest,
		}},
		Engine: adapters.EngineRef{
			Digest:           engineDigest,
			ExecutableSHA256: engineDigest,
			ExecutablePath:   bin,
			Name:             "external",
			Version:          "external",
			Adapter:          "llama-server",
			AdapterVersion:   1,
			Linkage:          adapters.LinkageExternal,
			Origin:           adapters.OriginExternal,
		},
		Options: adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
	}
	if err := w.Validate(); err != nil {
		t.Fatalf("real bench workload invalid: %v", err)
	}
	return w
}

// findRealLlamaServerBench locates the real Phase-0 llama-server binary
// (gitignored build output; empty inside the Nix check sandbox).
func findRealLlamaServerBench() string {
	candidates := []string{
		"../../build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server",
		"../../build/out/llama.cpp/cpu-generic/b13449-r1/llama-server",
	}
	for _, rel := range candidates {
		abs, err := filepath.Abs(rel)
		if err != nil {
			continue
		}
		st, err := os.Stat(abs)
		if err != nil || st.IsDir() || st.Mode()&0o111 == 0 {
			continue
		}
		return abs
	}
	return ""
}

// realModelFixtureBench resolves the tracked tiny licensed GGUF fixture.
func realModelFixtureBench(t *testing.T) string {
	t.Helper()
	p, err := filepath.Abs("../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatalf("resolve model fixture: %v", err)
	}
	if _, err := os.Stat(p); err != nil {
		t.Fatalf("model fixture missing (testdata is tracked in git): %v", err)
	}
	return p
}

// sha256FileForTest returns the SHA-256 of a file as 64-char lowercase hex.
func sha256FileForTest(t *testing.T, path string) string {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		t.Fatalf("hash %s: %v", path, err)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// shortDigestForTest renders the first 12 hex characters for test logs.
func shortDigestForTest(d string) string {
	if len(d) <= 12 {
		return d
	}
	return d[:12]
}