package bench

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestStreamingBenchmarkRequiresGeneratedContent(t *testing.T) {
	const role = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n"
	const content = "data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"
	const failure = "data: {\"error\":{\"message\":\"private engine diagnostic\"}}\n\n"
	for _, tc := range []struct{ name, frames, wantError string }{
		{"heartbeat followed by content", ": ping\n\n" + role + content, ""},
		{"opening BOM before content", "\ufeff" + content, ""},
		{"opening BOM before error", "\ufeff" + failure + content, "streaming error"},
		{"opening BOM before named error", "\ufeffevent: error\ndata: {}\n\n" + content, "streaming error"},
		{"later BOM", role + "\ufeff" + failure + content, ""},
		{"double BOM", "\ufeff\ufeff" + failure + content, ""},
		{"role alone", role, "no content"},
		{"empty stream", "", "no content"},
		{"error object", failure, "error"},
		{"error after partial content", content + failure, "error"},
		{"named SSE error", content + "event: error\ndata: {\"message\":\"private engine diagnostic\"}\n\n", "error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, tc.frames+"data: [DONE]\n\n")
			}))
			defer srv.Close()
			got, err := runStreamingCompletion(t.Context(), srv.Client(), srv.URL, "model", "prompt", 8, time.Second)
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) || strings.Contains(err.Error(), "private engine diagnostic") {
					t.Fatalf("want a safe %q diagnostic, got %v", tc.wantError, err)
				}
			} else if err != nil || got.deltas != 1 || got.ttftMs <= 0 {
				t.Fatalf("expected one measured content delta: %+v %v", got, err)
			}
		})
	}
}

// testWorkload builds a minimal valid workload for the fake loader: the
// model file never exists (the fake engine never reads it), but every
// frozen contract invariant holds.
func testWorkload(t *testing.T) adapters.Workload {
	t.Helper()
	data := []byte("fake benchmark model bytes")
	sum := sha256.Sum256(data)
	digest := hex.EncodeToString(sum[:])
	w := adapters.Workload{
		ID:       "bench-test",
		ModelSet: store.ModelSet{SetDigest: digest, Org: "testorg", Repo: "benchmodel", Quant: "f32", Format: "gguf"},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "model.gguf",
			AbsPath:      filepath.Join(t.TempDir(), "model.gguf"),
			Size:         int64(len(data)),
			SHA256:       digest,
		}},
		Engine: adapters.EngineRef{
			Digest:           strings.Repeat("b", 64),
			ExecutableSHA256: strings.Repeat("c", 64),
			ExecutablePath:   "/usr/bin/true",
			Name:             "llama.cpp",
			Variant:          "cpu-generic",
			Version:          "b13449-r1",
			Adapter:          "llama-server",
			AdapterVersion:   1,
			Backend:          "cpu",
			Linkage:          adapters.LinkageFullyStatic,
			Origin:           adapters.OriginRegistry,
		},
		Options: adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
	}
	if err := w.Validate(); err != nil {
		t.Fatalf("test workload invalid: %v", err)
	}
	return w
}

// TestRunServerBenchmarkBasic drives the full server-API benchmark against
// the fake loader + fake server: cold load, TTFT, throughput, median
// aggregation over 3 runs, warmup exclusion and the clean handle stop.
func TestRunServerBenchmarkBasic(t *testing.T) {
	loader, err := fake.NewLoader(fake.LoaderConfig{
		Server: fake.ServerConfig{
			ModelID:      "bench",
			ChatReply:    "one two three four five six seven eight nine ten",
			StreamChunks: 0,
		},
		StartDelay: 5 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })

	rec, err := RunServerBenchmark(context.Background(), ServerConfig{
		Loader:       loader,
		Workload:     testWorkload(t),
		ProfileName:  "benchprofile",
		Hardware:     sampleSnapshot(),
		PromptTokens: 16,
		GenTokens:    8,
		Runs:         3,
		Warmup:       1,
	})
	if err != nil {
		t.Fatalf("RunServerBenchmark: %v", err)
	}

	// Record shape.
	if rec.Schema != SchemaVersion {
		t.Errorf("record schema = %d, want %d", rec.Schema, SchemaVersion)
	}
	if rec.KeyHash != rec.Key.KeyHash() {
		t.Error("record KeyHash does not match Key.KeyHash()")
	}
	if rec.Key.Method != MethodServerAPI {
		t.Errorf("key method = %q, want %q", rec.Key.Method, MethodServerAPI)
	}
	if rec.Key.ProtocolVersion != ServerProtocolVersion {
		t.Errorf("key protocol = %d, want %d", rec.Key.ProtocolVersion, ServerProtocolVersion)
	}
	if rec.Key.PromptTokens != 16 || rec.Key.GenTokens != 8 {
		t.Errorf("key prompt/gen = %d/%d, want 16/8", rec.Key.PromptTokens, rec.Key.GenTokens)
	}
	if rec.Key.HardwareFingerprint != HardwareFingerprint(sampleSnapshot()) {
		t.Error("key hardware fingerprint does not match the configured snapshot")
	}
	if rec.ProfileName != "benchprofile" {
		t.Errorf("profile name = %q, want %q", rec.ProfileName, "benchprofile")
	}
	if rec.ModelRef != "testorg/benchmodel:f32" {
		t.Errorf("model ref = %q, want %q", rec.ModelRef, "testorg/benchmodel:f32")
	}
	if rec.EngineName != "llama.cpp" || rec.EngineOrigin != adapters.OriginRegistry {
		t.Errorf("engine identity = %q/%q, want llama.cpp/registry", rec.EngineName, rec.EngineOrigin)
	}
	if rec.Runs != 3 || len(rec.Samples) != 3 {
		t.Errorf("runs/samples = %d/%d, want 3/3", rec.Runs, len(rec.Samples))
	}
	if _, err := time.Parse(time.RFC3339, rec.MeasuredAt); err != nil {
		t.Errorf("MeasuredAt %q is not RFC3339: %v", rec.MeasuredAt, err)
	}

	// Measured metrics.
	if rec.Metrics.ColdLoadMs <= 0 {
		t.Errorf("ColdLoadMs = %v, want > 0", rec.Metrics.ColdLoadMs)
	}
	if rec.Metrics.TTFTMs <= 0 {
		t.Errorf("TTFTMs = %v, want > 0", rec.Metrics.TTFTMs)
	}
	if rec.Metrics.EndToEndMs <= 0 {
		t.Errorf("EndToEndMs = %v, want > 0", rec.Metrics.EndToEndMs)
	}
	if rec.Metrics.GenTokensPerSec <= 0 {
		t.Errorf("GenTokensPerSec = %v, want > 0", rec.Metrics.GenTokensPerSec)
	}
	if rec.Metrics.PrefillTokensPerSec <= 0 {
		t.Errorf("PrefillTokensPerSec = %v, want > 0", rec.Metrics.PrefillTokensPerSec)
	}
	if rec.Metrics.PromptTokensActual != 16 {
		t.Errorf("PromptTokensActual = %d, want 16 (requested synthetic size)", rec.Metrics.PromptTokensActual)
	}
	// The fake engine streams 10 content chunks regardless of max_tokens.
	if rec.Metrics.GenTokensActual != 10 {
		t.Errorf("GenTokensActual = %d, want 10 (observed SSE content deltas)", rec.Metrics.GenTokensActual)
	}
	for i, s := range rec.Samples {
		if s.ColdLoadMs <= 0 || s.TTFTMs <= 0 || s.EndToEndMs <= 0 || s.GenTokensPerSec <= 0 {
			t.Errorf("sample %d = %+v, want positive cold/ttft/e2e/gen", i, s)
		}
	}

	// Median aggregation: the record metrics equal the median across the
	// recorded samples for every float field.
	wantGen := medianFloat([]float64{
		rec.Samples[0].GenTokensPerSec, rec.Samples[1].GenTokensPerSec, rec.Samples[2].GenTokensPerSec,
	})
	if rec.Metrics.GenTokensPerSec != wantGen {
		t.Errorf("median GenTokensPerSec = %v, want %v", rec.Metrics.GenTokensPerSec, wantGen)
	}
	wantTTFT := medianFloat([]float64{
		rec.Samples[0].TTFTMs, rec.Samples[1].TTFTMs, rec.Samples[2].TTFTMs,
	})
	if rec.Metrics.TTFTMs != wantTTFT {
		t.Errorf("median TTFTMs = %v, want %v", rec.Metrics.TTFTMs, wantTTFT)
	}

	// Warmup exclusion: 1 warmup + 3 measured completions were served,
	// and only the measured ones are recorded.
	handles := loader.Handles()
	if len(handles) != 1 {
		t.Fatalf("loader started %d handles, want 1", len(handles))
	}
	if got := handles[0].Server().ChatRequests(); got != 4 {
		t.Errorf("chat requests = %d, want 4 (1 warmup + 3 measured)", got)
	}

	// Clean handle stop on completion.
	if handles[0].State() != adapters.StateStopped {
		t.Errorf("handle state = %q, want %q", handles[0].State(), adapters.StateStopped)
	}
}

// TestRunServerBenchmarkContextCancellation verifies that a canceled
// benchmark fails loudly AND still stops the handle cleanly (no leaked
// engine process): the stop runs on a detached context.
func TestRunServerBenchmarkContextCancellation(t *testing.T) {
	loader, err := fake.NewLoader(fake.LoaderConfig{
		Server: fake.ServerConfig{
			ModelID:      "bench",
			ChatReply:    "one two three four five six seven eight nine ten",
			ChunkDelay:   100 * time.Millisecond, // 10 chunks ≈ 1s stream
			StreamChunks: 0,
		},
	})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(150 * time.Millisecond) // cancel mid-stream
		cancel()
	}()

	_, err = RunServerBenchmark(ctx, ServerConfig{
		Loader:       loader,
		Workload:     testWorkload(t),
		PromptTokens: 8,
		GenTokens:    4,
		Runs:         1,
		Warmup:       0,
	})
	cancel()
	if err == nil {
		t.Fatal("RunServerBenchmark succeeded despite context cancellation")
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("error = %v, want it to wrap context.Canceled", err)
	}

	handles := loader.Handles()
	if len(handles) != 1 {
		t.Fatalf("loader started %d handles, want 1", len(handles))
	}
	if handles[0].State() != adapters.StateStopped {
		t.Errorf("handle state after cancellation = %q, want %q (clean stop on a detached context)",
			handles[0].State(), adapters.StateStopped)
	}
}

// TestRunServerBenchmarkLoaderFailure verifies a failing Start propagates
// its error without panicking or leaking.
func TestRunServerBenchmarkLoaderFailure(t *testing.T) {
	loader, err := fake.NewLoader(fake.LoaderConfig{
		StartErr: errors.New("injected spawn failure"),
	})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })

	_, err = RunServerBenchmark(context.Background(), ServerConfig{
		Loader:   loader,
		Workload: testWorkload(t),
	})
	if err == nil {
		t.Fatal("RunServerBenchmark succeeded despite loader failure")
	}
	if !strings.Contains(err.Error(), "injected spawn failure") {
		t.Errorf("error = %v, want it to wrap the loader failure", err)
	}
}

// TestRunServerBenchmarkValidation verifies the config validation gates.
func TestRunServerBenchmarkValidation(t *testing.T) {
	w := testWorkload(t)
	if _, err := RunServerBenchmark(context.Background(), ServerConfig{Workload: w}); err == nil {
		t.Error("RunServerBenchmark accepted a nil loader")
	}
	loader, err := fake.NewLoader(fake.LoaderConfig{})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })

	bad := w
	bad.ID = ""
	if _, err := RunServerBenchmark(context.Background(), ServerConfig{Loader: loader, Workload: bad}); err == nil {
		t.Error("RunServerBenchmark accepted an invalid workload")
	}
}

// TestSyntheticPrompt verifies the deterministic prompt sizing.
func TestSyntheticPrompt(t *testing.T) {
	p := syntheticPrompt(4)
	if strings.Count(p, "benchmark token ") != 4 {
		t.Errorf("syntheticPrompt(4) = %q, want 4 repetitions", p)
	}
	if syntheticPrompt(4) != p {
		t.Error("syntheticPrompt is not deterministic")
	}
}

// TestStreamOutcomeMetricsFallback verifies the SSE-count + wall-clock
// fallback computation when the engine reports no timings.
func TestStreamOutcomeMetricsFallback(t *testing.T) {
	o := streamOutcome{ttftMs: 100, e2eMs: 600, deltas: 50}
	m := o.metrics(200)
	// prefill: 200 tokens / 0.1s = 2000 tok/s
	if m.PrefillTokensPerSec != 2000 {
		t.Errorf("PrefillTokensPerSec = %v, want 2000", m.PrefillTokensPerSec)
	}
	// gen: 50 tokens / (0.6s - 0.1s) = 100 tok/s
	if m.GenTokensPerSec != 100 {
		t.Errorf("GenTokensPerSec = %v, want 100", m.GenTokensPerSec)
	}
	if m.PromptTokensActual != 200 || m.GenTokensActual != 50 {
		t.Errorf("actual tokens = %d/%d, want 200/50", m.PromptTokensActual, m.GenTokensActual)
	}

	// Degenerate single-burst stream: the generation window falls back
	// to the full request window (never divides by zero).
	o = streamOutcome{ttftMs: 10, e2eMs: 10, deltas: 5}
	m = o.metrics(10)
	if m.GenTokensPerSec != 500 {
		t.Errorf("degenerate GenTokensPerSec = %v, want 500 (5 tokens / 0.01s)", m.GenTokensPerSec)
	}
}

// TestStreamOutcomeMetricsTimings verifies engine-reported timings win
// when complete and valid.
func TestStreamOutcomeMetricsTimings(t *testing.T) {
	o := streamOutcome{
		ttftMs: 100,
		e2eMs:  600,
		deltas: 50,
		timings: &serverTimings{
			PromptN:            64,
			PromptPerSecond:    640,
			PredictedN:         32,
			PredictedPerSecond: 32,
		},
	}
	m := o.metrics(64)
	if m.PrefillTokensPerSec != 640 || m.GenTokensPerSec != 32 {
		t.Errorf("timings-based rates = %v/%v, want 640/32", m.PrefillTokensPerSec, m.GenTokensPerSec)
	}
	if m.PromptTokensActual != 64 || m.GenTokensActual != 32 {
		t.Errorf("timings-based token counts = %d/%d, want 64/32", m.PromptTokensActual, m.GenTokensActual)
	}

	// Incomplete timings (zero predicted rate) fall back to the SSE
	// computation instead of publishing garbage.
	o.timings.PredictedPerSecond = 0
	m = o.metrics(64)
	if m.GenTokensPerSec == 32 {
		t.Error("incomplete timings were used; expected the SSE fallback")
	}
}
