package bench

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
)

// realisticLlamaBenchJSON is the JSON array "llama-bench -o json" emits:
// one pp (prompt processing) row and one tg (text generation) row.
const realisticLlamaBenchJSON = `[
  {
    "model": "stories260K-f32.gguf",
    "size": 1185376,
    "params": "260K",
    "backend": "CPU",
    "ngl": 0,
    "n_batch": 64,
    "test": "pp64",
    "t": " 4",
    "avg_ns": 518214,
    "std_ns": 12043,
    "samples_ns": [510000, 528000, 516642],
    "avg_ts": 123.5,
    "std_ts": 2.87,
    "samples_ts": [121.5, 126.9, 123.7],
    "n_prompt": 64,
    "n_gen": 0
  },
  {
    "model": "stories260K-f32.gguf",
    "size": 1185376,
    "params": "260K",
    "backend": "CPU",
    "ngl": 0,
    "n_batch": 32,
    "test": "tg32",
    "t": " 4",
    "avg_ns": 701754,
    "std_ns": 8123,
    "samples_ns": [695000, 712000, 698263],
    "avg_ts": 45.6,
    "std_ts": 0.52,
    "samples_ts": [46.0, 44.9, 45.9],
    "n_prompt": 0,
    "n_gen": 32
  }
]`

func TestParseLlamaBenchJSON(t *testing.T) {
	rows, err := ParseLlamaBenchJSON([]byte(realisticLlamaBenchJSON))
	if err != nil {
		t.Fatalf("ParseLlamaBenchJSON: %v", err)
	}
	if len(rows) != 2 {
		t.Fatalf("parsed %d rows, want 2", len(rows))
	}
	pp, tg := rows[0], rows[1]
	if pp.Test != "pp64" || pp.NPrompt != 64 || pp.NGen != 0 {
		t.Errorf("pp row = %+v, want test=pp64 n_prompt=64 n_gen=0", pp)
	}
	if pp.AvgTS != 123.5 {
		t.Errorf("pp avg_ts = %v, want 123.5", pp.AvgTS)
	}
	if tg.Test != "tg32" || tg.NPrompt != 0 || tg.NGen != 32 {
		t.Errorf("tg row = %+v, want test=tg32 n_prompt=0 n_gen=32", tg)
	}
	if tg.AvgTS != 45.6 {
		t.Errorf("tg avg_ts = %v, want 45.6", tg.AvgTS)
	}
	if pp.Model != "stories260K-f32.gguf" || pp.Backend != "CPU" {
		t.Errorf("row identity = %q/%q, want stories260K-f32.gguf/CPU", pp.Model, pp.Backend)
	}
}

func TestParseLlamaBenchJSONMalformed(t *testing.T) {
	cases := []struct {
		name string
		data string
	}{
		{"not json", "this is not json"},
		{"object instead of array", `{"results": []}`},
		{"empty array", `[]`},
		{"row without token counts", `[{"test": "pp64", "avg_ts": 10.0}]`},
		{"row with zero avg_ts", `[{"test": "pp64", "n_prompt": 64, "avg_ts": 0}]`},
		{"row with negative avg_ts", `[{"test": "tg32", "n_gen": 32, "avg_ts": -1.5}]`},
		{"truncated array", `[{"test": "pp64"`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, err := ParseLlamaBenchJSON([]byte(c.data)); err == nil {
				t.Errorf("ParseLlamaBenchJSON(%q) succeeded, want a loud rejection", c.data)
			}
		})
	}
}

func TestBuildLlamaBenchArgs(t *testing.T) {
	// Base argv: model, prompt shape, gen cap, repetitions, JSON output.
	args, err := buildLlamaBenchArgs("/models/stories.gguf", adapters.RuntimeOptions{}, 64, 32, 3)
	if err != nil {
		t.Fatalf("buildLlamaBenchArgs: %v", err)
	}
	want := []string{"-m", "/models/stories.gguf", "-p", "64", "-n", "32", "-r", "3", "-o", "json"}
	if !reflect.DeepEqual(args, want) {
		t.Errorf("args = %v, want %v", args, want)
	}

	// Explicit runtime options contribute -t / -ngl / -fa.
	gpu := 0
	fa := true
	args, err = buildLlamaBenchArgs("/models/stories.gguf", adapters.RuntimeOptions{
		Threads:        4,
		GPULayers:      &gpu,
		FlashAttention: &fa,
	}, 64, 32, 1)
	if err != nil {
		t.Fatalf("buildLlamaBenchArgs: %v", err)
	}
	for _, pair := range [][2]string{{"-t", "4"}, {"-ngl", "0"}, {"-fa", "1"}} {
		i := indexOf(args, pair[0])
		if i < 0 || i+1 >= len(args) || args[i+1] != pair[1] {
			t.Errorf("args %v lack %s %s", args, pair[0], pair[1])
		}
	}

	// GPULayers -1 ("all layers") stays omitted: llama-bench's default
	// offload ceiling applies.
	all := -1
	args, err = buildLlamaBenchArgs("/models/stories.gguf", adapters.RuntimeOptions{GPULayers: &all}, 64, 32, 1)
	if err != nil {
		t.Fatalf("buildLlamaBenchArgs: %v", err)
	}
	if indexOf(args, "-ngl") >= 0 {
		t.Errorf("args %v contain -ngl for GPULayers=-1; expected omission", args)
	}

	// Explicit flash attention off maps to -fa 0.
	faOff := false
	args, err = buildLlamaBenchArgs("/models/stories.gguf", adapters.RuntimeOptions{FlashAttention: &faOff}, 64, 32, 1)
	if err != nil {
		t.Fatalf("buildLlamaBenchArgs: %v", err)
	}
	i := indexOf(args, "-fa")
	if i < 0 || args[i+1] != "0" {
		t.Errorf("args %v lack -fa 0", args)
	}

	// Invalid shapes are rejected loudly.
	if _, err := buildLlamaBenchArgs("", adapters.RuntimeOptions{}, 64, 32, 1); err == nil {
		t.Error("empty model path accepted")
	}
	if _, err := buildLlamaBenchArgs("/m.gguf", adapters.RuntimeOptions{}, 0, 32, 1); err == nil {
		t.Error("prompt tokens 0 accepted")
	}
	if _, err := buildLlamaBenchArgs("/m.gguf", adapters.RuntimeOptions{}, 64, 0, 1); err == nil {
		t.Error("gen tokens 0 accepted")
	}
	if _, err := buildLlamaBenchArgs("/m.gguf", adapters.RuntimeOptions{}, 64, 32, 0); err == nil {
		t.Error("repetitions 0 accepted")
	}
}

func TestRunLlamaBenchFakeBinary(t *testing.T) {
	dir := t.TempDir()
	// A fake llama-bench: an executable script printing the realistic
	// JSON array (exec.Command runs it directly — never a shell).
	script := filepath.Join(dir, "llama-bench")
	body := "#!/bin/sh\ncat <<'JSONEOF'\n" + realisticLlamaBenchJSON + "\nJSONEOF\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("write fake binary: %v", err)
	}
	modelPath := filepath.Join(dir, "stories260K-f32.gguf")
	if err := os.WriteFile(modelPath, []byte("fake gguf"), 0o644); err != nil {
		t.Fatalf("write model fixture: %v", err)
	}

	key := sampleKey()
	key.Method = MethodServerAPI // forced to llama-bench by the runner
	key.PromptTokens = 64
	key.GenTokens = 32

	gpu := 0
	rec, err := RunLlamaBench(context.Background(), script, modelPath, adapters.RuntimeOptions{
		Threads:   4,
		GPULayers: &gpu,
	}, LlamaBenchConfig{
		Key:           key,
		EngineName:    "llama.cpp",
		EngineVariant: "cpu-generic",
		EngineBackend: "cpu",
		EngineOrigin:  adapters.OriginRegistry,
		ModelRef:      "testorg/benchmodel:f32",
		ProfileName:   "benchprofile",
		Runs:          3,
	})
	if err != nil {
		t.Fatalf("RunLlamaBench: %v", err)
	}

	if rec.Key.Method != MethodLlamaBench {
		t.Errorf("key method = %q, want %q", rec.Key.Method, MethodLlamaBench)
	}
	if rec.KeyHash != rec.Key.KeyHash() {
		t.Error("record KeyHash does not match Key.KeyHash()")
	}
	if rec.Schema != SchemaVersion {
		t.Errorf("record schema = %d, want %d", rec.Schema, SchemaVersion)
	}
	if rec.Metrics.PrefillTokensPerSec != 123.5 {
		t.Errorf("PrefillTokensPerSec = %v, want 123.5", rec.Metrics.PrefillTokensPerSec)
	}
	if rec.Metrics.GenTokensPerSec != 45.6 {
		t.Errorf("GenTokensPerSec = %v, want 45.6", rec.Metrics.GenTokensPerSec)
	}
	if rec.Metrics.PromptTokensActual != 64 || rec.Metrics.GenTokensActual != 32 {
		t.Errorf("token counts = %d/%d, want 64/32", rec.Metrics.PromptTokensActual, rec.Metrics.GenTokensActual)
	}
	// llama-bench does not measure cold load, TTFT or end-to-end latency.
	if rec.Metrics.ColdLoadMs != 0 || rec.Metrics.TTFTMs != 0 || rec.Metrics.EndToEndMs != 0 {
		t.Errorf("latency metrics = %v/%v/%v, want all 0 for llama-bench",
			rec.Metrics.ColdLoadMs, rec.Metrics.TTFTMs, rec.Metrics.EndToEndMs)
	}
	if rec.Runs != 3 || len(rec.Samples) != 1 {
		t.Errorf("runs/samples = %d/%d, want 3/1", rec.Runs, len(rec.Samples))
	}
	if rec.Options.ExtraArgs != nil {
		t.Errorf("record options kept ExtraArgs %v; the pinned argv must stay explicit", rec.Options.ExtraArgs)
	}
}

func TestRunLlamaBenchFailures(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(modelPath, []byte("fake gguf"), 0o644); err != nil {
		t.Fatalf("write model fixture: %v", err)
	}
	key := sampleKey()

	// Missing binary.
	if _, err := RunLlamaBench(context.Background(), "", modelPath, adapters.RuntimeOptions{}, LlamaBenchConfig{Key: key}); err == nil {
		t.Error("empty binary path accepted")
	}
	// Relative model path rejected.
	script := filepath.Join(dir, "llama-bench")
	if err := os.WriteFile(script, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatalf("write fake binary: %v", err)
	}
	if _, err := RunLlamaBench(context.Background(), script, "relative.gguf", adapters.RuntimeOptions{}, LlamaBenchConfig{Key: key}); err == nil {
		t.Error("relative model path accepted")
	}
	// Missing model file rejected.
	if _, err := RunLlamaBench(context.Background(), script, filepath.Join(dir, "nope.gguf"), adapters.RuntimeOptions{}, LlamaBenchConfig{Key: key}); err == nil {
		t.Error("missing model file accepted")
	}
	// Failing binary surfaces its stderr tail.
	failing := filepath.Join(dir, "failing-bench")
	failingBody := "#!/bin/sh\necho 'ggml_backend: unsupported device' >&2\nexit 3\n"
	if err := os.WriteFile(failing, []byte(failingBody), 0o755); err != nil {
		t.Fatalf("write failing binary: %v", err)
	}
	_, err := RunLlamaBench(context.Background(), failing, modelPath, adapters.RuntimeOptions{}, LlamaBenchConfig{Key: key})
	if err == nil {
		t.Fatal("failing binary accepted")
	}
	if !strings.Contains(err.Error(), "unsupported device") {
		t.Errorf("error = %v, want it to carry the stderr tail", err)
	}
	// Binary emitting non-JSON output is rejected by the parser.
	garbage := filepath.Join(dir, "garbage-bench")
	if err := os.WriteFile(garbage, []byte("#!/bin/sh\necho 'not json'\n"), 0o755); err != nil {
		t.Fatalf("write garbage binary: %v", err)
	}
	if _, err := RunLlamaBench(context.Background(), garbage, modelPath, adapters.RuntimeOptions{}, LlamaBenchConfig{Key: key}); err == nil {
		t.Error("non-JSON llama-bench output accepted")
	}
}

// indexOf returns the index of s in args, or -1.
func indexOf(args []string, s string) int {
	for i, a := range args {
		if a == s {
			return i
		}
	}
	return -1
}