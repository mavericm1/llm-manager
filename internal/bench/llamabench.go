package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/profiles"
)

// DefaultLlamaBenchTimeout bounds one llama-bench invocation.
const DefaultLlamaBenchTimeout = 30 * time.Minute

// LlamaBenchConfig configures the optional llama-bench kernel measurement
// and carries the record identity of the measurement.
type LlamaBenchConfig struct {
	// Key is the comparability key of the record. Its Method is forced
	// to MethodLlamaBench; every other field must be populated by the
	// caller (the workload/engine identity the kernel measurement is
	// attributed to).
	Key BenchmarkKey
	// EngineName is the engine family identifier recorded on the record.
	EngineName string
	// EngineVariant is the engine variant slug recorded on the record.
	EngineVariant string
	// EngineBackend is "cpu", "cuda", "vulkan" or "" (external).
	EngineBackend string
	// EngineOrigin is "registry", "local-build" or "external".
	EngineOrigin string
	// ModelRef is the user-facing model identity (org/repo[:quant]).
	ModelRef string
	// ProfileName is the named runtime profile label ("" = ad-hoc).
	ProfileName string
	// Runs is the llama-bench repetition count (-r) per test; llama-bench
	// averages the repetitions internally (default DefaultRuns).
	Runs int
	// Timeout bounds the llama-bench invocation (default
	// DefaultLlamaBenchTimeout).
	Timeout time.Duration
}

// LlamaBenchRow is one parsed llama-bench result row ("llama-bench -o
// json" emits one object per pp/tg test).
type LlamaBenchRow struct {
	// Model is the model file name llama-bench reports.
	Model string `json:"model"`
	// Test is the test label (e.g. "pp64", "tg32").
	Test string `json:"test"`
	// Backend is the compute backend label (e.g. "CPU", "CUDA0").
	Backend string `json:"backend"`
	// NGL is the GPU layer offload count llama-bench used.
	NGL int `json:"ngl"`
	// NBatch is the logical batch size of the test.
	NBatch int `json:"n_batch"`
	// NPrompt is the prompt token count (0 for generation-only rows).
	NPrompt int `json:"n_prompt"`
	// NGen is the generated token count (0 for prompt-only rows).
	NGen int `json:"n_gen"`
	// AvgTS is the average tokens/s across the repetitions.
	AvgTS float64 `json:"avg_ts"`
	// StdTS is the standard deviation of tokens/s.
	StdTS float64 `json:"std_ts"`
}

// ParseLlamaBenchJSON parses the JSON array emitted by
// "llama-bench -o json". It is hermetically unit-testable without a
// llama-bench binary. Malformed JSON, an empty result array, rows without
// a prompt/generation token count and non-positive avg_ts rates are
// rejected loudly.
func ParseLlamaBenchJSON(data []byte) ([]LlamaBenchRow, error) {
	var rows []LlamaBenchRow
	if err := json.Unmarshal(data, &rows); err != nil {
		return nil, fmt.Errorf("bench: parse llama-bench JSON: %w", err)
	}
	if len(rows) == 0 {
		return nil, errors.New("bench: llama-bench returned no result rows")
	}
	for i := range rows {
		if rows[i].NPrompt <= 0 && rows[i].NGen <= 0 {
			return nil, fmt.Errorf("bench: llama-bench row %d (%q) reports neither prompt nor generation tokens", i, rows[i].Test)
		}
		if rows[i].AvgTS <= 0 {
			return nil, fmt.Errorf("bench: llama-bench row %d (%q) has non-positive avg_ts %v", i, rows[i].Test, rows[i].AvgTS)
		}
	}
	return rows, nil
}

// buildLlamaBenchArgs builds the explicit, validated llama-bench argv
// (never a shell — ARCHITECTURE.md §7 step 3): the model, prompt shape,
// generation cap, repetitions and JSON output are always pinned; the
// runtime profile contributes -t (threads), -ngl (GPU layers) and -fa
// (flash attention) only when explicitly set. GPULayers -1 ("all layers")
// is omitted so llama-bench applies its own default offload ceiling.
func buildLlamaBenchArgs(modelPath string, opts adapters.RuntimeOptions, promptTokens, genTokens, runs int) ([]string, error) {
	if modelPath == "" {
		return nil, errors.New("bench: llama-bench model path is empty")
	}
	if promptTokens < 1 {
		return nil, fmt.Errorf("bench: llama-bench prompt tokens %d must be >= 1", promptTokens)
	}
	if genTokens < 1 {
		return nil, fmt.Errorf("bench: llama-bench gen tokens %d must be >= 1", genTokens)
	}
	if runs < 1 {
		return nil, fmt.Errorf("bench: llama-bench repetitions %d must be >= 1", runs)
	}
	args := []string{
		"-m", modelPath,
		"-p", strconv.Itoa(promptTokens),
		"-n", strconv.Itoa(genTokens),
		"-r", strconv.Itoa(runs),
		"-o", "json",
	}
	if opts.Threads > 0 {
		args = append(args, "-t", strconv.Itoa(opts.Threads))
	}
	if opts.GPULayers != nil && *opts.GPULayers >= 0 {
		// -1 ("all layers") stays omitted: llama-bench's own default
		// (99) is its "offload everything" ceiling.
		args = append(args, "-ngl", strconv.Itoa(*opts.GPULayers))
	}
	if opts.FlashAttention != nil {
		// llama-bench: "-fa, --flash-attn <0|1>".
		if *opts.FlashAttention {
			args = append(args, "-fa", "1")
		} else {
			args = append(args, "-fa", "0")
		}
	}
	return args, nil
}

// RunLlamaBench invokes the upstream llama-bench kernel microbenchmark
// against one model file and populates a comparable Record with
// Method "llama-bench" (ARCHITECTURE.md §8: "Use both llama-bench and the
// real server API to distinguish kernel throughput from end-to-end
// behavior").
//
// The invocation is an explicit validated argv — never "sh -c": the binary
// path, model path, prompt shape, repetition count and JSON output are
// pinned, and the normalized runtime profile contributes -t / -ngl / -fa
// only when explicitly set. The JSON rows are parsed with
// ParseLlamaBenchJSON: avg_ts of rows with n_prompt > 0 becomes
// PrefillTokensPerSec, avg_ts of rows with n_gen > 0 becomes
// GenTokensPerSec (multiple matching rows are averaged).
//
// llama-bench does not measure cold load, TTFT or end-to-end latency, so
// those fields (and the process-memory fields) stay 0 on the record.
func RunLlamaBench(ctx context.Context, benchBin, modelPath string, opts adapters.RuntimeOptions, cfg LlamaBenchConfig) (Record, error) {
	if benchBin == "" {
		return Record{}, errors.New("bench: llama-bench binary path is empty")
	}
	if err := validateLlamaBenchModelPath(modelPath); err != nil {
		return Record{}, err
	}
	normalizedOpts, err := normalizeLlamaBenchOptions(opts)
	if err != nil {
		return Record{}, err
	}
	key := cfg.Key
	key.Method = MethodLlamaBench
	if err := key.validate(); err != nil {
		return Record{}, err
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = DefaultLlamaBenchTimeout
	}

	promptTokens := key.PromptTokens
	if promptTokens <= 0 {
		promptTokens = DefaultPromptTokens
	}
	genTokens := key.GenTokens
	if genTokens <= 0 {
		genTokens = DefaultGenTokens
	}
	// llama-bench averages its -r repetitions internally into avg_ts, so
	// one invocation is one recorded sample regardless of -r.
	runs := cfg.Runs
	if runs <= 0 {
		runs = DefaultRuns
	}
	args, err := buildLlamaBenchArgs(modelPath, normalizedOpts, promptTokens, genTokens, runs)
	if err != nil {
		return Record{}, err
	}

	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(runCtx, benchBin, args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		tail := stderr.String()
		if len(tail) > 4096 {
			tail = tail[len(tail)-4096:]
		}
		return Record{}, fmt.Errorf("bench: llama-bench %s: %w (stderr tail: %s)", benchBin, err, tail)
	}

	rows, err := ParseLlamaBenchJSON(stdout.Bytes())
	if err != nil {
		return Record{}, err
	}

	var prefillSum, prefillCount float64
	var genSum, genCount float64
	for _, row := range rows {
		if row.NPrompt > 0 {
			prefillSum += row.AvgTS
			prefillCount++
		}
		if row.NGen > 0 {
			genSum += row.AvgTS
			genCount++
		}
	}
	metrics := Metrics{
		PrefillTokensPerSec: prefillSum / prefillCount,
		GenTokensPerSec:     genSum / genCount,
		PromptTokensActual:  promptTokens,
		GenTokensActual:     genTokens,
	}

	return Record{
		Schema:        SchemaVersion,
		KeyHash:       key.KeyHash(),
		Key:           key,
		EngineName:    cfg.EngineName,
		EngineVariant: cfg.EngineVariant,
		EngineBackend: cfg.EngineBackend,
		EngineOrigin:  cfg.EngineOrigin,
		ModelRef:      cfg.ModelRef,
		ProfileName:   cfg.ProfileName,
		Options:       normalizedOpts,
		Runs:          runs,
		Metrics:       metrics,
		Samples:       []Metrics{metrics},
		MeasuredAt:    time.Now().UTC().Format(time.RFC3339),
	}, nil
}

// normalizeLlamaBenchOptions shapes the runtime options for the llama-bench
// argv: KV-cache types are canonicalized and ranges validated through the
// frozen 2A normalizer, and ExtraArgs are dropped (llama-bench has no
// verbatim extra-arg surface; the pinned argv stays explicit).
func normalizeLlamaBenchOptions(opts adapters.RuntimeOptions) (adapters.RuntimeOptions, error) {
	normalized, err := profiles.NormalizeOptions(opts)
	if err != nil {
		return adapters.RuntimeOptions{}, fmt.Errorf("bench: llama-bench options: %w", err)
	}
	normalized.ExtraArgs = nil
	return normalized, nil
}

// validateLlamaBenchModelPath checks the model file: absolute, canonical,
// an existing regular file.
func validateLlamaBenchModelPath(modelPath string) error {
	if modelPath == "" {
		return errors.New("bench: llama-bench model path is empty")
	}
	if !filepath.IsAbs(modelPath) {
		return fmt.Errorf("bench: llama-bench model path %q must be absolute", modelPath)
	}
	if filepath.Clean(modelPath) != modelPath {
		return fmt.Errorf("bench: llama-bench model path %q is not canonical", modelPath)
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		return fmt.Errorf("bench: llama-bench model %q: %w", modelPath, err)
	}
	if !st.Mode().IsRegular() {
		return fmt.Errorf("bench: llama-bench model %q is not a regular file", modelPath)
	}
	return nil
}