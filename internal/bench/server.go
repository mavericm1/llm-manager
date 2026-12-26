package bench

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Server benchmark defaults (all overridable through ServerConfig).
const (
	// DefaultPromptTokens sizes the deterministic synthetic prompt.
	DefaultPromptTokens = 64
	// DefaultGenTokens caps each measured completion.
	DefaultGenTokens = 32
	// DefaultRuns is the number of measured iterations (median
	// aggregation).
	DefaultRuns = 3
	// DefaultWarmup is the number of unrecorded warmup completions.
	DefaultWarmup = 1

	// DefaultStartupTimeout bounds loader.Start (the cold load); the
	// production supervisor applies its own readiness deadline inside it.
	DefaultStartupTimeout = 5 * time.Minute
	// DefaultRequestTimeout bounds each measured completion.
	DefaultRequestTimeout = 10 * time.Minute
	// DefaultStopTimeout bounds the clean handle shutdown.
	DefaultStopTimeout = 30 * time.Second

	// maxSSELineBytes bounds one SSE data frame (the final llama-server
	// chunk carries the timings object).
	maxSSELineBytes = 1 << 20
	// vramProbeTimeout bounds the best-effort nvidia-smi probe.
	vramProbeTimeout = 5 * time.Second
)

// ServerConfig configures one server-API benchmark run.
type ServerConfig struct {
	// Loader starts the workload: the 1M Supervisor in production,
	// fake.Loader in tests. Required.
	Loader adapters.WorkloadLoader
	// Workload is the resolved, validated workload to benchmark.
	Workload adapters.Workload
	// ModelID overrides the "model" field sent in /v1/chat/completions
	// benchmark requests (e.g. an external adapter's translated
	// upstream_model_id). When empty, falls back to Workload.PublicModelID
	// and then "llmmgr-bench".
	ModelID string
	// ProfileName is the named runtime profile label ("" = ad-hoc CLI
	// options); recorded on the record for traceability.
	ProfileName string
	// Hardware is the host snapshot the hardware fingerprint is derived
	// from.
	Hardware hwdetect.Snapshot
	// DriverVersion recorded in the key; when empty the CUDA driver
	// version of Hardware is used.
	DriverVersion string
	// PromptTokens sizes the deterministic synthetic prompt
	// (default DefaultPromptTokens).
	PromptTokens int
	// GenTokens caps each measured completion (default
	// DefaultGenTokens).
	GenTokens int
	// Runs is the number of measured iterations (default
	// DefaultRuns); warmup runs are excluded from the recorded samples.
	Runs int
	// Warmup is the number of unrecorded warmup completions (default
	// DefaultWarmup).
	Warmup int
	// StartupTimeout bounds loader.Start (default
	// DefaultStartupTimeout).
	StartupTimeout time.Duration
	// RequestTimeout bounds each measured completion (default
	// DefaultRequestTimeout).
	RequestTimeout time.Duration
	// StopTimeout bounds the clean handle shutdown (default
	// DefaultStopTimeout).
	StopTimeout time.Duration
}

// benchmarkKey defines the same identity for measurement and cache lookup.
func (cfg ServerConfig) benchmarkKey(opts adapters.RuntimeOptions) BenchmarkKey {
	driverVersion := cfg.DriverVersion
	if driverVersion == "" {
		driverVersion = cfg.Hardware.CUDA.DriverVersion
	}

	return BenchmarkKey{
		ModelSetDigest:      cfg.Workload.ModelSet.SetDigest,
		EngineDigest:        cfg.Workload.Engine.Digest,
		ExecutableSHA256:    cfg.Workload.Engine.ExecutableSHA256,
		ProfileFingerprint:  profiles.Fingerprint(opts),
		HardwareFingerprint: HardwareFingerprint(cfg.Hardware),
		DriverVersion:       driverVersion,
		PromptTokens:        effectiveTokens(cfg.PromptTokens, DefaultPromptTokens),
		GenTokens:           effectiveTokens(cfg.GenTokens, DefaultGenTokens),
		BatchSize:           opts.BatchSize,
		ProtocolVersion:     ServerProtocolVersion,
		Method:              MethodServerAPI,
	}
}

// RunServerBenchmark measures real end-to-end user-facing performance
// through the server API of one workload (ARCHITECTURE.md §8: "Use both
// llama-bench and the real server API to distinguish kernel throughput
// from end-to-end behavior"):
//
//  1. the engine cold-starts through cfg.Loader (ColdLoadMs is the
//     wall-clock duration of Start until HealthReady),
//  2. optional warmup completions run unrecorded,
//  3. cfg.Runs measured iterations send a deterministic streaming
//     /v1/chat/completions request (stream: true, temperature 0,
//     max_tokens GenTokens, synthetic prompt sized to PromptTokens),
//     recording exact TTFT (request start → first non-empty SSE content
//     delta), end-to-end latency (→ "data: [DONE]") and throughput —
//     from the engine-reported timings when llama-server returns them,
//     else computed from the observed SSE token count and wall-clock
//     timing,
//  4. the engine process peak RSS (VmHWM from /proc/<pid>/status) and —
//     for CUDA-backend engines — a best-effort advisory peak VRAM figure
//     are sampled before the handle is stopped cleanly.
//
// The returned Record carries the median metrics across the measured
// samples plus every individual sample. The handle is stopped on every
// exit path — including context cancellation — on a detached bounded
// context, so a canceled benchmark never leaks the engine process.
func RunServerBenchmark(ctx context.Context, cfg ServerConfig) (Record, error) {
	if cfg.Loader == nil {
		return Record{}, errors.New("bench: ServerConfig.Loader is required")
	}
	if err := cfg.Workload.Validate(); err != nil {
		return Record{}, fmt.Errorf("bench: invalid workload: %w", err)
	}
	opts, err := profiles.NormalizeOptions(cfg.Workload.Options)
	if err != nil {
		return Record{}, fmt.Errorf("bench: workload options: %w", err)
	}
	key := cfg.benchmarkKey(opts)
	promptTokens, genTokens := key.PromptTokens, key.GenTokens
	runs := cfg.Runs
	if runs <= 0 {
		runs = DefaultRuns
	}
	warmup := cfg.Warmup
	if warmup < 0 {
		warmup = DefaultWarmup
	}
	startupTimeout := cfg.StartupTimeout
	if startupTimeout <= 0 {
		startupTimeout = DefaultStartupTimeout
	}
	requestTimeout := cfg.RequestTimeout
	if requestTimeout <= 0 {
		requestTimeout = DefaultRequestTimeout
	}
	stopTimeout := cfg.StopTimeout
	if stopTimeout <= 0 {
		stopTimeout = DefaultStopTimeout
	}
	if err := key.validate(); err != nil {
		return Record{}, err
	}

	// Cold load: wall-clock duration of Start until HealthReady.
	startCtx, cancelStart := context.WithTimeout(ctx, startupTimeout)
	started := time.Now()
	handle, err := cfg.Loader.Start(startCtx, cfg.Workload)
	coldLoadMs := msSince(started)
	cancelStart()
	if err != nil {
		return Record{}, fmt.Errorf("bench: start engine: %w", err)
	}

	// The handle is stopped on every exit path (success, measurement
	// failure, context cancellation) on a detached bounded context, so a
	// canceled benchmark never leaks the engine process.
	stopped := false
	var stopErr error
	stopHandle := func() {
		if stopped {
			return
		}
		stopped = true
		stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), stopTimeout)
		defer cancel()
		stopErr = handle.Stop(stopCtx)
		select {
		case <-handle.Wait():
		case <-time.After(stopTimeout):
		}
	}
	defer func() { stopHandle() }()

	endpoint := handle.Endpoint()
	modelID := cfg.ModelID
	if modelID == "" {
		modelID = benchModelID(cfg.Workload)
	}
	prompt := syntheticPrompt(promptTokens)
	client := &http.Client{}

	// Warmup: excluded from the recorded samples.
	for i := 0; i < warmup; i++ {
		if _, werr := runStreamingCompletion(ctx, client, endpoint, modelID, prompt, genTokens, requestTimeout); werr != nil {
			return Record{}, fmt.Errorf("bench: warmup completion %d: %w", i+1, werr)
		}
	}

	// Measured iterations.
	samples := make([]Metrics, 0, runs)
	for i := 0; i < runs; i++ {
		outcome, rerr := runStreamingCompletion(ctx, client, endpoint, modelID, prompt, genTokens, requestTimeout)
		if rerr != nil {
			return Record{}, fmt.Errorf("bench: measured completion %d/%d: %w", i+1, runs, rerr)
		}
		samples = append(samples, outcome.metrics(promptTokens))
	}

	// Resource sampling happens BEFORE the clean stop: /proc/<pid> is
	// gone once the engine exits. VmHWM is the all-time peak, so one
	// sample covers every run.
	peakRSS := readPeakRSSBytes(handle.PID())
	peakVRAM := uint64(0)
	if cfg.Workload.Engine.Backend == "cuda" {
		peakVRAM = samplePeakVRAMBytes(context.WithoutCancel(ctx), handle.PID())
	}
	for i := range samples {
		samples[i].ColdLoadMs = coldLoadMs
		samples[i].PeakRSSBytes = peakRSS
		samples[i].PeakVRAMBytes = peakVRAM
	}

	// Clean shutdown (idempotent; the deferred call covers error paths).
	stopHandle()
	if stopErr != nil {
		return Record{}, fmt.Errorf("bench: stop engine %s: %w", handle.ID(), stopErr)
	}

	return Record{
		Schema:        SchemaVersion,
		KeyHash:       key.KeyHash(),
		Key:           key,
		EngineName:    cfg.Workload.Engine.Name,
		EngineVariant: cfg.Workload.Engine.Variant,
		EngineBackend: cfg.Workload.Engine.Backend,
		EngineOrigin:  cfg.Workload.Engine.Origin,
		ModelRef:      modelRef(cfg.Workload.ModelSet),
		ProfileName:   cfg.ProfileName,
		Options:       opts,
		Runs:          runs,
		Metrics:       medianMetrics(samples),
		Samples:       samples,
		MeasuredAt:    time.Now().UTC().Format(time.RFC3339),
	}, nil
}

// streamOutcome is one measured streaming completion.
type streamOutcome struct {
	ttftMs  float64
	e2eMs   float64
	deltas  int
	timings *serverTimings
}

// serverTimings is the llama-server timings object returned on every
// response (the last SSE chunk of a stream): prompt/predicted token counts
// and per-second rates.
type serverTimings struct {
	PromptN            int     `json:"prompt_n"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
}

// metrics converts one observed stream into a Metrics sample. Engine-
// reported timings win when complete and valid; otherwise the rates are
// computed cleanly from the observed SSE token count and wall-clock
// timing (TTFT bounds the prefill window; end-to-end minus TTFT bounds the
// generation window, falling back to the full request window when the
// stream arrives in a single burst).
func (o streamOutcome) metrics(promptTokens int) Metrics {
	m := Metrics{
		TTFTMs:             o.ttftMs,
		EndToEndMs:         o.e2eMs,
		PromptTokensActual: promptTokens,
		GenTokensActual:    o.deltas,
	}
	if o.timings != nil &&
		o.timings.PromptN > 0 && o.timings.PromptPerSecond > 0 &&
		o.timings.PredictedN > 0 && o.timings.PredictedPerSecond > 0 {
		m.PrefillTokensPerSec = o.timings.PromptPerSecond
		m.GenTokensPerSec = o.timings.PredictedPerSecond
		m.PromptTokensActual = o.timings.PromptN
		m.GenTokensActual = o.timings.PredictedN
		return m
	}
	if o.ttftMs > 0 && promptTokens > 0 {
		m.PrefillTokensPerSec = float64(promptTokens) / (o.ttftMs / 1000)
	}
	genWindowMs := o.e2eMs - o.ttftMs
	if genWindowMs <= 0 {
		genWindowMs = o.e2eMs
	}
	if genWindowMs > 0 && o.deltas > 0 {
		m.GenTokensPerSec = float64(o.deltas) / (genWindowMs / 1000)
	}
	return m
}

// sseChunk is one llama-server / OpenAI-compatible streaming chunk: the
// content delta plus the optional llama-server timings object.
type sseChunk struct {
	Error   *json.RawMessage `json:"error"`
	Choices []struct {
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
	} `json:"choices"`
	Timings *serverTimings `json:"timings"`
}

// runStreamingCompletion sends one deterministic streaming chat completion
// and measures it: TTFT (request start → first non-empty SSE content
// delta), end-to-end latency (→ "data: [DONE]"), the observed content
// delta count and any engine-reported timings. The request honors both the
// caller's context (cancellation propagates upstream) and the per-request
// timeout.
func runStreamingCompletion(ctx context.Context, client *http.Client, endpoint, modelID, prompt string, genTokens int, timeout time.Duration) (streamOutcome, error) {
	var outcome streamOutcome
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	body, err := json.Marshal(map[string]any{
		"model":       modelID,
		"messages":    []map[string]string{{"role": "user", "content": prompt}},
		"stream":      true,
		"max_tokens":  genTokens,
		"temperature": 0,
	})
	if err != nil {
		return outcome, fmt.Errorf("bench: encode completion request: %w", err)
	}
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint+"/v1/chat/completions", strings.NewReader(string(body)))
	if err != nil {
		return outcome, fmt.Errorf("bench: build completion request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")

	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return outcome, fmt.Errorf("bench: completion request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		tail := make([]byte, 4096)
		n, _ := resp.Body.Read(tail)
		return outcome, fmt.Errorf("bench: completion returned status %d: %s",
			resp.StatusCode, strings.TrimSpace(string(tail[:n])))
	}

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), maxSSELineBytes)
	done := false
	firstSeen := false
	firstLine := true
	for scanner.Scan() {
		line := strings.TrimRight(scanner.Text(), "\r")
		if firstLine {
			line = strings.TrimPrefix(line, "\ufeff")
			firstLine = false
		}
		if event, ok := strings.CutPrefix(line, "event:"); ok && strings.TrimSpace(event) == "error" {
			return outcome, errors.New("bench: engine reported a streaming error")
		}
		if !strings.HasPrefix(line, "data:") {
			// SSE comments (": ping"), empty keep-alive lines and
			// non-data fields carry no content.
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" {
			continue
		}
		if payload == "[DONE]" {
			done = true
			break
		}
		var chunk sseChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			return outcome, fmt.Errorf("bench: malformed SSE data frame: %w", err)
		}
		// A server may signal failure after sending HTTP 200 and some
		// content. Do not expose the engine's raw diagnostic or rank the
		// partial response as a successful measurement.
		if chunk.Error != nil {
			return outcome, errors.New("bench: engine reported a streaming error")
		}
		if chunk.Timings != nil {
			outcome.timings = chunk.Timings
		}
		for _, choice := range chunk.Choices {
			if choice.Delta.Content != "" {
				outcome.deltas++
				if !firstSeen {
					firstSeen = true
					outcome.ttftMs = msSince(start)
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return outcome, fmt.Errorf("bench: read completion stream: %w", err)
	}
	if !done {
		return outcome, errors.New("bench: completion stream ended without \"data: [DONE]\"")
	}
	if !firstSeen {
		return outcome, errors.New("bench: completion stream produced no content to measure")
	}
	outcome.e2eMs = msSince(start)
	return outcome, nil
}

// syntheticPrompt builds the deterministic benchmark prompt sized to
// promptTokens: a fixed word sequence repeated verbatim, so every run of
// every host sends byte-identical input.
func syntheticPrompt(promptTokens int) string {
	return strings.Repeat("benchmark token ", promptTokens)
}

// benchModelID is the fallback model field of the benchmark completion
// request when ServerConfig.ModelID is empty.
func benchModelID(w adapters.Workload) string {
	if w.PublicModelID != "" {
		return w.PublicModelID
	}
	return "llmmgr-bench"
}

// modelRef renders the user-facing model identity of a model set.
func modelRef(set store.ModelSet) string {
	ref := set.Org + "/" + set.Repo
	if set.Quant != "" {
		ref += ":" + set.Quant
	}
	return ref
}

// readPeakRSSBytes returns the process peak resident set size from
// /proc/<pid>/status (VmHWM, reported in kB) as bytes. It is best-effort:
// an unreadable proc file (exited process, non-Linux) yields 0.
func readPeakRSSBytes(pid int) uint64 {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		if !strings.HasPrefix(line, "VmHWM:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return 0
		}
		kb, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			return 0
		}
		return kb * 1024
	}
	return 0
}

// samplePeakVRAMBytes returns a best-effort advisory GPU memory figure for
// one process via "nvidia-smi --query-compute-apps": the used memory of
// the rows matching pid, summed in MiB and converted to bytes. It is
// strictly advisory (ARCHITECTURE.md §8: free VRAM is a changing
// snapshot): any probe failure, missing nvidia-smi or non-matching row
// yields 0 and never fails the benchmark.
func samplePeakVRAMBytes(ctx context.Context, pid int) uint64 {
	probeCtx, cancel := context.WithTimeout(ctx, vramProbeTimeout)
	defer cancel()
	cmd := exec.CommandContext(probeCtx, "nvidia-smi",
		"--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return 0
	}
	var total uint64
	for _, line := range strings.Split(string(out), "\n") {
		parts := strings.Split(strings.TrimSpace(line), ",")
		if len(parts) != 2 {
			continue
		}
		rowPID, err := strconv.Atoi(strings.TrimSpace(parts[0]))
		if err != nil || rowPID != pid {
			continue
		}
		mib, err := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
		if err != nil || mib <= 0 {
			continue
		}
		total += uint64(mib * 1024 * 1024)
	}
	return total
}

// msSince returns the milliseconds elapsed since start (monotonic).
func msSince(start time.Time) float64 {
	return float64(time.Since(start)) / float64(time.Millisecond)
}
