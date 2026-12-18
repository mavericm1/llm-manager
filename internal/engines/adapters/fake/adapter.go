package fake

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
)

// Compile-time proof that Adapter satisfies the frozen contract.
var _ adapters.Adapter = (*Adapter)(nil)

// AdapterConfig configures the fake adapter.
type AdapterConfig struct {
	// Capabilities is the capability record reported by Capabilities().
	// Empty Formats default to ["gguf"]; empty Endpoints default to the
	// full frozen endpoint set.
	Capabilities adapters.Capabilities
	// HTTPClient is the client used by HealthCheck (nil → a client with
	// a 5s timeout).
	HTTPClient *http.Client
}

// Adapter is a fake adapters.Adapter: configurable capabilities,
// deterministic argv construction, health polling against a fake engine
// server, and ParseError patterns covering every frozen ErrorClass.
type Adapter struct {
	caps   adapters.Capabilities
	client *http.Client
}

// NewAdapter returns a fake adapter with the given configuration.
func NewAdapter(cfg AdapterConfig) *Adapter {
	caps := cfg.Capabilities
	if len(caps.Formats) == 0 {
		caps.Formats = []string{"gguf"}
	}
	if len(caps.Endpoints) == 0 {
		caps.Endpoints = append([]adapters.Endpoint(nil), adapters.AllEndpoints...)
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	return &Adapter{caps: caps, client: client}
}

// DefaultCapabilities returns a fully capable fake engine capability record
// (gguf, all endpoints, every feature supported, architectures unknown).
func DefaultCapabilities() adapters.Capabilities {
	return adapters.Capabilities{
		Formats:                []string{"gguf"},
		Architectures:          nil, // unknown: never assume compatibility
		Backends:               []string{"cpu", "cuda", "vulkan"},
		Endpoints:              append([]adapters.Endpoint(nil), adapters.AllEndpoints...),
		SupportsVision:         true,
		SupportsEmbeddings:     true,
		SupportsFlashAttention: true,
		SupportsKVCacheQuant:   true,
		SupportsStreaming:      true,
		SupportsGPULayers:      true,
	}
}

// Name implements adapters.Adapter.
func (*Adapter) Name() string { return "fake" }

// Version implements adapters.Adapter.
func (*Adapter) Version() int { return 1 }

// Capabilities implements adapters.Adapter: the configured capability
// record for the selected engine build.
func (a *Adapter) Capabilities(_ adapters.EngineRef) adapters.Capabilities {
	return a.caps
}

// BuildCmd implements adapters.Adapter: it validates the workload, then
// translates it into a deterministic fake-engine argv with an explicit
// sanitized environment (never the inherited one — no secrets, no loader
// overrides; ARCHITECTURE.md §7 step 3).
func (a *Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	if err := w.Validate(); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("fake adapter: invalid workload: %w", err)
	}
	if strings.TrimSpace(host) == "" {
		return adapters.CmdSpec{}, errors.New("fake adapter: host is empty")
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("fake adapter: port %d out of range", port)
	}
	primary, err := w.PrimaryWeightsPath()
	if err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("fake adapter: %w", err)
	}

	args := []string{
		"--host", host,
		"--port", strconv.Itoa(port),
		"--model", primary,
	}
	o := &w.Options
	if o.ContextSize > 0 {
		args = append(args, "--ctx", strconv.Itoa(o.ContextSize))
	}
	if o.Threads > 0 {
		args = append(args, "--threads", strconv.Itoa(o.Threads))
	}
	if o.GPULayers != nil {
		args = append(args, "--n-gpu-layers", strconv.Itoa(*o.GPULayers))
	}
	if o.ParallelSlots > 0 {
		args = append(args, "--parallel", strconv.Itoa(o.ParallelSlots))
	}
	if o.BatchSize > 0 {
		args = append(args, "--batch-size", strconv.Itoa(o.BatchSize))
	}
	if o.FlashAttention != nil && *o.FlashAttention {
		args = append(args, "--flash-attn")
	}
	if o.KVCacheTypeK != "" {
		args = append(args, "--cache-type-k", o.KVCacheTypeK)
	}
	if o.KVCacheTypeV != "" {
		args = append(args, "--cache-type-v", o.KVCacheTypeV)
	}
	if o.Embeddings {
		args = append(args, "--embeddings")
	}
	if o.Vision {
		if mmproj, ok := w.MMProjPath(); ok {
			args = append(args, "--mmproj", mmproj)
		}
	}
	args = append(args, o.ExtraArgs...)

	return adapters.CmdSpec{
		Executable: w.Engine.ExecutablePath,
		Args:       args,
		Env: []string{
			"PATH=/usr/bin:/bin",
			"LANG=C.UTF-8",
			"LC_ALL=C.UTF-8",
			"LLMMGR_FAKE=1",
		},
		WorkDir: filepath.Dir(primary),
	}, nil
}

// HealthCheck implements adapters.Adapter: it GETs <endpoint>/health and
// maps 200 → ready, 503 "loading" → loading, everything else (including
// transport errors and context cancellation) → terminal failure.
func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	url := strings.TrimSuffix(endpoint, "/") + "/health"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "invalid health endpoint: " + err.Error(),
			Err:     err,
		}
	}
	resp, err := a.client.Do(req)
	if err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "health probe failed: " + err.Error(),
			Err:     err,
		}
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	text := strings.TrimSpace(string(body))

	switch {
	case resp.StatusCode == http.StatusOK:
		return adapters.HealthResult{
			State:      adapters.HealthReady,
			Message:    text,
			StatusCode: resp.StatusCode,
		}
	case resp.StatusCode == http.StatusServiceUnavailable && text == "loading":
		return adapters.HealthResult{
			State:      adapters.HealthLoading,
			Message:    "engine is loading",
			StatusCode: resp.StatusCode,
		}
	default:
		return adapters.HealthResult{
			State:      adapters.HealthFailed,
			Message:    fmt.Sprintf("health probe returned %d: %s", resp.StatusCode, text),
			StatusCode: resp.StatusCode,
		}
	}
}

// ParseError implements adapters.Adapter with deterministic patterns
// covering every frozen ErrorClass. Order matters: the most specific
// patterns are matched first.
func (*Adapter) ParseError(stderrTail string) adapters.ClassifiedError {
	lower := strings.ToLower(stderrTail)
	switch {
	case strings.Contains(lower, "address already in use"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassAddressInUse,
			Summary:    "port already bound; retry with a fresh ephemeral port",
			Retryable:  true,
			StderrTail: stderrTail,
		}
	case strings.Contains(lower, "out of memory"),
		strings.Contains(lower, "failed to allocate"),
		strings.Contains(lower, "cannot allocate memory"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassInsufficientMemory,
			Summary:    "engine ran out of memory (RAM or VRAM)",
			StderrTail: stderrTail,
		}
	case strings.Contains(lower, "unsupported device"),
		strings.Contains(lower, "no compatible gpu"),
		strings.Contains(lower, "no vulkan device"),
		strings.Contains(lower, "vulkan loader not found"),
		strings.Contains(lower, "driver not found"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassUnsupportedDevice,
			Summary:    "no usable device or driver for the requested backend",
			StderrTail: stderrTail,
		}
	case strings.Contains(lower, "model not found"),
		strings.Contains(lower, "could not find model"),
		strings.Contains(lower, "failed to open model"),
		strings.Contains(lower, "no such file or directory"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassModelNotFound,
			Summary:    "engine could not find or open the model file set",
			StderrTail: stderrTail,
		}
	case strings.Contains(lower, "unknown architecture"),
		strings.Contains(lower, "unsupported architecture"),
		strings.Contains(lower, "incompatible weights"),
		strings.Contains(lower, "invalid magic"),
		strings.Contains(lower, "failed to load model: invalid model"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassIncompatibleWeights,
			Summary:    "model file set is incompatible with this engine build",
			StderrTail: stderrTail,
		}
	case strings.Contains(lower, "unknown argument"),
		strings.Contains(lower, "invalid argument"),
		strings.Contains(lower, "invalid value"),
		strings.Contains(lower, "error: invalid"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassInvalidArgs,
			Summary:    "engine rejected the argument vector",
			StderrTail: stderrTail,
		}
	default:
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassUnknown,
			Summary:    "unclassified engine failure",
			StderrTail: stderrTail,
		}
	}
}

// TranslateModelID implements adapters.Adapter: the fake engine expects the
// primary weights file name; anything else falls back to the public ID.
func (*Adapter) TranslateModelID(publicID string, w adapters.Workload) string {
	if p, err := w.PrimaryWeightsPath(); err == nil {
		return filepath.Base(p)
	}
	return publicID
}
