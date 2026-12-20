// Package sdcpp implements the stable-diffusion.cpp runtime adapter: it
// translates frozen-contract workloads (docs/contracts/runtime-adapter.md)
// into sd-server argv for GGUF and safetensors diffusion file sets, probes
// the engine and classifies real stable-diffusion.cpp stderr failures
// (ARCHITECTURE.md §7: narrow adapter per engine family, reject unsupported
// requested features before spawn).
//
// The flag spellings are pinned to upstream stable-diffusion.cpp
// (examples/server + examples/common/common.cpp, verified against the
// upstream sources):
//
//   - bind: `--listen-ip <HOST>` / `--listen-port <PORT>` (upstream
//     defaults 127.0.0.1:1234; the manager always binds the reserved
//     ephemeral loopback port explicitly).
//   - model: `-m, --model <path>` is the "path to full model" (a complete
//     safetensors checkpoint such as SD 1.5 / SDXL); `--diffusion-model
//     <path>` is the "path to the standalone diffusion model" (the usual
//     spelling for GGUF diffusion weights). The adapter selects the flag
//     from the primary weights file extension: .gguf → --diffusion-model,
//     .safetensors → --model.
//   - threads: `-t, --threads <N>` — "positive number of computation
//     threads; unset uses the library CPU core selection".
//   - flash attention: `--flash-attn on|off|auto` (alias of --attn-type;
//     verified spelling in examples/common/common.cpp).
//   - CPU-only: `--backend cpu` (verified: "runtime backend assignment,
//     e.g. cpu or clip=cpu,vae=cuda0,diffusion=vulkan0").
//   - There is NO /health endpoint (verified upstream: the server 404s
//     /health); HealthCheck therefore probes the endpoint ROOT and treats
//     HTTP 200 as ready. sd-server loads the startup model before
//     listening, so a dial error while the context is live means "still
//     loading".
//   - There is NO alias flag and the served model name is not
//     configurable: the request "model" field is advisory (the engine
//     serves exactly one resident model), so TranslateModelID is the
//     identity mapping.
//   - There is NO KV-cache concept, NO context window and NO layer-count
//     offload flag: SupportsKVCacheQuant, SupportsStreaming and
//     SupportsGPULayers are false, so quantized KV-cache, SSE streaming
//     and explicit layer-offload requests are rejected pre-spawn by
//     Capabilities.ValidateWorkload instead of being silently dropped or
//     mistranslated. GPULayers 0 ("CPU only") maps to `--backend cpu`.
//   - OpenAI-compatible image endpoints: the server exposes
//     POST /v1/images/generations, POST /v1/images/edits and GET
//     /v1/models (verified in examples/server/api.md).
//
// Stdlib-only by contract: this package imports only the standard library
// and the frozen internal/engines/adapters contract package.
package sdcpp

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

const (
	// AdapterName is the adapter identifier this implementation registers
	// under (EngineRef.Adapter).
	AdapterName = "sd-server"
	// AdapterVersion is the frozen runtime adapter contract version this
	// implementation satisfies (docs/contracts/runtime-adapter.md §12:
	// the contract is frozen at v1).
	AdapterVersion = 1
)

const (
	// maxHealthBodyBytes bounds the health response body read (64 KiB):
	// a health probe must never buffer an unbounded body.
	maxHealthBodyBytes = 64 << 10
	// maxStderrTailBytes bounds the stderr tail ParseError keeps for
	// diagnostics. Inputs are already bounded by the supervisor's
	// diagnostic ring; this is a defensive second bound.
	maxStderrTailBytes = 64 << 10
	// maxMessageBytes bounds the body excerpt embedded in HealthResult
	// messages so probe results stay one-line and small.
	maxMessageBytes = 256
)

// Compile-time proof that Adapter satisfies the frozen contract.
var _ adapters.Adapter = (*Adapter)(nil)

// Adapter implements adapters.Adapter for stable-diffusion.cpp's
// sd-server. One adapter implementation exists per engine family
// (ARCHITECTURE.md §7); adapters are resolved by (Name, Version) through
// adapters.Registry, and the sd-server record coexists side by side with
// llama-server, ik-llama-server and mistralrs.
type Adapter struct {
	// client is the HTTP client used by HealthCheck. It is never nil
	// (NewAdapter installs a default).
	client *http.Client
}

// NewAdapter returns an sd-server adapter. client may be nil, in which
// case a default client with a 5s timeout is used; a supplied client is
// honored for its transport and timeout, while HealthCheck still enforces
// the contract's no-redirect policy per probe.
func NewAdapter(client *http.Client) *Adapter {
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	return &Adapter{client: client}
}

// Register adds the adapter to r under (AdapterName, AdapterVersion).
// Duplicate (name, version) registrations are rejected by the registry.
func (a *Adapter) Register(r *adapters.Registry) error {
	if a == nil {
		return errors.New("sdcpp adapter: cannot register a nil adapter")
	}
	if r == nil {
		return errors.New("sdcpp adapter: cannot register into a nil registry")
	}
	return r.Register(a)
}

// Name implements adapters.Adapter.
func (*Adapter) Name() string { return AdapterName }

// Version implements adapters.Adapter.
func (*Adapter) Version() int { return AdapterVersion }

// Capabilities implements adapters.Adapter for the selected engine build.
//
// Every feature flag is verified against the upstream stable-diffusion.cpp
// sources (see the package doc):
//
//   - Formats: gguf AND safetensors — one executable serves both.
//   - Architectures: preserved verbatim from EngineRef (frozen nil =
//     unknown vs empty = tested-none distinction).
//   - Endpoints: health, models and the OpenAI-compatible image endpoints
//     (POST /v1/images/generations, POST /v1/images/edits). sd-server
//     serves NO chat/completions or embeddings routes, so those are not
//     advertised and chat/embedding requests are rejected pre-spawn.
//   - SupportsImageGeneration: true — the core capability of this engine.
//   - SupportsFlashAttention: true — `--flash-attn on|off|auto` is a
//     verified flag (alias of --attn-type).
//   - SupportsVision / SupportsEmbeddings / SupportsKVCacheQuant /
//     SupportsStreaming / SupportsGPULayers: false — sd-server has no
//     vision projector, embeddings, KV cache, SSE streaming or
//     layer-count offload flag; explicit requests for those features are
//     rejected pre-spawn by ValidateWorkload instead of being silently
//     dropped or mistranslated.
func (a *Adapter) Capabilities(engine adapters.EngineRef) adapters.Capabilities {
	caps := adapters.Capabilities{
		Formats: []string{"gguf", "safetensors"},
		// Frozen nil-vs-empty distinction: passed through untouched.
		Architectures: engine.SupportedArchitectures,
		Backends:      nil,
		// sd-server serves the health probe, the model listing and the
		// OpenAI-compatible image endpoints (verified route registry in
		// examples/server/api.md). It serves NO chat/completions or
		// embeddings routes.
		Endpoints: []adapters.Endpoint{
			adapters.EndpointHealth,
			adapters.EndpointModels,
			adapters.EndpointImagesGenerations,
			adapters.EndpointImagesEdits,
		},
		SupportsVision:            false, // no vision projector concept
		SupportsEmbeddings:        false, // no /v1/embeddings route
		SupportsFlashAttention:    true,  // --flash-attn on|off|auto
		SupportsKVCacheQuant:      false, // no KV cache concept
		SupportsStreaming:         false, // no SSE streaming on image endpoints
		SupportsGPULayers:         false, // no layer-count offload flag
		SupportsImageGeneration:   true,  // POST /v1/images/generations
	}
	if engine.Backend != "" {
		caps.Backends = []string{engine.Backend}
	}
	return caps
}

// BuildCmd implements adapters.Adapter: it validates the workload, the
// host and the port, runs the pre-spawn capability validation
// (Capabilities.ValidateWorkload) and only then translates the workload
// into the exact upstream-verified sd-server argv with an explicit
// sanitized environment (never the inherited one: no loader overrides
// such as LD_*, no HF_TOKEN or bearer keys — ARCHITECTURE.md §7 step 3).
//
// The primary weights file selects the model flag by extension: .gguf →
// `--diffusion-model` (standalone GGUF diffusion weights), .safetensors →
// `--model` (full checkpoint). Split GGUF shard sets and vision projector
// (mmproj) members are rejected pre-spawn: sd-server loads single-file
// models and has no projector concept. config/tokenizer members are
// ignored (sd-server needs neither). ContextSize/ParallelSlots/BatchSize
// have no diffusion-engine counterpart and stay engine-default.
func (a *Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	if err := w.Validate(); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: invalid workload: %w", err)
	}
	if err := validateHost(host); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: %w", err)
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: port %d out of range 1..65535", port)
	}
	// Pre-spawn capability validation (ARCHITECTURE.md §7: "Reject
	// unsupported requested features before spawn"): invalid workload,
	// unsupported format, unsupported known architecture, embeddings,
	// vision, flash attention, KV-cache quantization and GPU layer
	// offload are all rejected here, before any argv exists.
	if err := a.Capabilities(w.Engine).ValidateWorkload(w); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: %w", err)
	}

	// Member roles sd-server cannot represent: split GGUF shard sets
	// (the engine loads single-file models; dropping shards silently
	// would serve an incomplete model) and vision projectors (no engine
	// concept — dropping it silently would misrepresent the workload).
	for _, m := range w.Members {
		switch m.Role {
		case adapters.RoleWeightsShard:
			return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: workload %q has weights shard member %q (sd-server loads single-file diffusion models; split shard sets are not supported)", w.ID, m.RelativePath)
		case adapters.RoleMMProj:
			return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: workload %q has an mmproj member %q (stable-diffusion.cpp has no vision projector concept)", w.ID, m.RelativePath)
		}
	}

	primary, err := w.PrimaryWeightsPath()
	if err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: %w", err)
	}

	args := []string{
		"--listen-ip", host,
		"--listen-port", strconv.Itoa(port),
	}
	// Model selection by primary weights extension (verified flag
	// spellings: -m/--model is the "path to full model",
	// --diffusion-model the "path to the standalone diffusion model").
	switch strings.ToLower(filepath.Ext(primary)) {
	case ".gguf":
		args = append(args, "--diffusion-model", primary)
	case ".safetensors":
		args = append(args, "--model", primary)
	default:
		return adapters.CmdSpec{}, fmt.Errorf("sdcpp adapter: workload %q: primary weights %q has an unsupported extension (supported: .gguf, .safetensors)", w.ID, primary)
	}

	o := &w.Options
	if o.Threads > 0 {
		args = append(args, "--threads", strconv.Itoa(o.Threads))
	}
	if o.FlashAttention != nil {
		// Verified spelling: --flash-attn accepts on|off|auto.
		if *o.FlashAttention {
			args = append(args, "--flash-attn", "on")
		} else {
			args = append(args, "--flash-attn", "off")
		}
	}
	// GPULayers: only the 0 ("CPU only") value reaches here — nonzero
	// and -1 were rejected pre-spawn by ValidateWorkload
	// (SupportsGPULayers false). 0 maps onto the verified
	// `--backend cpu` assignment.
	if o.GPULayers != nil && *o.GPULayers == 0 {
		args = append(args, "--backend", "cpu")
	}
	// ContextSize/ParallelSlots/BatchSize have no diffusion-engine
	// counterpart (diffusion models have no context window; request
	// concurrency and batching are engine-internal); the engine default
	// applies. Embeddings/Vision/KV-cache quantization were rejected
	// pre-spawn by ValidateWorkload when explicitly requested
	// (capabilities false).

	// Validated extra args (no NUL bytes, enforced by Workload.Validate)
	// are appended verbatim, last.
	args = append(args, o.ExtraArgs...)

	return adapters.CmdSpec{
		Executable: w.Engine.ExecutablePath,
		Args:       args,
		Env:        sanitizedEnv(),
		WorkDir:    filepath.Dir(primary),
	}, nil
}

// validateHost rejects empty hosts, whitespace and control characters (a
// host becomes a single validated argv element, never a shell string).
func validateHost(host string) error {
	if host == "" {
		return errors.New("host is empty")
	}
	for i := 0; i < len(host); i++ {
		if host[i] <= 0x20 || host[i] == 0x7f {
			return fmt.Errorf("host %q contains whitespace or control characters", host)
		}
	}
	return nil
}

// sanitizedEnv builds the explicit minimal environment for the engine
// child (ARCHITECTURE.md §7 step 3: "Sanitize inherited environment,
// especially loader overrides and tokens"). Only HOME and TMPDIR are
// copied from the manager process, and only when set: loader overrides
// (LD_PRELOAD, LD_LIBRARY_PATH, ...), tokens (HF_TOKEN, ...), bearer keys
// and every other inherited variable can never leak, by construction.
func sanitizedEnv() []string {
	env := make([]string, 0, 2)
	for _, key := range []string{"HOME", "TMPDIR"} {
		if v, ok := os.LookupEnv(key); ok && v != "" {
			env = append(env, key+"="+v)
		}
	}
	return env
}

// HealthCheck implements adapters.Adapter: it GETs the engine endpoint
// ROOT with a bounded (64 KiB) body read and no redirects, and
// distinguishes loading, ready and terminal failure while honoring
// context cancellation (docs/contracts/runtime-adapter.md §7, §9.5).
//
// sd-server has NO /health endpoint (verified upstream: the server 404s
// /health), so the probe targets the endpoint root — the web UI landing
// page answers HTTP 200 once the server is up. sd-server loads the
// startup model before listening, so:
//
//   - HTTP 200 → HealthReady (the body is informational);
//   - HTTP 503 → HealthLoading;
//   - connection refused / dial error while the context is live →
//     HealthLoading (the engine has not bound its socket yet);
//   - canceled context → HealthFailed wrapping ctx.Err();
//   - other terminal 4xx/5xx or malformed responses → HealthFailed.
func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	if err := ctx.Err(); err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "health probe canceled: " + err.Error(),
			Err:     err,
		}
	}
	url := strings.TrimSuffix(endpoint, "/") + "/"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "invalid health endpoint " + strconv.Quote(endpoint) + ": " + err.Error(),
			Err:     err,
		}
	}

	// Never follow redirects: a redirect from an unrelated listener must
	// never be interpreted as engine readiness (ARCHITECTURE.md §7 step
	// 2). The client is copied by value (http.Client is safe to copy; it
	// holds no locks) so the configured transport and timeout are
	// preserved while the no-redirect policy is enforced per probe.
	client := *a.client
	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}

	resp, err := client.Do(req)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return adapters.HealthResult{
				State:   adapters.HealthFailed,
				Message: "health probe canceled: " + ctxErr.Error(),
				Err:     ctxErr,
			}
		}
		var opErr *net.OpError
		if errors.As(err, &opErr) && opErr.Op == "dial" {
			// Connection refused / dial error: the engine is still
			// loading or binding its socket — keep polling.
			return adapters.HealthResult{
				State:   adapters.HealthLoading,
				Message: "engine is still binding its socket: " + err.Error(),
				Err:     err,
			}
		}
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "health probe failed: " + err.Error(),
			Err:     err,
		}
	}
	defer func() { _ = resp.Body.Close() }()

	body, readErr := io.ReadAll(io.LimitReader(resp.Body, maxHealthBodyBytes))
	text := strings.TrimSpace(string(body))

	switch resp.StatusCode {
	case http.StatusOK:
		if readErr != nil {
			return adapters.HealthResult{
				State:      adapters.HealthFailed,
				Message:    "health probe: unreadable response body: " + readErr.Error(),
				StatusCode: resp.StatusCode,
				Err:        readErr,
			}
		}
		msg := "engine is ready"
		if text != "" {
			msg = boundedText(text, maxMessageBytes)
		}
		return adapters.HealthResult{
			State:      adapters.HealthReady,
			Message:    msg,
			StatusCode: resp.StatusCode,
		}
	case http.StatusServiceUnavailable:
		// 503 while the model loads: the raw body is the message.
		msg := "engine is loading"
		if text != "" {
			msg = boundedText(text, maxMessageBytes)
		}
		return adapters.HealthResult{
			State:      adapters.HealthLoading,
			Message:    msg,
			StatusCode: resp.StatusCode,
		}
	default:
		return adapters.HealthResult{
			State:      adapters.HealthFailed,
			Message:    fmt.Sprintf("health probe returned %d: %s", resp.StatusCode, boundedText(text, maxMessageBytes)),
			StatusCode: resp.StatusCode,
		}
	}
}

// errorPattern is one ordered ParseError classification rule: the first
// rule whose marker occurs in the (lowercased) stderr tail wins.
type errorPattern struct {
	class   adapters.ErrorClass
	summary string
	markers []string
}

// errorPatterns classifies real stable-diffusion.cpp (C++/ggml) stderr
// failures. Markers marked (verified) were captured from the upstream
// sources (examples/common/common.cpp parse_options: "error: unknown
// argument: %s", "error: invalid parameter for argument ..."). Order
// matters: the address-in-use check comes first because it is the only
// retryable class and must win over co-occurring noise; memory comes
// before device so "CUDA error: out of memory" is not misread as a device
// problem; model file-set content failures (incompatible weights) come
// before generic file-open failures (model not found).
var errorPatterns = []errorPattern{
	{
		class:   adapters.ErrClassAddressInUse,
		summary: "port already bound; retry with a fresh ephemeral port",
		markers: []string{
			"address already in use",
			"eaddrinuse",
			"failed to bind",
			"could not bind",
		},
	},
	{
		class:   adapters.ErrClassInsufficientMemory,
		summary: "engine ran out of memory (RAM or VRAM)",
		markers: []string{
			"out of memory", // CUDA/ggml: "CUDA error: out of memory"
			"failed to allocate",
			"cannot allocate memory",
			"allocation failure",
			"std::bad_alloc",
		},
	},
	{
		class:   adapters.ErrClassUnsupportedDevice,
		summary: "no usable device or driver for the requested backend",
		markers: []string{
			"no cuda-capable device",
			"no compatible gpu",
			"no device found",
			"unsupported device",
			"vulkan loader not found",
			"failed to initialize vulkan",
			"failed to initialize cuda",
			"cuda driver",
		},
	},
	{
		class:   adapters.ErrClassIncompatibleWeights,
		summary: "model file set is incompatible with this engine build (unknown architecture, unsupported quant or corrupted weights)",
		markers: []string{
			"failed to load model",
			"unknown model architecture",
			"unknown architecture",
			"unsupported architecture",
			"invalid magic",
			"unknown tensor",
			"corrupted",
			"incompatible",
		},
	},
	{
		class:   adapters.ErrClassModelNotFound,
		summary: "engine could not find or open the model file set",
		markers: []string{
			"no such file or directory",
			"model not found",
			"could not find model",
			"failed to open",
		},
	},
	{
		class:   adapters.ErrClassInvalidArgs,
		summary: "engine rejected the argument vector",
		markers: []string{
			"unknown argument",               // verified: "error: unknown argument: %s"
			"invalid parameter for argument", // verified: "error: invalid parameter for argument \"%s\": ..."
			"invalid value for",
			"error: invalid",
			"invalid argument",
		},
	},
}

// ParseError implements adapters.Adapter: it classifies a bounded stderr
// tail from a failed sd-server process into one of the frozen error
// classes (docs/contracts/runtime-adapter.md §8). Only
// ErrClassAddressInUse is retryable (ephemeral port bind race,
// ARCHITECTURE.md §7 step 2); every other class is terminal. The bounded
// stderr tail the classification was derived from is preserved for
// diagnostics.
func (a *Adapter) ParseError(stderrTail string) adapters.ClassifiedError {
	tail := stderrTail
	if len(tail) > maxStderrTailBytes {
		tail = tail[len(tail)-maxStderrTailBytes:]
	}
	lower := strings.ToLower(tail)
	for _, p := range errorPatterns {
		for _, marker := range p.markers {
			if strings.Contains(lower, marker) {
				return adapters.ClassifiedError{
					Class:      p.class,
					Summary:    p.summary,
					Retryable:  p.class == adapters.ErrClassAddressInUse,
					StderrTail: tail,
				}
			}
		}
	}
	return adapters.ClassifiedError{
		Class:      adapters.ErrClassUnknown,
		Summary:    "unclassified engine failure",
		StderrTail: tail,
	}
}

// TranslateModelID implements adapters.Adapter: sd-server serves exactly
// one resident model and has no alias flag — the "model" field of image
// requests is advisory (the engine always serves its loaded model), so
// the public ID passes through unchanged and the router never rewrites
// the request body (ARCHITECTURE.md §9: "translating the public model ID
// if the adapter requires it" — this adapter does not require it).
func (*Adapter) TranslateModelID(publicID string, _ adapters.Workload) string {
	return publicID
}

// boundedText truncates s to at most max bytes for one-line diagnostic
// messages.
func boundedText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}