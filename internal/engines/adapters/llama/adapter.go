// Package llama implements the llama-server runtime adapter (workstream
// 1K): it translates frozen-contract workloads (docs/contracts/
// runtime-adapter.md) into llama-server argv, probes the engine health
// endpoint and classifies real llama-server stderr failures
// (ARCHITECTURE.md §7: "Implement the llama-server adapter directly in Go
// for v1").
//
// The flag spellings are pinned to the Phase-0 engine build b13449
// (build/out/llama.cpp/*/b13449-r1/llama-server --help, verified flag by
// flag). ARCHITECTURE.md §7: "Pin exact tested engine revisions in the
// index. Require conformance tests for every bump: flags, /props, /health,
// endpoint behavior, error parsing, streaming and cancellation can change
// even between nearby llama.cpp commits." TestRealLlamaServerConformance
// in this package is that conformance gate.
//
// Stdlib-only by contract: this package imports only the standard library
// and the frozen internal/engines/adapters contract package (plus
// internal/store for the model-set types the workload carries).
package llama

import (
	"context"
	"encoding/json"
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
	AdapterName = "llama-server"
	// AdapterVersion is the frozen runtime adapter contract version this
	// implementation satisfies (docs/contracts/runtime-adapter.md §12:
	// the contract is frozen at v1).
	AdapterVersion = 1
)

const (
	// maxHealthBodyBytes bounds the /health response body read (64 KiB):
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

// Adapter implements adapters.Adapter for llama.cpp's llama-server. One
// adapter implementation exists per engine family (ARCHITECTURE.md §7);
// adapters are resolved by (Name, Version) through adapters.Registry.
type Adapter struct {
	// client is the HTTP client used by HealthCheck. It is never nil
	// (NewAdapter installs a default).
	client *http.Client
}

// NewAdapter returns a llama-server adapter. client may be nil, in which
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
		return errors.New("llama adapter: cannot register a nil adapter")
	}
	if r == nil {
		return errors.New("llama adapter: cannot register into a nil registry")
	}
	return r.Register(a)
}

// Name implements adapters.Adapter.
func (*Adapter) Name() string { return AdapterName }

// Version implements adapters.Adapter.
func (*Adapter) Version() int { return AdapterVersion }

// Capabilities implements adapters.Adapter for the selected engine build.
//
// Architectures preserves the frozen 0B/1A distinction verbatim from
// EngineRef.SupportedArchitectures: nil = compatibility UNKNOWN (never
// assume compatibility), empty non-nil = tested-none (negative evidence).
// A CPU-only build reports SupportsGPULayers false so nonzero GPU layer
// offload is rejected before spawn (ValidateWorkload rule 8).
func (a *Adapter) Capabilities(engine adapters.EngineRef) adapters.Capabilities {
	caps := adapters.Capabilities{
		// llama-server serves GGUF file sets (split shards are
		// discovered by convention from the primary weights path).
		Formats: []string{"gguf"},
		// Frozen nil-vs-empty distinction: passed through untouched.
		Architectures: engine.SupportedArchitectures,
		Backends:      nil,
		// llama-server serves ONLY the text-generation endpoint set:
		// /health, /v1/models, /v1/chat/completions, /v1/completions,
		// /v1/embeddings. The image endpoints (images.generations,
		// images.edits) belong to diffusion engines and must NEVER be
		// advertised here: the router's pre-residency capability gate
		// would otherwise cold-load an LLM for a
		// POST /v1/images/generations request that can only 404
		// upstream.
		Endpoints: []adapters.Endpoint{
			adapters.EndpointHealth,
			adapters.EndpointModels,
			adapters.EndpointChatCompletions,
			adapters.EndpointCompletions,
			adapters.EndpointEmbeddings,
		},
		SupportsVision:          true,  // --mmproj multimodal projector support
		SupportsEmbeddings:      true,  // --embeddings
		SupportsFlashAttention:  true,  // --flash-attn [on|off|auto]
		SupportsKVCacheQuant:    true,  // --cache-type-k / --cache-type-v
		SupportsStreaming:       true,  // SSE stream: true
		SupportsImageGeneration: false, // llama-server serves no image endpoints
		// A CPU-only build cannot offload layers; nonzero
		// --n-gpu-layers is rejected pre-spawn on such engines. An
		// unknown backend ("" on external binaries) is not known to be
		// CPU-only, so offload stays permitted there.
		SupportsGPULayers: engine.Backend != "cpu",
	}
	if engine.Backend != "" {
		caps.Backends = []string{engine.Backend}
	}
	return caps
}

// BuildCmd implements adapters.Adapter: it validates the workload, the
// host and the port, runs the pre-spawn capability validation
// (Capabilities.ValidateWorkload) and only then translates the normalized
// runtime options into the exact b13449-verified llama-server argv with
// an explicit sanitized environment (never the inherited one: no loader
// overrides such as LD_*, no HF_TOKEN or bearer keys — ARCHITECTURE.md §7
// step 3).
func (a *Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	if err := w.Validate(); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("llama adapter: invalid workload: %w", err)
	}
	if err := validateHost(host); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("llama adapter: %w", err)
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("llama adapter: port %d out of range 1..65535", port)
	}
	// Pre-spawn capability validation (ARCHITECTURE.md §7: "Reject
	// unsupported requested features before spawn"): invalid workload,
	// unsupported format, unsupported known architecture, embeddings,
	// vision, flash attention, KV-cache quantization and GPU layer
	// offload are all rejected here, before any argv exists.
	if err := a.Capabilities(w.Engine).ValidateWorkload(w); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("llama adapter: %w", err)
	}
	primary, err := w.PrimaryWeightsPath()
	if err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("llama adapter: %w", err)
	}

	args := []string{
		// Split GGUF sets: the engine discovers the remaining shards by
		// convention from the first shard path (ARCHITECTURE.md §3).
		"--model", primary,
		"--host", host,
		"--port", strconv.Itoa(port),
		// Keep the inference server headless: no built-in chat UI.
		"--no-webui",
	}
	// --alias names the model in the OpenAI-compatible API when the
	// workload was started for a router-facing public ID.
	if err := validatePublicModelID(w.PublicModelID); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("llama adapter: %w", err)
	}
	if w.PublicModelID != "" {
		args = append(args, "--alias", w.PublicModelID)
	}

	o := &w.Options
	if o.ContextSize > 0 {
		args = append(args, "--ctx-size", strconv.Itoa(o.ContextSize))
	}
	if o.Threads > 0 {
		args = append(args, "--threads", strconv.Itoa(o.Threads))
	}
	if o.GPULayers != nil {
		args = append(args, "--n-gpu-layers", gpuLayersArg(*o.GPULayers))
	}
	if o.ParallelSlots > 0 {
		args = append(args, "--parallel", strconv.Itoa(o.ParallelSlots))
	}
	if o.BatchSize > 0 {
		args = append(args, "--batch-size", strconv.Itoa(o.BatchSize))
	}
	if o.FlashAttention != nil {
		// b13449: "-fa, --flash-attn [on|off|auto]" — an explicit
		// request maps onto the explicit values (verified).
		if *o.FlashAttention {
			args = append(args, "--flash-attn", "on")
		} else {
			args = append(args, "--flash-attn", "off")
		}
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
	extraArgs := o.ExtraArgs
	if mmproj, ok := w.MMProjPath(); ok {
		args = append(args, "--mmproj", mmproj)
		// A persisted profile may repeat the very same projector in
		// extra_args (e.g. captured from a hand-written argv); passing
		// --mmproj twice makes llama-server warn "only last value will
		// be used". Drop the redundant occurrences of THIS projector;
		// differing --mmproj values (a deliberate override) pass through.
		extraArgs = dropRepeatedFlagValue(extraArgs, "--mmproj", mmproj)
	}
	// Validated extra args (no NUL bytes, enforced by Workload.Validate)
	// are appended verbatim, last.
	args = append(args, extraArgs...)

	return adapters.CmdSpec{
		Executable: w.Engine.ExecutablePath,
		Args:       args,
		Env:        sanitizedEnv(),
		WorkDir:    filepath.Dir(primary),
	}, nil
}

// dropRepeatedFlagValue removes "--flag value" pairs (and the
// "--flag=value" form) whose value equals want, preserving every other
// argument verbatim and in order.
func dropRepeatedFlagValue(args []string, flag, want string) []string {
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		if args[i] == flag && i+1 < len(args) && args[i+1] == want {
			i++ // consume the redundant value
			continue
		}
		if args[i] == flag+"="+want {
			continue
		}
		out = append(out, args[i])
	}
	return out
}

// gpuLayersArg maps the contract GPULayers value onto the b13449
// --n-gpu-layers spelling: an exact number stays a number; the contract's
// -1 ("all layers") maps to the documented "all" value.
func gpuLayersArg(layers int) string {
	if layers == -1 {
		return "all"
	}
	return strconv.Itoa(layers)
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

// validatePublicModelID rejects public IDs that cannot be passed as a
// single llama-server --alias value: control characters anywhere, or a
// comma (--alias is comma-separated, so a comma would silently register
// extra aliases and break the 1:1 router mapping).
func validatePublicModelID(id string) error {
	if id == "" {
		return nil
	}
	for i := 0; i < len(id); i++ {
		if id[i] <= 0x20 || id[i] == 0x7f {
			return fmt.Errorf("public model id %q contains whitespace or control characters", id)
		}
	}
	if strings.Contains(id, ",") {
		return fmt.Errorf("public model id %q contains a comma (llama-server --alias is comma-separated)", id)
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

// healthBody is the bounded JSON shape of the llama-server /health
// endpoint: {"status":"ok"} when ready; {"error":{"code":503,
// "message":"Loading model"}} (or {"status":"loading model"}) while the
// model loads.
type healthBody struct {
	Status string `json:"status"`
	Error  *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

// HealthCheck implements adapters.Adapter: it GETs <endpoint>/health with
// a bounded (64 KiB) body read and no redirects, and distinguishes
// loading, ready and terminal failure while honoring context cancellation
// (docs/contracts/runtime-adapter.md §7, §9.5):
//
//   - HTTP 200 with status "ok" (or an empty body) → HealthReady;
//   - HTTP 503 (model loading) → HealthLoading;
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
	url := strings.TrimSuffix(endpoint, "/") + "/health"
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
			// binding its socket — keep polling.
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
		if text == "" {
			return adapters.HealthResult{
				State:      adapters.HealthReady,
				Message:    "engine is ready",
				StatusCode: resp.StatusCode,
			}
		}
		var hb healthBody
		if err := json.Unmarshal(body, &hb); err != nil {
			return adapters.HealthResult{
				State:      adapters.HealthFailed,
				Message:    "malformed health response: " + err.Error() + ": " + boundedText(text, maxMessageBytes),
				StatusCode: resp.StatusCode,
				Err:        err,
			}
		}
		if hb.Status == "ok" {
			return adapters.HealthResult{
				State:      adapters.HealthReady,
				Message:    boundedText(text, maxMessageBytes),
				StatusCode: resp.StatusCode,
			}
		}
		return adapters.HealthResult{
			State:      adapters.HealthFailed,
			Message:    fmt.Sprintf("unexpected health status %q", boundedText(hb.Status, 100)),
			StatusCode: resp.StatusCode,
		}
	case http.StatusServiceUnavailable:
		// 503 while the model loads:
		// {"error":{"code":503,"message":"Loading model"}} or
		// {"status":"loading model"}; the raw body is the fallback.
		msg := "engine is loading"
		var hb healthBody
		switch {
		case json.Unmarshal(body, &hb) == nil:
			switch {
			case hb.Error != nil && hb.Error.Message != "":
				msg = boundedText(hb.Error.Message, maxMessageBytes)
			case hb.Status != "":
				msg = boundedText(hb.Status, maxMessageBytes)
			}
		case text != "":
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

// errorPatterns classifies real llama-server stderr failures (b13449).
// Order matters: the address-in-use check comes first because it is the
// only retryable class and must win over co-occurring noise; memory
// comes before device so "CUDA error: out of memory" is not misread as a
// device problem; model-file content failures (incompatible weights) come
// before generic file-open failures (model not found).
var errorPatterns = []errorPattern{
	{
		class:   adapters.ErrClassAddressInUse,
		summary: "port already bound; retry with a fresh ephemeral port",
		markers: []string{
			"couldn't bind http server socket", // real b13449: "couldn't bind HTTP server socket, hostname: ..., port: ..."
			"address already in use",
			"eaddrinuse",
		},
	},
	{
		class:   adapters.ErrClassInsufficientMemory,
		summary: "engine ran out of memory (RAM or VRAM)",
		markers: []string{
			"out of memory", // real b13449: "CUDA error: out of memory", "Out of memory allocating ..."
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
			"vulkan loader not found",
			"failed to initialize vulkan",
			"unsupported device",
			"no device found",
		},
	},
	{
		class:   adapters.ErrClassIncompatibleWeights,
		summary: "model file set is incompatible with this engine build (unknown architecture, unsupported quant or corrupted weights)",
		markers: []string{
			"unknown model architecture", // real b13449: "unknown model architecture: '<arch>'"
			"unknown architecture",
			"invalid magic", // real b13449: "invalid magic characters: 'xxxx', expected 'GGUF'"
			"failed to load model",
			"unsupported architecture",
			"incompatible weights",
			// llama.cpp b13494 (Muse Glimmer 1.5): an older engine build
			// rejects the muse-glimmer-1.5 vision projector or fails to
			// load the clip model — the file set does not fit this build.
			"unknown projector type",
			"failed to load clip model",
		},
	},
	{
		class:   adapters.ErrClassModelNotFound,
		summary: "engine could not find or open the model file set",
		markers: []string{
			"no such file or directory", // real b13449: "failed to open GGUF file '<path>' (No such file or directory)"
			"failed to open gguf file",
			"model not found",
			"could not find model",
		},
	},
	{
		class:   adapters.ErrClassInvalidArgs,
		summary: "engine rejected the argument vector",
		markers: []string{
			"unknown argument",
			"invalid argument",
			"invalid value for", // real b13449: "error: invalid value for n_parallel"
			"error: invalid",
		},
	},
}

// ParseError implements adapters.Adapter: it classifies a bounded stderr
// tail from a failed llama-server process into one of the frozen error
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

// TranslateModelID implements adapters.Adapter: BuildCmd passes the
// workload's PublicModelID as the llama-server --alias, so the engine
// serves exactly that name in the OpenAI-compatible API; without an alias
// the engine names the model after the primary weights file. The mapping
// is the inverse of that rule (ARCHITECTURE.md §9: "translating the
// public model ID if the adapter requires it").
func (*Adapter) TranslateModelID(publicID string, w adapters.Workload) string {
	if w.PublicModelID != "" {
		return w.PublicModelID
	}
	if p, err := w.PrimaryWeightsPath(); err == nil {
		return filepath.Base(p)
	}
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