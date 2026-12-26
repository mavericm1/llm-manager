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
	"fmt"
	"net/http"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

const (
	AdapterName    = "sd-server"
	AdapterVersion = 1
)

var _ adapters.Adapter = (*Adapter)(nil)

type Adapter struct {
	client *http.Client
}

func NewAdapter(client *http.Client) *Adapter {
	return &Adapter{client: adapters.DefaultHTTPClient(client)}
}

func (a *Adapter) Register(r *adapters.Registry) error {
	return adapters.RegisterAdapter("sdcpp", a, r)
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
		SupportsVision:          false, // no vision projector concept
		SupportsEmbeddings:      false, // no /v1/embeddings route
		SupportsFlashAttention:  true,  // --flash-attn on|off|auto
		SupportsKVCacheQuant:    false, // no KV cache concept
		SupportsStreaming:       false, // no SSE streaming on image endpoints
		SupportsGPULayers:       false, // no layer-count offload flag
		SupportsImageGeneration: true,  // POST /v1/images/generations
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
	if err := adapters.ValidateHost(host); err != nil {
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
	// sd-server otherwise embeds the generation program, including local
	// model paths, in PNG text, JPEG comments and WebP XMP. Disable it at
	// the encoder so both image endpoints can still stream the original bytes.
	const disableMetadata = "--disable-image-metadata"
	// An operator-supplied --engine-bin may predate this flag.
	if w.Engine.Origin != adapters.OriginExternal && !slices.Contains(o.ExtraArgs, disableMetadata) {
		args = append(args, disableMetadata)
	}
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
		Env:        adapters.SanitizedEnv(),
		WorkDir:    filepath.Dir(primary),
	}, nil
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
	return adapters.ProbeHealth(ctx, a.client, endpoint, "/", nil, nil)
}

var errorPatterns = []adapters.ErrorPattern{
	{
		Class:   adapters.ErrClassAddressInUse,
		Summary: "port already bound; retry with a fresh ephemeral port",
		Markers: []string{
			"address already in use",
			"eaddrinuse",
			"failed to bind",
			"could not bind",
		},
	},
	{
		Class:   adapters.ErrClassInsufficientMemory,
		Summary: "engine ran out of memory (RAM or VRAM)",
		Markers: []string{
			"out of memory",
			"failed to allocate",
			"cannot allocate memory",
			"allocation failure",
			"std::bad_alloc",
		},
	},
	{
		Class:   adapters.ErrClassUnsupportedDevice,
		Summary: "no usable device or driver for the requested backend",
		Markers: []string{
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
		Class:   adapters.ErrClassIncompatibleWeights,
		Summary: "model file set is incompatible with this engine build (unknown architecture, unsupported quant or corrupted weights)",
		Markers: []string{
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
		Class:   adapters.ErrClassModelNotFound,
		Summary: "engine could not find or open the model file set",
		Markers: []string{
			"no such file or directory",
			"model not found",
			"could not find model",
			"failed to open",
		},
	},
	{
		Class:   adapters.ErrClassInvalidArgs,
		Summary: "engine rejected the argument vector",
		Markers: []string{
			"unknown argument",
			"invalid parameter for argument",
			"invalid value for",
			"error: invalid",
			"invalid argument",
		},
	},
}

func (a *Adapter) ParseError(stderrTail string) adapters.ClassifiedError {
	return adapters.ClassifyStderr(stderrTail, errorPatterns)
}

func (*Adapter) TranslateModelID(publicID string, _ adapters.Workload) string {
	return publicID
}
