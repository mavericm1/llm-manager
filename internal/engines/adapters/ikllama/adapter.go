// Package ikllama implements the ik-llama-server runtime adapter
// (workstream 2E, experimental engine): it translates frozen-contract
// workloads (docs/contracts/runtime-adapter.md) into ik_llama.cpp
// llama-server argv, probes the engine health endpoint and classifies real
// ik_llama.cpp stderr failures.
//
// ik_llama.cpp (https://github.com/ikawrakow/ik_llama.cpp) is an
// independent llama.cpp fork with its own CPU-optimized quantization
// kernels. Per ARCHITECTURE.md §5 (target priorities, P2: "Experimental
// engine and adapter record; test divergent flags, quants and backends")
// and §11 (Phase 2 task 2E), a fork is treated as a SEPARATE ENGINE with
// its own adapter record — never as a llama.cpp variant — even where the
// HTTP surface overlaps with llama-server. This package registers under
// (AdapterName, AdapterVersion) = ("ik-llama-server", 1) alongside the
// llama-server adapter; the two coexist side by side in the registry.
//
// The flag spellings and health semantics below are pinned to the Phase-2E
// engine build ik_llama.cpp main-d3d432da-r1
// (build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1/llama-server, verified
// flag by flag against the binary's --help and its source). Divergences
// from upstream llama.cpp b13449 that this adapter encodes (each verified
// empirically; see docs/evidence/2E-ik-llama-conformance-report.md):
//
//   - Headless server: the fork has NO --no-webui flag (it rejects it as
//     "unknown argument"); the fork's spelling is "--webui none".
//   - GPU layers: the fork documents "-ngl, --gpu-layers N" (--n-gpu-layers
//     is also accepted) and parses the value with std::stoi — the upstream
//     "all" keyword is NOT accepted and would crash the parser. The
//     contract's -1 ("all layers") maps to the fork's "-1" (its documented
//     default meaning "all layers"). CPU-only builds ignore the option
//     with a warning; nonzero offload is still rejected pre-spawn by
//     ValidateWorkload rule 8.
//   - Flash attention: "--flash-attn (auto|on|off|0|1)" — on/off map 1:1
//     onto the contract's explicit true/false (the fork additionally
//     accepts 0/1, which the adapter never emits).
//   - /health ready body: {"status":"ok","slots_idle":N,"slots_processing":N}
//     plus the fork-specific {"status":"no slot available"} (HTTP 200, or
//     503 only with the fail_on_no_slot query param, which this adapter
//     never sends) when every request slot is busy. "no slot available"
//     means the engine is UP and serving (busy), not failed: HealthCheck
//     maps it to HealthReady with an explanatory message so the supervisor
//     never kills a healthy but busy engine.
//   - stderr: "couldn't bind to server socket: hostname=... port=..."
//     (upstream: "couldn't bind HTTP server socket, ..."), "invalid magic
//     characters 'xxxx'" (upstream appends ", expected 'GGUF'") and
//     "failed to open '<path>': '<strerror>'" (upstream: "failed to open
//     GGUF file '<path>' ...") — ParseError markers follow the fork's real
//     messages.
//
// Stdlib-only by contract: this package imports only the standard library
// and the frozen internal/engines/adapters contract package (plus
// internal/store for the model-set types the workload carries).
package ikllama

import (
	"context"
	"fmt"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/native"
)

const (
	AdapterName    = "ik-llama-server"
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
	return adapters.RegisterAdapter("ikllama", a, r)
}

// Name implements adapters.Adapter.
func (*Adapter) Name() string { return AdapterName }

// Version implements adapters.Adapter.
func (*Adapter) Version() int { return AdapterVersion }

// Capabilities implements adapters.Adapter for the selected engine build.
//
// The capability set reflects what the pinned ik_llama.cpp build actually
// supports (verified against the binary's --help and source, workstream
// 2E): GGUF file sets, the text-generation endpoint set (/health,
// /v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings — no
// image endpoints), --mmproj vision,
// --embeddings, --flash-attn (auto|on|off|0|1), --cache-type-k/-v KV-cache
// quantization and SSE streaming.
//
// Architectures preserves the frozen 0B/1A distinction verbatim from
// EngineRef.SupportedArchitectures: nil = compatibility UNKNOWN (never
// assume compatibility), empty non-nil = tested-none (negative evidence).
// A CPU-only build reports SupportsGPULayers false: the fork's CPU build
// ignores --gpu-layers with a warning, so nonzero GPU layer offload is
// rejected before spawn (ValidateWorkload rule 8). An unknown backend (""
// on external binaries) is not known to be CPU-only, so offload stays
// permitted there.
func (a *Adapter) Capabilities(engine adapters.EngineRef) adapters.Capabilities {
	caps := adapters.Capabilities{
		// ik_llama.cpp's llama-server serves GGUF file sets (split
		// shards are discovered by convention from the primary weights
		// path).
		Formats: []string{"gguf"},
		// Frozen nil-vs-empty distinction: passed through untouched.
		Architectures: engine.SupportedArchitectures,
		Backends:      nil,
		// The fork serves ONLY the text-generation endpoint set:
		// /health, /v1/models, /v1/chat/completions, /v1/completions,
		// /v1/embeddings (the last gated on --embeddings, which
		// BuildCmd emits for embeddings workloads). The image endpoints
		// (images.generations, images.edits) belong to diffusion
		// engines and must NEVER be advertised here: the router's
		// pre-residency capability gate would otherwise cold-load an
		// LLM for a POST /v1/images/generations request that can only
		// 404 upstream.
		Endpoints: []adapters.Endpoint{
			adapters.EndpointHealth,
			adapters.EndpointModels,
			adapters.EndpointChatCompletions,
			adapters.EndpointCompletions,
			adapters.EndpointEmbeddings,
		},
		SupportsVision:          true,  // --mmproj multimodal projector support
		SupportsEmbeddings:      true,  // --embeddings enables /v1/embeddings
		SupportsFlashAttention:  true,  // --flash-attn (auto|on|off|0|1)
		SupportsKVCacheQuant:    true,  // --cache-type-k / --cache-type-v
		SupportsStreaming:       true,  // SSE stream: true
		SupportsImageGeneration: false, // ik-llama-server serves no image endpoints
		// A CPU-only build ignores --gpu-layers (warning + no effect);
		// nonzero offload is rejected pre-spawn on such engines.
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
// runtime options into the exact ik_llama.cpp-verified argv with an
// explicit sanitized environment (never the inherited one: no loader
// overrides such as LD_*, no HF_TOKEN or bearer keys — ARCHITECTURE.md §7
// step 3).
func (a *Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	if err := w.Validate(); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("ikllama adapter: invalid workload: %w", err)
	}
	if err := adapters.ValidateHost(host); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("ikllama adapter: %w", err)
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("ikllama adapter: port %d out of range 1..65535", port)
	}
	// Pre-spawn capability validation (ARCHITECTURE.md §7: "Reject
	// unsupported requested features before spawn"): invalid workload,
	// unsupported format, unsupported known architecture, embeddings,
	// vision, flash attention, KV-cache quantization and GPU layer
	// offload are all rejected here, before any argv exists.
	if err := a.Capabilities(w.Engine).ValidateWorkload(w); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("ikllama adapter: %w", err)
	}
	primary, err := w.PrimaryWeightsPath()
	if err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("ikllama adapter: %w", err)
	}

	args := []string{
		// Split GGUF sets: the engine discovers the remaining shards by
		// convention from the first shard path (ARCHITECTURE.md §3).
		"--model", primary,
		"--host", host,
		"--port", strconv.Itoa(port),
		// Keep the inference server headless. FORK DIVERGENCE: ik_llama.cpp
		// has NO --no-webui flag (it rejects it as "unknown argument");
		// the fork's headless spelling is "--webui none" (verified
		// against the pinned build's --help).
		"--webui", "none",
	}
	// --alias names the model in the OpenAI-compatible API when the
	// workload was started for a router-facing public ID.
	if err := validatePublicModelID(w.PublicModelID); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("ikllama adapter: %w", err)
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
		// FORK DIVERGENCE: the documented spelling is "--gpu-layers"
		// ("-ngl, --gpu-layers N"; "--n-gpu-layers" is also accepted) and
		// the value is parsed with std::stoi — the upstream "all" keyword
		// is NOT accepted. The contract's -1 ("all layers") maps to the
		// fork's "-1", its documented default meaning all layers.
		args = append(args, "--gpu-layers", gpuLayersArg(*o.GPULayers))
	}
	if o.ParallelSlots > 0 {
		args = append(args, "--parallel", strconv.Itoa(o.ParallelSlots))
	}
	if o.BatchSize > 0 {
		args = append(args, "--batch-size", strconv.Itoa(o.BatchSize))
	}
	if o.FlashAttention != nil {
		// Fork: "-fa, --flash-attn (auto|on|off|0|1)" — the explicit
		// contract values map onto the fork's on/off spellings (verified).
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
	if mmproj, ok := w.MMProjPath(); ok {
		args = append(args, "--mmproj", mmproj)
	}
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

// gpuLayersArg maps the contract GPULayers value onto the ik_llama.cpp
// --gpu-layers spelling. FORK DIVERGENCE: unlike upstream llama-server, the
// fork parses the value with std::stoi and does NOT accept the "all"
// keyword; the contract's -1 ("all layers") maps to "-1", the fork's
// documented default meaning "all layers" (common.cpp: the value is only
// forwarded to the model params when != -1, leaving the engine default in
// effect).
func gpuLayersArg(layers int) string {
	if layers == -1 {
		return "-1"
	}
	return strconv.Itoa(layers)
}

// validatePublicModelID rejects public IDs that cannot serve as a single
// ik_llama.cpp --alias value: control characters anywhere, or a comma. The
// fork itself treats --alias as a literal string (no comma splitting,
// unlike upstream b13449), but the router's 1:1 public-ID mapping contract
// treats a comma-bearing ID as ambiguous, so it is rejected here too.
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
		return fmt.Errorf("public model id %q contains a comma (ambiguous for the router's 1:1 model mapping)", id)
	}
	return nil
}

func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	return adapters.ProbeLlamaHealth(ctx, a.client, endpoint, true)
}

var errorPatterns = []adapters.ErrorPattern{
	{
		Class:   adapters.ErrClassAddressInUse,
		Summary: "port already bound; retry with a fresh ephemeral port",
		Markers: []string{
			"couldn't bind to server socket",
			"address already in use",
			"eaddrinuse",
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
			"vulkan loader not found",
			"failed to initialize vulkan",
			"unsupported device",
			"no device found",
		},
	},
	{
		Class:   adapters.ErrClassIncompatibleWeights,
		Summary: "model file set is incompatible with this engine build (unknown architecture, unsupported quant or corrupted weights)",
		Markers: []string{
			"unknown model architecture",
			"unknown architecture",
			"invalid magic",
			"error loading model",
			"failed to load model",
			"unsupported architecture",
			"incompatible weights",
		},
	},
	{
		Class:   adapters.ErrClassModelNotFound,
		Summary: "engine could not find or open the model file set",
		Markers: []string{
			"failed to open '",
			"no such file or directory",
			"model not found",
			"could not find model",
		},
	},
	{
		Class:   adapters.ErrClassInvalidArgs,
		Summary: "engine rejected the argument vector",
		Markers: []string{
			"unknown argument",
			"invalid argument",
			"error: invalid",
		},
	},
}

func (a *Adapter) ParseError(stderrTail string) adapters.ClassifiedError {
	return adapters.ClassifyStderr(stderrTail, errorPatterns)
}

func (*Adapter) TranslateModelID(publicID string, w adapters.Workload) string {
	if w.PublicModelID != "" {
		return w.PublicModelID
	}
	if p, err := w.PrimaryWeightsPath(); err == nil {
		return filepath.Base(p)
	}
	return publicID
}

// NativeAPIs lists the POST routes verified for these exact recipe pins.
func (*Adapter) NativeAPIs(e adapters.EngineRef) native.Set {
	if e.Name == "ik_llama.cpp" && e.Version == "main-d3d432da-r1" {
		return native.All
	}
	return 0
}
