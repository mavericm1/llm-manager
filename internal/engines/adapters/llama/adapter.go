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
	"fmt"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/native"
)

const (
	AdapterName    = "llama-server"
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
	return adapters.RegisterAdapter("llama", a, r)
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
	if err := adapters.ValidateHost(host); err != nil {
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
		Env:        adapters.SanitizedEnv(),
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

func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	return adapters.ProbeLlamaHealth(ctx, a.client, endpoint, false)
}

var errorPatterns = []adapters.ErrorPattern{
	{
		Class:   adapters.ErrClassAddressInUse,
		Summary: "port already bound; retry with a fresh ephemeral port",
		Markers: []string{
			"couldn't bind http server socket",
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
			"failed to load model",
			"unsupported architecture",
			"incompatible weights",
			"unknown projector type",
			"failed to load clip model",
		},
	},
	{
		Class:   adapters.ErrClassModelNotFound,
		Summary: "engine could not find or open the model file set",
		Markers: []string{
			"no such file or directory",
			"failed to open gguf file",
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
			"invalid value for",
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
	switch e.Name {
	case "llama.cpp":
		switch e.Version {
		case "b13449-r1", "b13494-r1", "b13665-r1", "b13673-r1", "b13675-r1",
			"b13676-r1", "b13677-r1", "b13678-r1", "b13679-r1",
			"b13680-r1", "b13681-r1", "b13682-r1", "b13683-r1":
			return native.All
		}
	case "prism-llama.cpp":
		switch e.Version {
		case "prism-b10831-9d9efea-r1", "prism-b12128-d7b2896-r1",
			"prism-b12178-03ec600-r1", "prism-b12220-41c86f7-r1",
			"prism-b12232-f702476-r1", "prism-b12303-ba8becb-r1",
			"prism-b12335-2a9effa-r1", "prism-b12368-cefef7c-r1",
			"prism-b12387-38ae4ab-r1", "prism-b12389-d9963a7-r1":
			return native.All
		}
	case "llamAmpere":
		if e.Version == "v0.9.2.4-r1" || e.Version == "v0.9.3-r1" {
			return native.All
		}
	case "llama-cpp-turboquant":
		if e.Version == "tqp-v0.3.0-r1" || e.Version == "tqp-v0.4.0-r1" {
			return native.All
		}
	}
	return 0
}
