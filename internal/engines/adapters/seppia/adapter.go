// Package seppia implements the seppia runtime adapter: it translates
// frozen-contract workloads (docs/contracts/runtime-adapter.md) into
// `seppia serve` argv for both GGUF file sets and safetensors snapshot
// sets, probes the engine readiness endpoint (/readyz) and classifies
// real seppia (C++20/CUDA) stderr failures.
//
// Flag spellings and HTTP route semantics are pinned to upstream
// sfumato-ai/seppia v0.8.2 (commit ea36f3c35904ffc8603fcc630f0da66388678e55),
// verified against docs/CLI.md and src/serve/http.cpp / src/serve/chat.cpp:
//
//   - model loading: `seppia serve <MODEL>` accepts either a `.gguf` file
//     path or a Hugging Face safetensors directory.
//   - host/port: `--host <HOST>` / `--port <PORT>`.
//   - model ID: `--model-id <NAME>` sets the OpenAI/Anthropic model ID
//     advertised on `/v1/models` and accepted on `/v1/chat/completions`.
//   - non-interactive logs: `--no-banner` suppresses the startup banner /
//     progress HUD on stderr.
//   - options: context size → `--ctx <N>`, parallel slots → `--max-batch <N>`
//     (1..64), batch size → `--prefill-chunk <N>`, vision projector →
//     `--vision-path <PATH>`.
//   - readiness: `/readyz` returns HTTP 200 once the model is loaded and
//     HTTP 503 while loading (`/health` returns HTTP 200 even during model
//     load, so HealthCheck probes `/readyz`).
//   - runtime isolation: `HF_HUB_OFFLINE=1` and `NO_COLOR=1` are always
//     set in the sanitized environment alongside HOME/TMPDIR only.
//
// Stdlib-only by contract: this package imports only the standard library
// and the frozen internal/engines/adapters contract package.
package seppia

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/native"
)

const (
	AdapterName    = "seppia"
	AdapterVersion = 1
	maxBatchSlots  = 64
)

var _ adapters.Adapter = (*Adapter)(nil)

type Adapter struct {
	client *http.Client
}

func NewAdapter(client *http.Client) *Adapter {
	return &Adapter{client: adapters.DefaultHTTPClient(client)}
}

func (a *Adapter) Register(r *adapters.Registry) error {
	return adapters.RegisterAdapter("seppia", a, r)
}

// Name implements adapters.Adapter.
func (*Adapter) Name() string { return AdapterName }

// Version implements adapters.Adapter.
func (*Adapter) Version() int { return AdapterVersion }

// Capabilities implements adapters.Adapter for the selected engine build.
//
// Verified against sfumato-ai/seppia v0.8.2 (docs/CLI.md & src/serve/http.cpp):
//   - Formats: gguf and safetensors.
//   - Endpoints: /readyz (health), /v1/models, /v1/chat/completions,
//     /v1/completions (no /v1/embeddings and no image-generation routes).
//   - SupportsVision: true (--vision-path / --mmproj).
//   - SupportsEmbeddings: false.
//   - SupportsFlashAttention: false (no CLI toggle).
//   - SupportsKVCacheQuant: false (unified --quant kv=<fmt> only, not
//     separate K/V types; unquantized default stays permitted).
//   - SupportsStreaming: true.
//   - SupportsGPULayers: engine.Backend != "cpu".
func (a *Adapter) Capabilities(engine adapters.EngineRef) adapters.Capabilities {
	caps := adapters.Capabilities{
		Formats:       []string{"gguf", "safetensors"},
		Architectures: engine.SupportedArchitectures,
		Backends:      nil,
		Endpoints: []adapters.Endpoint{
			adapters.EndpointHealth,
			adapters.EndpointModels,
			adapters.EndpointChatCompletions,
			adapters.EndpointCompletions,
		},
		SupportsVision:          true,
		SupportsEmbeddings:      false,
		SupportsFlashAttention:  false,
		SupportsKVCacheQuant:    false,
		SupportsStreaming:       true,
		SupportsImageGeneration: false,
		SupportsGPULayers:       engine.Backend != "cpu",
	}
	if engine.Backend != "" {
		caps.Backends = []string{engine.Backend}
	}
	return caps
}

// BuildCmd implements adapters.Adapter: validates the workload, host, port
// and capabilities, then translates the workload into `seppia serve` argv
// with a sanitized environment.
func (a *Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	if err := w.Validate(); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: invalid workload: %w", err)
	}
	if err := adapters.ValidateHost(host); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: %w", err)
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: port %d out of range 1..65535", port)
	}
	if err := adapters.ValidatePublicModelID(w.PublicModelID); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: %w", err)
	}
	if err := a.Capabilities(w.Engine).ValidateWorkload(w); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: %w", err)
	}

	format := w.ModelSet.Format
	if format == "" {
		primary, perr := w.PrimaryWeightsPath()
		if perr != nil {
			return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: %w", perr)
		}
		format = strings.TrimPrefix(filepath.Ext(primary), ".")
	}

	var modelArg, workDir string
	switch format {
	case "gguf":
		primary, perr := w.PrimaryWeightsPath()
		if perr != nil {
			return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: %w", perr)
		}
		if !strings.EqualFold(filepath.Ext(primary), ".gguf") {
			return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: workload %q primary weights %q is not a .gguf file", w.ID, primary)
		}
		modelArg = primary
		workDir = filepath.Dir(primary)
	case "safetensors":
		dir, serr := adapters.SnapshotDir(w)
		if serr != nil {
			return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: %w", serr)
		}
		modelArg = dir
		workDir = dir
	default:
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: workload %q has unsupported model format %q (supported: gguf, safetensors)", w.ID, format)
	}

	o := &w.Options
	if o.ParallelSlots > maxBatchSlots {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: parallel_slots %d exceeds seppia --max-batch limit (%d)", o.ParallelSlots, maxBatchSlots)
	}
	if o.GPULayers != nil {
		switch *o.GPULayers {
		case 0:
			return adapters.CmdSpec{}, errors.New("seppia adapter: seppia is a CUDA-only engine and does not support CPU-only execution (--gpu-layers 0)")
		case -1:
			// Engine default: full GPU residency with automatic VRAM-budget MoE spill.
		default:
			return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: seppia manages VRAM via --vram-budget/--moe-host-budget rather than discrete --gpu-layers counts (got %d; omit or use -1)", *o.GPULayers)
		}
	}

	args := []string{
		"serve",
		modelArg,
		"--host", host,
		"--port", strconv.Itoa(port),
		"--no-banner",
	}
	if w.PublicModelID != "" {
		args = append(args, "--model-id", w.PublicModelID)
	}
	if mmproj, ok := w.MMProjPath(); ok {
		args = append(args, "--vision-path", mmproj)
	}
	if o.ContextSize > 0 {
		args = append(args, "--ctx", strconv.Itoa(o.ContextSize))
	}
	if o.ParallelSlots > 0 {
		args = append(args, "--max-batch", strconv.Itoa(o.ParallelSlots))
	}
	if o.BatchSize > 0 {
		args = append(args, "--prefill-chunk", strconv.Itoa(o.BatchSize))
	}

	// Validated extra args (e.g. --profile, --vram-budget, --ple-path,
	// --quant, --device) are appended verbatim, last.
	args = append(args, o.ExtraArgs...)

	return adapters.CmdSpec{
		Executable: w.Engine.ExecutablePath,
		Args:       args,
		Env:        adapters.SanitizedEnv("HF_HUB_OFFLINE=1", "NO_COLOR=1"),
		WorkDir:    workDir,
	}, nil
}

func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	return adapters.ProbeHealth(ctx, a.client, endpoint, "/readyz", nil, nil)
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
			"cuda_error_out_of_memory",
			"cudaerrormemoryallocation",
			"insufficient vram",
			"insufficient memory",
			"cannot allocate memory",
			"failed to allocate",
		},
	},
	{
		Class:   adapters.ErrClassUnsupportedDevice,
		Summary: "no usable CUDA device or driver",
		Markers: []string{
			"no cuda-capable device",
			"cuda driver",
			"no cuda device",
			"unsupported gpu",
			"unsupported compute capability",
			"failed to initialize cuda",
			"libcuda.so",
		},
	},
	{
		Class:   adapters.ErrClassIncompatibleWeights,
		Summary: "model file set is incompatible with seppia (unsupported architecture, quant or corrupted weights)",
		Markers: []string{
			"unsupported architecture",
			"unknown architecture",
			"unsupported model",
			"invalid gguf",
			"invalid magic",
			"failed to load model",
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
			"does not exist",
			"cannot open",
		},
	},
	{
		Class:   adapters.ErrClassInvalidArgs,
		Summary: "engine rejected the argument vector",
		Markers: []string{
			"unknown option",
			"unknown flag",
			"unknown argument",
			"invalid argument",
			"invalid value",
			"mutually exclusive",
			"requires a value",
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
	if publicID != "" {
		return publicID
	}
	if p, err := w.PrimaryWeightsPath(); err == nil {
		return filepath.Base(p)
	}
	return publicID
}

// NativeAPIs lists the POST routes verified for these exact recipe pins.
func (*Adapter) NativeAPIs(e adapters.EngineRef) native.Set {
	if e.Name == "seppia" && (e.Version == "v0.8.2-r1" || e.Version == "v0.8.3-r1") {
		return native.All
	}
	return 0
}
