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
	AdapterName = "seppia"
	// AdapterVersion is the frozen runtime adapter contract version this
	// implementation satisfies (docs/contracts/runtime-adapter.md §12).
	AdapterVersion = 1
)

const (
	// maxHealthBodyBytes bounds the /readyz response body read (64 KiB).
	maxHealthBodyBytes = 64 << 10
	// maxStderrTailBytes bounds the stderr tail ParseError keeps.
	maxStderrTailBytes = 64 << 10
	// maxMessageBytes bounds the body excerpt embedded in HealthResult.
	maxMessageBytes = 256
	// maxBatchSlots is seppia's documented --max-batch upper bound (1..64).
	maxBatchSlots = 64
)

// Compile-time proof that Adapter satisfies the frozen contract.
var _ adapters.Adapter = (*Adapter)(nil)

// Adapter implements adapters.Adapter for sfumato-ai/seppia.
type Adapter struct {
	client *http.Client
}

// NewAdapter returns a seppia adapter. client may be nil, in which case a
// default client with a 5s timeout is used; HealthCheck still enforces the
// contract's no-redirect policy per probe.
func NewAdapter(client *http.Client) *Adapter {
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	return &Adapter{client: client}
}

// Register adds the adapter to r under (AdapterName, AdapterVersion).
func (a *Adapter) Register(r *adapters.Registry) error {
	if a == nil {
		return errors.New("seppia adapter: cannot register a nil adapter")
	}
	if r == nil {
		return errors.New("seppia adapter: cannot register into a nil registry")
	}
	return r.Register(a)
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
	if err := validateHost(host); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: %w", err)
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("seppia adapter: port %d out of range 1..65535", port)
	}
	if err := validatePublicModelID(w.PublicModelID); err != nil {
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
		dir, serr := snapshotDirFor(w)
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
		Env:        sanitizedEnv(),
		WorkDir:    workDir,
	}, nil
}

// snapshotDirFor locates the safetensors snapshot directory containing
// config.json.
func snapshotDirFor(w adapters.Workload) (string, error) {
	for _, m := range w.Members {
		if m.Role == adapters.RoleConfig && filepath.Base(m.RelativePath) == "config.json" {
			return filepath.Dir(m.AbsPath), nil
		}
	}
	return "", fmt.Errorf("workload %q: safetensors workload has no config.json member", w.ID)
}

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

func validatePublicModelID(id string) error {
	for i := 0; i < len(id); i++ {
		if id[i] < 0x20 || id[i] == 0x7f {
			return fmt.Errorf("public_model_id %q contains control characters", id)
		}
	}
	return nil
}

// sanitizedEnv builds the explicit minimal environment for seppia
// (ARCHITECTURE.md §7 step 3): no LD_* overrides, no HF_TOKEN or bearer
// keys. HF_HUB_OFFLINE=1 prevents runtime Hub fetches and NO_COLOR=1 keeps
// stderr logs plain text.
func sanitizedEnv() []string {
	env := []string{"HF_HUB_OFFLINE=1", "NO_COLOR=1"}
	for _, key := range []string{"HOME", "TMPDIR"} {
		if v, ok := os.LookupEnv(key); ok && v != "" {
			env = append(env, key+"="+v)
		}
	}
	return env
}

// HealthCheck implements adapters.Adapter: probes GET <endpoint>/readyz
// with a bounded 64 KiB body read and no redirects.
//
// Verified against sfumato-ai/seppia v0.8.2 src/serve/http.cpp:
//   - /readyz returns HTTP 200 {"status":"ok","ready":true,...} once the
//     model is loaded and serving.
//   - /readyz returns HTTP 503 {"status":"loading"|"draining","ready":false,...}
//     while the model is still loading. (/health returns HTTP 200 even
//     during load, so /readyz is the authoritative readiness probe.)
//   - dial errors while ctx is live indicate the socket is not bound yet →
//     HealthLoading.
func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	if err := ctx.Err(); err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "health probe canceled: " + err.Error(),
			Err:     err,
		}
	}
	url := strings.TrimSuffix(endpoint, "/") + "/readyz"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "invalid health endpoint " + strconv.Quote(endpoint) + ": " + err.Error(),
			Err:     err,
		}
	}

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

type errorPattern struct {
	class   adapters.ErrorClass
	summary string
	markers []string
}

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
		class:   adapters.ErrClassUnsupportedDevice,
		summary: "no usable CUDA device or driver",
		markers: []string{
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
		class:   adapters.ErrClassIncompatibleWeights,
		summary: "model file set is incompatible with seppia (unsupported architecture, quant or corrupted weights)",
		markers: []string{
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
		class:   adapters.ErrClassModelNotFound,
		summary: "engine could not find or open the model file set",
		markers: []string{
			"no such file or directory",
			"model not found",
			"does not exist",
			"cannot open",
		},
	},
	{
		class:   adapters.ErrClassInvalidArgs,
		summary: "engine rejected the argument vector",
		markers: []string{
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

// ParseError implements adapters.Adapter.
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

// TranslateModelID implements adapters.Adapter: BuildCmd passes
// w.PublicModelID via --model-id, so seppia serves that exact ID.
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

func boundedText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}
