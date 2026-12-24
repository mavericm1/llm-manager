// Package mistralrs implements the mistral.rs runtime adapter
// (workstream 3B, Rust engine): it translates frozen-contract workloads
// (docs/contracts/runtime-adapter.md) into mistralrs serve argv for BOTH
// safetensors snapshot sets and GGUF file sets, probes the engine health
// endpoint and classifies real mistral.rs (Rust/Candle) stderr failures
// (ARCHITECTURE.md §5 P2: "Rust driver, safetensors set support and
// adapter conformance", §11 Phase 3 task 3B).
//
// The flag spellings are pinned to upstream mistral.rs v0.9.5
// (commit 465191d0b0a7e2432d327b0de06204ab3f94d3a2), verified live
// against the upstream CPU release binary's `mistralrs --help` and
// `mistralrs serve --help` inside a bare ubuntu:22.04 container plus the
// v0.9.5 source (docs/evidence/3B-mistralrs-audit-report.md):
//
//   - safetensors: `serve -m <snapshot-dir> --format plain` — `-m/--model-id`
//     accepts "Hugging Face model ID or local model directory"; the
//     snapshot directory is discovered from the workload's config.json
//     member and every sibling (shards, tokenizer, index) is found by
//     convention inside it (ARCHITECTURE.md §3).
//   - GGUF: `serve -f <file.gguf>[;<file2.gguf>] --format gguf` —
//     `-f/--quantized-file` takes semicolon-separated GGUF filenames
//     (split GGUF shards); upstream requires all shards to share one
//     parent directory when `-m` is omitted (verified error: "Quantized
//     model shards must share one parent directory when `--model-id` is
//     omitted"), which this adapter enforces pre-spawn.
//   - host/port: `--host <HOST>` / `--port <PORT>` (upstream defaults
//     0.0.0.0:1234; the manager always binds the reserved ephemeral
//     loopback port explicitly).
//   - headless: `--no-ui` disables the built-in web UI (served at /ui).
//   - options: context size → `--max-model-len`, parallel slots →
//     `--max-seqs` ("Maximum concurrent sequences"), batch size →
//     `--max-num-batched-tokens` (paged-attention scheduler batch).
//     There is NO threads flag and NO flash-attention flag in v0.9.5;
//     KV-cache quantization is a single unified `--pa-cache-type
//     auto|f8e4m3` (not separate K/V types), so the adapter reports
//     SupportsKVCacheQuant false and quantized KV requests are rejected
//     pre-spawn with an actionable message instead of being silently
//     dropped or mistranslated.
//   - /health returns the plain-text body "OK" with HTTP 200 once the
//     server is up (the router binds only after the model loaded, so a
//     dial error while the context is live means "still loading").
//   - /v1/models lists the resident model under the fixed ID "default"
//     (verified in mistralrs-server-core/src/handlers.rs), so
//     TranslateModelID maps every public ID onto "default".
//   - runtime isolation: HF_HUB_OFFLINE=1 is always set in the sanitized
//     environment (verified honored by mistralrs-core/src/pipeline/hf.rs:
//     truthy values 1/true/yes/on), so the engine NEVER phones home to
//     Hugging Face at runtime — every model file is already local.
//
// Stdlib-only by contract: this package imports only the standard library
// and the frozen internal/engines/adapters contract package (plus
// internal/store for the model-set types the workload carries).
package mistralrs

import (
	"context"
	"fmt"
	"net/http"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/native"
)

const (
	AdapterName    = "mistralrs"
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
	return adapters.RegisterAdapter("mistralrs", a, r)
}

// Name implements adapters.Adapter.
func (*Adapter) Name() string { return AdapterName }

// Version implements adapters.Adapter.
func (*Adapter) Version() int { return AdapterVersion }

// Capabilities implements adapters.Adapter for the selected engine build.
//
// Every feature flag is verified against the live v0.9.5
// `mistralrs serve --help` (see the package doc and the evidence report):
//
//   - Formats: safetensors (plain) AND gguf — one executable serves both.
//   - Architectures: preserved verbatim from EngineRef (frozen nil =
//     unknown vs empty = tested-none distinction).
//   - SupportsVision: true — `serve multimodal` plus the `--mmproj`
//     GGUF projector override are verified v0.9.5 flags.
//   - SupportsEmbeddings: true — the /v1/embeddings route and the
//     `serve embedding` subcommand are verified.
//   - SupportsFlashAttention: false — v0.9.5 has NO flash-attention
//     flag; attention is paged (`--paged-attn`), which is not the
//     contract's FlashAttention option. Explicit flash-attention requests
//     are rejected pre-spawn.
//   - SupportsKVCacheQuant: false — the only KV-cache quantization knob
//     is the unified `--pa-cache-type auto|f8e4m3` (one type for K and V
//     together); the contract's separate KVCacheTypeK/KVCacheTypeV cannot
//     be represented faithfully, so quantized KV requests are rejected
//     pre-spawn instead of silently mistranslated. f16/bf16 (unquantized)
//     remain the supported default.
//   - SupportsStreaming: true — SSE `stream: true` chat completions
//     (verified `[DONE]` stream termination in the v0.9.5 binary).
//   - SupportsGPULayers: engine.Backend != "cpu" — a CPU-only build
//     cannot offload layers; nonzero offload is rejected pre-spawn on
//     such engines (Capabilities.ValidateWorkload rejects nonzero
//     offload pre-spawn). An unknown backend ("" on external binaries)
//     is not known to be CPU-only, so offload stays permitted there.
func (a *Adapter) Capabilities(engine adapters.EngineRef) adapters.Capabilities {
	caps := adapters.Capabilities{
		Formats: []string{"safetensors", "gguf"},
		// Frozen nil-vs-empty distinction: passed through untouched.
		Architectures: engine.SupportedArchitectures,
		Backends:      nil,
		// mistralrs serve exposes ONLY the text-generation endpoint set:
		// /health, /v1/models, /v1/chat/completions, /v1/completions,
		// /v1/embeddings (verified route registry in v0.9.5). The image
		// endpoints (images.generations, images.edits) belong to
		// diffusion engines and must NEVER be advertised here: the
		// router's pre-residency capability gate would otherwise
		// cold-load an LLM for a POST /v1/images/generations request
		// that can only 404 upstream.
		Endpoints: []adapters.Endpoint{
			adapters.EndpointHealth,
			adapters.EndpointModels,
			adapters.EndpointChatCompletions,
			adapters.EndpointCompletions,
			adapters.EndpointEmbeddings,
		},
		SupportsVision:          true,  // serve multimodal + --mmproj (GGUF)
		SupportsEmbeddings:      true,  // /v1/embeddings + serve embedding
		SupportsFlashAttention:  false, // no flash-attn flag in v0.9.5
		SupportsKVCacheQuant:    false, // unified --pa-cache-type only
		SupportsStreaming:       true,  // SSE stream: true
		SupportsImageGeneration: false, // mistralrs serves no image endpoints
		SupportsGPULayers:       engine.Backend != "cpu",
	}
	if engine.Backend != "" {
		caps.Backends = []string{engine.Backend}
	}
	return caps
}

// BuildCmd implements adapters.Adapter: it validates the workload, the
// host and the port, runs the pre-spawn capability validation
// (Capabilities.ValidateWorkload) and only then translates the workload
// into the exact v0.9.5-verified mistralrs serve argv with an explicit
// sanitized environment (never the inherited one: no loader overrides
// such as LD_*, no HF_TOKEN or bearer keys — ARCHITECTURE.md §7 step 3).
//
// safetensors file sets: the snapshot directory containing config.json is
// located from the workload members and passed as `-m <dir> --format
// plain`; mistralrs discovers the shards, tokenizer and index inside the
// directory by convention. GGUF file sets: every weights member must be
// a .gguf file sharing one parent directory (upstream requirement) and
// is passed as a semicolon-separated `-f` list with `--format gguf`; a
// vision workload adds `--mmproj`.
func (a *Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	if err := w.Validate(); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: invalid workload: %w", err)
	}
	if err := adapters.ValidateHost(host); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: %w", err)
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: port %d out of range 1..65535", port)
	}
	// Pre-spawn capability validation (ARCHITECTURE.md §7: "Reject
	// unsupported requested features before spawn"): invalid workload,
	// unsupported format, unsupported known architecture, embeddings,
	// vision, flash attention, KV-cache quantization and GPU layer
	// offload are all rejected here, before any argv exists.
	if err := a.Capabilities(w.Engine).ValidateWorkload(w); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: %w", err)
	}

	format := w.ModelSet.Format
	if format == "" {
		primary, perr := w.PrimaryWeightsPath()
		if perr != nil {
			return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: %w", perr)
		}
		format = strings.TrimPrefix(filepath.Ext(primary), ".")
	}

	var args []string
	var workDir string
	switch format {
	case "safetensors":
		snapshotDir, serr := adapters.SnapshotDir(w)
		if serr != nil {
			return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: %w", serr)
		}
		if _, ok := w.MMProjPath(); ok {
			// Verified upstream constraint: "`--mmproj` requires GGUF
			// format" — a projector member on a safetensors set can
			// never be served and is rejected before spawn.
			return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: workload %q has an mmproj member but format %q is not GGUF (mistral.rs --mmproj requires GGUF format)", w.ID, format)
		}
		args = []string{
			"serve",
			// -m accepts a local model directory (verified v0.9.5
			// help: "Hugging Face model ID or local model
			// directory"); the snapshot siblings are discovered by
			// convention inside it.
			"-m", snapshotDir,
			"--format", "plain",
		}
		workDir = snapshotDir
	case "gguf":
		files, dir, ferr := ggufFilesFor(w)
		if ferr != nil {
			return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: %w", ferr)
		}
		args = []string{
			"serve",
			// -f takes semicolon-separated GGUF filenames (split GGUF
			// shards included); the suffix selects the format, which
			// is pinned explicitly for determinism.
			"-f", strings.Join(files, ";"),
			"--format", "gguf",
		}
		if mmproj, ok := w.MMProjPath(); ok {
			args = append(args, "--mmproj", mmproj)
		}
		workDir = dir
	default:
		return adapters.CmdSpec{}, fmt.Errorf("mistralrs adapter: workload %q has unsupported model format %q (supported: safetensors, gguf)", w.ID, format)
	}

	args = append(args,
		"--host", host,
		"--port", strconv.Itoa(port),
		// Keep the server headless: no built-in web UI at /ui.
		"--no-ui",
	)

	o := &w.Options
	if o.ContextSize > 0 {
		args = append(args, "--max-model-len", strconv.Itoa(o.ContextSize))
	}
	if o.ParallelSlots > 0 {
		args = append(args, "--max-seqs", strconv.Itoa(o.ParallelSlots))
	}
	if o.BatchSize > 0 {
		args = append(args, "--max-num-batched-tokens", strconv.Itoa(o.BatchSize))
	}
	// GPU layer mapping (v0.9.5 device flags): 0 = CPU only → --cpu;
	// nil/-1 = engine default device mapping (omit); n > 0 → explicit
	// device layer map on ordinal 0. A CPU-backend engine never reaches
	// the nonzero cases: ValidateWorkload already rejected them
	// pre-spawn (SupportsGPULayers false).
	if o.GPULayers != nil {
		switch *o.GPULayers {
		case 0:
			args = append(args, "--cpu")
		case -1:
			// Engine default: automatic device mapping (omit).
		default:
			args = append(args, "--device-layers", "0:"+strconv.Itoa(*o.GPULayers))
		}
	}
	// Threads has no v0.9.5 serve flag: the engine default applies.
	// FlashAttention/KV-cache quantization were rejected pre-spawn by
	// ValidateWorkload when explicitly requested (capabilities false);
	// unquantized f16/bf16 needs no flag.

	// Validated extra args (no NUL bytes, enforced by Workload.Validate)
	// are appended verbatim, last.
	args = append(args, o.ExtraArgs...)

	return adapters.CmdSpec{
		Executable: w.Engine.ExecutablePath,
		Args:       args,
		Env:        adapters.SanitizedEnv("HF_HUB_OFFLINE=1"),
		WorkDir:    workDir,
	}, nil
}

// ggufFilesFor collects the GGUF weights file paths of a workload in
// deterministic (sorted) order and returns their shared parent directory.
// Single GGUF and split GGUF sets are both supported: upstream accepts
// semicolon-separated filenames on -f and REQUIRES all shards to share
// one parent directory when -m is omitted (verified v0.9.5 error:
// "Quantized model shards must share one parent directory when
// `--model-id` is omitted").
func ggufFilesFor(w adapters.Workload) ([]string, string, error) {
	var files []string
	dir := ""
	for _, m := range w.Members {
		if m.Role != adapters.RoleWeights && m.Role != adapters.RoleWeightsShard {
			continue
		}
		if !strings.EqualFold(filepath.Ext(m.AbsPath), ".gguf") {
			return nil, "", fmt.Errorf("workload %q: GGUF workload member %q is not a .gguf file", w.ID, m.RelativePath)
		}
		mdir := filepath.Dir(m.AbsPath)
		if dir == "" {
			dir = mdir
		} else if dir != mdir {
			return nil, "", fmt.Errorf("workload %q: GGUF shards do not share one parent directory (%q vs %q); mistral.rs requires all shards in one directory when --model-id is omitted", w.ID, dir, mdir)
		}
		files = append(files, m.AbsPath)
	}
	if len(files) == 0 {
		return nil, "", fmt.Errorf("workload %q: no GGUF weights member", w.ID)
	}
	sort.Strings(files)
	return files, dir, nil
}

// HealthCheck implements adapters.Adapter: it GETs <endpoint>/health with
// a bounded (64 KiB) body read and no redirects, and distinguishes
// loading, ready and terminal failure while honoring context cancellation
// (docs/contracts/runtime-adapter.md §7, §9.5).
//
// mistral.rs /health semantics (verified in the v0.9.5 source,
// mistralrs-server-core/src/handlers.rs): the route returns the
// plain-text body "OK" with HTTP 200; the HTTP router binds only after
// the model finished loading, so:
//
//   - HTTP 200 → HealthReady (the body is informational);
//   - HTTP 503 → HealthLoading;
//   - connection refused / dial error while the context is live →
//     HealthLoading (the engine has not bound its socket yet);
//   - canceled context → HealthFailed wrapping ctx.Err();
//   - other terminal 4xx/5xx → HealthFailed.
func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	return adapters.ProbeHealth(ctx, a.client, endpoint, "/health", nil, nil)
}

var errorPatterns = []adapters.ErrorPattern{
	{
		Class:   adapters.ErrClassAddressInUse,
		Summary: "port already bound; retry with a fresh ephemeral port",
		Markers: []string{
			"address already in use",
			"eaddrinuse",
			"failed to bind",
		},
	},
	{
		Class:   adapters.ErrClassInsufficientMemory,
		Summary: "engine ran out of memory (RAM or VRAM)",
		Markers: []string{
			"out of memory",
			"cuda_error_out_of_memory",
			"memory allocation",
			"cannot allocate memory",
			"failed to allocate",
		},
	},
	{
		Class:   adapters.ErrClassUnsupportedDevice,
		Summary: "no usable device or driver for the requested backend",
		Markers: []string{
			"no cuda-capable device",
			"cuda driver",
			"no compatible gpu",
			"no device found",
			"unsupported device",
			"vulkan loader not found",
			"failed to initialize cuda",
		},
	},
	{
		Class:   adapters.ErrClassIncompatibleWeights,
		Summary: "model file set is incompatible with this engine build (unknown architecture, unsupported quant or corrupted weights)",
		Markers: []string{
			"could not determine model type",
			"unknown model architecture",
			"unknown architecture",
			"unsupported architecture",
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
			"does not exist or is not a file",
			"no such file or directory",
			"model not found",
			"could not find model",
		},
	},
	{
		Class:   adapters.ErrClassInvalidArgs,
		Summary: "engine rejected the argument vector",
		Markers: []string{
			"unexpected argument",
			"invalid value for",
			"error: invalid",
			"invalid argument",
		},
	},
}

func (a *Adapter) ParseError(stderrTail string) adapters.ClassifiedError {
	return adapters.ClassifyStderr(stderrTail, errorPatterns)
}

const servedModelID = "default"

func (*Adapter) TranslateModelID(_ string, _ adapters.Workload) string {
	return servedModelID
}

// NativeAPIs lists the POST routes verified for these exact recipe pins.
func (*Adapter) NativeAPIs(e adapters.EngineRef) native.Set {
	if e.Name == "mistral.rs" && (e.Version == "v0.9.4-r1" || e.Version == "v0.9.5-r1") {
		return native.All
	}
	return 0
}
