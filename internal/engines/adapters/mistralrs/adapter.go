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
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

const (
	// AdapterName is the adapter identifier this implementation registers
	// under (EngineRef.Adapter).
	AdapterName = "mistralrs"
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

// Adapter implements adapters.Adapter for mistral.rs's mistralrs server.
// One adapter implementation exists per engine family (ARCHITECTURE.md
// §7); adapters are resolved by (Name, Version) through
// adapters.Registry, and the mistralrs record coexists side by side with
// llama-server and ik-llama-server.
type Adapter struct {
	// client is the HTTP client used by HealthCheck. It is never nil
	// (NewAdapter installs a default).
	client *http.Client
}

// NewAdapter returns a mistralrs adapter. client may be nil, in which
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
		return errors.New("mistralrs adapter: cannot register a nil adapter")
	}
	if r == nil {
		return errors.New("mistralrs adapter: cannot register into a nil registry")
	}
	return r.Register(a)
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
	if err := validateHost(host); err != nil {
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
		snapshotDir, serr := snapshotDirFor(w)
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
		Env:        sanitizedEnv(),
		WorkDir:    workDir,
	}, nil
}

// snapshotDirFor locates the safetensors snapshot directory of a workload:
// the parent directory of its config.json member. The root config.json is
// REQUIRED (frozen 3A snapshot sets always carry it; mistral.rs needs it
// to determine the model type — without it the loader fails with
// "Auto loader could not determine model type: missing `config.json`").
func snapshotDirFor(w adapters.Workload) (string, error) {
	for _, m := range w.Members {
		if m.Role == adapters.RoleConfig && filepath.Base(m.RelativePath) == "config.json" {
			return filepath.Dir(m.AbsPath), nil
		}
	}
	return "", fmt.Errorf("workload %q: safetensors workload has no config.json member (a complete safetensors snapshot set requires it)", w.ID)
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
// copied from the manager process, and only when set; loader overrides
// (LD_PRELOAD, LD_LIBRARY_PATH, ...), tokens (HF_TOKEN, ...), bearer keys
// and every other inherited variable can never leak, by construction.
//
// HF_HUB_OFFLINE=1 is ALWAYS set (workstream 3B): the workload's model
// files are already local, and mistral.rs honors HF_HUB_OFFLINE (verified
// in mistralrs-core/src/pipeline/hf.rs at the pinned commit: truthy
// values 1/true/yes/on), so the engine NEVER phones home to Hugging Face
// at runtime — a hard offline/security guarantee.
func sanitizedEnv() []string {
	env := []string{"HF_HUB_OFFLINE=1"}
	for _, key := range []string{"HOME", "TMPDIR"} {
		if v, ok := os.LookupEnv(key); ok && v != "" {
			env = append(env, key+"="+v)
		}
	}
	return env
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

// errorPatterns classifies real mistral.rs (Rust/Candle/axum) stderr
// failures at the pinned v0.9.5 commit. Markers marked (v0.9.5) were
// captured empirically from the upstream release binary or its source
// (docs/evidence/3B-mistralrs-audit-report.md). Order matters: the
// address-in-use check comes first because it is the only retryable class
// and must win over co-occurring noise; memory comes before device so
// "CUDA error: out of memory" is not misread as a device problem; model
// file-set content failures (incompatible weights) come before generic
// file-open failures (model not found).
var errorPatterns = []errorPattern{
	{
		class:   adapters.ErrClassAddressInUse,
		summary: "port already bound; retry with a fresh ephemeral port",
		markers: []string{
			"address already in use", // Rust/OS: "Address already in use (os error 98)"
			"eaddrinuse",
			"failed to bind", // v0.9.5: "Failed to bind MCP server to ..." / axum bind failures
		},
	},
	{
		class:   adapters.ErrClassInsufficientMemory,
		summary: "engine ran out of memory (RAM or VRAM)",
		markers: []string{
			"out of memory",            // v0.9.5/CUDA: "CUDA error: out of memory"
			"cuda_error_out_of_memory", // v0.9.5/CUDA: "CUDA_ERROR_OUT_OF_MEMORY"
			"memory allocation",        // Rust: "memory allocation of N bytes failed"
			"cannot allocate memory",
			"failed to allocate",
		},
	},
	{
		class:   adapters.ErrClassUnsupportedDevice,
		summary: "no usable device or driver for the requested backend",
		markers: []string{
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
		class:   adapters.ErrClassIncompatibleWeights,
		summary: "model file set is incompatible with this engine build (unknown architecture, unsupported quant or corrupted weights)",
		markers: []string{
			"could not determine model type", // v0.9.5: "Auto loader could not determine model type: missing `config.json` ..."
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
		class:   adapters.ErrClassModelNotFound,
		summary: "engine could not find or open the model file set",
		markers: []string{
			"does not exist or is not a file", // v0.9.5: "Local quantized model file `...` does not exist or is not a file"
			"no such file or directory",
			"model not found",
			"could not find model",
		},
	},
	{
		class:   adapters.ErrClassInvalidArgs,
		summary: "engine rejected the argument vector",
		markers: []string{
			"unexpected argument", // v0.9.5 clap: "error: unexpected argument '--x' found"
			"invalid value for",
			"error: invalid",
			"invalid argument",
		},
	},
}

// ParseError implements adapters.Adapter: it classifies a bounded stderr
// tail from a failed mistralrs process into one of the frozen error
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

// servedModelID is the fixed model ID mistralrs serve reports for its
// single resident model (verified in mistralrs-server-core/src/handlers.rs
// at the pinned commit: /v1/models lists the resident model as "default").
const servedModelID = "default"

// TranslateModelID implements adapters.Adapter: mistralrs serve names its
// resident model "default" regardless of the source path (verified), and
// v0.9.5 has no alias flag; the router translates the public model ID
// onto that fixed ID (ARCHITECTURE.md §9: "translating the public model
// ID if the adapter requires it").
func (*Adapter) TranslateModelID(_ string, _ adapters.Workload) string {
	return servedModelID
}

// boundedText truncates s to at most max bytes for one-line diagnostic
// messages.
func boundedText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}
