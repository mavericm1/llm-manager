package mistralrs

import (
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// testWorkload returns a valid single-weight CPU GGUF workload for
// adapter tests, targeting the mistral.rs engine.
func testWorkload() adapters.Workload {
	return adapters.Workload{
		ID: "mistralrs-workload",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/models/test",
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "model.gguf",
			AbsPath:      "/models/test/model.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("a", 64),
		}},
		Engine: adapters.EngineRef{
			Digest:           strings.Repeat("e", 64),
			ExecutableSHA256: strings.Repeat("f", 64),
			ExecutablePath:   "/engines/mistral.rs/mistralrs",
			Name:             "mistral.rs",
			Variant:          "cpu-generic",
			Version:          "v0.9.5-r1",
			Adapter:          AdapterName,
			AdapterVersion:   AdapterVersion,
			Backend:          "cpu",
			Linkage:          adapters.LinkageFullyStatic,
			Origin:           adapters.OriginLocalBuild,
		},
	}
}

// safetensorsWorkload returns a valid safetensors snapshot workload with
// the frozen 3A member roles (weights, config, tokenizer).
func safetensorsWorkload() adapters.Workload {
	w := testWorkload()
	w.ModelSet.Format = "safetensors"
	w.Members = []adapters.ResolvedMember{
		{
			Role:         adapters.RoleWeights,
			RelativePath: "model-00001-of-00002.safetensors",
			AbsPath:      "/models/test/model-00001-of-00002.safetensors",
			Size:         2048,
			SHA256:       strings.Repeat("a", 64),
		},
		{
			Role:         adapters.RoleWeights,
			RelativePath: "model-00002-of-00002.safetensors",
			AbsPath:      "/models/test/model-00002-of-00002.safetensors",
			Size:         1024,
			SHA256:       strings.Repeat("b", 64),
		},
		{
			Role:         adapters.RoleConfig,
			RelativePath: "config.json",
			AbsPath:      "/models/test/config.json",
			Size:         512,
			SHA256:       strings.Repeat("c", 64),
		},
		{
			Role:         adapters.RoleTokenizer,
			RelativePath: "tokenizer.json",
			AbsPath:      "/models/test/tokenizer.json",
			Size:         256,
			SHA256:       strings.Repeat("e", 64),
		},
	}
	return w
}

// ---------------------------------------------------------------------------
// Registration and identity.
// ---------------------------------------------------------------------------

func TestRegisterAndIdentity(t *testing.T) {
	a := NewAdapter(nil)
	if a.Name() != "mistralrs" {
		t.Errorf("Name() = %q, want %q", a.Name(), "mistralrs")
	}
	if a.Version() != 1 {
		t.Errorf("Version() = %d, want 1", a.Version())
	}
	r := adapters.NewRegistry()
	if err := a.Register(r); err != nil {
		t.Fatalf("Register: %v", err)
	}
	got, err := r.Lookup("mistralrs", 1)
	if err != nil {
		t.Fatalf("registry Get: %v", err)
	}
	if got.Name() != "mistralrs" {
		t.Errorf("registry returned adapter %q", got.Name())
	}
	// Duplicate registration is rejected.
	if err := a.Register(r); err == nil {
		t.Error("duplicate Register should fail")
	}
	// Nil guards.
	var nilAdapter *Adapter
	if err := nilAdapter.Register(r); err == nil {
		t.Error("nil adapter Register should fail")
	}
	if err := a.Register(nil); err == nil {
		t.Error("nil registry Register should fail")
	}
}

// ---------------------------------------------------------------------------
// Capabilities.
// ---------------------------------------------------------------------------

func TestCapabilities(t *testing.T) {
	a := NewAdapter(nil)
	caps := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: nil})

	if len(caps.Formats) != 2 || caps.Formats[0] != "safetensors" || caps.Formats[1] != "gguf" {
		t.Errorf("Formats = %v, want [safetensors gguf]", caps.Formats)
	}
	// Frozen nil-vs-empty distinction: preserved verbatim.
	if caps.Architectures != nil {
		t.Errorf("Architectures = %v, want nil (preserved)", caps.Architectures)
	}
	// mistralrs advertises exactly its text-generation endpoint set —
	// and NEVER the image endpoints (the router's pre-residency
	// capability gate must reject image requests on chat models before
	// any cold-load).
	wantEndpoints := []adapters.Endpoint{
		adapters.EndpointHealth,
		adapters.EndpointModels,
		adapters.EndpointChatCompletions,
		adapters.EndpointCompletions,
		adapters.EndpointEmbeddings,
	}
	if !slices.Equal(caps.Endpoints, wantEndpoints) {
		t.Errorf("Endpoints = %v, want exactly %v", caps.Endpoints, wantEndpoints)
	}
	for _, e := range []adapters.Endpoint{adapters.EndpointImagesGenerations, adapters.EndpointImagesEdits} {
		if caps.SupportsEndpoint(e) {
			t.Errorf("chat engine must not advertise endpoint %q", e)
		}
	}
	if caps.SupportsImageGeneration {
		t.Error("mistralrs must report SupportsImageGeneration false")
	}
	if !caps.SupportsVision || !caps.SupportsEmbeddings || !caps.SupportsStreaming {
		t.Error("vision/embeddings/streaming must be supported (verified v0.9.5 flags/routes)")
	}
	if caps.SupportsFlashAttention {
		t.Error("SupportsFlashAttention must be false (no v0.9.5 flash-attn flag)")
	}
	if caps.SupportsKVCacheQuant {
		t.Error("SupportsKVCacheQuant must be false (unified --pa-cache-type cannot express separate K/V)")
	}
	if caps.SupportsGPULayers {
		t.Error("SupportsGPULayers must be false for a cpu backend")
	}
	if len(caps.Backends) != 1 || caps.Backends[0] != "cpu" {
		t.Errorf("Backends = %v, want [cpu]", caps.Backends)
	}

	// Unknown backend ("": external binary) keeps offload permitted.
	capsExt := a.Capabilities(adapters.EngineRef{Backend: ""})
	if !capsExt.SupportsGPULayers {
		t.Error("SupportsGPULayers must stay permitted for unknown backend")
	}
	// Supported architectures pass through.
	archs := []string{"llama"}
	capsArch := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: archs})
	if len(capsArch.Architectures) != 1 || capsArch.Architectures[0] != "llama" {
		t.Errorf("Architectures = %v, want passthrough", capsArch.Architectures)
	}
}

// ---------------------------------------------------------------------------
// BuildCmd: GGUF.
// ---------------------------------------------------------------------------

func TestBuildCmdGGUF(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Options = adapters.RuntimeOptions{
		ContextSize:   4096,
		ParallelSlots: 8,
		BatchSize:     2048,
	}

	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if spec.Executable != w.Engine.ExecutablePath {
		t.Errorf("Executable = %q, want %q", spec.Executable, w.Engine.ExecutablePath)
	}
	if spec.WorkDir != "/models/test" {
		t.Errorf("WorkDir = %q, want /models/test", spec.WorkDir)
	}

	joined := strings.Join(spec.Args, " ")
	for _, want := range []string{
		"serve",
		"-f /models/test/model.gguf",
		"--format gguf",
		"--host 127.0.0.1",
		"--port 12345",
		"--no-ui",
		"--max-model-len 4096",
		"--max-seqs 8",
		"--max-num-batched-tokens 2048",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("argv missing %q; got %q", want, joined)
		}
	}
	// No threads flag exists in v0.9.5; nothing thread-like may appear.
	if strings.Contains(joined, "-nt") || strings.Contains(joined, "--threads") {
		t.Errorf("argv must not contain a threads flag: %q", joined)
	}
	// Sanitized environment: HF_HUB_OFFLINE always, no inherited junk.
	if !hasEnv(spec.Env, "HF_HUB_OFFLINE=1") {
		t.Errorf("sanitized env missing HF_HUB_OFFLINE=1: %v", spec.Env)
	}
	for _, e := range spec.Env {
		if strings.HasPrefix(e, "LD_") || strings.HasPrefix(e, "HF_TOKEN") || strings.HasPrefix(e, "PATH=") {
			t.Errorf("sanitized env leaked %q", e)
		}
	}
}

func TestBuildCmdGGUFSplitShards(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.ModelSet.Format = "gguf"
	w.Members = []adapters.ResolvedMember{
		{
			Role:         adapters.RoleWeightsShard,
			RelativePath: "model-00001-of-00002.gguf",
			AbsPath:      "/models/test/model-00001-of-00002.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("a", 64),
		},
		{
			Role:         adapters.RoleWeightsShard,
			RelativePath: "model-00002-of-00002.gguf",
			AbsPath:      "/models/test/model-00002-of-00002.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("b", 64),
		},
	}

	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	// Semicolon-separated -f list, sorted deterministically.
	var gotF string
	for i, arg := range spec.Args {
		if arg == "-f" && i+1 < len(spec.Args) {
			gotF = spec.Args[i+1]
		}
	}
	want := "/models/test/model-00001-of-00002.gguf;/models/test/model-00002-of-00002.gguf"
	if gotF != want {
		t.Errorf("-f = %q, want %q", gotF, want)
	}
}

func TestBuildCmdGGUFShardsSplitDirRejected(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Members = []adapters.ResolvedMember{
		{
			Role:         adapters.RoleWeightsShard,
			RelativePath: "a/model-00001-of-00002.gguf",
			AbsPath:      "/models/test/a/model-00001-of-00002.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("a", 64),
		},
		{
			Role:         adapters.RoleWeightsShard,
			RelativePath: "b/model-00002-of-00002.gguf",
			AbsPath:      "/models/test/b/model-00002-of-00002.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("b", 64),
		},
	}
	_, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err == nil {
		t.Fatal("expected rejection when GGUF shards span directories")
	}
	if !strings.Contains(err.Error(), "one parent directory") {
		t.Errorf("error should mention the shared-parent-dir requirement: %v", err)
	}
}

func TestBuildCmdGGUFWithMMProj(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Options.Vision = true
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj.gguf",
		AbsPath:      "/models/test/mmproj.gguf",
		Size:         512,
		SHA256:       strings.Repeat("c", 64),
	})

	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	joined := strings.Join(spec.Args, " ")
	if !strings.Contains(joined, "--mmproj /models/test/mmproj.gguf") {
		t.Errorf("argv missing --mmproj: %q", joined)
	}
}

// ---------------------------------------------------------------------------
// BuildCmd: safetensors.
// ---------------------------------------------------------------------------

func TestBuildCmdSafetensors(t *testing.T) {
	a := NewAdapter(nil)
	w := safetensorsWorkload()
	w.Options.ContextSize = 8192

	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	joined := strings.Join(spec.Args, " ")
	for _, want := range []string{
		"serve",
		"-m /models/test",
		"--format plain",
		"--host 127.0.0.1",
		"--port 12345",
		"--no-ui",
		"--max-model-len 8192",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("argv missing %q; got %q", want, joined)
		}
	}
	if spec.WorkDir != "/models/test" {
		t.Errorf("WorkDir = %q, want the snapshot dir /models/test", spec.WorkDir)
	}
}

func TestBuildCmdSafetensorsMissingConfigRejected(t *testing.T) {
	a := NewAdapter(nil)
	w := safetensorsWorkload()
	// Drop the config.json member: the snapshot dir cannot be derived.
	var kept []adapters.ResolvedMember
	for _, m := range w.Members {
		if m.Role != adapters.RoleConfig {
			kept = append(kept, m)
		}
	}
	w.Members = kept
	_, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err == nil {
		t.Fatal("expected rejection for safetensors workload without config.json")
	}
	if !strings.Contains(err.Error(), "config.json") {
		t.Errorf("error should mention config.json: %v", err)
	}
}

func TestBuildCmdSafetensorsWithMMProjRejected(t *testing.T) {
	a := NewAdapter(nil)
	w := safetensorsWorkload()
	w.Options.Vision = true
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj.gguf",
		AbsPath:      "/models/test/mmproj.gguf",
		Size:         512,
		SHA256:       strings.Repeat("c", 64),
	})
	_, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err == nil {
		t.Fatal("expected rejection: --mmproj requires GGUF format")
	}
	if !strings.Contains(err.Error(), "GGUF") {
		t.Errorf("error should explain the GGUF requirement: %v", err)
	}
}

// ---------------------------------------------------------------------------
// BuildCmd: options mapping and pre-spawn capability rejections.
// ---------------------------------------------------------------------------

func TestBuildCmdGPULayersMapping(t *testing.T) {
	a := NewAdapter(nil)

	// 0 layers on a CPU engine: --cpu (allowed: zero offload).
	w := testWorkload()
	zero := 0
	w.Options.GPULayers = &zero
	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd (gpu_layers=0): %v", err)
	}
	if !hasArg(spec.Args, "--cpu") {
		t.Errorf("argv missing --cpu for gpu_layers=0: %v", spec.Args)
	}

	// -1 (all layers = engine default) on a CPU engine: rejected
	// pre-spawn like any nonzero offload.
	all := -1
	wCPU := testWorkload()
	wCPU.Options.GPULayers = &all
	if _, err := a.BuildCmd(wCPU, "127.0.0.1", 12345); err == nil {
		t.Error("expected rejection for gpu_layers=-1 on a cpu engine (nonzero offload)")
	}

	// -1 (all layers) on a cuda engine: engine default mapping (omit).
	w2 := testWorkload()
	w2.Engine.Backend = "cuda"
	w2.Options.GPULayers = &all
	spec2, err := a.BuildCmd(w2, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd (gpu_layers=-1): %v", err)
	}
	for _, arg := range spec2.Args {
		if arg == "--cpu" || arg == "--device-layers" {
			t.Errorf("gpu_layers=-1 must omit device flags, got %q", arg)
		}
	}

	// Nonzero offload on a CPU engine: rejected pre-spawn.
	n := 12
	w3 := testWorkload()
	w3.Options.GPULayers = &n
	if _, err := a.BuildCmd(w3, "127.0.0.1", 12345); err == nil {
		t.Error("expected rejection for nonzero GPU offload on a cpu engine")
	}

	// Nonzero offload on a cuda engine: --device-layers 0:n.
	w4 := testWorkload()
	w4.Engine.Backend = "cuda"
	w4.Options.GPULayers = &n
	spec4, err := a.BuildCmd(w4, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd (cuda, gpu_layers=12): %v", err)
	}
	if !hasArgPair(spec4.Args, "--device-layers", "0:12") {
		t.Errorf("argv missing --device-layers 0:12: %v", spec4.Args)
	}
}

func TestBuildCmdRejectsUnsupportedFeatures(t *testing.T) {
	a := NewAdapter(nil)

	cases := []struct {
		name    string
		mutate  func(*adapters.Workload)
		mustErr string
	}{
		{
			name:    "flash attention",
			mutate:  func(w *adapters.Workload) { t := true; w.Options.FlashAttention = &t },
			mustErr: "flash attention",
		},
		{
			name: "kv cache quant k",
			mutate: func(w *adapters.Workload) {
				w.Options.KVCacheTypeK = "q8_0"
			},
			mustErr: "KV-cache",
		},
		{
			name: "embeddings unsupported engine",
			mutate: func(w *adapters.Workload) {
				w.Options.Embeddings = true
				w.Engine.Adapter = "some-other"
			},
			// embeddings IS supported by mistralrs; verify it passes.
			mustErr: "",
		},
		{
			name: "unknown architecture on tested-none engine",
			mutate: func(w *adapters.Workload) {
				w.Engine.SupportedArchitectures = []string{} // tested, none
				w.ModelSet.Metadata.Architecture = "llama"
			},
			mustErr: "architecture",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w := testWorkload()
			tc.mutate(&w)
			_, err := a.BuildCmd(w, "127.0.0.1", 12345)
			if tc.mustErr == "" {
				if err != nil {
					t.Fatalf("expected success, got %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("expected rejection mentioning %q", tc.mustErr)
			}
			if !strings.Contains(err.Error(), tc.mustErr) {
				t.Errorf("error %q should mention %q", err, tc.mustErr)
			}
		})
	}
}

func TestBuildCmdInvalidInputs(t *testing.T) {
	a := NewAdapter(nil)

	if _, err := a.BuildCmd(adapters.Workload{}, "127.0.0.1", 12345); err == nil {
		t.Error("empty workload must be rejected")
	}
	w := testWorkload()
	if _, err := a.BuildCmd(w, "", 12345); err == nil {
		t.Error("empty host must be rejected")
	}
	if _, err := a.BuildCmd(w, "bad host", 12345); err == nil {
		t.Error("host with whitespace must be rejected")
	}
	if _, err := a.BuildCmd(w, "127.0.0.1", 0); err == nil {
		t.Error("port 0 must be rejected")
	}
	if _, err := a.BuildCmd(w, "127.0.0.1", 70000); err == nil {
		t.Error("port 70000 must be rejected")
	}
}

func TestBuildCmdExtraArgsAppendedLast(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Options.ExtraArgs = []string{"--paged-attn", "on"}
	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	n := len(spec.Args)
	if spec.Args[n-2] != "--paged-attn" || spec.Args[n-1] != "on" {
		t.Errorf("extra args must be appended last, got %v", spec.Args)
	}
}

// ---------------------------------------------------------------------------
// Sanitized environment.
// ---------------------------------------------------------------------------

func TestSanitizedEnv(t *testing.T) {
	t.Setenv("HOME", "/root")
	t.Setenv("TMPDIR", "/tmp/llmmgr")
	t.Setenv("HF_TOKEN", "secret")
	t.Setenv("LD_PRELOAD", "/evil.so")

	env := adapters.SanitizedEnv("HF_HUB_OFFLINE=1")
	if !hasEnv(env, "HF_HUB_OFFLINE=1") {
		t.Errorf("env missing HF_HUB_OFFLINE=1: %v", env)
	}
	if !hasEnv(env, "HOME=/root") || !hasEnv(env, "TMPDIR=/tmp/llmmgr") {
		t.Errorf("env missing HOME/TMPDIR passthrough: %v", env)
	}
	for _, e := range env {
		if strings.HasPrefix(e, "HF_TOKEN") || strings.HasPrefix(e, "LD_") {
			t.Errorf("sanitized env leaked %q", e)
		}
	}
}

// ---------------------------------------------------------------------------
// HealthCheck.
// ---------------------------------------------------------------------------

func TestHealthCheckReady(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" || r.Method != http.MethodGet {
			http.NotFound(w, r)
			return
		}
		// Verified v0.9.5 semantics: plain-text body "OK".
		_, _ = w.Write([]byte("OK"))
	}))
	defer srv.Close()

	a := NewAdapter(nil)
	res := a.HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthReady {
		t.Errorf("State = %v, want ready (body %q)", res.State, res.Message)
	}
	if res.StatusCode != 200 {
		t.Errorf("StatusCode = %d, want 200", res.StatusCode)
	}
}

func TestHealthCheckLoadingOn503(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte("model loading"))
	}))
	defer srv.Close()

	a := NewAdapter(nil)
	res := a.HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthLoading {
		t.Errorf("State = %v, want loading", res.State)
	}
}

func TestHealthCheckRefusedIsLoading(t *testing.T) {
	// Bind and close a listener: dialing it is refused while the context
	// stays live (the engine has not bound its socket yet).
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	endpoint := srv.URL
	srv.Close()

	a := NewAdapter(nil)
	res := a.HealthCheck(context.Background(), endpoint)
	if res.State != adapters.HealthLoading {
		t.Errorf("State = %v, want loading for a refused dial", res.State)
	}
}

func TestHealthCheckCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	a := NewAdapter(nil)
	res := a.HealthCheck(ctx, "http://127.0.0.1:1")
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %v, want failed for a canceled context", res.State)
	}
	if res.Err == nil {
		t.Error("canceled probe must carry the context error")
	}
}

func TestHealthCheckNoRedirect(t *testing.T) {
	var targetHit bool
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetHit = true
		_, _ = w.Write([]byte("OK"))
	}))
	defer target.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL+"/health", http.StatusFound)
	}))
	defer srv.Close()

	a := NewAdapter(nil)
	res := a.HealthCheck(context.Background(), srv.URL)
	if targetHit {
		t.Error("health probe must not follow redirects to the target server")
	}
	// The 302 itself is terminal (not 200/503): failed, not ready.
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %v, want failed for a redirect response", res.State)
	}
}

// ---------------------------------------------------------------------------
// ParseError.
// ---------------------------------------------------------------------------

func TestParseErrorClasses(t *testing.T) {
	a := NewAdapter(nil)
	cases := []struct {
		stderr    string
		wantClass adapters.ErrorClass
		wantRetry bool
	}{
		// Real v0.9.5 strings captured during the audit.
		{"Error: Local quantized model file `/nonexistent/model.gguf` does not exist or is not a file", adapters.ErrClassModelNotFound, false},
		{"Error: Auto loader could not determine model type: missing `config.json` and no diffusion/speech markers found.", adapters.ErrClassIncompatibleWeights, false},
		{"error: unexpected argument '--bogus-flag' found", adapters.ErrClassInvalidArgs, false},
		{"thread 'main' panicked at ...: Address already in use (os error 98)", adapters.ErrClassAddressInUse, true},
		{"CUDA error: out of memory", adapters.ErrClassInsufficientMemory, false},
		{"no CUDA-capable device found", adapters.ErrClassUnsupportedDevice, false},
		{"memory allocation of 1073741824 bytes failed", adapters.ErrClassInsufficientMemory, false},
		{"something completely unrelated", adapters.ErrClassUnknown, false},
	}
	for _, tc := range cases {
		got := a.ParseError(tc.stderr)
		if got.Class != tc.wantClass {
			t.Errorf("ParseError(%q) class = %v, want %v", tc.stderr, got.Class, tc.wantClass)
		}
		if got.Retryable != tc.wantRetry {
			t.Errorf("ParseError(%q) retryable = %v, want %v", tc.stderr, got.Retryable, tc.wantRetry)
		}
		if got.StderrTail == "" && got.Class != adapters.ErrClassUnknown {
			t.Errorf("ParseError(%q) lost the stderr tail", tc.stderr)
		}
	}
}

func TestParseErrorMemoryBeatsDevice(t *testing.T) {
	// "CUDA error: out of memory" must classify as memory, not device.
	a := NewAdapter(nil)
	got := a.ParseError("CUDA error: out of memory during load")
	if got.Class != adapters.ErrClassInsufficientMemory {
		t.Errorf("class = %v, want insufficient memory", got.Class)
	}
}

func TestParseErrorBoundedTail(t *testing.T) {
	a := NewAdapter(nil)
	huge := strings.Repeat("x", maxStderrTailBytes*2) + " Address already in use"
	got := a.ParseError(huge)
	if len(got.StderrTail) > maxStderrTailBytes {
		t.Errorf("stderr tail not bounded: %d bytes", len(got.StderrTail))
	}
	if got.Class != adapters.ErrClassAddressInUse {
		t.Errorf("class = %v, want address-in-use (marker in the bounded tail)", got.Class)
	}
}

// ---------------------------------------------------------------------------
// TranslateModelID.
// ---------------------------------------------------------------------------

func TestTranslateModelID(t *testing.T) {
	a := NewAdapter(nil)
	if got := a.TranslateModelID("org/model", testWorkload()); got != "default" {
		t.Errorf("TranslateModelID = %q, want %q (mistralrs serves its resident model as \"default\")", got, "default")
	}
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

func hasEnv(env []string, want string) bool {
	for _, e := range env {
		if e == want {
			return true
		}
	}
	return false
}

func hasArg(args []string, want string) bool {
	for _, a := range args {
		if a == want {
			return true
		}
	}
	return false
}

func hasArgPair(args []string, flag, value string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}
