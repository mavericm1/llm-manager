package sdcpp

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
// adapter tests, targeting the stable-diffusion.cpp sd-server engine.
func testWorkload() adapters.Workload {
	return adapters.Workload{
		ID: "sdcpp-workload",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/models/test",
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "flux-2-klein-4b-Q4_0.gguf",
			AbsPath:      "/models/test/flux-2-klein-4b-Q4_0.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("a", 64),
		}},
		Engine: adapters.EngineRef{
			Digest:           strings.Repeat("e", 64),
			ExecutableSHA256: strings.Repeat("f", 64),
			ExecutablePath:   "/engines/stable-diffusion.cpp/sd-server",
			Name:             "stable-diffusion.cpp",
			Variant:          "cpu-generic",
			Version:          "test-r1",
			Adapter:          AdapterName,
			AdapterVersion:   AdapterVersion,
			Backend:          "cpu",
			Linkage:          adapters.LinkageFullyStatic,
			Origin:           adapters.OriginLocalBuild,
		},
	}
}

// safetensorsWorkload returns a valid safetensors full-checkpoint
// workload (SD 1.5 style single-file set).
func safetensorsWorkload() adapters.Workload {
	w := testWorkload()
	w.ModelSet.Format = "safetensors"
	w.Members = []adapters.ResolvedMember{{
		Role:         adapters.RoleWeights,
		RelativePath: "sd-v1-5-pruned-emaonly.safetensors",
		AbsPath:      "/models/test/sd-v1-5-pruned-emaonly.safetensors",
		Size:         2048,
		SHA256:       strings.Repeat("a", 64),
	}}
	return w
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Capabilities.
// ---------------------------------------------------------------------------

func TestCapabilities(t *testing.T) {
	a := NewAdapter(nil)
	caps := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: nil})

	if len(caps.Formats) != 2 || caps.Formats[0] != "gguf" || caps.Formats[1] != "safetensors" {
		t.Errorf("Formats = %v, want [gguf safetensors]", caps.Formats)
	}
	// Frozen nil-vs-empty distinction: preserved verbatim.
	if caps.Architectures != nil {
		t.Errorf("Architectures = %v, want nil (preserved)", caps.Architectures)
	}
	// Exactly the served endpoints: health, models and the image
	// endpoints. No chat/completions or embeddings routes exist.
	wantEndpoints := []adapters.Endpoint{
		adapters.EndpointHealth,
		adapters.EndpointModels,
		adapters.EndpointImagesGenerations,
		adapters.EndpointImagesEdits,
	}
	if len(caps.Endpoints) != len(wantEndpoints) {
		t.Fatalf("Endpoints = %v, want %v", caps.Endpoints, wantEndpoints)
	}
	for i, want := range wantEndpoints {
		if caps.Endpoints[i] != want {
			t.Errorf("Endpoints[%d] = %v, want %v", i, caps.Endpoints[i], want)
		}
	}
	if !caps.SupportsEndpoint(adapters.EndpointImagesGenerations) || !caps.SupportsEndpoint(adapters.EndpointImagesEdits) {
		t.Error("image endpoints must be advertised")
	}
	if caps.SupportsEndpoint(adapters.EndpointChatCompletions) || caps.SupportsEndpoint(adapters.EndpointCompletions) || caps.SupportsEndpoint(adapters.EndpointEmbeddings) {
		t.Error("chat/completions/embeddings endpoints must NOT be advertised (sd-server serves no such routes)")
	}
	if !caps.SupportsImageGeneration {
		t.Error("SupportsImageGeneration must be true (the core sd-server capability)")
	}
	if caps.SupportsVision || caps.SupportsEmbeddings || caps.SupportsKVCacheQuant || caps.SupportsStreaming || caps.SupportsGPULayers {
		t.Errorf("vision/embeddings/kv-cache-quant/streaming/gpu-layers must all be false (no verified sd-server flags/routes): %+v", caps)
	}
	if !caps.SupportsFlashAttention {
		t.Error("SupportsFlashAttention must be true (--flash-attn on|off|auto verified)")
	}
	if len(caps.Backends) != 1 || caps.Backends[0] != "cpu" {
		t.Errorf("Backends = %v, want [cpu]", caps.Backends)
	}

	// Unknown backend ("": external binary) still reports no layer
	// offload knob and empty backends.
	capsExt := a.Capabilities(adapters.EngineRef{Backend: ""})
	if capsExt.SupportsGPULayers {
		t.Error("SupportsGPULayers must be false even for unknown backend (no layer-count flag exists)")
	}
	if len(capsExt.Backends) != 0 {
		t.Errorf("Backends = %v, want empty for unknown backend", capsExt.Backends)
	}
	// Supported architectures pass through.
	archs := []string{"sd15"}
	capsArch := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: archs})
	if len(capsArch.Architectures) != 1 || capsArch.Architectures[0] != "sd15" {
		t.Errorf("Architectures = %v, want passthrough", capsArch.Architectures)
	}
}

// ---------------------------------------------------------------------------
// BuildCmd: GGUF (standalone diffusion model).
// ---------------------------------------------------------------------------

func TestBuildCmdGGUF(t *testing.T) {
	// Poison the parent environment with loader overrides, secrets, and PATH
	// so the assertions below genuinely verify that BuildCmd strips them.
	t.Setenv("HOME", "/home/tester")
	t.Setenv("TMPDIR", "/tmp/tester")
	t.Setenv("LD_PRELOAD", "/evil/preload.so")
	t.Setenv("LD_LIBRARY_PATH", "/evil/libs")
	t.Setenv("HF_TOKEN", "hf_super_secret_token")
	t.Setenv("PATH", "/evil/bin:/usr/bin")

	a := NewAdapter(nil)
	w := testWorkload()
	w.Options = adapters.RuntimeOptions{Threads: 4}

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
	if !hasArgPair(spec.Args, "--listen-ip", "127.0.0.1") {
		t.Errorf("argv missing --listen-ip 127.0.0.1: %v", spec.Args)
	}
	if !hasArgPair(spec.Args, "--listen-port", "12345") {
		t.Errorf("argv missing --listen-port 12345: %v", spec.Args)
	}
	if !hasArgPair(spec.Args, "--diffusion-model", "/models/test/flux-2-klein-4b-Q4_0.gguf") {
		t.Errorf("argv missing --diffusion-model <primary gguf>: %v", spec.Args)
	}
	if !hasArgPair(spec.Args, "--threads", "4") {
		t.Errorf("argv missing --threads 4: %v", spec.Args)
	}
	// A GGUF primary must not use the full-checkpoint flag.
	if hasArg(spec.Args, "--model") {
		t.Errorf("argv must not use --model for a GGUF primary: %v", spec.Args)
	}
	// Sanitized environment: HOME/TMPDIR passthrough only; poisoned loader
	// overrides, secrets, and PATH must be stripped.
	if !slices.Contains(spec.Env, "HOME=/home/tester") {
		t.Errorf("sanitized env missing HOME passthrough: %v", spec.Env)
	}
	if !slices.Contains(spec.Env, "TMPDIR=/tmp/tester") {
		t.Errorf("sanitized env missing TMPDIR passthrough: %v", spec.Env)
	}
	for _, e := range spec.Env {
		if strings.HasPrefix(e, "LD_") || strings.HasPrefix(e, "HF_TOKEN") || strings.HasPrefix(e, "PATH=") {
			t.Errorf("sanitized env leaked %q", e)
		}
		if strings.Contains(e, "super_secret") || strings.Contains(e, "/evil/") {
			t.Errorf("sanitized env leaked poisoned value %q", e)
		}
	}
}

func TestBuildCmdSafetensorsFullCheckpoint(t *testing.T) {
	a := NewAdapter(nil)
	w := safetensorsWorkload()

	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if !hasArgPair(spec.Args, "--model", "/models/test/sd-v1-5-pruned-emaonly.safetensors") {
		t.Errorf("argv missing --model <primary safetensors>: %v", spec.Args)
	}
	if hasArg(spec.Args, "--diffusion-model") {
		t.Errorf("argv must not use --diffusion-model for a safetensors full checkpoint: %v", spec.Args)
	}
}

func TestBuildCmdUnsupportedExtensionRejected(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	// Defensive second layer: a workload that passes the format check
	// (ModelSet.Format "gguf") but whose primary weights path carries an
	// unsupported extension is still rejected by the argv builder.
	w.Members[0].RelativePath = "model.ckpt"
	w.Members[0].AbsPath = "/models/test/model.ckpt"
	_, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err == nil {
		t.Fatal("expected rejection for an unsupported primary weights extension")
	}
	if !strings.Contains(err.Error(), "unsupported extension") {
		t.Errorf("error should mention the unsupported extension: %v", err)
	}

	// A genuinely unsupported declared format is rejected pre-spawn by
	// the capability validation.
	w2 := testWorkload()
	w2.ModelSet.Format = "ckpt"
	_, err = a.BuildCmd(w2, "127.0.0.1", 12345)
	if err == nil {
		t.Fatal("expected rejection for an unsupported model format")
	}
	if !strings.Contains(err.Error(), "model format") {
		t.Errorf("error should mention the unsupported format: %v", err)
	}
}

func TestBuildCmdSplitShardsRejected(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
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
	_, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err == nil {
		t.Fatal("expected rejection for a split GGUF shard set")
	}
	if !strings.Contains(err.Error(), "shard") {
		t.Errorf("error should mention the shard limitation: %v", err)
	}
}

func TestBuildCmdMMProjRejected(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj.gguf",
		AbsPath:      "/models/test/mmproj.gguf",
		Size:         512,
		SHA256:       strings.Repeat("c", 64),
	})
	_, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err == nil {
		t.Fatal("expected rejection for an mmproj member (no engine concept)")
	}
	if !strings.Contains(err.Error(), "mmproj") {
		t.Errorf("error should mention the mmproj member: %v", err)
	}
}

func TestBuildCmdConfigTokenizerMembersIgnored(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Members = append(w.Members,
		adapters.ResolvedMember{
			Role:         adapters.RoleConfig,
			RelativePath: "config.json",
			AbsPath:      "/models/test/config.json",
			Size:         512,
			SHA256:       strings.Repeat("c", 64),
		},
		adapters.ResolvedMember{
			Role:         adapters.RoleTokenizer,
			RelativePath: "tokenizer.json",
			AbsPath:      "/models/test/tokenizer.json",
			Size:         256,
			SHA256:       strings.Repeat("e", 64),
		},
	)
	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	joined := strings.Join(spec.Args, " ")
	if strings.Contains(joined, "config.json") || strings.Contains(joined, "tokenizer.json") {
		t.Errorf("config/tokenizer members must not appear in argv: %q", joined)
	}
}

// ---------------------------------------------------------------------------
// BuildCmd: options mapping and pre-spawn capability rejections.
// ---------------------------------------------------------------------------

func TestBuildCmdFlashAttentionMapping(t *testing.T) {
	a := NewAdapter(nil)

	on := true
	wOn := testWorkload()
	wOn.Options.FlashAttention = &on
	spec, err := a.BuildCmd(wOn, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd (flash on): %v", err)
	}
	if !hasArgPair(spec.Args, "--flash-attn", "on") {
		t.Errorf("argv missing --flash-attn on: %v", spec.Args)
	}

	off := false
	wOff := testWorkload()
	wOff.Options.FlashAttention = &off
	spec, err = a.BuildCmd(wOff, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd (flash off): %v", err)
	}
	if !hasArgPair(spec.Args, "--flash-attn", "off") {
		t.Errorf("argv missing --flash-attn off: %v", spec.Args)
	}
}

func TestBuildCmdGPULayersMapping(t *testing.T) {
	a := NewAdapter(nil)

	// 0 layers (CPU only): --backend cpu (verified assignment).
	zero := 0
	w := testWorkload()
	w.Options.GPULayers = &zero
	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd (gpu_layers=0): %v", err)
	}
	if !hasArgPair(spec.Args, "--backend", "cpu") {
		t.Errorf("argv missing --backend cpu for gpu_layers=0: %v", spec.Args)
	}

	// Nonzero and -1 offload: rejected pre-spawn on ANY backend
	// (SupportsGPULayers false: no layer-count flag exists).
	for _, layers := range []int{-1, 12} {
		v := layers
		w2 := testWorkload()
		w2.Options.GPULayers = &v
		if _, err := a.BuildCmd(w2, "127.0.0.1", 12345); err == nil {
			t.Errorf("expected rejection for gpu_layers=%d (no layer-count flag)", layers)
		}
		w3 := testWorkload()
		w3.Engine.Backend = "cuda"
		w3.Options.GPULayers = &v
		if _, err := a.BuildCmd(w3, "127.0.0.1", 12345); err == nil {
			t.Errorf("expected rejection for gpu_layers=%d on a cuda engine", layers)
		}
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
			name:    "embeddings",
			mutate:  func(w *adapters.Workload) { w.Options.Embeddings = true },
			mustErr: "embeddings",
		},
		{
			name: "vision",
			mutate: func(w *adapters.Workload) {
				w.Options.Vision = true
				w.Members = append(w.Members, adapters.ResolvedMember{
					Role:         adapters.RoleMMProj,
					RelativePath: "mmproj.gguf",
					AbsPath:      "/models/test/mmproj.gguf",
					Size:         512,
					SHA256:       strings.Repeat("c", 64),
				})
			},
			mustErr: "vision",
		},
		{
			name:    "kv cache quant",
			mutate:  func(w *adapters.Workload) { w.Options.KVCacheTypeK = "q8_0" },
			mustErr: "KV-cache",
		},
		{
			name: "unknown architecture on tested-none engine",
			mutate: func(w *adapters.Workload) {
				w.Engine.SupportedArchitectures = []string{} // tested, none
				w.ModelSet.Metadata.Architecture = "sd15"
			},
			mustErr: "architecture",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w := testWorkload()
			tc.mutate(&w)
			_, err := a.BuildCmd(w, "127.0.0.1", 12345)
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

func TestBuildCmdDisablesImageMetadata(t *testing.T) {
	for _, w := range []adapters.Workload{testWorkload(), safetensorsWorkload()} {
		for _, extra := range [][]string{nil, {"--disable-image-metadata", "--offload-to-cpu"}} {
			w.Options.ExtraArgs = extra
			spec, err := NewAdapter(nil).BuildCmd(w, "127.0.0.1", 12345)
			if err != nil {
				t.Fatal(err)
			}
			count := 0
			for _, arg := range spec.Args {
				if arg == "--disable-image-metadata" {
					count++
				}
			}
			if count != 1 {
				t.Errorf("%s: want exactly one --disable-image-metadata, got %v", w.ModelSet.Format, spec.Args)
			}
		}
	}
}

func TestExternalImageMetadataIsOperatorControlled(t *testing.T) {
	w := testWorkload()
	w.Engine.Name, w.Engine.Origin, w.Engine.Linkage = "external", adapters.OriginExternal, adapters.LinkageExternal
	const flag = "--disable-image-metadata"
	for _, extra := range [][]string{nil, {flag}} {
		w.Options.ExtraArgs = extra
		spec, err := NewAdapter(nil).BuildCmd(w, "127.0.0.1", 12345)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Count(strings.Join(spec.Args, " "), flag); got != len(extra) {
			t.Errorf("extra_args=%v: unexpected metadata setting in %v", extra, spec.Args)
		}
	}
}

func TestBuildCmdExtraArgsAppendedLast(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Options.ExtraArgs = []string{"--offload-to-cpu"}
	spec, err := a.BuildCmd(w, "127.0.0.1", 12345)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	n := len(spec.Args)
	if spec.Args[n-1] != "--offload-to-cpu" {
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

	env := adapters.SanitizedEnv()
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
// HealthCheck (sd-server has no /health: the endpoint root is probed).
// ---------------------------------------------------------------------------

func TestHealthCheckReady(t *testing.T) {
	var probedPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		probedPath = r.URL.Path
		if r.URL.Path != "/" || r.Method != http.MethodGet {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte("Stable Diffusion Server is running"))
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
	if probedPath != "/" {
		t.Errorf("probe path = %q, want the endpoint root (sd-server has no /health)", probedPath)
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
		_, _ = w.Write([]byte("running"))
	}))
	defer target.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL+"/", http.StatusFound)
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
		// Verified upstream strings (examples/common/common.cpp
		// parse_options) plus realistic ggml/CUDA failures.
		{"error: unknown argument: --bogus-flag", adapters.ErrClassInvalidArgs, false},
		{"error: invalid parameter for argument \"--listen-port\": \"abc\"", adapters.ErrClassInvalidArgs, false},
		{"bind: Address already in use", adapters.ErrClassAddressInUse, true},
		{"failed to bind 0.0.0.0:1234: address already in use", adapters.ErrClassAddressInUse, true},
		{"CUDA error: out of memory", adapters.ErrClassInsufficientMemory, false},
		{"std::bad_alloc", adapters.ErrClassInsufficientMemory, false},
		{"no compatible GPU found", adapters.ErrClassUnsupportedDevice, false},
		{"failed to initialize Vulkan", adapters.ErrClassUnsupportedDevice, false},
		{"failed to load model: invalid magic characters", adapters.ErrClassIncompatibleWeights, false},
		{"corrupted model file", adapters.ErrClassIncompatibleWeights, false},
		{"failed to open /models/test/missing.gguf: No such file or directory", adapters.ErrClassModelNotFound, false},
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

func TestParseErrorAddressInUseBeatsCooccurringNoise(t *testing.T) {
	// The retryable class must win over co-occurring noise.
	a := NewAdapter(nil)
	got := a.ParseError("failed to allocate buffer: Address already in use")
	if got.Class != adapters.ErrClassAddressInUse || !got.Retryable {
		t.Errorf("class = %v retryable = %v, want address-in-use/retryable", got.Class, got.Retryable)
	}
}

func TestParseErrorBoundedTail(t *testing.T) {
	a := NewAdapter(nil)
	huge := strings.Repeat("x", adapters.MaxStderrTailBytes*2) + " Address already in use"
	got := a.ParseError(huge)
	if len(got.StderrTail) > adapters.MaxStderrTailBytes {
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
	// sd-server serves exactly one resident model; the public ID passes
	// through unchanged (the engine's model field is advisory).
	if got := a.TranslateModelID("org/flux-model", testWorkload()); got != "org/flux-model" {
		t.Errorf("TranslateModelID = %q, want the public ID unchanged", got)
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
