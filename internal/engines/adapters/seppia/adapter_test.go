package seppia

import (
	"context"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

func baseGGUFWorkload() adapters.Workload {
	return adapters.Workload{
		ID:            "seppia-qwen4",
		PublicModelID: "qwen4-35b-a3b",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("a", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/models/qwen4",
		},
		Members: []adapters.ResolvedMember{
			{
				Role:         adapters.RoleWeights,
				RelativePath: "Qwen4-35B-A3B-UD-IQ4_XS.gguf",
				AbsPath:      "/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS.gguf",
				Size:         1024,
				SHA256:       strings.Repeat("b", 64),
			},
		},
		Engine: adapters.EngineRef{
			Digest:           strings.Repeat("c", 64),
			ExecutableSHA256: strings.Repeat("d", 64),
			ExecutablePath:   "/engines/seppia/bin/seppia",
			Name:             "seppia",
			Variant:          "prebuilt-cuda12",
			Version:          "v0.8.2-r1",
			Adapter:          AdapterName,
			AdapterVersion:   AdapterVersion,
			Backend:          "cuda",
			Linkage:          adapters.LinkagePrebuiltUpstream,
			Origin:           adapters.OriginPrebuiltUpstream,
		},
	}
}

func baseSafetensorsWorkload() adapters.Workload {
	w := baseGGUFWorkload()
	w.ModelSet.Format = "safetensors"
	w.Members = []adapters.ResolvedMember{
		{
			Role:         adapters.RoleConfig,
			RelativePath: "config.json",
			AbsPath:      "/models/qwen4-fp8/config.json",
			Size:         512,
			SHA256:       strings.Repeat("e", 64),
		},
		{
			Role:         adapters.RoleWeights,
			RelativePath: "model-00001-of-00002.safetensors",
			AbsPath:      "/models/qwen4-fp8/model-00001-of-00002.safetensors",
			Size:         2048,
			SHA256:       strings.Repeat("f", 64),
		},
	}
	return w
}

func TestRegisterAndIdentity(t *testing.T) {
	a := NewAdapter(nil)
	if a.Name() != "seppia" || a.Version() != 1 {
		t.Fatalf("identity = %q/%d, want seppia/1", a.Name(), a.Version())
	}
	reg := adapters.NewRegistry()
	if err := a.Register(reg); err != nil {
		t.Fatalf("Register: %v", err)
	}
	got, err := reg.Lookup("seppia", 1)
	if err != nil || got.Name() != "seppia" {
		t.Fatalf("Lookup = (%v, %v), want seppia", got, err)
	}
	if err := a.Register(reg); err == nil {
		t.Fatal("duplicate registration succeeded, want error")
	}
}

func TestCapabilities(t *testing.T) {
	a := NewAdapter(nil)
	eng := baseGGUFWorkload().Engine
	caps := a.Capabilities(eng)

	if !caps.SupportsFormat("gguf") || !caps.SupportsFormat("safetensors") {
		t.Errorf("Formats = %v, want gguf and safetensors", caps.Formats)
	}
	if !caps.SupportsEndpoint(adapters.EndpointHealth) ||
		!caps.SupportsEndpoint(adapters.EndpointModels) ||
		!caps.SupportsEndpoint(adapters.EndpointChatCompletions) ||
		!caps.SupportsEndpoint(adapters.EndpointCompletions) {
		t.Errorf("Endpoints = %v, missing core chat/completions/models/health", caps.Endpoints)
	}
	if caps.SupportsEndpoint(adapters.EndpointEmbeddings) || caps.SupportsEmbeddings {
		t.Error("seppia must not advertise embeddings support")
	}
	if caps.SupportsImageGeneration || caps.SupportsEndpoint(adapters.EndpointImagesGenerations) {
		t.Error("seppia must not advertise image generation support")
	}
	if !caps.SupportsVision || !caps.SupportsStreaming || !caps.SupportsGPULayers {
		t.Errorf("vision=%v streaming=%v gpuLayers=%v, want all true", caps.SupportsVision, caps.SupportsStreaming, caps.SupportsGPULayers)
	}
	if caps.SupportsFlashAttention || caps.SupportsKVCacheQuant {
		t.Errorf("flashAttn=%v kvQuant=%v, want false", caps.SupportsFlashAttention, caps.SupportsKVCacheQuant)
	}
	if caps.Architectures != nil {
		t.Errorf("Architectures = %v, want nil (unknown) when engine reports nil", caps.Architectures)
	}
}

func TestBuildCmdGGUFAndOptions(t *testing.T) {
	t.Setenv("HF_TOKEN", "secret-token")
	t.Setenv("LD_PRELOAD", "/evil/lib.so")
	t.Setenv("LD_LIBRARY_PATH", "/evil")

	a := NewAdapter(nil)
	w := baseGGUFWorkload()
	allGPU := -1
	w.Options = adapters.RuntimeOptions{
		ContextSize:   65536,
		ParallelSlots: 4,
		BatchSize:     2048,
		GPULayers:     &allGPU,
		ExtraArgs:     []string{"--profile", "3090"},
	}
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj.gguf",
		AbsPath:      "/models/qwen4/mmproj.gguf",
		Size:         512,
		SHA256:       strings.Repeat("9", 64),
	})

	cmd, err := a.BuildCmd(w, "127.0.0.1", 8081)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if cmd.Executable != "/engines/seppia/bin/seppia" {
		t.Errorf("Executable = %q", cmd.Executable)
	}
	wantArgs := []string{
		"serve",
		"/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS.gguf",
		"--host", "127.0.0.1",
		"--port", "8081",
		"--no-banner",
		"--model-id", "qwen4-35b-a3b",
		"--vision-path", "/models/qwen4/mmproj.gguf",
		"--ctx", "65536",
		"--max-batch", "4",
		"--prefill-chunk", "2048",
		"--profile", "3090",
	}
	if !reflect.DeepEqual(cmd.Args, wantArgs) {
		t.Errorf("Args =\n  %v\nwant\n  %v", cmd.Args, wantArgs)
	}
	if cmd.WorkDir != "/models/qwen4" {
		t.Errorf("WorkDir = %q, want /models/qwen4", cmd.WorkDir)
	}
	envMap := map[string]string{}
	for _, kv := range cmd.Env {
		k, v, _ := strings.Cut(kv, "=")
		envMap[k] = v
	}
	if envMap["HF_HUB_OFFLINE"] != "1" || envMap["NO_COLOR"] != "1" {
		t.Errorf("Env missing offline/no-color defaults: %v", cmd.Env)
	}
	for _, forbidden := range []string{"HF_TOKEN", "LD_PRELOAD", "LD_LIBRARY_PATH"} {
		if _, leaked := envMap[forbidden]; leaked {
			t.Errorf("Env leaked %s: %v", forbidden, cmd.Env)
		}
	}
}

func TestBuildCmdSafetensors(t *testing.T) {
	a := NewAdapter(nil)
	cmd, err := a.BuildCmd(baseSafetensorsWorkload(), "127.0.0.1", 8082)
	if err != nil {
		t.Fatalf("BuildCmd safetensors: %v", err)
	}
	if len(cmd.Args) < 2 || cmd.Args[0] != "serve" || cmd.Args[1] != "/models/qwen4-fp8" {
		t.Errorf("Args = %v, want serve /models/qwen4-fp8 ...", cmd.Args)
	}
}

func TestBuildCmdRejections(t *testing.T) {
	a := NewAdapter(nil)
	zero := 0
	pos := 16
	tr := true

	cases := []struct {
		name   string
		mutate func(*adapters.Workload)
		host   string
		port   int
	}{
		{
			name:   "cpu-only gpu-layers 0",
			mutate: func(w *adapters.Workload) { w.Options.GPULayers = &zero },
			host:   "127.0.0.1",
			port:   8080,
		},
		{
			name:   "discrete gpu-layers positive",
			mutate: func(w *adapters.Workload) { w.Options.GPULayers = &pos },
			host:   "127.0.0.1",
			port:   8080,
		},
		{
			name:   "parallel slots over 64",
			mutate: func(w *adapters.Workload) { w.Options.ParallelSlots = 65 },
			host:   "127.0.0.1",
			port:   8080,
		},
		{
			name:   "embeddings unsupported",
			mutate: func(w *adapters.Workload) { w.Options.Embeddings = true },
			host:   "127.0.0.1",
			port:   8080,
		},
		{
			name:   "flash attention unsupported",
			mutate: func(w *adapters.Workload) { w.Options.FlashAttention = &tr },
			host:   "127.0.0.1",
			port:   8080,
		},
		{
			name:   "kv quant unsupported",
			mutate: func(w *adapters.Workload) { w.Options.KVCacheTypeK = "q8_0" },
			host:   "127.0.0.1",
			port:   8080,
		},
		{
			name:   "bad host",
			mutate: func(w *adapters.Workload) {},
			host:   "127.0.0.1 bad",
			port:   8080,
		},
		{
			name:   "bad port",
			mutate: func(w *adapters.Workload) {},
			host:   "127.0.0.1",
			port:   0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w := baseGGUFWorkload()
			tc.mutate(&w)
			if _, err := a.BuildCmd(w, tc.host, tc.port); err == nil {
				t.Fatalf("case %q succeeded, want error", tc.name)
			}
		})
	}
}

func TestHealthCheck(t *testing.T) {
	var status int
	var body string
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		if status == http.StatusFound {
			http.Redirect(w, r, "/elsewhere", http.StatusFound)
			return
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	a := NewAdapter(srv.Client())

	status, body = http.StatusOK, `{"status":"ok","ready":true,"models_ready":1}`
	res := a.HealthCheck(context.Background(), srv.URL)
	if gotPath != "/readyz" {
		t.Errorf("probe path = %q, want /readyz", gotPath)
	}
	if res.State != adapters.HealthReady {
		t.Errorf("200 state = %q, want ready (%+v)", res.State, res)
	}

	status, body = http.StatusServiceUnavailable, `{"status":"loading","ready":false,"models_ready":0}`
	res = a.HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthLoading {
		t.Errorf("503 state = %q, want loading (%+v)", res.State, res)
	}

	status, body = http.StatusFound, ""
	res = a.HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthFailed {
		t.Errorf("302 state = %q, want failed (no redirects)", res.State)
	}

	status, body = http.StatusInternalServerError, "boom"
	res = a.HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthFailed {
		t.Errorf("500 state = %q, want failed", res.State)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res = a.HealthCheck(ctx, srv.URL)
	if res.State != adapters.HealthFailed {
		t.Errorf("canceled state = %q, want failed", res.State)
	}

	srv.Close()
	res = a.HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthLoading {
		t.Errorf("closed listener state = %q, want loading (dial refused)", res.State)
	}
}

func TestParseError(t *testing.T) {
	a := NewAdapter(nil)
	cases := []struct {
		stderr    string
		wantClass adapters.ErrorClass
		retryable bool
	}{
		{"bind failed: Address already in use", adapters.ErrClassAddressInUse, true},
		{"CUDA_ERROR_OUT_OF_MEMORY while allocating expert cache", adapters.ErrClassInsufficientMemory, false},
		{"no CUDA-capable device is detected", adapters.ErrClassUnsupportedDevice, false},
		{"unsupported architecture: llama", adapters.ErrClassIncompatibleWeights, false},
		{"model not found: /tmp/missing.gguf", adapters.ErrClassModelNotFound, false},
		{"unknown option '--bogus'", adapters.ErrClassInvalidArgs, false},
		{"unexpected crash with no marker", adapters.ErrClassUnknown, false},
	}
	for _, tc := range cases {
		got := a.ParseError(tc.stderr)
		if got.Class != tc.wantClass || got.Retryable != tc.retryable {
			t.Errorf("ParseError(%q) = (%q, retryable=%v), want (%q, %v)",
				tc.stderr, got.Class, got.Retryable, tc.wantClass, tc.retryable)
		}
	}
}

func TestTranslateModelID(t *testing.T) {
	a := NewAdapter(nil)
	w := baseGGUFWorkload()
	if got := a.TranslateModelID("ignored", w); got != "qwen4-35b-a3b" {
		t.Errorf("TranslateModelID with PublicModelID = %q, want qwen4-35b-a3b", got)
	}
	w.PublicModelID = ""
	if got := a.TranslateModelID("my-model", w); got != "my-model" {
		t.Errorf("TranslateModelID fallback = %q, want my-model", got)
	}
}
