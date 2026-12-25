package app

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

type testAppBackend struct {
	paths   config.Paths
	stores  *store.Manager
	models  *modelstore.Manager
	reg     *adapters.Registry
	idx     *index.Client
	inst    *installer.Installer
	idxHits int
}

func (b *testAppBackend) ModelManager() (*modelstore.Manager, error) { return b.models, nil }
func (b *testAppBackend) Stores() *store.Manager                     { return b.stores }
func (b *testAppBackend) IndexClient() (*index.Client, error) {
	b.idxHits++
	if b.idx != nil {
		return b.idx, nil
	}
	return index.NewClient(b.paths, b.stores, "", nil), nil
}
func (b *testAppBackend) TrustedKeys() ([]index.PublicKey, error) { return nil, nil }
func (b *testAppBackend) ChannelOrDefault() string                { return "stable" }
func (b *testAppBackend) AdapterRegistry() *adapters.Registry {
	if b.reg != nil {
		return b.reg
	}
	return DefaultAdapterRegistry()
}
func (b *testAppBackend) Installer() (*installer.Installer, error) {
	return b.inst, nil
}

func newTestExternalService(t *testing.T) (*Service, *testAppBackend, store.ModelSet) {
	t.Helper()
	root := t.TempDir()
	paths := config.PathsFromRoot(root)
	stores := store.NewManager(paths)
	models := modelstore.NewManager(paths, stores, nil, nil)

	ggufPath := endpointFixture(t, map[string]any{
		"general.architecture":         "llama",
		"llama.block_count":            uint32(32),
		"llama.attention.head_count":   uint32(32),
		"llama.attention.head_count_kv": uint32(8),
		"llama.embedding_length":       uint32(4096),
		"llama.context_length":         uint32(8192),
	})
	set, err := models.Import(context.Background(), ggufPath, modelstore.ImportOptions{
		Name: "tiny-llama",
		Copy: true,
	})
	if err != nil {
		t.Fatalf("import fixture gguf: %v", err)
	}

	backend := &testAppBackend{
		paths:  paths,
		stores: stores,
		models: models,
		reg:    DefaultAdapterRegistry(),
	}
	var stdout bytes.Buffer
	svc := &Service{
		Backend:                    backend,
		Paths:                      paths,
		Prober:                     hwdetect.NewProber(),
		DisableEmbeddedAutoInstall: true,
		Stdout:                     &stdout,
		Warn:                       func(string, ...any) {},
		ProfileWarning:             func(string) {},
	}
	return svc, backend, set
}

func writeFakeExternalBinary(t *testing.T, dir, name, sentinelPath string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	body := "#!/bin/sh\necho executed > " + sentinelPath + "\nexit 0\n"
	if err := os.WriteFile(p, []byte(body), 0o755); err != nil {
		t.Fatalf("write fake executable %s: %v", p, err)
	}
	return p
}

func TestParseEnginePolicyExternal(t *testing.T) {
	cases := []struct {
		policy      string
		wantFamily  string
		wantVariant string
	}{
		{"", "auto", ""},
		{"auto", "auto", ""},
		{"external:custom-llama", "external:custom-llama", ""},
		{"  external:my.vllm_1  ", "external:my.vllm_1", ""},
		{"external:a/b", "external:a/b", ""}, // never split external namespace
		{"llama.cpp/prebuilt-cuda12", "llama.cpp", "prebuilt-cuda12"},
		{"llama.cpp", "llama.cpp", ""},
	}
	for _, tc := range cases {
		fam, variant := ParseEnginePolicy(tc.policy)
		if fam != tc.wantFamily || variant != tc.wantVariant {
			t.Errorf("ParseEnginePolicy(%q) = (%q, %q), want (%q, %q)",
				tc.policy, fam, variant, tc.wantFamily, tc.wantVariant)
		}
	}
}

func TestAdapterRegistryWithExternal(t *testing.T) {
	disabled := false
	ext := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"zeta": {
				Executable: "/usr/local/bin/zeta",
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
				},
			},
			"alpha": {
				Executable: "/usr/local/bin/alpha",
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
				},
			},
			"off": {
				Enabled:    &disabled,
				Executable: "/usr/local/bin/off",
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
				},
			},
			"broken": {
				Executable: "relative/not-allowed",
				Formats:    []string{"gguf"},
				Backend:    "cpu",
			},
		},
	}

	reg := AdapterRegistryWithExternal(ext)
	if _, err := reg.Lookup(llama.AdapterName, 1); err != nil {
		t.Fatalf("expected built-in llama adapter: %v", err)
	}
	for _, name := range []string{"alpha", "zeta"} {
		a, err := reg.Lookup(external.AdapterName(name), external.AdapterVersion)
		if err != nil {
			t.Fatalf("expected external adapter %q: %v", name, err)
		}
		if _, ok := a.(*external.Adapter); !ok {
			t.Fatalf("adapter %q has type %T, want *external.Adapter", name, a)
		}
	}
	if _, err := reg.Lookup(external.AdapterName("off"), external.AdapterVersion); err == nil {
		t.Error("disabled external engine should not be registered")
	}
	if _, err := reg.Lookup(external.AdapterName("broken"), external.AdapterVersion); err == nil {
		t.Error("invalid external engine should not be registered")
	}
}

func TestResolveWorkloadExternalAndNeverAutoSelected(t *testing.T) {
	svc, backend, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exist")
	binPath := writeFakeExternalBinary(t, binDir, "my-server", sentinel)
	workDir := t.TempDir()

	disabled := false
	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"custom-llama": {
				Executable:       binPath,
				WorkingDirectory: workDir,
				Formats:          []string{"gguf"},
				Backend:          "cpu",
				UpstreamModelID:  "upstream-custom",
				Args: []string{
					"--host", "${HOST}",
					"--port", "${PORT}",
					"--model", "${MODEL_PATH}",
					"--alias", "${MODEL_ID}",
				},
				OptionalArgs: []config.ExternalOptionalArgGroup{
					{When: "context_size", Args: []string{"--ctx-size", "${CONTEXT_SIZE}"}},
					{When: "threads", Args: []string{"--threads", "${THREADS}"}},
				},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions:      true,
					Embeddings:           true,
					Vision:               true,
					Responses:            true,
					AnthropicMessages:    true,
					AnthropicCountTokens: true,
				},
			},
			"rocm-ext": {
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "rocm",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
				},
			},
			"disabled-ext": {
				Enabled:    &disabled,
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
				},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	// 1. Explicit external:<name> resolves cleanly without touching managed index.
	var explainOut bytes.Buffer
	svc.Stdout = &explainOut
	w, err := svc.ResolveWorkload(context.Background(), Request{
		Set:           set,
		EngineFamily:  "external:custom-llama",
		Options:       adapters.RuntimeOptions{ContextSize: 4096, Threads: 4},
		Explain:       true,
		AllowAcquire:  false,
		PublicModelID: "public-llama",
	})
	if err != nil {
		t.Fatalf("ResolveWorkload external: %v", err)
	}
	if backend.idxHits != 0 {
		t.Errorf("external engine resolution consulted managed index %d times, want 0", backend.idxHits)
	}
	if w.Engine.Name != "external:custom-llama" {
		t.Errorf("Engine.Name = %q, want external:custom-llama", w.Engine.Name)
	}
	if w.Engine.Adapter != "external:custom-llama" || w.Engine.AdapterVersion != external.AdapterVersion {
		t.Errorf("Engine.Adapter = %q v%d, want external:custom-llama v1", w.Engine.Adapter, w.Engine.AdapterVersion)
	}
	if w.Engine.Origin != adapters.OriginExternal || w.Engine.Linkage != adapters.LinkageExternal {
		t.Errorf("Origin/Linkage = %q/%q, want external/external", w.Engine.Origin, w.Engine.Linkage)
	}
	if w.Engine.Version != "external" || w.Engine.Variant != "cpu" || w.Engine.Backend != "cpu" {
		t.Errorf("Version/Variant/Backend = %q/%q/%q, want external/cpu/cpu", w.Engine.Version, w.Engine.Variant, w.Engine.Backend)
	}
	if w.Engine.SupportedArchitectures != nil {
		t.Errorf("SupportedArchitectures = %v, want nil", w.Engine.SupportedArchitectures)
	}
	if !slices.Equal(w.Engine.Features, []string{"embeddings", "vision"}) {
		t.Errorf("Features = %v, want [embeddings vision]", w.Engine.Features)
	}
	if len(w.Engine.Digest) != 64 || len(w.Engine.ExecutableSHA256) != 64 {
		t.Errorf("digests should be 64-char hex, got digest=%q exec=%q", w.Engine.Digest, w.Engine.ExecutableSHA256)
	}
	if !strings.Contains(explainOut.String(), "External engine: custom-llama") {
		t.Errorf("expected explain output to stdout, got:\n%s", explainOut.String())
	}

	// 2. Backend alias ("hip" -> "rocm") succeeds; conflicting backend or --variant fails.
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:rocm-ext",
		Backend:      "hip",
	}); err != nil {
		t.Fatalf("expected hip alias to match rocm backend: %v", err)
	}
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:custom-llama",
		Backend:      "cuda",
	}); err == nil || !strings.Contains(err.Error(), "conflicts with requested backend") {
		t.Errorf("expected backend conflict error, got: %v", err)
	}
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:custom-llama",
		Variant:      "cuda12",
	}); err == nil || !strings.Contains(err.Error(), "--variant") {
		t.Errorf("expected variant rejection error, got: %v", err)
	}

	// 3. Disabled and undefined external engines fail clearly with config path.
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:disabled-ext",
	}); err == nil || !strings.Contains(err.Error(), "disabled") || !strings.Contains(err.Error(), svc.Paths.ExternalEnginesFile()) {
		t.Errorf("expected disabled error with config path, got: %v", err)
	}
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:nonexistent",
	}); err == nil || !strings.Contains(err.Error(), "not defined") || !strings.Contains(err.Error(), svc.Paths.ExternalEnginesFile()) {
		t.Errorf("expected not-defined error with config path, got: %v", err)
	}

	// 4. Dry-run rejects unrepresentable runtime options BEFORE spawn.
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:custom-llama",
		Options:      adapters.RuntimeOptions{BatchSize: 512}, // no ${BATCH_SIZE} configured
	}); err == nil || !strings.Contains(err.Error(), "batch_size") {
		t.Errorf("expected pre-spawn dry-run rejection for unrepresentable batch_size, got: %v", err)
	}
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:custom-llama",
		Options:      adapters.RuntimeOptions{ExtraArgs: []string{"--rogue-flag"}},
	}); err == nil || !strings.Contains(err.Error(), "extra arguments") {
		t.Errorf("expected pre-spawn dry-run rejection for arbitrary ExtraArgs, got: %v", err)
	}

	// 5. --engine auto NEVER selects external engines even when zero managed engines exist.
	_, autoErr := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "auto",
		AllowAcquire: false,
	})
	if autoErr == nil {
		t.Fatal("--engine auto unexpectedly succeeded with only external engines configured")
	}

	// 6. --engine-bin regression: bypasses external-engines.toml and keeps llama-server adapter with 0 native APIs.
	binW, err := svc.ResolveWorkload(context.Background(), Request{
		Set:       set,
		EngineBin: binPath,
	})
	if err != nil {
		t.Fatalf("ResolveWorkload --engine-bin: %v", err)
	}
	if binW.Engine.Name != "external" || binW.Engine.Adapter != llama.AdapterName || binW.Engine.Origin != adapters.OriginExternal {
		t.Errorf("--engine-bin EngineRef = %+v, want external/llama-server", binW.Engine)
	}
	a, err := svc.LookupAdapter(binW)
	if err != nil {
		t.Fatalf("LookupAdapter --engine-bin: %v", err)
	}
	if apis := nativeAPIs(a, binW); apis != 0 {
		t.Errorf("--engine-bin nativeAPIs = %b, want 0", apis)
	}

	// Ensure dry-run and explain never actually executed the binary.
	if _, err := os.Stat(sentinel); !os.IsNotExist(err) {
		t.Fatalf("external binary was executed during resolution/explain (sentinel exists)")
	}
}

func TestExplainExternalWorkload(t *testing.T) {
	svc, _, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "should-not-run")
	realBin := writeFakeExternalBinary(t, binDir, "real-server", sentinel)
	linkBin := filepath.Join(binDir, "server-link")
	if err := os.Symlink(realBin, linkBin); err != nil {
		t.Fatalf("symlink: %v", err)
	}
	workDir := t.TempDir()
	gpuZero := 0

	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"explain-srv": {
				Executable:       linkBin,
				WorkingDirectory: workDir,
				Formats:          []string{"gguf"},
				Backend:          "cuda",
				UpstreamModelID:  "served-model-id",
				Args: []string{
					"--host", "${HOST}",
					"--port", "${PORT}",
					"--model", "${MODEL_PATH}",
					"--ctx", "${CONTEXT_SIZE}",
				},
				Defaults: config.ExternalEngineDefaults{
					ContextSize: 2048,
				},
				Environment: map[string]string{
					"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}",
					"CUSTOM_LABEL":         "visible-value",
					"SERVER_PORT_HINT":     "${PORT}",
				},
				Health: config.ExternalHealthConfig{
					Path:           "/healthz",
					ReadyStatus:    []int{200},
					LoadingStatus:  []int{503},
					StartupTimeout: "90s",
				},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
					Responses:       true,
				},
				Resources: config.ExternalResourcesConfig{
					VRAMMiB:  4096,
					RAMMiB:   1024,
					GPUIndex: &gpuZero,
				},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	expl, err := svc.ExplainExternalWorkload(context.Background(), "explain-srv", set, adapters.RuntimeOptions{}, "pub-id")
	if err != nil {
		t.Fatalf("ExplainExternalWorkload: %v", err)
	}
	if expl.ConfigPath != svc.Paths.ExternalEnginesFile() {
		t.Errorf("ConfigPath = %q, want %q", expl.ConfigPath, svc.Paths.ExternalEnginesFile())
	}
	wantResolvedBin, err := filepath.EvalSymlinks(realBin)
	if err != nil {
		t.Fatalf("EvalSymlinks(%s): %v", realBin, err)
	}
	if expl.Status.Status != "available" || expl.Status.ResolvedExecutable != wantResolvedBin {
		t.Errorf("Status = %+v, want available resolving to %s", expl.Status, wantResolvedBin)
	}
	if expl.EffectiveOptions.ContextSize != 2048 {
		t.Errorf("EffectiveOptions.ContextSize = %d, want 2048 (default)", expl.EffectiveOptions.ContextSize)
	}
	if expl.UpstreamModelID != "served-model-id" {
		t.Errorf("UpstreamModelID = %q, want served-model-id", expl.UpstreamModelID)
	}
	if !slices.Contains(expl.DryRunArgs, externalDryRunPortLabel) {
		t.Errorf("DryRunArgs = %v, want %s placeholder", expl.DryRunArgs, externalDryRunPortLabel)
	}
	if slices.Contains(expl.DryRunArgs, "18080") {
		t.Errorf("DryRunArgs leaked literal dry-run port 18080: %v", expl.DryRunArgs)
	}
	if !slices.Contains(expl.DryRunEnv, "CUDA_VISIBLE_DEVICES=0") {
		t.Errorf("DryRunEnv = %v, want CUDA_VISIBLE_DEVICES=0", expl.DryRunEnv)
	}
	if !slices.Contains(expl.DryRunEnv, "SERVER_PORT_HINT="+externalDryRunPortLabel) {
		t.Errorf("DryRunEnv = %v, want SERVER_PORT_HINT=%s", expl.DryRunEnv, externalDryRunPortLabel)
	}

	text := expl.FormatText()
	for _, want := range []string{
		svc.Paths.ExternalEnginesFile(),
		"External engine: explain-srv",
		"symlink target: " + wantResolvedBin,
		"executable sha256: " + expl.EngineRef.ExecutableSHA256,
		"working directory: " + workDir,
		"backend: cuda",
		"formats: gguf",
		"operator-declared assertions",
		"not independently verified",
		"GET /healthz",
		"startup_timeout=1m30s",
		externalDryRunPortLabel,
		"CUSTOM_LABEL=visible-value",
		"cuda exclusive-gpu on pinned GPU 0",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("FormatText() missing %q:\n%s", want, text)
		}
	}
	if _, err := os.Stat(sentinel); !os.IsNotExist(err) {
		t.Fatalf("ExplainExternalWorkload executed the binary!")
	}
}

func TestExternalSchedulingPolicy(t *testing.T) {
	boolPtr := func(b bool) *bool { return &b }
	intPtr := func(i int) *int { return &i }
	ggufWithDims := adapters.Workload{
		ModelSet: store.ModelSet{
			Format: "gguf",
			Metadata: store.GGUFMetadata{
				LayerCount: 32,
				KVHeads:    8,
				HeadDim:    128,
			},
		},
	}
	safetensorsWorkload := adapters.Workload{
		ModelSet: store.ModelSet{Format: "safetensors"},
	}

	makeAdapter := func(t *testing.T, name string, def config.ExternalEngineConfig) *external.Adapter {
		t.Helper()
		a, err := external.NewAdapter(name, def, nil)
		if err != nil {
			t.Fatalf("NewAdapter(%s): %v", name, err)
		}
		return a
	}

	// 1. CPU with explicit RAM budget, non-exclusive.
	cpuA := makeAdapter(t, "cpu-eng", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "cpu",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{RAMMiB: 2048},
	})
	s := ExternalSchedulingPolicy(cpuA, ggufWithDims)
	if s.MemoryEstimate == nil || s.MemoryEstimate.TotalBytes != 2048<<20 || s.ExclusiveAll || s.ExclusiveGPU || !s.DisableTensorSplit {
		t.Errorf("cpu scheduling = %+v", s)
	}

	// 2. Metal with explicit unified memory and explicit exclusive=true.
	metalA := makeAdapter(t, "metal-eng", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "metal",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{VRAMMiB: 4096, RAMMiB: 6144, Exclusive: boolPtr(true)},
	})
	s = ExternalSchedulingPolicy(metalA, ggufWithDims)
	if s.MemoryEstimate == nil || s.MemoryEstimate.TotalBytes != 6144<<20 || !s.ExclusiveAll {
		t.Errorf("metal scheduling = %+v", s)
	}

	// 3. CUDA without MAIN_GPU or fixed gpu_index -> ExclusiveAll.
	cudaNoEnforce := makeAdapter(t, "cuda-no-enforce", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "cuda",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{VRAMMiB: 8192},
	})
	s = ExternalSchedulingPolicy(cudaNoEnforce, ggufWithDims)
	if !s.ExclusiveAll || s.MemoryEstimate != nil {
		t.Errorf("cuda without placement enforcement = %+v, want ExclusiveAll=true", s)
	}

	// 4. CUDA with MAIN_GPU, explicit VRAM & RAM, explicit exclusive=false, and TENSOR_SPLIT.
	cudaShared := makeAdapter(t, "cuda-shared", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "cuda",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "main_gpu", Args: []string{"--mg", "${MAIN_GPU}"}},
			{When: "tensor_split", Args: []string{"--ts", "${TENSOR_SPLIT}"}},
		},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{VRAMMiB: 8192, RAMMiB: 512, Exclusive: boolPtr(false)},
	})
	s = ExternalSchedulingPolicy(cudaShared, ggufWithDims)
	if s.ExclusiveAll || s.ExclusiveGPU || s.DisableTensorSplit || s.MemoryEstimate == nil || s.MemoryEstimate.TotalBytes != 8192<<20 || s.HostOverheadBytes != 512<<20 {
		t.Errorf("cuda shared scheduling = %+v", s)
	}

	// 5. CUDA with resources.gpu_index = 1 + vram_mib = 16384 WITHOUT ${MAIN_GPU} -> ExclusiveAll == true (H2).
	cudaUnenforceablePin := makeAdapter(t, "cuda-unenforceable-pin", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "cuda",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{GPUIndex: intPtr(1), VRAMMiB: 16384},
	})
	s = ExternalSchedulingPolicy(cudaUnenforceablePin, ggufWithDims)
	if !s.ExclusiveAll || len(s.AllowedGPUs) != 0 || !strings.Contains(s.PolicySummary, "${MAIN_GPU}") {
		t.Errorf("cuda gpu_index without ${MAIN_GPU} = %+v, want ExclusiveAll=true and empty AllowedGPUs", s)
	}

	// 5b. CUDA with resources.gpu_index = 1 + vram_mib = 16384 WITH CUDA_VISIBLE_DEVICES = "${MAIN_GPU}" -> ExclusiveAll == false, AllowedGPUs == [1] (H2).
	cudaEnforceablePin := makeAdapter(t, "cuda-enforceable-pin", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "cuda",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		Environment:  map[string]string{"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{GPUIndex: intPtr(1), VRAMMiB: 16384},
	})
	s = ExternalSchedulingPolicy(cudaEnforceablePin, ggufWithDims)
	if s.ExclusiveAll || !s.ExclusiveGPU || !slices.Equal(s.AllowedGPUs, []int{1}) || s.MemoryEstimate == nil || s.MemoryEstimate.TotalBytes != 16384<<20 {
		t.Errorf("cuda gpu_index with ${MAIN_GPU} = %+v, want ExclusiveAll=false AllowedGPUs=[1] VRAM=16384 MiB", s)
	}

	// 5c. CUDA with enforceable pin AND explicit exclusive=true -> ExclusiveAll == true.
	cudaExplicitExcl := makeAdapter(t, "cuda-explicit-excl", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "cuda",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		Environment:  map[string]string{"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{GPUIndex: intPtr(1), VRAMMiB: 16384, Exclusive: boolPtr(true)},
	})
	s = ExternalSchedulingPolicy(cudaExplicitExcl, ggufWithDims)
	if !s.ExclusiveAll {
		t.Errorf("cuda with explicit exclusive=true = %+v, want ExclusiveAll=true", s)
	}

	// 5d. CUDA with enforceable pinned gpu_index, no explicit VRAM: GGUF with dims -> ExclusiveGPU + nil estimate; safetensors -> ExclusiveAll.
	cudaPinned := makeAdapter(t, "cuda-pinned", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf", "safetensors"},
		Backend:      "cuda",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_DIR}"},
		Environment:  map[string]string{"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{GPUIndex: intPtr(1)},
	})
	s = ExternalSchedulingPolicy(cudaPinned, ggufWithDims)
	if !s.ExclusiveGPU || s.ExclusiveAll || s.MemoryEstimate != nil || !slices.Equal(s.AllowedGPUs, []int{1}) {
		t.Errorf("cuda pinned GGUF = %+v", s)
	}
	s = ExternalSchedulingPolicy(cudaPinned, safetensorsWorkload)
	if !s.ExclusiveAll || s.MemoryEstimate != nil || !slices.Equal(s.AllowedGPUs, []int{1}) {
		t.Errorf("cuda pinned safetensors = %+v", s)
	}

	// 5e. Metal with resources.gpu_index without ${MAIN_GPU} -> ExclusiveAll == true.
	metalUnenforceablePin := makeAdapter(t, "metal-unenforceable-pin", config.ExternalEngineConfig{
		Executable:   "/bin/true",
		Formats:      []string{"gguf"},
		Backend:      "metal",
		Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		Resources:    config.ExternalResourcesConfig{GPUIndex: intPtr(0), VRAMMiB: 8192},
	})
	s = ExternalSchedulingPolicy(metalUnenforceablePin, ggufWithDims)
	if !s.ExclusiveAll || len(s.AllowedGPUs) != 0 {
		t.Errorf("metal gpu_index without ${MAIN_GPU} = %+v, want ExclusiveAll=true", s)
	}

	// 6. Vulkan / ROCm / SYCL -> always ExclusiveAll.
	for _, backend := range []string{"vulkan", "rocm", "sycl"} {
		a := makeAdapter(t, "ext-"+backend, config.ExternalEngineConfig{
			Executable:   "/bin/true",
			Formats:      []string{"gguf"},
			Backend:      backend,
			Args:         []string{"${HOST}", "${PORT}", "${MODEL_PATH}"},
			Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
			Resources:    config.ExternalResourcesConfig{VRAMMiB: 4096, GPUIndex: intPtr(0)},
		})
		s = ExternalSchedulingPolicy(a, ggufWithDims)
		if !s.ExclusiveAll {
			t.Errorf("%s scheduling = %+v, want ExclusiveAll=true", backend, s)
		}
	}
}

func TestResolveCatalogEntryExternal(t *testing.T) {
	svc, backend, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "never-run")
	binPath := writeFakeExternalBinary(t, binDir, "ext-bin", sentinel)
	missingBin := filepath.Join(binDir, "missing-bin")
	gpuZero := 0

	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"gen-ext": {
				Executable:  binPath,
				Formats:     []string{"gguf"},
				Backend:     "cuda",
				Args:        []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Environment: map[string]string{"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions:      true,
					Responses:            true,
					AnthropicMessages:    true,
					AnthropicCountTokens: false,
				},
				Resources: config.ExternalResourcesConfig{
					VRAMMiB:  4096,
					RAMMiB:   512,
					GPUIndex: &gpuZero,
				},
			},
			"embed-ext": {
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					Embeddings: true,
				},
			},
			"missing-ext": {
				Executable: missingBin,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
				},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	modelRef := store.RefPrefixSetDigest + set.SetDigest
	items := []store.DownloadableModel{
		{
			ID:            "ext-gen-model",
			HFRef:         modelRef,
			EnginePolicy:  "external:gen-ext",
			RouterExposed: true,
		},
		{
			ID:            "ext-embed-model",
			HFRef:         modelRef,
			EnginePolicy:  "external:embed-ext",
			RouterExposed: true,
		},
		{
			ID:            "ext-missing-model",
			HFRef:         modelRef,
			EnginePolicy:  "external:missing-ext",
			RouterExposed: true,
		},
	}

	// Test through ResolveCatalogBatch so batch caching + isolation are exercised together.
	entries := svc.ResolveCatalogBatch(context.Background(), backend.models, items)
	if len(entries) != 3 {
		t.Fatalf("got %d entries, want 3", len(entries))
	}

	gen := entries[0]
	if !gen.Provisioned {
		t.Fatalf("gen entry unprovisioned: %s", gen.ProvisionError)
	}
	if gen.NativeAPIs != (router.Responses | router.Messages) {
		t.Errorf("gen.NativeAPIs = %b, want Responses|Messages", gen.NativeAPIs)
	}
	if gen.EmbeddingMode {
		t.Error("gen.EmbeddingMode = true, want false")
	}
	if !gen.ExclusiveGPU || gen.ExclusiveAll || !gen.DisableTensorSplit {
		t.Errorf("gen scheduling flags = ExclusiveGPU:%v ExclusiveAll:%v DisableTensorSplit:%v",
			gen.ExclusiveGPU, gen.ExclusiveAll, gen.DisableTensorSplit)
	}
	if !slices.Equal(gen.AllowedGPUs, []int{0}) || gen.HostOverheadBytes != 512<<20 {
		t.Errorf("gen AllowedGPUs=%v HostOverheadBytes=%d", gen.AllowedGPUs, gen.HostOverheadBytes)
	}
	if gen.MemoryEstimate == nil || gen.MemoryEstimate.TotalBytes != 4096<<20 {
		t.Errorf("gen MemoryEstimate = %+v, want 4096 MiB", gen.MemoryEstimate)
	}
	if _, ok := gen.Adapter.(*external.Adapter); !ok {
		t.Errorf("gen.Adapter = %T, want *external.Adapter", gen.Adapter)
	}

	emb := entries[1]
	if !emb.Provisioned {
		t.Fatalf("embed entry unprovisioned: %s", emb.ProvisionError)
	}
	if !emb.EmbeddingMode {
		t.Error("embed.EmbeddingMode = false, want true for embeddings-only external engine")
	}
	if emb.NativeAPIs != 0 {
		t.Errorf("embed.NativeAPIs = %b, want 0", emb.NativeAPIs)
	}

	missing := entries[2]
	if missing.Provisioned {
		t.Error("missing external executable entry should be unprovisioned")
	}
	if !strings.Contains(missing.ProvisionError, missingBin) {
		t.Errorf("missing.ProvisionError = %q, want executable path %q", missing.ProvisionError, missingBin)
	}
	if _, err := os.Stat(sentinel); !os.IsNotExist(err) {
		t.Fatalf("ResolveCatalogBatch executed the binary!")
	}
}

// H1: ExternalExplanation must never leak secret environment values in its
// serialized JSON payload on either success or partial failure, even when
// constructed with an in-memory secret environment variable.
func TestExplainExternalWorkloadJSONRedaction(t *testing.T) {
	svc, _, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exec")
	binPath := writeFakeExternalBinary(t, binDir, "srv-bin", sentinel)

	const secretVal = "super-secret-token-value-987654"
	const otherSecret = "another-api-key-secret-123456"

	// 1. Partial-failure case with in-memory secret env vars in snapshot.
	partialSnap := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"secret-srv": {
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Environment: map[string]string{
					"MY_CUSTOM_API_KEY": secretVal,
					"SERVICE_TOKEN":     otherSecret,
					"SAFE_FLAG":         "enabled",
				},
				Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
			},
		},
	}
	svc.ExternalEnginesConfig = &partialSnap
	partialExpl, err := svc.ExplainExternalWorkload(context.Background(), "secret-srv", set, adapters.RuntimeOptions{}, "pub-secret")
	if err == nil {
		t.Fatal("expected partial error for secret env var in external config")
	}
	partialJSON, jerr := json.Marshal(partialExpl)
	if jerr != nil {
		t.Fatalf("marshal partial ExternalExplanation: %v", jerr)
	}
	if strings.Contains(string(partialJSON), secretVal) || strings.Contains(string(partialJSON), otherSecret) {
		t.Fatalf("partial ExternalExplanation JSON leaked secret value:\n%s", string(partialJSON))
	}
	if partialExpl.Status.Config.Environment["MY_CUSTOM_API_KEY"] != "<redacted>" ||
		partialExpl.Status.Config.Environment["SERVICE_TOKEN"] != "<redacted>" ||
		partialExpl.Status.Config.Environment["SAFE_FLAG"] != "enabled" {
		t.Errorf("partial Status.Config.Environment = %v, want redacted secrets + preserved SAFE_FLAG", partialExpl.Status.Config.Environment)
	}

	// 2. Success case marshaling ExternalExplanation to JSON + DryRunEnv redaction via config.RedactExternalEnv.
	okSnap := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"clean-srv": {
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Environment: map[string]string{
					"SAFE_FLAG": "enabled",
				},
				Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
			},
		},
	}
	svc.ExternalEnginesConfig = &okSnap
	okExpl, err := svc.ExplainExternalWorkload(context.Background(), "clean-srv", set, adapters.RuntimeOptions{}, "pub-clean")
	if err != nil {
		t.Fatalf("ExplainExternalWorkload clean-srv: %v", err)
	}
	// Verify defense-in-depth sanitizeDryRunEnv redacts secret keys via config.RedactExternalEnv.
	okExpl.DryRunEnv = sanitizeDryRunEnv(
		[]string{"MY_SECRET_TOKEN=" + secretVal, "SAFE_PORT=18080"},
		[]string{"MY_SECRET_TOKEN=" + secretVal, "SAFE_PORT=29191"},
		[]dryRunReplacement{{tokA: "18080", tokB: "29191", label: externalDryRunPortLabel}},
	)
	okJSON, jerr := json.Marshal(okExpl)
	if jerr != nil {
		t.Fatalf("marshal success ExternalExplanation: %v", jerr)
	}
	if strings.Contains(string(okJSON), secretVal) {
		t.Fatalf("success ExternalExplanation JSON leaked secret value:\n%s", string(okJSON))
	}
	if !slices.Contains(okExpl.DryRunEnv, "MY_SECRET_TOKEN=<redacted>") ||
		!slices.Contains(okExpl.DryRunEnv, "SAFE_PORT="+externalDryRunPortLabel) {
		t.Errorf("DryRunEnv = %v, want redacted token and replaced port", okExpl.DryRunEnv)
	}
}

// H3: ResolveCatalogEntry and ExplainExternalWorkload must succeed for an
// external engine with CUDA_VISIBLE_DEVICES = "${MAIN_GPU}" and no fixed
// gpu_index so it reaches the router scheduler cleanly.
func TestResolveCatalogEntryExternalDynamicMainGPU(t *testing.T) {
	svc, backend, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exec")
	binPath := writeFakeExternalBinary(t, binDir, "dyn-cuda-bin", sentinel)

	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"dyn-cuda": {
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "cuda",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Environment: map[string]string{
					"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}",
				},
				Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
				Resources:    config.ExternalResourcesConfig{VRAMMiB: 8192},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	entry := svc.ResolveCatalogEntry(context.Background(), backend.models, store.DownloadableModel{
		ID:            "dyn-cuda-model",
		HFRef:         store.RefPrefixSetDigest + set.SetDigest,
		EnginePolicy:  "external:dyn-cuda",
		RouterExposed: true,
	})
	if !entry.Provisioned {
		t.Fatalf("ResolveCatalogEntry failed for dynamic ${MAIN_GPU} engine: %s", entry.ProvisionError)
	}
	if entry.ExclusiveAll || !entry.ExclusiveGPU || len(entry.AllowedGPUs) != 0 {
		t.Errorf("dynamic ${MAIN_GPU} scheduling = ExclusiveAll:%v ExclusiveGPU:%v AllowedGPUs:%v",
			entry.ExclusiveAll, entry.ExclusiveGPU, entry.AllowedGPUs)
	}

	expl, err := svc.ExplainExternalWorkload(context.Background(), "dyn-cuda", set, adapters.RuntimeOptions{}, "dyn-cuda-model")
	if err != nil {
		t.Fatalf("ExplainExternalWorkload dynamic ${MAIN_GPU}: %v", err)
	}
	if !slices.Contains(expl.DryRunEnv, "CUDA_VISIBLE_DEVICES="+externalDryRunMainGPULabel) {
		t.Errorf("DryRunEnv = %v, want CUDA_VISIBLE_DEVICES=%s", expl.DryRunEnv, externalDryRunMainGPULabel)
	}
	if _, err := os.Stat(sentinel); !os.IsNotExist(err) {
		t.Fatal("external binary was executed during catalog/explain")
	}
}

// M4: Passing a pre-validated ExternalEnginesConfig snapshot to Service pins
// all resolution (including batched catalog builds) to that snapshot even if
// external-engines.toml on disk is modified or corrupted afterward.
func TestServiceExternalEnginesSnapshotImmutable(t *testing.T) {
	svc, backend, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exec")
	binPath := writeFakeExternalBinary(t, binDir, "snap-bin", sentinel)

	snap := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"snap-srv": {
				Executable:      binPath,
				Formats:         []string{"gguf"},
				Backend:         "cpu",
				UpstreamModelID: "snapshot-model-v1",
				Args:            []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities:    config.ExternalCapabilitiesConfig{ChatCompletions: true},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), snap); err != nil {
		t.Fatalf("save initial external engines: %v", err)
	}
	svc.ExternalEnginesConfig = &snap

	// Mutate external-engines.toml on disk to remove snap-srv and then corrupt it.
	if err := os.WriteFile(svc.Paths.ExternalEnginesFile(), []byte("not valid toml [[["), 0o600); err != nil {
		t.Fatalf("corrupt external-engines.toml: %v", err)
	}

	gotCfg, err := svc.ExternalEngines()
	if err != nil {
		t.Fatalf("ExternalEngines() with snapshot failed after disk mutation: %v", err)
	}
	if gotCfg.Engines["snap-srv"].UpstreamModelID != "snapshot-model-v1" {
		t.Errorf("snapshot UpstreamModelID = %q, want snapshot-model-v1", gotCfg.Engines["snap-srv"].UpstreamModelID)
	}

	if _, _, err := svc.ResolveExternalEngine(context.Background(), "snap-srv"); err != nil {
		t.Fatalf("ResolveExternalEngine with snapshot failed after disk corruption: %v", err)
	}
	if _, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:snap-srv",
	}); err != nil {
		t.Fatalf("ResolveWorkload with snapshot failed after disk corruption: %v", err)
	}
	entries := svc.ResolveCatalogBatch(context.Background(), backend.models, []store.DownloadableModel{
		{
			ID:            "snap-model",
			HFRef:         store.RefPrefixSetDigest + set.SetDigest,
			EnginePolicy:  "external:snap-srv",
			RouterExposed: true,
		},
	})
	if len(entries) != 1 || !entries[0].Provisioned {
		t.Fatalf("ResolveCatalogBatch with snapshot failed after disk corruption: %+v", entries)
	}
}

// M5: External [defaults] must merge into unset Workload.Options fields before
// memory estimation and residency key calculation, while explicit CLI/profile
// options still win.
func TestResolveWorkloadExternalDefaultsPrecedence(t *testing.T) {
	svc, backend, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exec")
	binPath := writeFakeExternalBinary(t, binDir, "defaults-bin", sentinel)

	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"defaults-srv": {
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				OptionalArgs: []config.ExternalOptionalArgGroup{
					{When: "context_size", Args: []string{"--ctx-size", "${CONTEXT_SIZE}"}},
					{When: "parallel_slots", Args: []string{"--parallel", "${PARALLEL_SLOTS}"}},
				},
				Defaults: config.ExternalEngineDefaults{
					ContextSize:   32768,
					ParallelSlots: 4,
				},
				Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	// 1. Unset CLI/profile options inherit external [defaults].
	wDef, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:defaults-srv",
	})
	if err != nil {
		t.Fatalf("ResolveWorkload with defaults: %v", err)
	}
	if wDef.Options.ContextSize != 32768 || wDef.Options.ParallelSlots != 4 {
		t.Errorf("default Workload.Options = {ContextSize:%d ParallelSlots:%d}, want {32768 4}",
			wDef.Options.ContextSize, wDef.Options.ParallelSlots)
	}

	// Also verify through ResolveCatalogEntry so router memory estimation sees them.
	entry := svc.ResolveCatalogEntry(context.Background(), backend.models, store.DownloadableModel{
		ID:            "defaults-model",
		HFRef:         store.RefPrefixSetDigest + set.SetDigest,
		EnginePolicy:  "external:defaults-srv",
		RouterExposed: true,
	})
	if !entry.Provisioned {
		t.Fatalf("ResolveCatalogEntry with defaults unprovisioned: %s", entry.ProvisionError)
	}
	if entry.Workload.Options.ContextSize != 32768 || entry.Workload.Options.ParallelSlots != 4 {
		t.Errorf("catalog Workload.Options = {ContextSize:%d ParallelSlots:%d}, want {32768 4}",
			entry.Workload.Options.ContextSize, entry.Workload.Options.ParallelSlots)
	}

	// 2. Explicit CLI/profile options override external [defaults].
	wOverride, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:defaults-srv",
		Options: adapters.RuntimeOptions{
			ContextSize:   8192,
			ParallelSlots: 2,
		},
	})
	if err != nil {
		t.Fatalf("ResolveWorkload with overrides: %v", err)
	}
	if wOverride.Options.ContextSize != 8192 || wOverride.Options.ParallelSlots != 2 {
		t.Errorf("overridden Workload.Options = {ContextSize:%d ParallelSlots:%d}, want {8192 2}",
			wOverride.Options.ContextSize, wOverride.Options.ParallelSlots)
	}
}

// M7: External GGUF workloads paired with an audio-only CLIP projector must
// set AudioOnlyProjector == true through the real ResolveCatalogEntry path.
func TestResolveCatalogEntryExternalAudioOnlyProjector(t *testing.T) {
	svc, backend, _ := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exec")
	binPath := writeFakeExternalBinary(t, binDir, "mm-ext-bin", sentinel)

	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"mm-ext": {
				Executable: binPath,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				OptionalArgs: []config.ExternalOptionalArgGroup{
					{When: "mmproj", Args: []string{"--mmproj", "${MMPROJ_PATH}"}},
				},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
					Vision:          true,
				},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	baseGGUF := endpointFixture(t, map[string]any{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(16),
		"llama.attention.head_count":    uint32(16),
		"llama.attention.head_count_kv": uint32(4),
		"llama.embedding_length":        uint32(2048),
		"llama.context_length":          uint32(4096),
	})
	audioProjSrc := endpointFixture(t, map[string]any{
		"general.architecture":   "clip",
		"clip.has_audio_encoder": true,
	})
	audioProj := filepath.Join(filepath.Dir(audioProjSrc), "mmproj-audio.gguf")
	if err := os.Rename(audioProjSrc, audioProj); err != nil {
		t.Fatalf("rename audio projector fixture: %v", err)
	}
	visionProjSrc := endpointFixture(t, map[string]any{
		"general.architecture":    "clip",
		"clip.has_vision_encoder": true,
	})
	visionProj := filepath.Join(filepath.Dir(visionProjSrc), "mmproj-vision.gguf")
	if err := os.Rename(visionProjSrc, visionProj); err != nil {
		t.Fatalf("rename vision projector fixture: %v", err)
	}

	audioSet, err := backend.models.Import(context.Background(), baseGGUF, modelstore.ImportOptions{
		Name:       "audio-proj-model",
		MMProjPath: audioProj,
		Copy:       true,
	})
	if err != nil {
		t.Fatalf("import audio-proj model: %v", err)
	}
	visionSet, err := backend.models.Import(context.Background(), baseGGUF, modelstore.ImportOptions{
		Name:       "vision-proj-model",
		MMProjPath: visionProj,
		Copy:       true,
	})
	if err != nil {
		t.Fatalf("import vision-proj model: %v", err)
	}

	audioEntry := svc.ResolveCatalogEntry(context.Background(), backend.models, store.DownloadableModel{
		ID:            "ext-audio-proj",
		HFRef:         store.RefPrefixSetDigest + audioSet.SetDigest,
		EnginePolicy:  "external:mm-ext",
		RouterExposed: true,
	})
	if !audioEntry.Provisioned {
		t.Fatalf("audio-proj entry unprovisioned: %s", audioEntry.ProvisionError)
	}
	if !audioEntry.AudioOnlyProjector {
		t.Error("audio-proj external entry AudioOnlyProjector = false, want true")
	}

	visionEntry := svc.ResolveCatalogEntry(context.Background(), backend.models, store.DownloadableModel{
		ID:            "ext-vision-proj",
		HFRef:         store.RefPrefixSetDigest + visionSet.SetDigest,
		EnginePolicy:  "external:mm-ext",
		RouterExposed: true,
	})
	if !visionEntry.Provisioned {
		t.Fatalf("vision-proj entry unprovisioned: %s", visionEntry.ProvisionError)
	}
	if visionEntry.AudioOnlyProjector {
		t.Error("vision-proj external entry AudioOnlyProjector = true, want false")
	}
}

// M11: Reject combining --engine external:<name> with --engine-bin, and reject
// any user ExtraArgs containing --llmmgr-external-* directives.
func TestResolveWorkloadExternalConflictsAndSpoofedDirectives(t *testing.T) {
	svc, _, set := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exec")
	binPath := writeFakeExternalBinary(t, binDir, "conflict-bin", sentinel)

	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"ext-srv": {
				Executable:   binPath,
				Formats:      []string{"gguf"},
				Backend:      "cpu",
				Args:         []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	// 1. --engine external:<name> + --engine-bin must error in both ResolveWorkload and ExplainWorkload.
	_, err := svc.ResolveWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:ext-srv",
		EngineBin:    binPath,
	})
	if err == nil || !strings.Contains(err.Error(), "cannot combine --engine external:ext-srv with --engine-bin") {
		t.Errorf("ResolveWorkload conflict err = %v, want cannot combine --engine external:ext-srv with --engine-bin", err)
	}

	_, err = svc.ExplainWorkload(context.Background(), Request{
		Set:          set,
		EngineFamily: "external:ext-srv",
		EngineBin:    binPath,
	})
	if err == nil || !strings.Contains(err.Error(), "cannot combine --engine external:ext-srv with --engine-bin") {
		t.Errorf("ExplainWorkload conflict err = %v, want cannot combine --engine external:ext-srv with --engine-bin", err)
	}

	// 2. Spoofed --llmmgr-external-* in user ExtraArgs must be rejected.
	for _, tc := range []struct {
		name string
		req  Request
	}{
		{
			name: "external-engine-main-gpu",
			req: Request{
				Set:          set,
				EngineFamily: "external:ext-srv",
				Options:      adapters.RuntimeOptions{ExtraArgs: []string{external.PlacementArgMainGPU, "1"}},
			},
		},
		{
			name: "external-engine-tensor-split",
			req: Request{
				Set:          set,
				EngineFamily: "external:ext-srv",
				Options:      adapters.RuntimeOptions{ExtraArgs: []string{external.PlacementArgTensorSplit, "1,1"}},
			},
		},
		{
			name: "engine-bin-spoofed-directive",
			req: Request{
				Set:       set,
				EngineBin: binPath,
				Options:   adapters.RuntimeOptions{ExtraArgs: []string{external.PlacementArgMainGPU, "0"}},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, rerr := svc.ResolveWorkload(context.Background(), tc.req)
			if rerr == nil || !strings.Contains(rerr.Error(), "reserved internal directive") {
				t.Errorf("ResolveWorkload(%s) err = %v, want reserved internal directive rejection", tc.name, rerr)
			}
		})
	}
}

// Low: Dry-run explain must replace ONLY exact ${PORT} expansions and never
// corrupt static "18080" substrings in model paths, names, or env values.
func TestExplainExternalWorkloadPreserves18080InModelPath(t *testing.T) {
	svc, backend, _ := newTestExternalService(t)
	binDir := t.TempDir()
	sentinel := filepath.Join(t.TempDir(), "must-not-exec")
	binPath := writeFakeExternalBinary(t, binDir, "port-srv", sentinel)

	ggufDir := filepath.Join(t.TempDir(), "model-18080-dir")
	if err := os.MkdirAll(ggufDir, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	srcGGUF := endpointFixture(t, map[string]any{
		"general.architecture":          "llama",
		"llama.block_count":             uint32(16),
		"llama.attention.head_count":    uint32(16),
		"llama.attention.head_count_kv": uint32(4),
		"llama.embedding_length":        uint32(2048),
		"llama.context_length":          uint32(4096),
	})
	namedGGUF := filepath.Join(ggufDir, "llama-18080-q4.gguf")
	data, err := os.ReadFile(srcGGUF)
	if err != nil {
		t.Fatalf("read fixture gguf: %v", err)
	}
	if err := os.WriteFile(namedGGUF, data, 0o600); err != nil {
		t.Fatalf("write named gguf: %v", err)
	}

	set18080, err := backend.models.Import(context.Background(), namedGGUF, modelstore.ImportOptions{
		Name: "llama-18080",
		Copy: true,
	})
	if err != nil {
		t.Fatalf("import model with 18080 in path: %v", err)
	}

	cfg := config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"port-srv": {
				Executable:      binPath,
				Formats:         []string{"gguf"},
				Backend:         "cpu",
				UpstreamModelID: "model-18080",
				Args: []string{
					"--host", "${HOST}",
					"--port", "${PORT}",
					"--model", "${MODEL_PATH}",
					"--alias", "${MODEL_ID}",
					"--url", "http://${HOST}:${PORT}/v1/18080",
				},
				Environment: map[string]string{
					"CALLBACK_URL": "http://${HOST}:${PORT}/model-18080",
				},
				Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
			},
		},
	}
	if err := config.SaveExternalEngines(svc.Paths.ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external engines: %v", err)
	}

	expl, err := svc.ExplainExternalWorkload(context.Background(), "port-srv", set18080, adapters.RuntimeOptions{}, "pub-18080")
	if err != nil {
		t.Fatalf("ExplainExternalWorkload: %v", err)
	}

	// Verify --port became the dry-run port label.
	portIdx := slices.Index(expl.DryRunArgs, "--port")
	if portIdx < 0 || portIdx+1 >= len(expl.DryRunArgs) || expl.DryRunArgs[portIdx+1] != externalDryRunPortLabel {
		t.Fatalf("DryRunArgs --port value = %v, want %s", expl.DryRunArgs, externalDryRunPortLabel)
	}

	// Verify --model path retained its literal "18080" intact.
	modelIdx := slices.Index(expl.DryRunArgs, "--model")
	if modelIdx < 0 || modelIdx+1 >= len(expl.DryRunArgs) {
		t.Fatalf("DryRunArgs missing --model: %v", expl.DryRunArgs)
	}
	modelArg := expl.DryRunArgs[modelIdx+1]
	if !strings.Contains(modelArg, "18080") || strings.Contains(modelArg, externalDryRunPortLabel) {
		t.Errorf("--model path was corrupted by port replacement: %q", modelArg)
	}

	// Verify --alias retained "model-18080" intact.
	aliasIdx := slices.Index(expl.DryRunArgs, "--alias")
	if aliasIdx < 0 || aliasIdx+1 >= len(expl.DryRunArgs) || expl.DryRunArgs[aliasIdx+1] != "model-18080" {
		t.Errorf("--alias arg = %v, want model-18080", expl.DryRunArgs)
	}

	// Verify combined arg replaced only ${PORT} and kept trailing /18080.
	wantURL := "http://127.0.0.1:" + externalDryRunPortLabel + "/v1/18080"
	if !slices.Contains(expl.DryRunArgs, wantURL) {
		t.Errorf("DryRunArgs = %v, want %q", expl.DryRunArgs, wantURL)
	}

	// Verify env var replaced only ${PORT} and kept /model-18080.
	wantEnv := "CALLBACK_URL=http://127.0.0.1:" + externalDryRunPortLabel + "/model-18080"
	if !slices.Contains(expl.DryRunEnv, wantEnv) {
		t.Errorf("DryRunEnv = %v, want %q", expl.DryRunEnv, wantEnv)
	}
}
