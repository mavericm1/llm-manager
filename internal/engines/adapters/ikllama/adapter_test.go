package ikllama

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

// testWorkload returns a valid single-weight CPU workload for adapter
// tests, targeting the experimental ik_llama.cpp engine.
func testWorkload() adapters.Workload {
	return adapters.Workload{
		ID: "ikllama-workload",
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
			Digest:           strings.Repeat("b", 64),
			ExecutableSHA256: strings.Repeat("c", 64),
			ExecutablePath:   "/engines/ik_llama.cpp/main-d3d432da-r1/llama-server",
			Name:             "ik_llama.cpp",
			Variant:          "cpu-avx2",
			Version:          "main-d3d432da-r1",
			Adapter:          AdapterName,
			AdapterVersion:   AdapterVersion,
			Backend:          "cpu",
			Linkage:          adapters.LinkageFullyStatic,
			Origin:           adapters.OriginRegistry,
		},
	}
}

func TestIKLlamaAdapterImplementsContract(t *testing.T) {
	var a adapters.Adapter = NewAdapter(nil)
	if a.Name() != AdapterName || AdapterName != "ik-llama-server" {
		t.Errorf("Name = %q, want %q", a.Name(), "ik-llama-server")
	}
	if a.Version() != AdapterVersion || AdapterVersion != 1 {
		t.Errorf("Version = %d, want %d", a.Version(), 1)
	}
	// The experimental engine adapter is a SEPARATE record from the
	// llama-server adapter (ARCHITECTURE.md §5 P2, §11 2E): both names
	// must be distinct and both resolvable side by side.
	if AdapterName == "llama-server" {
		t.Error("ik-llama-server must not reuse the llama-server adapter name")
	}
}

func TestIKLlamaAdapterRegister(t *testing.T) {
	r := adapters.NewRegistry()
	a := NewAdapter(nil)
	if err := a.Register(r); err != nil {
		t.Fatalf("Register: %v", err)
	}
	got, err := r.Lookup(AdapterName, AdapterVersion)
	if err != nil {
		t.Fatalf("Lookup: %v", err)
	}
	if got.Name() != AdapterName {
		t.Errorf("Lookup returned adapter %q", got.Name())
	}
	latest, err := r.Latest(AdapterName)
	if err != nil {
		t.Fatalf("Latest: %v", err)
	}
	if latest.Version() != AdapterVersion {
		t.Errorf("Latest version = %d, want %d", latest.Version(), AdapterVersion)
	}
	if err := a.Register(r); err == nil {
		t.Error("duplicate (name, version) registration accepted")
	}
	// Side-by-side with the llama-server adapter in one registry.
	if err := r.Register(&llamaServerStub{}); err != nil {
		t.Fatalf("register stub llama-server: %v", err)
	}
	if _, err := r.Lookup("llama-server", 1); err != nil {
		t.Errorf("llama-server not resolvable alongside ik-llama-server: %v", err)
	}
}

// llamaServerStub is a minimal adapters.Adapter used to prove both engine
// adapters coexist in one registry.
type llamaServerStub struct{}

func (*llamaServerStub) Name() string { return "llama-server" }
func (*llamaServerStub) Version() int { return 1 }
func (*llamaServerStub) Capabilities(adapters.EngineRef) adapters.Capabilities {
	return adapters.Capabilities{}
}
func (*llamaServerStub) BuildCmd(adapters.Workload, string, int) (adapters.CmdSpec, error) {
	return adapters.CmdSpec{}, nil
}
func (*llamaServerStub) HealthCheck(context.Context, string) adapters.HealthResult {
	return adapters.HealthResult{}
}
func (*llamaServerStub) ParseError(string) adapters.ClassifiedError {
	return adapters.ClassifiedError{}
}
func (*llamaServerStub) TranslateModelID(string, adapters.Workload) string { return "" }

func TestIKLlamaCapabilities(t *testing.T) {
	a := NewAdapter(nil)

	// CPU engine: architectures nil (unknown) passes through untouched.
	caps := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: nil})
	if len(caps.Formats) != 1 || caps.Formats[0] != "gguf" {
		t.Errorf("Formats = %v, want [gguf]", caps.Formats)
	}
	if caps.Architectures != nil {
		t.Errorf("Architectures = %v, want nil (unknown) preserved from the engine ref", caps.Architectures)
	}
	// ik-llama-server advertises exactly its text-generation endpoint
	// set — and NEVER the image endpoints (the router's pre-residency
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
		t.Error("ik-llama-server must report SupportsImageGeneration false")
	}
	if !caps.SupportsVision || !caps.SupportsEmbeddings || !caps.SupportsFlashAttention ||
		!caps.SupportsKVCacheQuant || !caps.SupportsStreaming {
		t.Errorf("ik-llama-server must support vision, embeddings, flash attention, KV-cache quant and streaming: %+v", caps)
	}
	if caps.SupportsGPULayers {
		t.Error("a CPU-only build must report SupportsGPULayers false (the fork ignores --gpu-layers)")
	}
	if len(caps.Backends) != 1 || caps.Backends[0] != "cpu" {
		t.Errorf("Backends = %v, want [cpu]", caps.Backends)
	}

	// Unknown backend (external binary): offload stays permitted.
	unkCaps := a.Capabilities(adapters.EngineRef{Backend: "", SupportedArchitectures: nil})
	if !unkCaps.SupportsGPULayers {
		t.Error("an unknown backend must not be assumed CPU-only")
	}

	// Tested-none: an empty non-nil slice stays empty non-nil (frozen
	// 0B/1A distinction — never conflated with nil/unknown).
	noneCaps := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: []string{}})
	if noneCaps.Architectures == nil {
		t.Error("tested-none Architectures collapsed to nil; the frozen distinction is lost")
	}
	if len(noneCaps.Architectures) != 0 {
		t.Errorf("Architectures = %v, want empty", noneCaps.Architectures)
	}
}

func TestIKLlamaCapabilitiesValidateWorkloadArchDistinction(t *testing.T) {
	a := NewAdapter(nil)

	// nil (unknown) architectures never reject a known model
	// architecture.
	w := testWorkload()
	if err := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: nil}).ValidateWorkload(w); err != nil {
		t.Errorf("unknown architectures must not reject: %v", err)
	}
	// Empty (tested-none) architectures reject any known architecture.
	err := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: []string{}}).ValidateWorkload(w)
	if err == nil {
		t.Error("tested-none architectures must reject a known architecture")
	}
	// An explicit list rejects an architecture outside it.
	err = a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: []string{"qwen3"}}).ValidateWorkload(w)
	if err == nil {
		t.Error("architecture list without the model architecture must reject")
	}
}

func TestIKLlamaBuildCmdMinimalCPU(t *testing.T) {
	a := NewAdapter(nil)
	cmd, err := a.BuildCmd(testWorkload(), "127.0.0.1", 34567)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if cmd.Executable != "/engines/ik_llama.cpp/main-d3d432da-r1/llama-server" {
		t.Errorf("Executable = %q", cmd.Executable)
	}
	if cmd.WorkDir != "/models/test" {
		t.Errorf("WorkDir = %q, want the model directory", cmd.WorkDir)
	}
	if !hasFlagPair(cmd.Args, "--model", "/models/test/model.gguf") {
		t.Errorf("argv missing --model <primary weights>: %v", cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--host", "127.0.0.1") {
		t.Errorf("argv missing --host: %v", cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--port", "34567") {
		t.Errorf("argv missing --port: %v", cmd.Args)
	}
	// FORK DIVERGENCE: the headless spelling is "--webui none"; the fork
	// has no --no-webui flag at all.
	if !hasFlagPair(cmd.Args, "--webui", "none") {
		t.Errorf("argv missing --webui none (fork headless spelling): %v", cmd.Args)
	}
	if hasFlag(cmd.Args, "--no-webui") {
		t.Errorf("argv contains the upstream-only --no-webui flag, which ik_llama.cpp rejects: %v", cmd.Args)
	}
	// Unset options must not appear at all.
	for _, flag := range []string{"--ctx-size", "--threads", "--gpu-layers", "--n-gpu-layers",
		"--parallel", "--batch-size", "--flash-attn", "--cache-type-k", "--cache-type-v",
		"--embeddings", "--mmproj", "--alias"} {
		if hasFlag(cmd.Args, flag) {
			t.Errorf("argv contains unset option %q: %v", flag, cmd.Args)
		}
	}
}

func TestIKLlamaBuildCmdSplitGGUF(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Members = []adapters.ResolvedMember{
		{Role: adapters.RoleWeightsShard, RelativePath: "model-00002-of-00004.gguf", AbsPath: "/models/test/model-00002-of-00004.gguf", Size: 1, SHA256: strings.Repeat("a", 64)},
		{Role: adapters.RoleWeightsShard, RelativePath: "model-00001-of-00004.gguf", AbsPath: "/models/test/model-00001-of-00004.gguf", Size: 1, SHA256: strings.Repeat("a", 64)},
		{Role: adapters.RoleWeightsShard, RelativePath: "model-00004-of-00004.gguf", AbsPath: "/models/test/model-00004-of-00004.gguf", Size: 1, SHA256: strings.Repeat("a", 64)},
		{Role: adapters.RoleWeightsShard, RelativePath: "model-00003-of-00004.gguf", AbsPath: "/models/test/model-00003-of-00004.gguf", Size: 1, SHA256: strings.Repeat("a", 64)},
	}
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	// The engine discovers siblings by convention from the first shard.
	if !hasFlagPair(cmd.Args, "--model", "/models/test/model-00001-of-00004.gguf") {
		t.Errorf("split set must pass the 00001-of-* first shard: %v", cmd.Args)
	}
}

func TestIKLlamaBuildCmdVision(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj-model-f16.gguf",
		AbsPath:      "/models/test/mmproj-model-f16.gguf",
		Size:         1,
		SHA256:       strings.Repeat("a", 64),
	})
	w.Options.Vision = true
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if !hasFlagPair(cmd.Args, "--mmproj", "/models/test/mmproj-model-f16.gguf") {
		t.Errorf("vision workload missing --mmproj: %v", cmd.Args)
	}

	// Vision without an mmproj member is rejected pre-spawn.
	noMM := testWorkload()
	noMM.Options.Vision = true
	if _, err := a.BuildCmd(noMM, "127.0.0.1", 8080); err == nil {
		t.Error("vision workload without mmproj member accepted")
	}
}

func TestIKLlamaBuildCmdEmbeddings(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Options.Embeddings = true
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	// The fork accepts --embeddings (and --embedding); it gates the
	// /v1/embeddings endpoint.
	if !hasFlag(cmd.Args, "--embeddings") {
		t.Errorf("embeddings workload missing --embeddings: %v", cmd.Args)
	}
}

func TestIKLlamaBuildCmdFlashAttention(t *testing.T) {
	a := NewAdapter(nil)
	tr := true
	fa := false

	on := testWorkload()
	on.Options.FlashAttention = &tr
	cmd, err := a.BuildCmd(on, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(true): %v", err)
	}
	// Fork syntax: "-fa, --flash-attn (auto|on|off|0|1)".
	if !hasFlagPair(cmd.Args, "--flash-attn", "on") {
		t.Errorf("flash attention on missing --flash-attn on: %v", cmd.Args)
	}

	off := testWorkload()
	off.Options.FlashAttention = &fa
	cmd, err = a.BuildCmd(off, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(false): %v", err)
	}
	if !hasFlagPair(cmd.Args, "--flash-attn", "off") {
		t.Errorf("flash attention off missing --flash-attn off: %v", cmd.Args)
	}

	nilFA := testWorkload() // nil = engine default: no flag at all.
	cmd, err = a.BuildCmd(nilFA, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(nil): %v", err)
	}
	if hasFlag(cmd.Args, "--flash-attn") {
		t.Errorf("nil flash attention must not emit --flash-attn: %v", cmd.Args)
	}
}

func TestIKLlamaBuildCmdKVCache(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Options.KVCacheTypeK = "q8_0"
	w.Options.KVCacheTypeV = "q4_0"
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if !hasFlagPair(cmd.Args, "--cache-type-k", "q8_0") {
		t.Errorf("missing --cache-type-k q8_0: %v", cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--cache-type-v", "q4_0") {
		t.Errorf("missing --cache-type-v q4_0: %v", cmd.Args)
	}
}

func TestIKLlamaBuildCmdGPULayers(t *testing.T) {
	a := NewAdapter(nil)
	none := 0
	all := -1
	eight := 8

	// FORK DIVERGENCE: the documented spelling is "--gpu-layers" (the
	// fork also accepts --n-gpu-layers, but the adapter emits the
	// fork-documented one) and the value is parsed with std::stoi — the
	// upstream "all" keyword is NOT accepted. The contract's -1 maps to
	// the fork's "-1" (its documented default meaning all layers).
	cases := []struct {
		layers *int
		want   string
	}{
		{&none, "0"},
		{&all, "-1"},
		{&eight, "8"},
	}
	gpuW := testWorkload()
	gpuW.Engine.Backend = "cuda"
	gpuW.Engine.Linkage = adapters.LinkageDriverDependent
	gpuW.Engine.Variant = "cuda12"
	for _, tc := range cases {
		w := gpuW
		w.Options.GPULayers = tc.layers
		cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
		if err != nil {
			t.Fatalf("BuildCmd(layers=%v): %v", *tc.layers, err)
		}
		if !hasFlagPair(cmd.Args, "--gpu-layers", tc.want) {
			t.Errorf("GPU engine layers=%v: argv missing --gpu-layers %s: %v", *tc.layers, tc.want, cmd.Args)
		}
		if hasFlagPair(cmd.Args, "--gpu-layers", "all") {
			t.Error("argv contains the upstream-only 'all' keyword, which the fork's std::stoi parser rejects")
		}
	}

	// nil = auto = engine default: no flag.
	w := gpuW
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(nil layers): %v", err)
	}
	if hasFlag(cmd.Args, "--gpu-layers") {
		t.Errorf("nil GPU layers must not emit --gpu-layers: %v", cmd.Args)
	}

	// CPU engine: nonzero offload is rejected pre-spawn (the fork's CPU
	// build ignores --gpu-layers with a warning); 0 and nil are fine.
	cpuRejected := testWorkload()
	cpuRejected.Options.GPULayers = &all
	if _, err := a.BuildCmd(cpuRejected, "127.0.0.1", 8080); err == nil {
		t.Error("CPU engine accepted --gpu-layers -1")
	}
	cpuRejected8 := testWorkload()
	cpuRejected8.Options.GPULayers = &eight
	if _, err := a.BuildCmd(cpuRejected8, "127.0.0.1", 8080); err == nil {
		t.Error("CPU engine accepted nonzero GPU layers")
	}
	cpuZero := testWorkload()
	cpuZero.Options.GPULayers = &none
	cmd, err = a.BuildCmd(cpuZero, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(cpu, 0): %v", err)
	}
	if !hasFlagPair(cmd.Args, "--gpu-layers", "0") {
		t.Errorf("CPU engine with explicit 0 missing --gpu-layers 0: %v", cmd.Args)
	}
}

func TestIKLlamaBuildCmdAllOptions(t *testing.T) {
	a := NewAdapter(nil)
	gpuW := testWorkload()
	gpuW.Engine.Backend = "cuda"
	gpuW.Engine.Linkage = adapters.LinkageDriverDependent
	all := -1
	tr := true
	w := gpuW
	w.Options = adapters.RuntimeOptions{
		ContextSize:    8192,
		Threads:        4,
		GPULayers:      &all,
		ParallelSlots:  2,
		BatchSize:      512,
		FlashAttention: &tr,
		KVCacheTypeK:   "q8_0",
		KVCacheTypeV:   "f16",
		Embeddings:     true,
		ExtraArgs:      []string{"--no-mmproj-offload", "--seed", "42"},
	}
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj.gguf",
		AbsPath:      "/models/test/mmproj.gguf",
		Size:         1,
		SHA256:       strings.Repeat("a", 64),
	})
	w.Options.Vision = true
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	wantPairs := [][2]string{
		{"--ctx-size", "8192"},
		{"--threads", "4"},
		{"--gpu-layers", "-1"},
		{"--parallel", "2"},
		{"--batch-size", "512"},
		{"--flash-attn", "on"},
		{"--cache-type-k", "q8_0"},
		{"--cache-type-v", "f16"},
		{"--mmproj", "/models/test/mmproj.gguf"},
		{"--webui", "none"},
	}
	for _, p := range wantPairs {
		if !hasFlagPair(cmd.Args, p[0], p[1]) {
			t.Errorf("argv missing %q %q: %v", p[0], p[1], cmd.Args)
		}
	}
	if !hasFlag(cmd.Args, "--embeddings") {
		t.Errorf("argv missing --embeddings: %v", cmd.Args)
	}
	// ExtraArgs are appended verbatim, last.
	tail := cmd.Args[len(cmd.Args)-3:]
	if strings.Join(tail, " ") != "--no-mmproj-offload --seed 42" {
		t.Errorf("extra args not appended verbatim at the end: %v", tail)
	}
}

func TestIKLlamaBuildCmdSanitizedEnv(t *testing.T) {
	// Poison the parent environment with loader overrides and secrets:
	// none of it may reach the child.
	t.Setenv("HOME", "/home/tester")
	t.Setenv("TMPDIR", "/tmp/tester")
	t.Setenv("LD_PRELOAD", "/evil/preload.so")
	t.Setenv("LD_LIBRARY_PATH", "/evil/libs")
	t.Setenv("HF_TOKEN", "hf_super_secret_token")
	t.Setenv("LLAMA_API_KEY", "bearer_secret")

	a := NewAdapter(nil)
	cmd, err := a.BuildCmd(testWorkload(), "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	envJoined := strings.Join(cmd.Env, "|")
	if !strings.Contains(envJoined, "HOME=/home/tester") {
		t.Errorf("Env missing HOME: %q", envJoined)
	}
	if !strings.Contains(envJoined, "TMPDIR=/tmp/tester") {
		t.Errorf("Env missing TMPDIR: %q", envJoined)
	}
	for _, e := range cmd.Env {
		if strings.HasPrefix(e, "LD_") {
			t.Errorf("Env leaks a loader override: %q", e)
		}
		if strings.Contains(e, "HF_TOKEN") || strings.Contains(e, "API_KEY") || strings.Contains(e, "TOKEN") {
			t.Errorf("Env leaks a secret: %q", e)
		}
		if strings.Contains(e, "super_secret") || strings.Contains(e, "bearer_secret") || strings.Contains(e, "/evil/") {
			t.Errorf("Env leaks a poisoned value: %q", e)
		}
	}
}

func TestIKLlamaBuildCmdAlias(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.PublicModelID = "qwen3:8b"
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if !hasFlagPair(cmd.Args, "--alias", "qwen3:8b") {
		t.Errorf("argv missing --alias <public id>: %v", cmd.Args)
	}

	// The fork treats --alias as a literal string (no comma splitting),
	// but a comma-bearing public ID is ambiguous for the router's 1:1
	// mapping and is rejected pre-spawn.
	comma := testWorkload()
	comma.PublicModelID = "a,b"
	if _, err := a.BuildCmd(comma, "127.0.0.1", 8080); err == nil {
		t.Error("public model id with a comma accepted")
	}
	// Control characters are rejected.
	ctrl := testWorkload()
	ctrl.PublicModelID = "bad\nid"
	if _, err := a.BuildCmd(ctrl, "127.0.0.1", 8080); err == nil {
		t.Error("public model id with a control character accepted")
	}
}

func TestIKLlamaBuildCmdInvalidRejectedPreSpawn(t *testing.T) {
	a := NewAdapter(nil)

	// Invalid host.
	for _, host := range []string{"", "127.0.0.1 ", "ho\tst", "host\x00", " local"} {
		if _, err := a.BuildCmd(testWorkload(), host, 8080); err == nil {
			t.Errorf("host %q accepted", host)
		}
	}
	// Invalid port.
	for _, port := range []int{-1, 0, 65536, 70000} {
		if _, err := a.BuildCmd(testWorkload(), "127.0.0.1", port); err == nil {
			t.Errorf("port %d accepted", port)
		}
	}
	// Invalid workload.
	bad := testWorkload()
	bad.ID = ""
	if _, err := a.BuildCmd(bad, "127.0.0.1", 8080); err == nil {
		t.Error("invalid workload accepted")
	}
	// Unsupported model format.
	unsupported := testWorkload()
	unsupported.ModelSet.Format = "safetensors"
	if _, err := a.BuildCmd(unsupported, "127.0.0.1", 8080); err == nil {
		t.Error("unsupported model format accepted")
	}
	// Extra args with NUL bytes are rejected by workload validation.
	nul := testWorkload()
	nul.Options.ExtraArgs = []string{"--bad\x00arg"}
	if _, err := a.BuildCmd(nul, "127.0.0.1", 8080); err == nil {
		t.Error("extra arg with a NUL byte accepted")
	}
}

func TestIKLlamaHealthCheckReady(t *testing.T) {
	// Real fork ready body: {"status":"ok","slots_idle":N,"slots_processing":N}.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok","slots_idle":1,"slots_processing":0}`))
	}))
	defer srv.Close()

	res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthReady {
		t.Errorf("State = %q, want ready (message %q)", res.State, res.Message)
	}
	if res.StatusCode != http.StatusOK {
		t.Errorf("StatusCode = %d, want 200", res.StatusCode)
	}
}

func TestIKLlamaHealthCheckReadyEmptyBody(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthReady {
		t.Errorf("State = %q, want ready for an empty 200 body", res.State)
	}
}

func TestIKLlamaHealthCheckNoSlotAvailableIsReady(t *testing.T) {
	// FORK DIVERGENCE: ik_llama.cpp answers {"status":"no slot
	// available"} with HTTP 200 when every request slot is busy (503
	// only with the fail_on_no_slot query param, which the adapter never
	// sends). The engine is UP and serving: this must map to ready, not
	// failed (killing a healthy busy engine would be wrong).
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"no slot available","slots_idle":0,"slots_processing":1}`))
	}))
	defer srv.Close()

	res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthReady {
		t.Errorf("State = %q, want ready for 'no slot available' (message %q)", res.State, res.Message)
	}
	if res.StatusCode != http.StatusOK {
		t.Errorf("StatusCode = %d, want 200", res.StatusCode)
	}
	if !strings.Contains(res.Message, "busy") {
		t.Errorf("Message = %q, want an explanation that all slots are busy", res.Message)
	}
}

func TestIKLlamaHealthCheckMalformed200(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("this is not json"))
	}))
	defer srv.Close()

	res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %q, want failed for a malformed 200 body", res.State)
	}
	if res.StatusCode != http.StatusOK {
		t.Errorf("StatusCode = %d, want 200", res.StatusCode)
	}
}

func TestIKLlamaHealthCheckLoading503(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		// Real fork loading envelope:
		// {"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}
		{"error envelope", `{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}`},
		{"status loading", `{"status":"loading model"}`},
		{"empty body", ``},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(http.StatusServiceUnavailable)
				if tc.body != "" {
					_, _ = w.Write([]byte(tc.body))
				}
			}))
			defer srv.Close()

			res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
			if res.State != adapters.HealthLoading {
				t.Errorf("State = %q, want loading (message %q)", res.State, res.Message)
			}
			if res.StatusCode != http.StatusServiceUnavailable {
				t.Errorf("StatusCode = %d, want 503", res.StatusCode)
			}
		})
	}
}

func TestIKLlamaHealthCheckTerminalFailure(t *testing.T) {
	for _, code := range []int{http.StatusInternalServerError, http.StatusNotFound, http.StatusBadRequest} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(code)
			_, _ = w.Write([]byte(`{"error":"boom"}`))
		}))
		res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
		srv.Close()
		if res.State != adapters.HealthFailed {
			t.Errorf("status %d: State = %q, want failed", code, res.State)
		}
		if res.StatusCode != code {
			t.Errorf("status %d: StatusCode = %d", code, res.StatusCode)
		}
	}
}

func TestIKLlamaHealthCheckNoRedirect(t *testing.T) {
	targetHit := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/elsewhere" {
			targetHit = true
			w.WriteHeader(http.StatusOK)
			return
		}
		http.Redirect(w, r, "/elsewhere", http.StatusFound)
	}))
	defer srv.Close()

	res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %q, want failed for an un-followed redirect", res.State)
	}
	if res.StatusCode != http.StatusFound {
		t.Errorf("StatusCode = %d, want the raw 302 (redirect must not be followed)", res.StatusCode)
	}
	if targetHit {
		t.Error("redirect target was contacted; redirects must never be followed")
	}
}

func TestIKLlamaHealthCheckConnectionRefusedIsLoading(t *testing.T) {
	// Port 1 on loopback: nothing listens, the dial is refused — the
	// engine has not bound its socket yet, so this is "loading".
	res := NewAdapter(nil).HealthCheck(context.Background(), "http://127.0.0.1:1")
	if res.State != adapters.HealthLoading {
		t.Errorf("State = %q, want loading for a connection refusal (message %q)", res.State, res.Message)
	}
	if res.StatusCode != 0 {
		t.Errorf("StatusCode = %d, want 0 (no response)", res.StatusCode)
	}
	if res.Err == nil {
		t.Error("connection refusal returned no transport error")
	}
}

func TestIKLlamaHealthCheckCanceledContext(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res := NewAdapter(nil).HealthCheck(ctx, srv.URL)
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %q, want failed for a canceled context", res.State)
	}
	if res.Err == nil {
		t.Error("canceled context returned no error")
	}
}

func TestIKLlamaHealthCheckInvalidEndpoint(t *testing.T) {
	res := NewAdapter(nil).HealthCheck(context.Background(), "not a url at all")
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %q, want failed for a malformed endpoint", res.State)
	}
	if res.Err == nil {
		t.Error("malformed endpoint returned no error")
	}
}

func TestIKLlamaHealthCheckBoundedBody(t *testing.T) {
	// A hostile or broken endpoint streaming an unbounded body must not
	// hang or blow up the probe: the read is bounded to 64 KiB and the
	// truncated JSON is malformed → failed.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		chunk := strings.Repeat("x", 1024)
		for i := 0; i < 256; i++ { // 256 KiB total.
			if _, err := w.Write([]byte(chunk)); err != nil {
				return
			}
		}
	}))
	defer srv.Close()

	res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %q, want failed for a truncated malformed body", res.State)
	}
}

func TestIKLlamaParseError(t *testing.T) {
	a := NewAdapter(nil)
	tests := []struct {
		stderr    string
		wantClass adapters.ErrorClass
		wantRetry bool
	}{
		// Real fork bind failure (server.cpp): "couldn't bind to server
		// socket: hostname=127.0.0.1 port=9931" — NOTE the different
		// spelling vs upstream b13449.
		{"\ncouldn't bind to server socket: hostname=127.0.0.1 port=9931\n", adapters.ErrClassAddressInUse, true},
		{"listen tcp 127.0.0.1:9931: bind: address already in use", adapters.ErrClassAddressInUse, true},
		// Real fork memory failures (ggml.c): "failed to allocate ...".
		{"CUDA error: out of memory", adapters.ErrClassInsufficientMemory, false},
		{"ggml_sched_compute_forward: failed to allocate 2048.00 MB", adapters.ErrClassInsufficientMemory, false},
		{"cannot allocate memory for KV cache", adapters.ErrClassInsufficientMemory, false},
		// Real fork device failures.
		{"no CUDA-capable device is detected", adapters.ErrClassUnsupportedDevice, false},
		{"vulkan loader not found", adapters.ErrClassUnsupportedDevice, false},
		// Real fork weight failures (src/llama.cpp): "unknown model
		// architecture: '<arch>'"; (ggml.c): "invalid magic characters
		// 'xxxx'" — no ", expected 'GGUF'" suffix like upstream.
		{"unknown model architecture: 'gpt5'", adapters.ErrClassIncompatibleWeights, false},
		{"gguf_init_from_file: invalid magic characters 'garb'", adapters.ErrClassIncompatibleWeights, false},
		{"load_model: error loading model: failed to load tensor 'blk.0'", adapters.ErrClassIncompatibleWeights, false},
		// Real fork missing-file failure (ggml.c): "failed to open
		// '<path>': 'No such file or directory'" — NOTE the different
		// spelling vs upstream b13449 ("failed to open GGUF file ...").
		{"gguf_init_from_file: failed to open '/models/test/model.gguf': 'No such file or directory'", adapters.ErrClassModelNotFound, false},
		{"model not found in any configured directory", adapters.ErrClassModelNotFound, false},
		// Real fork argument failures (common.cpp): "error: unknown
		// argument: --no-webui" (the fork rejects upstream-only flags).
		{"error: unknown argument: --no-webui", adapters.ErrClassInvalidArgs, false},
		{"unknown argument: --wat", adapters.ErrClassInvalidArgs, false},
		{"invalid argument for --ctx-size", adapters.ErrClassInvalidArgs, false},
		// Unknown.
		{"segmentation fault at 0xdeadbeef", adapters.ErrClassUnknown, false},
		{"", adapters.ErrClassUnknown, false},
	}
	for _, tc := range tests {
		got := a.ParseError(tc.stderr)
		if got.Class != tc.wantClass {
			t.Errorf("ParseError(%q).Class = %q, want %q", tc.stderr, got.Class, tc.wantClass)
		}
		if got.Retryable != tc.wantRetry {
			t.Errorf("ParseError(%q).Retryable = %v, want %v", tc.stderr, got.Retryable, tc.wantRetry)
		}
		if got.StderrTail != tc.stderr {
			t.Errorf("ParseError(%q).StderrTail = %q, want the input preserved", tc.stderr, got.StderrTail)
		}
		if got.Summary == "" {
			t.Errorf("ParseError(%q) has no summary", tc.stderr)
		}
	}
}

func TestIKLlamaTranslateModelID(t *testing.T) {
	a := NewAdapter(nil)

	// With a public ID, BuildCmd passes --alias <id>, so the engine
	// serves exactly that name (its /v1/models lists data[].id = the
	// alias).
	w := testWorkload()
	w.PublicModelID = "qwen3:8b"
	if got := a.TranslateModelID("qwen3:8b", w); got != "qwen3:8b" {
		t.Errorf("TranslateModelID = %q, want the public ID (the --alias)", got)
	}

	// Without a public ID the engine names the model after the primary
	// weights file (the fork defaults the alias to "unknown" internally,
	// but the file name is the stable identity the router can rely on).
	noPublic := testWorkload()
	if got := a.TranslateModelID("ignored", noPublic); got != "model.gguf" {
		t.Errorf("TranslateModelID = %q, want the primary weights file name", got)
	}

	// Fallback when no weights resolve at all.
	noWeights := testWorkload()
	noWeights.Members = nil
	if got := a.TranslateModelID("fallback:id", noWeights); got != "fallback:id" {
		t.Errorf("TranslateModelID fallback = %q, want the public ID", got)
	}
}

// hasFlag reports whether args contains flag.
func hasFlag(args []string, flag string) bool {
	for _, a := range args {
		if a == flag {
			return true
		}
	}
	return false
}

// hasFlagPair reports whether args contains flag immediately followed by
// value.
func hasFlagPair(args []string, flag, value string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}