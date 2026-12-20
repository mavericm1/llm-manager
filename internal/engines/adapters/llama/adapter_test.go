package llama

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
// tests.
func testWorkload() adapters.Workload {
	return adapters.Workload{
		ID: "llama-workload",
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
			ExecutablePath:   "/engines/llama.cpp/b13449-r1/llama-server",
			Name:             "llama.cpp",
			Variant:          "cpu-avx2",
			Version:          "b13449-r1",
			Adapter:          AdapterName,
			AdapterVersion:   AdapterVersion,
			Backend:          "cpu",
			Linkage:          adapters.LinkageFullyStatic,
			Origin:           adapters.OriginRegistry,
		},
	}
}

// gpuEngineWorkload returns a valid CUDA workload.
func gpuEngineWorkload() adapters.Workload {
	w := testWorkload()
	w.Engine.Backend = "cuda"
	w.Engine.Variant = "cuda12"
	w.Engine.Linkage = adapters.LinkageDriverDependent
	return w
}

func TestLlamaAdapterImplementsContract(t *testing.T) {
	var a adapters.Adapter = NewAdapter(nil)
	if a.Name() != AdapterName || AdapterName != "llama-server" {
		t.Errorf("Name = %q, want %q", a.Name(), "llama-server")
	}
	if a.Version() != AdapterVersion || AdapterVersion != 1 {
		t.Errorf("Version = %d, want %d", a.Version(), 1)
	}
}

func TestLlamaAdapterRegister(t *testing.T) {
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
}

func TestLlamaCapabilities(t *testing.T) {
	a := NewAdapter(nil)

	// CPU engine: architectures nil (unknown) passes through untouched.
	caps := a.Capabilities(adapters.EngineRef{Backend: "cpu", SupportedArchitectures: nil})
	if len(caps.Formats) != 1 || caps.Formats[0] != "gguf" {
		t.Errorf("Formats = %v, want [gguf]", caps.Formats)
	}
	if caps.Architectures != nil {
		t.Errorf("Architectures = %v, want nil (unknown) preserved from the engine ref", caps.Architectures)
	}
	// llama-server advertises exactly its text-generation endpoint set —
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
		t.Error("llama-server must report SupportsImageGeneration false")
	}
	if !caps.SupportsVision || !caps.SupportsEmbeddings || !caps.SupportsFlashAttention ||
		!caps.SupportsKVCacheQuant || !caps.SupportsStreaming {
		t.Errorf("llama-server must support vision, embeddings, flash attention, KV-cache quant and streaming: %+v", caps)
	}
	if caps.SupportsGPULayers {
		t.Error("a CPU-only build must report SupportsGPULayers false")
	}
	if len(caps.Backends) != 1 || caps.Backends[0] != "cpu" {
		t.Errorf("Backends = %v, want [cpu]", caps.Backends)
	}

	// CUDA engine: GPU offload supported, explicit architectures pass
	// through.
	cudaCaps := a.Capabilities(adapters.EngineRef{Backend: "cuda", SupportedArchitectures: []string{"llama", "qwen3"}})
	if !cudaCaps.SupportsGPULayers {
		t.Error("a CUDA build must report SupportsGPULayers true")
	}
	if cudaCaps.Architectures == nil || len(cudaCaps.Architectures) != 2 {
		t.Errorf("Architectures = %v, want the engine's explicit list", cudaCaps.Architectures)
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

func TestLlamaCapabilitiesValidateWorkloadArchDistinction(t *testing.T) {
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

func TestLlamaBuildCmdMinimalCPU(t *testing.T) {
	a := NewAdapter(nil)
	cmd, err := a.BuildCmd(testWorkload(), "127.0.0.1", 34567)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if cmd.Executable != "/engines/llama.cpp/b13449-r1/llama-server" {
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
	if !hasFlag(cmd.Args, "--no-webui") {
		t.Errorf("argv missing --no-webui (headless inference server): %v", cmd.Args)
	}
	// Unset options must not appear at all.
	for _, flag := range []string{"--ctx-size", "--threads", "--n-gpu-layers", "--parallel",
		"--batch-size", "--flash-attn", "--cache-type-k", "--cache-type-v", "--embeddings", "--mmproj", "--alias"} {
		if hasFlag(cmd.Args, flag) {
			t.Errorf("argv contains unset option %q: %v", flag, cmd.Args)
		}
	}
}

func TestLlamaBuildCmdSplitGGUF(t *testing.T) {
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

func TestLlamaBuildCmdVision(t *testing.T) {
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

	// A persisted profile repeating the auto-added --mmproj in ExtraArgs
	// must not pass the flag twice (llama-server warns that only the
	// last value is used); a DIFFERING --mmproj override passes through.
	dup := testWorkload()
	dup.Members = append(dup.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj-model-f16.gguf",
		AbsPath:      "/models/test/mmproj-model-f16.gguf",
		Size:         1,
		SHA256:       strings.Repeat("a", 64),
	})
	dup.Options.Vision = true
	dup.Options.ExtraArgs = []string{
		"--spec-type", "draft-mtp",
		"--mmproj", "/models/test/mmproj-model-f16.gguf",
		"--mmproj=/models/test/other.gguf",
	}
	cmd, err = a.BuildCmd(dup, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd (duplicate mmproj): %v", err)
	}
	count := 0
	for _, arg := range cmd.Args {
		if arg == "/models/test/mmproj-model-f16.gguf" {
			count++
		}
	}
	if count != 1 {
		t.Errorf("--mmproj value appears %d times, want exactly 1: %v", count, cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--mmproj", "/models/test/mmproj-model-f16.gguf") {
		t.Errorf("auto --mmproj dropped by dedupe: %v", cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--spec-type", "draft-mtp") {
		t.Errorf("unrelated extra args mangled by dedupe: %v", cmd.Args)
	}
	foundOther := false
	for _, arg := range cmd.Args {
		if arg == "--mmproj=/models/test/other.gguf" {
			foundOther = true
		}
	}
	if !foundOther {
		t.Errorf("differing --mmproj override was dropped: %v", cmd.Args)
	}
}

// TestLlamaBuildCmdMuseGlimmer verifies the Muse Glimmer 1.5 workload: the
// mmproj vision member, flash attention on, q4_1 KV-cache quants and the
// DFlash-2 speculative-decoding ExtraArgs are passed through verbatim.
func TestLlamaBuildCmdMuseGlimmer(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.ModelSet.Metadata.Architecture = "muse-glimmer"
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
		AbsPath:      "/models/test/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
		Size:         1,
		SHA256:       strings.Repeat("a", 64),
	})
	tr := true
	w.Options.Vision = true
	w.Options.FlashAttention = &tr
	w.Options.KVCacheTypeK = "q4_1"
	w.Options.KVCacheTypeV = "q4_1"
	w.Options.ExtraArgs = []string{
		"--image-max-tokens", "4096",
		"--model-draft", "/models/test/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
		"--spec-type", "draft-dflash",
		"--spec-draft-n-max", "15",
		"-ngld", "999",
	}
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if !hasFlagPair(cmd.Args, "--mmproj", "/models/test/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf") {
		t.Errorf("Muse Glimmer workload missing --mmproj: %v", cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--flash-attn", "on") {
		t.Errorf("missing --flash-attn on: %v", cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--cache-type-k", "q4_1") {
		t.Errorf("missing --cache-type-k q4_1: %v", cmd.Args)
	}
	if !hasFlagPair(cmd.Args, "--cache-type-v", "q4_1") {
		t.Errorf("missing --cache-type-v q4_1: %v", cmd.Args)
	}
	// ExtraArgs are appended verbatim, in order.
	joined := strings.Join(cmd.Args, " ")
	for _, want := range []string{
		"--image-max-tokens 4096",
		"--model-draft /models/test/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
		"--spec-type draft-dflash",
		"--spec-draft-n-max 15",
		"-ngld 999",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("args missing %q: %v", want, cmd.Args)
		}
	}
}

func TestLlamaBuildCmdEmbeddings(t *testing.T) {
	a := NewAdapter(nil)
	w := testWorkload()
	w.Options.Embeddings = true
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if !hasFlag(cmd.Args, "--embeddings") {
		t.Errorf("embeddings workload missing --embeddings: %v", cmd.Args)
	}
}

func TestLlamaBuildCmdFlashAttention(t *testing.T) {
	a := NewAdapter(nil)
	tr := true
	fa := false

	on := testWorkload()
	on.Options.FlashAttention = &tr
	cmd, err := a.BuildCmd(on, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(true): %v", err)
	}
	if !hasFlagPair(cmd.Args, "--flash-attn", "on") {
		t.Errorf("flash attention on missing --flash-attn on (b13449 syntax): %v", cmd.Args)
	}

	off := testWorkload()
	off.Options.FlashAttention = &fa
	cmd, err = a.BuildCmd(off, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(false): %v", err)
	}
	if !hasFlagPair(cmd.Args, "--flash-attn", "off") {
		t.Errorf("flash attention off missing --flash-attn off (b13449 syntax): %v", cmd.Args)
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

func TestLlamaBuildCmdKVCache(t *testing.T) {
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

func TestLlamaBuildCmdGPULayers(t *testing.T) {
	a := NewAdapter(nil)
	none := 0
	all := -1
	eight := 8

	// CUDA engine: explicit values pass through; -1 maps to "all".
	cases := []struct {
		layers *int
		want   string
	}{
		{&none, "0"},
		{&all, "all"},
		{&eight, "8"},
	}
	for _, tc := range cases {
		w := gpuEngineWorkload()
		w.Options.GPULayers = tc.layers
		cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
		if err != nil {
			t.Fatalf("BuildCmd(layers=%v): %v", *tc.layers, err)
		}
		if !hasFlagPair(cmd.Args, "--n-gpu-layers", tc.want) {
			t.Errorf("GPU engine layers=%v: argv missing --n-gpu-layers %s: %v", *tc.layers, tc.want, cmd.Args)
		}
	}

	// nil = auto = engine default: no flag.
	w := gpuEngineWorkload()
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8080)
	if err != nil {
		t.Fatalf("BuildCmd(nil layers): %v", err)
	}
	if hasFlag(cmd.Args, "--n-gpu-layers") {
		t.Errorf("nil GPU layers must not emit --n-gpu-layers: %v", cmd.Args)
	}

	// CPU engine: nonzero offload is rejected pre-spawn; 0 and nil are
	// fine.
	cpuRejected := testWorkload()
	cpuRejected.Options.GPULayers = &all
	if _, err := a.BuildCmd(cpuRejected, "127.0.0.1", 8080); err == nil {
		t.Error("CPU engine accepted --n-gpu-layers all")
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
	if !hasFlagPair(cmd.Args, "--n-gpu-layers", "0") {
		t.Errorf("CPU engine with explicit 0 missing --n-gpu-layers 0: %v", cmd.Args)
	}
}

func TestLlamaBuildCmdAllOptions(t *testing.T) {
	a := NewAdapter(nil)
	w := gpuEngineWorkload()
	all := -1
	tr := true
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
		{"--n-gpu-layers", "all"},
		{"--parallel", "2"},
		{"--batch-size", "512"},
		{"--flash-attn", "on"},
		{"--cache-type-k", "q8_0"},
		{"--cache-type-v", "f16"},
		{"--mmproj", "/models/test/mmproj.gguf"},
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

func TestLlamaBuildCmdSanitizedEnv(t *testing.T) {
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

func TestLlamaBuildCmdAlias(t *testing.T) {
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

	// A comma in the public ID would silently register extra aliases:
	// rejected pre-spawn.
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

func TestLlamaBuildCmdInvalidRejectedPreSpawn(t *testing.T) {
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

func TestLlamaHealthCheckReady(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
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

func TestLlamaHealthCheckReadyEmptyBody(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	res := NewAdapter(nil).HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthReady {
		t.Errorf("State = %q, want ready for an empty 200 body", res.State)
	}
}

func TestLlamaHealthCheckMalformed200(t *testing.T) {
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

func TestLlamaHealthCheckLoading503(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{"error envelope", `{"error":{"code":503,"message":"Loading model"}}`},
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

func TestLlamaHealthCheckTerminalFailure(t *testing.T) {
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

func TestLlamaHealthCheckNoRedirect(t *testing.T) {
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

func TestLlamaHealthCheckConnectionRefusedIsLoading(t *testing.T) {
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

func TestLlamaHealthCheckCanceledContext(t *testing.T) {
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

func TestLlamaHealthCheckInvalidEndpoint(t *testing.T) {
	res := NewAdapter(nil).HealthCheck(context.Background(), "not a url at all")
	if res.State != adapters.HealthFailed {
		t.Errorf("State = %q, want failed for a malformed endpoint", res.State)
	}
	if res.Err == nil {
		t.Error("malformed endpoint returned no error")
	}
}

func TestLlamaHealthCheckBoundedBody(t *testing.T) {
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

func TestLlamaParseError(t *testing.T) {
	a := NewAdapter(nil)
	tests := []struct {
		stderr    string
		wantClass adapters.ErrorClass
		wantRetry bool
	}{
		// Real b13449 bind failure: "E srv start: couldn't bind HTTP
		// server socket, hostname: 127.0.0.1, port: 9931".
		{"0.00.002.835 E srv         start: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 9931", adapters.ErrClassAddressInUse, true},
		{"listen tcp 127.0.0.1:9931: bind: address already in use", adapters.ErrClassAddressInUse, true},
		// Real b13449 memory failures.
		{"CUDA error: out of memory", adapters.ErrClassInsufficientMemory, false},
		{"failed to allocate 2.00 GiB for compute buffer", adapters.ErrClassInsufficientMemory, false},
		{"cannot allocate memory for KV cache", adapters.ErrClassInsufficientMemory, false},
		// Real b13449 device failures.
		{"no CUDA-capable device is detected", adapters.ErrClassUnsupportedDevice, false},
		{"vulkan loader not found", adapters.ErrClassUnsupportedDevice, false},
		// Real b13449 weight failures: "unknown model architecture:
		// '<arch>'" and "invalid magic characters: 'xxxx', expected
		// 'GGUF'".
		{"unknown model architecture: 'gpt5'", adapters.ErrClassIncompatibleWeights, false},
		{"E gguf_init_from_reader: invalid magic characters: 'garb', expected 'GGUF'", adapters.ErrClassIncompatibleWeights, false},
		{"E llama_model_load: error loading model: failed to load model from /models/test/model.gguf", adapters.ErrClassIncompatibleWeights, false},
		// llama.cpp b13494 (Muse Glimmer 1.5): an older engine build
		// rejects the muse-glimmer-1.5 vision projector.
		{"E mtmd: unknown projector type: muse-glimmer-1.5", adapters.ErrClassIncompatibleWeights, false},
		{"E mtmd init: failed to load clip model from /models/test/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", adapters.ErrClassIncompatibleWeights, false},
		// Real b13449 missing-file failure: "failed to open GGUF file
		// '<path>' (No such file or directory)".
		{"E gguf_init_from_file: failed to open GGUF file '/models/test/model.gguf' (No such file or directory)", adapters.ErrClassModelNotFound, false},
		{"model not found in any configured directory", adapters.ErrClassModelNotFound, false},
		// Real b13449 argument failures: "error: invalid value for
		// n_parallel".
		{"error: invalid value for n_parallel", adapters.ErrClassInvalidArgs, false},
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

func TestLlamaTranslateModelID(t *testing.T) {
	a := NewAdapter(nil)

	// With a public ID, BuildCmd passes --alias <id>, so the engine
	// serves exactly that name.
	w := testWorkload()
	w.PublicModelID = "qwen3:8b"
	if got := a.TranslateModelID("qwen3:8b", w); got != "qwen3:8b" {
		t.Errorf("TranslateModelID = %q, want the public ID (the --alias)", got)
	}

	// Without a public ID the engine names the model after the primary
	// weights file.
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