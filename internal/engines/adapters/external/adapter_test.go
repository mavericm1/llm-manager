package external

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

func intPtr(v int) *int    { return &v }
func boolPtr(v bool) *bool { return &v }

func baseGGUFConfig() config.ExternalEngineConfig {
	return config.ExternalEngineConfig{
		Executable: "/opt/external/bin/llama-server",
		Formats:    []string{"gguf"},
		Backend:    "cuda",
		Args: []string{
			"--model", "${MODEL_PATH}",
			"--host", "${HOST}",
			"--port", "${PORT}",
			"--alias", "${MODEL_ID}",
		},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "context_size", Args: []string{"--ctx-size", "${CONTEXT_SIZE}"}},
			{When: "gpu_layers", Args: []string{"--n-gpu-layers", "${GPU_LAYERS}"}},
			{When: "threads", Args: []string{"--threads", "${THREADS}"}},
			{When: "batch_size", Args: []string{"--batch-size", "${BATCH_SIZE}"}},
			{When: "parallel_slots", Args: []string{"--parallel", "${PARALLEL_SLOTS}"}},
			{When: "mmproj", Args: []string{"--mmproj", "${MMPROJ_PATH}"}},
			{When: "flash_attention", Args: []string{"--flash-attn"}},
			{When: "main_gpu", Args: []string{"--main-gpu", "${MAIN_GPU}"}},
			{When: "tensor_split", Args: []string{"--tensor-split", "${TENSOR_SPLIT}"}},
			{When: "draft_model_path", Args: []string{"--model-draft", "${DRAFT_MODEL_PATH}"}},
		},
		Health: config.ExternalHealthConfig{
			Path:           "/health",
			ReadyStatus:    []int{200},
			LoadingStatus:  []int{503},
			StartupTimeout: "60s",
		},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Completions:     true,
			Vision:          true,
		},
	}
}

func makeExternalWorkload(name string, cfg config.ExternalEngineConfig, execSHA, resolvedExec string) adapters.Workload {
	if execSHA == "" {
		execSHA = strings.Repeat("e", 64)
	}
	if resolvedExec == "" {
		resolvedExec = cfg.Executable
	}
	digest := config.CanonicalIdentityDigest(name, cfg, execSHA, resolvedExec)
	return adapters.Workload{
		ID:            "wl-" + name,
		PublicModelID: "qwen3:8b",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("1", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/models/qwen3",
			Metadata:  store.GGUFMetadata{Architecture: "qwen3"},
		},
		Members: []adapters.ResolvedMember{
			{
				Role:         adapters.RoleWeights,
				RelativePath: "qwen3-8b-q4_k_m.gguf",
				AbsPath:      "/models/qwen3/qwen3-8b-q4_k_m.gguf",
				Size:         4096,
				SHA256:       strings.Repeat("a", 64),
			},
		},
		Engine: adapters.EngineRef{
			Digest:           digest,
			ExecutableSHA256: execSHA,
			ExecutablePath:   cfg.Executable,
			Name:             AdapterName(name),
			Variant:          "external",
			Version:          "external",
			Adapter:          AdapterName(name),
			AdapterVersion:   AdapterVersion,
			Backend:          cfg.Backend,
			Linkage:          adapters.LinkageExternal,
			Origin:           adapters.OriginExternal,
		},
	}
}

func makeSafetensorsWorkload(name string, cfg config.ExternalEngineConfig, baseDir string) adapters.Workload {
	w := makeExternalWorkload(name, cfg, "", "")
	w.ModelSet.Format = "safetensors"
	w.ModelSet.BaseDir = baseDir
	w.Members = []adapters.ResolvedMember{
		{
			Role:         adapters.RoleWeightsShard,
			RelativePath: "model-00001-of-00002.safetensors",
			AbsPath:      filepath.Join(baseDir, "model-00001-of-00002.safetensors"),
			Size:         4096,
			SHA256:       strings.Repeat("b", 64),
		},
		{
			Role:         adapters.RoleConfig,
			RelativePath: "config.json",
			AbsPath:      filepath.Join(baseDir, "config.json"),
			Size:         512,
			SHA256:       strings.Repeat("c", 64),
		},
		{
			Role:         adapters.RoleTokenizer,
			RelativePath: "tokenizer.json",
			AbsPath:      filepath.Join(baseDir, "tokenizer.json"),
			Size:         512,
			SHA256:       strings.Repeat("d", 64),
		},
	}
	return w
}

func TestArgumentExpansionSpacesUnicodeAndShellMetachars(t *testing.T) {
	cfg := baseGGUFConfig()
	cfg.Args = append(cfg.Args, "--note", "; | & $(whoami) `id` $HOME")
	a, err := NewAdapter("custom-llama", cfg, nil)
	if err != nil {
		t.Fatalf("NewAdapter: %v", err)
	}

	specialModel := "/models/My Models/日本語モデル (v2); $(whoami) `id` | &/qwen 3.gguf"
	w := makeExternalWorkload("custom-llama", cfg, "", "")
	w.ModelSet.BaseDir = filepath.Dir(specialModel)
	w.Members[0].RelativePath = "qwen 3.gguf"
	w.Members[0].AbsPath = specialModel

	spec, err := a.BuildCmd(w, "127.0.0.1", 18080)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}

	wantPrefix := []string{
		"--model", specialModel,
		"--host", "127.0.0.1",
		"--port", "18080",
		"--alias", "qwen3:8b",
		"--note", "; | & $(whoami) `id` $HOME",
	}
	if !slices.Equal(spec.Args, wantPrefix) {
		t.Fatalf("Args mismatch:\ngot:  %#v\nwant: %#v", spec.Args, wantPrefix)
	}
}

func TestArgumentExpansionNoRecursiveSubstitution(t *testing.T) {
	cfg := baseGGUFConfig()
	a, err := NewAdapter("no-recurse", cfg, nil)
	if err != nil {
		t.Fatalf("NewAdapter: %v", err)
	}

	literalPlaceholderPath := "/models/literal-${PORT}-and-${HOST}/model-${MODEL_ID}.gguf"
	w := makeExternalWorkload("no-recurse", cfg, "", "")
	w.ModelSet.BaseDir = filepath.Dir(literalPlaceholderPath)
	w.Members[0].RelativePath = "model-${MODEL_ID}.gguf"
	w.Members[0].AbsPath = literalPlaceholderPath
	w.PublicModelID = "model-${PORT}-${HOST}"

	spec, err := a.BuildCmd(w, "127.0.0.1", 19191)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}

	modelIdx := slices.Index(spec.Args, "--model")
	if modelIdx < 0 || spec.Args[modelIdx+1] != literalPlaceholderPath {
		t.Fatalf("model path was recursively expanded or altered: got %q, want %q", spec.Args[modelIdx+1], literalPlaceholderPath)
	}
	aliasIdx := slices.Index(spec.Args, "--alias")
	if aliasIdx < 0 || spec.Args[aliasIdx+1] != "model-${PORT}-${HOST}" {
		t.Fatalf("model ID was recursively expanded: got %q, want %q", spec.Args[aliasIdx+1], "model-${PORT}-${HOST}")
	}
}

func TestArgumentExpansionOptionalGroupsAndMissingRequiredPlaceholders(t *testing.T) {
	cfg := baseGGUFConfig()
	a, err := NewAdapter("opt-test", cfg, nil)
	if err != nil {
		t.Fatalf("NewAdapter: %v", err)
	}

	// Unset optional fields -> all optional_args groups omitted.
	w := makeExternalWorkload("opt-test", cfg, "", "")
	spec, err := a.BuildCmd(w, "127.0.0.1", 18081)
	if err != nil {
		t.Fatalf("BuildCmd unset optionals: %v", err)
	}
	for _, flag := range []string{"--ctx-size", "--n-gpu-layers", "--threads", "--batch-size", "--parallel", "--mmproj", "--flash-attn", "--main-gpu", "--tensor-split", "--model-draft"} {
		if slices.Contains(spec.Args, flag) {
			t.Errorf("unset optional flag %q unexpectedly included in %v", flag, spec.Args)
		}
	}

	// Set optional fields -> groups included in declared order.
	w.Options = adapters.RuntimeOptions{
		ContextSize:    16384,
		GPULayers:      intPtr(32),
		Threads:        6,
		BatchSize:      1024,
		ParallelSlots:  4,
		FlashAttention: boolPtr(true),
		Vision:         true,
		ExtraArgs: []string{
			PlacementArgMainGPU, "1",
			PlacementArgTensorSplit, "0.6,0.4",
			"--spec-type", "draft-simple",
			"--spec-draft-model", "/models/draft.gguf",
		},
	}
	w.Members = append(w.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj-f16.gguf",
		AbsPath:      "/models/qwen3/mmproj-f16.gguf",
		Size:         2048,
		SHA256:       strings.Repeat("f", 64),
	})

	spec, err = a.BuildCmd(w, "127.0.0.1", 18081)
	if err != nil {
		t.Fatalf("BuildCmd with optionals: %v", err)
	}
	wantPairs := [][2]string{
		{"--ctx-size", "16384"},
		{"--n-gpu-layers", "32"},
		{"--threads", "6"},
		{"--batch-size", "1024"},
		{"--parallel", "4"},
		{"--mmproj", "/models/qwen3/mmproj-f16.gguf"},
		{"--main-gpu", "1"},
		{"--tensor-split", "0.6,0.4"},
		{"--model-draft", "/models/draft.gguf"},
	}
	for _, pair := range wantPairs {
		idx := slices.Index(spec.Args, pair[0])
		if idx < 0 || idx+1 >= len(spec.Args) || spec.Args[idx+1] != pair[1] {
			t.Errorf("missing expected optional arg %q %q in %v", pair[0], pair[1], spec.Args)
		}
	}
	if !slices.Contains(spec.Args, "--flash-attn") {
		t.Errorf("missing --flash-attn in %v", spec.Args)
	}
	// Internal placement directives must never leak verbatim.
	if slices.Contains(spec.Args, PlacementArgMainGPU) || slices.Contains(spec.Args, PlacementArgTensorSplit) {
		t.Errorf("internal placement directive leaked into argv: %v", spec.Args)
	}

	// Required placeholder in Args with no value must fail loudly.
	reqCfg := baseGGUFConfig()
	reqCfg.Args = append(reqCfg.Args, "--ctx-size", "${CONTEXT_SIZE}")
	reqAdapter, err := NewAdapter("req-ctx", reqCfg, nil)
	if err != nil {
		t.Fatalf("NewAdapter req-ctx: %v", err)
	}
	wNoCtx := makeExternalWorkload("req-ctx", reqCfg, "", "")
	if _, err := reqAdapter.BuildCmd(wNoCtx, "127.0.0.1", 18081); err == nil {
		t.Error("BuildCmd succeeded despite unset required ${CONTEXT_SIZE} in args")
	}
}

func TestArgumentExpansionUnknownAndMalformedTemplatesRejected(t *testing.T) {
	badArgs := [][]string{
		{"--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}", "--x", "${NO_SUCH_VAR}"},
		{"--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}", "--x", "${UNCLOSED"},
		{"--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}", "--x", "${}"},
	}
	for i, args := range badArgs {
		cfg := baseGGUFConfig()
		cfg.Args = args
		if _, err := NewAdapter("bad-tmpl", cfg, nil); err == nil {
			t.Errorf("NewAdapter accepted bad template case %d: %v", i, args)
		}
	}
	if _, err := expandTemplate("prefix-${UNCLOSED", func(string) (string, bool) { return "", false }); err == nil {
		t.Error("expandTemplate accepted unclosed placeholder")
	}
}

func TestArgumentExpansionSplitGGUFAndSafetensorsDir(t *testing.T) {
	t.Run("split-gguf-resolves-first-shard", func(t *testing.T) {
		cfg := baseGGUFConfig()
		a, err := NewAdapter("split-gguf", cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		w := makeExternalWorkload("split-gguf", cfg, "", "")
		// Deliberately place shard 2 before shard 1 to verify deterministic 00001 selection.
		w.Members = []adapters.ResolvedMember{
			{
				Role:         adapters.RoleWeightsShard,
				RelativePath: "qwen-00002-of-00004.gguf",
				AbsPath:      "/models/qwen3/qwen-00002-of-00004.gguf",
				Size:         1024,
				SHA256:       strings.Repeat("2", 64),
			},
			{
				Role:         adapters.RoleWeightsShard,
				RelativePath: "qwen-00001-of-00004.gguf",
				AbsPath:      "/models/qwen3/qwen-00001-of-00004.gguf",
				Size:         1024,
				SHA256:       strings.Repeat("1", 64),
			},
		}
		spec, err := a.BuildCmd(w, "127.0.0.1", 18082)
		if err != nil {
			t.Fatalf("BuildCmd split GGUF: %v", err)
		}
		idx := slices.Index(spec.Args, "--model")
		if idx < 0 || spec.Args[idx+1] != "/models/qwen3/qwen-00001-of-00004.gguf" {
			t.Fatalf("split GGUF ${MODEL_PATH} = %q, want 00001-of-00004", spec.Args[idx+1])
		}
	})

	t.Run("safetensors-resolves-model-dir", func(t *testing.T) {
		cfg := config.ExternalEngineConfig{
			Executable:       "/opt/venv/bin/python3",
			WorkingDirectory: "/opt/venv",
			Formats:          []string{"safetensors"},
			Backend:          "cuda",
			Args: []string{
				"-m", "my_server",
				"--model-dir", "${MODEL_DIR}",
				"--host", "${HOST}",
				"--port", "${PORT}",
			},
			Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
		}
		a, err := NewAdapter("py-st", cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		modelDir := "/models/safetensors/Qwen 3 8B"
		w := makeSafetensorsWorkload("py-st", cfg, modelDir)
		spec, err := a.BuildCmd(w, "127.0.0.1", 18083)
		if err != nil {
			t.Fatalf("BuildCmd safetensors: %v", err)
		}
		idx := slices.Index(spec.Args, "--model-dir")
		if idx < 0 || spec.Args[idx+1] != modelDir {
			t.Fatalf("safetensors ${MODEL_DIR} = %q, want %q", spec.Args[idx+1], modelDir)
		}
		if spec.WorkDir != "/opt/venv" {
			t.Errorf("WorkDir = %q, want /opt/venv", spec.WorkDir)
		}
	})
}

func TestRuntimeOptionPrecedenceAndUnrepresentableRejection(t *testing.T) {
	t.Run("defaults-below-workload-options", func(t *testing.T) {
		cfg := baseGGUFConfig()
		cfg.Defaults = config.ExternalEngineDefaults{
			ContextSize:   4096,
			GPULayers:     intPtr(-1),
			Threads:       4,
			BatchSize:     512,
			ParallelSlots: 2,
		}
		a, err := NewAdapter("prec-eng", cfg, nil)
		if err != nil {
			t.Fatal(err)
		}

		// When workload options are unset, defaults apply.
		w := makeExternalWorkload("prec-eng", cfg, "", "")
		spec, err := a.BuildCmd(w, "127.0.0.1", 18084)
		if err != nil {
			t.Fatalf("BuildCmd with defaults: %v", err)
		}
		checkArg := func(args []string, flag, want string) {
			t.Helper()
			idx := slices.Index(args, flag)
			if idx < 0 || idx+1 >= len(args) || args[idx+1] != want {
				t.Errorf("flag %s = got args %v, want %s", flag, args, want)
			}
		}
		checkArg(spec.Args, "--ctx-size", "4096")
		checkArg(spec.Args, "--n-gpu-layers", "-1")
		checkArg(spec.Args, "--threads", "4")
		checkArg(spec.Args, "--batch-size", "512")
		checkArg(spec.Args, "--parallel", "2")

		// Workload options override defaults.
		w.Options = adapters.RuntimeOptions{
			ContextSize:   32768,
			GPULayers:     intPtr(20),
			Threads:       12,
			BatchSize:     2048,
			ParallelSlots: 8,
		}
		spec, err = a.BuildCmd(w, "127.0.0.1", 18084)
		if err != nil {
			t.Fatalf("BuildCmd with overrides: %v", err)
		}
		checkArg(spec.Args, "--ctx-size", "32768")
		checkArg(spec.Args, "--n-gpu-layers", "20")
		checkArg(spec.Args, "--threads", "12")
		checkArg(spec.Args, "--batch-size", "2048")
		checkArg(spec.Args, "--parallel", "8")
	})

	t.Run("unrepresentable-options-rejected", func(t *testing.T) {
		minimalCfg := config.ExternalEngineConfig{
			Executable: "/opt/external/bin/minimal-server",
			Formats:    []string{"gguf"},
			Backend:    "cuda",
			Args:       []string{"--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"},
			Capabilities: config.ExternalCapabilitiesConfig{
				ChatCompletions: true,
			},
		}
		a, err := NewAdapter("minimal", minimalCfg, nil)
		if err != nil {
			t.Fatal(err)
		}

		cases := map[string]func(*adapters.Workload){
			"context_size":    func(w *adapters.Workload) { w.Options.ContextSize = 8192 },
			"threads":         func(w *adapters.Workload) { w.Options.Threads = 4 },
			"batch_size":      func(w *adapters.Workload) { w.Options.BatchSize = 512 },
			"parallel_slots":  func(w *adapters.Workload) { w.Options.ParallelSlots = 2 },
			"gpu_layers":      func(w *adapters.Workload) { w.Options.GPULayers = intPtr(16) },
			"flash_attention": func(w *adapters.Workload) { w.Options.FlashAttention = boolPtr(true) },
			"kv_cache_type_k": func(w *adapters.Workload) { w.Options.KVCacheTypeK = "q8_0" },
			"kv_cache_type_v": func(w *adapters.Workload) { w.Options.KVCacheTypeV = "q8_0" },
			"embeddings":      func(w *adapters.Workload) { w.Options.Embeddings = true },
			"vision": func(w *adapters.Workload) {
				w.Options.Vision = true
				w.Members = append(w.Members, adapters.ResolvedMember{
					Role:         adapters.RoleMMProj,
					RelativePath: "mmproj.gguf",
					AbsPath:      "/models/qwen3/mmproj.gguf",
					Size:         1024,
					SHA256:       strings.Repeat("f", 64),
				})
			},
			"arbitrary_extra_args": func(w *adapters.Workload) { w.Options.ExtraArgs = []string{"--arbitrary-flag", "1"} },
			"tensor_split":         func(w *adapters.Workload) { w.Options.ExtraArgs = []string{PlacementArgTensorSplit, "0.5,0.5"} },
			"draft_model": func(w *adapters.Workload) {
				w.Options.ExtraArgs = []string{"--spec-type", "draft-simple", "--spec-draft-model", "/models/draft.gguf"}
			},
		}

		for name, mutate := range cases {
			t.Run(name, func(t *testing.T) {
				w := makeExternalWorkload("minimal", minimalCfg, "", "")
				mutate(&w)
				if _, err := a.BuildCmd(w, "127.0.0.1", 18085); err == nil {
					t.Errorf("BuildCmd silently ignored unrepresentable option %s", name)
				}
			})
		}

		// Non-loopback host, out-of-range port, and non-external origin/linkage rejected.
		w := makeExternalWorkload("minimal", minimalCfg, "", "")
		if _, err := a.BuildCmd(w, "0.0.0.0", 18085); err == nil {
			t.Error("BuildCmd accepted non-loopback host 0.0.0.0")
		}
		if _, err := a.BuildCmd(w, "127.0.0.1", 0); err == nil {
			t.Error("BuildCmd accepted port 0")
		}
		wBadOrigin := w
		wBadOrigin.Engine.Origin = adapters.OriginRegistry
		if _, err := a.BuildCmd(wBadOrigin, "127.0.0.1", 18085); err == nil {
			t.Error("BuildCmd accepted non-external origin")
		}
	})
}

func TestSanitizedEnvironmentNeverInheritsSecrets(t *testing.T) {
	t.Setenv("HF_TOKEN", "hf_super_secret_token")
	t.Setenv("LLMMGR_ROUTER_API_KEY", "sk_router_secret_key")
	t.Setenv("LD_PRELOAD", "/tmp/evil.so")
	t.Setenv("UNRELATED_PARENT_SECRET", "do_not_leak")

	cfg := baseGGUFConfig()
	cfg.Resources.GPUIndex = intPtr(1)
	cfg.Environment = map[string]string{
		"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}",
		"CUSTOM_SAFE_FLAG":     "enabled",
	}
	a, err := NewAdapter("env-test", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	w := makeExternalWorkload("env-test", cfg, "", "")
	spec, err := a.BuildCmd(w, "127.0.0.1", 18086)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}

	joined := strings.Join(spec.Env, "\n")
	for _, forbidden := range []string{"HF_TOKEN", "hf_super_secret_token", "LLMMGR_ROUTER_API_KEY", "sk_router_secret_key", "LD_PRELOAD", "/tmp/evil.so", "UNRELATED_PARENT_SECRET"} {
		if strings.Contains(joined, forbidden) {
			t.Errorf("sanitized env leaked %q: %v", forbidden, spec.Env)
		}
	}
	if !slices.Contains(spec.Env, "CUDA_VISIBLE_DEVICES=1") {
		t.Errorf("expected CUDA_VISIBLE_DEVICES=1 in env, got %v", spec.Env)
	}
	if !slices.Contains(spec.Env, "CUSTOM_SAFE_FLAG=enabled") {
		t.Errorf("expected CUSTOM_SAFE_FLAG=enabled in env, got %v", spec.Env)
	}
}

func TestIdentityAndResidencyKeys(t *testing.T) {
	tmp := t.TempDir()
	binPath := filepath.Join(tmp, "python3")
	if err := os.WriteFile(binPath, []byte("#!/bin/sh\necho v1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	sha1, resolved1, err := config.HashExternalExecutable(binPath)
	if err != nil {
		t.Fatal(err)
	}

	cfg1 := config.ExternalEngineConfig{
		Executable: binPath,
		Formats:    []string{"safetensors"},
		Backend:    "cuda",
		Args:       []string{"-m", "server_alpha", "--model-dir", "${MODEL_DIR}", "--host", "${HOST}", "--port", "${PORT}"},
		Environment: map[string]string{
			"A": "1",
			"B": "2",
		},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
	}

	// Identical config with different map construction order produces identical identity & residency key.
	cfg1Reordered := cfg1
	cfg1Reordered.Environment = map[string]string{
		"B": "2",
		"A": "1",
	}
	a1, err := NewAdapter("py-alpha", cfg1, nil)
	if err != nil {
		t.Fatal(err)
	}
	a1b, err := NewAdapter("py-alpha", cfg1Reordered, nil)
	if err != nil {
		t.Fatal(err)
	}
	if a1.ConfigDigest() != a1b.ConfigDigest() {
		t.Fatalf("map order changed ConfigDigest: %s != %s", a1.ConfigDigest(), a1b.ConfigDigest())
	}

	w1 := makeSafetensorsWorkload("py-alpha", cfg1, "/models/st-a")
	w1.Engine.ExecutableSHA256 = sha1
	w1.Engine.Digest = config.CanonicalIdentityDigest("py-alpha", cfg1, sha1, resolved1)

	w1b := makeSafetensorsWorkload("py-alpha", cfg1Reordered, "/models/st-a")
	w1b.Engine.ExecutableSHA256 = sha1
	w1b.Engine.Digest = config.CanonicalIdentityDigest("py-alpha", cfg1Reordered, sha1, resolved1)

	if w1.Engine.Digest != w1b.Engine.Digest {
		t.Fatal("identical configs produced different engine digests")
	}
	if w1.ResidencyKey() != w1b.ResidencyKey() {
		t.Fatal("identical configs produced different ResidencyKeys")
	}

	// Ephemeral port changes do not affect stable workload identity or ResidencyKey.
	specPortA, err := a1.BuildCmd(w1, "127.0.0.1", 18001)
	if err != nil {
		t.Fatal(err)
	}
	specPortB, err := a1.BuildCmd(w1, "127.0.0.1", 18002)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(specPortA.Args, specPortB.Args) {
		t.Fatal("different ports unexpectedly produced identical argv")
	}
	if w1.ResidencyKey() != w1b.ResidencyKey() || a1.ConfigDigest() != a1b.ConfigDigest() {
		t.Fatal("ephemeral port affected stable identity")
	}

	// Two Python modules using the exact same interpreter binary produce distinct identities & residency keys.
	cfg2 := cfg1
	cfg2.Args = []string{"-m", "server_beta", "--model-dir", "${MODEL_DIR}", "--host", "${HOST}", "--port", "${PORT}"}
	w2 := makeSafetensorsWorkload("py-alpha", cfg2, "/models/st-a")
	w2.Engine.ExecutableSHA256 = sha1
	w2.Engine.Digest = config.CanonicalIdentityDigest("py-alpha", cfg2, sha1, resolved1)
	if w2.Engine.Digest == w1.Engine.Digest {
		t.Error("two Python modules sharing one interpreter produced identical engine digests")
	}
	if w2.ResidencyKey() == w1.ResidencyKey() {
		t.Error("two Python modules sharing one interpreter produced identical ResidencyKeys")
	}

	// Different args produce different identities.
	cfgDiffArgs := cfg1
	cfgDiffArgs.Args = append(slices.Clone(cfg1.Args), "--tensor-parallel-size", "2")
	if config.CanonicalIdentityDigest("py-alpha", cfgDiffArgs, sha1, resolved1) == w1.Engine.Digest {
		t.Error("different args produced identical identity")
	}

	// Different model sets produce different residency keys.
	wDiffModel := w1
	wDiffModel.ModelSet.SetDigest = strings.Repeat("2", 64)
	if wDiffModel.ResidencyKey() == w1.ResidencyKey() {
		t.Error("different model sets produced identical ResidencyKeys")
	}

	// Different device selections (gpu_index / CUDA_VISIBLE_DEVICES) produce different identities & residency keys.
	cfgGPU0 := cfg1
	cfgGPU0.Resources.GPUIndex = intPtr(0)
	cfgGPU0.Environment = map[string]string{"CUDA_VISIBLE_DEVICES": "0"}
	cfgGPU1 := cfg1
	cfgGPU1.Resources.GPUIndex = intPtr(1)
	cfgGPU1.Environment = map[string]string{"CUDA_VISIBLE_DEVICES": "1"}
	dGPU0 := config.CanonicalIdentityDigest("py-alpha", cfgGPU0, sha1, resolved1)
	dGPU1 := config.CanonicalIdentityDigest("py-alpha", cfgGPU1, sha1, resolved1)
	if dGPU0 == dGPU1 {
		t.Error("different gpu_index / CUDA_VISIBLE_DEVICES produced identical digests")
	}
	wGPU0 := w1
	wGPU0.Engine.Digest = dGPU0
	wGPU1 := w1
	wGPU1.Engine.Digest = dGPU1
	if wGPU0.ResidencyKey() == wGPU1.ResidencyKey() {
		t.Error("different device selections produced identical ResidencyKeys")
	}

	// Updated executable content invalidates previous identity (ExecutableSHA256 & Digest change).
	if err := os.WriteFile(binPath, []byte("#!/bin/sh\necho v2-updated\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	sha2, resolved2, err := config.HashExternalExecutable(binPath)
	if err != nil {
		t.Fatal(err)
	}
	if sha2 == sha1 {
		t.Fatal("updated executable produced identical SHA-256")
	}
	dUpdated := config.CanonicalIdentityDigest("py-alpha", cfg1, sha2, resolved2)
	if dUpdated == w1.Engine.Digest {
		t.Error("updated executable content did not invalidate previous identity digest")
	}
}

func TestHealthCheckProbesSecurityAndTransitions(t *testing.T) {
	t.Run("custom-path-and-status-transitions", func(t *testing.T) {
		var step atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/readyz" {
				t.Errorf("unexpected health path %q, want /readyz", r.URL.Path)
				w.WriteHeader(http.StatusNotFound)
				return
			}
			switch step.Add(1) {
			case 1:
				w.WriteHeader(http.StatusTooManyRequests)
				_, _ = w.Write([]byte("warming up"))
			case 2:
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte("loading weights"))
			case 3:
				w.WriteHeader(http.StatusNoContent)
			default:
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = w.Write([]byte("fatal error"))
			}
		}))
		defer srv.Close()

		cfg := baseGGUFConfig()
		cfg.Health = config.ExternalHealthConfig{
			Path:          "/readyz",
			ReadyStatus:   []int{200, 204},
			LoadingStatus: []int{429, 503},
		}
		a, err := NewAdapter("health-trans", cfg, nil)
		if err != nil {
			t.Fatal(err)
		}

		r1 := a.HealthCheck(context.Background(), srv.URL)
		if r1.State != adapters.HealthLoading || r1.StatusCode != 429 || r1.Message != "warming up" {
			t.Fatalf("step 1 = %+v, want HealthLoading 429", r1)
		}
		r2 := a.HealthCheck(context.Background(), srv.URL)
		if r2.State != adapters.HealthLoading || r2.StatusCode != 503 {
			t.Fatalf("step 2 = %+v, want HealthLoading 503", r2)
		}
		r3 := a.HealthCheck(context.Background(), srv.URL)
		if r3.State != adapters.HealthReady || r3.StatusCode != 204 {
			t.Fatalf("step 3 = %+v, want HealthReady 204", r3)
		}
		r4 := a.HealthCheck(context.Background(), srv.URL)
		if r4.State != adapters.HealthFailed || r4.StatusCode != 500 || !strings.Contains(r4.Message, "fatal error") {
			t.Fatalf("step 4 = %+v, want HealthFailed 500", r4)
		}
	})

	t.Run("connection-refused-is-loading", func(t *testing.T) {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		addr := ln.Addr().String()
		_ = ln.Close()

		a, err := NewAdapter("conn-refused", baseGGUFConfig(), nil)
		if err != nil {
			t.Fatal(err)
		}
		res := a.HealthCheck(context.Background(), "http://"+addr)
		if res.State != adapters.HealthLoading {
			t.Fatalf("connection refused state = %q, want HealthLoading (msg=%q)", res.State, res.Message)
		}
	})

	t.Run("redirect-not-followed-and-fails", func(t *testing.T) {
		var targetHit atomic.Bool
		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			targetHit.Store(true)
			w.WriteHeader(http.StatusOK)
		}))
		defer target.Close()

		redirector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, target.URL+"/health", http.StatusFound)
		}))
		defer redirector.Close()

		a, err := NewAdapter("no-redirect", baseGGUFConfig(), nil)
		if err != nil {
			t.Fatal(err)
		}
		res := a.HealthCheck(context.Background(), redirector.URL)
		if res.State != adapters.HealthFailed || res.StatusCode != http.StatusFound {
			t.Fatalf("redirect result = %+v, want HealthFailed 302", res)
		}
		if targetHit.Load() {
			t.Error("health probe followed HTTP 302 redirect")
		}
	})

	t.Run("non-loopback-host-rejected", func(t *testing.T) {
		a, err := NewAdapter("loopback-only", baseGGUFConfig(), nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, ep := range []string{"http://192.0.2.1:8080", "http://example.com:8080", "https://127.0.0.1:8080", "not-a-url"} {
			res := a.HealthCheck(context.Background(), ep)
			if res.State != adapters.HealthFailed {
				t.Errorf("HealthCheck(%q) = %+v, want HealthFailed", ep, res)
			}
		}
	})

	t.Run("http-proxy-env-ignored", func(t *testing.T) {
		var proxyHit atomic.Bool
		proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			proxyHit.Store(true)
			w.WriteHeader(http.StatusTeapot)
		}))
		defer proxy.Close()

		t.Setenv("HTTP_PROXY", proxy.URL)
		t.Setenv("http_proxy", proxy.URL)
		t.Setenv("ALL_PROXY", proxy.URL)

		target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		defer target.Close()

		a, err := NewAdapter("no-proxy", baseGGUFConfig(), nil)
		if err != nil {
			t.Fatal(err)
		}
		res := a.HealthCheck(context.Background(), target.URL)
		if res.State != adapters.HealthReady {
			t.Fatalf("HealthCheck with HTTP_PROXY set = %+v, want HealthReady", res)
		}
		if proxyHit.Load() {
			t.Error("loopback health probe routed through HTTP_PROXY")
		}
	})

	t.Run("oversized-body-bounded", func(t *testing.T) {
		big := strings.Repeat("A", adapters.MaxHealthBodyBytes*3)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(big))
		}))
		defer srv.Close()

		a, err := NewAdapter("bounded-body", baseGGUFConfig(), nil)
		if err != nil {
			t.Fatal(err)
		}
		res := a.HealthCheck(context.Background(), srv.URL)
		if res.State != adapters.HealthLoading {
			t.Fatalf("oversized 503 state = %q, want HealthLoading", res.State)
		}
		if len(res.Message) > adapters.MaxMessageBytes {
			t.Errorf("HealthResult.Message length = %d, exceeds MaxMessageBytes (%d)", len(res.Message), adapters.MaxMessageBytes)
		}
	})

	t.Run("context-cancellation", func(t *testing.T) {
		a, err := NewAdapter("cancel-test", baseGGUFConfig(), nil)
		if err != nil {
			t.Fatal(err)
		}

		// Pre-canceled context.
		preCtx, preCancel := context.WithCancel(context.Background())
		preCancel()
		res := a.HealthCheck(preCtx, "http://127.0.0.1:18080")
		if res.State != adapters.HealthFailed || !errors.Is(res.Err, context.Canceled) {
			t.Fatalf("pre-canceled HealthCheck = %+v, want HealthFailed with context.Canceled", res)
		}

		// Mid-request cancellation.
		started := make(chan struct{})
		release := make(chan struct{})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			close(started)
			<-release
			w.WriteHeader(http.StatusOK)
		}))
		defer func() {
			close(release)
			srv.Close()
		}()

		midCtx, midCancel := context.WithCancel(context.Background())
		go func() {
			<-started
			midCancel()
		}()
		res = a.HealthCheck(midCtx, srv.URL)
		if res.State != adapters.HealthFailed || !errors.Is(res.Err, context.Canceled) {
			t.Fatalf("mid-request canceled HealthCheck = %+v, want HealthFailed with context.Canceled", res)
		}
	})
}

func TestParseErrorClassificationAndTranslateModelID(t *testing.T) {
	cfg := baseGGUFConfig()
	a, err := NewAdapter("parse-test", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}

	errCases := []struct {
		name      string
		stderr    string
		wantClass adapters.ErrorClass
		retryable bool
	}{
		{"addr-in-use", "OSError: [Errno 98] Address already in use", adapters.ErrClassAddressInUse, true},
		{"eaddrinuse", "listen tcp 127.0.0.1:8080: EADDRINUSE", adapters.ErrClassAddressInUse, true},
		{"cuda-oom", "torch.cuda.OutOfMemoryError: CUDA out of memory", adapters.ErrClassInsufficientMemory, false},
		{"failed-alloc", "ggml_backend_cuda: failed to allocate buffer", adapters.ErrClassInsufficientMemory, false},
		{"no-cuda", "RuntimeError: Found no CUDA-capable device", adapters.ErrClassUnsupportedDevice, false},
		{"hip-err", "HIP error: invalid device ordinal", adapters.ErrClassUnsupportedDevice, false},
		{"model-not-found", "error: cannot open /models/missing.gguf: No such file or directory", adapters.ErrClassModelNotFound, false},
		{"invalid-args", "server.py: error: unrecognized arguments: --bogus", adapters.ErrClassInvalidArgs, false},
		{"incompat-weights", "llama_model_load: failed to load model (invalid GGUF magic)", adapters.ErrClassIncompatibleWeights, false},
		{"empty-stderr", "   \n", adapters.ErrClassUnknown, false},
		{"unknown-stderr", "something unexpected happened", adapters.ErrClassUnknown, false},
	}

	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			got := a.ParseError(tc.stderr)
			if got.Class != tc.wantClass {
				t.Errorf("ParseError(%q).Class = %q, want %q", tc.stderr, got.Class, tc.wantClass)
			}
			if got.Retryable != tc.retryable {
				t.Errorf("ParseError(%q).Retryable = %v, want %v", tc.stderr, got.Retryable, tc.retryable)
			}
		})
	}

	// Oversized stderr is truncated to the last MaxStderrTailBytes.
	oversized := strings.Repeat("x", adapters.MaxStderrTailBytes+2048) + "Address already in use"
	got := a.ParseError(oversized)
	if len(got.StderrTail) != adapters.MaxStderrTailBytes {
		t.Errorf("StderrTail len = %d, want %d", len(got.StderrTail), adapters.MaxStderrTailBytes)
	}
	if got.Class != adapters.ErrClassAddressInUse {
		t.Errorf("truncated tail lost trailing error class: got %q", got.Class)
	}

	// TranslateModelID: upstream_model_id > workload.PublicModelID > publicID > workload.ID.
	w := makeExternalWorkload("parse-test", cfg, "", "")
	if got := a.TranslateModelID("passed-id", w); got != "qwen3:8b" {
		t.Errorf("TranslateModelID without upstream = %q, want qwen3:8b", got)
	}
	wNoPublic := w
	wNoPublic.PublicModelID = ""
	if got := a.TranslateModelID("passed-id", wNoPublic); got != "passed-id" {
		t.Errorf("TranslateModelID fallback to publicID = %q, want passed-id", got)
	}
	if got := a.TranslateModelID("", wNoPublic); got != wNoPublic.ID {
		t.Errorf("TranslateModelID fallback to workload.ID = %q, want %q", got, wNoPublic.ID)
	}

	cfgWithUpstream := baseGGUFConfig()
	cfgWithUpstream.UpstreamModelID = "fixed-upstream-model"
	aUp, err := NewAdapter("with-upstream", cfgWithUpstream, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := aUp.TranslateModelID("passed-id", w); got != "fixed-upstream-model" {
		t.Errorf("TranslateModelID with upstream_model_id = %q, want fixed-upstream-model", got)
	}
}

func TestAdapterMetadataAndCapabilities(t *testing.T) {
	cfg := baseGGUFConfig()
	cfg.Health.StartupTimeout = "45s"
	cfg.Capabilities.Responses = true
	cfg.Capabilities.AnthropicMessages = true
	cfg.Capabilities.AnthropicCountTokens = true
	cfg.Resources.RAMMiB = 2048
	cfg.Resources.VRAMMiB = 8192
	cfg.Resources.GPUIndex = intPtr(2)
	cfg.Resources.Exclusive = boolPtr(true)

	a, err := NewAdapter("meta-eng", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	if a.Name() != "external:meta-eng" || a.EngineName() != "meta-eng" || a.Version() != AdapterVersion {
		t.Fatalf("unexpected identity: name=%q engine=%q ver=%d", a.Name(), a.EngineName(), a.Version())
	}
	if !IsExternalAdapter(a.Name()) {
		t.Error("IsExternalAdapter returned false")
	}
	if en, ok := EngineNameFromAdapter(a.Name()); !ok || en != "meta-eng" {
		t.Errorf("EngineNameFromAdapter = (%q, %v)", en, ok)
	}
	if a.StartupTimeout(adapters.Workload{}) != 45*time.Second {
		t.Errorf("StartupTimeout = %v, want 45s", a.StartupTimeout(adapters.Workload{}))
	}
	resp, anth, count := a.DeclaredNativeAPIs()
	if !resp || !anth || !count {
		t.Errorf("DeclaredNativeAPIs = (%v, %v, %v), want all true", resp, anth, count)
	}
	place := a.PlacementCapabilities()
	if place.FixedGPUIndex == nil || *place.FixedGPUIndex != 2 || !place.SupportsMainGPU || !place.SupportsTensorSplit || !place.CanPinSingleGPU || !place.CanTensorSplit {
		t.Errorf("unexpected PlacementCapabilities: %+v", place)
	}
	if !a.HasEnforceableSingleGPUPlacement() || !a.HasEnforceableTensorSplit() {
		t.Error("expected enforceable single-GPU and tensor-split placement")
	}
	if idx, ok := a.EnforceableFixedGPU(); !ok || idx != 2 {
		t.Errorf("EnforceableFixedGPU = (%d, %v), want (2, true)", idx, ok)
	}
	caps := a.Capabilities(adapters.EngineRef{})
	if !caps.SupportsVision || !caps.SupportsFlashAttention || !caps.SupportsGPULayers || !caps.SupportsStreaming || caps.SupportsKVCacheQuant {
		t.Errorf("unexpected Capabilities: %+v", caps)
	}
}

func TestEnforceableGPUPlacementCapabilities(t *testing.T) {
	baseMinimal := func() config.ExternalEngineConfig {
		return config.ExternalEngineConfig{
			Executable:   "/opt/external/bin/server",
			Formats:      []string{"gguf"},
			Backend:      "cuda",
			Args:         []string{"--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"},
			Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true, Vision: true},
		}
	}

	t.Run("no-placeholders-cannot-enforce", func(t *testing.T) {
		cfg := baseMinimal()
		cfg.Resources.GPUIndex = intPtr(1)
		a, err := NewAdapter("no-wire", cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		p := a.PlacementCapabilities()
		if p.CanPinSingleGPU || p.SupportsMainGPU || a.HasEnforceableSingleGPUPlacement() {
			t.Errorf("expected CanPinSingleGPU=false without ${MAIN_GPU}, got %+v", p)
		}
		if p.CanTensorSplit || p.SupportsTensorSplit || a.HasEnforceableTensorSplit() {
			t.Errorf("expected CanTensorSplit=false without ${TENSOR_SPLIT}, got %+v", p)
		}
		if idx, ok := a.EnforceableFixedGPU(); ok {
			t.Errorf("EnforceableFixedGPU() = (%d, true) without ${MAIN_GPU}, want (0, false)", idx)
		}
	})

	t.Run("when-group-without-placeholder-or-unrelated-when-group-rejected", func(t *testing.T) {
		cfg := baseMinimal()
		cfg.Resources.GPUIndex = intPtr(0)
		cfg.OptionalArgs = []config.ExternalOptionalArgGroup{
			{When: "main_gpu", Args: []string{"--use-gpu"}},                          // missing ${MAIN_GPU}
			{When: "tensor_split", Args: []string{"--split"}},                        // missing ${TENSOR_SPLIT}
			{When: "vision", Args: []string{"--g", "${MAIN_GPU}", "${TENSOR_SPLIT}"}}, // unrelated when group
		}
		a, err := NewAdapter("bogus-wire", cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		p := a.PlacementCapabilities()
		if p.CanPinSingleGPU || a.HasEnforceableSingleGPUPlacement() {
			t.Errorf("miswired main_gpu should not be enforceable: %+v", p)
		}
		if p.CanTensorSplit || a.HasEnforceableTensorSplit() {
			t.Errorf("miswired tensor_split should not be enforceable: %+v", p)
		}
		if _, ok := a.EnforceableFixedGPU(); ok {
			t.Error("EnforceableFixedGPU() should be false when ${MAIN_GPU} is only in unrelated vision group")
		}
	})

	t.Run("unconditional-args-and-environment-and-matching-when-are-enforceable", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			mutate func(*config.ExternalEngineConfig)
			pin    bool
			split  bool
		}{
			{
				name: "unconditional-args",
				mutate: func(c *config.ExternalEngineConfig) {
					c.Args = append(c.Args, "--main-gpu", "${MAIN_GPU}", "--tensor-split", "${TENSOR_SPLIT}")
				},
				pin: true, split: true,
			},
			{
				name: "environment",
				mutate: func(c *config.ExternalEngineConfig) {
					c.Environment = map[string]string{
						"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}",
						"SPLIT_WEIGHTS":        "${TENSOR_SPLIT}",
					}
				},
				pin: true, split: true,
			},
			{
				name: "matching-optional-when",
				mutate: func(c *config.ExternalEngineConfig) {
					c.OptionalArgs = []config.ExternalOptionalArgGroup{
						{When: "main_gpu", Args: []string{"--main-gpu", "${MAIN_GPU}"}},
						{When: "tensor_split", Args: []string{"--tensor-split", "${TENSOR_SPLIT}"}},
					}
				},
				pin: true, split: true,
			},
			{
				name: "static-cuda-visible-devices-without-placeholder",
				mutate: func(c *config.ExternalEngineConfig) {
					c.Environment = map[string]string{"CUDA_VISIBLE_DEVICES": "1"}
				},
				pin: false, split: false,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				cfg := baseMinimal()
				cfg.Resources.GPUIndex = intPtr(1)
				tc.mutate(&cfg)
				a, err := NewAdapter("wire-"+tc.name, cfg, nil)
				if err != nil {
					t.Fatalf("NewAdapter: %v", err)
				}
				p := a.PlacementCapabilities()
				if p.CanPinSingleGPU != tc.pin || a.HasEnforceableSingleGPUPlacement() != tc.pin {
					t.Errorf("CanPinSingleGPU = %v, want %v", p.CanPinSingleGPU, tc.pin)
				}
				if p.CanTensorSplit != tc.split || a.HasEnforceableTensorSplit() != tc.split {
					t.Errorf("CanTensorSplit = %v, want %v", p.CanTensorSplit, tc.split)
				}
				idx, ok := a.EnforceableFixedGPU()
				if ok != tc.pin || (tc.pin && idx != 1) {
					t.Errorf("EnforceableFixedGPU = (%d, %v), want (1, %v)", idx, ok, tc.pin)
				}
			})
		}

		// Enforceable ${MAIN_GPU} without resources.gpu_index -> EnforceableFixedGPU is false.
		cfg := baseMinimal()
		cfg.Environment = map[string]string{"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}"}
		a, err := NewAdapter("dynamic-gpu", cfg, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !a.HasEnforceableSingleGPUPlacement() {
			t.Fatal("expected HasEnforceableSingleGPUPlacement=true")
		}
		if _, ok := a.EnforceableFixedGPU(); ok {
			t.Error("EnforceableFixedGPU() = true when gpu_index is nil")
		}
	})
}

func TestValidateWorkloadStaticSeparateFromPlacement(t *testing.T) {
	// Engine requires ${MAIN_GPU} in environment and ${TENSOR_SPLIT} in args without fixed gpu_index.
	cfg := config.ExternalEngineConfig{
		Executable: "/opt/external/bin/server",
		Formats:    []string{"gguf"},
		Backend:    "cuda",
		Args: []string{
			"--model", "${MODEL_PATH}",
			"--host", "${HOST}",
			"--port", "${PORT}",
			"--tensor-split", "${TENSOR_SPLIT}",
		},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "context_size", Args: []string{"--ctx-size", "${CONTEXT_SIZE}"}},
			{When: "flash_attention", Args: []string{"--flash-attn"}},
			{When: "draft_model_path", Args: []string{"--model-draft", "${DRAFT_MODEL_PATH}"}},
		},
		Environment: map[string]string{
			"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}",
		},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Vision:          true,
		},
	}
	a, err := NewAdapter("sched-assigned", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	w := makeExternalWorkload("sched-assigned", cfg, "", "")

	// Static validation succeeds using sentinel values for unassigned ${MAIN_GPU}/${TENSOR_SPLIT}.
	if err := a.ValidateWorkloadStatic(w); err != nil {
		t.Fatalf("ValidateWorkloadStatic failed on scheduler-assigned placement engine: %v", err)
	}

	// Actual BuildCmd remains strict and fails when ${MAIN_GPU}/${TENSOR_SPLIT} have no resolved values.
	if _, err := a.BuildCmd(w, "127.0.0.1", 18090); err == nil {
		t.Fatal("BuildCmd succeeded without resolved ${MAIN_GPU}/${TENSOR_SPLIT}")
	}

	// BuildCmd succeeds once scheduler injects valid placement directives.
	wPlaced := w
	wPlaced.Options.ExtraArgs = []string{PlacementArgMainGPU, "0", PlacementArgTensorSplit, "0.5,0.5"}
	if _, err := a.BuildCmd(wPlaced, "127.0.0.1", 18090); err != nil {
		t.Fatalf("BuildCmd with scheduler placement failed: %v", err)
	}

	// ValidateWorkloadStatic rejects spoofed --llmmgr-external-* directives and arbitrary ExtraArgs.
	for _, badExtra := range [][]string{
		{PlacementArgMainGPU, "0"},
		{PlacementArgTensorSplit, "1,1"},
		{"--llmmgr-external-spoof", "1"},
		{"--arbitrary-flag", "1"},
	} {
		wBad := w
		wBad.Options.ExtraArgs = badExtra
		if err := a.ValidateWorkloadStatic(wBad); err == nil {
			t.Errorf("ValidateWorkloadStatic accepted user ExtraArgs %v", badExtra)
		}
	}

	// ValidateWorkloadStatic still rejects non-placement missing required placeholders.
	cfgMissingCtx := cfg
	cfgMissingCtx.Args = append(slices.Clone(cfg.Args), "--ctx", "${CONTEXT_SIZE}")
	aMissingCtx, err := NewAdapter("missing-ctx", cfgMissingCtx, nil)
	if err != nil {
		t.Fatal(err)
	}
	wMissingCtx := makeExternalWorkload("missing-ctx", cfgMissingCtx, "", "")
	if err := aMissingCtx.ValidateWorkloadStatic(wMissingCtx); err == nil {
		t.Error("ValidateWorkloadStatic accepted unset required ${CONTEXT_SIZE}")
	}

	// ValidateWorkloadStatic accepts valid draft model spec args when supported.
	wDraft := w
	wDraft.Options.ExtraArgs = []string{"--spec-type", "draft-simple", "--spec-draft-model", "/models/draft.gguf"}
	if err := a.ValidateWorkloadStatic(wDraft); err != nil {
		t.Errorf("ValidateWorkloadStatic rejected supported draft model spec args: %v", err)
	}
}

func TestScopedOptionRepresentabilityAndFlashAttentionFalse(t *testing.T) {
	// Put every placeholder ONLY inside an unrelated when="vision" group, and
	// create matching when groups that omit the placeholder.
	cfg := config.ExternalEngineConfig{
		Executable: "/opt/external/bin/miswired",
		Formats:    []string{"gguf"},
		Backend:    "cuda",
		Args:       []string{"--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "vision", Args: []string{
				"${CONTEXT_SIZE}", "${GPU_LAYERS}", "${THREADS}",
				"${BATCH_SIZE}", "${PARALLEL_SLOTS}", "${DRAFT_MODEL_PATH}",
			}},
			{When: "context_size", Args: []string{"--ctx-flag-only"}},
			{When: "gpu_layers", Args: []string{"--ngl-flag-only"}},
			{When: "threads", Args: []string{"--threads-flag-only"}},
			{When: "batch_size", Args: []string{"--batch-flag-only"}},
			{When: "parallel_slots", Args: []string{"--slots-flag-only"}},
			{When: "draft_model_path", Args: []string{"--draft-flag-only"}},
			{When: "flash_attention", Args: []string{"--flash-attn"}},
		},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true, Vision: true},
	}
	a, err := NewAdapter("miswired", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}

	for _, opt := range []string{"context_size", "gpu_layers", "threads", "batch_size", "parallel_slots", "draft_model_path"} {
		if a.SupportsOption(opt) {
			t.Errorf("SupportsOption(%q) = true when placeholder is only in unrelated vision group", opt)
		}
	}

	rejectCases := map[string]func(*adapters.Workload){
		"context_size":   func(w *adapters.Workload) { w.Options.ContextSize = 4096 },
		"gpu_layers":     func(w *adapters.Workload) { w.Options.GPULayers = intPtr(10) },
		"threads":        func(w *adapters.Workload) { w.Options.Threads = 4 },
		"batch_size":     func(w *adapters.Workload) { w.Options.BatchSize = 256 },
		"parallel_slots": func(w *adapters.Workload) { w.Options.ParallelSlots = 2 },
		"draft_model": func(w *adapters.Workload) {
			w.Options.ExtraArgs = []string{"--spec-type", "draft-simple", "--spec-draft-model", "/models/draft.gguf"}
		},
		"flash_attention_false": func(w *adapters.Workload) { w.Options.FlashAttention = boolPtr(false) },
	}
	for name, mutate := range rejectCases {
		t.Run(name, func(t *testing.T) {
			w := makeExternalWorkload("miswired", cfg, "", "")
			mutate(&w)
			if err := a.ValidateWorkloadStatic(w); err == nil {
				t.Errorf("ValidateWorkloadStatic accepted unrepresentable %s", name)
			}
			if _, err := a.BuildCmd(w, "127.0.0.1", 18091); err == nil {
				t.Errorf("BuildCmd accepted unrepresentable %s", name)
			}
		})
	}

	// FlashAttention == nil is accepted, and FlashAttention == true is accepted when configured.
	w := makeExternalWorkload("miswired", cfg, "", "")
	if err := a.ValidateWorkloadStatic(w); err != nil {
		t.Errorf("FlashAttention=nil rejected: %v", err)
	}
	w.Options.FlashAttention = boolPtr(true)
	if err := a.ValidateWorkloadStatic(w); err != nil {
		t.Errorf("FlashAttention=true rejected when configured: %v", err)
	}
}

func TestValidateUserExtraArgsAndStrictTensorSplitValidation(t *testing.T) {
	if err := ValidateUserExtraArgs(nil); err != nil {
		t.Errorf("ValidateUserExtraArgs(nil) = %v, want nil", err)
	}
	if err := ValidateUserExtraArgs([]string{}); err != nil {
		t.Errorf("ValidateUserExtraArgs([]) = %v, want nil", err)
	}

	badUserArgs := [][]string{
		{PlacementArgMainGPU, "0"},
		{PlacementArgTensorSplit, "0.5,0.5"},
		{"--llmmgr-external-main-gpu=0"},
		{"--llmmgr-external-anything"},
		{"--arbitrary-flag"},
		{"--ctx-size", "4096"},
	}
	for _, args := range badUserArgs {
		if err := ValidateUserExtraArgs(args); err == nil {
			t.Errorf("ValidateUserExtraArgs(%v) = nil, want error", args)
		}
	}

	cfg := baseGGUFConfig()
	a, err := NewAdapter("split-strict", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}

	for _, good := range []string{"1,1", "0.6,0.4", "0.5,0.25,0.25", "10,20.5"} {
		w := makeExternalWorkload("split-strict", cfg, "", "")
		w.Options.ExtraArgs = []string{PlacementArgTensorSplit, good}
		if _, err := a.BuildCmd(w, "127.0.0.1", 18092); err != nil {
			t.Errorf("BuildCmd rejected valid TENSOR_SPLIT %q: %v", good, err)
		}
	}

	badSplits := []string{
		"",
		"0,1",
		"0.0,1",
		"-1,1",
		"+1,1",
		"1, 1",
		"1 1",
		" 1,1",
		"--evil-flag",
		"1,NaN",
		"1,Inf",
		"1e5,1",
		"1,",
		",1",
		"1,,2",
		".",
		"1.2.3,1",
	}
	for _, bad := range badSplits {
		w := makeExternalWorkload("split-strict", cfg, "", "")
		w.Options.ExtraArgs = []string{PlacementArgTensorSplit, bad}
		if _, err := a.BuildCmd(w, "127.0.0.1", 18092); err == nil {
			t.Errorf("BuildCmd accepted malformed TENSOR_SPLIT %q", bad)
		}
	}

	for _, badGPU := range []string{"", "+1", "-1", " 0", "0 ", "abc"} {
		w := makeExternalWorkload("split-strict", cfg, "", "")
		w.Options.ExtraArgs = []string{PlacementArgMainGPU, badGPU}
		if _, err := a.BuildCmd(w, "127.0.0.1", 18092); err == nil {
			t.Errorf("BuildCmd accepted malformed MAIN_GPU %q", badGPU)
		}
	}
}

func TestSafetensorsNativeVisionWithoutMMProj(t *testing.T) {
	cfg := config.ExternalEngineConfig{
		Executable: "/opt/venv/bin/python3",
		Formats:    []string{"safetensors"},
		Backend:    "cuda",
		Args: []string{
			"-m", "vlm_server",
			"--model-dir", "${MODEL_DIR}",
			"--host", "${HOST}",
			"--port", "${PORT}",
		},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "vision", Args: []string{"--enable-vision"}},
		},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Vision:          true,
		},
	}
	a, err := NewAdapter("st-vlm", cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	w := makeSafetensorsWorkload("st-vlm", cfg, "/models/qwen2-vl")
	w.Options.Vision = true

	if err := a.ValidateWorkloadStatic(w); err != nil {
		t.Fatalf("ValidateWorkloadStatic rejected native safetensors vision workload: %v", err)
	}
	spec, err := a.BuildCmd(w, "127.0.0.1", 18093)
	if err != nil {
		t.Fatalf("BuildCmd rejected native safetensors vision workload: %v", err)
	}
	if !slices.Contains(spec.Args, "--enable-vision") {
		t.Errorf("expected --enable-vision from when=\"vision\", got %v", spec.Args)
	}
}

func TestHealthCheckRedirectAlwaysFailsBeforeReadyOrLoading(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Location", "/elsewhere")
		w.WriteHeader(http.StatusFound)
	}))
	defer srv.Close()

	a, err := NewAdapter("redir-first", baseGGUFConfig(), nil)
	if err != nil {
		t.Fatal(err)
	}
	// Simulate an in-memory adapter whose status maps somehow contain 302.
	a.readyStatuses[http.StatusFound] = true
	a.loadingStatus[http.StatusFound] = true

	res := a.HealthCheck(context.Background(), srv.URL)
	if res.State != adapters.HealthFailed || res.StatusCode != http.StatusFound {
		t.Fatalf("HealthCheck on 302 = %+v, want terminal HealthFailed 302", res)
	}
}
