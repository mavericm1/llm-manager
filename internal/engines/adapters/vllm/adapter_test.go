package vllm

import (
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

func snapshot() adapters.Workload {
	digest := strings.Repeat("a", 64)
	w := adapters.Workload{ID: "local", PublicModelID: "chat", ModelSet: store.ModelSet{SetDigest: digest, Format: "safetensors"},
		Engine:  adapters.EngineRef{Name: AdapterName, Adapter: AdapterName, AdapterVersion: 1, Digest: digest, ExecutablePath: "/engine/python/bin/python3.12", Origin: adapters.OriginPrebuiltUpstream, Linkage: store.LinkageManagedPython, Backend: "cuda"},
		Options: adapters.RuntimeOptions{ContextSize: 2048, ParallelSlots: 2, ExtraArgs: []string{"--device", "1"}}}
	for name, role := range map[string]string{"model.safetensors": adapters.RoleWeights, "config.json": adapters.RoleConfig, "tokenizer.json": adapters.RoleTokenizer} {
		w.Members = append(w.Members, adapters.ResolvedMember{Role: role, RelativePath: name, AbsPath: "/my model/" + name, SHA256: digest})
	}
	return w
}

func TestLocalServe(t *testing.T) {
	t.Setenv("HF_TOKEN", "private")
	a := Adapter{}
	w := snapshot()
	cmd, err := a.BuildCmd(w, "127.0.0.1", 8123)
	if err != nil {
		t.Fatal(err)
	}
	if cmd.Executable != w.Engine.ExecutablePath || !slices.Contains(cmd.Args, "/my model") || !strings.Contains(strings.Join(cmd.Args, " "), "--served-model-name chat") || !slices.Contains(cmd.Env, "CUDA_VISIBLE_DEVICES=1") || strings.Contains(strings.Join(cmd.Env, " "), "private") {
		t.Fatal(cmd)
	}
	if _, err := a.BuildCmd(w, "0.0.0.0", 8123); err == nil {
		t.Fatal("public bind")
	}
	w.Options.ExtraArgs = []string{"--trust-remote-code"}
	if _, err := a.BuildCmd(w, "127.0.0.1", 8123); err == nil {
		t.Fatal("accepted unsafe flags")
	}
	w = snapshot()
	w.ModelSet.Format = "gguf"
	if _, err := a.BuildCmd(w, "127.0.0.1", 8123); err == nil {
		t.Fatal("accepted GGUF")
	}
	// Sharded safetensors without GGUF's 5-digit shard naming must succeed.
	w = snapshot()
	w.Members = []adapters.ResolvedMember{
		{Role: adapters.RoleWeightsShard, RelativePath: "consolidated.00.safetensors", AbsPath: "/my model/consolidated.00.safetensors", SHA256: w.ModelSet.SetDigest},
		{Role: adapters.RoleWeightsShard, RelativePath: "consolidated.01.safetensors", AbsPath: "/my model/consolidated.01.safetensors", SHA256: w.ModelSet.SetDigest},
		{Role: adapters.RoleConfig, RelativePath: "config.json", AbsPath: "/my model/config.json", SHA256: w.ModelSet.SetDigest},
		{Role: adapters.RoleTokenizer, RelativePath: "tokenizer.json", AbsPath: "/my model/tokenizer.json", SHA256: w.ModelSet.SetDigest},
	}
	if _, err := a.BuildCmd(w, "127.0.0.1", 8123); err != nil {
		t.Fatalf("non-5-digit sharded safetensors rejected: %v", err)
	}
}

func TestGenerationHealth(t *testing.T) {
	a := Adapter{}
	for status, want := range map[int]adapters.HealthState{200: adapters.HealthReady, 503: adapters.HealthLoading, 404: adapters.HealthFailed} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/health_generate" {
				t.Errorf("unexpected path %q", r.URL.Path)
			}
			w.WriteHeader(status)
		}))
		got := a.HealthCheck(t.Context(), srv.URL)
		srv.Close()
		if got.State != want {
			t.Fatalf("health %d: %+v", status, got)
		}
	}
	if a.ParseError("CUDA out of memory").Class != adapters.ErrClassInsufficientMemory || !a.ParseError("address already in use").Retryable {
		t.Fatal("unexpected error classification")
	}
}

func TestBackendSelection(t *testing.T) {
	for backend, want := range map[string]string{"cuda": "CUDA_VISIBLE_DEVICES=1", "rocm": "HIP_VISIBLE_DEVICES=1", "sycl": "ZE_AFFINITY_MASK=1", "metal": "VLLM_WORKER_MULTIPROC_METHOD=spawn", "cpu": "VLLM_CPU_KVCACHE_SPACE=4"} {
		t.Run(backend, func(t *testing.T) {
			w := snapshot()
			w.Engine.Origin = adapters.OriginRegistry
			w.Engine.Backend = backend
			if backend == "metal" || backend == "cpu" {
				w.Options.ExtraArgs = nil
			}
			cmd, err := (Adapter{}).BuildCmd(w, "127.0.0.1", 8123)
			if err != nil || !slices.Contains(cmd.Env, want) {
				t.Fatalf("%+v: %v", cmd, err)
			}
			if backend != "cuda" && strings.Contains(strings.Join(cmd.Env, " "), "CUDA_VISIBLE_DEVICES=") {
				t.Fatal(cmd.Env)
			}
			if (backend == "metal" || backend == "cpu") && slices.Contains(cmd.Args, "--gpu-memory-utilization") {
				t.Fatal(cmd.Args)
			}
		})
	}
}
