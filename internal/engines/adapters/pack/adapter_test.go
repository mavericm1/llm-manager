package pack

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestCommands(t *testing.T) {
	digest := strings.Repeat("a", 64)
	t.Setenv("HF_TOKEN", "secret")
	for _, a := range []adapter{"basalt", "strata"} {
		name := a.Name()
		w := adapters.Workload{
			ID: "test", PublicModelID: "local", Engine: adapters.EngineRef{Name: name, Adapter: name, AdapterVersion: 1, Digest: digest, Backend: "cuda", Origin: adapters.OriginPrebuiltUpstream, Linkage: adapters.LinkageManagedPython, ExecutablePath: "/engine/bin/" + name},
			ModelSet: store.ModelSet{SetDigest: digest, Format: name},
			Members:  []adapters.ResolvedMember{{Role: adapters.RoleWeights, RelativePath: "model.basalt", AbsPath: "/my pack/model.basalt", SHA256: digest}},
			Options:  adapters.RuntimeOptions{ContextSize: 4096},
		}
		if a == "strata" {
			w.Members[0].RelativePath = "experts.bin"
			w.Members[0].AbsPath = "/my pack/experts.bin"
		}
		spec, err := a.BuildCmd(w, "127.0.0.1", 9000)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Contains(spec.Args, "9000") || strings.Contains(strings.Join(spec.Env, " "), "secret") {
			t.Fatalf("bad command: %+v", spec)
		}
		if a == "basalt" {
			if !slices.Contains(spec.Args, "/my pack/model.basalt") || !slices.Contains(spec.Args, "4096") {
				t.Fatal(spec.Args)
			}
		} else {
			var cfg struct {
				Exe, Tokenizer string
				Args           []string
			}
			if json.Unmarshal(spec.ConfigJSON, &cfg) != nil || cfg.Exe != w.Engine.ExecutablePath || cfg.Tokenizer != "/my pack/tokenizer" || !slices.Contains(cfg.Args, "4096") {
				t.Fatalf("bad config: %s", spec.ConfigJSON)
			}
		}
		if _, err := a.BuildCmd(w, "0.0.0.0", 9000); err == nil {
			t.Fatal("accepted public bind")
		}
		w.Options.ExtraArgs = []string{"--host", "0.0.0.0"}
		if _, err := a.BuildCmd(w, "127.0.0.1", 9000); err == nil {
			t.Fatal("accepted bind override")
		}
	}
}

func TestHealthRequiresLoadedAndMatchingService(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
		want   adapters.HealthState
	}{
		{503, "loading", adapters.HealthLoading},
		{200, `{"service":"strata","loaded":false}`, adapters.HealthLoading},
		{200, `{"service":"strata","loaded":true}`, adapters.HealthReady},
		{200, `{"service":"basalt","loaded":true}`, adapters.HealthFailed},
		{200, "bad", adapters.HealthFailed},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/health" {
				t.Errorf("path %s", r.URL.Path)
			}
			w.WriteHeader(tc.status)
			_, _ = fmt.Fprint(w, tc.body)
		}))
		got := adapter("strata").HealthCheck(t.Context(), srv.URL)
		srv.Close()
		if got.State != tc.want {
			t.Errorf("%s: %+v", tc.body, got)
		}
	}
}

func TestStrataBackendConfig(t *testing.T) {
	digest := strings.Repeat("a", 64)
	for _, tc := range []struct {
		variant, backend string
		cuda             int
	}{
		{"cuda12", "cuda", 12}, {"cuda13", "cuda", 13}, {"hip-rx7900", "hip", 0}, {"sycl", "sycl", 0}, {"metal", "metal", 0},
	} {
		t.Run(tc.variant, func(t *testing.T) {
			w := adapters.Workload{
				ID: "test", PublicModelID: "local", Engine: adapters.EngineRef{Name: "strata", Variant: "prebuilt-" + tc.variant, Adapter: "strata", AdapterVersion: 1, Digest: digest, Backend: tc.backend, Origin: adapters.OriginPrebuiltUpstream, Linkage: adapters.LinkageManagedPython, ExecutablePath: "/engine/strata"},
				ModelSet: store.ModelSet{SetDigest: digest, Format: "strata"},
				Members:  []adapters.ResolvedMember{{Role: adapters.RoleWeights, RelativePath: "experts.bin", AbsPath: "/pack/experts.bin", SHA256: digest}},
			}
			spec, err := adapter("strata").BuildCmd(w, "127.0.0.1", 9000)
			if err != nil {
				t.Fatal(err)
			}
			var cfg struct {
				Backend, Cwd, Exe string
				CUDA              int
			}
			if json.Unmarshal(spec.ConfigJSON, &cfg) != nil || cfg.Backend != tc.backend || cfg.CUDA != tc.cuda || cfg.Cwd != "/engine" || cfg.Exe != "/engine/strata" || (tc.cuda == 0 && strings.Contains(string(spec.ConfigJSON), `"cuda"`)) {
				t.Fatalf("bad config: %s", spec.ConfigJSON)
			}
			root := "/engine"
			if tc.backend == "metal" {
				root += "/control"
			}
			if spec.WorkDir != root || spec.Executable != root+"/python/bin/python3.12" {
				t.Fatalf("control paths: %s %s", spec.WorkDir, spec.Executable)
			}
		})
	}
}
