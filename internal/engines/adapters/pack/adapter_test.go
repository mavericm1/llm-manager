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
