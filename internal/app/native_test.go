package app

import (
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/ikllama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
	"github.com/mavericm1/llm-manager/internal/router"
)

// These expectations follow the pinned route registrations in
// docs/engine-native-matrix.md. Keep the version gaps deliberate.
func TestReviewedNativeAPIs(t *testing.T) {
	ls := llama.NewAdapter(nil)
	for _, tc := range []struct {
		adapter  adapters.Adapter
		name     string
		versions []string
	}{
		{ls, "llama.cpp", []string{
			"b13449-r1", "b13494-r1", "b13665-r1", "b13673-r1", "b13675-r1", "b13676-r1",
			"b13677-r1", "b13678-r1", "b13679-r1", "b13680-r1", "b13681-r1",
			"b13682-r1", "b13683-r1",
		}},
		{ls, "prism-llama.cpp", []string{
			"prism-b10831-9d9efea-r1", "prism-b12128-d7b2896-r1", "prism-b12178-03ec600-r1",
			"prism-b12220-41c86f7-r1", "prism-b12232-f702476-r1", "prism-b12303-ba8becb-r1",
			"prism-b12335-2a9effa-r1", "prism-b12368-cefef7c-r1", "prism-b12387-38ae4ab-r1",
			"prism-b12389-d9963a7-r1",
		}},
		{ls, "llamAmpere", []string{"v0.9.2.4-r1", "v0.9.3-r1", "v0.9.3.2-r1"}},
		{ls, "llama-cpp-turboquant", []string{"tqp-v0.3.0-r1", "tqp-v0.4.0-r1"}},
		{ikllama.NewAdapter(nil), "ik_llama.cpp", []string{"main-d3d432da-r1"}},
		{mistralrs.NewAdapter(nil), "mistral.rs", []string{"v0.9.4-r1", "v0.9.5-r1"}},
		{seppia.NewAdapter(nil), "seppia", []string{"v0.8.2-r1", "v0.8.3-r1", "v0.8.5-r1"}},
		{vllm.Adapter{}, "vllm", []string{"v0.34.0-r1", "v0.35.0-r1", "v0.35.0-r2"}},
	} {
		for _, version := range tc.versions {
			t.Run(tc.name+"/"+version, func(t *testing.T) {
				w := adapters.Workload{Engine: adapters.EngineRef{
					Name: tc.name, Version: version, Adapter: tc.adapter.Name(), AdapterVersion: 1,
					Origin: adapters.OriginPrebuiltUpstream, Linkage: adapters.LinkagePrebuiltUpstream,
				}}
				if tc.name == "vllm" {
					w.Engine.Linkage = "managed-python"
				}
				if got := nativeAPIs(tc.adapter, w); got != router.Responses|router.Messages|router.CountTokens {
					t.Fatalf("native API set = %b, expected all three routes", got)
				}
				w.Engine.Version += "-unverified"
				if got := nativeAPIs(tc.adapter, w); got != 0 {
					t.Fatalf("unverified release advertised %b", got)
				}
			})
		}
	}
}

func TestNativeAPIsRequireCompatibleWorkload(t *testing.T) {
	ls := llama.NewAdapter(nil)
	for _, tc := range []struct {
		adapter       adapters.Adapter
		name, version string
	}{
		{ls, "llama.cpp", "b13674-r1"},
		{ls, "llama.cpp", "b13683-r2"},
		{ls, "llamAmpere", "b13683-r1"},
		{ls, "llamAmpere", "v0.9.3.2-r2"},
		{seppia.NewAdapter(nil), "seppia", "v0.8.5-r2"},
		{ls, "prism-llama.cpp", "b13683-r1"},
		{ls, "llama-cpp-turboquant", "v0.9.3-r1"},
		{ls, "unreviewed-fork", "b13683-r1"},
		{sdcpp.NewAdapter(nil), "stable-diffusion.cpp", "master-1300-43c763e-r1"},
		{vllm.Adapter{}, "vllm", "v0.35.0-r1"}, // wrong linkage
	} {
		w := adapters.Workload{Engine: adapters.EngineRef{
			Name: tc.name, Version: tc.version, Adapter: tc.adapter.Name(), AdapterVersion: 1,
			Origin: adapters.OriginRegistry, Linkage: adapters.LinkageFullyStatic,
		}}
		if got := nativeAPIs(tc.adapter, w); got != 0 {
			t.Errorf("%s/%s advertised %b", tc.name, tc.version, got)
		}
	}
	base := adapters.Workload{Engine: adapters.EngineRef{
		Name: "llama.cpp", Version: "b13449-r1", Adapter: ls.Name(), AdapterVersion: 1, Origin: adapters.OriginLocalBuild,
	}}
	if got := nativeAPIs(ls, base); got != router.AllNativeAPIs {
		t.Fatalf("reviewed local build advertised %b", got)
	}
	for name, change := range map[string]func(*adapters.Workload){
		"external":         func(w *adapters.Workload) { w.Engine.Origin = adapters.OriginExternal },
		"adapter mismatch": func(w *adapters.Workload) { w.Engine.Adapter = "sd-server" },
		"adapter revision": func(w *adapters.Workload) { w.Engine.AdapterVersion++ },
		"embedding model":  func(w *adapters.Workload) { w.Options.Embeddings = true },
		"embedding flag":   func(w *adapters.Workload) { w.Options.ExtraArgs = []string{"--embeddings"} },
		"reranking":        func(w *adapters.Workload) { w.Options.ExtraArgs = []string{"--rerank"} },
		"changed paths":    func(w *adapters.Workload) { w.Options.ExtraArgs = []string{"--api-prefix=/other"} },
	} {
		w := base
		change(&w)
		if got := nativeAPIs(ls, w); got != 0 {
			t.Errorf("%s advertised %b", name, got)
		}
	}
}

func TestForwardCompatibleLlamaBuild(t *testing.T) {
	a := llama.NewAdapter(nil)
	for _, version := range []string{"b13684-r1", "b13721-r1", "b100000-r1"} {
		for _, origin := range []string{adapters.OriginRegistry, adapters.OriginPrebuiltUpstream} {
			w := adapters.Workload{Engine: adapters.EngineRef{Name: "llama.cpp", Version: version, Adapter: a.Name(), AdapterVersion: 1, Origin: origin}}
			if got := nativeAPIs(a, w); got != router.AllNativeAPIs {
				t.Errorf("%s %s got %b", version, origin, got)
			}
			w.Options.Embeddings = true
			if got := nativeAPIs(a, w); got != 0 {
				t.Errorf("embedding mode advertised %b", got)
			}
		}
	}
	for _, version := range []string{"b13674-r1", "b13683-r2", "b13721", "b13721-r0", "b13721-r2", "b013721-r1", "b+13721-r1", "b13721-rc1-r1", "b13721-r1-custom", "b4294967296-r1"} {
		e := adapters.EngineRef{Name: "llama.cpp", Version: version, Adapter: a.Name(), AdapterVersion: 1, Origin: adapters.OriginRegistry}
		if got := compatibleAPIs(a, e); got != 0 {
			t.Errorf("unexpected version %s advertised %b", version, got)
		}
	}
	for _, origin := range []string{"", adapters.OriginExternal, adapters.OriginLocalBuild} {
		e := adapters.EngineRef{Name: "llama.cpp", Version: "b13721-r1", Adapter: a.Name(), AdapterVersion: 1, Origin: origin}
		if got := compatibleAPIs(a, e); got != 0 {
			t.Errorf("unexpected origin %s advertised %b", origin, got)
		}
	}
}
