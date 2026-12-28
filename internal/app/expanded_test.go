package app

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

func endpointFixture(t *testing.T, fields map[string]any, tensors ...string) string {
	t.Helper()
	data := binary.LittleEndian.AppendUint32([]byte("GGUF"), 3)
	data = binary.LittleEndian.AppendUint64(data, uint64(max(1, len(tensors))))
	data = binary.LittleEndian.AppendUint64(data, uint64(len(fields)))
	add := func(s string) {
		data = binary.LittleEndian.AppendUint64(data, uint64(len(s)))
		data = append(data, s...)
	}
	for k, v := range fields {
		add(k)
		switch val := v.(type) {
		case string:
			data = binary.LittleEndian.AppendUint32(data, gguf.TypeString)
			add(val)
		case uint32:
			data = binary.LittleEndian.AppendUint32(data, gguf.TypeUInt32)
			data = binary.LittleEndian.AppendUint32(data, val)
		case []string:
			data = binary.LittleEndian.AppendUint32(data, gguf.TypeArray)
			data = binary.LittleEndian.AppendUint32(data, gguf.TypeString)
			data = binary.LittleEndian.AppendUint64(data, uint64(len(val)))
			for _, item := range val {
				add(item)
			}
		case bool:
			data = binary.LittleEndian.AppendUint32(data, gguf.TypeBool)
			if val {
				data = append(data, 1)
			} else {
				data = append(data, 0)
			}
		default:
			t.Fatalf("unsupported fixture field %s", k)
		}
	}
	for i, name := range tensors {
		add(name)
		data = binary.LittleEndian.AppendUint32(data, 1) // dimensions
		data = binary.LittleEndian.AppendUint64(data, 8)
		data = binary.LittleEndian.AppendUint32(data, 0) // F32
		data = binary.LittleEndian.AppendUint64(data, uint64(i)*32)
	}
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestEmbeddedMTPRequiresPredictionBlock(t *testing.T) {
	svc, _, set := newTestExternalService(t)
	set.Metadata.Architecture = "qwen4exp"
	fields := map[string]any{
		"general.architecture":          "qwen4exp",
		"qwen4exp.block_count":          uint32(41),
		"qwen4exp.nextn_predict_layers": uint32(1),
	}
	base := "blk.39.attn_norm.weight"
	stripped := endpointFixture(t, fields, base)
	complete := endpointFixture(t, fields, base, "blk.40.nextn.eh_proj.weight")
	w := adapters.Workload{
		Engine:   adapters.EngineRef{Name: "llama.cpp", Adapter: llama.AdapterName, AdapterVersion: 1, Origin: adapters.OriginRegistry},
		ModelSet: set,
		Members:  []adapters.ResolvedMember{{Role: adapters.RoleWeights, AbsPath: stripped}},
	}
	w.Options.ExtraArgs = []string{"--spec-type", "draft-mtp", "--spec-draft-n-max", "2"}
	t.Run("catalog checks share a parsed header", func(t *testing.T) {
		current := endpointFixture(t, fields, base, "blk.40.nextn.eh_proj.weight")
		batched := svc.withBatch()
		read := batched.batch.headers.read
		entry := router.CatalogEntry{Workload: w}
		entry.Workload.Members = []adapters.ResolvedMember{{Role: adapters.RoleWeights, AbsPath: current}}
		if err := batched.validateWorkloadCapabilities(entry.Workload, read); err != nil {
			t.Fatal(err)
		}
		first := batched.batch.headers[current].header
		resolveAdditionalAPIs(&entry, read)
		if first == nil || batched.batch.headers[current].header != first {
			t.Fatal("MTP and endpoint checks did not reuse the same header")
		}
		if err := os.Rename(endpointFixture(t, fields, base), current); err != nil {
			t.Fatal(err)
		}
		if err := batched.validateWorkloadCapabilities(entry.Workload, read); err == nil || !strings.Contains(err.Error(), "--spec-type none") {
			t.Fatalf("reused a header after replacement: %v", err)
		}
	})
	var mismatch *adapters.ModelMismatchError
	if err := svc.validateWorkloadCapabilities(w, gguf.ParseFile); !errors.As(err, &mismatch) || !strings.Contains(err.Error(), "--spec-type none") {
		t.Fatalf("expected an actionable embedded MTP mismatch, got %v", err)
	}
	for _, tc := range []struct {
		name, path string
		args       []string
	}{
		{"no speculation flags", stripped, nil},
		{"disabled", stripped, []string{"--spec-type", "none"}},
		{"separate draft", stripped, []string{"--spec-type=draft-mtp", "-md", complete}},
		{"prediction block present", complete, []string{"--spec-type=draft-mtp"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w.Members[0].AbsPath = tc.path
			w.Options.ExtraArgs = tc.args
			if err := svc.validateWorkloadCapabilities(w, gguf.ParseFile); err != nil {
				t.Fatalf("unexpected rejection for %q: %v", tc.args, err)
			}
		})
	}
}

func TestExtendedCatalogCapabilities(t *testing.T) {
	a := llama.NewAdapter(nil)
	resolve := func(version, arch, path, projector string, args ...string) router.CatalogEntry {
		w := adapters.Workload{PublicModelID: "sample", Engine: adapters.EngineRef{Name: "llama.cpp", Adapter: a.Name(), AdapterVersion: 1, Version: version, Origin: adapters.OriginRegistry},
			ModelSet: store.ModelSet{Format: "gguf", Metadata: store.GGUFMetadata{Architecture: arch}},
			Members:  []adapters.ResolvedMember{{Role: adapters.RoleWeights, AbsPath: path}}, Options: adapters.RuntimeOptions{ExtraArgs: args}}
		if projector != "" {
			w.Members = append(w.Members, adapters.ResolvedMember{Role: adapters.RoleMMProj, AbsPath: projector})
		}
		e := router.CatalogEntry{PublicID: w.PublicModelID, Provisioned: true, Workload: w, Adapter: a, Capabilities: a.Capabilities(w.Engine), NativeAPIs: nativeAPIs(a, w)}
		resolveAdditionalAPIs(&e, gguf.ParseFile)
		return e
	}
	rank := endpointFixture(t, map[string]any{"general.architecture": "qwen3", "qwen3.pooling_type": uint32(4)})
	generation := endpointFixture(t, map[string]any{"general.architecture": "qwen3"})
	fim := endpointFixture(t, map[string]any{
		"general.architecture": "qwen3", "tokenizer.ggml.tokens": []string{"prefix", "suffix", "middle"},
		"tokenizer.ggml.fim_pre_token_id": uint32(0), "tokenizer.ggml.fim_suf_token_id": uint32(1), "tokenizer.ggml.fim_mid_token_id": uint32(2),
	})
	for _, tc := range []struct {
		path string
		args []string
		want router.NativeAPIs
	}{
		{generation, nil, router.AllNativeAPIs | router.LlamaCompletion},
		{fim, nil, router.AllNativeAPIs | router.LlamaCompletion | router.LlamaInfill},
		{fim, []string{"--api-prefix=/custom"}, 0},
		{fim, []string{"--no-endpoint-completion"}, 0},
	} {
		if got := resolve("b13721-r1", "qwen3", tc.path, "", tc.args...).NativeAPIs; got != tc.want {
			t.Errorf("new build with %v advertised %b, want %b", tc.args, got, tc.want)
		}
	}
	for _, test := range []struct {
		version, path, flag string
		want                bool
	}{
		{"b13683-r1", rank, "--rerank", true}, {"b13449-r1", rank, "--reranking", true},
		{"b13721-r1", rank, "--rerank", true}, {"b13721-r1", generation, "--rerank", false},
		{"b13674-r1", rank, "--reranking", false}, {"b13683-r1", rank, "--embeddings", false}, {"b13683-r1", generation, "--rerank", false},
	} {
		e := resolve(test.version, "qwen3", test.path, "", test.flag)
		var want []string
		if test.want {
			want = []string{"/v1/rerank", "/rerank", "/reranking", "/v1/reranking"}
		}
		if paths := e.InferenceEndpoints(); !slices.Equal(paths, want) {
			t.Errorf("unexpected ranking routes %v for %+v", paths, test)
		}
	}
	audio := endpointFixture(t, map[string]any{"general.architecture": "lfm3"})
	input := endpointFixture(t, map[string]any{"general.architecture": "clip", "clip.has_audio_encoder": true, "clip.audio.projector_type": "lfm3a"})
	output := endpointFixture(t, map[string]any{"general.architecture": "clip", "clip.has_gen_audio_encoder": true, "clip.gen.audio.projector_type": "lfm3a_gen"})
	image := endpointFixture(t, map[string]any{"general.architecture": "clip", "clip.has_vision_encoder": true})
	for _, test := range []struct {
		version, proj string
		want          router.NativeAPIs
	}{
		{"b13449-r1", input, router.Transcription | router.Realtime}, {"b13683-r1", output, router.Speech}, {"b13674-r1", input, 0}, {"b13449-r1", image, 0}, {"b13449-r1", "", 0},
		{"b13721-r1", input, router.Transcription | router.Realtime}, {"b13721-r1", image, 0},
	} {
		e := resolve(test.version, "lfm3", audio, test.proj)
		if got := e.NativeAPIs & (router.Transcription | router.Realtime | router.Speech); got != test.want {
			t.Errorf("%s: got %b want %b", test.version, got, test.want)
		}
	}
}

func TestVideoInputRequiresReviewedBuildAndVisionProjector(t *testing.T) {
	a := llama.NewAdapter(nil)
	weights := endpointFixture(t, map[string]any{"general.architecture": "sample"})
	image := endpointFixture(t, map[string]any{"general.architecture": "clip", "clip.has_vision_encoder": true})
	audio := endpointFixture(t, map[string]any{"general.architecture": "clip", "clip.has_audio_encoder": true})
	unknown := endpointFixture(t, map[string]any{"general.architecture": "clip"})
	for _, tc := range []struct {
		name, version, projector string
		args                     []string
		want                     bool
	}{
		{"llamAmpere", "v0.9.4-r1", image, []string{"--video-ffmpeg-dir", "/bin"}, true},
		{"llamAmpere", "v0.9.3.2-r1", image, nil, true},
		{"llama.cpp", "b13449-r1", image, nil, true},
		{"llama.cpp", "b13741-r1", image, nil, true},
		{"llama.cpp", "b13741-r2", image, nil, false},
		{"llamAmpere", "v0.9.4-r2", image, nil, false},
		{"seppia", "v0.8.6-r1", image, nil, false},
		{"prism-llama.cpp", "prism-b12389-d9963a7-r1", image, nil, false},
		{"llama.cpp", "b13741-r1", audio, nil, false},
		{"llama.cpp", "b13741-r1", unknown, nil, false},
		{"llama.cpp", "b13741-r1", image, []string{"--mmproj", image}, true},
		{"llama.cpp", "b13741-r1", image, []string{"-mm", "other.gguf"}, false},
		{"llama.cpp", "b13741-r1", image, []string{"--no-mmproj"}, false},
		{"llama.cpp", "b13741-r1", image, []string{"--mmproj=other.gguf"}, false},
		{"llama.cpp", "b13741-r1", image, []string{"--embeddings"}, false},
		{"llama.cpp", "b13741-r1", image, []string{"--rerank"}, false},
	} {
		var adapter adapters.Adapter = a
		if tc.name == "seppia" {
			adapter = seppia.NewAdapter(nil)
		}
		w := adapters.Workload{
			Engine:   adapters.EngineRef{Name: tc.name, Version: tc.version, Adapter: adapter.Name(), AdapterVersion: 1, Origin: adapters.OriginPrebuiltUpstream},
			ModelSet: store.ModelSet{Format: "gguf", Metadata: store.GGUFMetadata{Architecture: "sample"}},
			Members:  []adapters.ResolvedMember{{Role: adapters.RoleWeights, AbsPath: weights}, {Role: adapters.RoleMMProj, AbsPath: tc.projector}},
			Options:  adapters.RuntimeOptions{Vision: true, ExtraArgs: tc.args},
		}
		e := router.CatalogEntry{Provisioned: true, Workload: w, Adapter: adapter, Capabilities: adapter.Capabilities(w.Engine), NativeAPIs: nativeAPIs(adapter, w), EmbeddingMode: embeddingMode(w)}
		resolveAdditionalAPIs(&e, gguf.ParseFile)
		if e.VideoInput != tc.want {
			t.Errorf("%s %s args=%v projector=%s: video = %v, want %v", tc.name, tc.version, tc.args, tc.projector, e.VideoInput, tc.want)
		}
		if tc.version == "v0.9.4-r1" && e.NativeAPIs != 0 {
			t.Errorf("video enabled unrelated routes: %b", e.NativeAPIs)
		}
	}
}

func TestVideoInputBuildOriginsAndModelRoles(t *testing.T) {
	a := llama.NewAdapter(nil)
	image := endpointFixture(t, map[string]any{"general.architecture": "clip", "clip.has_vision_encoder": true})
	generation := endpointFixture(t, map[string]any{"general.architecture": "sample"})
	ranker := endpointFixture(t, map[string]any{"general.architecture": "sample", "sample.pooling_type": uint32(4)})
	decision := endpointFixture(t, map[string]any{"general.architecture": "sample", "sample.decision.type": "sample"})
	for _, tc := range []struct {
		name, origin, version, weights string
		want                           bool
	}{
		{"reviewed local", adapters.OriginLocalBuild, "b13449-r1", generation, true},
		{"external", adapters.OriginExternal, "b13449-r1", generation, false},
		{"newer local", adapters.OriginLocalBuild, "b13741-r1", generation, false},
		{"newer registry", adapters.OriginRegistry, "b13741-r1", generation, true},
		{"ranker", adapters.OriginRegistry, "b13741-r1", ranker, false},
		{"decision", adapters.OriginRegistry, "b13741-r1", decision, false},
	} {
		w := adapters.Workload{
			Engine:   adapters.EngineRef{Name: "llama.cpp", Adapter: a.Name(), AdapterVersion: 1, Version: tc.version, Origin: tc.origin},
			ModelSet: store.ModelSet{Format: "gguf", Metadata: store.GGUFMetadata{Architecture: "sample"}},
			Members:  []adapters.ResolvedMember{{Role: adapters.RoleWeights, AbsPath: tc.weights}, {Role: adapters.RoleMMProj, AbsPath: image}},
		}
		e := router.CatalogEntry{Provisioned: true, Workload: w, Adapter: a, Capabilities: a.Capabilities(w.Engine), NativeAPIs: nativeAPIs(a, w)}
		resolveAdditionalAPIs(&e, gguf.ParseFile)
		if e.VideoInput != tc.want {
			t.Errorf("%s: video = %v, want %v", tc.name, e.VideoInput, tc.want)
		}
	}
}
