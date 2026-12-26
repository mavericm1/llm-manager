package app

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

func endpointFixture(t *testing.T, fields map[string]any) string {
	t.Helper()
	data := binary.LittleEndian.AppendUint32([]byte("GGUF"), 3)
	data = binary.LittleEndian.AppendUint64(data, 1)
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
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path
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
