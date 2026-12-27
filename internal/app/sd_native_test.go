package app

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestSDNativeAPIs(t *testing.T) {
	const header = `{
		"model.diffusion_model.input_blocks.0.0.weight":{"shape":[320,4,3,3]},
		"cond_stage_model.transformer.text_model.embeddings.token_embedding.weight":{"shape":[49408,768]},
		"first_stage_model.encoder.conv_in.weight":{"shape":[128,3,3,3]},
		"first_stage_model.decoder.conv_out.weight":{"shape":[3,128,3,3]}
	}`
	// Only the header matters at catalog resolution. Store import validates
	// the payload and offsets independently.
	checkpoint := func(h string) string {
		t.Helper()
		path := filepath.Join(t.TempDir(), "model.safetensors")
		data := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
		if err := os.WriteFile(path, append(data, h...), 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	path := checkpoint(header)
	w := adapters.Workload{
		Engine: adapters.EngineRef{
			Name: "stable-diffusion.cpp", Variant: "prebuilt-cpu", Backend: "cpu",
			Adapter: "sd-server", AdapterVersion: 1, Version: "master-1300-43c763e-r1",
			Origin: adapters.OriginPrebuiltUpstream, Linkage: adapters.LinkagePrebuiltUpstream,
		},
		ModelSet: store.ModelSet{Format: "safetensors"},
		Members:  []adapters.ResolvedMember{{Role: adapters.RoleWeights, AbsPath: path}},
	}
	for _, build := range []struct{ version, backend, variant string }{
		{"master-1300-43c763e-r1", "cpu", "prebuilt-cpu"},
		{"master-1298-20c6e04-r1", "metal", "prebuilt-metal-master-1298-20c6e04"},
		{"master-1288-addada6-r1", "vulkan", "prebuilt-vulkan"},
		{"master-1288-addada6-r1", "rocm", "prebuilt-rocm-master-1288"},
	} {
		candidate := w
		candidate.Engine.Version, candidate.Engine.Backend, candidate.Engine.Variant = build.version, build.backend, build.variant
		entry := router.CatalogEntry{Workload: candidate}
		resolveAdditionalAPIs(&entry, gguf.ParseFile)
		if got := entry.NativeAPIs; got != router.Txt2Img|router.Img2Img {
			t.Errorf("%s %s image API set = %b", build.version, build.variant, got)
		}
	}
	for name, change := range map[string]func(*adapters.Workload){
		"external":         func(w *adapters.Workload) { w.Engine.Origin = adapters.OriginExternal },
		"unknown build":    func(w *adapters.Workload) { w.Engine.Version = "master-1296-deadbee-r1" },
		"unknown revision": func(w *adapters.Workload) { w.Engine.Version = "master-1300-43c763e-r2" },
		"wrong adapter":    func(w *adapters.Workload) { w.Engine.Adapter = "llama-server" },
		"unknown variant":  func(w *adapters.Workload) { w.Engine.Variant = "prebuilt-custom" },
		"extra args":       func(w *adapters.Workload) { w.Options.ExtraArgs = []string{"--model", "other"} },
		"missing":          func(w *adapters.Workload) { w.Members = nil },
		"other workload":   func(w *adapters.Workload) { w.Members[0].AbsPath = checkpoint(`{"model.layers":{}}`) },
		"missing encoder": func(w *adapters.Workload) {
			w.Members[0].AbsPath = checkpoint(strings.Replace(header, "cond_stage_model", "missing", 1))
		},
		"inpainting": func(w *adapters.Workload) {
			w.Members[0].AbsPath = checkpoint(strings.Replace(header, "320,4", "320,9", 1))
		},
	} {
		t.Run(name, func(t *testing.T) {
			other := w
			other.Members = append([]adapters.ResolvedMember(nil), w.Members...)
			change(&other)
			if got := sdNativeAPIs(other); got != 0 {
				t.Errorf("unexpected APIs %b", got)
			}
		})
	}
}
