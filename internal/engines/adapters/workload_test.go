package adapters

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

// hex64 returns a deterministic 64-char lowercase hex digest from a seed.
func hex64(seed byte) string {
	const digits = "0123456789abcdef"
	out := make([]byte, 64)
	for i := range out {
		out[i] = digits[(int(seed)+i*7)%16]
	}
	return string(out)
}

// testWorkload returns a minimal valid workload (single GGUF, CPU engine).
func testWorkload() Workload {
	return Workload{
		ID: "test-workload",
		ModelSet: store.ModelSet{
			SetDigest: hex64(0xAA),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/models/test",
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []ResolvedMember{{
			Role:         RoleWeights,
			RelativePath: "test-model.gguf",
			AbsPath:      "/models/test/test-model.gguf",
			Size:         1024,
			SHA256:       hex64(0x11),
		}},
		Engine: EngineRef{
			Digest:           hex64(0xBB),
			ExecutableSHA256: hex64(0xCC),
			ExecutablePath:   "/engines/llama.cpp/cpu-generic/b1/llama-server",
			Name:             "llama.cpp",
			Variant:          "cpu-generic",
			Version:          "b1-r1",
			Adapter:          "llama-server",
			AdapterVersion:   1,
			Backend:          "cpu",
			Linkage:          LinkageFullyStatic,
			Origin:           OriginRegistry,
			Features:         []string{"chat"},
		},
		PublicModelID: "test:model",
	}
}

func TestWorkloadValidate_Valid(t *testing.T) {
	w := testWorkload()
	if err := w.Validate(); err != nil {
		t.Fatalf("valid workload rejected: %v", err)
	}
}

// TestWorkloadValidate_PrebuiltUpstream covers the owner-approved Option 1
// amendment (ARCHITECTURE.md §5): a workload whose engine was installed
// directly from a verified official upstream release (origin AND linkage
// "prebuilt-upstream") validates, for every backend.
func TestWorkloadValidate_PrebuiltUpstream(t *testing.T) {
	for _, backend := range []string{"cpu", "cuda", "vulkan"} {
		t.Run(backend, func(t *testing.T) {
			w := testWorkload()
			w.Engine.Origin = OriginPrebuiltUpstream
			w.Engine.Linkage = LinkagePrebuiltUpstream
			w.Engine.Backend = backend
			if err := w.Validate(); err != nil {
				t.Fatalf("prebuilt-upstream workload (%s) rejected: %v", backend, err)
			}
		})
	}
	// A prebuilt-upstream origin still requires a real backend (it is not
	// an external binary): an empty backend must be rejected.
	w := testWorkload()
	w.Engine.Origin = OriginPrebuiltUpstream
	w.Engine.Linkage = LinkagePrebuiltUpstream
	w.Engine.Backend = ""
	if err := w.Validate(); err == nil {
		t.Fatal("prebuilt-upstream engine with empty backend accepted, want error")
	}
}

func TestWorkloadValidate_Invalid(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Workload)
	}{
		{"empty id", func(w *Workload) { w.ID = "" }},
		{"bad set digest", func(w *Workload) { w.ModelSet.SetDigest = "nothex" }},
		{"empty engine name", func(w *Workload) { w.Engine.Name = "" }},
		{"bad engine digest", func(w *Workload) { w.Engine.Digest = "ZZ" + strings.Repeat("a", 62) }},
		{"bad executable sha", func(w *Workload) { w.Engine.ExecutableSHA256 = "short" }},
		{"relative executable path", func(w *Workload) { w.Engine.ExecutablePath = "rel/llama-server" }},
		{"non-canonical executable path", func(w *Workload) { w.Engine.ExecutablePath = "/engines/../llama-server" }},
		{"executable path with control char", func(w *Workload) { w.Engine.ExecutablePath = "/engines/\x01llama-server" }},
		{"empty adapter", func(w *Workload) { w.Engine.Adapter = "" }},
		{"zero adapter version", func(w *Workload) { w.Engine.AdapterVersion = 0 }},
		{"bad origin", func(w *Workload) { w.Engine.Origin = "mystery" }},
		{"bad linkage", func(w *Workload) { w.Engine.Linkage = "dynamic" }},
		{"bad backend for registry origin", func(w *Workload) { w.Engine.Backend = "opencl" }},
		{"empty backend allowed for external", func(w *Workload) {
			w.Engine.Origin = OriginExternal
			w.Engine.Linkage = LinkageExternal
			w.Engine.Backend = ""
		}},
		{"no members", func(w *Workload) { w.Members = nil }},
		{"invalid member role", func(w *Workload) { w.Members[0].Role = "blob" }},
		{"absolute relative path", func(w *Workload) { w.Members[0].RelativePath = "/abs/model.gguf" }},
		{"traversal relative path", func(w *Workload) { w.Members[0].RelativePath = "../escape.gguf" }},
		{"double-slash relative path", func(w *Workload) { w.Members[0].RelativePath = "a//b.gguf" }},
		{"backslash relative path", func(w *Workload) { w.Members[0].RelativePath = `a\b.gguf` }},
		{"relative abs path", func(w *Workload) { w.Members[0].AbsPath = "models/test.gguf" }},
		{"negative member size", func(w *Workload) { w.Members[0].Size = -1 }},
		{"bad member sha256", func(w *Workload) { w.Members[0].SHA256 = "abc" }},
		{"duplicate members", func(w *Workload) {
			w.Members = append(w.Members, w.Members[0])
		}},
		{"negative context size", func(w *Workload) { w.Options.ContextSize = -1 }},
		{"negative threads", func(w *Workload) { w.Options.Threads = -1 }},
		{"gpu layers below -1", func(w *Workload) { v := -2; w.Options.GPULayers = &v }},
		{"negative parallel slots", func(w *Workload) { w.Options.ParallelSlots = -1 }},
		{"negative batch size", func(w *Workload) { w.Options.BatchSize = -1 }},
		{"kv cache type with control char", func(w *Workload) { w.Options.KVCacheTypeK = "q8\n_0" }},
		{"extra arg with NUL byte", func(w *Workload) { w.Options.ExtraArgs = []string{"--bad\x00arg"} }},
		{"vision without mmproj", func(w *Workload) { w.Options.Vision = true }},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			w := testWorkload()
			tc.mutate(&w)
			err := w.Validate()
			if tc.name == "empty backend allowed for external" {
				if err != nil {
					t.Fatalf("external engine with empty backend must validate: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatal("invalid workload accepted")
			}
		})
	}
}

func TestPrimaryWeightsPath(t *testing.T) {
	t.Run("single gguf", func(t *testing.T) {
		w := testWorkload()
		got, err := w.PrimaryWeightsPath()
		if err != nil {
			t.Fatalf("PrimaryWeightsPath: %v", err)
		}
		if got != "/models/test/test-model.gguf" {
			t.Errorf("got %q, want the single weights path", got)
		}
	})

	t.Run("split 00001-of-00004", func(t *testing.T) {
		w := testWorkload()
		w.Members = []ResolvedMember{
			{Role: RoleWeightsShard, RelativePath: "m-00002-of-00004.gguf", AbsPath: "/models/test/m-00002-of-00004.gguf", Size: 1, SHA256: hex64(2)},
			{Role: RoleWeightsShard, RelativePath: "m-00001-of-00004.gguf", AbsPath: "/models/test/m-00001-of-00004.gguf", Size: 1, SHA256: hex64(1)},
			{Role: RoleWeightsShard, RelativePath: "m-00004-of-00004.gguf", AbsPath: "/models/test/m-00004-of-00004.gguf", Size: 1, SHA256: hex64(4)},
			{Role: RoleWeightsShard, RelativePath: "m-00003-of-00004.gguf", AbsPath: "/models/test/m-00003-of-00004.gguf", Size: 1, SHA256: hex64(3)},
		}
		got, err := w.PrimaryWeightsPath()
		if err != nil {
			t.Fatalf("PrimaryWeightsPath: %v", err)
		}
		if got != "/models/test/m-00001-of-00004.gguf" {
			t.Errorf("got %q, want the 00001 first shard regardless of member order", got)
		}
	})

	t.Run("missing first shard", func(t *testing.T) {
		w := testWorkload()
		w.Members = []ResolvedMember{
			{Role: RoleWeightsShard, RelativePath: "m-00002-of-00004.gguf", AbsPath: "/models/test/m-00002-of-00004.gguf", Size: 1, SHA256: hex64(2)},
		}
		if _, err := w.PrimaryWeightsPath(); err == nil {
			t.Fatal("expected error for split set without 00001 shard")
		}
	})

	t.Run("malformed shard name", func(t *testing.T) {
		w := testWorkload()
		w.Members = []ResolvedMember{
			{Role: RoleWeightsShard, RelativePath: "m-1-of-4.gguf", AbsPath: "/models/test/m-1-of-4.gguf", Size: 1, SHA256: hex64(2)},
		}
		if _, err := w.PrimaryWeightsPath(); err == nil {
			t.Fatal("expected error for malformed shard naming")
		}
	})

	t.Run("no weights", func(t *testing.T) {
		w := testWorkload()
		w.Members = []ResolvedMember{
			{Role: RoleMMProj, RelativePath: "mmproj.gguf", AbsPath: "/models/test/mmproj.gguf", Size: 1, SHA256: hex64(2)},
		}
		if _, err := w.PrimaryWeightsPath(); err == nil {
			t.Fatal("expected error for workload without weights")
		}
	})

	t.Run("multiple single-weight members", func(t *testing.T) {
		w := testWorkload()
		w.Members = append(w.Members, ResolvedMember{
			Role: RoleWeights, RelativePath: "second.gguf", AbsPath: "/models/test/second.gguf", Size: 1, SHA256: hex64(9),
		})
		if _, err := w.PrimaryWeightsPath(); err == nil {
			t.Fatal("expected error for multiple weights members")
		}
	})
}

func TestMMProjPath(t *testing.T) {
	w := testWorkload()
	if _, ok := w.MMProjPath(); ok {
		t.Fatal("MMProjPath found a projector in a non-vision workload")
	}
	w.Members = append(w.Members, ResolvedMember{
		Role: RoleMMProj, RelativePath: "mmproj.gguf", AbsPath: "/models/test/mmproj.gguf", Size: 1, SHA256: hex64(2),
	})
	got, ok := w.MMProjPath()
	if !ok {
		t.Fatal("MMProjPath did not find the projector")
	}
	if got != "/models/test/mmproj.gguf" {
		t.Errorf("MMProjPath = %q, want the projector path", got)
	}
}

func TestResidencyKeyDeterminism(t *testing.T) {
	w := testWorkload()
	first := w.ResidencyKey()
	second := w.ResidencyKey()
	if first != second {
		t.Fatalf("ResidencyKey not deterministic: %q then %q", first, second)
	}
	if len(first) != 64 {
		t.Fatalf("ResidencyKey %q is not 64 chars", first)
	}
	// A structurally equal but separately constructed workload must match.
	same := testWorkload()
	if same.ResidencyKey() != first {
		t.Fatalf("equal workloads produced different keys: %q vs %q", same.ResidencyKey(), first)
	}
	// Member ordering/content must not matter for the key: it covers the
	// set digest, engine and options — not the resolved-member list.
	reordered := testWorkload()
	reordered.Members = []ResolvedMember{
		{Role: RoleMMProj, RelativePath: "mmproj.gguf", AbsPath: "/models/test/mmproj.gguf", Size: 1, SHA256: hex64(2)},
		reordered.Members[0],
	}
	if reordered.ResidencyKey() != first {
		t.Fatalf("member changes changed the residency key: %q vs %q", reordered.ResidencyKey(), first)
	}
}

func TestResidencyKeyDistinctness(t *testing.T) {
	base := testWorkload()
	baseKey := base.ResidencyKey()

	mutate := func(name string, fn func(*Workload)) {
		t.Run(name, func(t *testing.T) {
			w := base
			fn(&w)
			if got := w.ResidencyKey(); got == baseKey {
				t.Errorf("mutation %q did not change the residency key", name)
			}
		})
	}

	mutate("set digest", func(w *Workload) { w.ModelSet.SetDigest = hex64(0x01) })
	mutate("engine digest", func(w *Workload) { w.Engine.Digest = hex64(0x02) })
	mutate("executable path", func(w *Workload) { w.Engine.ExecutablePath = "/other/llama-server" })
	mutate("context size", func(w *Workload) { w.Options.ContextSize = 4096 })
	mutate("threads", func(w *Workload) { w.Options.Threads = 4 })
	mutate("parallel slots", func(w *Workload) { w.Options.ParallelSlots = 2 })
	mutate("batch size", func(w *Workload) { w.Options.BatchSize = 256 })
	mutate("kv cache type k", func(w *Workload) { w.Options.KVCacheTypeK = "q8_0" })
	mutate("kv cache type v", func(w *Workload) { w.Options.KVCacheTypeV = "q4_0" })
	mutate("embeddings", func(w *Workload) { w.Options.Embeddings = true })
	mutate("vision", func(w *Workload) {
		w.Options.Vision = true
		w.Members = append(w.Members, ResolvedMember{
			Role: RoleMMProj, RelativePath: "mmproj.gguf", AbsPath: "/models/test/mmproj.gguf", Size: 1, SHA256: hex64(2),
		})
	})
	mutate("extra args", func(w *Workload) { w.Options.ExtraArgs = []string{"--no-mmproj-offload"} })
	mutate("extra arg count", func(w *Workload) { w.Options.ExtraArgs = []string{"--a", "--b"} })

	// Pointer options: nil vs 0 vs -1 vs n must all differ.
	t.Run("gpu layers nil vs explicit", func(t *testing.T) {
		keys := map[string]string{}
		w := base
		keys["nil"] = w.ResidencyKey()
		zero := 0
		w.Options.GPULayers = &zero
		keys["0"] = w.ResidencyKey()
		all := -1
		w.Options.GPULayers = &all
		keys["-1"] = w.ResidencyKey()
		four := 4
		w.Options.GPULayers = &four
		keys["4"] = w.ResidencyKey()
		if len(keys) != 4 {
			t.Fatal("unreachable")
		}
		seen := map[string]bool{}
		for name, k := range keys {
			if seen[k] {
				t.Errorf("gpu_layers %q collides with another setting", name)
			}
			seen[k] = true
		}
		if keys["nil"] != baseKey {
			t.Error("base key mismatch")
		}
	})

	t.Run("flash attention nil vs off vs on", func(t *testing.T) {
		w := base
		unset := w.ResidencyKey()
		off := false
		w.Options.FlashAttention = &off
		offKey := w.ResidencyKey()
		on := true
		w.Options.FlashAttention = &on
		onKey := w.ResidencyKey()
		if unset == offKey || unset == onKey || offKey == onKey {
			t.Errorf("flash attention states collide: unset=%s off=%s on=%s", unset, offKey, onKey)
		}
	})

	// PublicModelID is deliberately excluded from the residency key.
	t.Run("public model id excluded", func(t *testing.T) {
		w := base
		w.PublicModelID = "different:id"
		if w.ResidencyKey() != baseKey {
			t.Error("PublicModelID must not affect the residency key")
		}
	})

	// Extra-args encoding is injective: ["--a"] vs ["--a ", ""] vs ["--a", ""].
	t.Run("extra args injective", func(t *testing.T) {
		seen := map[string]bool{}
		for _, args := range [][]string{
			nil,
			{""},
			{"--a"},
			{"--a", ""},
			{"", "--a"},
			{"--a", "--a"},
		} {
			w := base
			w.Options.ExtraArgs = args
			k := w.ResidencyKey()
			if seen[k] {
				t.Errorf("extra args %q collide with an earlier encoding", args)
			}
			seen[k] = true
		}
	})
}

func TestWorkloadValidate_SafetensorsVisionWithoutMMProj(t *testing.T) {
	// Native safetensors vision workload without mmproj must validate (M8).
	w := testWorkload()
	w.ModelSet.Format = "safetensors"
	w.Members = []ResolvedMember{
		{Role: RoleWeights, RelativePath: "model.safetensors", AbsPath: "/models/vl/model.safetensors", Size: 1024, SHA256: hex64(0x21)},
		{Role: RoleConfig, RelativePath: "config.json", AbsPath: "/models/vl/config.json", Size: 64, SHA256: hex64(0x22)},
	}
	w.Options.Vision = true
	if err := w.Validate(); err != nil {
		t.Fatalf("safetensors vision workload without mmproj rejected: %v", err)
	}

	caps := Capabilities{
		Formats:        []string{"safetensors"},
		SupportsVision: true,
	}
	if err := caps.ValidateWorkload(w); err != nil {
		t.Fatalf("Capabilities.ValidateWorkload rejected safetensors vision without mmproj: %v", err)
	}

	capsNoVision := Capabilities{
		Formats:        []string{"safetensors"},
		SupportsVision: false,
	}
	if err := capsNoVision.ValidateWorkload(w); err == nil {
		t.Fatal("Capabilities.ValidateWorkload accepted safetensors vision on engine without vision support")
	}

	// GGUF vision workload without mmproj must still be rejected.
	gguf := testWorkload()
	gguf.Options.Vision = true
	if err := gguf.Validate(); err == nil {
		t.Fatal("GGUF vision workload without mmproj was unexpectedly accepted")
	}
}
