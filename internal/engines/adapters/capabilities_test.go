package adapters

import (
	"strings"
	"testing"
)

// testCapabilities returns a capable CPU engine record for validation tests.
func testCapabilities() Capabilities {
	return Capabilities{
		Formats:                []string{"gguf"},
		Architectures:          []string{"llama", "qwen2"},
		Backends:               []string{"cpu"},
		Endpoints:              []Endpoint{EndpointHealth, EndpointModels, EndpointChatCompletions, EndpointCompletions},
		SupportsVision:         true,
		SupportsEmbeddings:     true,
		SupportsFlashAttention: true,
		SupportsKVCacheQuant:   true,
		SupportsStreaming:      true,
		SupportsGPULayers:      false, // CPU-only engine
	}
}

func TestCapabilitiesSupportsEndpoint(t *testing.T) {
	c := testCapabilities()
	if !c.SupportsEndpoint(EndpointHealth) {
		t.Error("health endpoint not reported")
	}
	if !c.SupportsEndpoint(EndpointChatCompletions) {
		t.Error("chat completions endpoint not reported")
	}
	if c.SupportsEndpoint(EndpointEmbeddings) {
		t.Error("embeddings endpoint reported despite absence")
	}
}

func TestCapabilitiesSupportsFormat(t *testing.T) {
	c := testCapabilities()
	if !c.SupportsFormat("gguf") {
		t.Error("gguf format not reported")
	}
	if c.SupportsFormat("safetensors") {
		t.Error("safetensors format reported despite absence")
	}
}

func TestValidateWorkload_OK(t *testing.T) {
	w := testWorkload()
	c := testCapabilities()
	if err := c.ValidateWorkload(w); err != nil {
		t.Fatalf("valid workload rejected: %v", err)
	}
}

func TestValidateWorkload_Rejections(t *testing.T) {
	tests := []struct {
		name       string
		mutate     func(*Workload)
		caps       func(Capabilities) Capabilities
		wantErrSub string
	}{
		{
			name:       "unsupported format",
			mutate:     func(w *Workload) { w.ModelSet.Format = "safetensors" },
			caps:       func(c Capabilities) Capabilities { return c },
			wantErrSub: "does not support model format",
		},
		{
			name:       "empty formats list rejects everything",
			mutate:     func(w *Workload) {},
			caps:       func(c Capabilities) Capabilities { c.Formats = nil; return c },
			wantErrSub: "does not support model format",
		},
		{
			name:       "embeddings without support",
			mutate:     func(w *Workload) { w.Options.Embeddings = true },
			caps:       func(c Capabilities) Capabilities { c.SupportsEmbeddings = false; return c },
			wantErrSub: "does not support embeddings",
		},
		{
			name: "vision without support",
			mutate: func(w *Workload) {
				w.Options.Vision = true
				w.Members = append(w.Members, ResolvedMember{
					Role: RoleMMProj, RelativePath: "mmproj.gguf", AbsPath: "/models/test/mmproj.gguf", Size: 1, SHA256: hex64(2),
				})
			},
			caps:       func(c Capabilities) Capabilities { c.SupportsVision = false; return c },
			wantErrSub: "does not support vision",
		},
		{
			name: "vision without mmproj member",
			mutate: func(w *Workload) {
				w.Options.Vision = true
			},
			caps:       func(c Capabilities) Capabilities { return c },
			wantErrSub: "vision workload has no mmproj member",
		},
		{
			name: "flash attention without support",
			mutate: func(w *Workload) {
				on := true
				w.Options.FlashAttention = &on
			},
			caps:       func(c Capabilities) Capabilities { c.SupportsFlashAttention = false; return c },
			wantErrSub: "does not support flash attention",
		},
		{
			name:   "flash attention explicitly off is fine",
			mutate: func(w *Workload) { w.Options.FlashAttention = boolPtr(false) },
			caps:   func(c Capabilities) Capabilities { c.SupportsFlashAttention = false; return c },
		},
		{
			name:       "kv cache quant without support",
			mutate:     func(w *Workload) { w.Options.KVCacheTypeK = "q8_0" },
			caps:       func(c Capabilities) Capabilities { c.SupportsKVCacheQuant = false; return c },
			wantErrSub: "does not support KV-cache quantization",
		},
		{
			name:   "f16 kv cache is not quantization",
			mutate: func(w *Workload) { w.Options.KVCacheTypeK = "f16" },
			caps:   func(c Capabilities) Capabilities { c.SupportsKVCacheQuant = false; return c },
		},
		{
			name:   "bf16 kv cache is not quantization",
			mutate: func(w *Workload) { w.Options.KVCacheTypeV = "bf16" },
			caps:   func(c Capabilities) Capabilities { c.SupportsKVCacheQuant = false; return c },
		},
		{
			name:       "gpu layers without support",
			mutate:     func(w *Workload) { w.Options.GPULayers = intPtr(-1) },
			caps:       func(c Capabilities) Capabilities { c.SupportsGPULayers = false; return c },
			wantErrSub: "cannot offload GPU layers",
		},
		{
			name:   "gpu layers 0 (CPU) needs no GPU support",
			mutate: func(w *Workload) { w.Options.GPULayers = intPtr(0) },
			caps:   func(c Capabilities) Capabilities { c.SupportsGPULayers = false; return c },
		},
		{
			name:       "known architecture not supported",
			mutate:     func(w *Workload) { w.ModelSet.Metadata.Architecture = "gpt5" },
			caps:       func(c Capabilities) Capabilities { return c },
			wantErrSub: "does not support model architecture",
		},
		{
			name:       "negative evidence: empty tested architectures",
			mutate:     func(w *Workload) {},
			caps:       func(c Capabilities) Capabilities { c.Architectures = []string{}; return c },
			wantErrSub: "tested zero supported model architectures",
		},
		{
			name:   "unknown architectures (nil) never reject",
			mutate: func(w *Workload) {},
			caps:   func(c Capabilities) Capabilities { c.Architectures = nil; return c },
		},
		{
			name:   "unknown model architecture skips the check",
			mutate: func(w *Workload) { w.ModelSet.Metadata.Architecture = "" },
			caps:   func(c Capabilities) Capabilities { c.Architectures = []string{"llama"}; return c },
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			w := testWorkload()
			tc.mutate(&w)
			c := tc.caps(testCapabilities())
			err := c.ValidateWorkload(w)
			if tc.wantErrSub == "" {
				if err != nil {
					t.Fatalf("expected acceptance, got error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatal("expected rejection, got nil")
			}
			if !strings.Contains(err.Error(), tc.wantErrSub) {
				t.Errorf("error %q does not contain %q", err.Error(), tc.wantErrSub)
			}
		})
	}
}

func TestValidateWorkload_InvalidWorkload(t *testing.T) {
	w := testWorkload()
	w.ID = "" // invalid
	c := testCapabilities()
	err := c.ValidateWorkload(w)
	if err == nil {
		t.Fatal("expected rejection of invalid workload")
	}
	if !strings.Contains(err.Error(), "invalid workload") {
		t.Errorf("error %q should mention the invalid workload", err.Error())
	}
}

func TestKvCacheQuantRequested(t *testing.T) {
	tests := []struct {
		k, v string
		want bool
	}{
		{"", "", false},
		{"f16", "f16", false},
		{"F16", "BF16", false},
		{"q8_0", "", true},
		{"", "q4_0", true},
		{"f16", "q8_0", true},
	}
	for _, tc := range tests {
		o := RuntimeOptions{KVCacheTypeK: tc.k, KVCacheTypeV: tc.v}
		if got := kvCacheQuantRequested(o); got != tc.want {
			t.Errorf("kvCacheQuantRequested(%q, %q) = %v, want %v", tc.k, tc.v, got, tc.want)
		}
	}
}

func boolPtr(b bool) *bool { return &b }
func intPtr(i int) *int    { return &i }

func TestModelMismatchGuidance(t *testing.T) {
	for _, tc := range []struct {
		engine, format, arch string
		allowed, want        []string
	}{
		{"strata", "gguf", "qwen4exp", []string{"strata"}, []string{"gguf", "strata-q4-lite package", "model preparation", "full Strata pack", "ple.gguf", "tokenizer/"}},
		{"basalt", "strata", "", []string{"basalt"}, []string{"strata", "Basalt v2", ".basalt"}},
		{"llama.cpp", "safetensors", "", []string{"gguf"}, []string{"safetensors", "GGUF"}},
		{"stable-diffusion.cpp", "basalt", "", []string{"gguf", "safetensors"}, []string{"GGUF or Safetensors", "image generation model"}},
	} {
		err := (Capabilities{Formats: tc.allowed}).CheckModel(tc.engine, tc.format, tc.arch)
		if err == nil {
			t.Fatalf("accepted %s for %s", tc.format, tc.engine)
		}
		for _, part := range tc.want {
			if !strings.Contains(err.Error(), part) {
				t.Errorf("%s: missing %q in %s", tc.engine, part, err)
			}
		}
	}
	caps := Capabilities{Formats: []string{"gguf"}, Architectures: []string{"llama", "qwen2"}}
	if err := caps.CheckModel("test", "gguf", "other"); err == nil || !strings.Contains(err.Error(), "llama, qwen2") {
		t.Errorf("expected tested architectures: %v", err)
	}
}
