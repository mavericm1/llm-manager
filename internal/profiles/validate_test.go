package profiles

import (
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/store"
)

// fullCaps is a capability record supporting every requested feature.
func fullCaps() adapters.Capabilities {
	return adapters.Capabilities{
		Formats:                []string{"gguf"},
		SupportsVision:         true,
		SupportsEmbeddings:     true,
		SupportsFlashAttention: true,
		SupportsKVCacheQuant:   true,
		SupportsGPULayers:      true,
	}
}

// TestValidateBlockKVCache catches the empirical llama-server block-size
// failure: a quantized (block-32) KV cache type on a model whose head
// dimension is not divisible by 32 must fail BEFORE spawn with an
// actionable f16/bf16 suggestion (the stories260K head_dim=8 case).
func TestValidateBlockKVCache(t *testing.T) {
	caps := fullCaps()
	meta := store.GGUFMetadata{HeadDim: 8} // stories260K: dim 64 / 8 heads

	res := ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{KVCacheTypeK: "q8_0"}, caps, meta, false)
	if res.Err == nil {
		t.Fatal("q8_0 with head_dim=8 passed; want a block-size failure")
	}
	if !strings.Contains(res.Err.Error(), "head_dim=8") || !strings.Contains(res.Err.Error(), "f16") {
		t.Errorf("error not actionable: %v", res.Err)
	}

	// The V-cache type triggers it too.
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{KVCacheTypeV: "Q4_0"}, caps, meta, false)
	if res.Err == nil {
		t.Fatal("q4_0 (upper case) with head_dim=8 passed; want a block-size failure")
	}

	// Every quantized block type is caught.
	for _, kv := range []string{"q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"} {
		res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{KVCacheTypeK: kv}, caps, meta, false)
		if res.Err == nil {
			t.Errorf("%s with head_dim=8 passed; want a block-size failure", kv)
		}
	}

	// Unquantized types pass on the same model.
	for _, kv := range []string{"", "f16", "bf16", "f32"} {
		res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{KVCacheTypeK: kv}, caps, meta, false)
		if !res.OK() {
			t.Errorf("%s with head_dim=8 rejected: %v", kv, res.Err)
		}
	}

	// A divisible head dimension passes.
	meta128 := store.GGUFMetadata{HeadDim: 128}
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{KVCacheTypeK: "q8_0"}, caps, meta128, false)
	if !res.OK() {
		t.Errorf("q8_0 with head_dim=128 rejected: %v", res.Err)
	}

	// An unreported head dimension skips the check (never guess).
	meta0 := store.GGUFMetadata{HeadDim: 0}
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{KVCacheTypeK: "q8_0"}, caps, meta0, false)
	if !res.OK() {
		t.Errorf("q8_0 with unknown head_dim rejected: %v", res.Err)
	}
}

// TestValidateCapabilityRejections verifies every unsupported requested
// feature fails pre-spawn with an actionable message.
func TestValidateCapabilityRejections(t *testing.T) {
	cases := []struct {
		name string
		caps adapters.Capabilities
		opts adapters.RuntimeOptions
		meta store.GGUFMetadata
		mmproj bool
	}{
		{
			name: "embeddings unsupported",
			caps: adapters.Capabilities{SupportsEmbeddings: false},
			opts: adapters.RuntimeOptions{Embeddings: true},
		},
		{
			name: "vision unsupported",
			caps: adapters.Capabilities{SupportsVision: false},
			opts: adapters.RuntimeOptions{Vision: true},
			mmproj: true,
		},
		{
			name: "flash attention unsupported",
			caps: adapters.Capabilities{SupportsFlashAttention: false},
			opts: adapters.RuntimeOptions{FlashAttention: boolPtr(true)},
		},
		{
			name: "kv quant unsupported",
			caps: adapters.Capabilities{SupportsKVCacheQuant: false},
			opts: adapters.RuntimeOptions{KVCacheTypeK: "q8_0"},
			meta: store.GGUFMetadata{HeadDim: 128},
		},
		{
			name: "gpu layers on cpu engine",
			caps: adapters.Capabilities{SupportsGPULayers: false},
			opts: adapters.RuntimeOptions{GPULayers: intPtr(8)},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := ValidateForWorkload("llama.cpp", tc.opts, tc.caps, tc.meta, tc.mmproj)
			if res.Err == nil {
				t.Fatalf("unsupported feature accepted: %+v", tc)
			}
		})
	}

	// GPULayers 0 (CPU only) is always fine, even on a CPU-only engine.
	res := ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{GPULayers: intPtr(0)},
		adapters.Capabilities{SupportsGPULayers: false}, store.GGUFMetadata{}, false)
	if !res.OK() {
		t.Errorf("gpu_layers=0 on a CPU engine rejected: %v", res.Err)
	}
	// Flash attention false is fine on an engine without support (it is
	// not a request).
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{FlashAttention: boolPtr(false)},
		adapters.Capabilities{SupportsFlashAttention: false}, store.GGUFMetadata{}, false)
	if !res.OK() {
		t.Errorf("flash_attention=false on an unsupported engine rejected: %v", res.Err)
	}
}

// TestValidateWarnings verifies the non-blocking observations.
func TestValidateWarnings(t *testing.T) {
	caps := fullCaps()

	// Context size above the trained context length warns.
	res := ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{ContextSize: 4096},
		caps, store.GGUFMetadata{ContextLength: 512}, false)
	if !res.OK() {
		t.Fatalf("ctx warning became fatal: %v", res.Err)
	}
	if len(res.Warnings) != 1 || !strings.Contains(res.Warnings[0], "512") {
		t.Fatalf("expected one context-length warning, got %v", res.Warnings)
	}

	// A context size within the trained length does not warn.
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{ContextSize: 256},
		caps, store.GGUFMetadata{ContextLength: 512}, false)
	if len(res.Warnings) != 0 {
		t.Fatalf("unexpected warnings: %v", res.Warnings)
	}

	// Vision without an mmproj member warns (the adapter contract rejects
	// it at spawn; the check surfaces it earlier).
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{Vision: true},
		caps, store.GGUFMetadata{}, false)
	if !res.OK() {
		t.Fatalf("vision-without-mmproj became fatal: %v", res.Err)
	}
	if len(res.Warnings) != 1 || !strings.Contains(res.Warnings[0], "mmproj") {
		t.Fatalf("expected one mmproj warning, got %v", res.Warnings)
	}
	// With an mmproj member there is no warning.
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{Vision: true},
		caps, store.GGUFMetadata{}, true)
	if len(res.Warnings) != 0 {
		t.Fatalf("unexpected warnings with mmproj: %v", res.Warnings)
	}
}

// TestValidateNormalizationError verifies option normalization failures are
// fatal CheckResult errors.
func TestValidateNormalizationError(t *testing.T) {
	res := ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{KVCacheTypeK: "q9_9"},
		fullCaps(), store.GGUFMetadata{}, false)
	if res.Err == nil || !strings.Contains(res.Err.Error(), "q9_9") {
		t.Fatalf("unknown KV type not rejected: %v", res.Err)
	}
	res = ValidateForWorkload("llama.cpp", adapters.RuntimeOptions{ContextSize: -5},
		fullCaps(), store.GGUFMetadata{}, false)
	if res.Err == nil {
		t.Fatal("negative context size accepted")
	}
}

// TestIsQuantizedKVCacheType verifies the block-type classification.
func TestIsQuantizedKVCacheType(t *testing.T) {
	quantized := []string{"q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", " Q8_0 "}
	for _, kv := range quantized {
		if !IsQuantizedKVCacheType(kv) {
			t.Errorf("%q not classified as quantized", kv)
		}
	}
	plain := []string{"", "f32", "f16", "bf16"}
	for _, kv := range plain {
		if IsQuantizedKVCacheType(kv) {
			t.Errorf("%q classified as quantized; want plain", kv)
		}
	}
}