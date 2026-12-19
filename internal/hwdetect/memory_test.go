package hwdetect

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

const mibBytes = 1024 * 1024

// gqaMeta is a 32-layer, 8-KV-head (GQA), 128-head-dim, 4096-context model.
func gqaMeta() store.GGUFMetadata {
	return store.GGUFMetadata{
		Architecture:  "llama",
		ContextLength: 4096,
		LayerCount:    32,
		KVHeads:       8,
		HeadDim:       128,
	}
}

func TestEstimateWorkloadMemoryMHAF16(t *testing.T) {
	// Conventional MHA: 32 KV heads. KV = 4096×32×32×128×(2+2) bytes = 2 GiB.
	meta := gqaMeta()
	meta.KVHeads = 32
	est := EstimateWorkloadMemory(8_000_000_000, meta, adapters.RuntimeOptions{}, "cpu")
	wantKV := uint64(4096) * 32 * 32 * 128 * 4 // ×(2+2) bytes/element
	if est.KVCacheBytes != wantKV {
		t.Errorf("KVCacheBytes = %d, want %d", est.KVCacheBytes, wantKV)
	}
	if est.KVCacheBytes != 2*1024*mibBytes {
		t.Errorf("KVCacheBytes = %d, want exactly 2 GiB", est.KVCacheBytes)
	}
	if est.WeightsBytes != 8_000_000_000 {
		t.Errorf("WeightsBytes = %d", est.WeightsBytes)
	}
	if est.ComputeBufferBytes != 256*mibBytes {
		t.Errorf("ComputeBufferBytes = %d, want 256 MiB", est.ComputeBufferBytes)
	}
	if est.DriverContextBytes != 0 {
		t.Errorf("DriverContextBytes = %d, want 0 for cpu", est.DriverContextBytes)
	}
	if est.TotalBytes != est.WeightsBytes+est.KVCacheBytes+est.ComputeBufferBytes+est.DriverContextBytes {
		t.Errorf("TotalBytes = %d is not the sum of components", est.TotalBytes)
	}
	if est.Certainty != CertaintyEstimated {
		t.Errorf("Certainty = %q, want %q", est.Certainty, CertaintyEstimated)
	}
	if !joinedNotesContain(est.Notes, "advisory") {
		t.Errorf("estimate must be explicitly advisory, got %v", est.Notes)
	}
	if !joinedNotesContain(est.Notes, "KV cache type unset") {
		t.Errorf("unset KV type must note the f16 default, got %v", est.Notes)
	}
}

func TestEstimateWorkloadMemoryGQASmallerThanMHA(t *testing.T) {
	mha := EstimateWorkloadMemory(1_000_000_000, gqaMetaWithHeads(32), adapters.RuntimeOptions{}, "cpu")
	gqa := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, "cpu")
	if gqa.KVCacheBytes*4 != mha.KVCacheBytes {
		t.Errorf("GQA KV (%d) is not exactly 1/4 of MHA KV (%d) with 4× fewer KV heads", gqa.KVCacheBytes, mha.KVCacheBytes)
	}
	if gqa.KVCacheBytes != 512*mibBytes {
		t.Errorf("GQA KVCacheBytes = %d, want 512 MiB", gqa.KVCacheBytes)
	}
}

func gqaMetaWithHeads(heads int) store.GGUFMetadata {
	m := gqaMeta()
	m.KVHeads = heads
	return m
}

func TestEstimateWorkloadMemoryKVQuant(t *testing.T) {
	// Base per-token product for the gqaMeta dimensions at 4096 ctx:
	// 4096×32×8×128 = 134217728 elements per K (and V) cache. The wanted
	// bytes are perCache × (bytesK×16 + bytesV×16) / 16.
	const perCache = 4096 * 32 * 8 * 128
	cases := []struct {
		name string
		k, v string
		want uint64
	}{
		{"f16+f16", "f16", "f16", uint64(perCache) * 64 / 16},     // (2+2) bytes
		{"bf16+f16", "bf16", "f16", uint64(perCache) * 64 / 16},   // (2+2) bytes
		{"f32+f32", "f32", "f32", uint64(perCache) * 128 / 16},    // (4+4) bytes
		{"q8_0+f16", "q8_0", "f16", uint64(perCache) * 49 / 16},   // (1.0625+2)
		{"q5_1+q5_0", "q5_1", "q5_0", uint64(perCache) * 23 / 16}, // (0.75+0.6875)
		{"q4_1+q4_1", "q4_1", "q4_1", uint64(perCache) * 20 / 16}, // (0.625+0.625)
		{"q4_0+q4_0", "q4_0", "q4_0", uint64(perCache) * 18 / 16}, // (0.5625+0.5625)
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			opts := adapters.RuntimeOptions{KVCacheTypeK: c.k, KVCacheTypeV: c.v}
			est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), opts, "cpu")
			if est.KVCacheBytes != c.want {
				t.Errorf("KVCacheBytes = %d, want %d", est.KVCacheBytes, c.want)
			}
			if est.Certainty != CertaintyEstimated {
				t.Errorf("Certainty = %q, want %q for known types", est.Certainty, CertaintyEstimated)
			}
		})
	}
}

func TestEstimateWorkloadMemoryKVQuantCaseInsensitive(t *testing.T) {
	opts := adapters.RuntimeOptions{KVCacheTypeK: "Q8_0", KVCacheTypeV: "F16"}
	est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), opts, "cpu")
	want := uint64(4096*32*8*128) * 49 / 16
	if est.KVCacheBytes != want {
		t.Errorf("KVCacheBytes = %d, want %d", est.KVCacheBytes, want)
	}
	if est.Certainty != CertaintyEstimated {
		t.Errorf("Certainty = %q, want %q", est.Certainty, CertaintyEstimated)
	}
}

func TestEstimateWorkloadMemoryUnknownKVType(t *testing.T) {
	opts := adapters.RuntimeOptions{KVCacheTypeK: "q9_9", KVCacheTypeV: "f16"}
	est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), opts, "cpu")
	if est.Certainty != CertaintyUncertain {
		t.Errorf("Certainty = %q, want %q for unknown KV type", est.Certainty, CertaintyUncertain)
	}
	// Falls back to f16 (2.0 bytes) for the unknown side: same total as
	// f16+f16, i.e. perCache × (32+32)/16.
	want := uint64(4096*32*8*128) * 64 / 16
	if est.KVCacheBytes != want {
		t.Errorf("KVCacheBytes = %d, want f16 fallback %d", est.KVCacheBytes, want)
	}
	if !joinedNotesContain(est.Notes, "unknown KV cache type") {
		t.Errorf("missing unknown-KV-type note, got %v", est.Notes)
	}
}

func TestEstimateWorkloadMemoryParallelSlots(t *testing.T) {
	single := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, "cpu")
	quad := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{ParallelSlots: 4}, "cpu")
	if quad.KVCacheBytes != single.KVCacheBytes*4 {
		t.Errorf("parallelSlots=4 KV = %d, want 4× single %d", quad.KVCacheBytes, single.KVCacheBytes)
	}
	// Zero (engine default) behaves as 1 slot.
	defaultSlots := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{ParallelSlots: 0}, "cpu")
	if defaultSlots.KVCacheBytes != single.KVCacheBytes {
		t.Errorf("ParallelSlots=0 KV = %d, want single %d", defaultSlots.KVCacheBytes, single.KVCacheBytes)
	}
}

func TestEstimateWorkloadMemoryContextResolution(t *testing.T) {
	// opts.ContextSize wins over meta.ContextLength.
	opts := adapters.RuntimeOptions{ContextSize: 8192}
	est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), opts, "cpu")
	metaCtx := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, "cpu")
	if est.KVCacheBytes != metaCtx.KVCacheBytes*2 {
		t.Errorf("ContextSize=8192 KV = %d, want 2× the metadata-context KV %d", est.KVCacheBytes, metaCtx.KVCacheBytes)
	}

	// No context anywhere: default 4096 with a note, still estimated.
	bare := store.GGUFMetadata{LayerCount: 32, KVHeads: 8, HeadDim: 128}
	estDefault := EstimateWorkloadMemory(1_000_000_000, bare, adapters.RuntimeOptions{}, "cpu")
	if estDefault.KVCacheBytes != metaCtx.KVCacheBytes {
		t.Errorf("default-context KV = %d, want the same as 4096 %d", estDefault.KVCacheBytes, metaCtx.KVCacheBytes)
	}
	if !joinedNotesContain(estDefault.Notes, "assuming 4096") {
		t.Errorf("missing default-context note, got %v", estDefault.Notes)
	}
}

func TestEstimateWorkloadMemoryMissingDimensions(t *testing.T) {
	// Only ContextLength known: KV cache cannot be estimated.
	meta := store.GGUFMetadata{ContextLength: 4096}
	est := EstimateWorkloadMemory(1_000_000_000, meta, adapters.RuntimeOptions{}, "cpu")
	if est.Certainty != CertaintyUncertain {
		t.Errorf("Certainty = %q, want %q with missing dimensions", est.Certainty, CertaintyUncertain)
	}
	if est.KVCacheBytes != 0 {
		t.Errorf("KVCacheBytes = %d, want 0 (never guessed)", est.KVCacheBytes)
	}
	if !joinedNotesContain(est.Notes, "KV cache not estimated") {
		t.Errorf("missing explicit uncertainty note, got %v", est.Notes)
	}
	// Weights + compute overhead are still reported.
	if est.TotalBytes != est.WeightsBytes+est.ComputeBufferBytes {
		t.Errorf("TotalBytes = %d, want weights+compute", est.TotalBytes)
	}
}

func TestEstimateWorkloadMemoryDriverContext(t *testing.T) {
	cases := []struct {
		backend string
		want    uint64
	}{
		{"cuda", 400 * mibBytes},
		{"vulkan", 256 * mibBytes},
		{"cpu", 0},
	}
	for _, c := range cases {
		t.Run(c.backend, func(t *testing.T) {
			est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, c.backend)
			if est.DriverContextBytes != c.want {
				t.Errorf("DriverContextBytes = %d, want %d", est.DriverContextBytes, c.want)
			}
			if est.Certainty != CertaintyEstimated {
				t.Errorf("Certainty = %q, want %q", est.Certainty, CertaintyEstimated)
			}
		})
	}
	t.Run("cuda-notes", func(t *testing.T) {
		est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, "cuda")
		if !joinedNotesContain(est.Notes, "400 MiB") {
			t.Errorf("cuda notes must state the 400 MiB driver context, got %v", est.Notes)
		}
	})
	t.Run("metal", func(t *testing.T) {
		est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, "metal")
		if est.Certainty != CertaintyEstimated {
			t.Errorf("Certainty = %q, want %q for metal", est.Certainty, CertaintyEstimated)
		}
		if est.DriverContextBytes != metalDriverContextBytes {
			t.Errorf("DriverContextBytes = %d, want %d for metal", est.DriverContextBytes, metalDriverContextBytes)
		}
		if !joinedNotesContain(est.Notes, "256 MiB") {
			t.Errorf("metal notes must state the 256 MiB driver context, got %v", est.Notes)
		}
	})
	t.Run("unknown-backend", func(t *testing.T) {
		est := EstimateWorkloadMemory(1_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, "opencl")
		if est.Certainty != CertaintyUncertain {
			t.Errorf("Certainty = %q, want %q for unknown backend", est.Certainty, CertaintyUncertain)
		}
		if est.DriverContextBytes != 0 {
			t.Errorf("DriverContextBytes = %d, want 0 for unknown backend", est.DriverContextBytes)
		}
		if !joinedNotesContain(est.Notes, "unknown backend") {
			t.Errorf("missing unknown-backend note, got %v", est.Notes)
		}
	})
}

func TestEstimateWorkloadMemoryCUDATotal(t *testing.T) {
	// 8B weights + 512 MiB GQA f16 KV + 256 MiB compute + 400 MiB driver.
	est := EstimateWorkloadMemory(8_000_000_000, gqaMeta(), adapters.RuntimeOptions{}, "cuda")
	want := uint64(8_000_000_000) + 512*mibBytes + 256*mibBytes + 400*mibBytes
	if est.TotalBytes != want {
		t.Errorf("TotalBytes = %d, want %d", est.TotalBytes, want)
	}
}

func TestEstimateWorkloadMemoryRoundingUp(t *testing.T) {
	// q5_1 K + q5_0 V sums to 23/16 bytes per element pair: with a
	// 1×1×1×1 dimension the product 1×1×1×1×23 is not a multiple of 16,
	// so the estimate rounds up (conservative).
	opts := adapters.RuntimeOptions{ContextSize: 1, KVCacheTypeK: "q5_1", KVCacheTypeV: "q5_0"}
	est := EstimateWorkloadMemory(0, store.GGUFMetadata{LayerCount: 1, KVHeads: 1, HeadDim: 1}, opts, "cpu")
	// 1×1×1×1×(12+11) = 23 sixteenths → rounds up to 2 bytes.
	if est.KVCacheBytes != 2 {
		t.Errorf("KVCacheBytes = %d, want 2 (23/16 rounded up)", est.KVCacheBytes)
	}
}

func TestEstimateWorkloadMemoryNotesAlwaysAdvisory(t *testing.T) {
	est := EstimateWorkloadMemory(1, store.GGUFMetadata{}, adapters.RuntimeOptions{}, "cpu")
	joined := strings.Join(est.Notes, "\n")
	if !strings.Contains(joined, "advisory") {
		t.Errorf("every estimate must carry the advisory caveat, got %v", est.Notes)
	}
}
