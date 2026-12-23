package hwdetect

import (
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Memory-estimate certainty levels (ARCHITECTURE.md §8: preflight is
// advisory except for demonstrable impossibility).
const (
	// CertaintyEstimated means every input dimension was known and the
	// arithmetic is exact given the stated assumptions.
	CertaintyEstimated = "estimated"
	// CertaintyUncertain means at least one input was missing or unknown
	// and the total is a rough upper/lower guide only.
	CertaintyUncertain = "uncertain"
)

// DefaultContextTokens is the assumed context window when neither the
// runtime options nor the GGUF metadata report one.
const DefaultContextTokens = 4096

// Conservative overhead constants (ARCHITECTURE.md §8: "Estimate device
// memory as offloaded weights + resident KV cache + compute buffers plus
// driver context (roughly 400 MB for CUDA, highly variable)"). All totals
// are advisory: alignment, graph workspaces, shared memory and
// architecture-specific caches can invalidate them.
const (
	// computeWorkspaceBytes is the conservative compute-workspace
	// overhead assumed for every backend.
	computeWorkspaceBytes = 256 << 20 // 256 MiB
	// cudaDriverContextBytes is the rough CUDA driver context overhead.
	cudaDriverContextBytes = 400 << 20 // ~400 MiB
	// vulkanDriverContextBytes is the rough Vulkan driver context
	// overhead.
	vulkanDriverContextBytes = 256 << 20 // ~256 MiB
	// metalDriverContextBytes is the rough Metal command-queue / shader
	// context overhead on Apple Silicon unified memory.
	metalDriverContextBytes = 256 << 20 // ~256 MiB
)

// kvScale is the denominator of the exact bytes-per-element table below:
// every KV quantization type is a whole number of sixteenths of a byte per
// element (e.g. q8_0 = 8.5 bits = 17/16 bytes), so the KV arithmetic stays
// exact integer math.
const kvScale = 16

// kvBytesPerElementScaled maps KV cache type names to bytes-per-element ×
// kvScale. The empty type means the engine default (f16 = 2.0 bytes).
// Unknown types fall back to the f16 default with CertaintyUncertain.
var kvBytesPerElementScaled = map[string]uint64{
	"f32":  64, // 4.0 bytes
	"f16":  32, // 2.0 bytes
	"bf16": 32, // 2.0 bytes
	"":     32, // engine default: f16
	"q8_0": 17, // 1.0625 bytes (8.5 bpw)
	"q5_1": 12, // 0.75 bytes (6.0 bpw)
	"q5_0": 11, // 0.6875 bytes (5.5 bpw)
	"q4_1": 10, // 0.625 bytes (5.0 bpw)
	"q4_0": 9,  // 0.5625 bytes (4.5 bpw)
}

// MemoryEstimate is the advisory device-memory estimate for one workload
// (ARCHITECTURE.md §8). It is preflight guidance, never a hard gate: only
// demonstrable impossibility may reject, and actual allocation failures
// must be surfaced promptly by the supervisor.
type MemoryEstimate struct {
	// WeightsBytes is the weight-file footprint passed in by the caller.
	WeightsBytes uint64 `json:"weights_bytes"`
	// KVCacheBytes is the resident KV cache for the effective context,
	// layers, KV heads, head dimension, quantization and parallel slots.
	KVCacheBytes uint64 `json:"kv_cache_bytes"`
	// ComputeBufferBytes is the conservative compute-workspace overhead.
	ComputeBufferBytes uint64 `json:"compute_buffer_bytes"`
	// DriverContextBytes is the driver context overhead for the backend
	// (~400 MiB CUDA, ~256 MiB Vulkan, 0 CPU).
	DriverContextBytes uint64 `json:"driver_context_bytes"`
	// TotalBytes is the sum of the four components above.
	TotalBytes uint64 `json:"total_bytes"`
	// Certainty is CertaintyEstimated or CertaintyUncertain.
	Certainty string `json:"certainty"`
	// Notes records every assumption, fallback and advisory caveat.
	Notes []string `json:"notes,omitempty"`
}

// EstimateWorkloadMemory computes the advisory memory estimate for one
// workload (ARCHITECTURE.md §8):
//
//	weights + resident KV cache + compute buffers + driver context
//
// The effective context window resolves as opts.ContextSize (> 0), else
// meta.ContextLength (> 0), else DefaultContextTokens with a note.
// Parallel slots default to 1. The KV cache follows the conventional-
// attention approximation
//
//	ctx × layers × kvHeads × headDim × (bytesK + bytesV) × parallelSlots
//
// which accounts for grouped-query attention (smaller kvHeads), cache
// quantization and parallel slots. When any of layers / kvHeads / headDim
// is unknown (0), the KV cache cannot be estimated and the result is
// CertaintyUncertain with an explicit note.
func EstimateWorkloadMemory(weightsBytes uint64, meta store.GGUFMetadata, opts adapters.RuntimeOptions, backend string) MemoryEstimate {
	est := MemoryEstimate{
		WeightsBytes:       weightsBytes,
		ComputeBufferBytes: computeWorkspaceBytes,
		Certainty:          CertaintyEstimated,
	}
	notes := &est.Notes

	// Effective context window.
	ctxTokens := 0
	switch {
	case opts.ContextSize > 0:
		ctxTokens = opts.ContextSize
	case meta.ContextLength > 0:
		ctxTokens = int(meta.ContextLength)
	default:
		ctxTokens = DefaultContextTokens
		*notes = append(*notes, fmt.Sprintf("context length unknown; assuming %d tokens", DefaultContextTokens))
	}

	// Parallel slots (KV cache is per sequence, ARCHITECTURE.md §8).
	parallelSlots := 1
	if opts.ParallelSlots > 0 {
		parallelSlots = opts.ParallelSlots
	}

	// KV bytes per element for K and V.
	bytesK, knownK := kvBytesPerElement(opts.KVCacheTypeK, notes)
	bytesV, knownV := kvBytesPerElement(opts.KVCacheTypeV, notes)
	if !knownK || !knownV {
		est.Certainty = CertaintyUncertain
	}

	// Driver context overhead per backend.
	switch backend {
	case "cuda":
		est.DriverContextBytes = cudaDriverContextBytes
		*notes = append(*notes, "CUDA driver context estimated at ~400 MiB (highly variable, ARCHITECTURE.md §8)")
	case "rocm", "sycl":
		est.Certainty = CertaintyUncertain
		*notes = append(*notes, backend+" driver context size is unknown and excluded from the estimate")
	case "vulkan":
		est.DriverContextBytes = vulkanDriverContextBytes
		*notes = append(*notes, "Vulkan driver context estimated at ~256 MiB (highly variable)")
	case "metal":
		est.DriverContextBytes = metalDriverContextBytes
		*notes = append(*notes, "Metal driver context estimated at ~256 MiB (unified memory, highly variable)")
	case "cpu":
		est.DriverContextBytes = 0
	default:
		est.DriverContextBytes = 0
		est.Certainty = CertaintyUncertain
		*notes = append(*notes, fmt.Sprintf("unknown backend %q; no driver context estimated", backend))
	}

	// Resident KV cache: exact integer math in sixteenths of a byte.
	if meta.LayerCount > 0 && meta.KVHeads > 0 && meta.HeadDim > 0 {
		perToken := uint64(meta.LayerCount) * uint64(meta.KVHeads) * uint64(meta.HeadDim)
		prod := uint64(ctxTokens) * perToken * (bytesK + bytesV) * uint64(parallelSlots)
		est.KVCacheBytes = (prod + kvScale - 1) / kvScale // round up: conservative
	} else {
		// At least one GGUF dimension is unknown: the KV cache cannot be
		// estimated without guessing.
		est.Certainty = CertaintyUncertain
		*notes = append(*notes, fmt.Sprintf("GGUF metadata missing layer/KV-head/head-dim dimensions (layer_count=%d, kv_heads=%d, head_dim=%d); KV cache not estimated", meta.LayerCount, meta.KVHeads, meta.HeadDim))
	}

	est.TotalBytes = est.WeightsBytes + est.KVCacheBytes + est.ComputeBufferBytes + est.DriverContextBytes
	*notes = append(*notes, "estimate is advisory: alignment, graph workspaces, shared memory and architecture-specific caches can invalidate it; free VRAM is a changing snapshot (ARCHITECTURE.md §8)")
	return est
}

// kvBytesPerElement resolves one KV cache type to bytes-per-element ×
// kvScale. The empty type is the engine default (f16). An unknown non-empty
// type falls back to the f16 default and reports known=false so the caller
// can mark the estimate uncertain.
func kvBytesPerElement(kvType string, notes *[]string) (scaled uint64, known bool) {
	name := strings.ToLower(strings.TrimSpace(kvType))
	if v, ok := kvBytesPerElementScaled[name]; ok {
		if name == "" {
			*notes = append(*notes, "KV cache type unset; assuming engine default f16 (2.0 bytes/element)")
		}
		return v, true
	}
	*notes = append(*notes, fmt.Sprintf("unknown KV cache type %q; falling back to f16 (2.0 bytes/element)", kvType))
	return kvBytesPerElementScaled[""], false
}
