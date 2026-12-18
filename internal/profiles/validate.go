package profiles

import (
	"fmt"
	"strings"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/store"
)

// CheckResult is the outcome of a pre-spawn capability check
// (ARCHITECTURE.md §7: "The manager owns option semantics. Reject
// unsupported requested features before spawn"): Err is fatal (the
// workload must not spawn), Warnings are non-blocking observations the
// CLI prints but does not act on.
type CheckResult struct {
	// Err is the first fatal problem found, or nil.
	Err error
	// Warnings are non-blocking observations (e.g. a context size above
	// the model's trained context length).
	Warnings []string
}

// OK reports whether the check passed without fatal errors.
func (r CheckResult) OK() bool { return r.Err == nil }

// ValidateForWorkload checks normalized runtime options against the engine
// capabilities and the model metadata BEFORE spawn, so unsupported requests
// fail with actionable messages instead of opaque llama-server crashes.
// engineName identifies the engine in error messages (the capabilities
// record itself carries no identity).
//
// Fatal checks (CheckResult.Err):
//
//   - option normalization failures (unknown KV-cache type, negative
//     ranges, gpu layers < -1, NUL in extra args),
//   - embeddings / vision / flash-attention / KV-cache-quantization /
//     nonzero GPU-layer requests the engine does not support,
//   - a quantized (block-32) KV-cache type on a model whose head
//     dimension is not divisible by 32 — the empirical llama-server
//     block-size catch (e.g. a model with head_dim=8 fails at spawn with
//     q8_0; f16/bf16 works).
//
// Warnings (CheckResult.Warnings):
//
//   - ContextSize above the model's trained context length,
//   - a vision request without an mmproj member (the frozen adapter
//     contract rejects this at spawn; surfaced here for clarity).
//
// meta.HeadDim == 0 means the GGUF header did not report a head
// dimension; the block-size check is then skipped (never guess).
func ValidateForWorkload(engineName string, opts adapters.RuntimeOptions, caps adapters.Capabilities, meta store.GGUFMetadata, hasMMProj bool) CheckResult {
	norm, err := NormalizeOptions(opts)
	if err != nil {
		return CheckResult{Err: err}
	}

	if norm.Embeddings && !caps.SupportsEmbeddings {
		return CheckResult{Err: fmt.Errorf("engine %q does not support embeddings; drop the embeddings option or select an engine with embeddings support", engineName)}
	}
	if norm.Vision {
		if !caps.SupportsVision {
			return CheckResult{Err: fmt.Errorf("engine %q does not support vision workloads; drop the vision option or select a vision-capable engine", engineName)}
		}
		if !hasMMProj {
			return CheckResult{Warnings: []string{"vision workload has no mmproj member; the engine will reject it at spawn"}}
		}
	}
	if norm.FlashAttention != nil && *norm.FlashAttention && !caps.SupportsFlashAttention {
		return CheckResult{Err: fmt.Errorf("engine %q does not support flash attention; disable flash attention or select an engine with flash attention support", engineName)}
	}
	quantK := IsQuantizedKVCacheType(norm.KVCacheTypeK)
	quantV := IsQuantizedKVCacheType(norm.KVCacheTypeV)
	if (quantK || quantV) && !caps.SupportsKVCacheQuant {
		return CheckResult{Err: fmt.Errorf("engine %q does not support KV-cache quantization; use f16/bf16 or unquantized KV caches, or select an engine with KV-cache quantization support", engineName)}
	}
	if quantK || quantV {
		if meta.HeadDim > 0 && meta.HeadDim%QuantizedKVBlockSize != 0 {
			var parts []string
			if quantK {
				parts = append(parts, "kv_cache_type_k="+norm.KVCacheTypeK)
			}
			if quantV {
				parts = append(parts, "kv_cache_type_v="+norm.KVCacheTypeV)
			}
			return CheckResult{Err: fmt.Errorf("quantized KV cache (%s) requires a model head dimension divisible by %d, but the model reports head_dim=%d; use f16 or bf16 KV caches for this model",
				strings.Join(parts, ", "), QuantizedKVBlockSize, meta.HeadDim)}
		}
	}
	if norm.GPULayers != nil && *norm.GPULayers != 0 && !caps.SupportsGPULayers {
		return CheckResult{Err: fmt.Errorf("engine %q cannot offload GPU layers; set gpu_layers to 0 (CPU only) or select a GPU engine", engineName)}
	}

	var warnings []string
	if norm.ContextSize > 0 && meta.ContextLength > 0 && int64(norm.ContextSize) > meta.ContextLength {
		warnings = append(warnings, fmt.Sprintf("context size %d exceeds the model's trained context length %d; quality may degrade", norm.ContextSize, meta.ContextLength))
	}
	return CheckResult{Warnings: warnings}
}