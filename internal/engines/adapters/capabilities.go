package adapters

import (
	"fmt"
	"path/filepath"
	"strings"
)

// Endpoint is a named HTTP endpoint an engine serves (ARCHITECTURE.md §7,
// §9). Values are logical names, not URL paths; adapters map them onto the
// engine's actual routes.
type Endpoint string

const (
	// EndpointHealth is the readiness/liveness probe endpoint.
	EndpointHealth Endpoint = "health"
	// EndpointModels lists the models the engine serves.
	EndpointModels Endpoint = "models"
	// EndpointChatCompletions is the chat completions endpoint.
	EndpointChatCompletions Endpoint = "chat.completions"
	// EndpointCompletions is the text completions endpoint.
	EndpointCompletions Endpoint = "completions"
	// EndpointEmbeddings is the embeddings endpoint.
	EndpointEmbeddings Endpoint = "embeddings"
	// EndpointImagesGenerations is the OpenAI-compatible image
	// generation endpoint (POST /v1/images/generations).
	EndpointImagesGenerations Endpoint = "images.generations"
	// EndpointImagesEdits is the OpenAI-compatible image editing
	// endpoint (POST /v1/images/edits).
	EndpointImagesEdits Endpoint = "images.edits"
)

// AllEndpoints is the full set of contract endpoints, in stable order.
var AllEndpoints = []Endpoint{
	EndpointHealth,
	EndpointModels,
	EndpointChatCompletions,
	EndpointCompletions,
	EndpointEmbeddings,
	EndpointImagesGenerations,
	EndpointImagesEdits,
}

// Capabilities describes what a specific engine build supports. The manager
// rejects unsupported requested features BEFORE spawn (ARCHITECTURE.md §7:
// "The manager owns option semantics. Reject unsupported requested features
// before spawn"), with actionable error messages instead of opaque spawn
// failures.
//
// Architectures follows the frozen 0B/1A distinction: nil = compatibility
// UNKNOWN (no tested model architectures reported — validation must not
// assume compatibility), empty non-nil slice = tested, no model
// architectures verified as supported (negative evidence — validation
// rejects known architectures).
type Capabilities struct {
	// Formats are the supported model format strings (e.g. "gguf").
	// Empty means no format is supported.
	Formats []string `json:"formats"`
	// Architectures are the supported model architecture slugs
	// (GGUF general.architecture values). nil = unknown, empty =
	// tested-none.
	Architectures []string `json:"architectures"`
	// Backends are the supported backend names (e.g. "cpu", "cuda").
	Backends []string `json:"backends"`
	// Endpoints are the served logical endpoints.
	Endpoints []Endpoint `json:"endpoints"`
	// SupportsVision reports vision (mmproj) workload support.
	SupportsVision bool `json:"supports_vision"`
	// SupportsEmbeddings reports embeddings endpoint support.
	SupportsEmbeddings bool `json:"supports_embeddings"`
	// SupportsFlashAttention reports flash attention support.
	SupportsFlashAttention bool `json:"supports_flash_attention"`
	// SupportsKVCacheQuant reports KV-cache quantization support.
	SupportsKVCacheQuant bool `json:"supports_kv_cache_quant"`
	// SupportsStreaming reports SSE streaming support.
	SupportsStreaming bool `json:"supports_streaming"`
	// SupportsGPULayers reports GPU layer offload support. A CPU-only
	// engine must report false.
	SupportsGPULayers bool `json:"supports_gpu_layers"`
	// SupportsImageGeneration reports OpenAI-compatible image
	// generation support (POST /v1/images/generations, with image
	// editing via EndpointImagesEdits). Diffusion engines (e.g.
	// stable-diffusion.cpp's sd-server) report true; chat engines
	// report false.
	SupportsImageGeneration bool `json:"supports_image_generation"`
}

// SupportsEndpoint reports whether the endpoint is served.
func (c Capabilities) SupportsEndpoint(e Endpoint) bool {
	for _, have := range c.Endpoints {
		if have == e {
			return true
		}
	}
	return false
}

// SupportsFormat reports whether the model format is supported.
func (c Capabilities) SupportsFormat(format string) bool {
	for _, have := range c.Formats {
		if have == format {
			return true
		}
	}
	return false
}

// ValidateWorkload validates a workload against the engine capabilities:
// the workload itself must be valid, the model format must be supported,
// and every explicitly requested feature (embeddings, vision, flash
// attention, KV-cache quantization, GPU layer offload) must be supported.
// Rejections happen before spawn and carry actionable messages (which
// option to drop, which engine capability is missing).
func (c Capabilities) ValidateWorkload(w Workload) error {
	if err := w.Validate(); err != nil {
		return fmt.Errorf("invalid workload: %w", err)
	}

	// Model format.
	format := w.ModelSet.Format
	if format == "" {
		if p, err := w.PrimaryWeightsPath(); err == nil {
			format = strings.TrimPrefix(filepath.Ext(p), ".")
		}
	}
	if format == "" {
		return fmt.Errorf("cannot determine model format for workload %q (set model_set.format)", w.ID)
	}
	if !c.SupportsFormat(format) {
		return fmt.Errorf("engine %q does not support model format %q (supported formats: %s)",
			w.Engine.Name, format, orUnknown(c.Formats))
	}

	// Model architecture (frozen nil-vs-empty distinction).
	arch := w.ModelSet.Metadata.Architecture
	if arch != "" {
		switch {
		case c.Architectures == nil:
			// Compatibility unknown: never assume incompatibility.
		case len(c.Architectures) == 0:
			return fmt.Errorf("engine %q has tested zero supported model architectures; %q is unverified",
				w.Engine.Name, arch)
		case !containsString(c.Architectures, arch):
			return fmt.Errorf("engine %q does not support model architecture %q (supported: %s)",
				w.Engine.Name, arch, orUnknown(c.Architectures))
		}
	}

	// Explicitly requested features.
	if w.Options.Embeddings && !c.SupportsEmbeddings {
		return fmt.Errorf("engine %q does not support embeddings; drop the embeddings option or select an engine with embeddings support",
			w.Engine.Name)
	}
	if w.Options.Vision {
		if !c.SupportsVision {
			return fmt.Errorf("engine %q does not support vision workloads; drop the vision option or select a vision-capable engine",
				w.Engine.Name)
		}
		if _, ok := w.MMProjPath(); !ok {
			return fmt.Errorf("workload %q requests vision but has no mmproj member", w.ID)
		}
	}
	if w.Options.FlashAttention != nil && *w.Options.FlashAttention && !c.SupportsFlashAttention {
		return fmt.Errorf("engine %q does not support flash attention; disable flash attention or select an engine with flash attention support",
			w.Engine.Name)
	}
	if kvCacheQuantRequested(w.Options) && !c.SupportsKVCacheQuant {
		return fmt.Errorf("engine %q does not support KV-cache quantization; use f16/bf16 or unquantized KV caches, or select an engine with KV-cache quantization support",
			w.Engine.Name)
	}
	if w.Options.GPULayers != nil && *w.Options.GPULayers != 0 && !c.SupportsGPULayers {
		return fmt.Errorf("engine %q cannot offload GPU layers (backend %q); set gpu_layers to 0 or select a GPU engine",
			w.Engine.Name, orUnknown([]string{w.Engine.Backend}))
	}
	return nil
}

// kvCacheQuantRequested reports whether the options request quantized KV
// caches: a non-empty type other than the unquantized f16/bf16 defaults.
func kvCacheQuantRequested(o RuntimeOptions) bool {
	return isQuantKV(o.KVCacheTypeK) || isQuantKV(o.KVCacheTypeV)
}

// isQuantKV reports whether a KV cache type string requests quantization.
func isQuantKV(t string) bool {
	switch strings.ToLower(strings.TrimSpace(t)) {
	case "", "f16", "bf16":
		return false
	default:
		return true
	}
}

// containsString reports whether list contains s.
func containsString(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

// orUnknown renders a list for error messages, or "(none)" when empty.
func orUnknown(list []string) string {
	if len(list) == 0 {
		return "(none)"
	}
	return strings.Join(list, ", ")
}
