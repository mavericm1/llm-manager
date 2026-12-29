// Package profiles implements workstream 2A runtime profiles
// (ARCHITECTURE.md §4 "Three independent documents" item 3: a runtime
// profile is how to run a workload — context size, GPU layer offload,
// KV-cache quantization, flash attention — and §11 Phase 2 task 2A:
// "Persist workload options and capability checks → normalized profile
// fingerprint").
//
// The package provides:
//
//   - the Profile model and NormalizeOptions: canonical option shaping
//     (KV-cache type casing, range validation) so every consumer sees
//     one normalized representation,
//   - Fingerprint: a deterministic, collision-resistant 64-hex SHA-256
//     identity over the normalized options, consumed by the 2C benchmark
//     records and the 2D optimizer,
//   - MergeOptions: layer merging from lowest to highest precedence
//     (ARCHITECTURE.md §3: explicit CLI options, per-workload
//     configuration, global configuration, then conservative defaults),
//   - ToMap / FromMap: typed round-trip serialization inside
//     store.DownloadableModel.RuntimeOptions (downloadableModels.json),
//     including the persisted "profile_fingerprint" key.
//
// This package is stdlib-only plus the frozen internal/engines/adapters
// contract types and the frozen internal/store types; it adds no new
// dependencies and no new JSON state file.
package profiles

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// fingerprintVersion tags the canonical fingerprint encoding. Bumping it
// changes every fingerprint, so 2C/2D records must always carry the
// version they were keyed by.
const fingerprintVersion = "llmmgr-profile-v1"

// FingerprintKey is the runtime_options map key that carries the profile
// fingerprint inside store.DownloadableModel.RuntimeOptions
// (downloadableModels.json). It is metadata, not an engine option.
const FingerprintKey = "profile_fingerprint"

// QuantizedKVBlockSize is the block size of the quantized KV-cache types:
// block quantization requires the model head dimension to be divisible by
// it (empirical llama-server catch — see ValidateForWorkload).
const QuantizedKVBlockSize = 32

// knownKVCacheTypes is the closed set of KV-cache type strings accepted
// by NormalizeOptions (GGUF / llama-server --cache-type-k/-v vocabulary,
// b13449-verified spellings; "" means engine default).
var knownKVCacheTypes = map[string]bool{
	"":       true,
	"f32":    true,
	"f16":    true,
	"bf16":   true,
	"q8_0":   true,
	"q5_1":   true,
	"q5_0":   true,
	"q4_1":   true,
	"q4_0":     true,
	"iq4_nl":   true,
	"sjkvarn4": true,
}

// quantizedBlockKVTypes is the subset of knownKVCacheTypes that use
// quantized blocks (block size QuantizedKVBlockSize). f32/f16/bf16 are
// unquantized and carry no block-size constraint.
var quantizedBlockKVTypes = map[string]bool{
	"q8_0":     true,
	"q5_1":     true,
	"q5_0":     true,
	"q4_1":     true,
	"q4_0":     true,
	"iq4_nl":   true,
	"sjkvarn4": true,
}

// Profile is one named runtime profile: the persisted, normalized
// "how to run a workload" record (ARCHITECTURE.md §4). Name is the key
// it is stored under in profiles.toml.
type Profile struct {
	// Name is the profile name (validated by ValidateName).
	Name string `json:"name"`
	// Description is a free-form human-readable summary.
	Description string `json:"description,omitempty"`
	// Options is the normalized runtime profile.
	Options adapters.RuntimeOptions `json:"options"`
	// UpdatedAt is the RFC 3339 UTC timestamp of the last change.
	UpdatedAt string `json:"updated_at,omitempty"`
}

// canonicalKVCacheType normalizes one KV-cache type string the same way
// NormalizeOptions does (trim + lowercase), for fingerprint canonical
// form. It never fails: unknown strings pass through lowercased and are
// rejected later by NormalizeOptions / ValidateForWorkload.
func canonicalKVCacheType(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}

// IsQuantizedKVCacheType reports whether a KV-cache type string requests
// a quantized block format (block size QuantizedKVBlockSize).
func IsQuantizedKVCacheType(t string) bool {
	return quantizedBlockKVTypes[canonicalKVCacheType(t)]
}

// NormalizeOptions returns the canonical form of opts: KV-cache types are
// trimmed and lowercased (validated against the known GGUF/llama-server
// vocabulary), negative ContextSize/Threads/ParallelSlots/BatchSize are
// rejected, GPULayers < -1 is rejected, and NUL bytes in ExtraArgs are
// rejected. The returned options never alias opts.ExtraArgs.
func NormalizeOptions(opts adapters.RuntimeOptions) (adapters.RuntimeOptions, error) {
	out := opts
	out.KVCacheTypeK = canonicalKVCacheType(opts.KVCacheTypeK)
	if !knownKVCacheTypes[out.KVCacheTypeK] {
		return adapters.RuntimeOptions{}, fmt.Errorf("profiles: unknown KV cache type k %q (known types: f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; \"\" = engine default)", opts.KVCacheTypeK)
	}
	out.KVCacheTypeV = canonicalKVCacheType(opts.KVCacheTypeV)
	if !knownKVCacheTypes[out.KVCacheTypeV] {
		return adapters.RuntimeOptions{}, fmt.Errorf("profiles: unknown KV cache type v %q (known types: f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; \"\" = engine default)", opts.KVCacheTypeV)
	}
	if out.ContextSize < 0 {
		return adapters.RuntimeOptions{}, fmt.Errorf("profiles: context size %d must be >= 0", out.ContextSize)
	}
	if out.Threads < 0 {
		return adapters.RuntimeOptions{}, fmt.Errorf("profiles: threads %d must be >= 0", out.Threads)
	}
	if out.GPULayers != nil && *out.GPULayers < -1 {
		return adapters.RuntimeOptions{}, fmt.Errorf("profiles: gpu layers %d must be >= -1 (-1 = all, 0 = CPU only)", *out.GPULayers)
	}
	if out.ParallelSlots < 0 {
		return adapters.RuntimeOptions{}, fmt.Errorf("profiles: parallel slots %d must be >= 0", out.ParallelSlots)
	}
	if out.BatchSize < 0 {
		return adapters.RuntimeOptions{}, fmt.Errorf("profiles: batch size %d must be >= 0", out.BatchSize)
	}
	if opts.ExtraArgs != nil {
		out.ExtraArgs = make([]string, len(opts.ExtraArgs))
		copy(out.ExtraArgs, opts.ExtraArgs)
	}
	for i, arg := range out.ExtraArgs {
		if strings.ContainsRune(arg, 0) {
			return adapters.RuntimeOptions{}, fmt.Errorf("profiles: extra arg %d contains a NUL byte", i)
		}
	}
	return out, nil
}

// Fingerprint returns the deterministic canonical 64-hex SHA-256
// fingerprint of the runtime profile: the identity 2C benchmark records
// and the 2D optimizer key measurements by.
//
// The encoding is strictly injective: every string field is
// length-prefixed, the tri-state pointer options are distinguished
// (GPULayers nil-vs-0-vs--1, FlashAttention nil-vs-false-vs-true), the
// extra-args list is count-prefixed, and KV-cache types are compared in
// their normalized (trimmed, lowercased) form so "Q8_0" and "q8_0"
// fingerprint identically. Distinct normalized profiles can NEVER
// collide.
func Fingerprint(opts adapters.RuntimeOptions) string {
	h := sha256.New()
	writeFPString(h, "v", fingerprintVersion)
	writeFPString(h, "ctx", strconv.Itoa(opts.ContextSize))
	writeFPString(h, "threads", strconv.Itoa(opts.Threads))
	if opts.GPULayers == nil {
		writeFPString(h, "gpu", "unset")
	} else {
		writeFPString(h, "gpu", strconv.Itoa(*opts.GPULayers))
	}
	writeFPString(h, "slots", strconv.Itoa(opts.ParallelSlots))
	writeFPString(h, "batch", strconv.Itoa(opts.BatchSize))
	switch {
	case opts.FlashAttention == nil:
		writeFPString(h, "flash", "unset")
	case !*opts.FlashAttention:
		writeFPString(h, "flash", "off")
	default:
		writeFPString(h, "flash", "on")
	}
	writeFPString(h, "kvc", canonicalKVCacheType(opts.KVCacheTypeK))
	writeFPString(h, "kvv", canonicalKVCacheType(opts.KVCacheTypeV))
	writeFPBool(h, "emb", opts.Embeddings)
	writeFPBool(h, "vis", opts.Vision)
	writeFPString(h, "extra", strconv.Itoa(len(opts.ExtraArgs)))
	for i, arg := range opts.ExtraArgs {
		writeFPString(h, fmt.Sprintf("arg%d", i), arg)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// writeFPString writes one length-prefixed canonical line: <key>=<len>:<raw>\n.
func writeFPString(h interface{ Write([]byte) (int, error) }, key, value string) {
	_, _ = fmt.Fprintf(h, "%s=%d:%s\n", key, len(value), value)
}

// writeFPBool writes one boolean canonical line: <key>=0|1\n.
func writeFPBool(h interface{ Write([]byte) (int, error) }, key string, value bool) {
	if value {
		_, _ = fmt.Fprintf(h, "%s=1\n", key)
		return
	}
	_, _ = fmt.Fprintf(h, "%s=0\n", key)
}

// MergeOptions merges runtime profile layers from lowest to highest
// precedence (ARCHITECTURE.md §3: "Configuration precedence is explicit
// CLI options, per-workload configuration, global configuration, then
// conservative defaults"). The canonical layering is
// MergeOptions(defaults, globalConfig, namedProfile, catalogProfile, cliFlags).
//
// Per-field precedence:
//
//   - ints (ContextSize, Threads, ParallelSlots, BatchSize): 0 means
//     unset; the last layer with a non-zero value wins.
//   - GPULayers / FlashAttention: nil means unset; the last layer with a
//     non-nil value wins (pointer values are copied, never aliased).
//   - KVCacheTypeK / KVCacheTypeV: "" means unset; the last non-empty
//     value wins.
//   - Embeddings / Vision are feature requests: true at ANY layer
//     requests the feature (a plain bool cannot express "explicitly
//     off", so a higher layer's false never un-requests a lower layer's
//     true).
//   - ExtraArgs are concatenated in layer order (lower precedence first).
func MergeOptions(layers ...adapters.RuntimeOptions) adapters.RuntimeOptions {
	out := adapters.RuntimeOptions{}
	for _, l := range layers {
		if l.ContextSize != 0 {
			out.ContextSize = l.ContextSize
		}
		if l.Threads != 0 {
			out.Threads = l.Threads
		}
		if l.GPULayers != nil {
			v := *l.GPULayers
			out.GPULayers = &v
		}
		if l.ParallelSlots != 0 {
			out.ParallelSlots = l.ParallelSlots
		}
		if l.BatchSize != 0 {
			out.BatchSize = l.BatchSize
		}
		if l.FlashAttention != nil {
			v := *l.FlashAttention
			out.FlashAttention = &v
		}
		if l.KVCacheTypeK != "" {
			out.KVCacheTypeK = l.KVCacheTypeK
		}
		if l.KVCacheTypeV != "" {
			out.KVCacheTypeV = l.KVCacheTypeV
		}
		out.Embeddings = out.Embeddings || l.Embeddings
		out.Vision = out.Vision || l.Vision
		if len(l.ExtraArgs) > 0 {
			// A strategy override replaces any previous strategy and its file
			// together (including standalone --model-draft or custom --spec-type).
			// Embedded MTP and "none" must not inherit a drafter.
			if mode, _, _ := SplitSpecArgs(l.ExtraArgs); mode != "" {
				out.ExtraArgs = StripSpecArgs(out.ExtraArgs)
			}
			out.ExtraArgs = append(out.ExtraArgs, l.ExtraArgs...)
		}
	}
	return out
}

// Canonical runtime_options map keys. They match the frozen
// adapters.RuntimeOptions JSON tags so the same option object serializes
// identically in JSON state and in engine-facing records.
const (
	KeyContextSize    = "context_size"
	KeyThreads        = "threads"
	KeyGPULayers      = "gpu_layers"
	KeyParallelSlots  = "parallel_slots"
	KeyBatchSize      = "batch_size"
	KeyFlashAttention = "flash_attention"
	KeyKVCacheTypeK   = "kv_cache_type_k"
	KeyKVCacheTypeV   = "kv_cache_type_v"
	KeyEmbeddings     = "embeddings"
	KeyVision         = "vision"
	KeyExtraArgs      = "extra_args"
)

// ToMap converts runtime options into the typed map persisted as
// store.DownloadableModel.RuntimeOptions in downloadableModels.json.
// Tri-state semantics survive the conversion: GPULayers nil marshals as
// JSON null (engine default) and an explicit 0 or -1 marshals as that
// number; FlashAttention nil marshals as null, false/true as booleans;
// ExtraArgs nil marshals as null, an empty or populated list as an array.
func ToMap(opts adapters.RuntimeOptions) map[string]any {
	m := map[string]any{
		KeyContextSize:    opts.ContextSize,
		KeyThreads:        opts.Threads,
		KeyGPULayers:      nil,
		KeyParallelSlots:  opts.ParallelSlots,
		KeyBatchSize:      opts.BatchSize,
		KeyFlashAttention: nil,
		KeyKVCacheTypeK:   opts.KVCacheTypeK,
		KeyKVCacheTypeV:   opts.KVCacheTypeV,
		KeyEmbeddings:     opts.Embeddings,
		KeyVision:         opts.Vision,
		KeyExtraArgs:      nil,
	}
	if opts.GPULayers != nil {
		m[KeyGPULayers] = *opts.GPULayers
	}
	if opts.FlashAttention != nil {
		m[KeyFlashAttention] = *opts.FlashAttention
	}
	if opts.ExtraArgs != nil {
		args := make([]string, len(opts.ExtraArgs))
		copy(args, opts.ExtraArgs)
		m[KeyExtraArgs] = args
	}
	return m
}

// FromMap reconstructs runtime options from a runtime_options map
// (downloadableModels.json). It is the exact inverse of ToMap: missing
// keys mean unset (0 / "" / nil pointers), nil GPU layers and flash
// attention stay nil, and nil-vs-empty ExtraArgs is preserved. The
// optional FingerprintKey metadata entry is accepted and validated
// (64-char lowercase hex when present) but is not part of the options.
// Unknown keys and wrong types fail loudly.
func FromMap(m map[string]any) (adapters.RuntimeOptions, error) {
	var opts adapters.RuntimeOptions
	for key, v := range m {
		switch key {
		case KeyContextSize:
			n, err := mapInt(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.ContextSize = n
		case KeyThreads:
			n, err := mapInt(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.Threads = n
		case KeyGPULayers:
			if v == nil {
				opts.GPULayers = nil
				continue
			}
			n, err := mapInt(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.GPULayers = &n
		case KeyParallelSlots:
			n, err := mapInt(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.ParallelSlots = n
		case KeyBatchSize:
			n, err := mapInt(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.BatchSize = n
		case KeyFlashAttention:
			if v == nil {
				opts.FlashAttention = nil
				continue
			}
			b, err := mapBool(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.FlashAttention = &b
		case KeyKVCacheTypeK:
			s, err := mapString(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.KVCacheTypeK = s
		case KeyKVCacheTypeV:
			s, err := mapString(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.KVCacheTypeV = s
		case KeyEmbeddings:
			b, err := mapBool(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.Embeddings = b
		case KeyVision:
			b, err := mapBool(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			opts.Vision = b
		case KeyExtraArgs:
			if v == nil {
				opts.ExtraArgs = nil
				continue
			}
			switch list := v.(type) {
			case []string:
				// Programmatic construction (ToMap output).
				args := make([]string, len(list))
				copy(args, list)
				opts.ExtraArgs = args
			case []any:
				// JSON-decoded form.
				args := make([]string, 0, len(list))
				for i, item := range list {
					s, err := mapString(fmt.Sprintf("%s[%d]", key, i), item)
					if err != nil {
						return adapters.RuntimeOptions{}, err
					}
					args = append(args, s)
				}
				opts.ExtraArgs = args
			default:
				return adapters.RuntimeOptions{}, fmt.Errorf("profiles: runtime_options %q must be an array of strings or null, got %T", key, v)
			}
		case FingerprintKey:
			s, err := mapString(key, v)
			if err != nil {
				return adapters.RuntimeOptions{}, err
			}
			if !isSHA256Hex(s) {
				return adapters.RuntimeOptions{}, fmt.Errorf("profiles: runtime_options %q must be a 64-character lowercase hex digest, got %q", key, s)
			}
		default:
			return adapters.RuntimeOptions{}, fmt.Errorf("profiles: unknown runtime_options key %q", key)
		}
	}
	return opts, nil
}

// mapInt coerces one JSON-decoded integer value (float64 from
// encoding/json, or int/int64 from programmatic construction).
func mapInt(key string, v any) (int, error) {
	switch n := v.(type) {
	case int:
		return n, nil
	case int64:
		return int(n), nil
	case float64:
		if n != float64(int(n)) {
			return 0, fmt.Errorf("profiles: runtime_options %q must be an integer, got %v", key, v)
		}
		return int(n), nil
	default:
		return 0, fmt.Errorf("profiles: runtime_options %q must be an integer or null, got %T", key, v)
	}
}

// mapBool coerces one JSON-decoded boolean value.
func mapBool(key string, v any) (bool, error) {
	b, ok := v.(bool)
	if !ok {
		return false, fmt.Errorf("profiles: runtime_options %q must be a boolean, got %T", key, v)
	}
	return b, nil
}

// mapString coerces one JSON-decoded string value.
func mapString(key string, v any) (string, error) {
	s, ok := v.(string)
	if !ok {
		return "", fmt.Errorf("profiles: runtime_options %q must be a string, got %T", key, v)
	}
	return s, nil
}

// isSHA256Hex reports whether s is a 64-character lowercase hex SHA-256.
func isSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
