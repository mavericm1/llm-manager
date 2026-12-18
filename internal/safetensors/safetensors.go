// Package safetensors implements bounded parsing and validation of
// Hugging Face safetensors snapshot-set metadata (workstream 3A,
// ARCHITECTURE.md §3: "Later, a safetensors set includes shard indexes,
// weights, tokenizer and configuration").
//
// The parsers are strictly bounded and fail loudly:
//
//   - config.json parsing (ParseConfigJSON / ParseConfigFile) is bounded to
//     MaxConfigBytes (4 MiB) and extracts the attention dimensions the
//     VRAM/KV memory estimation (internal/hwdetect) needs, converting to the
//     frozen store.GGUFMetadata shape via ConfigInfo.ToStoreMetadata.
//   - model.safetensors.index.json parsing (ParseShardIndex /
//     ParseShardIndexFile) is bounded to MaxIndexBytes (16 MiB), requires a
//     non-empty weight_map and STRICTLY rejects any shard filename with
//     traversal, leading slashes, backslashes, NUL bytes or control
//     characters.
//   - safetensors binary header validation (ValidateHeader / ValidateFile)
//     reads the 8-byte little-endian header length, bounds it against
//     MaxHeaderBytes (100 MiB) and the file size, parses the JSON header and
//     verifies tensor entries (dtype, shape, data_offsets) BEFORE any set is
//     committed to modelInventory.json.
//
// No file or stream is ever trusted beyond these bounds; malformed or
// adversarial input fails with a typed error instead of panicking.
package safetensors

import "errors"

// Bounded-read limits (ARCHITECTURE.md §3 pull step 5: "Parse ... with
// bounded reads").
const (
	// MaxConfigBytes bounds a config.json read: 4 MiB.
	MaxConfigBytes = 4 << 20
	// MaxIndexBytes bounds a model.safetensors.index.json read: 16 MiB.
	MaxIndexBytes = 16 << 20
	// MaxHeaderBytes bounds a safetensors binary JSON header: 100 MiB.
	MaxHeaderBytes = 100 << 20
)

// Typed parse errors. Callers classify failures with errors.Is.
var (
	// ErrInvalidConfig marks a config.json that is oversized, not a JSON
	// object or carries wrong-typed or negative dimension values.
	ErrInvalidConfig = errors.New("safetensors: invalid config.json")
	// ErrInvalidIndex marks a model.safetensors.index.json that is oversized,
	// malformed, carries an empty weight_map or references a shard filename
	// that is not a safe relative path.
	ErrInvalidIndex = errors.New("safetensors: invalid shard index")
	// ErrInvalidHeader marks a safetensors binary whose header length, JSON
	// header or tensor data_offsets are malformed, absurd or truncated.
	ErrInvalidHeader = errors.New("safetensors: invalid safetensors header")
	// ErrNoTensors marks a safetensors header that declares no tensor entry.
	ErrNoTensors = errors.New("safetensors: no tensors in safetensors header")
)
