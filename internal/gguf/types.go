// Package gguf implements the phase-1 bounded GGUF metadata reader and
// split-shard consistency checker (workstream 1E, ARCHITECTURE.md §3 pull
// transaction step 5: "Parse GGUF headers with bounded reads for
// architecture, trained context length, quant type and available attention
// dimensions. Check shard consistency before publication.").
//
// The reader is strictly bounded: every length, count and nesting depth is
// validated against Limits before any allocation or skip, large values
// (tokenizer vocabularies, merge files, score arrays) are skipped with
// zero-allocation bounded copies, and every malformed or adversarial input
// fails with a typed error instead of panicking or exhausting memory.
package gguf

import (
	"errors"
	"fmt"
	"math"
	"strconv"

	"github.com/mavericm1/llm-manager/internal/store"
)

// Magic is the GGUF file magic ("GGUF", first 4 bytes of every file).
const Magic = "GGUF"

// Supported GGUF metadata versions. Version 1 is obsolete and versions
// above 3 do not exist; both are rejected with ErrUnsupportedVersion.
const (
	Version2 uint32 = 2
	Version3 uint32 = 3
)

// GGUF value type IDs (llama.cpp gguf_type enum, gguf-spec).
const (
	TypeUInt8   uint32 = 0
	TypeInt8    uint32 = 1
	TypeUInt16  uint32 = 2
	TypeInt16   uint32 = 3
	TypeUInt32  uint32 = 4
	TypeInt32   uint32 = 5
	TypeFloat32 uint32 = 6
	TypeBool    uint32 = 7
	TypeString  uint32 = 8
	TypeArray   uint32 = 9
	TypeUInt64  uint32 = 10
	TypeInt64   uint32 = 11
	TypeFloat64 uint32 = 12
)

// Typed parse errors. Callers classify failures with errors.Is.
var (
	// ErrInvalidMagic is returned when the file does not start with "GGUF".
	ErrInvalidMagic = errors.New("gguf: invalid magic")
	// ErrUnsupportedVersion is returned for GGUF versions other than 2 and 3.
	ErrUnsupportedVersion = errors.New("gguf: unsupported GGUF version")
	// ErrHeaderLimitExceeded is returned when a header field, count or
	// nesting depth exceeds the configured Limits (bounded reads).
	ErrHeaderLimitExceeded = errors.New("gguf: header limit exceeded")
	// ErrMalformedHeader is returned for structurally invalid headers:
	// truncation, unknown value type IDs, invalid bool values, wrong-typed
	// metadata values and integer overflow on lengths.
	ErrMalformedHeader = errors.New("gguf: malformed GGUF header")
	// ErrInvalidShardSet is returned when a set of shard files (or shard
	// metadata) is not a complete, consistent split GGUF set.
	ErrInvalidShardSet = errors.New("gguf: invalid shard set")
)

// fileTypes maps the standard llama.cpp general.file_type enum values to
// their canonical quant names. Unknown IDs fall back to "FT_<n>" via
// FileTypeName.
var fileTypes = map[uint32]string{
	0:  "F32",
	1:  "F16",
	2:  "Q4_0",
	3:  "Q4_1",
	4:  "Q4_1_SOME_F16",
	5:  "Q4_2",
	6:  "Q4_3",
	7:  "Q8_0",
	8:  "Q5_0",
	9:  "Q5_1",
	10: "Q2_K",
	11: "Q3_K_S",
	12: "Q3_K_M",
	13: "Q3_K_L",
	14: "Q4_K_S",
	15: "Q4_K_M",
	16: "Q5_K_S",
	17: "Q5_K_M",
	18: "Q6_K",
	19: "IQ2_XXS",
	20: "IQ2_XS",
	21: "Q2_K_S",
	22: "IQ3_XS",
	23: "IQ3_XXS",
	24: "IQ1_S",
	25: "IQ4_NL",
	26: "IQ3_S",
	27: "IQ3_M",
	28: "IQ2_S",
	29: "IQ2_M",
	30: "IQ4_XS",
	31: "IQ1_M",
	32: "BF16",
	33: "Q4_0_4_4",
	34: "Q4_0_4_8",
	35: "Q4_0_8_8",
	36: "TQ1_0",
	37: "TQ2_0",
	38: "MXFP4_MOE",
	39: "NVFP4",
	40: "Q1_0",
	41: "Q2_0",
	42: "F8_E4M3",
	143: "PTQ1_0",
}

// FileTypeName maps a standard llama.cpp general.file_type enum value to its
// canonical quant name (0=F32, 1=F16, 2=Q4_0, …, 38=MXFP4_MOE, 39=NVFP4,
// 143=PTQ1_0). Unknown IDs fall back cleanly to "FT_<n>".
func FileTypeName(ft uint32) string {
	if name, ok := fileTypes[ft]; ok {
		return name
	}
	return fmt.Sprintf("FT_%d", ft)
}

// Info is the parsed GGUF header metadata relevant to model selection,
// feasibility estimation (ARCHITECTURE.md §8 KV-cache formula) and shard
// consistency. Zero values mean "not present in the file"; QuantType always
// carries a name (files without general.file_type default to F32, the GGUF
// default).
type Info struct {
	// Version is the GGUF metadata version (2 or 3).
	Version uint32
	// TensorCount is the number of tensors declared in the header.
	TensorCount uint64
	// KVCount is the number of key/value metadata pairs in the header.
	KVCount uint64
	// Architecture is general.architecture (e.g. "llama", "qwen3", "clip").
	Architecture string
	// Name is general.name, when present.
	Name string
	// FileType is the raw general.file_type value; HasFileType reports
	// whether the key was present at all.
	FileType    uint32
	HasFileType bool
	// QuantType is FileTypeName(FileType); "F32" when the file declares no
	// general.file_type (the GGUF default).
	QuantType string
	// ContextLength is <arch>.context_length (trained context length).
	ContextLength uint64
	// LayerCount is <arch>.block_count.
	LayerCount uint64
	// AttentionHeads is <arch>.attention.head_count.
	AttentionHeads uint64
	// KVHeads is <arch>.attention.head_count_kv when present, else it
	// defaults to AttentionHeads (grouped-query attention aware).
	KVHeads uint64
	// EmbeddingLength is <arch>.embedding_length.
	EmbeddingLength uint64
	// HeadDim is <arch>.attention.key_length when present, else derived as
	// EmbeddingLength / AttentionHeads when both are > 0 and divisible.
	HeadDim uint64
	// SplitNo / SplitCount / SplitTensorCount describe split.* keys;
	// HasSplit reports whether any split.* key was present.
	HasSplit         bool
	SplitNo          uint16
	SplitCount       uint16
	SplitTensorCount uint64
	// HasFIM reports explicit, distinct in-vocabulary fill-in-the-middle
	// token IDs or all three Qwen markers. It is not persisted.
	HasFIM bool
	// MissingMTPBlock reports a declared Qwen4 prediction block that is
	// absent from a complete tensor directory. False includes unknown layouts.
	MissingMTPBlock bool
	// IsDecision flags a decision model declaration, even an unknown
	// decision type. A type declaration alone cannot establish support.
	IsDecision bool
	// IsRanker requires explicit rank pooling for the declared architecture.
	IsRanker bool
	// IsProjector is true for clip / vision-projector architectures
	// (general.architecture "clip" or "clip.*", or any "clip.*" key).
	IsProjector bool
	// Projector capabilities used only during catalog resolution.
	AudioInput, AudioOutput, VisionInput   bool
	AudioType, AudioGenType, ProjectorType string
	// IsDrafter is true for speculative-decoding drafter architectures
	// (general.architecture "dflash" or "dflash.*", e.g. the Muse Glimmer
	// 1.5 DFlash-2 drafter files). Drafter files are auxiliary companions,
	// never standalone model weights.
	IsDrafter bool
}

// ToStoreMetadata converts Info to the frozen 1A store.GGUFMetadata shape
// (docs/contracts/store-layout.md §3.3). FileType is the general.file_type
// enum value as a decimal string (matching the "file_type": "1" contract
// example); counts are clamped to the target int range.
func (i Info) ToStoreMetadata() store.GGUFMetadata {
	return store.GGUFMetadata{
		Architecture:  i.Architecture,
		ContextLength: clampToInt64(i.ContextLength),
		QuantType:     i.QuantType,
		LayerCount:    clampToInt(i.LayerCount),
		KVHeads:       clampToInt(i.KVHeads),
		HeadDim:       clampToInt(i.HeadDim),
		FileType:      strconv.FormatUint(uint64(i.FileType), 10),
	}
}

func clampToInt64(v uint64) int64 {
	if v > math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(v)
}

func clampToInt(v uint64) int {
	if v > math.MaxInt64 {
		return math.MaxInt64
	}
	return int(v)
}
