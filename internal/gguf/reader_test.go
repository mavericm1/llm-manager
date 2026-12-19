package gguf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Synthetic GGUF v2/v3 generator helper.
// ---------------------------------------------------------------------------

type ggufBuilder struct {
	buf     bytes.Buffer
	kvCount uint64
}

func newBuilder(version uint32, tensorCount, kvCount uint64) *ggufBuilder {
	b := &ggufBuilder{}
	b.writeString(Magic)
	putU32(b, version)
	putU64(b, tensorCount)
	putU64(b, kvCount)
	return b
}

func (b *ggufBuilder) bytes() []byte { return b.buf.Bytes() }

func (b *ggufBuilder) writeString(s string) { _, _ = b.buf.WriteString(s) }
func (b *ggufBuilder) write(p []byte)       { _, _ = b.buf.Write(p) }

func putU16(b *ggufBuilder, v uint16) {
	var x [2]byte
	binary.LittleEndian.PutUint16(x[:], v)
	b.write(x[:])
}

func putU32(b *ggufBuilder, v uint32) {
	var x [4]byte
	binary.LittleEndian.PutUint32(x[:], v)
	b.write(x[:])
}

func putU64(b *ggufBuilder, v uint64) {
	var x [8]byte
	binary.LittleEndian.PutUint64(x[:], v)
	b.write(x[:])
}

func (b *ggufBuilder) kvHead(key string, vt uint32) {
	putU64(b, uint64(len(key)))
	b.writeString(key)
	putU32(b, vt)
}

func (b *ggufBuilder) kvString(key, val string) {
	b.kvHead(key, TypeString)
	putU64(b, uint64(len(val)))
	b.writeString(val)
	b.kvCount++
}

func (b *ggufBuilder) kvUint(key string, vt uint32, v uint64) {
	b.kvHead(key, vt)
	switch vt {
	case TypeUInt8, TypeInt8:
		b.write([]byte{byte(v)})
	case TypeUInt16, TypeInt16:
		putU16(b, uint16(v))
	case TypeUInt32, TypeInt32:
		putU32(b, uint32(v))
	case TypeUInt64, TypeInt64:
		putU64(b, v)
	default:
		panic(fmt.Sprintf("gguf test: kvUint with type %d", vt))
	}
	b.kvCount++
}

func (b *ggufBuilder) kvBool(key string, v byte) {
	b.kvHead(key, TypeBool)
	b.write([]byte{v})
	b.kvCount++
}

func (b *ggufBuilder) kvFloat32(key string, f float32) {
	b.kvHead(key, TypeFloat32)
	putU32(b, math.Float32bits(f))
	b.kvCount++
}

func (b *ggufBuilder) kvFloat64(key string, f float64) {
	b.kvHead(key, TypeFloat64)
	putU64(b, math.Float64bits(f))
	b.kvCount++
}

// kvArray writes an array KV; encodeElem writes each element payload.
func (b *ggufBuilder) kvArray(key string, elemType uint32, count uint64, encodeElem func(*ggufBuilder, uint64)) {
	b.kvHead(key, TypeArray)
	putU32(b, elemType)
	putU64(b, count)
	for i := uint64(0); i < count; i++ {
		encodeElem(b, i)
	}
	b.kvCount++
}

// encodeNestedArray returns an element encoder writing one nested array
// payload (a single-child chain). depth counts the current nesting level;
// at maxDepth the innermost level is a single uint32 element.
func (b *ggufBuilder) encodeNestedArray(depth, maxDepth int) func(*ggufBuilder, uint64) {
	return func(nb *ggufBuilder, _ uint64) {
		if depth >= maxDepth {
			putU32(nb, TypeUInt32)
			putU64(nb, 1)
			putU32(nb, 42)
			return
		}
		putU32(nb, TypeArray)
		putU64(nb, 1)
		b.encodeNestedArray(depth+1, maxDepth)(nb, 0)
	}
}

func encodeStringElem(b *ggufBuilder, i uint64) {
	s := fmt.Sprintf("tok-%d", i)
	putU64(b, uint64(len(s)))
	b.writeString(s)
}

func encodeUint32Elem(b *ggufBuilder, i uint64) { putU32(b, uint32(i)) }

func encodeFloat32Elem(b *ggufBuilder, i uint64) { putU32(b, math.Float32bits(float32(i))) }

func encodeBoolElem(b *ggufBuilder, i uint64) { b.write([]byte{byte(i % 2)}) }

// headerOnly returns the 24-byte GGUF v3 header prefix of a one-KV file.
func headerOnly(kvCount uint64) []byte {
	b := newBuilder(Version3, 1, kvCount)
	return b.bytes()
}

// ---------------------------------------------------------------------------
// Real fixture test.
// ---------------------------------------------------------------------------

func TestParseRealFixture(t *testing.T) {
	info, err := ParseFile("../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatalf("ParseFile: %v", err)
	}
	if info.Version != Version3 {
		t.Errorf("Version = %d, want 3", info.Version)
	}
	if info.TensorCount != 48 {
		t.Errorf("TensorCount = %d, want 48", info.TensorCount)
	}
	if info.KVCount != 19 {
		t.Errorf("KVCount = %d, want 19", info.KVCount)
	}
	if info.Architecture != "llama" {
		t.Errorf("Architecture = %q, want llama", info.Architecture)
	}
	if info.Name != "llama" {
		t.Errorf("Name = %q, want llama", info.Name)
	}
	if info.LayerCount != 5 {
		t.Errorf("LayerCount = %d, want 5", info.LayerCount)
	}
	if info.AttentionHeads != 8 {
		t.Errorf("AttentionHeads = %d, want 8", info.AttentionHeads)
	}
	if info.KVHeads != 4 {
		t.Errorf("KVHeads = %d, want 4", info.KVHeads)
	}
	if info.EmbeddingLength != 64 {
		t.Errorf("EmbeddingLength = %d, want 64", info.EmbeddingLength)
	}
	if info.HeadDim != 8 {
		t.Errorf("HeadDim = %d, want 8 (derived 64/8)", info.HeadDim)
	}
	if info.ContextLength != 2048 {
		t.Errorf("ContextLength = %d, want 2048", info.ContextLength)
	}
	if info.HasFileType {
		t.Error("HasFileType = true, want false (no general.file_type key)")
	}
	if info.QuantType != "F32" {
		t.Errorf("QuantType = %q, want F32", info.QuantType)
	}
	if info.HasSplit {
		t.Error("HasSplit = true, want false")
	}
	if info.IsProjector {
		t.Error("IsProjector = true, want false")
	}

	want := store.GGUFMetadata{
		Architecture:  "llama",
		ContextLength: 2048,
		QuantType:     "F32",
		LayerCount:    5,
		KVHeads:       4,
		HeadDim:       8,
		FileType:      "0",
	}
	if got := info.ToStoreMetadata(); got != want {
		t.Errorf("ToStoreMetadata() = %+v, want %+v", got, want)
	}
}

// ---------------------------------------------------------------------------
// Synthetic v2 & v3 parsing.
// ---------------------------------------------------------------------------

func TestParseSyntheticAllValueTypes(t *testing.T) {
	for _, version := range []uint32{Version2, Version3} {
		t.Run(fmt.Sprintf("v%d", version), func(t *testing.T) {
			b := newBuilder(version, 7, 25)
			b.kvString("general.architecture", "llama")
			b.kvString("general.name", "test-model")
			b.kvUint("general.file_type", TypeUInt32, 15) // Q4_K_M
			// Every value type as a (skipped) scalar or composite.
			b.kvUint("t.uint8", TypeUInt8, 255)
			b.kvUint("t.int8", TypeInt8, 255) // -1 as raw byte
			b.kvUint("t.uint16", TypeUInt16, 65535)
			b.kvUint("t.int16", TypeInt16, 65535)
			b.kvUint("t.uint32", TypeUInt32, 4294967295)
			b.kvUint("t.int32", TypeInt32, 4294967295)
			b.kvFloat32("t.float32", 1.5)
			b.kvBool("t.bool", 1)
			b.kvUint("t.uint64", TypeUInt64, 1<<63)
			b.kvUint("t.int64", TypeInt64, 1<<63)
			b.kvFloat64("t.float64", 2.5)
			b.kvString("t.string", "hello")
			b.kvArray("t.array.int32", TypeInt32, 4, encodeUint32Elem)
			b.kvArray("t.array.string", TypeString, 3, encodeStringElem)
			b.kvArray("t.array.bool", TypeBool, 3, encodeBoolElem)
			b.kvArray("t.array.nested", TypeArray, 2, b.encodeNestedArray(1, 3))
			// Architecture-dependent metadata.
			b.kvUint("llama.block_count", TypeUInt32, 5)
			b.kvUint("llama.attention.head_count", TypeUInt32, 8)
			b.kvUint("llama.attention.head_count_kv", TypeUInt32, 4)
			b.kvUint("llama.attention.key_length", TypeUInt32, 128)
			b.kvUint("llama.embedding_length", TypeUInt32, 1024)
			b.kvUint("llama.context_length", TypeUInt32, 4096)

			info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
			if err != nil {
				t.Fatalf("Parse: %v", err)
			}
			if info.Version != version {
				t.Errorf("Version = %d, want %d", info.Version, version)
			}
			if info.TensorCount != 7 || info.KVCount != 25 {
				t.Errorf("TensorCount/KVCount = %d/%d, want 7/25", info.TensorCount, info.KVCount)
			}
			if info.Architecture != "llama" || info.Name != "test-model" {
				t.Errorf("Architecture/Name = %q/%q", info.Architecture, info.Name)
			}
			if !info.HasFileType || info.FileType != 15 || info.QuantType != "Q4_K_M" {
				t.Errorf("file type = %d (has %v), QuantType = %q, want 15/Q4_K_M", info.FileType, info.HasFileType, info.QuantType)
			}
			if info.LayerCount != 5 || info.ContextLength != 4096 || info.EmbeddingLength != 1024 {
				t.Errorf("layers/ctx/emb = %d/%d/%d, want 5/4096/1024", info.LayerCount, info.ContextLength, info.EmbeddingLength)
			}
			if info.AttentionHeads != 8 || info.KVHeads != 4 {
				t.Errorf("heads = %d/%d, want 8/4", info.AttentionHeads, info.KVHeads)
			}
			if info.HeadDim != 128 {
				t.Errorf("HeadDim = %d, want 128 (explicit key_length)", info.HeadDim)
			}
			if info.HasSplit || info.IsProjector {
				t.Error("HasSplit/IsProjector should be false")
			}
		})
	}
}

func TestParseKVHeadsDefaultsToAttentionHeads(t *testing.T) {
	b := newBuilder(Version3, 1, 2)
	b.kvString("general.architecture", "llama")
	b.kvUint("llama.attention.head_count", TypeUInt32, 8)

	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if info.KVHeads != 8 {
		t.Errorf("KVHeads = %d, want default 8 (= AttentionHeads)", info.KVHeads)
	}
	if info.HeadDim != 0 {
		t.Errorf("HeadDim = %d, want 0 (no embedding_length)", info.HeadDim)
	}
}

func TestParseHeadDimDerivedVsExplicit(t *testing.T) {
	t.Run("derived when divisible", func(t *testing.T) {
		b := newBuilder(Version3, 1, 3)
		b.kvString("general.architecture", "llama")
		b.kvUint("llama.attention.head_count", TypeUInt32, 8)
		b.kvUint("llama.embedding_length", TypeUInt32, 64)

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.HeadDim != 8 {
			t.Errorf("HeadDim = %d, want derived 8", info.HeadDim)
		}
	})
	t.Run("zero when not divisible", func(t *testing.T) {
		b := newBuilder(Version3, 1, 3)
		b.kvString("general.architecture", "llama")
		b.kvUint("llama.attention.head_count", TypeUInt32, 8)
		b.kvUint("llama.embedding_length", TypeUInt32, 100)

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.HeadDim != 0 {
			t.Errorf("HeadDim = %d, want 0 (100 not divisible by 8)", info.HeadDim)
		}
	})
	t.Run("explicit key_length wins", func(t *testing.T) {
		b := newBuilder(Version3, 1, 4)
		b.kvString("general.architecture", "llama")
		b.kvUint("llama.attention.head_count", TypeUInt32, 8)
		b.kvUint("llama.embedding_length", TypeUInt32, 64)
		b.kvUint("llama.attention.key_length", TypeUInt32, 96)

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.HeadDim != 96 {
			t.Errorf("HeadDim = %d, want explicit 96", info.HeadDim)
		}
	})
}

func TestParseArchitectureOrderIndependence(t *testing.T) {
	// general.architecture and general.file_type appear AFTER the <arch>.*
	// keys: suffix matching must not depend on KV order.
	b := newBuilder(Version3, 1, 7)
	b.kvUint("llama.block_count", TypeUInt32, 5)
	b.kvUint("llama.attention.head_count", TypeUInt32, 8)
	b.kvUint("llama.attention.head_count_kv", TypeUInt32, 2)
	b.kvUint("llama.embedding_length", TypeUInt32, 64)
	b.kvUint("llama.context_length", TypeUInt32, 2048)
	b.kvString("general.architecture", "llama")
	b.kvUint("general.file_type", TypeUInt32, 7) // Q8_0

	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if info.Architecture != "llama" {
		t.Errorf("Architecture = %q, want llama", info.Architecture)
	}
	if !info.HasFileType || info.FileType != 7 || info.QuantType != "Q8_0" {
		t.Errorf("QuantType = %q (has %v, ft %d), want Q8_0", info.QuantType, info.HasFileType, info.FileType)
	}
	if info.KVHeads != 2 || info.HeadDim != 8 {
		t.Errorf("KVHeads/HeadDim = %d/%d, want 2/8", info.KVHeads, info.HeadDim)
	}
}

func TestParseLargeTokenizerArraysSkipped(t *testing.T) {
	const vocab = 200_000
	b := newBuilder(Version3, 3, 6)
	b.kvString("general.architecture", "llama")
	b.kvArray("tokenizer.ggml.tokens", TypeString, vocab, encodeStringElem)
	b.kvArray("tokenizer.ggml.scores", TypeFloat32, vocab, encodeFloat32Elem)
	b.kvArray("tokenizer.ggml.token_type", TypeInt32, vocab, encodeUint32Elem)
	b.kvUint("llama.block_count", TypeUInt32, 2)
	b.kvUint("llama.attention.head_count", TypeUInt32, 4)

	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil {
		t.Fatalf("Parse with large arrays: %v", err)
	}
	if info.Architecture != "llama" || info.LayerCount != 2 || info.AttentionHeads != 4 || info.KVHeads != 4 {
		t.Errorf("info = %+v, want llama/2/4/4", info)
	}
}

func TestParseProjectorDetection(t *testing.T) {
	t.Run("clip architecture", func(t *testing.T) {
		b := newBuilder(Version3, 2, 2)
		b.kvString("general.architecture", "clip")
		b.kvUint("clip.embedding_length", TypeUInt32, 512)

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if !info.IsProjector {
			t.Error("IsProjector = false, want true for clip architecture")
		}
	})
	t.Run("clip.* keys with llama architecture", func(t *testing.T) {
		b := newBuilder(Version3, 2, 3)
		b.kvString("general.architecture", "llama")
		b.kvFloat32("clip.projector_scale", 1.0)
		b.kvUint("llama.block_count", TypeUInt32, 2)

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if !info.IsProjector {
			t.Error("IsProjector = false, want true when clip.* keys are present")
		}
	})
	t.Run("plain model is not a projector", func(t *testing.T) {
		b := newBuilder(Version3, 2, 2)
		b.kvString("general.architecture", "llama")
		b.kvUint("llama.block_count", TypeUInt32, 2)

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.IsProjector {
			t.Error("IsProjector = true, want false")
		}
	})
}

// ---------------------------------------------------------------------------
// Muse Glimmer 1.5 (30B dense multimodal, llama.cpp b13494): the main
// "muse-glimmer" weights, the "clip" vision projector with the
// "muse-glimmer-1.5" projector type and the "dflash" DFlash-2
// speculative-decoding drafter.
// ---------------------------------------------------------------------------

func TestParseMuseGlimmer15MainModel(t *testing.T) {
	// Realistic synthetic header of Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
	// (meta-models/Muse-Glimmer-1.5-30B-GGUF, general.file_type 14 =
	// Q4_K_S, 52 layers, 6656 embedding, 32 query / 2 KV heads,
	// key_length 128, 1048576 context, sliding-window pattern bool[52]).
	b := newBuilder(Version3, 512, 11)
	b.kvString("general.architecture", "muse-glimmer")
	b.kvString("general.name", "Muse-Glimmer-1.5-30B-INT4-Q4_K")
	b.kvUint("general.file_type", TypeUInt32, 14) // Q4_K_S
	b.kvUint("muse-glimmer.block_count", TypeUInt32, 52)
	b.kvUint("muse-glimmer.embedding_length", TypeUInt32, 6656)
	b.kvUint("muse-glimmer.attention.head_count", TypeUInt32, 32)
	b.kvUint("muse-glimmer.attention.head_count_kv", TypeUInt32, 2)
	b.kvUint("muse-glimmer.attention.key_length", TypeUInt32, 128)
	b.kvUint("muse-glimmer.context_length", TypeUInt32, 1048576)
	b.kvUint("muse-glimmer.attention.sliding_window", TypeUInt32, 2048)
	b.kvArray("muse-glimmer.attention.sliding_window_pattern", TypeBool, 52, encodeBoolElem)

	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if info.Architecture != "muse-glimmer" {
		t.Errorf("Architecture = %q, want muse-glimmer", info.Architecture)
	}
	if info.LayerCount != 52 {
		t.Errorf("LayerCount = %d, want 52", info.LayerCount)
	}
	if info.EmbeddingLength != 6656 {
		t.Errorf("EmbeddingLength = %d, want 6656", info.EmbeddingLength)
	}
	if info.AttentionHeads != 32 || info.KVHeads != 2 {
		t.Errorf("heads = %d/%d, want 32/2", info.AttentionHeads, info.KVHeads)
	}
	if info.HeadDim != 128 {
		t.Errorf("HeadDim = %d, want 128 (explicit key_length)", info.HeadDim)
	}
	if info.ContextLength != 1048576 {
		t.Errorf("ContextLength = %d, want 1048576", info.ContextLength)
	}
	if !info.HasFileType || info.FileType != 14 || info.QuantType != "Q4_K_S" {
		t.Errorf("file type = %d (has %v), QuantType = %q, want 14/Q4_K_S", info.FileType, info.HasFileType, info.QuantType)
	}
	if info.IsProjector || info.IsDrafter {
		t.Errorf("IsProjector/IsDrafter = %v/%v, want false/false for the main weights", info.IsProjector, info.IsDrafter)
	}
}

func TestParseMuseGlimmer15Projector(t *testing.T) {
	// mmproj-Muse-Glimmer-1.5-30B-INT4.gguf: clip architecture carrying
	// the muse-glimmer-1.5 vision projector type.
	b := newBuilder(Version3, 200, 4)
	b.kvString("general.architecture", "clip")
	b.kvString("general.name", "mmproj-Muse-Glimmer-1.5-30B-INT4")
	b.kvString("clip.vision.projector_type", "muse-glimmer-1.5")
	b.kvUint("clip.embedding_length", TypeUInt32, 1536)

	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if info.Architecture != "clip" {
		t.Errorf("Architecture = %q, want clip", info.Architecture)
	}
	if !info.IsProjector {
		t.Error("IsProjector = false, want true for the muse-glimmer-1.5 projector")
	}
	if info.IsDrafter {
		t.Error("IsDrafter = true, want false for the vision projector")
	}
}

func TestParseMuseGlimmer15Drafter(t *testing.T) {
	// dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf: the 5-layer DFlash-2
	// speculative drafter (general.architecture "dflash").
	b := newBuilder(Version3, 40, 3)
	b.kvString("general.architecture", "dflash")
	b.kvString("general.name", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K")
	b.kvArray("dflash.target_layers", TypeInt32, 5, encodeUint32Elem)

	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if info.Architecture != "dflash" {
		t.Errorf("Architecture = %q, want dflash", info.Architecture)
	}
	if !info.IsDrafter {
		t.Error("IsDrafter = false, want true for the dflash drafter")
	}
	if info.IsProjector {
		t.Error("IsProjector = true, want false for the drafter")
	}

	t.Run("dflash.* architecture prefix", func(t *testing.T) {
		b := newBuilder(Version3, 1, 1)
		b.kvString("general.architecture", "dflash.v2")
		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if !info.IsDrafter {
			t.Error("IsDrafter = false, want true for a dflash.* architecture")
		}
	})
}

func TestParseSplitKeys(t *testing.T) {
	b := newBuilder(Version3, 10, 4)
	b.kvString("general.architecture", "llama")
	b.kvUint("split.no", TypeUInt32, 2)
	b.kvUint("split.count", TypeUInt32, 4)
	b.kvUint("split.tensors.count", TypeUInt64, 100)
	b.kvUint("llama.block_count", TypeUInt32, 2)

	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if !info.HasSplit || info.SplitNo != 2 || info.SplitCount != 4 || info.SplitTensorCount != 100 {
		t.Errorf("split = has %v no %d count %d tensors %d, want true/2/4/100", info.HasSplit, info.SplitNo, info.SplitCount, info.SplitTensorCount)
	}
}

// ---------------------------------------------------------------------------
// Per-layer attention integer arrays (Gemma 4 / Nemotron H hybrid layers
// store e.g. attention.head_count_kv as one int per layer; 0 marks the
// non-attention Mamba layers). The reader must take the per-layer maximum
// as a conservative upper bound instead of rejecting value type 9.
// ---------------------------------------------------------------------------

// encodeInt32Slice returns an element encoder writing values[i].
func encodeInt32Slice(values []int32) func(*ggufBuilder, uint64) {
	return func(nb *ggufBuilder, i uint64) { putU32(nb, uint32(values[i])) }
}

// encodeInt16Slice returns an element encoder writing values[i].
func encodeInt16Slice(values []int16) func(*ggufBuilder, uint64) {
	return func(nb *ggufBuilder, i uint64) { putU16(nb, uint16(values[i])) }
}

func TestParsePerLayerAttentionArrays(t *testing.T) {
	t.Run("head_count_kv int32 array yields the per-layer maximum", func(t *testing.T) {
		b := newBuilder(Version3, 1, 3)
		b.kvString("general.architecture", "gemma4")
		b.kvUint("gemma4.attention.head_count", TypeUInt32, 8)
		b.kvArray("gemma4.attention.head_count_kv", TypeInt32, 5, encodeInt32Slice([]int32{0, 4, 0, 8, 4}))

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.KVHeads != 8 {
			t.Errorf("KVHeads = %d, want 8 (max across layers)", info.KVHeads)
		}
		if info.AttentionHeads != 8 {
			t.Errorf("AttentionHeads = %d, want 8 (scalar)", info.AttentionHeads)
		}
	})
	t.Run("head_count uint16 array and KVHeads default", func(t *testing.T) {
		b := newBuilder(Version3, 1, 2)
		b.kvString("general.architecture", "nemotron_h")
		b.kvArray("nemotron_h.attention.head_count", TypeUInt16, 3, func(nb *ggufBuilder, i uint64) {
			putU16(nb, []uint16{4, 16, 4}[i])
		})

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.AttentionHeads != 16 {
			t.Errorf("AttentionHeads = %d, want 16 (max across layers)", info.AttentionHeads)
		}
		if info.KVHeads != 16 {
			t.Errorf("KVHeads = %d, want 16 (defaulted to AttentionHeads)", info.KVHeads)
		}
	})
	t.Run("key_length array wins over derivation", func(t *testing.T) {
		b := newBuilder(Version3, 1, 4)
		b.kvString("general.architecture", "gemma4")
		b.kvUint("gemma4.attention.head_count", TypeUInt32, 16)
		b.kvUint("gemma4.embedding_length", TypeUInt32, 512) // would derive 32
		b.kvArray("gemma4.attention.key_length", TypeUInt32, 3, func(nb *ggufBuilder, i uint64) {
			putU32(nb, []uint32{128, 128, 0}[i])
		})

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.HeadDim != 128 {
			t.Errorf("HeadDim = %d, want explicit array max 128 (not derived 32)", info.HeadDim)
		}
	})
	t.Run("zero-only array yields 0", func(t *testing.T) {
		b := newBuilder(Version3, 1, 3)
		b.kvString("general.architecture", "gemma4")
		b.kvUint("gemma4.attention.head_count", TypeUInt32, 8)
		b.kvArray("gemma4.attention.head_count_kv", TypeInt32, 3, encodeInt32Slice([]int32{0, 0, 0}))

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.KVHeads != 0 {
			t.Errorf("KVHeads = %d, want 0 (explicit zero-only array)", info.KVHeads)
		}
	})
	t.Run("empty array yields 0", func(t *testing.T) {
		b := newBuilder(Version3, 1, 2)
		b.kvString("general.architecture", "gemma4")
		b.kvArray("gemma4.attention.head_count_kv", TypeInt32, 0, encodeInt32Slice(nil))

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.KVHeads != 0 {
			t.Errorf("KVHeads = %d, want 0 (empty array)", info.KVHeads)
		}
	})
	t.Run("uint8 elements are unsigned, not sign-extended", func(t *testing.T) {
		vals := []byte{200, 250, 3}
		b := newBuilder(Version3, 1, 2)
		b.kvString("general.architecture", "gemma4")
		b.kvArray("gemma4.attention.head_count_kv", TypeUInt8, 3, func(nb *ggufBuilder, i uint64) {
			nb.write(vals[i : i+1])
		})

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.KVHeads != 250 {
			t.Errorf("KVHeads = %d, want 250 (unsigned max)", info.KVHeads)
		}
	})
	t.Run("negative signed element rejected", func(t *testing.T) {
		b := newBuilder(Version3, 1, 2)
		b.kvString("general.architecture", "gemma4")
		b.kvArray("gemma4.attention.head_count_kv", TypeInt16, 2, encodeInt16Slice([]int16{-1, 4}))

		_, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if !errors.Is(err, ErrMalformedHeader) {
			t.Fatalf("Parse error = %v, want ErrMalformedHeader", err)
		}
	})
	t.Run("scalar path unchanged for these keys", func(t *testing.T) {
		b := newBuilder(Version3, 1, 2)
		b.kvString("general.architecture", "llama")
		b.kvUint("llama.attention.head_count_kv", TypeUInt32, 4)

		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if info.KVHeads != 4 {
			t.Errorf("KVHeads = %d, want scalar 4", info.KVHeads)
		}
	})
}

func TestParsePerLayerArrayMalformed(t *testing.T) {
	// perLayerKV builds a one-KV file whose head_count_kv is an array with
	// the given element type and a single encoded element payload.
	perLayerKV := func(elemType uint32, encodeElem func(*ggufBuilder, uint64)) []byte {
		b := newBuilder(Version3, 1, 1)
		b.kvArray("gemma4.attention.head_count_kv", elemType, 1, encodeElem)
		return b.bytes()
	}

	tests := []struct {
		name    string
		input   []byte
		limits  Limits
		wantErr error
	}{
		{
			name:    "string element type rejected",
			input:   perLayerKV(TypeString, encodeStringElem),
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "nested array element type rejected",
			input:   perLayerKV(TypeArray, encodeUint32Elem),
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "float32 element type rejected",
			input:   perLayerKV(TypeFloat32, encodeFloat32Elem),
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "bool element type rejected",
			input:   perLayerKV(TypeBool, encodeBoolElem),
			wantErr: ErrMalformedHeader,
		},
		{
			name: "oversized array rejected",
			input: func() []byte {
				b := newBuilder(Version3, 1, 1)
				b.kvArray("gemma4.attention.head_count_kv", TypeInt32, 5, encodeInt32Slice([]int32{1, 2, 3, 4, 5}))
				return b.bytes()
			}(),
			limits:  Limits{MaxArrayLen: 2},
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			// 24 (fixed header) + 8 (key len) + 30 (key) + 4 (value
			// type) + 4 (elem type) + 8 (count) = 78 bytes: the budget
			// covers everything except the first element.
			name: "array elements bounded by MaxHeaderBytes",
			input: func() []byte {
				b := newBuilder(Version3, 1, 1)
				b.kvArray("gemma4.attention.head_count_kv", TypeInt32, 4, encodeInt32Slice([]int32{1, 2, 3, 4}))
				return b.bytes()
			}(),
			limits:  Limits{MaxHeaderBytes: 78},
			wantErr: ErrHeaderLimitExceeded,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse(bytes.NewReader(tc.input), tc.limits)
			if err == nil {
				t.Fatalf("Parse succeeded, want error %v", tc.wantErr)
			}
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Parse error = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Malformed / adversarial inputs: zero panics, exact typed errors.
// ---------------------------------------------------------------------------

// malformedKV builds a one-KV file whose single KV has the given raw value
// bytes appended after the key/type head.
func malformedKV(key string, vt uint32, valueBytes ...byte) []byte {
	b := &ggufBuilder{}
	b.writeString(Magic)
	putU32(b, Version3)
	putU64(b, 1) // tensor count
	putU64(b, 1) // kv count
	b.kvHead(key, vt)
	b.write(valueBytes)
	return b.bytes()
}

func TestParseMalformed(t *testing.T) {
	archKV := func() []byte {
		b := newBuilder(Version3, 1, 1)
		b.kvString("general.architecture", "llama")
		return b.bytes()
	}

	tests := []struct {
		name    string
		input   []byte
		limits  Limits
		wantErr error
	}{
		{
			name:    "bad magic",
			input:   append([]byte("XXXX"), archKV()[4:]...),
			wantErr: ErrInvalidMagic,
		},
		{
			name:    "empty input",
			input:   nil,
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "truncated magic",
			input:   []byte("GGU"),
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "version 1",
			input:   newBuilder(1, 1, 1).bytes(),
			wantErr: ErrUnsupportedVersion,
		},
		{
			name:    "version 99",
			input:   newBuilder(99, 1, 1).bytes(),
			wantErr: ErrUnsupportedVersion,
		},
		{
			name:    "truncated header",
			input:   archKV()[:20],
			wantErr: ErrMalformedHeader,
		},
		{
			name: "absurd kv_count",
			input: func() []byte {
				return newBuilder(Version3, 1, ^uint64(0)).bytes()
			}(),
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name: "absurd key length",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, ^uint64(0))
				return b.bytes()
			}(),
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name: "absurd string length",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, 20) // len("general.architecture")
				b.writeString("general.architecture")
				putU32(b, TypeString)
				putU64(b, ^uint64(0))
				return b.bytes()
			}(),
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name:    "unknown value type",
			input:   malformedKV("abc", 13, 0),
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "unknown value type 255",
			input:   malformedKV("abc", 255, 0),
			wantErr: ErrMalformedHeader,
		},
		{
			name: "unknown array element type",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, 3)
				b.writeString("abc")
				putU32(b, TypeArray)
				putU32(b, 200) // bogus element type
				putU64(b, 1)
				return b.bytes()
			}(),
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "invalid bool value",
			input:   malformedKV("flag!", TypeBool, 2),
			wantErr: ErrMalformedHeader,
		},
		{
			name: "invalid bool in array",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, 3)
				b.writeString("arr")
				putU32(b, TypeArray)
				putU32(b, TypeBool)
				putU64(b, 2)
				b.write([]byte{0, 7})
				return b.bytes()
			}(),
			wantErr: ErrMalformedHeader,
		},
		{
			name: "nested array depth overflow",
			input: func() []byte {
				b := newBuilder(Version3, 1, 1)
				// 5 levels of array nesting; MaxArrayDepth is 4.
				b.kvArray("deep", TypeArray, 1, b.encodeNestedArray(1, 5))
				return b.bytes()
			}(),
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name:    "MaxHeaderBytes exceeded",
			input:   archKV(),
			limits:  Limits{MaxHeaderBytes: 16},
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name: "MaxKeyLen exceeded",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, 5000)
				return b.bytes()
			}(),
			limits:  Limits{MaxKeyLen: 100},
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name:    "MaxStringLen exceeded",
			input:   archKV(),
			limits:  Limits{MaxStringLen: 4},
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name: "MaxArrayLen exceeded",
			input: func() []byte {
				b := newBuilder(Version3, 1, 1)
				b.kvArray("big", TypeUInt32, 100, encodeUint32Elem)
				return b.bytes()
			}(),
			limits:  Limits{MaxArrayLen: 10},
			wantErr: ErrHeaderLimitExceeded,
		},
		{
			name: "architecture wrong type",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, 20)
				b.writeString("general.architecture")
				putU32(b, TypeUInt32)
				putU32(b, 1)
				return b.bytes()
			}(),
			wantErr: ErrMalformedHeader,
		},
		{
			name: "negative context_length",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, 20)
				b.writeString("llama.context_length")
				putU32(b, TypeInt32)
				neg := int32(-1)
				putU32(b, uint32(neg))
				return b.bytes()
			}(),
			wantErr: ErrMalformedHeader,
		},
		{
			name:    "bool as metadata value",
			input:   malformedKV("llama.block_count", TypeBool, 1),
			wantErr: ErrMalformedHeader,
		},
		{
			name: "split.no overflow uint16",
			input: func() []byte {
				b := &ggufBuilder{}
				b.write(headerOnly(1))
				putU64(b, 8)
				b.writeString("split.no")
				putU32(b, TypeUInt64)
				putU64(b, 70000)
				return b.bytes()
			}(),
			wantErr: ErrMalformedHeader,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse(bytes.NewReader(tc.input), tc.limits)
			if err == nil {
				t.Fatalf("Parse succeeded, want error %v", tc.wantErr)
			}
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Parse error = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

func TestParseMaxKVCountExceeded(t *testing.T) {
	b := newBuilder(Version3, 1, 2)
	b.kvString("general.architecture", "llama")
	b.kvUint("llama.block_count", TypeUInt32, 2)

	_, err := Parse(bytes.NewReader(b.bytes()), Limits{MaxKVCount: 1})
	if !errors.Is(err, ErrHeaderLimitExceeded) {
		t.Fatalf("Parse error = %v, want ErrHeaderLimitExceeded", err)
	}
}

func TestParseTruncatedPrefixesNeverPanic(t *testing.T) {
	b := newBuilder(Version3, 48, 5)
	b.kvString("general.architecture", "llama")
	b.kvArray("tokenizer.ggml.tokens", TypeString, 64, encodeStringElem)
	b.kvArray("tokenizer.ggml.scores", TypeFloat32, 64, encodeFloat32Elem)
	b.kvUint("llama.block_count", TypeUInt32, 5)
	b.kvUint("llama.attention.head_count", TypeUInt32, 8)
	data := b.bytes()

	for l := 0; l < len(data); l++ {
		info, err := Parse(bytes.NewReader(data[:l]), DefaultLimits())
		if err == nil {
			t.Fatalf("prefix of length %d parsed successfully, want truncation error", l)
		}
		if !errors.Is(err, ErrMalformedHeader) && !errors.Is(err, ErrHeaderLimitExceeded) {
			t.Fatalf("prefix of length %d: error = %v, want malformed/limit error", l, err)
		}
		if info != (Info{}) {
			t.Fatalf("prefix of length %d returned non-zero Info on error", l)
		}
	}
}

func TestParseFileMissing(t *testing.T) {
	_, err := ParseFile("../../testdata/models/does-not-exist.gguf")
	if err == nil {
		t.Fatal("ParseFile on missing file succeeded, want error")
	}
}

func TestParseZeroLimitsUseDefaults(t *testing.T) {
	b := newBuilder(Version3, 1, 1)
	b.kvString("general.architecture", "llama")

	info, err := Parse(bytes.NewReader(b.bytes()), Limits{})
	if err != nil {
		t.Fatalf("Parse with zero Limits: %v", err)
	}
	if info.Architecture != "llama" {
		t.Errorf("Architecture = %q, want llama", info.Architecture)
	}
}