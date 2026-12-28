package gguf

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

// Default Limits (ARCHITECTURE.md §3 pull transaction step 5: bounded
// header reads). Every field is a hard ceiling; a zero or negative field
// falls back to its safe default via withDefaults.
const (
	// DefaultMaxHeaderBytes bounds the whole parsed header region: 32 MiB
	// is plenty for large vocabularies while strictly bounded.
	DefaultMaxHeaderBytes = 32 << 20 // 32 MiB
	// DefaultMaxKVCount bounds the number of key/value metadata pairs.
	DefaultMaxKVCount = 16384
	// DefaultMaxKeyLen bounds a single metadata key length.
	DefaultMaxKeyLen = 4096
	// DefaultMaxStringLen bounds any retained or skipped string value.
	DefaultMaxStringLen = 1 << 20 // 1 MiB
	// DefaultMaxArrayLen bounds array element counts when skipping.
	DefaultMaxArrayLen = 2_000_000
	// DefaultMaxArrayDepth bounds array-of-array nesting while skipping.
	DefaultMaxArrayDepth = 4
)

// Limits are the hard ceilings enforced by Parse. Values that would exceed
// any limit are rejected with ErrHeaderLimitExceeded before allocation.
type Limits struct {
	// MaxHeaderBytes bounds every byte consumed while parsing the header
	// (including skipped values).
	MaxHeaderBytes int64
	// MaxKVCount bounds the header kv_count.
	MaxKVCount uint64
	// MaxKeyLen bounds a single key length.
	MaxKeyLen uint64
	// MaxStringLen bounds string values (retained or skipped, element-wise).
	MaxStringLen uint64
	// MaxArrayLen bounds array element counts.
	MaxArrayLen uint64
	// MaxArrayDepth bounds array-of-array nesting depth.
	MaxArrayDepth int
}

// DefaultLimits returns the safe default limits.
func DefaultLimits() Limits {
	return Limits{
		MaxHeaderBytes: DefaultMaxHeaderBytes,
		MaxKVCount:     DefaultMaxKVCount,
		MaxKeyLen:      DefaultMaxKeyLen,
		MaxStringLen:   DefaultMaxStringLen,
		MaxArrayLen:    DefaultMaxArrayLen,
		MaxArrayDepth:  DefaultMaxArrayDepth,
	}
}

// withDefaults replaces zero or negative fields with their safe defaults.
func (l Limits) withDefaults() Limits {
	d := DefaultLimits()
	if l.MaxHeaderBytes <= 0 {
		l.MaxHeaderBytes = d.MaxHeaderBytes
	}
	if l.MaxKVCount <= 0 {
		l.MaxKVCount = d.MaxKVCount
	}
	if l.MaxKeyLen <= 0 {
		l.MaxKeyLen = d.MaxKeyLen
	}
	if l.MaxStringLen <= 0 {
		l.MaxStringLen = d.MaxStringLen
	}
	if l.MaxArrayLen <= 0 {
		l.MaxArrayLen = d.MaxArrayLen
	}
	if l.MaxArrayDepth <= 0 {
		l.MaxArrayDepth = d.MaxArrayDepth
	}
	return l
}

// ParseFile parses the GGUF header of the file at path with default limits.
func ParseFile(path string) (Info, error) {
	f, err := os.Open(path)
	if err != nil {
		return Info{}, fmt.Errorf("gguf: open %q: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	info, err := Parse(f, DefaultLimits())
	if err != nil {
		return Info{}, fmt.Errorf("gguf: %s: %w", path, err)
	}
	return info, nil
}

// Parse reads and validates a GGUF header from r under the given limits.
// Zero or negative Limits fields fall back to DefaultLimits. Only the
// metadata the Info struct needs is retained; every other value (huge
// tokenizer arrays and the like) is skipped with bounded, buffered reads.
// The reader never panics on malformed input.
func Parse(r io.Reader, limits Limits) (Info, error) {
	lim := limits.withDefaults()
	bufSize := 64 << 10
	if lim.MaxHeaderBytes < int64(bufSize) {
		bufSize = int(lim.MaxHeaderBytes)
		if bufSize < 16 {
			bufSize = 16
		}
	}
	br := bufio.NewReaderSize(io.LimitReader(r, lim.MaxHeaderBytes+1), bufSize)
	p := &parser{
		br:        br,
		remaining: lim.MaxHeaderBytes,
		lim:       lim,
	}
	return p.parse()
}

// parser holds the bounded buffered reader plus the accumulated parse state.
type parser struct {
	br        *bufio.Reader
	remaining int64
	lim       Limits
}

// skip discards exactly n bytes from the buffered header stream while
// enforcing the MaxHeaderBytes budget identically to a byte-counted limit
// reader (EOF before the budget is exhausted yields ErrMalformedHeader;
// attempting to consume past the budget yields ErrHeaderLimitExceeded).
func (p *parser) skip(n int64) error {
	for n > 0 {
		if p.remaining <= 0 {
			// Distinguish EOF right at the limit from bytes past the limit.
			if _, err := p.br.ReadByte(); err != nil {
				return wrapSkipErr(err)
			}
			return fmt.Errorf("%w: consumed the MaxHeaderBytes budget", ErrHeaderLimitExceeded)
		}
		chunk := n
		if chunk > p.remaining {
			chunk = p.remaining
		}
		if chunk > math.MaxInt {
			chunk = math.MaxInt
		}
		discarded, err := p.br.Discard(int(chunk))
		p.remaining -= int64(discarded)
		n -= int64(discarded)
		if err != nil {
			return wrapSkipErr(err)
		}
	}
	return nil
}

type parseState struct {
	info                Info
	haveExplicitHeadDim bool
	haveExplicitKVHeads bool
	sawClipKey          bool
	projectorKeys       uint8
	invalidProjector    bool
	sawPooling          bool
	rankPoolingKey      string
	vocabSize           uint64
	invalidFIM          bool
	fimMarkers          uint8
	fimIDs              [3]uint64 // one-based so zero denotes missing
	qwen4MTP            bool
}

func (p *parser) parse() (Info, error) {
	st := &parseState{}

	var magic [4]byte
	if err := p.readFull(magic[:]); err != nil {
		return Info{}, err
	}
	if string(magic[:]) != Magic {
		return Info{}, fmt.Errorf("%w: got %q, want %q", ErrInvalidMagic, magic[:], Magic)
	}

	version, err := p.u32()
	if err != nil {
		return Info{}, err
	}
	if version != Version2 && version != Version3 {
		return Info{}, fmt.Errorf("%w: %d (supported: %d, %d)", ErrUnsupportedVersion, version, Version2, Version3)
	}
	st.info.Version = version

	tensorCount, err := p.u64()
	if err != nil {
		return Info{}, err
	}
	st.info.TensorCount = tensorCount

	kvCount, err := p.u64()
	if err != nil {
		return Info{}, err
	}
	if kvCount > p.lim.MaxKVCount {
		return Info{}, fmt.Errorf("%w: kv_count %d exceeds MaxKVCount %d", ErrHeaderLimitExceeded, kvCount, p.lim.MaxKVCount)
	}
	st.info.KVCount = kvCount

	// Key buffer is reused across KVs (bounded by MaxKeyLen) so parsing a
	// header with thousands of keys does not allocate per key.
	key := make([]byte, 0, 256)
	for i := uint64(0); i < kvCount; i++ {
		keyLen, err := p.u64()
		if err != nil {
			return Info{}, err
		}
		if keyLen > p.lim.MaxKeyLen {
			return Info{}, fmt.Errorf("%w: key length %d at KV %d exceeds MaxKeyLen %d", ErrHeaderLimitExceeded, keyLen, i, p.lim.MaxKeyLen)
		}
		if uint64(cap(key)) < keyLen {
			key = make([]byte, keyLen)
		}
		key = key[:keyLen]
		if err := p.readFull(key); err != nil {
			return Info{}, err
		}
		if err := p.readValue(key, st); err != nil {
			return Info{}, err
		}
	}

	st.finalize()
	if st.qwen4MTP && st.info.Architecture == "qwen4exp" && !st.info.HasSplit && st.info.LayerCount >= 2 {
		st.info.MissingMTPBlock = p.missingPredictionBlock(st.info)
	}
	return st.info, nil
}

// Some Qwen4 exports retain nextn_predict_layers=1 and the original block
// count after stripping the final block. Inspect only tensor descriptors
// within the existing header budget. A shard, unfamiliar layout or partial
// directory is not evidence that the model lacks the block.
func (p *parser) missingPredictionBlock(info Info) bool {
	base := fmt.Appendf(nil, "blk.%d.", info.LayerCount-2)
	last := fmt.Appendf(nil, "blk.%d.", info.LayerCount-1)
	sawBase := false
	for range info.TensorCount {
		n, err := p.u64()
		if err != nil || n == 0 || n > p.lim.MaxStringLen || n > uint64(p.remaining) {
			return false
		}
		// Inspect names in the existing buffer without allocating per tensor.
		name, err := p.br.Peek(int(n))
		if err != nil || bytes.HasPrefix(name, last) || bytes.Contains(name, []byte(".nextn.")) {
			return false
		}
		sawBase = sawBase || bytes.HasPrefix(name, base)
		if err := p.skip(int64(n)); err != nil {
			return false
		}
		dims, err := p.u32()
		if err != nil || dims == 0 || dims > 4 {
			return false
		}
		// Dimensions (u64 each), tensor type (u32) and data offset (u64).
		if err := p.skip(int64(dims)*8 + 4 + 8); err != nil {
			return false
		}
	}
	return sawBase
}

// readValue reads one KV value, retaining only the metadata Info needs and
// skipping everything else with bounded zero-allocation copies.
func (p *parser) readValue(key []byte, st *parseState) error {
	vt, err := p.u32()
	if err != nil {
		return err
	}
	switch kind := classifyKey(key); kind {
	case keyArchitecture:
		if vt != TypeString {
			return p.wrongType("general.architecture", vt, TypeString)
		}
		s, err := p.readString()
		if err != nil {
			return err
		}
		st.info.Architecture = s
	case keyName:
		if vt != TypeString {
			return p.wrongType("general.name", vt, TypeString)
		}
		s, err := p.readString()
		if err != nil {
			return err
		}
		st.info.Name = s
	case keyFileType:
		v, err := p.readUintMeta("general.file_type", vt)
		if err != nil {
			return err
		}
		if v > math.MaxUint32 {
			return fmt.Errorf("%w: general.file_type %d overflows uint32", ErrMalformedHeader, v)
		}
		st.info.FileType = uint32(v)
		st.info.HasFileType = true
	case keyContextLength:
		v, err := p.readUintMeta("context_length", vt)
		if err != nil {
			return err
		}
		st.info.ContextLength = v
	case keyBlockCount:
		v, err := p.readUintMeta("block_count", vt)
		if err != nil {
			return err
		}
		st.info.LayerCount = v
	case keyHeadCount:
		v, err := p.readUintOrArrayMaxMeta("attention.head_count", vt)
		if err != nil {
			return err
		}
		st.info.AttentionHeads = v
	case keyHeadCountKV:
		v, err := p.readUintOrArrayMaxMeta("attention.head_count_kv", vt)
		if err != nil {
			return err
		}
		st.info.KVHeads = v
		st.haveExplicitKVHeads = true
	case keyKeyLength:
		v, err := p.readUintOrArrayMaxMeta("attention.key_length", vt)
		if err != nil {
			return err
		}
		st.info.HeadDim = v
		st.haveExplicitHeadDim = true
	case keyEmbeddingLength:
		v, err := p.readUintMeta("embedding_length", vt)
		if err != nil {
			return err
		}
		st.info.EmbeddingLength = v
	case keyPoolingType:
		// Require an unambiguous uint32 declaration. Do not reject other
		// pooling conventions when importing models for unrelated tasks.
		if st.sawPooling {
			st.rankPoolingKey = ""
			return p.skipValue(vt, 1)
		}
		st.sawPooling = true
		if vt != TypeUInt32 {
			return p.skipValue(vt, 1)
		}
		value, err := p.u32()
		if err != nil {
			return err
		}
		if value == 4 { // LLAMA_POOLING_TYPE_RANK
			st.rankPoolingKey = string(key)
		}
	case keyDecision:
		st.info.IsDecision = true
		return p.skipValue(vt, 1)
	case keyTokens:
		if vt != TypeArray || st.vocabSize != 0 {
			st.invalidFIM = true
			return p.skipValue(vt, 1)
		}
		if err := p.skipArray(1, st); err != nil {
			return err
		}
		if st.vocabSize == 0 {
			st.invalidFIM = true
		}
	case keyFIMPre, keyFIMSuf, keyFIMMid:
		if vt != TypeUInt32 || st.fimIDs[kind-keyFIMPre] != 0 {
			st.invalidFIM = true
			return p.skipValue(vt, 1)
		}
		id, err := p.u32()
		if err != nil {
			return err
		}
		st.fimIDs[kind-keyFIMPre] = uint64(id) + 1
	case keySplitNo:
		v, err := p.readSplitUint16("split.no", vt)
		if err != nil {
			return err
		}
		st.info.SplitNo = v
		st.info.HasSplit = true
	case keySplitCount:
		v, err := p.readSplitUint16("split.count", vt)
		if err != nil {
			return err
		}
		st.info.SplitCount = v
		st.info.HasSplit = true
	case keySplitTensorsCount:
		v, err := p.readUintMeta("split.tensors.count", vt)
		if err != nil {
			return err
		}
		st.info.SplitTensorCount = v
		st.info.HasSplit = true
	default:
		if equal(key, "qwen4exp.nextn_predict_layers") && vt == TypeUInt32 {
			layers, err := p.u32()
			st.qwen4MTP = layers == 1
			return err
		}
		if hasKeyPrefix(key, "clip.") {
			st.sawClipKey = true
			return p.readProjectorField(key, vt, st)
		}
		return p.skipValue(vt, 1)
	}
	return nil
}

// Malformed or ambiguous optional projector metadata cannot establish
// encoder support. It need not block import for unrelated workloads.
func (p *parser) readProjectorField(key []byte, vt uint32, st *parseState) error {
	var flag *bool
	var name *string
	var bit uint8
	switch string(key) {
	case "clip.has_audio_encoder":
		bit, flag = 1, &st.info.AudioInput
	case "clip.has_gen_audio_encoder":
		bit, flag = 2, &st.info.AudioOutput
	case "clip.has_vision_encoder":
		bit, flag = 4, &st.info.VisionInput
	case "clip.audio.projector_type":
		bit, name = 8, &st.info.AudioType
	case "clip.gen.audio.projector_type":
		bit, name = 16, &st.info.AudioGenType
	case "clip.projector_type":
		bit, name = 32, &st.info.ProjectorType
	default:
		return p.skipValue(vt, 1)
	}
	if st.projectorKeys&bit != 0 || flag != nil && vt != TypeBool || name != nil && vt != TypeString {
		st.invalidProjector = true
		return p.skipValue(vt, 1)
	}
	st.projectorKeys |= bit
	if flag != nil {
		v, err := p.u8()
		if v > 1 {
			return fmt.Errorf("%w: invalid projector flag", ErrMalformedHeader)
		}
		*flag = v == 1
		return err
	}
	v, err := p.readString()
	*name = v
	return err
}

func (p *parser) wrongType(key string, got, want uint32) error {
	return fmt.Errorf("%w: %s has value type %d, want %d", ErrMalformedHeader, key, got, want)
}

// readUintMeta reads an integer-typed metadata value for a key whose value
// type vt was already consumed by the caller (counts and lengths are never
// bool, string, array or float).
func (p *parser) readUintMeta(key string, vt uint32) (uint64, error) {
	switch vt {
	case TypeUInt8:
		v, err := p.u8()
		return uint64(v), err
	case TypeInt8:
		v, err := p.i8()
		if err != nil {
			return 0, err
		}
		if v < 0 {
			return 0, p.negativeMeta(key, int64(v))
		}
		return uint64(v), nil
	case TypeUInt16:
		v, err := p.u16()
		return uint64(v), err
	case TypeInt16:
		v, err := p.i16()
		if err != nil {
			return 0, err
		}
		if v < 0 {
			return 0, p.negativeMeta(key, int64(v))
		}
		return uint64(v), nil
	case TypeUInt32:
		v, err := p.u32()
		return uint64(v), err
	case TypeInt32:
		v, err := p.i32()
		if err != nil {
			return 0, err
		}
		if v < 0 {
			return 0, p.negativeMeta(key, int64(v))
		}
		return uint64(v), nil
	case TypeUInt64:
		return p.u64()
	case TypeInt64:
		v, err := p.i64()
		if err != nil {
			return 0, err
		}
		if v < 0 {
			return 0, p.negativeMeta(key, v)
		}
		return uint64(v), nil
	default:
		return 0, p.wrongType(key, vt, TypeUInt32)
	}
}

func (p *parser) negativeMeta(key string, v int64) error {
	return fmt.Errorf("%w: %s has negative value %d", ErrMalformedHeader, key, v)
}

// readUintOrArrayMaxMeta reads an integer-typed metadata value for keys that
// per-layer hybrid architectures (Gemma 4, Nemotron H / Nemotron H MoE)
// store either as a scalar or as one integer per layer in a GGUF array
// (e.g. attention.head_count_kv = [4, 4, 0, 4, ...] with 0 marking the
// non-attention Mamba layers). Scalar values take the exact readUintMeta
// path; array values are streamed element-wise with zero slice allocation
// and yield the maximum across layers — a conservative upper bound for
// KV-cache estimation (0 for an empty array). The element count is bounded
// by MaxArrayLen and every element read by the MaxHeaderBytes budget;
// non-integer element types (strings, nested arrays, floats, bools) and
// negative signed elements are rejected with ErrMalformedHeader.
func (p *parser) readUintOrArrayMaxMeta(key string, vt uint32) (uint64, error) {
	if vt != TypeArray {
		return p.readUintMeta(key, vt)
	}
	elemType, err := p.u32()
	if err != nil {
		return 0, err
	}
	if !isIntElemType(elemType) {
		return 0, fmt.Errorf("%w: %s array element type %d is not an integer type", ErrMalformedHeader, key, elemType)
	}
	count, err := p.u64()
	if err != nil {
		return 0, err
	}
	if count > p.lim.MaxArrayLen {
		return 0, fmt.Errorf("%w: %s array length %d exceeds MaxArrayLen %d", ErrHeaderLimitExceeded, key, count, p.lim.MaxArrayLen)
	}
	var max uint64
	for i := uint64(0); i < count; i++ {
		// readUintMeta covers all eight integer element types and
		// rejects negative signed elements; elemType is validated
		// integer-only above, so its default branch is unreachable.
		v, err := p.readUintMeta(key, elemType)
		if err != nil {
			return 0, err
		}
		if v > max {
			max = v
		}
	}
	return max, nil
}

// isIntElemType reports whether vt is one of the eight GGUF integer scalar
// types (bool, floats, strings and arrays are not).
func isIntElemType(vt uint32) bool {
	switch vt {
	case TypeUInt8, TypeInt8, TypeUInt16, TypeInt16, TypeUInt32, TypeInt32, TypeUInt64, TypeInt64:
		return true
	default:
		return false
	}
}

// readSplitUint16 reads a split.no / split.count value and range-checks it.
func (p *parser) readSplitUint16(key string, vt uint32) (uint16, error) {
	v, err := p.readUintMeta(key, vt)
	if err != nil {
		return 0, err
	}
	if v > math.MaxUint16 {
		return 0, fmt.Errorf("%w: %s value %d overflows uint16", ErrMalformedHeader, key, v)
	}
	return uint16(v), nil
}

// readString reads a length-prefixed UTF-8 string under MaxStringLen.
func (p *parser) readString() (string, error) {
	n, err := p.u64()
	if err != nil {
		return "", err
	}
	if n > p.lim.MaxStringLen {
		return "", fmt.Errorf("%w: string length %d exceeds MaxStringLen %d", ErrHeaderLimitExceeded, n, p.lim.MaxStringLen)
	}
	if n == 0 {
		return "", nil
	}
	buf := make([]byte, n)
	if err := p.readFull(buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

// skipValue discards one value of type vt without allocating. depth is the
// array nesting depth of this value (top-level values are depth 1).
func (p *parser) skipValue(vt uint32, depth int) error {
	switch vt {
	case TypeUInt8, TypeInt8:
		_, err := p.u8()
		return err
	case TypeBool:
		b, err := p.u8()
		if err != nil {
			return err
		}
		if b > 1 {
			return fmt.Errorf("%w: invalid bool value %d", ErrMalformedHeader, b)
		}
		return nil
	case TypeUInt16, TypeInt16:
		_, err := p.u16()
		return err
	case TypeUInt32, TypeInt32, TypeFloat32:
		_, err := p.u32()
		return err
	case TypeUInt64, TypeInt64, TypeFloat64:
		_, err := p.u64()
		return err
	case TypeString:
		return p.skipString(nil)
	case TypeArray:
		return p.skipArray(depth, nil)
	default:
		return fmt.Errorf("%w: unknown value type %d", ErrMalformedHeader, vt)
	}
}

// skipString discards one length-prefixed string with a bounded copy.
func (p *parser) skipString(vocab *parseState) error {
	n, err := p.u64()
	if err != nil {
		return err
	}
	if n > p.lim.MaxStringLen {
		return fmt.Errorf("%w: string length %d exceeds MaxStringLen %d", ErrHeaderLimitExceeded, n, p.lim.MaxStringLen)
	}
	if n > uint64(math.MaxInt64) {
		return fmt.Errorf("%w: string length %d overflows int64", ErrHeaderLimitExceeded, n)
	}
	if n == 0 {
		return nil
	}
	// llama.cpp also recognizes these three same-length Qwen markers
	// directly in the vocabulary. Avoid copying or retaining token strings.
	if vocab != nil && n == uint64(len("<|fim_prefix|>")) && int64(n) <= p.remaining {
		token, err := p.br.Peek(int(n))
		if err != nil {
			return wrapSkipErr(err)
		}
		switch string(token) {
		case "<|fim_prefix|>":
			vocab.fimMarkers |= 1
		case "<|fim_suffix|>":
			vocab.fimMarkers |= 2
		case "<|fim_middle|>":
			vocab.fimMarkers |= 4
		}
	}
	return p.skip(int64(n))
}

// wrapSkipErr classifies a failed bounded skip copy: truncation is a
// malformed header; limit errors from limitReader pass through typed.
func wrapSkipErr(err error) error {
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return fmt.Errorf("%w: unexpected end of header: %w", ErrMalformedHeader, err)
	}
	return fmt.Errorf("gguf: skip: %w", err)
}

// elemSize returns the fixed byte size of a scalar array element type.
// Array and string elements are variable-size and never reach this.
func elemSize(vt uint32) uint64 {
	switch vt {
	case TypeUInt8, TypeInt8, TypeBool:
		return 1
	case TypeUInt16, TypeInt16:
		return 2
	case TypeUInt32, TypeInt32, TypeFloat32:
		return 4
	case TypeUInt64, TypeInt64, TypeFloat64:
		return 8
	default:
		return 0
	}
}

// skipArray discards an array value (including nested arrays) without
// allocating element slices.
func (p *parser) skipArray(depth int, vocab *parseState) error {
	if depth > p.lim.MaxArrayDepth {
		return fmt.Errorf("%w: array nesting depth %d exceeds MaxArrayDepth %d", ErrHeaderLimitExceeded, depth, p.lim.MaxArrayDepth)
	}
	elemType, err := p.u32()
	if err != nil {
		return err
	}
	if elemType > TypeFloat64 {
		return fmt.Errorf("%w: unknown array element type %d", ErrMalformedHeader, elemType)
	}
	count, err := p.u64()
	if err != nil {
		return err
	}
	if count > p.lim.MaxArrayLen {
		return fmt.Errorf("%w: array length %d exceeds MaxArrayLen %d", ErrHeaderLimitExceeded, count, p.lim.MaxArrayLen)
	}
	if count == 0 {
		return nil
	}
	switch elemType {
	case TypeString:
		// String arrays (tokenizer.ggml.tokens, merges, ...) are skipped
		// element-wise: each element is a bounded length-prefixed copy.
		if vocab != nil {
			vocab.vocabSize = count
		}
		for i := uint64(0); i < count; i++ {
			if err := p.skipString(vocab); err != nil {
				return err
			}
		}
		return nil
	case TypeBool:
		for i := uint64(0); i < count; i++ {
			b, err := p.u8()
			if err != nil {
				return err
			}
			if b > 1 {
				return fmt.Errorf("%w: invalid bool value %d in array", ErrMalformedHeader, b)
			}
		}
		return nil
	case TypeArray:
		// Nested arrays recurse with a bounded depth.
		if depth+1 > p.lim.MaxArrayDepth {
			return fmt.Errorf("%w: array nesting depth %d exceeds MaxArrayDepth %d", ErrHeaderLimitExceeded, depth+1, p.lim.MaxArrayDepth)
		}
		for i := uint64(0); i < count; i++ {
			if err := p.skipArray(depth+1, nil); err != nil {
				return err
			}
		}
		return nil
	default:
		// Fixed-size scalar arrays (scores, token_type, ...) are skipped
		// with one bounded zero-allocation copy.
		size := elemSize(elemType)
		if count > uint64(math.MaxInt64)/size {
			return fmt.Errorf("%w: array length %d overflows skip size", ErrHeaderLimitExceeded, count)
		}
		return p.skip(int64(count) * int64(size))
	}
}

// finalize derives the dependent fields once every KV has been seen, so
// general.architecture may appear in any order relative to <arch>.* keys.
func (st *parseState) finalize() {
	info := &st.info
	if st.invalidProjector {
		info.AudioInput, info.AudioOutput, info.VisionInput = false, false, false
	}
	info.IsRanker = info.Architecture != "" && st.rankPoolingKey == info.Architecture+".pooling_type"
	if !st.invalidFIM {
		pre, suf, mid := st.fimIDs[0], st.fimIDs[1], st.fimIDs[2]
		if pre == 0 && suf == 0 && mid == 0 {
			info.HasFIM = st.fimMarkers == 7
		} else {
			info.HasFIM = min(pre, suf, mid) > 0 && max(pre, suf, mid) <= st.vocabSize &&
				pre != suf && pre != mid && suf != mid
		}
	}
	// HeadDim: prefer explicit <arch>.attention.key_length; else derive
	// EmbeddingLength / AttentionHeads when both > 0 and divisible.
	if !st.haveExplicitHeadDim && info.EmbeddingLength > 0 && info.AttentionHeads > 0 && info.EmbeddingLength%info.AttentionHeads == 0 {
		info.HeadDim = info.EmbeddingLength / info.AttentionHeads
	}
	// KVHeads: prefer explicit <arch>.attention.head_count_kv; else default
	// to AttentionHeads (ARCHITECTURE.md §8 grouped-query attention).
	if !st.haveExplicitKVHeads && info.AttentionHeads > 0 {
		info.KVHeads = info.AttentionHeads
	}
	// Files without general.file_type default to F32 (GGUF default).
	info.QuantType = FileTypeName(info.FileType)
	if st.sawClipKey || info.Architecture == "clip" || strings.HasPrefix(info.Architecture, "clip.") {
		info.IsProjector = true
	}
	// Speculative-decoding drafters (e.g. the Muse Glimmer 1.5 DFlash-2
	// files, general.architecture "dflash"): auxiliary companions, never
	// standalone weights.
	if info.Architecture == "dflash" || strings.HasPrefix(info.Architecture, "dflash.") {
		info.IsDrafter = true
	}
}

func (p *parser) readFull(buf []byte) error {
	for len(buf) > 0 {
		if p.remaining <= 0 {
			return fmt.Errorf("%w: consumed the MaxHeaderBytes budget", ErrHeaderLimitExceeded)
		}
		want := buf
		if int64(len(want)) > p.remaining {
			want = want[:p.remaining]
		}
		n, err := io.ReadFull(p.br, want)
		p.remaining -= int64(n)
		buf = buf[n:]
		if err != nil {
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
				return fmt.Errorf("%w: unexpected end of header: %w", ErrMalformedHeader, err)
			}
			return err
		}
	}
	return nil
}

func (p *parser) u8() (uint8, error) {
	var b [1]byte
	if err := p.readFull(b[:]); err != nil {
		return 0, err
	}
	return b[0], nil
}

func (p *parser) i8() (int8, error) {
	v, err := p.u8()
	return int8(v), err
}

func (p *parser) u16() (uint16, error) {
	var b [2]byte
	if err := p.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(b[:]), nil
}

func (p *parser) i16() (int16, error) {
	v, err := p.u16()
	return int16(v), err
}

func (p *parser) u32() (uint32, error) {
	var b [4]byte
	if err := p.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func (p *parser) i32() (int32, error) {
	v, err := p.u32()
	return int32(v), err
}

func (p *parser) u64() (uint64, error) {
	var b [8]byte
	if err := p.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func (p *parser) i64() (int64, error) {
	v, err := p.u64()
	return int64(v), err
}

// ---------------------------------------------------------------------------
// Key classification. general.architecture can appear in ANY KV order, so
// <arch>.* metadata keys are matched by suffix and split.* keys by exact
// name; nothing depends on seeing the architecture first.
// ---------------------------------------------------------------------------

type keyKind int

const (
	keyOther keyKind = iota
	keyArchitecture
	keyName
	keyFileType
	keyContextLength
	keyBlockCount
	keyHeadCount
	keyHeadCountKV
	keyKeyLength
	keyEmbeddingLength
	keyDecision
	keyTokens
	keyFIMPre
	keyFIMSuf
	keyFIMMid
	keySplitNo
	keySplitCount
	keySplitTensorsCount
	keyPoolingType
)

func classifyKey(key []byte) keyKind {
	switch {
	case equal(key, "general.architecture"):
		return keyArchitecture
	case equal(key, "general.name"):
		return keyName
	case equal(key, "general.file_type"):
		return keyFileType
	case hasSuffix(key, ".context_length"):
		return keyContextLength
	case hasSuffix(key, ".block_count"):
		return keyBlockCount
	case hasSuffix(key, ".attention.head_count_kv"):
		return keyHeadCountKV
	case hasSuffix(key, ".attention.head_count"):
		return keyHeadCount
	case hasSuffix(key, ".attention.key_length"):
		return keyKeyLength
	case hasSuffix(key, ".embedding_length"):
		return keyEmbeddingLength
	case hasSuffix(key, ".pooling_type"):
		return keyPoolingType
	case hasSuffix(key, ".decision.type"):
		return keyDecision
	case equal(key, "tokenizer.ggml.tokens"):
		return keyTokens
	case equal(key, "tokenizer.ggml.fim_pre_token_id"):
		return keyFIMPre
	case equal(key, "tokenizer.ggml.fim_suf_token_id"):
		return keyFIMSuf
	case equal(key, "tokenizer.ggml.fim_mid_token_id"):
		return keyFIMMid
	case equal(key, "split.no"):
		return keySplitNo
	case equal(key, "split.count"):
		return keySplitCount
	case equal(key, "split.tensors.count"):
		return keySplitTensorsCount
	default:
		return keyOther
	}
}

// equal compares key against s without allocating a string conversion.
func equal(key []byte, s string) bool {
	if len(key) != len(s) {
		return false
	}
	for i := range key {
		if key[i] != s[i] {
			return false
		}
	}
	return true
}

// hasSuffix reports whether key ends with s without allocating.
func hasSuffix(key []byte, s string) bool {
	n := len(s)
	if len(key) < n {
		return false
	}
	tail := key[len(key)-n:]
	for i := range tail {
		if tail[i] != s[i] {
			return false
		}
	}
	return true
}

// hasKeyPrefix reports whether key starts with prefix without allocating.
func hasKeyPrefix(key []byte, prefix string) bool {
	n := len(prefix)
	if len(key) < n {
		return false
	}
	for i := 0; i < n; i++ {
		if key[i] != prefix[i] {
			return false
		}
	}
	return true
}
