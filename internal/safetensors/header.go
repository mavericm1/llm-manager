package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
)

// HeaderSummary is the validated summary of one safetensors binary header.
type HeaderSummary struct {
	// TensorCount is the number of valid tensor entries in the header
	// (the reserved "__metadata__" key never counts).
	TensorCount int
	// PayloadSize is the tensor payload size in bytes (fileSize - 8 -
	// headerLen), or -1 when validating a stream whose total size is unknown.
	PayloadSize int64
	// DTypes lists the sorted unique tensor dtypes found in the header
	// (e.g. ["F32", "BF16"]).
	DTypes []string
}

// rawTensor is the wire shape of one safetensors tensor entry.
type rawTensor struct {
	DType       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets []int64 `json:"data_offsets"`
}

// metadataKey is the reserved (non-tensor) header key.
const metadataKey = "__metadata__"

// ValidateHeader validates a safetensors binary stream from r with bounded
// reads: it reads the 8-byte little-endian uint64 header length, enforces
// 0 < headerLen <= MaxHeaderBytes (100 MiB), parses the JSON header and
// verifies at least one valid tensor entry ("__metadata__" never counts):
// every entry must carry a non-empty dtype, a shape with no negative
// dimension and data_offsets [start, end] with 0 <= start <= end.
//
// Because the total stream size is unknown, ValidateHeader additionally
// consumes up to the largest declared tensor end to prove the payload is
// not truncated (a stream that ends before the declared offsets fails with
// ErrInvalidHeader). HeaderSummary.PayloadSize is -1 in stream mode; use
// ValidateFile for the exact payload size and the end <= payloadSize check.
func ValidateHeader(r io.Reader) (HeaderSummary, error) {
	_, header, err := readHeader(r)
	if err != nil {
		return HeaderSummary{}, err
	}
	summary, err := parseHeader(header, -1)
	if err != nil {
		return HeaderSummary{}, err
	}
	// Prove the payload reaches the largest declared tensor end: a stream
	// truncated before that offset fails instead of being committed.
	maxEnd := int64(0)
	for _, e := range summary.entriesEnd {
		if e > maxEnd {
			maxEnd = e
		}
	}
	if maxEnd > 0 {
		if _, rerr := io.CopyN(io.Discard, r, maxEnd); rerr != nil {
			return HeaderSummary{}, fmt.Errorf("%w: payload is truncated (declared tensor end %d exceeds the available stream bytes): %w", ErrInvalidHeader, maxEnd, rerr)
		}
	}
	return summary.HeaderSummary, nil
}

// ValidateFile validates the safetensors binary at path: it reads the
// 8-byte little-endian header length, enforces 0 < headerLen <= MaxHeaderBytes
// AND 8+headerLen < fileSize (a repository-specific model-acceptance policy
// requiring non-empty tensor payload bytes; stream-mode ValidateHeader remains
// permissive for 0-byte-tensor streams), parses the JSON header and verifies
// at least one valid tensor entry whose data_offsets [start, end] satisfy
// 0 <= start <= end <= payloadSize. Truncated or corrupt safetensors files are
// caught here BEFORE any set is committed to modelInventory.json.
func ValidateFile(path string) (HeaderSummary, error) {
	f, err := os.Open(path)
	if err != nil {
		return HeaderSummary{}, fmt.Errorf("safetensors: open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	fi, serr := f.Stat()
	if serr != nil {
		return HeaderSummary{}, fmt.Errorf("safetensors: stat %s: %w", path, serr)
	}
	if !fi.Mode().IsRegular() {
		return HeaderSummary{}, fmt.Errorf("safetensors: %s is not a regular file", path)
	}
	fileSize := fi.Size()
	if fileSize < 8 {
		return HeaderSummary{}, fmt.Errorf("%w: %s is %d bytes, too small for an 8-byte header length", ErrInvalidHeader, path, fileSize)
	}
	headerLen, err := readHeaderLen(f)
	if err != nil {
		return HeaderSummary{}, fmt.Errorf("safetensors: %s: %w", path, err)
	}
	if headerLen >= uint64(fileSize-8) {
		return HeaderSummary{}, fmt.Errorf("%w: %s: header length %d (+ 8-byte prefix) is not smaller than the file size %d (no payload)", ErrInvalidHeader, path, headerLen, fileSize)
	}
	header, err := readHeaderBody(f, headerLen)
	if err != nil {
		return HeaderSummary{}, fmt.Errorf("safetensors: %s: %w", path, err)
	}
	payloadSize := fileSize - 8 - int64(headerLen)
	summary, perr := parseHeader(header, payloadSize)
	if perr != nil {
		return HeaderSummary{}, fmt.Errorf("safetensors: %s: %w", path, perr)
	}
	summary.PayloadSize = payloadSize
	return summary.HeaderSummary, nil
}

// headerParse is the intermediate result of parseHeader: the public summary
// plus the internal per-tensor end offsets used by the stream truncation
// check.
type headerParse struct {
	HeaderSummary
	entriesEnd []int64
}

// readHeader reads the 8-byte little-endian header length and the header
// JSON itself, enforcing the bounded-read limits.
func readHeader(r io.Reader) (uint64, []byte, error) {
	headerLen, err := readHeaderLen(r)
	if err != nil {
		return 0, nil, err
	}
	header, err := readHeaderBody(r, headerLen)
	if err != nil {
		return 0, nil, err
	}
	return headerLen, header, nil
}

// readHeaderLen reads and bounds-checks the 8-byte little-endian header length.
func readHeaderLen(r io.Reader) (uint64, error) {
	var lenBuf [8]byte
	if _, err := io.ReadFull(r, lenBuf[:]); err != nil {
		return 0, fmt.Errorf("%w: reading the 8-byte header length: %w", ErrInvalidHeader, err)
	}
	headerLen := binary.LittleEndian.Uint64(lenBuf[:])
	if headerLen == 0 {
		return 0, fmt.Errorf("%w: header length is 0", ErrInvalidHeader)
	}
	if headerLen > MaxHeaderBytes {
		return 0, fmt.Errorf("%w: header length %d exceeds the %d byte limit", ErrInvalidHeader, headerLen, MaxHeaderBytes)
	}
	return headerLen, nil
}

// readHeaderBody reads exactly headerLen bytes of JSON header from r.
func readHeaderBody(r io.Reader, headerLen uint64) ([]byte, error) {
	header := make([]byte, headerLen)
	if _, err := io.ReadFull(r, header); err != nil {
		return nil, fmt.Errorf("%w: reading the %d byte header: %w", ErrInvalidHeader, headerLen, err)
	}
	return header, nil
}

// parseHeader parses and validates the JSON header. payloadSize < 0 marks
// stream mode (the end <= payloadSize bound is replaced by the caller's
// truncation check).
func parseHeader(header []byte, payloadSize int64) (headerParse, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(header, &raw); err != nil {
		return headerParse{}, fmt.Errorf("%w: header is not a JSON object: %w", ErrInvalidHeader, err)
	}
	out := headerParse{}
	out.PayloadSize = payloadSize // -1 marks stream mode (size unknown)
	dtypes := map[string]bool{}
	for name, entry := range raw {
		if name == metadataKey {
			// The reserved __metadata__ key carries free-form string
			// metadata, never a tensor. It must still be a JSON object.
			var meta map[string]string
			if err := json.Unmarshal(entry, &meta); err != nil {
				return headerParse{}, fmt.Errorf("%w: __metadata__ is not a JSON object of strings: %w", ErrInvalidHeader, err)
			}
			continue
		}
		var t rawTensor
		if err := json.Unmarshal(entry, &t); err != nil {
			return headerParse{}, fmt.Errorf("%w: tensor %q: %w", ErrInvalidHeader, name, err)
		}
		if t.DType == "" {
			return headerParse{}, fmt.Errorf("%w: tensor %q has an empty dtype", ErrInvalidHeader, name)
		}
		for _, dim := range t.Shape {
			if dim < 0 {
				return headerParse{}, fmt.Errorf("%w: tensor %q has a negative shape dimension %d", ErrInvalidHeader, name, dim)
			}
		}
		if len(t.DataOffsets) != 2 {
			return headerParse{}, fmt.Errorf("%w: tensor %q: data_offsets must be [start, end], got %d values", ErrInvalidHeader, name, len(t.DataOffsets))
		}
		start, end := t.DataOffsets[0], t.DataOffsets[1]
		if start < 0 {
			return headerParse{}, fmt.Errorf("%w: tensor %q: data_offsets start %d is negative", ErrInvalidHeader, name, start)
		}
		if start > end {
			return headerParse{}, fmt.Errorf("%w: tensor %q: data_offsets start %d exceeds end %d", ErrInvalidHeader, name, start, end)
		}
		if payloadSize >= 0 && end > payloadSize {
			return headerParse{}, fmt.Errorf("%w: tensor %q: data_offsets end %d exceeds the payload size %d", ErrInvalidHeader, name, end, payloadSize)
		}
		out.TensorCount++
		out.entriesEnd = append(out.entriesEnd, end)
		dtypes[t.DType] = true
	}
	if out.TensorCount == 0 {
		return headerParse{}, fmt.Errorf("%w: the header declares no tensor entries", ErrNoTensors)
	}
	for d := range dtypes {
		out.DTypes = append(out.DTypes, d)
	}
	sort.Strings(out.DTypes)
	return out, nil
}
