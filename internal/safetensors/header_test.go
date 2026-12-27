package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// buildSafetensors builds a synthetic valid safetensors file: an 8-byte
// little-endian header length, the JSON header and the raw payload.
func buildSafetensors(t *testing.T, header map[string]any, payload []byte) []byte {
	t.Helper()
	headerJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	var out bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
	out.Write(lenBuf[:])
	out.Write(headerJSON)
	out.Write(payload)
	return out.Bytes()
}

func TestValidateHeaderValidSynthetic(t *testing.T) {
	t.Parallel()
	// Two tensors + __metadata__: 8 bytes F32 [2] + 16 bytes BF16 [4].
	header := map[string]any{
		"model.layers.0.weight": map[string]any{
			"dtype": "F32", "shape": []int{2}, "data_offsets": []int{0, 8},
		},
		"model.layers.1.weight": map[string]any{
			"dtype": "BF16", "shape": []int{4}, "data_offsets": []int{8, 16},
		},
		"__metadata__": map[string]any{"format": "pt"},
	}
	data := buildSafetensors(t, header, []byte(strings.Repeat("\x00", 16)))

	summary, err := ValidateHeader(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("ValidateHeader: %v", err)
	}
	if summary.TensorCount != 2 {
		t.Errorf("TensorCount = %d, want 2 (__metadata__ never counts)", summary.TensorCount)
	}
	if summary.PayloadSize != -1 {
		t.Errorf("PayloadSize = %d, want -1 in stream mode", summary.PayloadSize)
	}
	if len(summary.DTypes) != 2 || summary.DTypes[0] != "BF16" || summary.DTypes[1] != "F32" {
		t.Errorf("DTypes = %v, want [BF16 F32]", summary.DTypes)
	}
}

func TestValidateFileValidSynthetic(t *testing.T) {
	t.Parallel()
	header := map[string]any{
		"w": map[string]any{"dtype": "F32", "shape": []int{4}, "data_offsets": []int{0, 16}},
	}
	data := buildSafetensors(t, header, []byte(strings.Repeat("\x01", 16)))
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	summary, err := ValidateFile(path)
	if err != nil {
		t.Fatalf("ValidateFile: %v", err)
	}
	if summary.TensorCount != 1 {
		t.Errorf("TensorCount = %d, want 1", summary.TensorCount)
	}
	if summary.PayloadSize != 16 {
		t.Errorf("PayloadSize = %d, want 16", summary.PayloadSize)
	}
	if len(summary.DTypes) != 1 || summary.DTypes[0] != "F32" {
		t.Errorf("DTypes = %v", summary.DTypes)
	}
	if _, err := ValidateFile(filepath.Join(dir, "missing")); err == nil {
		t.Error("ValidateFile(missing) succeeded, want error")
	}
}

func TestValidateHeaderTruncatedPayload(t *testing.T) {
	t.Parallel()
	header := map[string]any{
		"w": map[string]any{"dtype": "F32", "shape": []int{4}, "data_offsets": []int{0, 16}},
	}
	// Payload declares 16 bytes but the stream carries only 8.
	data := buildSafetensors(t, header, []byte(strings.Repeat("\x01", 8)))
	if _, err := ValidateHeader(bytes.NewReader(data)); !errors.Is(err, ErrInvalidHeader) {
		t.Fatalf("ValidateHeader(truncated) = %v, want ErrInvalidHeader", err)
	}

	// Same truncation through the file path.
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	if _, err := ValidateFile(path); !errors.Is(err, ErrInvalidHeader) {
		t.Fatalf("ValidateFile(truncated) = %v, want ErrInvalidHeader", err)
	}
}

func TestValidateHeaderEndBeyondPayload(t *testing.T) {
	t.Parallel()
	header := map[string]any{
		"w": map[string]any{"dtype": "F32", "shape": []int{8}, "data_offsets": []int{0, 1024}},
	}
	data := buildSafetensors(t, header, []byte(strings.Repeat("\x01", 16)))
	// File mode: end (1024) > payloadSize (16).
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	_, err := ValidateFile(path)
	if !errors.Is(err, ErrInvalidHeader) {
		t.Fatalf("ValidateFile(end > payload) = %v, want ErrInvalidHeader", err)
	}
	if !strings.Contains(err.Error(), "payload size") {
		t.Errorf("error = %v, want a payload-size violation", err)
	}
}

func TestValidateHeaderStartExceedsEnd(t *testing.T) {
	t.Parallel()
	header := map[string]any{
		"w": map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int{8, 4}},
	}
	data := buildSafetensors(t, header, []byte(strings.Repeat("\x01", 16)))
	if _, err := ValidateHeader(bytes.NewReader(data)); !errors.Is(err, ErrInvalidHeader) {
		t.Fatalf("ValidateHeader(start > end) = %v, want ErrInvalidHeader", err)
	}
}

func TestValidateHeaderAbsurdLength(t *testing.T) {
	t.Parallel()
	for name, headerLen := range map[string]uint64{
		"zero":        0,
		"above limit": MaxHeaderBytes + 1,
		"max uint64":  ^uint64(0),
	} {
		var out bytes.Buffer
		var lenBuf [8]byte
		binary.LittleEndian.PutUint64(lenBuf[:], headerLen)
		out.Write(lenBuf[:])
		out.WriteString(strings.Repeat("{}", 8))
		if _, err := ValidateHeader(bytes.NewReader(out.Bytes())); !errors.Is(err, ErrInvalidHeader) {
			t.Errorf("ValidateHeader(%s = %d) = %v, want ErrInvalidHeader", name, headerLen, err)
		}
	}
}

func TestValidateFileHeaderNotSmallerThanFile(t *testing.T) {
	t.Parallel()
	// Valid tensor JSON with a 0-byte payload ([0, 0]) so that if the
	// no-payload size check did not fire, parseHeader would accept it.
	validHeader := `{"w":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}`
	dir := t.TempDir()

	cases := []struct {
		name      string
		headerLen uint64
		body      string
	}{
		{
			name:      "no payload (8+headerLen == fileSize)",
			headerLen: uint64(len(validHeader)),
			body:      validHeader,
		},
		{
			name:      "header exceeds remaining bytes (fileSize-8 < headerLen < fileSize)",
			headerLen: uint64(len(validHeader)),
			body:      validHeader[:len(validHeader)-4],
		},
		{
			name:      "headerLen == fileSize",
			headerLen: uint64(8 + len(validHeader)),
			body:      validHeader,
		},
		{
			name:      "headerLen > fileSize",
			headerLen: uint64(8 + len(validHeader) + 100),
			body:      validHeader,
		},
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			var lenBuf [8]byte
			binary.LittleEndian.PutUint64(lenBuf[:], tc.headerLen)
			out.Write(lenBuf[:])
			out.WriteString(tc.body)
			path := filepath.Join(dir, "model-"+string(rune('a'+i))+".safetensors")
			if err := os.WriteFile(path, out.Bytes(), 0o644); err != nil {
				t.Fatalf("write: %v", err)
			}
			_, err := ValidateFile(path)
			if !errors.Is(err, ErrInvalidHeader) {
				t.Fatalf("ValidateFile(%s) = %v, want ErrInvalidHeader", tc.name, err)
			}
			if !strings.Contains(err.Error(), "not smaller than the file size") || !strings.Contains(err.Error(), "no payload") {
				t.Errorf("ValidateFile(%s) error = %v, want file-size/no-payload error", tc.name, err)
			}
			// Contrast with stream-mode ValidateHeader, which permits a valid
			// 0-byte-tensor stream even though ValidateFile enforces a non-empty payload.
			if i == 0 {
				if _, herr := ValidateHeader(bytes.NewReader(out.Bytes())); herr != nil {
					t.Errorf("ValidateHeader(no-payload 0-byte tensor) = %v, want nil", herr)
				}
			}
		})
	}
	// A file smaller than the 8-byte length prefix.
	tiny := filepath.Join(dir, "tiny.safetensors")
	if err := os.WriteFile(tiny, []byte{1, 2, 3}, 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	_, err := ValidateFile(tiny)
	if !errors.Is(err, ErrInvalidHeader) {
		t.Fatalf("ValidateFile(tiny) = %v, want ErrInvalidHeader", err)
	}
	if !strings.Contains(err.Error(), "too small for an 8-byte header length") {
		t.Errorf("ValidateFile(tiny) error = %v, want too-small-for-8-byte-length error", err)
	}
}

func TestValidateHeaderInvalidJSON(t *testing.T) {
	t.Parallel()
	cases := map[string]string{
		"not json":        "not json at all",
		"json array":      `[1,2,3]`,
		"tensor no dtype": `{"w": {"shape": [1], "data_offsets": [0, 1]}}`,
		"bad offsets":     `{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}`,
		"negative start":  `{"w": {"dtype": "F32", "shape": [1], "data_offsets": [-1, 4]}}`,
		"negative dim":    `{"w": {"dtype": "F32", "shape": [-2], "data_offsets": [0, 4]}}`,
		"metadata only":   `{"__metadata__": {"format": "pt"}}`,
		"metadata bad":    `{"__metadata__": "not-an-object", "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}`,
	}
	for name, headerJSON := range cases {
		var out bytes.Buffer
		var lenBuf [8]byte
		binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
		out.Write(lenBuf[:])
		out.WriteString(headerJSON)
		out.WriteString(strings.Repeat("\x00", 64))
		_, err := ValidateHeader(bytes.NewReader(out.Bytes()))
		if !errors.Is(err, ErrInvalidHeader) && !errors.Is(err, ErrNoTensors) {
			t.Errorf("ValidateHeader(%s) = %v, want ErrInvalidHeader or ErrNoTensors", name, err)
		}
	}
}

func TestValidateHeaderEmptyHeaderObject(t *testing.T) {
	t.Parallel()
	// "{}" declares zero tensors: rejected with ErrNoTensors.
	data := buildSafetensors(t, map[string]any{}, []byte{})
	if _, err := ValidateHeader(bytes.NewReader(data)); !errors.Is(err, ErrNoTensors) {
		t.Fatalf("ValidateHeader(empty) = %v, want ErrNoTensors", err)
	}
}

func TestValidateHeaderTruncatedHeader(t *testing.T) {
	t.Parallel()
	// Length prefix declares 100 bytes but the stream stops after 10.
	var out bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], 100)
	out.Write(lenBuf[:])
	out.WriteString(strings.Repeat("x", 10))
	if _, err := ValidateHeader(bytes.NewReader(out.Bytes())); !errors.Is(err, ErrInvalidHeader) {
		t.Fatalf("ValidateHeader(truncated header) = %v, want ErrInvalidHeader", err)
	}
	// Fewer than 8 bytes total.
	if _, err := ValidateHeader(bytes.NewReader([]byte{1, 2, 3})); !errors.Is(err, ErrInvalidHeader) {
		t.Fatalf("ValidateHeader(short) = %v, want ErrInvalidHeader", err)
	}
}
