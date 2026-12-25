package router

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestSDNativeMetadata(t *testing.T) {
	original, err := base64.StdEncoding.DecodeString(sdTestPNG)
	if err != nil {
		t.Fatal(err)
	}
	// sd-server emits the exact DGL program and WebUI prompt metadata as
	// PNG text chunks and a JSON-encoded info string.
	png := bytes.Clone(original[:33])
	for _, kind := range []string{"iTXt", "tEXt", "zTXt"} {
		data := []byte(kind + "dgl\x00/private/model.safetensors")
		png = binary.BigEndian.AppendUint32(png, uint32(len(data)-4))
		png = append(png, data...)
		png = binary.BigEndian.AppendUint32(png, crc32.ChecksumIEEE(data))
	}
	png = append(png, original[33:]...)
	payload := `{"images":["` + base64.StdEncoding.EncodeToString(png) + `"],"parameters":{"model":"public"},"info":"{\"seed\":7,\"generation_info\":[\"/private/model.safetensors\"],\"infotexts\":[\"/private/foo\"]}"}`
	resp := &http.Response{Header: make(http.Header), StatusCode: 200, Body: io.NopCloser(strings.NewReader(payload))}
	if err := scrubSDResponse(resp); err != nil {
		t.Fatal(err)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil || strings.Contains(string(data), "/private") || int64(len(data)) != resp.ContentLength {
		t.Fatalf("metadata leaked or incorrect length %s: %v", data, err)
	}
	var out struct {
		Images [][]byte
		Info   string
	}
	if json.Unmarshal(data, &out) != nil || len(out.Images) != 1 || !bytes.Equal(out.Images[0], original) || out.Info != `{"seed":7}` {
		t.Fatalf("unexpected body %s", data)
	}
	resp.Body = io.NopCloser(strings.NewReader(payload))
	resp.ContentLength = 64<<20 + 1
	if scrubSDResponse(resp) == nil {
		t.Error("accepted oversized SD response")
	}
	resp.ContentLength = -1
	for _, bad := range []string{
		strings.Replace(payload, `"],"parameters"`, `","","malformed"],"parameters"`, 1),
		strings.Replace(payload, `"],"parameters"`, `","","","","","extra"],"parameters"`, 1), `{}`, `{"images":["abc"],"info":"{}"}`, strings.Replace(payload, base64.StdEncoding.EncodeToString(png), base64.StdEncoding.EncodeToString(png[:len(png)-3]), 1)} {
		resp.Body = io.NopCloser(strings.NewReader(bad))
		if scrubSDResponse(resp) == nil {
			t.Error("accepted malformed SD output")
		}
	}
	resp.StatusCode = 204
	resp.Body = http.NoBody
	if scrubSDResponse(resp) == nil {
		t.Error("accepted 204")
	}
	resp.StatusCode = 500
	resp.Body = io.NopCloser(strings.NewReader(`{"message":"/private/path"}`))
	if err := scrubSDResponse(resp); err != nil {
		t.Fatal(err)
	}
	data, err = io.ReadAll(resp.Body)
	if err != nil || !json.Valid(data) || strings.Contains(string(data), "/private") || resp.StatusCode != 500 {
		t.Fatalf("unexpected error %s", data)
	}
}
