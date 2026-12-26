package router

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func TestExtractModel(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		body    string
		wantID  string
		wantErr bool
	}{
		{"simple", `{"model":"abc","messages":[]}`, "abc", false},
		{"model not first", `{"messages":[{"role":"user","content":"hi"}],"model":"m2","stream":true}`, "m2", false},
		{"nested model ignored", `{"model":"outer","messages":[{"role":"user","content":"{\"model\":\"inner\"}"}]}`, "outer", false},
		{"nested object model ignored", `{"meta":{"model":"deep"},"model":"top"}`, "top", false},
		{"whitespace", "{\n  \"model\" : \"spaced\" \n}", "spaced", false},
		{"escaped solidus", `{"model":"unsloth\/Qwen3-8B-GGUF","messages":[]}`, "unsloth/Qwen3-8B-GGUF", false},
		{"escaped unicode", `{"model":"model-\u0041","messages":[]}`, "model-A", false},
		{"base64 payload untouched", `{"model":"vis","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,QUJD"}}]}]}`, "vis", false},
		{"missing model", `{"messages":[]}`, "", true},
		{"non-string model", `{"model":42}`, "", true},
		{"null model", `{"model":null}`, "", true},
		{"not an object", `[]`, "", true},
		{"empty object", `{}`, "", true},
		{"model key without value", `{"model":}`, "", true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m, err := extractModel([]byte(c.body))
			if c.wantErr {
				if err == nil {
					t.Fatalf("extractModel(%q) = %+v, want error", c.body, m)
				}
				return
			}
			if err != nil {
				t.Fatalf("extractModel(%q): %v", c.body, err)
			}
			if m.id != c.wantID {
				t.Errorf("extractModel(%q).id = %q, want %q", c.body, m.id, c.wantID)
			}
			// The span must address exactly the quoted value.
			span := string([]byte(c.body)[m.spanStart:m.spanEnd])
			var decoded string
			if err := json.Unmarshal([]byte(span), &decoded); err != nil || decoded != c.wantID {
				t.Errorf("span = %q (decoded=%q, err=%v), want the quoted model value %q", span, decoded, err, c.wantID)
			}
		})
	}
}

func TestRewriteModelID(t *testing.T) {
	t.Parallel()
	body := `{"model":"public-id","messages":[{"role":"user","content":"data:image/png;base64,QUJDRA=="}],"stream":true}`
	m, err := extractModel([]byte(body))
	if err != nil {
		t.Fatalf("extractModel: %v", err)
	}
	rewritten := rewriteModelID([]byte(body), m, "weights-file.gguf")

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(rewritten, &parsed); err != nil {
		t.Fatalf("rewritten body is not valid JSON: %v", err)
	}
	var id string
	if err := json.Unmarshal(parsed["model"], &id); err != nil || id != "weights-file.gguf" {
		t.Errorf("rewritten model = %q (err %v), want weights-file.gguf", id, err)
	}
	// Everything except the model value is preserved verbatim.
	if !bytes.Contains(rewritten, []byte(`"content":"data:image/png;base64,QUJDRA=="`)) {
		t.Errorf("rewrite disturbed the base64 payload: %s", rewritten)
	}
	if !bytes.Contains(rewritten, []byte(`"stream":true`)) {
		t.Errorf("rewrite disturbed the stream flag: %s", rewritten)
	}

	// Zero-copy MultiReader variant must produce byte-identical output and exact Content-Length.
	r, n := rewriteModelReader([]byte(body), m, "weights-file.gguf")
	streamed, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read rewriteModelReader: %v", err)
	}
	if int64(len(streamed)) != n || !bytes.Equal(streamed, rewritten) {
		t.Errorf("rewriteModelReader len=%d (%q), want len=%d (%q)", n, streamed, len(rewritten), rewritten)
	}
}

func TestBodyLimiterPerRequestContentLength(t *testing.T) {
	t.Parallel()
	bl := NewBodyLimiter(1024, 64*1024)

	// Declared Content-Length over the per-request limit: rejected
	// without reading the body at all.
	r := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(strings.Repeat("x", 2048)))
	if r.ContentLength != 2048 {
		t.Fatalf("test request ContentLength = %d, want 2048", r.ContentLength)
	}
	if _, _, err := bl.Read(r); err != ErrBodyTooLarge {
		t.Errorf("Read(oversized CL) = %v, want ErrBodyTooLarge", err)
	}
	if bl.Reserved() != 0 {
		t.Errorf("reserved = %d after rejection, want 0", bl.Reserved())
	}

	// Within the limit: accepted, budget held until release.
	r = httptest.NewRequest(http.MethodPost, "/", strings.NewReader(strings.Repeat("x", 512)))
	body, release, err := bl.Read(r)
	if err != nil {
		t.Fatalf("Read(512B): %v", err)
	}
	if len(body) != 512 {
		t.Errorf("body length = %d, want 512", len(body))
	}
	if bl.Reserved() != 512 {
		t.Errorf("reserved = %d, want 512", bl.Reserved())
	}
	release()
	if bl.Reserved() != 0 {
		t.Errorf("reserved = %d after release, want 0", bl.Reserved())
	}
}

func TestBodyLimiterChunkedOverLimit(t *testing.T) {
	t.Parallel()
	bl := NewBodyLimiter(4096, 64*1024)

	// Chunked body (no declared Content-Length) exceeding the per-request
	// limit mid-stream: rejected with ErrBodyTooLarge, budget released.
	r := httptest.NewRequest(http.MethodPost, "/", &slowReader{chunk: 1024, total: 16 * 1024})
	r.ContentLength = -1 // force chunked/streaming semantics
	if _, _, err := bl.Read(r); err != ErrBodyTooLarge {
		t.Errorf("Read(chunked oversized) = %v, want ErrBodyTooLarge", err)
	}
	if bl.Reserved() != 0 {
		t.Errorf("reserved = %d after chunked rejection, want 0", bl.Reserved())
	}
}

func TestBodyLimiterGlobalConcurrentCap(t *testing.T) {
	t.Parallel()
	// Per-request limit is generous; the GLOBAL concurrent budget is the
	// binding constraint.
	bl := NewBodyLimiter(1<<20, 100*1024)

	r1 := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(strings.Repeat("x", 64*1024)))
	body1, release1, err := bl.Read(r1)
	if err != nil {
		t.Fatalf("first Read: %v", err)
	}
	if len(body1) != 64*1024 {
		t.Fatalf("first body = %d bytes, want 65536", len(body1))
	}

	// A second concurrent body that would push total past the global cap
	// is rejected.
	r2 := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(strings.Repeat("x", 64*1024)))
	if _, _, err := bl.Read(r2); err != ErrBodyTooLarge {
		t.Errorf("second concurrent Read = %v, want ErrBodyTooLarge (global cap)", err)
	}
	if bl.Reserved() != 64*1024 {
		t.Errorf("reserved = %d, want only the first body's 65536", bl.Reserved())
	}

	// After release, the second body fits again.
	release1()
	r3 := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(strings.Repeat("x", 32*1024)))
	if _, release3, err := bl.Read(r3); err != nil {
		t.Errorf("Read after release: %v", err)
	} else {
		release3()
	}
}

func TestBodyLimitHTTP413(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "bounded",
		Workload:     newTestWorkload(t, "bounded", "bounded"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{MaxRequestBodyBytes: 1024}, loader, entry)

	// Oversized declared Content-Length → 413 OpenAI envelope.
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("bounded", false)+strings.Repeat(" ", 2048))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized CL request = %d, want 413: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "request_too_large" {
		t.Errorf("error code = %v, want request_too_large", env.Error.Code)
	}

	// Oversized chunked body → 413 as well.
	chunked := &slowReader{chunk: 512, total: 4096}
	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", chunked)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err = srv.Client().Do(req)
	if err != nil {
		t.Fatalf("chunked POST: %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized chunked request = %d, want 413: %s", resp.StatusCode, body)
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for oversized bodies", got)
	}
}

// slowReader is an io.Reader that produces total bytes in chunks; used to
// simulate chunked/streaming request bodies.
type slowReader struct {
	chunk int
	total int
	read  int
}

func (r *slowReader) Read(p []byte) (int, error) {
	if r.read >= r.total {
		return 0, io.EOF
	}
	n := r.chunk
	if len(p) < n {
		n = len(p)
	}
	if r.read+n > r.total {
		n = r.total - r.read
	}
	for i := 0; i < n; i++ {
		p[i] = 'x'
	}
	r.read += n
	return n, nil
}

func TestBodyLimiterRejectsTruncatedRequests(t *testing.T) {
	for _, body := range []string{"", `{"model":"abc"}`} {
		bl := NewBodyLimiter(64, 64)
		r := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body))
		r.ContentLength = 64
		got, release, err := bl.Read(r)
		if err != io.ErrUnexpectedEOF || got != nil || release != nil || bl.Reserved() != 0 {
			t.Fatalf("truncated %q: body=%q err=%v reserved=%d", body, got, err, bl.Reserved())
		}
	}
}

func TestExtractModelCompatibilityAndEdgeCases(t *testing.T) {
	t.Parallel()
	// Duplicate top-level "model" must classify as ErrModelMissing (missing_model),
	// not errInvalidFields (invalid_body).
	if _, err := extractModel([]byte(`{"model":"a","model":"b"}`)); err != ErrModelMissing {
		t.Fatalf("duplicate model err = %v, want ErrModelMissing", err)
	}
	// Duplicate unrelated nested/top-level fields remain accepted like encoding/json.
	if m, err := extractModel([]byte(`{"model":"ok","meta":{"x":1,"x":2},"k":1,"k":2}`)); err != nil || m.id != "ok" {
		t.Fatalf("duplicate unrelated fields: got (%+v, %v), want ok", m, err)
	}
	// Escaped unpaired UTF-16 surrogate in unrelated field remains accepted.
	if m, err := extractModel([]byte(`{"model":"ok","text":"\ud800"}`)); err != nil || m.id != "ok" {
		t.Fatalf("escaped unpaired surrogate: got (%+v, %v), want ok", m, err)
	}
	// Raw invalid UTF-8 bytes must still be rejected as errInvalidFields.
	if _, err := extractModel([]byte("{\"model\":\"ok\",\"text\":\"\xff\"}")); err != errInvalidFields {
		t.Fatalf("raw invalid UTF-8 err = %v, want errInvalidFields", err)
	}
}

func TestStreamOutcomeCompatibilityAndCROnly(t *testing.T) {
	t.Parallel()
	// Duplicate unrelated keys alongside an error field must still flag failure.
	var s streamOutcome
	s.observe([]byte("data: {\"x\":1,\"x\":2,\"error\":{\"message\":\"boom\"}}\n\n"))
	if !s.failed {
		t.Fatal("streamOutcome missed error payload with duplicate keys")
	}
	// Escaped unpaired surrogate alongside an error field must still flag failure.
	var s2 streamOutcome
	s2.observe([]byte("data: {\"text\":\"\\ud800\",\"error\":{\"message\":\"boom\"}}\n\n"))
	if !s2.failed {
		t.Fatal("streamOutcome missed error payload with escaped surrogate")
	}
	// CR-only SSE stream must stay linear and detect error events cleanly.
	var crBuf bytes.Buffer
	for range 2000 {
		crBuf.WriteString("data: {\"ok\":true}\r\r")
	}
	crBuf.WriteString("data: {\"type\":\"response.failed\"}\r\r")
	var s3 streamOutcome
	s3.observe(crBuf.Bytes())
	if !s3.failed {
		t.Fatal("streamOutcome missed error in CR-only stream")
	}
}
