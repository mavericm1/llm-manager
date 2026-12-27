package router

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"mime/quotedprintable"
	"net/http"
	"strings"
	"sync"
	"unicode/utf8"
)

// permissiveJSONOpts matches encoding/json RFC 8259 tolerance (allowing
// duplicate object keys and escaped unpaired surrogates) and disables
// jsontext's internal object-namespace tracking so pooled decoders retain no
// per-object key maps across resets.
var permissiveJSONOpts = []jsontext.Options{
	jsontext.AllowDuplicateNames(true),
	jsontext.AllowInvalidUTF8(true),
}

type pooledJSONDecoder struct {
	buf bytes.Buffer
	dec *jsontext.Decoder
}

var jsonDecoderPool = sync.Pool{
	New: func() any {
		p := &pooledJSONDecoder{}
		p.dec = jsontext.NewDecoder(&p.buf, permissiveJSONOpts...)
		return p
	},
}

func (p *pooledJSONDecoder) reset(data []byte) {
	// Value-assigning *bytes.NewBuffer(data) points p.buf directly at data
	// without allocating, enabling jsontext.Decoder's zero-copy *bytes.Buffer
	// fast path. Calling reset(nil) on release drops all references to data.
	p.buf = *bytes.NewBuffer(data)
	p.dec.Reset(&p.buf, permissiveJSONOpts...)
}

func acquireJSONDecoder(data []byte) *pooledJSONDecoder {
	p := jsonDecoderPool.Get().(*pooledJSONDecoder)
	p.reset(data)
	return p
}

func releaseJSONDecoder(p *pooledJSONDecoder) {
	p.reset(nil)
	jsonDecoderPool.Put(p)
}

// Default body bounds (ARCHITECTURE.md §9: "enforce a configurable request
// body limit before extracting model. Bound concurrent body memory as well
// as individual requests").
const (
	// DefaultMaxRequestBodyBytes is the default per-request body limit.
	DefaultMaxRequestBodyBytes int64 = 16 << 20 // 16 MiB
	// DefaultMaxConcurrentBodyBytes is the default global limit on the
	// total body bytes held in memory by concurrent requests.
	DefaultMaxConcurrentBodyBytes int64 = 64 << 20 // 64 MiB

	// bodyChunkSize is the incremental read chunk for chunked/streaming
	// bodies with no declared Content-Length.
	bodyChunkSize = 32 << 10
)

// ErrBodyTooLarge marks a request body that exceeds the per-request or the
// global concurrent body budget. The router maps it to a protocol-specific 413.
var ErrBodyTooLarge = errors.New("router: request body exceeds the configured limit")

// BodyLimiter enforces both a per-request body limit
// (MaxRequestBodyBytes) and a global concurrent body budget
// (MaxConcurrentBodyBytes) while reading a request body (ARCHITECTURE.md §9
// step 1). Both an oversized declared Content-Length and a chunked/streaming
// body that grows past the limit are rejected with ErrBodyTooLarge (413).
//
// The budget is held for the lifetime of the returned release function: the
// caller MUST invoke it (typically via defer) after proxying completes, so
// concurrent body memory stays bounded across the whole request.
type BodyLimiter struct {
	perRequest int64
	global     int64

	mu      sync.Mutex
	current int64 // bytes currently reserved against the global budget
}

// NewBodyLimiter returns a body limiter with the given bounds. Non-positive
// bounds fall back to the documented defaults.
func NewBodyLimiter(perRequest, global int64) *BodyLimiter {
	if perRequest <= 0 {
		perRequest = DefaultMaxRequestBodyBytes
	}
	if global <= 0 {
		global = DefaultMaxConcurrentBodyBytes
	}
	return &BodyLimiter{perRequest: perRequest, global: global}
}

var bodyChunkPool = sync.Pool{
	New: func() any {
		b := make([]byte, bodyChunkSize)
		return &b
	},
}

// Read reads r.Body under both limits and returns the exact bounded body
// bytes plus an idempotent release function for the reserved global budget. It
// rejects an oversized declared Content-Length without reading the body,
// and stops (releasing its reservation) as soon as a chunked body grows
// past either limit. Read errors other than the size limits are propagated.
func (bl *BodyLimiter) Read(r *http.Request) ([]byte, func(), error) {
	// Fast reject: declared Content-Length over the per-request limit.
	if r.ContentLength > bl.perRequest {
		return nil, nil, ErrBodyTooLarge
	}

	reserved := int64(0)
	if r.ContentLength > 0 {
		// Reserve the declared size up front against the global budget.
		if !bl.reserve(r.ContentLength) {
			return nil, nil, ErrBodyTooLarge
		}
		reserved = r.ContentLength

		// Known-length fast path: read directly into the destination slice
		// without an intermediate chunk buffer or double copy. Probe 1 extra
		// byte after ContentLength to reject bodies that exceed the declared
		// size (e.g. forged requests without net/http server capping).
		buf := make([]byte, r.ContentLength)
		_, err := io.ReadFull(r.Body, buf)
		switch {
		case err == nil:
			// Check for trailing bytes beyond ContentLength.
			var extra [1]byte
			en, eerr := r.Body.Read(extra[:])
			if en > 0 {
				// Body exceeded declared Content-Length; enforce limits.
				if reserved+int64(en) > bl.perRequest || !bl.reserve(int64(en)) {
					bl.release(reserved)
					return nil, nil, ErrBodyTooLarge
				}
				buf = append(buf, extra[:en]...)
				reserved += int64(en)
				return bl.readChunkedTail(r.Body, buf, reserved)
			}
			if eerr != nil && !errors.Is(eerr, io.EOF) {
				bl.release(reserved)
				return nil, nil, eerr
			}
			return buf, bl.makeRelease(reserved), nil
		case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
			bl.release(reserved)
			return nil, nil, io.ErrUnexpectedEOF
		default:
			bl.release(reserved)
			return nil, nil, err
		}
	}

	return bl.readChunkedTail(r.Body, nil, reserved)
}

func (bl *BodyLimiter) readChunkedTail(body io.Reader, buf []byte, reserved int64) ([]byte, func(), error) {
	tmpPtr := bodyChunkPool.Get().(*[]byte)
	tmp := *tmpPtr
	defer bodyChunkPool.Put(tmpPtr)

	for {
		n, err := body.Read(tmp)
		if n > 0 {
			if int64(len(buf))+int64(n) > bl.perRequest {
				bl.release(reserved)
				return nil, nil, ErrBodyTooLarge
			}
			target := int64(len(buf)) + int64(n)
			if target > reserved {
				if !bl.reserve(target - reserved) {
					bl.release(reserved)
					return nil, nil, ErrBodyTooLarge
				}
				reserved = target
			}
			buf = append(buf, tmp[:n]...)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			bl.release(reserved)
			return nil, nil, err
		}
	}

	return buf, bl.makeRelease(reserved), nil
}

// makeRelease returns an idempotent release closure so callers can release
// the body budget eagerly (e.g. when upstream finishes reading the request
// body) while keeping a deferred fallback release safe.
func (bl *BodyLimiter) makeRelease(reserved int64) func() {
	var once sync.Once
	return func() {
		once.Do(func() { bl.release(reserved) })
	}
}

// reserve atomically adds n bytes to the global budget, reporting false
// when the budget would be exceeded (nothing is reserved in that case).
func (bl *BodyLimiter) reserve(n int64) bool {
	bl.mu.Lock()
	defer bl.mu.Unlock()
	if n > bl.global-bl.current {
		return false
	}
	bl.current += n
	return true
}

// release returns n bytes to the global budget.
func (bl *BodyLimiter) release(n int64) {
	if n <= 0 {
		return
	}
	bl.mu.Lock()
	bl.current -= n
	if bl.current < 0 {
		bl.current = 0
	}
	bl.mu.Unlock()
}

// Reserved returns the bytes currently reserved against the global budget
// (test/diagnostics inspection).
func (bl *BodyLimiter) Reserved() int64 {
	bl.mu.Lock()
	defer bl.mu.Unlock()
	return bl.current
}

// ---------------------------------------------------------------------------
// Top-level "model" extraction (no extra copies of payload data).
// ---------------------------------------------------------------------------

// modelSpan locates the top-level "model" string value in a JSON request
// body. spanStart/spanEnd are the byte offsets of the quoted value
// (including quotes); id is the decoded model ID. Only the model value is
// ever materialized — base64 vision payloads and other fields are never
// decoded or copied. json reports whether the span points into a JSON
// body and the value is rewritable via rewriteModelID; multipart/
// form-data extractions (OpenAI POST /v1/images/edits) carry json false
// and a zero span: their bounded body is preserved verbatim for proxying
// and is never rewritten.
type modelSpan struct {
	id        string
	spanStart int
	spanEnd   int
	json      bool
	stream    bool // a top-level stream:true, independent of field order
}

// ErrModelMissing marks a request body without a usable top-level string
// "model" field.
var ErrModelMissing = errors.New(`router: request body must carry a top-level string "model" field`)

// extractModel validates body as a complete UTF-8 JSON object and locates the
// top-level "model" string value in a single streaming pass without copying or
// materializing nested payloads (such as base64 vision images). Duplicate,
// missing, empty, or non-string top-level "model" fields return ErrModelMissing;
// non-object or syntactically invalid JSON returns errInvalidFields.
func extractModel(body []byte) (modelSpan, error) {
	if !utf8.Valid(body) {
		return modelSpan{}, errInvalidFields
	}
	p := acquireJSONDecoder(body)
	defer releaseJSONDecoder(p)
	dec := p.dec

	if dec.PeekKind() != '{' {
		return modelSpan{}, errInvalidFields
	}
	if _, err := dec.ReadToken(); err != nil {
		return modelSpan{}, errInvalidFields
	}
	var found modelSpan
	badModel := false
	for dec.PeekKind() != '}' {
		keyTok, err := dec.ReadToken()
		if err != nil {
			return modelSpan{}, errInvalidFields
		}
		switch keyTok.String() {
		case "stream":
			// Leave validation and duplicate-key semantics to the engine.
			// Any true value can require a dedicated stream connection.
			found.stream = found.stream || dec.PeekKind() == 't'
		case "model":
			if found.json || badModel || dec.PeekKind() != '"' {
				badModel = true
				if err := dec.SkipValue(); err != nil {
					return modelSpan{}, errInvalidFields
				}
				continue
			}
			val, err := dec.ReadValue()
			if err != nil {
				return modelSpan{}, errInvalidFields
			}
			end := int(dec.InputOffset())
			start := end - len(val)
			id, err := decodeJSONString(body, start, end)
			if err != nil || id == "" {
				badModel = true
				continue
			}
			found.id = id
			found.spanStart, found.spanEnd = start, end
			found.json = true
			continue
		}
		if err := dec.SkipValue(); err != nil {
			return modelSpan{}, errInvalidFields
		}
	}
	if _, err := dec.ReadToken(); err != nil {
		return modelSpan{}, errInvalidFields
	}
	if _, err := dec.ReadToken(); !errors.Is(err, io.EOF) {
		return modelSpan{}, errInvalidFields
	}
	if badModel || !found.json {
		return modelSpan{}, ErrModelMissing
	}
	return found, nil
}

// decodeJSONString decodes the quoted JSON string span [start, end).
// Unescaped values are decoded without any intermediate copy beyond the
// returned string itself. Escaped JSON strings use encoding/json so RFC 8259
// escapes like "\/" and UTF-16 surrogate pairs decode accurately.
func decodeJSONString(body []byte, start, end int) (string, error) {
	raw := body[start+1 : end-1]
	if bytes.IndexByte(raw, '\\') < 0 {
		return string(raw), nil
	}
	var s string
	if err := json.Unmarshal(body[start:end], &s); err != nil {
		return "", ErrModelMissing
	}
	return s, nil
}

// rewriteModelID returns body with the top-level "model" value replaced by
// translated. It is only called when the adapter's TranslateModelID differs
// from the requested ID; every other byte of the bounded body (including
// base64 vision payloads) is preserved verbatim.
func rewriteModelID(body []byte, m modelSpan, translated string) []byte {
	quoted, err := json.Marshal(translated)
	if err != nil {
		return body
	}
	out := make([]byte, 0, len(body)-(m.spanEnd-m.spanStart)+len(quoted))
	out = append(out, body[:m.spanStart]...)
	out = append(out, quoted...)
	out = append(out, body[m.spanEnd:]...)
	return out
}

// rewriteModelReader returns an io.Reader and exact Content-Length for body
// with the top-level "model" value replaced by translated without allocating
// a second copy of the full request body (preserving large base64 vision
// payloads zero-copy).
func rewriteModelReader(body []byte, m modelSpan, translated string) (io.Reader, int64) {
	quoted, err := json.Marshal(translated)
	if err != nil {
		return bytes.NewReader(body), int64(len(body))
	}
	length := int64(len(body) - (m.spanEnd - m.spanStart) + len(quoted))
	r := io.MultiReader(
		bytes.NewReader(body[:m.spanStart]),
		bytes.NewReader(quoted),
		bytes.NewReader(body[m.spanEnd:]),
	)
	return r, length
}

// ---------------------------------------------------------------------------
// Content-type-aware extraction (JSON and multipart/form-data).
// ---------------------------------------------------------------------------

// maxMultipartModelValueBytes bounds the "model" form-field value read
// from a multipart/form-data body: the field is a model ID, never more
// than a few hundred bytes; anything larger is treated as missing.
const maxMultipartModelValueBytes = 64 << 10

// extractModelForRequest extracts the top-level "model" value of a bounded
// request body, honoring the request Content-Type:
//
//   - multipart/form-data (OpenAI POST /v1/images/edits carries "model"
//     as a form field alongside the image file): the form fields are
//     parsed with mime/multipart; the returned span is NOT rewritable
//     (json false) — the bounded multipart body is preserved verbatim for
//     proxying (ARCHITECTURE.md §9 step 1: "Avoid decoding base64 vision
//     payloads into extra copies. Preserve the bounded body for
//     proxying").
//   - anything else (application/json and friends): the minimal JSON
//     structure walk of extractModel, with a rewritable span.
//
// A missing or unusable "model" value yields ErrModelMissing for both
// shapes, so the caller answers the OpenAI-shaped 400 uniformly.
func extractModelForRequest(r *http.Request, body []byte) (modelSpan, error) {
	if isMultipartRequest(r) {
		id, err := extractMultipartModel(r.Header.Get("Content-Type"), body)
		if err != nil {
			return modelSpan{}, err
		}
		return modelSpan{id: id}, nil
	}
	return extractModel(body)
}

// isMultipartRequest reports whether the request declares a
// multipart/form-data Content-Type. mime.ParseMediaType lowercases the
// media type and rejects malformed headers, so the comparison is exact
// ("multipart/form-dataX" no longer matches) and a missing or malformed
// Content-Type is safely not multipart.
func isMultipartRequest(r *http.Request) bool {
	mediaType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	return err == nil && mediaType == "multipart/form-data"
}

// extractMultipartModel parses a multipart/form-data body and returns the
// first non-empty "model" form-field value. File parts (the image payload
// of an OpenAI image edit) are closed without buffering their content:
// only the small form fields are ever materialized.
func extractMultipartModel(contentType string, body []byte) (string, error) {
	_, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		return "", ErrModelMissing
	}
	boundary := params["boundary"]
	if boundary == "" {
		return "", ErrModelMissing
	}
	mr := multipart.NewReader(bytes.NewReader(body), boundary)
	for {
		part, err := mr.NextPart()
		if err != nil {
			// io.EOF (no more parts) and any parse error both mean
			// "no usable model field": the caller answers 400.
			return "", ErrModelMissing
		}
		if part.FormName() == "model" {
			val, readErr := io.ReadAll(io.LimitReader(part, maxMultipartModelValueBytes+1))
			_ = part.Close()
			if readErr != nil || len(val) > maxMultipartModelValueBytes {
				return "", ErrModelMissing
			}
			if id := strings.TrimSpace(string(val)); id != "" {
				return id, nil
			}
			return "", ErrModelMissing
		}
		// Non-model fields (and file parts): close without buffering.
		_ = part.Close()
	}
}

// stripMultipartPrefix locates the model by part, never by searching upload
// bytes for a selector that could also appear in a prompt or file. NextRawPart
// gives us each payload length without decoding or buffering the upload.
func stripMultipartPrefix(r *http.Request, body []byte, id, localID string) (io.Reader, int64, error) {
	_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		return nil, 0, ErrModelMissing
	}
	boundary := params["boundary"]
	mr := multipart.NewReader(bytes.NewReader(body), boundary)
	rest := body
	delimiter := []byte("--" + boundary)
	for {
		p, err := mr.NextRawPart()
		if err != nil {
			return nil, 0, ErrModelMissing
		}
		// Track the offset separately because multipart.Reader buffers ahead.
		var inHeaders bool
		for {
			line, tail, ok := bytes.Cut(rest, []byte("\n"))
			if !ok {
				return nil, 0, ErrModelMissing
			}
			rest = tail
			if !inHeaders {
				inHeaders = bytes.Equal(bytes.TrimRight(line, " \t\r"), delimiter)
			} else if len(bytes.TrimSuffix(line, []byte("\r"))) == 0 {
				break
			}
		}
		n, err := io.Copy(io.Discard, p)
		if err != nil || n > int64(len(rest)) {
			return nil, 0, ErrModelMissing
		}
		if p.FormName() == "model" {
			// NextPart already decoded and bounded the first model field
			// during extraction. Replace its entire encoded payload, including
			// any soft line breaks, and preserve the original MIME headers.
			if strings.EqualFold(p.Header.Get("Content-Transfer-Encoding"), "quoted-printable") {
				var encoded bytes.Buffer
				writer := quotedprintable.NewWriter(&encoded)
				if _, err := io.WriteString(writer, localID); err != nil {
					return nil, 0, err
				}
				if err := writer.Close(); err != nil {
					return nil, 0, err
				}
				before := body[:len(body)-len(rest)]
				return io.MultiReader(bytes.NewReader(before), &encoded, bytes.NewReader(rest[n:])), int64(len(body)+encoded.Len()) - n, nil
			}
			raw := rest[:n]
			if n > maxMultipartModelValueBytes || strings.TrimSpace(string(raw)) != id {
				return nil, 0, ErrModelMissing
			}
			removed := len(id) - len(localID)
			start := len(body) - len(rest) + bytes.Index(raw, []byte(id))
			return io.MultiReader(bytes.NewReader(body[:start]), bytes.NewReader(body[start+removed:])), int64(len(body) - removed), nil
		}
		rest = rest[n:]
	}
}
