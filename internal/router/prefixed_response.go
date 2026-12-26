package router

import (
	"bufio"
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"io"
	"mime"
	"net/http"
	"strconv"
	"sync"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

const (
	defaultMaxPrefixedJSONBytes     = 4 << 20
	defaultMaxPrefixedSDJSONBytes   = 64 << 20
	defaultMaxPrefixedSSEEventBytes = 2 << 20
)

var (
	sseReaderPool = sync.Pool{
		New: func() any {
			return bufio.NewReader(nil)
		},
	}
	modelKeyNeedle    = []byte(`"model"`)
	sseNewline        = []byte("\n")
	sseCarriageReturn = []byte("\r")
)

func (route inferenceRoute) rewritesPrefixedModel() bool {
	if route.endpoint != "" {
		switch route.endpoint {
		case adapters.EndpointChatCompletions, adapters.EndpointCompletions, adapters.EndpointEmbeddings:
			return true
		default:
			return false
		}
	}
	switch route.api {
	case Responses, Messages, Rerank, LlamaCompletion, LlamaInfill, Transcription, Txt2Img, Img2Img:
		return true
	default:
		return false
	}
}

func (route inferenceRoute) nestedModelKey() string {
	switch route.api {
	case Responses:
		return "response"
	case Messages:
		return "message"
	default:
		return ""
	}
}

func rewritePrefixedResponse(route inferenceRoute, resp *http.Response, publicID string) error {
	maxJSON := defaultMaxPrefixedJSONBytes
	if route.api == Txt2Img || route.api == Img2Img {
		maxJSON = defaultMaxPrefixedSDJSONBytes
	}
	return rewritePrefixedResponseWithLimits(
		route,
		resp,
		publicID,
		maxJSON,
		defaultMaxPrefixedSSEEventBytes,
	)
}

func rewritePrefixedResponseWithLimits(route inferenceRoute, resp *http.Response, publicID string, maxJSONBytes, maxSSEEventBytes int) error {
	if publicID == "" || resp == nil || resp.Body == nil || resp.StatusCode != http.StatusOK || !route.rewritesPrefixedModel() {
		return nil
	}
	if len(resp.Header.Values("Content-Encoding")) != 0 || len(resp.Header.Values("Content-Type")) != 1 {
		return nil
	}
	mediaType, _, err := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if err != nil {
		return nil
	}
	quoted, err := marshalJSONString(publicID)
	if err != nil {
		return nil
	}
	switch mediaType {
	case "application/json":
		// WebUI echoes the worker's request selector inside parameters.
		nestedKey := ""
		if route.api == Txt2Img || route.api == Img2Img {
			nestedKey = "parameters"
		}
		return rewritePrefixedJSONResponse(resp, quoted, nestedKey, int64(maxJSONBytes))
	case "text/event-stream":
		resp.Body = newSSEModelRewriter(resp.Body, quoted, route.nestedModelKey(), maxSSEEventBytes)
		resp.ContentLength = -1
		resp.Header.Del("Content-Length")
		return nil
	default:
		return nil
	}
}

type prefixReadCloser struct {
	io.Reader
	io.Closer
}

func rewritePrefixedJSONResponse(resp *http.Response, quotedPublicID []byte, nestedKey string, maxBytes int64) error {
	if maxBytes <= 0 || resp.ContentLength > maxBytes {
		return nil
	}
	original := resp.Body
	buf, err := io.ReadAll(io.LimitReader(original, maxBytes+1))
	if err != nil {
		_ = original.Close()
		return err
	}
	if int64(len(buf)) > maxBytes {
		resp.Body = prefixReadCloser{
			Reader: io.MultiReader(bytes.NewReader(buf), original),
			Closer: original,
		}
		return nil
	}
	_ = original.Close()
	rewritten, changed := rewriteModelInJSON(buf, quotedPublicID, nestedKey)
	resp.Body = io.NopCloser(bytes.NewReader(rewritten))
	if changed {
		resp.ContentLength = int64(len(rewritten))
		resp.TransferEncoding = nil
		resp.Header.Set("Content-Length", strconv.Itoa(len(rewritten)))
	}
	return nil
}

func marshalJSONString(s string) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(s); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), sseNewline), nil
}

// rewriteModelInJSON replaces string values of top-level "model" properties
// (and, when nestedKey != "", direct "model" properties inside that top-level
// object property) with quotedPublicID without re-encoding or disturbing any
// other JSON fields, numbers, or arbitrary text payloads.
func rewriteModelInJSON(data, quotedPublicID []byte, nestedKey string) ([]byte, bool) {
	if !bytes.Contains(data, modelKeyNeedle) && !bytes.Contains(data, sseUnicodeEscNeedle) {
		return data, false
	}
	dec := jsontext.NewDecoder(bytes.NewBuffer(data))
	var spans [][2]int
	out, _, changed := rewriteModelInJSONWithBuffers(dec, data, quotedPublicID, nestedKey, spans, nil)
	if !changed {
		return data, false
	}
	return out, true
}

// rewriteModelInJSONWithBuffers rewrites model spans into dst and returns
// (nextDst, nextSpans, changed). When changed is false, nextDst is always
// the caller's original dst (never aliasing data) so callers can reuse dst
// across events without corrupting their input buffer.
func rewriteModelInJSONWithBuffers(dec *jsontext.Decoder, data, quotedPublicID []byte, nestedKey string, spans [][2]int, dst []byte) ([]byte, [][2]int, bool) {
	spans = spans[:0]
	if !modelSpans(dec, nestedKey, &spans) || dec.PeekKind() != 0 || len(bytes.TrimSpace(data[dec.InputOffset():])) != 0 {
		return dst, spans, false
	}
	if len(spans) == 0 {
		return dst, spans, false
	}
	changed := false
	delta := 0
	for _, sp := range spans {
		if !bytes.Equal(data[sp[0]:sp[1]], quotedPublicID) {
			changed = true
		}
		delta += len(quotedPublicID) - (sp[1] - sp[0])
	}
	if !changed {
		return dst, spans, false
	}
	need := len(data) + delta
	if cap(dst) < need {
		dst = make([]byte, 0, need)
	} else {
		dst = dst[:0]
	}
	pos := 0
	for _, sp := range spans {
		dst = append(dst, data[pos:sp[0]]...)
		dst = append(dst, quotedPublicID...)
		pos = sp[1]
	}
	dst = append(dst, data[pos:]...)
	return dst, spans, true
}

// Read only the envelope fields. Decoder offsets let us splice the original
// bytes without reserializing generated content or embedding vectors.
func modelSpans(dec *jsontext.Decoder, nestedKey string, spans *[][2]int) bool {
	if dec.PeekKind() != '{' {
		return false
	}
	if _, err := dec.ReadToken(); err != nil {
		return false
	}
	for dec.PeekKind() != '}' {
		key, err := dec.ReadToken()
		if err != nil {
			return false
		}
		name := key.String()
		switch {
		case name == "model" && dec.PeekKind() == '"':
			value, err := dec.ReadValue()
			if err != nil {
				return false
			}
			end := int(dec.InputOffset())
			*spans = append(*spans, [2]int{end - len(value), end})
		case nestedKey != "" && name == nestedKey && dec.PeekKind() == '{':
			if !modelSpans(dec, "", spans) {
				return false
			}
		default:
			if dec.SkipValue() != nil {
				return false
			}
		}
	}
	_, err := dec.ReadToken()
	return err == nil
}

type sseModelRewriter struct {
	closer                   io.Closer
	src                      *bufio.Reader
	quotedPublicID           []byte
	nestedKey                string
	maxEventBytes            int
	pending                  []byte
	err                      error
	started                  bool
	passthrough, partialLine bool
	closed                   bool

	// Reusable per-stream scratch buffers and strict JSON decoder to avoid
	// allocating on every SSE event without retaining decoder state globally.
	eventBuf     []byte
	joinedBuf    []byte
	rewrittenBuf []byte
	outBuf       []byte
	fieldsBuf    [][2]int
	spansBuf     [][2]int
	decBuf       bytes.Buffer
	dec          *jsontext.Decoder
}

func newSSEModelRewriter(src io.ReadCloser, quoted []byte, nestedKey string, limit int) *sseModelRewriter {
	br := sseReaderPool.Get().(*bufio.Reader)
	br.Reset(src)
	return &sseModelRewriter{
		closer:         src,
		src:            br,
		quotedPublicID: quoted,
		nestedKey:      nestedKey,
		maxEventBytes:  limit,
	}
}

func (r *sseModelRewriter) Close() error {
	if !r.closed {
		r.closed = true
		if r.src != nil {
			r.src.Reset(nil)
			sseReaderPool.Put(r.src)
			r.src = nil
		}
		if r.dec != nil {
			r.decBuf = bytes.Buffer{}
			r.dec = nil
		}
	}
	return r.closer.Close()
}

func (r *sseModelRewriter) Read(p []byte) (int, error) {
	if !r.started {
		r.started = true
		// Forward the optional opening BOM separately so the event parser
		// sees the first field name exactly as an SSE client would.
		first, _, err := r.src.ReadRune()
		if err != nil {
			return 0, err
		}
		if first == '\ufeff' {
			r.pending = sseUTF8BOM
		} else if err := r.src.UnreadRune(); err != nil {
			return 0, err
		}
	}
	for len(r.pending) == 0 {
		if r.err != nil {
			return 0, r.err
		}
		r.readEvent()
	}
	n := copy(p, r.pending)
	r.pending = r.pending[n:]
	return n, nil
}

// Read through a blank line, streaming comments and event headers immediately.
// Once the limit is crossed, pass through fragments until the next event.
func (r *sseModelRewriter) readEvent() {
	event := r.eventBuf[:0]
	lineStart := 0
	for {
		part, err := r.src.ReadSlice('\n')
		full := err != bufio.ErrBufferFull
		if full {
			r.err = err
		}
		if r.passthrough || len(event)+len(part) > r.maxEventBytes {
			event = append(event, part...)
			r.eventBuf = event
			r.pending = event
			r.passthrough = lineStart < len(event)-len(part) || r.partialLine || !full || !blankSSELine(part)
			r.partialLine = !full
			return
		}
		event = append(event, part...)
		if !full {
			continue
		}
		line := event[lineStart:]
		if lineStart == 0 && !bytes.HasPrefix(line, sseDataPrefix) {
			r.eventBuf = event
			r.pending = event
			return
		}
		if err != nil || blankSSELine(line) {
			r.eventBuf = event
			r.pending = r.rewriteEvent(event)
			return
		}
		lineStart = len(event)
	}
}

func blankSSELine(line []byte) bool {
	return string(line) == "\n" || string(line) == "\r\n"
}

// Join data fields as specified by SSE, then put each rewritten line back
// at its original position, preserving comments, whitespace and line endings.
func (r *sseModelRewriter) rewriteEvent(event []byte) []byte {
	if !bytes.Contains(event, modelKeyNeedle) && !bytes.Contains(event, sseUnicodeEscNeedle) {
		return event
	}
	joined := r.joinedBuf[:0]
	fields := r.fieldsBuf[:0]
	for pos := 0; pos < len(event); {
		line, _, _ := bytes.Cut(event[pos:], sseNewline)
		content := bytes.TrimSuffix(line, sseCarriageReturn)
		if payload, ok := bytes.CutPrefix(content, sseDataPrefix); ok {
			payload = bytes.TrimPrefix(payload, sseSpace)
			end := pos + len(content)
			fields = append(fields, [2]int{end - len(payload), end})
			if len(fields) > 1 {
				joined = append(joined, '\n')
			}
			joined = append(joined, payload...)
		}
		pos += len(line) + 1
	}
	r.joinedBuf = joined
	r.fieldsBuf = fields
	if len(fields) == 0 {
		return event
	}
	r.decBuf = *bytes.NewBuffer(joined)
	if r.dec == nil {
		r.dec = jsontext.NewDecoder(&r.decBuf)
	} else {
		r.dec.Reset(&r.decBuf)
	}
	var changed bool
	r.rewrittenBuf, r.spansBuf, changed = rewriteModelInJSONWithBuffers(
		r.dec, joined, r.quotedPublicID, r.nestedKey, r.spansBuf, r.rewrittenBuf,
	)
	if !changed {
		return event
	}
	rewritten := r.rewrittenBuf
	out := r.outBuf[:0]
	pos := 0
	for _, field := range fields {
		part, rest, _ := bytes.Cut(rewritten, sseNewline)
		out = append(out, event[pos:field[0]]...)
		out = append(out, part...)
		pos = field[1]
		rewritten = rest
	}
	out = append(out, event[pos:]...)
	r.outBuf = out
	return out
}
