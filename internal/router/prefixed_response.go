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

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

const (
	defaultMaxPrefixedJSONBytes     = 4 << 20
	defaultMaxPrefixedSDJSONBytes   = 64 << 20
	defaultMaxPrefixedSSEEventBytes = 2 << 20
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
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// rewriteModelInJSON replaces string values of top-level "model" properties
// (and, when nestedKey != "", direct "model" properties inside that top-level
// object property) with quotedPublicID without re-encoding or disturbing any
// other JSON fields, numbers, or arbitrary text payloads.
func rewriteModelInJSON(data, quotedPublicID []byte, nestedKey string) ([]byte, bool) {
	dec := jsontext.NewDecoder(bytes.NewReader(data))
	var spans [][2]int
	if !modelSpans(dec, nestedKey, &spans) || dec.PeekKind() != 0 || len(bytes.TrimSpace(data[dec.InputOffset():])) != 0 {
		return data, false
	}
	if len(spans) == 0 {
		return data, false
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
		return data, false
	}
	out := make([]byte, 0, len(data)+delta)
	pos := 0
	for _, sp := range spans {
		out = append(out, data[pos:sp[0]]...)
		out = append(out, quotedPublicID...)
		pos = sp[1]
	}
	out = append(out, data[pos:]...)
	return out, true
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
	io.Closer
	src                      *bufio.Reader
	quotedPublicID           []byte
	nestedKey                string
	maxEventBytes            int
	pending                  []byte
	err                      error
	started                  bool
	passthrough, partialLine bool
}

func newSSEModelRewriter(src io.ReadCloser, quoted []byte, nestedKey string, limit int) *sseModelRewriter {
	return &sseModelRewriter{Closer: src, src: bufio.NewReader(src), quotedPublicID: quoted, nestedKey: nestedKey, maxEventBytes: limit}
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
			r.pending = []byte("\ufeff")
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
	var event []byte
	lineStart := 0
	for {
		part, err := r.src.ReadSlice('\n')
		full := err != bufio.ErrBufferFull
		if full {
			r.err = err
		}
		if r.passthrough || len(event)+len(part) > r.maxEventBytes {
			r.pending = append(event, part...)
			r.passthrough = lineStart < len(event) || r.partialLine || !full || !blankSSELine(part)
			r.partialLine = !full
			return
		}
		event = append(event, part...)
		if !full {
			continue
		}
		line := event[lineStart:]
		if lineStart == 0 && !bytes.HasPrefix(line, []byte("data:")) {
			r.pending = event
			return
		}
		if err != nil || blankSSELine(line) {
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
	var joined []byte
	var fields [][2]int
	for pos := 0; pos < len(event); {
		line, _, _ := bytes.Cut(event[pos:], []byte("\n"))
		content := bytes.TrimSuffix(line, []byte("\r"))
		if payload, ok := bytes.CutPrefix(content, []byte("data:")); ok {
			payload = bytes.TrimPrefix(payload, []byte(" "))
			end := pos + len(content)
			fields = append(fields, [2]int{end - len(payload), end})
			if len(fields) > 1 {
				joined = append(joined, '\n')
			}
			joined = append(joined, payload...)
		}
		pos += len(line) + 1
	}
	rewritten, changed := rewriteModelInJSON(joined, r.quotedPublicID, r.nestedKey)
	if !changed {
		return event
	}
	var out []byte
	pos := 0
	for _, field := range fields {
		part, rest, _ := bytes.Cut(rewritten, []byte("\n"))
		out = append(out, event[pos:field[0]]...)
		out = append(out, part...)
		pos = field[1]
		rewritten = rest
	}
	return append(out, event[pos:]...)
}
