package router

import (
	"bytes"
	"errors"
	"io"
)

// Observe only explicit failures. Different backends have different success
// markers, and a proxy must never synthesize, delay or replay stream bytes.
const maxOutcomeEvent = 16 << 10

var (
	sseUTF8BOM          = []byte("\ufeff")
	sseDataPrefix       = []byte("data:")
	sseEventPrefix      = []byte("event:")
	sseColon            = []byte(":")
	sseSpace            = []byte(" ")
	sseErrorNeedle      = []byte("error")
	sseRespFailedNeedle = []byte("response.failed")
	sseUnicodeEscNeedle = []byte(`\u`)
)

type streamOutcome struct {
	line, data                  []byte
	afterCR, skipLine, skipData bool
	seenLine                    bool
	hasData, errorEvent, failed bool
}

// observe sees only bytes already written. Bound both the partial line and
// the joined data fields, even for a backend that never sends a delimiter.
func (s *streamOutcome) observe(p []byte) {
	for len(p) > 0 && !s.failed {
		if s.afterCR {
			s.afterCR = false
			if p[0] == '\n' {
				p = p[1:]
				continue
			}
		}
		nl := bytes.IndexByte(p, '\n')
		seg := p
		if nl >= 0 {
			seg = p[:nl]
		}
		cr := bytes.IndexByte(seg, '\r')
		idx := nl
		if cr >= 0 {
			idx = cr
		}
		if idx < 0 {
			s.appendLineChunk(p)
			return
		}
		if idx > 0 {
			s.appendLineChunk(p[:idx])
		}
		s.afterCR = p[idx] == '\r'
		p = p[idx+1:]
		s.finishLine()
	}
}

func (s *streamOutcome) appendLineChunk(chunk []byte) {
	if s.skipLine {
		return
	}
	avail := maxOutcomeEvent - len(s.line)
	if len(chunk) <= avail {
		s.line = append(s.line, chunk...)
		return
	}
	if avail > 0 {
		s.line = append(s.line, chunk[:avail]...)
	}
	s.skipLine = true
}

func (s *streamOutcome) finishLine() {
	// SSE strips exactly one UTF-8 BOM at the start of the stream.
	// Inspect the assembled line so split writes work too. Prefix
	// trimming only changes this observer's view of the bytes.
	if !s.seenLine {
		s.seenLine = true
		s.line = bytes.TrimPrefix(s.line, sseUTF8BOM)
	}
	if s.skipLine {
		if bytes.HasPrefix(s.line, sseDataPrefix) {
			s.hasData = true
			s.skipData = true
		} else if bytes.HasPrefix(s.line, sseEventPrefix) {
			s.errorEvent = false
		}
		s.skipLine = false
	} else {
		s.consumeLine()
	}
	s.line = s.line[:0]
}

func (s *streamOutcome) consumeLine() {
	if len(s.line) == 0 {
		if s.hasData && (s.errorEvent || (!s.skipData && streamErrorPayload(s.data))) {
			s.failed = true
		}
		s.data = s.data[:0]
		s.hasData = false
		s.skipData = false
		s.errorEvent = false
		return
	}
	name, value, _ := bytes.Cut(s.line, sseColon)
	value = bytes.TrimPrefix(value, sseSpace)
	switch string(name) {
	case "event":
		s.errorEvent = string(value) == "error" || string(value) == "response.failed"
	case "data":
		s.hasData = true
		if len(s.data)+len(value)+1 > maxOutcomeEvent {
			s.skipData = true
		}
		if !s.skipData {
			s.data = append(s.data, value...)
			s.data = append(s.data, '\n')
		}
	}
}

func streamErrorPayload(data []byte) bool {
	// Most token deltas need no JSON decoding. Inspect only top-level
	// protocol fields so generated text mentioning errors is harmless.
	if !bytes.Contains(data, sseErrorNeedle) && !bytes.Contains(data, sseRespFailedNeedle) && !bytes.Contains(data, sseUnicodeEscNeedle) {
		return false
	}
	p := acquireJSONDecoder(data)
	defer releaseJSONDecoder(p)
	dec := p.dec

	if dec.PeekKind() != '{' {
		return false
	}
	if _, err := dec.ReadToken(); err != nil {
		return false
	}
	hasError := false
	hasErrorType := false
	for dec.PeekKind() != '}' {
		keyTok, err := dec.ReadToken()
		if err != nil {
			return false
		}
		switch keyTok.String() {
		case "error":
			kind := dec.PeekKind()
			if err := dec.SkipValue(); err != nil {
				return false
			}
			hasError = kind != 'n'
		case "type":
			if dec.PeekKind() == '"' {
				valTok, err := dec.ReadToken()
				if err != nil {
					return false
				}
				v := valTok.String()
				hasErrorType = v == "error" || v == "response.failed"
			} else {
				if err := dec.SkipValue(); err != nil {
					return false
				}
				hasErrorType = false
			}
		default:
			if err := dec.SkipValue(); err != nil {
				return false
			}
		}
	}
	if _, err := dec.ReadToken(); err != nil {
		return false
	}
	if _, err := dec.ReadToken(); !errors.Is(err, io.EOF) {
		return false
	}
	return hasError || hasErrorType
}
