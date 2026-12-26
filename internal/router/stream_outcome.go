package router

import (
	"bytes"
	"encoding/json"
)

// Observe only explicit failures. Different backends have different success
// markers, and a proxy must never synthesize, delay or replay stream bytes.
const maxOutcomeEvent = 16 << 10

type streamOutcome struct {
	line, data                  []byte
	afterCR, skipLine, skipData bool
	seenLine                    bool
	hasData, errorEvent, failed bool
}

// observe sees only bytes already written. Bound both the partial line and
// the joined data fields, even for a backend that never sends a delimiter.
func (s *streamOutcome) observe(p []byte) {
	for _, b := range p {
		if s.failed {
			return
		}
		crlf := s.afterCR && b == '\n'
		s.afterCR = b == '\r'
		if crlf {
			continue
		}
		if b != '\n' && b != '\r' {
			if len(s.line) < maxOutcomeEvent {
				s.line = append(s.line, b)
			} else {
				s.skipLine = true
			}
			continue
		}
		// SSE strips exactly one UTF-8 BOM at the start of the stream.
		// Inspect the assembled line so split writes work too. Prefix
		// trimming only changes this observer's view of the bytes.
		if !s.seenLine {
			s.seenLine = true
			s.line = bytes.TrimPrefix(s.line, []byte("\ufeff"))
		}
		if s.skipLine {
			if bytes.HasPrefix(s.line, []byte("data:")) {
				s.hasData = true
				s.skipData = true
			} else if bytes.HasPrefix(s.line, []byte("event:")) {
				s.errorEvent = false
			}
			s.skipLine = false
		} else {
			s.consumeLine()
		}
		s.line = s.line[:0]
	}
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
	name, value, _ := bytes.Cut(s.line, []byte(":"))
	value = bytes.TrimPrefix(value, []byte(" "))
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
	if !bytes.Contains(data, []byte("error")) && !bytes.Contains(data, []byte("response.failed")) && !bytes.Contains(data, []byte(`\u`)) {
		return false
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(data, &obj) != nil {
		return false
	}
	if e := obj["error"]; len(e) > 0 && !bytes.Equal(e, []byte("null")) {
		return true
	}
	var kind string
	return json.Unmarshal(obj["type"], &kind) == nil && (kind == "error" || kind == "response.failed")
}
