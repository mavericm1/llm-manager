package router

import (
	"bytes"
	"encoding/json"
	"errors"
	"unicode/utf8"
)

var errInvalidFields = errors.New("invalid or unsupported request fields")

// requestFields preserves exact names and rejects duplicate keys before a
// backend with different JSON decoding rules can reinterpret the request.
func requestFields(body []byte) (map[string]json.RawMessage, error) {
	if !utf8.Valid(body) || !json.Valid(body) {
		return nil, errInvalidFields
	}
	d := json.NewDecoder(bytes.NewReader(body))
	if t, err := d.Token(); err != nil || t != json.Delim('{') {
		return nil, errInvalidFields
	}
	fields := make(map[string]json.RawMessage)
	for d.More() {
		key, err := d.Token()
		name, ok := key.(string)
		if err != nil || !ok || fields[name] != nil || len(fields) >= 64 {
			return nil, errInvalidFields
		}
		var value json.RawMessage
		if err := d.Decode(&value); err != nil {
			return nil, errInvalidFields
		}
		fields[name] = value
	}
	return fields, nil
}
