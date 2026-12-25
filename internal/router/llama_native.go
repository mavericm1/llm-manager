package router

import (
	"bytes"
	"encoding/json"
	"mime"
	"net/http"
	"net/url"
	"strconv"
)

// Placement and final admission must agree on whether a cold start is allowed.
func llamaAutoload(rawQuery string) (bool, error) {
	query, err := url.ParseQuery(rawQuery)
	if err != nil || len(query) > 1 {
		return false, errInvalidFields
	}
	autoload := true
	if len(query) != 0 {
		if len(query["autoload"]) != 1 {
			return false, errInvalidFields
		}
		switch query.Get("autoload") {
		case "false", "0":
			autoload = false
		case "true", "1":
		default:
			return false, errInvalidFields
		}
	}
	return autoload, nil
}

// validateLlamaCompletion admits one text completion or FIM request. The
// router owns the autoload decision.
func validateLlamaCompletion(r *http.Request, body []byte, infill bool) (bool, error) {
	mediaType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mediaType != "application/json" || len(r.Header.Values("Content-Type")) != 1 || len(r.Header.Values("Content-Encoding")) != 0 {
		return false, errInvalidFields
	}
	autoload, err := llamaAutoload(r.URL.RawQuery)
	if err != nil {
		return false, err
	}
	fields, err := requestFields(body)
	if err != nil || fields["model"] == nil {
		return false, errInvalidFields
	}
	if infill {
		if fields["input_prefix"] == nil || fields["input_suffix"] == nil {
			return false, errInvalidFields
		}
	} else if fields["prompt"] == nil {
		return false, errInvalidFields
	}
	for name, value := range fields {
		if !llamaCompletionField(name, value, infill) {
			return false, errInvalidFields
		}
	}
	return autoload, nil
}

// requestFields already validated JSON syntax. Reject non-text inputs,
// multiple generations, slot controls and unreviewed extension fields.
func llamaCompletionField(name string, value json.RawMessage, infill bool) bool {
	switch name {
	case "model", "prompt":
		return value[0] == '"'
	case "input_prefix", "input_suffix":
		return infill && value[0] == '"'
	case "stream", "cache_prompt", "ignore_eos":
		return string(value) == "true" || string(value) == "false"
	case "seed":
		_, err := strconv.ParseUint(string(value), 10, 32)
		return err == nil || string(value) == "-1"
	case "n_predict", "top_k":
		n, err := strconv.ParseInt(string(value), 10, 32)
		return err == nil && n >= -1
	case "temperature", "top_p", "min_p", "repeat_penalty":
		n, err := strconv.ParseFloat(string(value), 32)
		return err == nil && n >= 0 && (name != "top_p" && name != "min_p" || n <= 1)
	case "stop":
		return validLlamaList(value, func(item json.RawMessage) bool { return item[0] == '"' })
	case "input_extra":
		return infill && validLlamaList(value, validInfillChunk)
	}
	return false
}

// Inspect one item at a time, keeping allocations independent of list length.
func validLlamaList(value json.RawMessage, valid func(json.RawMessage) bool) bool {
	d := json.NewDecoder(bytes.NewReader(value))
	if tok, err := d.Token(); err != nil || tok != json.Delim('[') {
		return false
	}
	var item json.RawMessage
	for d.More() {
		if err := d.Decode(&item); err != nil || !valid(item) {
			return false
		}
	}
	return true
}

// Native FIM tokenizes filename as prompt text. Neither the router nor
// the backend opens it.
func validInfillChunk(item json.RawMessage) bool {
	chunk, err := requestFields(item)
	if err != nil || chunk["text"] == nil {
		return false
	}
	for key, v := range chunk {
		if (key != "text" && key != "filename") || v[0] != '"' {
			return false
		}
	}
	return true
}
