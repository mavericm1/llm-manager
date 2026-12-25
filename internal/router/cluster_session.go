package router

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"encoding/json/jsontext"
	"hash"
	"slices"
	"strings"
)

func explicitHint(model, id string) affinityHint {
	return affinityHint{key: sha256.Sum256([]byte(affinitySalt + "id\x00" + model + "\x00" + id))}
}

// A bytes.Buffer lets jsontext parse directly from the budgeted request.
// Track only selected names, so even large nested tool schemas and media
// don't need another copy or an unbounded duplicate-name index.
func hintDecoder(raw []byte) *jsontext.Decoder {
	return jsontext.NewDecoder(bytes.NewBuffer(raw), jsontext.AllowDuplicateNames(true))
}

func hintFields(raw []byte, names ...string) map[string]jsontext.Value {
	d := hintDecoder(raw)
	if tok, err := d.ReadToken(); err != nil || tok.Kind() != '{' {
		return nil
	}
	fields := make(map[string]jsontext.Value, len(names))
	for d.PeekKind() != '}' {
		key, err := d.ReadValue()
		if err != nil {
			return nil
		}
		name := hintString(key)
		value, err := d.ReadValue()
		if err != nil {
			return nil
		}
		if slices.Contains(names, name) {
			if fields[name] != nil {
				return nil
			}
			end := int(d.InputOffset())
			fields[name] = raw[end-len(value) : end]
		}
	}
	return fields
}

func hintString(raw jsontext.Value) string {
	var s string
	if raw.Kind() != '"' || len(raw) > 16<<10 || json.Unmarshal(raw, &s) != nil {
		return ""
	}
	return s
}

func bodySessionHint(model string, body []byte) affinityHint {
	f := hintFields(body, "session_id", "conversation_id", "conversation", "prompt_cache_key", "metadata", "messages", "input", "system", "instructions")
	conversation := f["conversation"]
	if conversation.Kind() == '{' {
		conversation = hintFields(conversation, "id")["id"]
	}
	metadata := hintFields(f["metadata"], "session_id", "conversation_id")
	for _, raw := range []jsontext.Value{f["session_id"], f["conversation_id"], conversation, f["prompt_cache_key"], metadata["session_id"], metadata["conversation_id"]} {
		if id := strings.TrimSpace(hintString(raw)); id != "" {
			return explicitHint(model, id)
		}
	}

	h := sha256.New()
	h.Write([]byte(affinitySalt + "chat\x00" + model + "\x00"))
	for _, system := range []jsontext.Value{f["system"], f["instructions"]} {
		if system != nil && system.Kind() != 'n' && !hashSystemText(h, system) {
			return affinityHint{}
		}
	}
	history := f["messages"]
	if history == nil {
		history = f["input"]
	}
	if history.Kind() == '"' {
		return openingHint(h, history, true)
	}
	if history.Kind() != '[' {
		return affinityHint{}
	}
	d := hintDecoder(history)
	_, _ = d.ReadToken() // The complete array was validated by hintFields.
	for d.PeekKind() == '{' {
		raw, err := d.ReadValue()
		if err != nil {
			break
		}
		msg := hintFields(raw, "role", "content")
		switch hintString(msg["role"]) {
		case "system", "developer":
			if !hashSystemText(h, msg["content"]) {
				return affinityHint{}
			}
		case "user":
			return openingHint(h, msg["content"], d.PeekKind() == ']')
		default:
			return affinityHint{}
		}
	}
	return affinityHint{}
}

func openingHint(h hash.Hash, content jsontext.Value, opening bool) affinityHint {
	h.Write([]byte{1}) // Separate the user turn from any system text.
	if !hashText(h, content) {
		return affinityHint{}
	}
	// Learn on an opening, but don't steer independent identical openings.
	return affinityHint{key: affinityKey(h.Sum(nil)), opening: opening}
}

// Clients may encode absent instructions as an empty string or block list.
// Only system text is optional. An empty user turn cannot identify a session.
func hashSystemText(h hash.Hash, content jsontext.Value) bool {
	if content.Kind() == '"' && len(content) == 2 {
		return true
	}
	if content.Kind() == '[' && len(bytes.TrimSpace(content[1:len(content)-1])) == 0 {
		return true
	}
	return hashText(h, content)
}

// Hash fixed-size digests to preserve block boundaries. For exceptionally
// long strings hash the encoded bytes directly instead of unescaping a copy.
func hashText(h hash.Hash, content jsontext.Value) bool {
	add := func(raw jsontext.Value) bool {
		if raw.Kind() != '"' {
			return false
		}
		if len(raw) <= 16<<10 {
			text := hintString(raw)
			if strings.TrimSpace(text) == "" {
				return false
			}
			raw = []byte(text)
		}
		sum := sha256.Sum256(raw)
		h.Write(sum[:])
		return true
	}
	if content.Kind() != '[' {
		return add(content)
	}
	d := hintDecoder(content)
	_, _ = d.ReadToken()
	found := false
	for d.PeekKind() == '{' {
		raw, err := d.ReadValue()
		if err != nil {
			return false
		}
		block := hintFields(raw, "type", "text")
		kind := hintString(block["type"])
		if (kind != "text" && kind != "input_text") || !add(block["text"]) {
			return false
		}
		found = true
	}
	return found && d.PeekKind() == ']'
}
