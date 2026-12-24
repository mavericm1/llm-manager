package store

import (
	"encoding/json"
	"fmt"

	"github.com/mavericm1/llm-manager/internal/config"
)

// MarshalCanonical encodes v as canonical store JSON: 2-space indentation,
// UTF-8, and exactly one trailing newline. Map keys are sorted by
// encoding/json, so the encoding is deterministic for identical content.
func MarshalCanonical(v any) ([]byte, error) {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("store: marshal document: %w", err)
	}
	return append(data, '\n'), nil
}

// WriteJSONAtomic atomically writes v as canonical JSON to path.
func WriteJSONAtomic(path string, v any) error {
	data, err := MarshalCanonical(v)
	if err != nil {
		return err
	}
	return config.WriteFileAtomic("store", path, data)
}
