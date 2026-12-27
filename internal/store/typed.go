package store

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"

	"github.com/mavericm1/llm-manager/internal/config"
)

var (
	schemaKeyLit     = []byte(`"schema"`)
	schemaUnicodeEsc = []byte(`\u`)
	schemaLongSUTF8  = []byte("\xc5\xbf") // U+017F ('ſ'), only non-ASCII rune equal-folding to "schema"
)

// hasUniqueLeadingSchemaOne reports whether data begins with a JSON object
// whose first key is literally "schema" with integer value 1, followed by
// ',' or '}', and whose remainder cannot contain any other key that
// encoding/json would match to `json:"schema"` (exact, case-insensitive ASCII,
// Unicode long-s U+017F, or \uXXXX-escaped). It does NOT validate the rest of
// the JSON document; callers either run json.Valid or full json.Decoder.Decode.
func hasUniqueLeadingSchemaOne(data []byte) bool {
	i, n := 0, len(data)
	skipWS := func() {
		for i < n {
			switch data[i] {
			case ' ', '\t', '\r', '\n':
				i++
			default:
				return
			}
		}
	}
	skipWS()
	if i >= n || data[i] != '{' {
		return false
	}
	i++
	skipWS()
	if i+len(schemaKeyLit) > n || !bytes.Equal(data[i:i+len(schemaKeyLit)], schemaKeyLit) {
		return false
	}
	i += len(schemaKeyLit)
	skipWS()
	if i >= n || data[i] != ':' {
		return false
	}
	i++
	skipWS()
	if i >= n || data[i] != '1' {
		return false
	}
	i++
	skipWS()
	if i >= n || (data[i] != ',' && data[i] != '}') {
		return false
	}
	return !containsPossibleSchemaKey(data[i:])
}

func containsPossibleSchemaKey(rest []byte) bool {
	if bytes.Contains(rest, schemaUnicodeEsc) || bytes.Contains(rest, schemaLongSUTF8) {
		return true
	}
	for i := 0; i+6 <= len(rest); i++ {
		if (rest[i]|0x20) == 's' &&
			(rest[i+1]|0x20) == 'c' &&
			(rest[i+2]|0x20) == 'h' &&
			(rest[i+3]|0x20) == 'e' &&
			(rest[i+4]|0x20) == 'm' &&
			(rest[i+5]|0x20) == 'a' {
			return true
		}
	}
	return false
}

// Store is the typed, deadlock-free wrapper around one schema-versioned
// JSON document.
//
// Read returns the document under a shared flock; a missing file yields
// the clean initialized schema-1 default (not written to disk). Update
// runs a short read-modify-write transaction under an exclusive flock;
// fn must not perform network I/O or otherwise block, because the lock is
// held for its duration (ARCHITECTURE.md §3: never hold file locks across
// network I/O, downloads or engine startup).
type Store[T any] struct {
	id         StoreID
	path       string
	locksDir   string
	newDefault func() T
}

// Document is implemented by every store document type. Validate is run
// after every read and before every write.
type Document interface {
	// StoreID returns the canonical store this document belongs to.
	StoreID() StoreID
	// Validate checks document invariants beyond JSON typing.
	Validate() error
}

// NewStore builds a store for document type T over the XDG state layout.
// The document's file name and lock name are fixed by its StoreID.
func NewStore[T any](paths config.Paths, id StoreID, newDefault func() T) *Store[T] {
	return &Store[T]{
		id:         id,
		path:       jsonPathFor(paths, id),
		locksDir:   paths.LocksDir(),
		newDefault: newDefault,
	}
}

// jsonPathFor maps a StoreID to its exact state file path (config.Paths
// owns the path contract; the store package only consumes it).
func jsonPathFor(paths config.Paths, id StoreID) string {
	switch id {
	case StoreKnownRecipes:
		return paths.KnownRecipesPath()
	case StoreDownloadableModels:
		return paths.DownloadableModelsPath()
	case StoreModelInventory:
		return paths.ModelInventoryPath()
	case StoreEngineList:
		return paths.EngineListPath()
	case StoreEngineInventory:
		return paths.EngineInventoryPath()
	default:
		return ""
	}
}

// ID returns the store's canonical store ID.
func (s *Store[T]) ID() StoreID { return s.id }

// Path returns the JSON document path.
func (s *Store[T]) Path() string { return s.path }

// Read returns the document under a shared flock. If the file does not
// exist yet, the clean initialized schema-1 default is returned. Unknown
// schema versions and corrupt JSON fail loudly.
func (s *Store[T]) Read(ctx context.Context) (*T, error) {
	ml, err := LockShared(ctx, s.locksDir, s.id)
	if err != nil {
		return nil, err
	}
	defer ml.Unlock()
	return s.readLocked()
}

// Update runs a read-modify-write transaction under an exclusive flock:
// the document is read (or defaulted), mutated by fn, validated, and
// published atomically. fn must be pure with respect to I/O.
func (s *Store[T]) Update(ctx context.Context, fn func(*T) error) error {
	ml, err := LockMany(ctx, s.locksDir, s.id)
	if err != nil {
		return err
	}
	defer ml.Unlock()
	return s.updateLocked(fn)
}

// updateLocked requires the caller to hold this store's exclusive lock.
func (s *Store[T]) updateLocked(fn func(*T) error) error {
	doc, err := s.readLocked()
	if err != nil {
		return err
	}
	if err := fn(doc); err != nil {
		return fmt.Errorf("store: update %s: %w", s.id, err)
	}
	if err := validateIfDocument(doc); err != nil {
		return fmt.Errorf("store: update %s: %w", s.id, err)
	}
	return WriteJSONAtomic(s.path, doc)
}

// readLocked reads and decodes the document; the caller must hold at least
// a shared lock.
func (s *Store[T]) readLocked() (*T, error) {
	data, err := os.ReadFile(s.path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			d := s.newDefault()
			return &d, nil
		}
		return nil, fmt.Errorf("store: read %s: %w", s.path, err)
	}
	// Canonical store files always start with `"schema": 1` and have no
	// duplicate `"schema"` key; skip the pre-pass full JSON unmarshal and
	// let json.Decoder validate the entire document in a single pass.
	fastSchema := hasUniqueLeadingSchemaOne(data)
	if !fastSchema {
		if err := CheckSchemaBytes(data); err != nil {
			return nil, fmt.Errorf("store: %s: %w", s.id, err)
		}
	}
	var doc T
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&doc); err != nil {
		if fastSchema {
			if serr := CheckSchemaBytes(data); serr != nil {
				return nil, fmt.Errorf("store: %s: %w", s.id, serr)
			}
		}
		return nil, fmt.Errorf("%w: %s: %v", ErrCorruptStore, s.id, err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: %s: trailing data after JSON document", ErrCorruptStore, s.id)
	}
	if err := validateIfDocument(&doc); err != nil {
		return nil, fmt.Errorf("store: %s: %w", s.id, err)
	}
	return &doc, nil
}

// validateIfDocument runs Validate when T implements Document.
func validateIfDocument(doc any) error {
	if d, ok := doc.(Document); ok {
		return d.Validate()
	}
	return nil
}

// CheckSchemaBytes verifies that the raw document carries exactly
// "schema": 1. Booleans, floats (1.0), strings ("1") and unknown integer
// versions are all rejected loudly with ErrUnsupportedSchema; a non-object
// document is corrupt.
func CheckSchemaBytes(data []byte) error {
	if hasUniqueLeadingSchemaOne(data) && json.Valid(data) {
		return nil
	}
	var probe struct {
		Schema json.RawMessage `json:"schema"`
	}
	if err := json.Unmarshal(data, &probe); err != nil {
		var typeErr *json.UnmarshalTypeError
		if errors.As(err, &typeErr) {
			return fmt.Errorf("%w: \"schema\" must be the integer 1: %v", ErrUnsupportedSchema, err)
		}
		return fmt.Errorf("%w: invalid JSON: %v", ErrCorruptStore, err)
	}
	if len(probe.Schema) == 0 {
		return fmt.Errorf("%w: missing \"schema\" field", ErrUnsupportedSchema)
	}
	// Only the literal integer 1 is accepted: no strings, no floats, no
	// booleans, no unknown versions.
	if string(bytes.TrimSpace(probe.Schema)) != "1" {
		return fmt.Errorf("%w: document schema is %s, want 1", ErrUnsupportedSchema, string(probe.Schema))
	}
	return nil
}
