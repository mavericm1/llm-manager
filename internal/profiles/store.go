package profiles

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"time"

	"github.com/BurntSushi/toml"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
)

// FileName is the profiles.toml file name. It lives in the config home
// beside config.toml and aliases.toml (ARCHITECTURE.md §3: configuration
// files, not state) — never under the state directory, and never a sixth
// JSON state document.
const FileName = "profiles.toml"

// FileSchema is the schema version stamped into every profiles.toml.
// Unknown versions fail loudly, exactly like the JSON state stores.
const FileSchema = 1

// DefaultPath returns the canonical profiles.toml path for a config home.
func DefaultPath(configHome string) string {
	return filepath.Join(configHome, FileName)
}

// ErrNotFound marks a profile name that does not exist in the document.
var ErrNotFound = errors.New("profiles: profile not found")

// namePattern is the closed set of valid profile names: they key a TOML
// table and appear on CLI command lines, so they must be shell- and
// TOML-safe: start alphanumeric, then alphanumeric, dot, underscore,
// hyphen. No path separators, no spaces, no control characters.
var namePattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// ValidateName checks a profile name against namePattern.
func ValidateName(name string) error {
	if !namePattern.MatchString(name) {
		return fmt.Errorf("profiles: invalid profile name %q: must start with a letter or digit and contain only letters, digits, dot, underscore or hyphen", name)
	}
	return nil
}

// tomlOptions mirrors adapters.RuntimeOptions with explicit TOML tags
// (the frozen contract type carries JSON tags only). Pointer fields keep
// the tri-state semantics through omitempty: BurntSushi/toml omits nil
// pointers and writes non-nil pointers even at their zero value, so
// GPULayers nil-vs-0-vs--1 and FlashAttention nil-vs-false-vs-true
// round-trip exactly.
type tomlOptions struct {
	ContextSize    int      `toml:"context_size,omitempty"`
	Threads        int      `toml:"threads,omitempty"`
	GPULayers      *int     `toml:"gpu_layers,omitempty"`
	ParallelSlots  int      `toml:"parallel_slots,omitempty"`
	BatchSize      int      `toml:"batch_size,omitempty"`
	FlashAttention *bool    `toml:"flash_attention,omitempty"`
	KVCacheTypeK   string   `toml:"kv_cache_type_k,omitempty"`
	KVCacheTypeV   string   `toml:"kv_cache_type_v,omitempty"`
	Embeddings     bool     `toml:"embeddings,omitempty"`
	Vision         bool     `toml:"vision,omitempty"`
	ExtraArgs      []string `toml:"extra_args,omitempty"`
}

// tomlProfile is one persisted profile record.
type tomlProfile struct {
	Description string      `toml:"description,omitempty"`
	Options     tomlOptions `toml:"options"`
	UpdatedAt   string      `toml:"updated_at,omitempty"`
}

// tomlDocument is the on-disk profiles.toml shape.
type tomlDocument struct {
	Schema   int                    `toml:"schema"`
	Profiles map[string]tomlProfile `toml:"profiles"`
}

// LoadProfiles reads and validates profiles.toml at path. A missing file
// yields the clean initialized empty document (NOT written to disk —
// same discipline as the JSON state stores). Every entry is validated:
// the name pattern, key/name agreement, and option normalization
// (unknown KV types or out-of-range values fail the whole load loudly,
// so a corrupted file is never silently half-applied).
func LoadProfiles(path string) (map[string]Profile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return map[string]Profile{}, nil
		}
		return nil, fmt.Errorf("profiles: read %s: %w", path, err)
	}
	var doc tomlDocument
	if _, err := toml.Decode(string(data), &doc); err != nil {
		return nil, fmt.Errorf("profiles: parse %s: %w", path, err)
	}
	if doc.Schema != FileSchema {
		return nil, fmt.Errorf("profiles: unsupported schema %d in %s (want %d)", doc.Schema, path, FileSchema)
	}
	out := make(map[string]Profile, len(doc.Profiles))
	for name, tp := range doc.Profiles {
		if err := ValidateName(name); err != nil {
			return nil, fmt.Errorf("profiles: %s: %w", path, err)
		}
		opts, err := NormalizeOptions(fromTOMLOptions(tp.Options))
		if err != nil {
			return nil, fmt.Errorf("profiles: %s: profile %q: %w", path, name, err)
		}
		out[name] = Profile{
			Name:        name,
			Description: tp.Description,
			Options:     opts,
			UpdatedAt:   tp.UpdatedAt,
		}
	}
	return out, nil
}

// SaveProfiles atomically writes profiles to path: marshal deterministic
// TOML, sibling temp file, fsync the temp file, rename over the target,
// fsync the parent directory (the same durability discipline as the JSON
// state stores; profiles.toml is configuration, so no flock is taken).
func SaveProfiles(path string, profiles map[string]Profile) error {
	doc := tomlDocument{
		Schema:   FileSchema,
		Profiles: make(map[string]tomlProfile, len(profiles)),
	}
	for name, p := range profiles {
		doc.Profiles[name] = tomlProfile{
			Description: p.Description,
			Options:     toTOMLOptions(p.Options),
			UpdatedAt:   p.UpdatedAt,
		}
	}
	data, err := toml.Marshal(doc)
	if err != nil {
		return fmt.Errorf("profiles: marshal %s: %w", path, err)
	}
	return writeFileAtomic(path, data)
}

// Get returns the named profile or ErrNotFound.
func Get(profiles map[string]Profile, name string) (Profile, error) {
	p, ok := profiles[name]
	if !ok {
		return Profile{}, fmt.Errorf("%w: %q", ErrNotFound, name)
	}
	return p, nil
}

// Set validates and stores p under p.Name with REPLACE semantics (a set
// replaces the whole profile; flags not passed reset to defaults — the
// CLI builds the replacement Profile from the flag set). Options are
// normalized (KV types trimmed/lowercased, ranges checked) and the
// UpdatedAt timestamp is stamped. The map is mutated in place.
func Set(profiles map[string]Profile, p Profile) error {
	if err := ValidateName(p.Name); err != nil {
		return err
	}
	opts, err := NormalizeOptions(p.Options)
	if err != nil {
		return fmt.Errorf("profiles: profile %q: %w", p.Name, err)
	}
	p.Options = opts
	p.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	profiles[p.Name] = p
	return nil
}

// Delete removes the named profile from the map (mutated in place) or
// returns ErrNotFound.
func Delete(profiles map[string]Profile, name string) error {
	if _, ok := profiles[name]; !ok {
		return fmt.Errorf("%w: %q", ErrNotFound, name)
	}
	delete(profiles, name)
	return nil
}

// List returns all profiles sorted by name (deterministic CLI output).
func List(profiles map[string]Profile) []Profile {
	out := make([]Profile, 0, len(profiles))
	for _, p := range profiles {
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// toTOMLOptions converts contract options into the TOML mirror.
func toTOMLOptions(opts adapters.RuntimeOptions) tomlOptions {
	out := tomlOptions{
		ContextSize:    opts.ContextSize,
		Threads:        opts.Threads,
		GPULayers:      opts.GPULayers,
		ParallelSlots:  opts.ParallelSlots,
		BatchSize:      opts.BatchSize,
		FlashAttention: opts.FlashAttention,
		KVCacheTypeK:   opts.KVCacheTypeK,
		KVCacheTypeV:   opts.KVCacheTypeV,
		Embeddings:     opts.Embeddings,
		Vision:         opts.Vision,
	}
	if opts.ExtraArgs != nil {
		out.ExtraArgs = make([]string, len(opts.ExtraArgs))
		copy(out.ExtraArgs, opts.ExtraArgs)
	}
	return out
}

// fromTOMLOptions converts the TOML mirror back into contract options.
// The returned options never alias the TOML slice.
func fromTOMLOptions(t tomlOptions) adapters.RuntimeOptions {
	out := adapters.RuntimeOptions{
		ContextSize:    t.ContextSize,
		Threads:        t.Threads,
		GPULayers:      t.GPULayers,
		ParallelSlots:  t.ParallelSlots,
		BatchSize:      t.BatchSize,
		FlashAttention: t.FlashAttention,
		KVCacheTypeK:   t.KVCacheTypeK,
		KVCacheTypeV:   t.KVCacheTypeV,
		Embeddings:     t.Embeddings,
		Vision:         t.Vision,
	}
	if t.ExtraArgs != nil {
		out.ExtraArgs = make([]string, len(t.ExtraArgs))
		copy(out.ExtraArgs, t.ExtraArgs)
	}
	return out
}

// writeFileAtomic writes data to path atomically: sibling temp file in
// the same directory, fsync the temp file, rename over the target, fsync
// the parent directory so the rename is durable. The temp file is removed
// on any error, so no stray .tmp files survive (same discipline as
// store.WriteJSONAtomic, for TOML bytes instead of JSON).
func writeFileAtomic(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("profiles: create dir %s: %w", dir, err)
	}
	tmp := fmt.Sprintf("%s.tmp.%d.%s", filepath.Base(path), os.Getpid(), randToken())
	tmpPath := filepath.Join(dir, tmp)
	f, err := os.OpenFile(tmpPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return fmt.Errorf("profiles: create temp file: %w", err)
	}
	err = func() error {
		if _, err := f.Write(data); err != nil {
			return fmt.Errorf("profiles: write temp file: %w", err)
		}
		if err := f.Sync(); err != nil {
			return fmt.Errorf("profiles: fsync temp file: %w", err)
		}
		return f.Close()
	}()
	if err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("profiles: rename %s -> %s: %w", tmp, path, err)
	}
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("profiles: open dir %s for fsync: %w", dir, err)
	}
	if err := d.Sync(); err != nil {
		_ = d.Close()
		return fmt.Errorf("profiles: fsync dir %s: %w", dir, err)
	}
	if err := d.Close(); err != nil {
		return fmt.Errorf("profiles: close dir %s: %w", dir, err)
	}
	return nil
}

func randToken() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		// crypto/rand never fails on Linux; fall back to a timestamp so
		// uniqueness still holds in practice.
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}