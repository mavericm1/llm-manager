package profiles

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
)

// TestLoadMissingFile verifies a missing profiles.toml yields the clean
// empty document and is NOT written to disk.
func TestLoadMissingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "profiles.toml")
	doc, err := LoadProfiles(path)
	if err != nil {
		t.Fatalf("LoadProfiles: %v", err)
	}
	if len(doc) != 0 {
		t.Fatalf("expected empty document, got %v", doc)
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("load created the file: %v", err)
	}
}

// TestSaveLoadRoundTrip verifies the full persistence round-trip, including
// tri-state pointers, KV types and extra args.
func TestSaveLoadRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "profiles.toml")
	doc := map[string]Profile{
		"fast": {
			Name:        "fast",
			Description: "low-latency profile",
			Options: adapters.RuntimeOptions{
				ContextSize:    4096,
				GPULayers:      intPtr(-1),
				FlashAttention: boolPtr(true),
				KVCacheTypeK:   "q8_0",
				ExtraArgs:      []string{"--mlock"},
			},
			UpdatedAt: "2026-01-02T03:04:05Z",
		},
		"cpu-only": {
			Name:    "cpu-only",
			Options: adapters.RuntimeOptions{GPULayers: intPtr(0), FlashAttention: boolPtr(false)},
		},
		"plain": {Name: "plain"},
	}
	if err := SaveProfiles(path, doc); err != nil {
		t.Fatalf("SaveProfiles: %v", err)
	}

	// No stray temp files survive the atomic write.
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatalf("readdir: %v", err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp.") {
			t.Fatalf("stray temp file %q left behind", e.Name())
		}
	}

	back, err := LoadProfiles(path)
	if err != nil {
		t.Fatalf("LoadProfiles: %v", err)
	}
	if len(back) != 3 {
		t.Fatalf("loaded %d profiles, want 3", len(back))
	}
	fast := back["fast"]
	if fast.Description != "low-latency profile" || fast.UpdatedAt != "2026-01-02T03:04:05Z" {
		t.Errorf("fast metadata lost: %+v", fast)
	}
	if fast.Options.ContextSize != 4096 || fast.Options.KVCacheTypeK != "q8_0" {
		t.Errorf("fast options lost: %+v", fast.Options)
	}
	if fast.Options.GPULayers == nil || *fast.Options.GPULayers != -1 {
		t.Errorf("fast gpu_layers = %v, want -1", fast.Options.GPULayers)
	}
	if fast.Options.FlashAttention == nil || !*fast.Options.FlashAttention {
		t.Errorf("fast flash_attention = %v, want true", fast.Options.FlashAttention)
	}
	if len(fast.Options.ExtraArgs) != 1 || fast.Options.ExtraArgs[0] != "--mlock" {
		t.Errorf("fast extra_args = %v", fast.Options.ExtraArgs)
	}
	cpu := back["cpu-only"]
	if cpu.Options.GPULayers == nil || *cpu.Options.GPULayers != 0 {
		t.Errorf("cpu-only gpu_layers = %v, want explicit 0", cpu.Options.GPULayers)
	}
	if cpu.Options.FlashAttention == nil || *cpu.Options.FlashAttention {
		t.Errorf("cpu-only flash_attention = %v, want explicit false", cpu.Options.FlashAttention)
	}
	plain := back["plain"]
	if plain.Options.GPULayers != nil || plain.Options.FlashAttention != nil {
		t.Errorf("plain pointers should stay nil: %+v", plain.Options)
	}

	// The fingerprint is stable across the round-trip.
	if Fingerprint(fast.Options) != Fingerprint(doc["fast"].Options) {
		t.Error("fingerprint changed across the save/load round-trip")
	}
}

// TestSaveIsDeterministic verifies identical content marshals to identical
// bytes (stable diffs, no timestamp jitter).
func TestSaveIsDeterministic(t *testing.T) {
	path := filepath.Join(t.TempDir(), "profiles.toml")
	doc := map[string]Profile{
		"b": {Name: "b", Options: adapters.RuntimeOptions{ContextSize: 2}},
		"a": {Name: "a", Options: adapters.RuntimeOptions{ContextSize: 1}},
	}
	if err := SaveProfiles(path, doc); err != nil {
		t.Fatalf("SaveProfiles: %v", err)
	}
	first, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if err := SaveProfiles(path, doc); err != nil {
		t.Fatalf("SaveProfiles again: %v", err)
	}
	second, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if string(first) != string(second) {
		t.Fatalf("save is not deterministic:\n%s\n---\n%s", first, second)
	}
}

// TestSetValidation verifies name and option validation plus the UpdatedAt
// stamp and REPLACE semantics.
func TestSetValidation(t *testing.T) {
	doc := map[string]Profile{}

	// Invalid names are rejected.
	for _, name := range []string{"", "-leading", ".leading", "_leading", "with space", "slash/name", "semi:colon", "a\nb"} {
		if err := Set(doc, Profile{Name: name}); err == nil {
			t.Errorf("Set accepted invalid name %q", name)
		}
	}
	// Dots, underscores and hyphens are valid after the first character.
	if err := Set(doc, Profile{Name: "dot.only"}); err != nil {
		t.Errorf("Set rejected valid name %q: %v", "dot.only", err)
	}

	// Invalid options are rejected.
	if err := Set(doc, Profile{Name: "bad-opts", Options: adapters.RuntimeOptions{KVCacheTypeK: "q9_9"}}); err == nil {
		t.Error("Set accepted an unknown KV cache type")
	}
	if err := Set(doc, Profile{Name: "neg", Options: adapters.RuntimeOptions{Threads: -1}}); err == nil {
		t.Error("Set accepted a negative threads value")
	}

	// Valid sets stamp UpdatedAt and normalize options.
	if err := Set(doc, Profile{Name: "ok", Options: adapters.RuntimeOptions{KVCacheTypeK: " Q8_0 "}}); err != nil {
		t.Fatalf("Set: %v", err)
	}
	p := doc["ok"]
	if p.UpdatedAt == "" {
		t.Error("Set did not stamp UpdatedAt")
	}
	if p.Options.KVCacheTypeK != "q8_0" {
		t.Errorf("Set did not normalize KV type: %q", p.Options.KVCacheTypeK)
	}

	// REPLACE semantics: a second set replaces the whole record.
	if err := Set(doc, Profile{Name: "ok", Options: adapters.RuntimeOptions{ContextSize: 123}}); err != nil {
		t.Fatalf("Set replace: %v", err)
	}
	if doc["ok"].Options.KVCacheTypeK != "" || doc["ok"].Options.ContextSize != 123 {
		t.Errorf("Set did not replace: %+v", doc["ok"].Options)
	}
}

// TestGetDeleteList verifies the lookup, deletion and sorted listing.
func TestGetDeleteList(t *testing.T) {
	doc := map[string]Profile{}
	if err := Set(doc, Profile{Name: "zeta"}); err != nil {
		t.Fatalf("Set: %v", err)
	}
	if err := Set(doc, Profile{Name: "alpha"}); err != nil {
		t.Fatalf("Set: %v", err)
	}

	p, err := Get(doc, "alpha")
	if err != nil || p.Name != "alpha" {
		t.Fatalf("Get(alpha) = %+v, %v", p, err)
	}
	if _, err := Get(doc, "missing"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Get(missing) error = %v, want ErrNotFound", err)
	}

	list := List(doc)
	if len(list) != 2 || list[0].Name != "alpha" || list[1].Name != "zeta" {
		t.Fatalf("List not sorted by name: %+v", list)
	}

	if err := Delete(doc, "alpha"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if err := Delete(doc, "alpha"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Delete(missing) error = %v, want ErrNotFound", err)
	}
	if len(doc) != 1 {
		t.Fatalf("document after delete: %+v", doc)
	}
}

// TestLoadCorruptFiles verifies loud failures on malformed documents.
func TestLoadCorruptFiles(t *testing.T) {
	dir := t.TempDir()

	write := func(name, content string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
		return path
	}

	// Malformed TOML.
	if _, err := LoadProfiles(write("broken.toml", "this is not = = toml")); err == nil {
		t.Error("malformed TOML accepted")
	}
	// Unknown schema version.
	if _, err := LoadProfiles(write("schema.toml", "schema = 99\n")); err == nil {
		t.Error("unknown schema accepted")
	}
	// Invalid profile name key.
	if _, err := LoadProfiles(write("name.toml", "schema = 1\n[profiles.\"bad name\"]\n")); err == nil {
		t.Error("invalid profile name accepted")
	}
	// Invalid option values.
	if _, err := LoadProfiles(write("opts.toml", "schema = 1\n[profiles.x]\n[profiles.x.options]\nkv_cache_type_k = \"q9_9\"\n")); err == nil {
		t.Error("invalid option values accepted")
	}
	if _, err := LoadProfiles(write("neg.toml", "schema = 1\n[profiles.x]\n[profiles.x.options]\nthreads = -3\n")); err == nil {
		t.Error("negative threads accepted")
	}
}

// TestValidateName verifies the closed name grammar.
func TestValidateName(t *testing.T) {
	valid := []string{"a", "A1", "fast", "fast.profile", "my_profile", "my-profile", "0abc", "a.b-c_D9"}
	for _, name := range valid {
		if err := ValidateName(name); err != nil {
			t.Errorf("ValidateName(%q) = %v, want nil", name, err)
		}
	}
	invalid := []string{"", "_lead", ".lead", "-lead", "a b", "a/b", `a\b`, "a:b", "a*b", "a\nb"}
	for _, name := range invalid {
		if err := ValidateName(name); err == nil {
			t.Errorf("ValidateName(%q) = nil, want an error", name)
		}
	}
}