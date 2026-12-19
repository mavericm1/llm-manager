package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Storage-path override tests: the config.toml [paths] section round-trips
// through TOML, validates strictly, and ApplyOverrides replaces the XDG
// defaults while keeping the config home locatable. Clearing an override
// (empty field) reverts exactly to the XDG layout.

func TestPathsConfigTOMLRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")

	cfg := DefaultConfig()
	cfg.Paths = PathsConfig{
		DataDir:    "/srv/llm-data",
		ModelsDir:  "~/models",
		EnginesDir: "/srv/llm-engines",
		CacheDir:   "/srv/llm-cache",
		StateDir:   "/srv/llm-state",
		LogsDir:    "/var/log/llm-manager",
	}
	if err := SaveConfig(path, cfg); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	loaded, err := LoadConfig(path)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if loaded.Paths != cfg.Paths {
		t.Errorf("paths round-trip mismatch:\n got %+v\nwant %+v", loaded.Paths, cfg.Paths)
	}
	// The [paths] section is written as TOML (not omitted).
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), "[paths]") {
		t.Errorf("config.toml missing [paths] section:\n%s", data)
	}
}

func TestPathsConfigEmptyOmitsSection(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	if err := SaveConfig(path, DefaultConfig()); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "[paths]") {
		t.Errorf("empty paths section must be omitted:\n%s", data)
	}
	loaded, err := LoadConfig(path)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if loaded.Paths != (PathsConfig{}) {
		t.Errorf("default config carried paths: %+v", loaded.Paths)
	}
}

func TestValidatePathOverride(t *testing.T) {
	// Empty = "not overridden" is always valid.
	if err := ValidatePathOverride("paths.data_dir", ""); err != nil {
		t.Errorf("empty value rejected: %v", err)
	}
	// Absolute paths are valid.
	for _, v := range []string{"/srv/models", "/var/log/llm-manager"} {
		if err := ValidatePathOverride("paths.models_dir", v); err != nil {
			t.Errorf("absolute %q rejected: %v", v, err)
		}
	}
	// Home-relative paths are valid.
	for _, v := range []string{"~", "~/models"} {
		if err := ValidatePathOverride("paths.models_dir", v); err != nil {
			t.Errorf("home-relative %q rejected: %v", v, err)
		}
	}
	// Relative, NUL-containing and control-character values are rejected.
	for _, v := range []string{"relative/models", "models/../etc", "\x00abs", "/srv/\x1b[31mred"} {
		if err := ValidatePathOverride("paths.models_dir", v); err == nil {
			t.Errorf("value %q accepted, want rejection", v)
		}
	}
}

func TestConfigValidateRejectsBadPaths(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Paths.ModelsDir = "not-absolute"
	if err := cfg.Validate(); err == nil {
		t.Fatal("Validate accepted a relative models_dir")
	}
	cfg = DefaultConfig()
	cfg.Paths.StateDir = "rel/state"
	if err := cfg.Validate(); err == nil {
		t.Fatal("Validate accepted a relative state_dir")
	}
}

func TestExpandPath(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)

	if got := ExpandPath(""); got != "" {
		t.Errorf("ExpandPath(\"\") = %q, want empty", got)
	}
	if got, want := ExpandPath("~/models"), filepath.Join(home, "models"); got != want {
		t.Errorf("ExpandPath(~/models) = %q, want %q", got, want)
	}
	if got, want := ExpandPath("~"), home; got != want {
		t.Errorf("ExpandPath(~) = %q, want %q", got, want)
	}
	if got, want := ExpandPath("/srv/models"), "/srv/models"; got != want {
		t.Errorf("ExpandPath(absolute) = %q, want %q", got, want)
	}
	// Cleaning is applied.
	if got, want := ExpandPath("/srv//models/./x"), filepath.Join("/srv", "models", "x"); got != want {
		t.Errorf("ExpandPath(unclean) = %q, want %q", got, want)
	}
}

func TestApplyOverridesPrecedenceOverXDG(t *testing.T) {
	base := PathsFromRoot("/xdg-root")

	// No overrides: byte-identical to the XDG base.
	if got := base.ApplyOverrides(PathsConfig{}); got != base {
		t.Errorf("empty overrides changed the layout: %+v vs %+v", got, base)
	}

	// Full overrides replace every home and directory.
	o := PathsConfig{
		DataDir:    "/srv/data",
		ModelsDir:  "/srv/models",
		EnginesDir: "/srv/engines",
		CacheDir:   "/srv/cache",
		StateDir:   "/srv/state",
		LogsDir:    "/srv/logs",
	}
	overridden := base.ApplyOverrides(o)
	if overridden.DataHome() != "/srv/data" {
		t.Errorf("DataHome() = %q", overridden.DataHome())
	}
	if overridden.ModelsDir() != "/srv/models" {
		t.Errorf("ModelsDir() = %q", overridden.ModelsDir())
	}
	if overridden.EnginesDir() != "/srv/engines" {
		t.Errorf("EnginesDir() = %q", overridden.EnginesDir())
	}
	if overridden.CacheHome() != "/srv/cache" {
		t.Errorf("CacheHome() = %q", overridden.CacheHome())
	}
	if overridden.StateHome() != "/srv/state" {
		t.Errorf("StateHome() = %q", overridden.StateHome())
	}
	if overridden.LogsDir() != "/srv/logs" {
		t.Errorf("LogsDir() = %q", overridden.LogsDir())
	}
	// The config home ALWAYS stays the XDG config directory.
	if overridden.ConfigHome() != base.ConfigHome() {
		t.Errorf("ConfigHome() = %q, want the XDG base %q", overridden.ConfigHome(), base.ConfigHome())
	}
	if overridden.ConfigFile() != base.ConfigFile() {
		t.Errorf("ConfigFile() = %q, want the XDG base %q", overridden.ConfigFile(), base.ConfigFile())
	}

	// A models_dir override is INDEPENDENT of data_dir: with only
	// models_dir set, models/engines still derive from the XDG data home
	// (no ErrPathEscape-style inconsistency).
	only := base.ApplyOverrides(PathsConfig{ModelsDir: "/mnt/big/models"})
	if only.ModelsDir() != "/mnt/big/models" {
		t.Errorf("ModelsDir() = %q, want the override", only.ModelsDir())
	}
	if want := filepath.Join(base.DataHome(), "engines"); only.EnginesDir() != want {
		t.Errorf("EnginesDir() = %q, want the XDG-derived %q", only.EnginesDir(), want)
	}
	if only.DataHome() != base.DataHome() {
		t.Errorf("DataHome() = %q, want the XDG base", only.DataHome())
	}

	// Leading "~" expands to the home directory.
	t.Setenv("HOME", "/home/tester")
	tilde := base.ApplyOverrides(PathsConfig{ModelsDir: "~/models", LogsDir: "~/.cache/llm-logs"})
	if want := filepath.Join("/home/tester", "models"); tilde.ModelsDir() != want {
		t.Errorf("ModelsDir() = %q, want %q", tilde.ModelsDir(), want)
	}
	if want := filepath.Join("/home/tester", ".cache", "llm-logs"); tilde.LogsDir() != want {
		t.Errorf("LogsDir() = %q, want %q", tilde.LogsDir(), want)
	}

	// Clearing an override (empty fields) reverts to the XDG default
	// exactly: ApplyOverrides is applied to the XDG BASE layout (the TUI
	// clear-override flow recomputes from the base), so an empty config
	// reproduces the base byte-for-byte and never mutates the receiver.
	_ = overridden
	cleared := base.ApplyOverrides(PathsConfig{})
	if cleared != base {
		t.Errorf("cleared overrides did not revert to the XDG base: %+v vs %+v", cleared, base)
	}
	if base.ApplyOverrides(o) != overridden {
		t.Error("ApplyOverrides is not deterministic (receiver mutation?)")
	}
}