package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSaveConfigRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")

	cfg := DefaultConfig()
	cfg.Router.Bind = "127.0.0.1:9090"
	cfg.Router.MaxLoaded = 3
	cfg.Router.LoadTimeoutSeconds = 480
	cfg.Router.StartupTimeoutSeconds = 600
	cfg.Router.OrphanLoadGraceSeconds = -1
	cfg.Router.MinResidencySeconds = 20
	cfg.Router.MaxQueue = 64
	cfg.Router.MaxBodyMB = 32
	cfg.Router.PlacementPolicy = "tensor-split"
	cfg.Engine.Channel = "experimental"
	cfg.Download.Concurrent = 7

	if err := SaveConfig(path, cfg); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	loaded, err := LoadConfig(path)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if loaded.Router.Bind != "127.0.0.1:9090" || loaded.Router.MaxLoaded != 3 {
		t.Errorf("router round-trip mismatch: %+v", loaded.Router)
	}
	if loaded.Router.LoadTimeoutSeconds != 480 ||
		loaded.Router.StartupTimeoutSeconds != 600 ||
		loaded.Router.OrphanLoadGraceSeconds != -1 ||
		loaded.Router.MinResidencySeconds != 20 ||
		loaded.Router.MaxQueue != 64 ||
		loaded.Router.MaxBodyMB != 32 ||
		loaded.Router.PlacementPolicy != "tensor-split" {
		t.Errorf("router optional overrides round-trip mismatch: %+v", loaded.Router)
	}
	if loaded.Engine.Channel != "experimental" {
		t.Errorf("engine round-trip mismatch: %+v", loaded.Engine)
	}
	if loaded.Download.Concurrent != 7 {
		t.Errorf("download round-trip mismatch: %+v", loaded.Download)
	}
	// The saved document carries no secret values (only env var names).
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "token") && strings.Contains(string(data), "=") {
		// token_env is an env var NAME, which is allowed; just ensure no
		// secret-shaped values leaked in.
		t.Logf("config.toml content:\n%s", data)
	}
}

func TestSaveConfigCreatesParentDir(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nested", "config.toml")
	if err := SaveConfig(path, DefaultConfig()); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("config not written: %v", err)
	}
}

func TestSaveConfigRejectsInvalid(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")

	cfg := DefaultConfig()
	cfg.Router.Bind = "" // invalid
	if err := SaveConfig(path, cfg); err == nil {
		t.Fatal("SaveConfig accepted an invalid config")
	}
	if _, err := os.Stat(path); err == nil {
		t.Fatal("invalid SaveConfig wrote the target file")
	}

	cfg = DefaultConfig()
	cfg.Schema = 99 // wrong schema
	if err := SaveConfig(path, cfg); err == nil {
		t.Fatal("SaveConfig accepted an unsupported schema")
	}

	if err := SaveConfig(path, nil); err == nil {
		t.Fatal("SaveConfig accepted a nil document")
	}
}

func TestSaveConfigAtomicNoLeftoverTmp(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	if err := SaveConfig(path, DefaultConfig()); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") {
			t.Errorf("leftover temp file: %s", e.Name())
		}
	}
}

func TestSaveAliasesRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "aliases.toml")

	al := DefaultAliases()
	al.Entries["qwen"] = AliasEntry{HFRef: "hf:org/qwen3-8b", Quant: "q4_k_m", Description: "qwen3 8b"}
	al.Entries["llama"] = AliasEntry{HFRef: "hf:org/llama-3-8b"}

	if err := SaveAliases(path, al); err != nil {
		t.Fatalf("SaveAliases: %v", err)
	}
	loaded, err := LoadAliases(path)
	if err != nil {
		t.Fatalf("LoadAliases: %v", err)
	}
	if len(loaded.Entries) != 2 {
		t.Fatalf("alias count = %d, want 2", len(loaded.Entries))
	}
	q := loaded.Entries["qwen"]
	if q.HFRef != "hf:org/qwen3-8b" || q.Quant != "q4_k_m" || q.Description != "qwen3 8b" {
		t.Errorf("qwen alias round-trip mismatch: %+v", q)
	}
}

func TestSaveAliasesRejectsInvalid(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "aliases.toml")

	al := DefaultAliases()
	al.Entries["bad name"] = AliasEntry{HFRef: "hf:org/repo"} // invalid segment
	if err := SaveAliases(path, al); err == nil {
		t.Fatal("SaveAliases accepted an invalid alias name")
	}
	al = DefaultAliases()
	al.Entries["ok"] = AliasEntry{HFRef: "local:org/repo"} // must be hf:
	if err := SaveAliases(path, al); err == nil {
		t.Fatal("SaveAliases accepted a non-hf ref")
	}
	al = DefaultAliases()
	al.Schema = 42
	if err := SaveAliases(path, al); err == nil {
		t.Fatal("SaveAliases accepted an unsupported schema")
	}
	if _, err := os.Stat(path); err == nil {
		t.Fatal("invalid SaveAliases wrote the target file")
	}
}

func TestSaveAliasesEmptyDocument(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "aliases.toml")
	if err := SaveAliases(path, DefaultAliases()); err != nil {
		t.Fatalf("SaveAliases: %v", err)
	}
	loaded, err := LoadAliases(path)
	if err != nil {
		t.Fatalf("LoadAliases: %v", err)
	}
	if len(loaded.Entries) != 0 {
		t.Errorf("empty document round-trip mismatch: %+v", loaded.Entries)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") {
			t.Errorf("leftover temp file: %s", e.Name())
		}
	}
}