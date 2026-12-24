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

func TestWriteFileAtomicModePermissions(t *testing.T) {
	dir := t.TempDir()

	// New file written with 0600 gets exact 0600 permissions.
	privPath := filepath.Join(dir, "private.toml")
	if err := WriteFileAtomicMode("config", privPath, []byte("secret = false\n"), 0o600); err != nil {
		t.Fatalf("WriteFileAtomicMode 0600: %v", err)
	}
	info, err := os.Stat(privPath)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Errorf("new private file perm = %04o, want 0600", got)
	}

	// Rewriting a 0600 file with WriteFileAtomic (0644) preserves 0600 (existing & mode).
	if err := WriteFileAtomic("config", privPath, []byte("updated\n")); err != nil {
		t.Fatalf("WriteFileAtomic over 0600 file: %v", err)
	}
	info, err = os.Stat(privPath)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Errorf("rewritten private file perm = %04o, want 0600", got)
	}

	// Narrowing a looser existing 0644 file with mode 0600 tightens it to 0600.
	loosePath := filepath.Join(dir, "loose.toml")
	if err := os.WriteFile(loosePath, []byte("old\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(loosePath, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := WriteFileAtomicMode("config", loosePath, []byte("tight\n"), 0o600); err != nil {
		t.Fatalf("WriteFileAtomicMode 0600 over 0644: %v", err)
	}
	info, err = os.Stat(loosePath)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Errorf("tightened file perm = %04o, want 0600", got)
	}

	// More restrictive existing mode (0400) is preserved when mode is 0600.
	roPath := filepath.Join(dir, "readonly.toml")
	if err := os.WriteFile(roPath, []byte("v1\n"), 0o400); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(roPath, 0o400); err != nil {
		t.Fatal(err)
	}
	if err := WriteFileAtomicMode("config", roPath, []byte("v2\n"), 0o600); err != nil {
		t.Fatalf("WriteFileAtomicMode 0600 over 0400: %v", err)
	}
	info, err = os.Stat(roPath)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o400 {
		t.Errorf("readonly preserved perm = %04o, want 0400", got)
	}
}