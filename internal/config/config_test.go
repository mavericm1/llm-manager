package config

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestLoadConfigDefaultsWhenMissing(t *testing.T) {
	dir := t.TempDir()
	cfg, err := LoadConfig(filepath.Join(dir, "config.toml"))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	def := DefaultConfig()
	if cfg.Router.Bind != def.Router.Bind || cfg.Router.MaxLoaded != def.Router.MaxLoaded {
		t.Errorf("defaults not applied: %+v", cfg.Router)
	}
	if cfg.Engine.Channel != "stable" {
		t.Errorf("default channel = %q", cfg.Engine.Channel)
	}
	if cfg.Engine.RegistryURL != DefaultRegistryURL {
		t.Errorf("default registry_url = %q, want %q", cfg.Engine.RegistryURL, DefaultRegistryURL)
	}
	if cfg.Engine.RegistryURL != "https://mavericm1.github.io/llm-manager/registry/v1" {
		t.Errorf("DefaultRegistryURL = %q, want GitHub Pages v1 URL", cfg.Engine.RegistryURL)
	}
}

func TestLoadConfigValid(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	content := `schema = 1

[router]
bind = "127.0.0.1:9090"
max_loaded = 2
idle_ttl_seconds = 60

[engine]
channel = "experimental"
registry_url = "https://registry.example/v1"

[download]
hf_endpoint = "https://hf.example"
token_env = "MY_TOKEN"
concurrent = 8
`
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadConfig(path)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Router.Bind != "127.0.0.1:9090" || cfg.Router.MaxLoaded != 2 {
		t.Errorf("router config not loaded: %+v", cfg.Router)
	}
	if cfg.Engine.Channel != "experimental" {
		t.Errorf("engine channel = %q", cfg.Engine.Channel)
	}
	if cfg.Download.Concurrent != 8 {
		t.Errorf("download.concurrent = %d", cfg.Download.Concurrent)
	}
}

func TestLoadConfigRejectsBadValues(t *testing.T) {
	cases := map[string]string{
		"bad-schema":     "schema = 2\n",
		"bad-bind":       "schema = 1\n[router]\nbind = \"not-a-port\"\n",
		"bad-channel":    "schema = 1\n[engine]\nchannel = \"nightly\"\n",
		"bad-url":        "schema = 1\n[engine]\nregistry_url = \"http://insecure/v1\"\n",
		"unknown-key":       "schema = 1\nbogus = true\n",
		"zero-maxloaded":    "schema = 1\n[router]\nmax_loaded = 0\n",
		"neg-load-timeout":  "schema = 1\n[router]\nload_timeout_seconds = -1\n",
		"neg-startup":       "schema = 1\n[router]\nstartup_timeout_seconds = -1\n",
		"neg-min-residency": "schema = 1\n[router]\nmin_residency_seconds = -1\n",
		"neg-max-queue":     "schema = 1\n[router]\nmax_queue = -1\n",
		"neg-max-body-mb":   "schema = 1\n[router]\nmax_body_mb = -1\n",
		"bad-placement":     "schema = 1\n[router]\nplacement_policy = \"round-robin\"\n",
	}
	for name, content := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "config.toml")
			if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadConfig(path); err == nil {
				t.Errorf("LoadConfig accepted invalid config %s", name)
			}
		})
	}
}

func TestLoadAliases(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "aliases.toml")
	content := `schema = 1

[alias."qwen3:8b"]
hf_ref = "hf:Qwen/Qwen3-8B-GGUF"
description = "Qwen3 8B"

[alias."qwen3:8b-q4_k_m"]
hf_ref = "hf:Qwen/Qwen3-8B-GGUF"
quant = "q4_k_m"
`
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	al, err := LoadAliases(path)
	if err != nil {
		t.Fatalf("LoadAliases: %v", err)
	}
	if len(al.Entries) != 2 {
		t.Fatalf("loaded %d aliases, want 2", len(al.Entries))
	}
	if al.Entries["qwen3:8b-q4_k_m"].Quant != "q4_k_m" {
		t.Errorf("quant not loaded: %+v", al.Entries["qwen3:8b-q4_k_m"])
	}
}

func TestLoadAliasesRejectsBadEntries(t *testing.T) {
	cases := map[string]string{
		"bad-schema":  "schema = 3\n",
		"no-hf-prefix": "[alias.x]\nhf_ref = \"Qwen/Qwen3\"\n",
		"upper-quant": "[alias.\"x:1b\"]\nhf_ref = \"hf:Q/X\"\nquant = \"Q4_K_M\"\n",
		"empty-ref":   "[alias.x]\nhf_ref = \"\"\n",
	}
	for name, content := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "aliases.toml")
			if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadAliases(path); err == nil {
				t.Errorf("LoadAliases accepted invalid aliases %s", name)
			}
		})
	}
}

func TestSecretsResolvedAndRedacted(t *testing.T) {
	t.Setenv("HF_TOKEN", "hf_secret_token_value")
	t.Setenv(DefaultRouterAPIKeyEnv, "router_secret_key_value")

	s := ResolveSecrets("", "")
	if s.HFToken != "hf_secret_token_value" || s.RouterAPIKey != "router_secret_key_value" {
		t.Fatal("secrets not resolved from environment")
	}
	red := s.Redacted()
	if red["hf_token"] != "<set>" || red["router_api_key"] != "<set>" {
		t.Errorf("redaction wrong: %v", red)
	}
	str := s.String()
	if strings.Contains(str, "hf_secret_token_value") || strings.Contains(str, "router_secret_key_value") {
		t.Errorf("String() leaks secret values: %s", str)
	}

	t.Setenv("HF_TOKEN", "")
	t.Setenv(DefaultRouterAPIKeyEnv, "")
	s = ResolveSecrets("", "")
	if s.Redacted()["hf_token"] != "<unset>" {
		t.Errorf("unset secret reported as set: %v", s.Redacted())
	}
}

// TestConfigCarriesNoSecrets proves the serializable config document has
// no field that could hold a secret: secrets live only in Secrets,
// resolved separately (ARCHITECTURE.md §3).
func TestConfigCarriesNoSecrets(t *testing.T) {
	check := func(name string, v any) {
		tp := reflect.TypeOf(v)
		for i := range tp.NumField() {
			f := tp.Field(i)
			upper := strings.ToUpper(f.Name)
			// Fields named *Env hold the NAME of an environment variable
			// carrying a secret, never the secret itself.
			if strings.HasSuffix(f.Name, "Env") {
				continue
			}
			for _, bad := range []string{"TOKEN", "SECRET", "PASSWORD", "APIKEY", "CREDENTIAL"} {
				if strings.Contains(upper, bad) {
					t.Errorf("config type %s has secret-bearing field %s", name, f.Name)
				}
			}
		}
	}
	check("Config", Config{})
	check("RouterConfig", RouterConfig{})
	check("EngineConfig", EngineConfig{})
	check("DownloadConfig", DownloadConfig{})
	check("Aliases", Aliases{})
	check("AliasEntry", AliasEntry{})
}
