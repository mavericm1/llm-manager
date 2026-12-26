package config

import (
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/BurntSushi/toml"
)

// SchemaVersion is the config/aliases document schema version. Unknown
// versions fail loudly.
const SchemaVersion = 1

// DefaultRouterAPIKeyEnv is the environment variable consulted for the
// router bearer API key when config.toml does not override it.
const DefaultRouterAPIKeyEnv = "LLMGR_ROUTER_API_KEY"

// DefaultHFTokenEnv is the environment variable consulted for the Hugging
// Face token when config.toml does not override it.
const DefaultHFTokenEnv = "HF_TOKEN"

// DefaultRegistryURL is the default HTTPS base URL for the GitHub-hosted
// signed engine registry (GitHub Pages serving static Minisign-signed
// channel snapshots at <DefaultRegistryURL>/<channel>/snapshot-managed.json[.minisig]).
const DefaultRegistryURL = "https://mavericm1.github.io/llm-manager/registry/v1"

// Config is the global configuration document (<config>/config.toml).
//
// It intentionally carries NO secrets: HF_TOKEN and the router bearer API
// key are referenced by environment variable name only and resolved at
// runtime via ResolveSecrets (ARCHITECTURE.md §3: "Resolve credentials
// separately from environment or explicit secret options; omit them from
// logs and metadata").
type Config struct {
	Schema   int            `toml:"schema"`
	Cluster  ClusterConfig  `toml:"cluster"`
	Router   RouterConfig   `toml:"router"`
	Engine   EngineConfig   `toml:"engine"`
	Download DownloadConfig `toml:"download"`
	Paths    PathsConfig    `toml:"paths,omitempty"`
}

// PathsConfig carries the OPTIONAL config.toml [paths] storage-path
// overrides: every non-empty field replaces the corresponding XDG-derived
// directory (see Paths.ApplyOverrides). An empty field means "not
// overridden; use the XDG default". A leading "~" expands to the user's
// home directory. The config home is NEVER overridable so config.toml
// itself stays locatable.
type PathsConfig struct {
	DataDir    string `toml:"data_dir,omitempty"`    // overrides DataHome()
	ModelsDir  string `toml:"models_dir,omitempty"`  // overrides ModelsDir()
	EnginesDir string `toml:"engines_dir,omitempty"` // overrides EnginesDir()
	CacheDir   string `toml:"cache_dir,omitempty"`   // overrides CacheHome()
	StateDir   string `toml:"state_dir,omitempty"`   // overrides StateHome()
	LogsDir    string `toml:"logs_dir,omitempty"`    // overrides LogsDir()
}

// RouterConfig controls `llmmgr serve` (ARCHITECTURE.md §9).
//
// The optional timeout, queue, body-size and placement fields use zero/empty
// to mean "not overridden; use the built-in router/supervisor default". When
// set in config.toml they override the built-in defaults for both `llmmgr
// serve` and the TUI router server, while explicit CLI flags / serve-form
// values still win over config.toml.
type RouterConfig struct {
	Bind                   string `toml:"bind"`                                // default "127.0.0.1:8080"
	MaxLoaded              int    `toml:"max_loaded"`                          // default 1 (v1)
	IdleTTLSeconds         int    `toml:"idle_ttl_seconds"`                    // default 300 (5 minutes)
	APIKeyEnv              string `toml:"api_key_env"`                         // default LLMGR_ROUTER_API_KEY
	LoadTimeoutSeconds     int    `toml:"load_timeout_seconds,omitempty"`      // 0 = default (420s / 7m)
	StartupTimeoutSeconds  int    `toml:"startup_timeout_seconds,omitempty"`   // 0 = default (max(5m, load_timeout))
	OrphanLoadGraceSeconds int    `toml:"orphan_load_grace_seconds,omitempty"` // 0 = default (30s); <0 disables
	MinResidencySeconds    int    `toml:"min_residency_seconds,omitempty"`     // 0 = default (10s)
	MaxQueue               int    `toml:"max_queue,omitempty"`                 // 0 = default (32)
	MaxBodyMB              int    `toml:"max_body_mb,omitempty"`               // 0 = default (16 MiB)
	PlacementPolicy        string `toml:"placement_policy,omitempty"`          // "" = default ("single-first") | "single-first" | "tensor-split" | "cpu-only"
}

// EngineConfig controls registry channel selection (ARCHITECTURE.md §6).
type EngineConfig struct {
	Channel     string `toml:"channel"`      // "stable" (default) | "experimental"
	RegistryURL string `toml:"registry_url"` // https:// registry base URL
}

// DownloadConfig controls model downloads (ARCHITECTURE.md §3).
type DownloadConfig struct {
	// Keep an omitted override empty through edits and saves. Hub clients
	// resolve HF_ENDPOINT and the built-in default at use time.
	HFEndpoint string `toml:"hf_endpoint,omitempty"`
	TokenEnv   string `toml:"token_env"`  // default HF_TOKEN
	Concurrent int    `toml:"concurrent"` // concurrent file transfers, default 4
}

// DefaultConfig returns the conservative default configuration.
func DefaultConfig() *Config {
	return &Config{
		Schema:  SchemaVersion,
		Cluster: ClusterConfig{Role: ClusterRoleStandalone},
		Router: RouterConfig{
			Bind:           "127.0.0.1:8080",
			MaxLoaded:      1,
			IdleTTLSeconds: 300,
			APIKeyEnv:      DefaultRouterAPIKeyEnv,
		},
		Engine: EngineConfig{
			Channel:     "stable",
			RegistryURL: DefaultRegistryURL,
		},
		Download: DownloadConfig{
			TokenEnv:   DefaultHFTokenEnv,
			Concurrent: 4,
		},
	}
}

// LoadConfig reads config.toml at path and applies defaults for omitted
// fields. A missing file yields the default configuration. Unknown keys
// and invalid values are rejected.
func LoadConfig(path string) (*Config, error) {
	cfg := DefaultConfig()
	if err := decodeTOML(path, cfg); err != nil {
		return nil, err
	}
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("config: %s: %w", path, err)
	}
	return cfg, nil
}

// Validate checks the configuration for internally consistent values.
func (c *Config) Validate() error {
	if c.Schema != SchemaVersion {
		return fmt.Errorf("unsupported config schema %d (expected %d)", c.Schema, SchemaVersion)
	}
	if err := c.Cluster.Validate(); err != nil {
		return err
	}
	if c.Router.Bind == "" {
		return errors.New("router.bind must not be empty")
	}
	if _, _, err := net.SplitHostPort(c.Router.Bind); err != nil {
		return fmt.Errorf("router.bind %q is not host:port: %w", c.Router.Bind, err)
	}
	if c.Router.MaxLoaded < 1 {
		return errors.New("router.max_loaded must be >= 1")
	}
	if c.Router.IdleTTLSeconds < 0 {
		return errors.New("router.idle_ttl_seconds must be >= 0")
	}
	if c.Router.APIKeyEnv == "" {
		return errors.New("router.api_key_env must not be empty")
	}
	if c.Router.LoadTimeoutSeconds < 0 {
		return errors.New("router.load_timeout_seconds must be >= 0")
	}
	if c.Router.StartupTimeoutSeconds < 0 {
		return errors.New("router.startup_timeout_seconds must be >= 0")
	}
	if c.Router.MinResidencySeconds < 0 {
		return errors.New("router.min_residency_seconds must be >= 0")
	}
	if c.Router.MaxQueue < 0 {
		return errors.New("router.max_queue must be >= 0")
	}
	if c.Router.MaxBodyMB < 0 {
		return errors.New("router.max_body_mb must be >= 0")
	}
	switch c.Router.PlacementPolicy {
	case "", "single-first", "tensor-split", "cpu-only":
	default:
		return fmt.Errorf("router.placement_policy %q must be \"\", \"single-first\", \"tensor-split\" or \"cpu-only\"", c.Router.PlacementPolicy)
	}
	switch c.Engine.Channel {
	case "stable", "experimental":
	default:
		return fmt.Errorf("engine.channel %q must be \"stable\" or \"experimental\"", c.Engine.Channel)
	}
	if c.Engine.RegistryURL == "" {
		return errors.New("engine.registry_url must not be empty")
	}
	if err := validateHTTPSURL("engine.registry_url", c.Engine.RegistryURL); err != nil {
		return err
	}
	if c.Download.HFEndpoint != "" {
		if err := validateHTTPSURL("download.hf_endpoint", c.Download.HFEndpoint); err != nil {
			return err
		}
	}
	if c.Download.TokenEnv == "" {
		return errors.New("download.token_env must not be empty")
	}
	if c.Download.Concurrent < 1 {
		return errors.New("download.concurrent must be >= 1")
	}
	if err := c.Paths.Validate(); err != nil {
		return err
	}
	return nil
}

// Validate checks every non-empty storage-path override (see
// ValidatePathOverride).
func (o PathsConfig) Validate() error {
	for _, f := range []struct{ name, value string }{
		{"paths.data_dir", o.DataDir},
		{"paths.models_dir", o.ModelsDir},
		{"paths.engines_dir", o.EnginesDir},
		{"paths.cache_dir", o.CacheDir},
		{"paths.state_dir", o.StateDir},
		{"paths.logs_dir", o.LogsDir},
	} {
		if err := ValidatePathOverride(f.name, f.value); err != nil {
			return err
		}
	}
	return nil
}

// ValidatePathOverride validates one optional storage-path override:
// an empty value is always valid ("not overridden; use the XDG
// default"); a non-empty value must be free of NUL bytes and control
// characters and must be an absolute path or a leading "~"/"~/..." home
// path (expanded via ExpandPath).
func ValidatePathOverride(field, value string) error {
	if value == "" {
		return nil
	}
	if strings.ContainsRune(value, 0) {
		return fmt.Errorf("%s %q contains a NUL byte", field, value)
	}
	if strings.ContainsFunc(value, func(r rune) bool {
		return r < 0x20 || r == 0x7f
	}) {
		return fmt.Errorf("%s %q contains control characters", field, value)
	}
	if value != "~" && !strings.HasPrefix(value, "~/") && !filepath.IsAbs(value) {
		return fmt.Errorf("%s %q must be an absolute path or start with ~ or ~/ (empty = XDG default)", field, value)
	}
	return nil
}

// AliasEntry maps one local alias name to a Hub reference and optional
// quantization (ARCHITECTURE.md §2).
type AliasEntry struct {
	HFRef       string `toml:"hf_ref"`
	Quant       string `toml:"quant"`
	Description string `toml:"description"`
}

// Aliases is the local alias document (<config>/aliases.toml). It remains
// authoritative for user-defined names; modelInventory.json stores resolved
// alias mappings as a convenience.
type Aliases struct {
	Schema  int                   `toml:"schema"`
	Entries map[string]AliasEntry `toml:"alias"`
}

// DefaultAliases returns an empty alias document.
func DefaultAliases() *Aliases {
	return &Aliases{Schema: SchemaVersion, Entries: map[string]AliasEntry{}}
}

// LoadAliases reads aliases.toml at path. A missing file yields an empty
// alias document. Unknown keys and invalid entries are rejected.
func LoadAliases(path string) (*Aliases, error) {
	al := DefaultAliases()
	if err := decodeTOML(path, al); err != nil {
		return nil, err
	}
	if err := al.Validate(); err != nil {
		return nil, fmt.Errorf("config: %s: %w", path, err)
	}
	return al, nil
}

// Validate checks alias entries: names must be safe segments, hf_ref must
// be a non-empty "hf:<org>/<repo>[:<quant>][@<rev>]" reference, and quant
// must be a lowercase slug when present. Duplicate (ambiguous) names are
// impossible in the map itself; conflicting explicit quants and cycles are
// rejected at expansion time (workstream 1C).
func (a *Aliases) Validate() error {
	if a.Schema != SchemaVersion {
		return fmt.Errorf("unsupported aliases schema %d (expected %d)", a.Schema, SchemaVersion)
	}
	for name, entry := range a.Entries {
		if err := ValidateSegment(name); err != nil {
			return fmt.Errorf("alias name %q: %w", name, err)
		}
		if entry.HFRef == "" {
			return fmt.Errorf("alias %q: hf_ref must not be empty", name)
		}
		if !strings.HasPrefix(entry.HFRef, "hf:") {
			return fmt.Errorf("alias %q: hf_ref %q must start with \"hf:\"", name, entry.HFRef)
		}
		rest := strings.TrimPrefix(entry.HFRef, "hf:")
		if strings.Count(rest, "/") < 1 {
			return fmt.Errorf("alias %q: hf_ref %q must contain <org>/<repo>", name, entry.HFRef)
		}
		if entry.Quant != "" && strings.ToLower(entry.Quant) != entry.Quant {
			return fmt.Errorf("alias %q: quant %q must be lowercase", name, entry.Quant)
		}
	}
	return nil
}

func validateHTTPSURL(field, raw string) error {
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("%s %q is not a valid URL: %w", field, raw, err)
	}
	if u.Scheme != "https" {
		return fmt.Errorf("%s must be an https:// URL, got %q", field, u.Scheme)
	}
	if u.Host == "" {
		return fmt.Errorf("%s %q has no host", field, raw)
	}
	return nil
}

// decodeTOML decodes path into doc, rejecting unknown keys. A missing file
// is not an error (defaults apply).
func decodeTOML(path string, doc any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("config: read %s: %w", path, err)
	}
	md, err := toml.Decode(string(data), doc)
	if err != nil {
		return fmt.Errorf("config: parse %s: %w", path, err)
	}
	if undecoded := md.Undecoded(); len(undecoded) > 0 {
		keys := make([]string, 0, len(undecoded))
		for _, k := range undecoded {
			keys = append(keys, k.String())
		}
		return fmt.Errorf("config: %s: unknown keys: %v", path, keys)
	}
	return nil
}

// Secrets holds credentials resolved separately from configuration
// (ARCHITECTURE.md §3). Secrets are never serialized into JSON state,
// config documents or logs; String()/Redacted() expose only presence.
type Secrets struct {
	HFToken      string
	RouterAPIKey string
}

// ResolveSecrets reads credentials from the environment: HF_TOKEN (or the
// configured token env override) and the router bearer API key (or the
// configured key env override). Explicit flag-provided secrets are layered
// in by the CLI (workstream 1L), never stored.
func ResolveSecrets(tokenEnv, apiKeyEnv string) Secrets {
	if tokenEnv == "" {
		tokenEnv = DefaultHFTokenEnv
	}
	if apiKeyEnv == "" {
		apiKeyEnv = DefaultRouterAPIKeyEnv
	}
	return Secrets{
		HFToken:      os.Getenv(tokenEnv),
		RouterAPIKey: os.Getenv(apiKeyEnv),
	}
}

// Redacted describes secret presence without revealing values; it is the
// only form safe to log.
func (s Secrets) Redacted() map[string]string {
	return map[string]string{
		"hf_token":       presence(s.HFToken),
		"router_api_key": presence(s.RouterAPIKey),
	}
}

// String implements fmt.Stringer with redaction: secret values are never
// printed.
func (s Secrets) String() string {
	r := s.Redacted()
	return fmt.Sprintf("Secrets{hf_token=%s, router_api_key=%s}", r["hf_token"], r["router_api_key"])
}

func presence(v string) string {
	if v == "" {
		return "<unset>"
	}
	return "<set>"
}
