// Package tui implements the built-in Terminal User Interface
// (`llmmgr tui`): a Bubble Tea application that manages EVERY llmmgr
// capability — the OpenAI-compatible router server (serve), direct model
// runs (run), model acquisition (pull/import/scan), the Hugging Face hub
// browser, engines (registry, recipes, local builds, bundles), the
// downloadable-model catalog, aliases, runtime profiles, config, benchmarks
// and logs.
//
// The package depends ONLY on the frozen internal packages (plus the
// module-root embedded recipe catalog) and the pure-Go Charmbracelet TUI
// libraries; it never imports cmd/llmmgr. Every operation reuses the exact
// same internal-package logic and invariants as the CLI: the five JSON
// state stores stay the only state, locks are never held across network
// I/O, and secrets are never logged or rendered.
package tui

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/ikllama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ServiceConfig is the wiring the CLI passes into the TUI service layer:
// the resolved XDG layout, the loaded config/aliases documents, build
// information, registry overrides and the test seams (RecipesFS,
// LoaderOverride, AllowInsecureLoopback).
type ServiceConfig struct {
	// Paths is the resolved XDG layout.
	Paths config.Paths
	// Config is the loaded config.toml (defaults applied).
	Config *config.Config
	// Aliases is the loaded aliases.toml (empty document when absent).
	Aliases *config.Aliases

	// Version, Commit and Date are the build information (main.version /
	// main.commit / main.date injected via ldflags).
	Version string
	Commit  string
	Date    string

	// RegistryURL overrides config.Engine.RegistryURL.
	RegistryURL string
	// Channel overrides config.Engine.Channel.
	Channel string
	// Pubkeys are trusted Minisign public keys (file paths or inline key
	// content).
	Pubkeys []string

	// RecipesFS overrides the recipe catalog filesystem; nil selects the
	// catalog embedded in this binary (llmmanager.EmbeddedRecipes).
	RecipesFS fs.FS
	// RecipesRoot is the catalog root inside RecipesFS (default "recipes").
	RecipesRoot string

	// AllowInsecureLoopback permits plaintext HTTP to loopback hosts for
	// the registry index and downloads (tests only; production never sets
	// it).
	AllowInsecureLoopback bool
	// DisableEmbeddedKeys omits the production Minisign public keys
	// embedded in registry/keys/*.pub from TrustedKeys() (hermetic tests
	// only; production always leaves this false).
	DisableEmbeddedKeys bool
	// LoaderOverride replaces the supervisor-backed workload loader for
	// bench/optimize (tests inject fake.Loader).
	LoaderOverride adapters.WorkloadLoader

	// SelfBinary, when non-empty, is the absolute path to the `llmmgr`
	// executable used to spawn detached `serve` and `run` sessions
	// (Setsid: true) that can outlive the TUI and be reattached on the next
	// launch. Empty (the unit-test default) runs the router and supervisor
	// in-process.
	SelfBinary string

	// Warn, when non-nil, receives non-fatal warnings (best-effort
	// bookkeeping failures) instead of printing to stderr.
	Warn func(format string, args ...any)
}

// Service is the TUI backend: every llmmgr operation the interface
// exposes, composed from the frozen internal packages with the exact same
// invariants as the CLI.
type Service struct {
	cfg    ServiceConfig
	stores *store.Manager

	// prober is the SINGLE shared hardware prober (hwdetect.Prober caches
	// each snapshot for its TTL): every Service probe — the header badge,
	// the quant browser, the resolver, the serve ledger and every catalog
	// entry resolution — coalesces onto one probe instead of spawning one
	// nvidia-smi/vulkaninfo per catalog entry.
	prober *hwdetect.Prober

	// mu guards the mutable in-memory Config and Aliases documents
	// (SetAlias / SaveConfig reload them after an atomic save).
	mu sync.RWMutex
}

// NewService builds the TUI service over the given configuration. The
// shared store manager is built once so every view sees one consistent
// state view (the CLI App does the same).
func NewService(cfg ServiceConfig) (*Service, error) {
	if cfg.Paths.StateHome() == "" || cfg.Paths.LogsDir() == "" {
		return nil, fmt.Errorf("tui: paths resolve an empty state/logs directory")
	}
	if cfg.Config == nil {
		cfg.Config = config.DefaultConfig()
	}
	if cfg.Aliases == nil {
		cfg.Aliases = config.DefaultAliases()
	}
	return &Service{cfg: cfg, stores: store.NewManager(cfg.Paths), prober: hwdetect.NewProber()}, nil
}

// Paths returns the resolved XDG layout.
func (s *Service) Paths() config.Paths { return s.cfg.Paths }

// Stores returns the shared 1A store manager.
func (s *Service) Stores() *store.Manager { return s.stores }

// BuildInfo returns the version, commit and build date strings.
func (s *Service) BuildInfo() (version, commit, date string) {
	return s.cfg.Version, s.cfg.Commit, s.cfg.Date
}

// GetConfig returns a copy of the in-memory config document.
func (s *Service) GetConfig() config.Config {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return *s.cfg.Config
}

// GetAliases returns a copy of the in-memory aliases document.
func (s *Service) GetAliases() config.Aliases {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return *s.cfg.Aliases
}

// SaveConfig validates cfg, atomically writes config.toml and reloads the
// in-memory document on success.
func (s *Service) SaveConfig(cfg *config.Config) error {
	path := s.cfg.Paths.ConfigFile()
	if err := config.SaveConfig(path, cfg); err != nil {
		return err
	}
	s.mu.Lock()
	s.cfg.Config = cfg
	s.mu.Unlock()
	return nil
}

// ReloadConfig re-reads config.toml from disk into the in-memory document
// (falling back to defaults if absent) so external CLI edits appear on F5
// or tab refresh.
func (s *Service) ReloadConfig() error {
	cfg, err := config.LoadConfig(s.cfg.Paths.ConfigFile())
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.cfg.Config = cfg
	s.mu.Unlock()
	return nil
}

// ReloadAliases re-reads aliases.toml from disk into the in-memory document
// (empty document if absent) so external CLI edits appear on tab refresh.
func (s *Service) ReloadAliases() error {
	al, err := config.LoadAliases(s.cfg.Paths.AliasesFile())
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.cfg.Aliases = al
	s.mu.Unlock()
	return nil
}

// SetRegistryOverrides updates the session registry overrides (the
// --registry-url / --channel / --pubkey equivalents). Empty values never
// clobber existing ones.
func (s *Service) SetRegistryOverrides(registryURL, channel string, pubkeys []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if strings.TrimSpace(registryURL) != "" {
		s.cfg.RegistryURL = strings.TrimSpace(registryURL)
	}
	if strings.TrimSpace(channel) != "" {
		s.cfg.Channel = strings.TrimSpace(channel)
	}
	if len(pubkeys) > 0 {
		s.cfg.Pubkeys = append([]string(nil), pubkeys...)
	}
}

// ResolvedRegistryURL returns the effective registry base URL: the session
// override, else the configured value.
func (s *Service) ResolvedRegistryURL() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if strings.TrimSpace(s.cfg.RegistryURL) != "" {
		return strings.TrimSpace(s.cfg.RegistryURL)
	}
	return s.cfg.Config.Engine.RegistryURL
}

// ChannelOrDefault returns the effective registry channel: the session
// override, else the configured value, else "stable".
func (s *Service) ChannelOrDefault() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if c := strings.TrimSpace(s.cfg.Channel); c != "" {
		return c
	}
	if c := strings.TrimSpace(s.cfg.Config.Engine.Channel); c != "" {
		return c
	}
	return store.ChannelStable
}

// pubkeysSnapshot returns a copy of the session trusted public keys.
func (s *Service) pubkeysSnapshot() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return append([]string(nil), s.cfg.Pubkeys...)
}

// Secrets resolves the HF token and router API key from the configured
// environment variables. Secrets are NEVER printed or logged; use
// RedactedSecrets for display.
func (s *Service) Secrets() config.Secrets {
	s.mu.RLock()
	tokenEnv := s.cfg.Config.Download.TokenEnv
	keyEnv := s.cfg.Config.Router.APIKeyEnv
	s.mu.RUnlock()
	return config.ResolveSecrets(tokenEnv, keyEnv)
}

// RedactedSecrets describes secret presence without revealing values
// ("<set>" / "<unset>"). It is the only secret form the TUI renders.
func (s *Service) RedactedSecrets() map[string]string {
	return s.Secrets().Redacted()
}

// warn reports one non-fatal warning through the optional sink.
func (s *Service) warn(format string, args ...any) {
	if s.cfg.Warn != nil {
		s.cfg.Warn(format, args...)
	}
}

// ---------------------------------------------------------------------------
// Component factories (the CLI App owns the same composition).
// ---------------------------------------------------------------------------

// DownloadClient builds the verified transfer client with the configured
// HF token (sent only to the trusted Hub origin).
func (s *Service) DownloadClient() *download.Client {
	return &download.Client{
		Token:                 s.Secrets().HFToken,
		AllowInsecureLoopback: s.cfg.AllowInsecureLoopback,
	}
}

// HubClient builds the HF hub client with the configured endpoint and the
// resolved HF_TOKEN (origin-safe request path; the token is never printed).
func (s *Service) HubClient() (*aliases.HubClient, error) {
	s.mu.RLock()
	endpoint := s.cfg.Config.Download.HFEndpoint
	s.mu.RUnlock()
	hub, err := aliases.NewHubClient(endpoint, s.Secrets().HFToken)
	if err != nil {
		return nil, fmt.Errorf("tui: hub client: %w", err)
	}
	return hub, nil
}

// ModelManager builds the model store manager: alias expansion, Hub
// pinning and the verified downloader over the shared stores.
func (s *Service) ModelManager() (*modelstore.Manager, error) {
	hub, err := s.HubClient()
	if err != nil {
		return nil, err
	}
	s.mu.RLock()
	al := s.cfg.Aliases
	s.mu.RUnlock()
	return modelstore.NewManager(s.cfg.Paths, s.stores, aliases.NewResolver(al, hub), s.DownloadClient()), nil
}

// embeddedTrustedKeysPattern selects every trusted Minisign Ed25519 public
// key embedded in llmmanager.EmbeddedRegistryKeys (overlapping key rotation:
// docs/contracts/registry-schema.md §10).
const embeddedTrustedKeysPattern = "registry/keys/*.pub"

// embeddedTrustedKeys parses the production trusted Minisign public keys
// embedded in the binary from registry/keys/*.pub.
func embeddedTrustedKeys() []index.PublicKey {
	matches, err := fs.Glob(llmmanager.EmbeddedRegistryKeys, embeddedTrustedKeysPattern)
	if err != nil {
		panic(fmt.Sprintf("tui: glob embedded public keys (%s): %v", embeddedTrustedKeysPattern, err))
	}
	if len(matches) == 0 {
		return nil
	}
	sort.Strings(matches)
	keys := make([]index.PublicKey, 0, len(matches))
	for _, path := range matches {
		data, rerr := fs.ReadFile(llmmanager.EmbeddedRegistryKeys, path)
		if rerr != nil {
			panic(fmt.Sprintf("tui: read embedded public key %s: %v", path, rerr))
		}
		k, perr := index.ParsePublicKey(data)
		if perr != nil {
			panic(fmt.Sprintf("tui: parse embedded public key %s: %v", path, perr))
		}
		keys = append(keys, k)
	}
	return keys
}

// EmbeddedPubkeyCount returns the number of production Minisign public keys
// embedded in this binary (0 when DisableEmbeddedKeys is set).
func (s *Service) EmbeddedPubkeyCount() int {
	if s.cfg.DisableEmbeddedKeys {
		return 0
	}
	return len(embeddedTrustedKeys())
}

// TrustedKeys resolves the trusted Minisign public key set, matching the
// CLI's exact precedence order: session --pubkey overrides, then
// LLMMGR_TRUSTED_PUBKEY, then the embedded production keys from
// registry/keys/*.pub (unless DisableEmbeddedKeys is set for hermetic
// tests). Malformed keys are rejected loudly.
func (s *Service) TrustedKeys() ([]index.PublicKey, error) {
	s.mu.RLock()
	pubkeys := append([]string(nil), s.cfg.Pubkeys...)
	disableEmbedded := s.cfg.DisableEmbeddedKeys
	s.mu.RUnlock()
	var keys []index.PublicKey
	appendKey := func(raw string) error {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			return nil
		}
		data := []byte(raw)
		if st, err := os.Stat(raw); err == nil && !st.IsDir() {
			b, rerr := os.ReadFile(raw)
			if rerr != nil {
				return fmt.Errorf("tui: read public key file %s: %w", raw, rerr)
			}
			data = b
		}
		k, err := index.ParsePublicKey(data)
		if err != nil {
			return fmt.Errorf("tui: parse public key: %w", err)
		}
		keys = append(keys, k)
		return nil
	}
	for _, p := range pubkeys {
		if err := appendKey(p); err != nil {
			return nil, err
		}
	}
	if env := strings.TrimSpace(os.Getenv("LLMMGR_TRUSTED_PUBKEY")); env != "" {
		if err := appendKey(env); err != nil {
			return nil, err
		}
	}
	if !disableEmbedded {
		keys = append(keys, embeddedTrustedKeys()...)
	}
	return keys, nil
}

// IndexClient builds the signed registry index client over the shared
// store manager with the resolved trusted keys.
func (s *Service) IndexClient() (*index.Client, error) {
	keys, err := s.TrustedKeys()
	if err != nil {
		return nil, err
	}
	c := index.NewClient(s.cfg.Paths, s.stores, s.ResolvedRegistryURL(), keys)
	c.AllowInsecureLoopback = s.cfg.AllowInsecureLoopback
	return c, nil
}

// Installer builds the verified engine installer over the index client and
// the transfer client.
func (s *Service) Installer() (*installer.Installer, error) {
	idx, err := s.IndexClient()
	if err != nil {
		return nil, err
	}
	return &installer.Installer{
		Paths:     s.cfg.Paths,
		Stores:    s.stores,
		Index:     idx,
		Downloads: s.DownloadClient(),
	}, nil
}

// AdapterRegistry builds the adapter registry with the llama-server,
// ik-llama-server and mistral.rs adapters registered (the same registry
// the CLI serves).
func (s *Service) AdapterRegistry() *adapters.Registry {
	reg := adapters.NewRegistry()
	if err := llama.NewAdapter(nil).Register(reg); err != nil {
		panic(fmt.Sprintf("tui: register llama adapter: %v", err))
	}
	if err := ikllama.NewAdapter(nil).Register(reg); err != nil {
		panic(fmt.Sprintf("tui: register ik-llama-server adapter: %v", err))
	}
	if err := mistralrs.NewAdapter(nil).Register(reg); err != nil {
		panic(fmt.Sprintf("tui: register mistralrs adapter: %v", err))
	}
	return reg
}

// NewSupervisor builds a supervisor over the shared stores with the given
// state-change callback (the RuntimeManager wires the TUI event channel).
func (s *Service) NewSupervisor(onState func(adapters.StateEvent)) (*supervisor.Supervisor, error) {
	return s.NewSupervisorWithTimeout(0, onState)
}

// NewSupervisorWithTimeout builds a supervisor with an explicit startup
// readiness timeout (0 selects supervisor.DefaultStartupTimeout).
func (s *Service) NewSupervisorWithTimeout(startupTimeout time.Duration, onState func(adapters.StateEvent)) (*supervisor.Supervisor, error) {
	return supervisor.NewSupervisor(supervisor.Config{
		Paths:          s.cfg.Paths,
		Store:          s.stores,
		Registry:       s.AdapterRegistry(),
		StartupTimeout: startupTimeout,
		OnStateChange:  onState,
	})
}

// DetectHardware probes the host hardware snapshot (ARCHITECTURE.md §8)
// through the shared cached prober.
func (s *Service) DetectHardware(ctx context.Context) (hwdetect.Snapshot, error) {
	return s.prober.Detect(ctx)
}
