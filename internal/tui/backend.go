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
	"path/filepath"
	"strings"
	"sync"
	"time"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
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
}

// Service is the TUI backend: every llmmgr operation the interface
// exposes, composed from the frozen internal packages with the exact same
// invariants as the CLI.
type Service struct {
	cfg            ServiceConfig
	stores         *store.Manager
	registryClock  func() time.Time // optional fixed time for signed test fixtures
	catalogPreview internalapp.CatalogPreview

	// Startup and background jobs can report diagnostics before the first
	// tick or while holding the configuration lock.
	pendingActivity struct {
		sync.Mutex
		lines   []string
		omitted int
	}

	// dlTracker is the shared live transfer registry every DownloadClient
	// reports into (the Downloads tab reads its snapshot for live progress,
	// pause/resume and cancel control).
	dlTracker *download.Tracker

	// basePaths is the XDG layout WITHOUT config.toml [paths] overrides;
	// paths is the EFFECTIVE layout (basePaths with cfg.Config.Paths
	// applied). Both are rebuilt together on SaveConfig/ReloadConfig so
	// clearing an override cleanly reverts to the XDG default; the store
	// manager is rebuilt when StateHome changes. Guarded by mu.
	basePaths config.Paths
	paths     config.Paths

	// prober is the SINGLE shared hardware prober (hwdetect.Prober caches
	// each snapshot for its TTL): every Service probe — the header badge,
	// the quant browser, the resolver, the serve ledger and every catalog
	// entry resolution — coalesces onto one probe instead of spawning one
	// nvidia-smi/vulkaninfo per catalog entry.
	prober *hwdetect.Prober

	// externalEngines holds the last valid parsed external-engines.toml
	// configuration (empty schema-v1 document if absent or never valid).
	// externalEnginesErr records the latest validation/read error when the
	// file on disk is invalid without blocking TUI startup. Guarded by mu.
	externalEngines    config.ExternalEnginesConfig
	externalEnginesErr error
	credentials        config.RouterCredentials
	credentialsErr     error

	// mu guards the mutable in-memory Config, Aliases, externalEngines,
	// path layouts and the store manager (SetAlias / SaveConfig /
	// ReloadConfig / ReloadExternalEngines rebuild them after an atomic save).
	mu sync.RWMutex
}

// NewService builds the TUI service over the given configuration. The
// shared store manager is built once so every view sees one consistent
// state view (the CLI App does the same). The config.toml [paths] storage
// overrides are applied on top of the XDG base layout immediately.
// Invalid external-engines.toml never fails TUI startup; the validation error
// is recorded for display in the Engines tab while preserving an empty valid
// external config.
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
	extCfg, extErr := config.LoadExternalEngines(cfg.Paths.ExternalEnginesFile())
	if extErr != nil {
		extCfg = config.DefaultExternalEnginesConfig()
	}
	effective := cfg.Paths.ApplyOverrides(cfg.Config.Paths)
	svc := &Service{
		cfg:                cfg,
		stores:             store.NewManager(effective),
		dlTracker:          download.NewTracker(),
		basePaths:          cfg.Paths,
		paths:              effective,
		prober:             hwdetect.NewProber(),
		externalEngines:    extCfg,
		externalEnginesErr: extErr,
	}
	svc.credentials, svc.credentialsErr = cfg.Paths.LoadCredentials()
	if extErr != nil {
		svc.warn("warning: external-engines.toml: %v", extErr)
	}
	return svc, nil
}

// Paths returns the EFFECTIVE XDG layout (the XDG base with the
// config.toml [paths] overrides applied).
func (s *Service) Paths() config.Paths { return s.effPaths() }

// BasePaths returns the XDG layout WITHOUT the config.toml [paths]
// overrides.
func (s *Service) BasePaths() config.Paths {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.basePaths
}

// effPaths returns the effective layout under the read lock.
func (s *Service) effPaths() config.Paths {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.paths
}

// Stores returns the shared 1A store manager (rebuilt whenever the
// effective StateHome changes).
func (s *Service) Stores() *store.Manager {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.stores
}

// applyConfigPaths stores cfg as the in-memory config document and
// recomputes the effective paths from the XDG base layout, rebuilding the
// store manager when StateHome changed. Callers hold s.mu.
func (s *Service) applyConfigPaths(cfg *config.Config) {
	oldState := s.paths.StateHome()
	s.cfg.Config = cfg
	s.paths = s.basePaths.ApplyOverrides(cfg.Paths)
	if s.paths.StateHome() != oldState {
		s.stores = store.NewManager(s.paths)
	}
}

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
// in-memory document on success. The effective paths are recomputed from
// the XDG base layout (config.toml [paths] overrides), so editing or
// clearing a storage path takes effect immediately.
func (s *Service) SaveConfig(cfg *config.Config) error {
	// The config home is ALWAYS the XDG base (never overridable), so
	// config.toml stays locatable regardless of path overrides.
	path := s.cfg.Paths.ConfigFile()
	if err := config.SaveConfig(path, cfg); err != nil {
		return err
	}
	s.mu.Lock()
	s.applyConfigPaths(cfg)
	s.mu.Unlock()
	return nil
}

// ReloadConfig re-reads config.toml from disk into the in-memory document
// (falling back to defaults if absent) so external CLI edits appear on F5
// or tab refresh. The effective paths are recomputed as well.
func (s *Service) ReloadConfig() error {
	cfg, err := config.LoadConfig(s.cfg.Paths.ConfigFile())
	if err != nil {
		return err
	}
	saved, err := s.cfg.Paths.LoadCredentials()
	s.mu.Lock()
	s.applyConfigPaths(cfg)
	s.credentials, s.credentialsErr = saved, err
	s.mu.Unlock()
	return err
}

func (s *Service) savedCredentials() (config.RouterCredentials, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.credentials, s.credentialsErr
}

// saveRouterSettings writes the two documents separately. Check for stale
// edits before replacing credentials and report partial saves explicitly.
func (s *Service) saveRouterSettings(cfg *config.Config, saved, edited config.RouterCredentials) error {
	if saved == edited {
		return s.SaveConfig(cfg)
	}
	if err := cfg.Validate(); err != nil {
		return err
	}
	paths := s.Paths()
	if err := func() error {
		lockCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		lockFile, err := store.AcquireFileLock(lockCtx, filepath.Join(s.BasePaths().LocksDir(), "credentials.lock"), true)
		if err != nil {
			return fmt.Errorf("lock credentials: %w", err)
		}
		defer store.ReleaseFileLock(lockFile)
		current, err := paths.LoadCredentials()
		if err != nil {
			return err
		}
		if current != saved {
			return fmt.Errorf("credentials.toml changed · reopen the editor")
		}
		return paths.SaveCredentials(edited)
	}(); err != nil {
		return err
	}
	s.mu.Lock()
	s.credentials, s.credentialsErr = edited, nil
	s.mu.Unlock()
	if err := s.SaveConfig(cfg); err != nil {
		return fmt.Errorf("credentials saved but config.toml write failed: %w", err)
	}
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

func cloneExternalEnginesConfig(cfg config.ExternalEnginesConfig) config.ExternalEnginesConfig {
	cp := config.ExternalEnginesConfig{
		Schema:  cfg.Schema,
		Engines: make(map[string]config.ExternalEngineConfig, len(cfg.Engines)),
	}
	for k, v := range cfg.Engines {
		cp.Engines[k] = cloneExternalEngineConfig(v)
	}
	return cp
}

// ExternalEngines returns an immutable deep-cloned snapshot of the last valid
// parsed external-engines.toml configuration.
func (s *Service) ExternalEngines() config.ExternalEnginesConfig {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneExternalEnginesConfig(s.externalEngines)
}

// ExternalEnginesErr returns the latest validation/read error for
// external-engines.toml, or nil when the file is absent or valid.
func (s *Service) ExternalEnginesErr() error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.externalEnginesErr
}

// ReloadExternalEngines re-reads and validates external-engines.toml from disk.
// On success it atomically swaps the in-memory configuration and clears any
// previous error; on error it preserves the last valid configuration and
// records the validation error.
func (s *Service) ReloadExternalEngines() error {
	_, err := s.ReloadExternalEnginesSnapshot()
	return err
}

// ReloadExternalEnginesSnapshot re-reads and validates external-engines.toml
// from disk, swaps the cached snapshot on success (preserving the last valid
// configuration on error), and returns a single immutable snapshot for the
// caller to reuse across catalog resolution and registry updates.
func (s *Service) ReloadExternalEnginesSnapshot() (config.ExternalEnginesConfig, error) {
	extCfg, err := s.readExternalEngines()
	if err == nil {
		s.commitExternalEngines(extCfg)
	}
	return extCfg, err
}

// Stage a candidate without changing the active snapshot on disk read or
// subsequent catalog failure. Callers can fall back to the last good value.
func (s *Service) readExternalEngines() (config.ExternalEnginesConfig, error) {
	extCfg, err := config.LoadExternalEngines(s.BasePaths().ExternalEnginesFile())
	if err != nil {
		s.mu.Lock()
		defer s.mu.Unlock()
		s.externalEnginesErr = err
		return cloneExternalEnginesConfig(s.externalEngines), err
	}
	return extCfg, nil
}

func (s *Service) commitExternalEngines(extCfg config.ExternalEnginesConfig) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.externalEngines = cloneExternalEnginesConfig(extCfg)
	s.externalEnginesErr = nil
}

// SetRegistryOverrides replaces all session overrides. Empty fields restore
// the configured URL and channel, or remove the additional public keys.
func (s *Service) SetRegistryOverrides(registryURL, channel string, pubkeys []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cfg.RegistryURL = strings.TrimSpace(registryURL)
	s.cfg.Channel = strings.TrimSpace(channel)
	s.cfg.Pubkeys = append([]string(nil), pubkeys...)
}

// Keep inherited defaults out of the editor and detached command flags.
func (s *Service) registryOverrides() (registryURL, channel string, pubkeys []string) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return strings.TrimSpace(s.cfg.RegistryURL), strings.TrimSpace(s.cfg.Channel), append([]string(nil), s.cfg.Pubkeys...)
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
	_, _, keys := s.registryOverrides()
	return keys
}

// Secrets resolves runtime credentials. Only display RedactedSecrets.
func (s *Service) Secrets() config.Secrets {
	cfg := s.GetConfig()
	saved, _ := s.savedCredentials()
	secrets := config.ResolveSecrets(cfg.Download.TokenEnv, cfg.Router.APIKeyEnv)
	secrets.RouterAPIKey = saved.Resolve(cfg.Router, "", "").APIKey
	return secrets
}

// RedactedSecrets describes secret presence without revealing values
// ("<set>" / "<unset>"). It is the only secret form the TUI renders.
func (s *Service) RedactedSecrets() map[string]string {
	return s.Secrets().Redacted()
}

// Some shared CLI services already supply the warning prefix.
func (s *Service) warn(format string, args ...any) {
	s.recordActivity("warning: "+strings.TrimPrefix(format, "warning: "), args...)
}

// Keep the newest messages so a burst of progress cannot hide a later
// failure. Producers never wait for the event loop to consume a message.
func (s *Service) recordActivity(format string, args ...any) {
	line := fmt.Sprintf(format, args...)
	q := &s.pendingActivity
	q.Lock()
	defer q.Unlock()
	if len(q.lines) == activityLimit {
		q.lines[0] = ""
		q.lines = q.lines[1:]
		q.omitted++
	}
	q.lines = append(q.lines, line)
}

// ---------------------------------------------------------------------------
// Component factories (the CLI App owns the same composition).
// ---------------------------------------------------------------------------

// DownloadClient builds the verified transfer client with the configured
// HF token (sent only to the trusted Hub origin). Every client reports into
// the shared transfer tracker (DownloadTracker).
func (s *Service) DownloadClient() *download.Client {
	return &download.Client{
		Token:                 s.Secrets().HFToken,
		AllowInsecureLoopback: s.cfg.AllowInsecureLoopback,
		Tracker:               s.dlTracker,
	}
}

// DownloadTracker returns the shared live transfer tracker: the snapshot of
// in-flight transfers the Downloads tab reads for pause/resume/stop control.
func (s *Service) DownloadTracker() *download.Tracker { return s.dlTracker }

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
	s.mu.RLock()
	al := s.cfg.Aliases
	paths := s.paths
	cfg := s.cfg.Config.Download
	s.mu.RUnlock()
	resolver := aliases.NewStoreResolver(al, cfg.HFEndpoint, s.Secrets().HFToken)
	mgr := modelstore.NewManager(paths, s.Stores(), resolver, s.DownloadClient())
	mgr.SetMaxConcurrent(cfg.Concurrent)
	mgr.OnVerification = func(reason string, total int64) func(int64) {
		s.recordActivity("verifying imported file (%s, %s)", humanBytesSimple(total), reason)
		return nil
	}
	mgr.OnCacheWarning = func(reason string) {
		s.warn("imported model verification: %s", reason)
	}
	return mgr, nil
}

// EmbeddedPubkeyCount returns the number of production Minisign public keys
// embedded in this binary (0 when DisableEmbeddedKeys is set).
func (s *Service) EmbeddedPubkeyCount() int {
	if s.cfg.DisableEmbeddedKeys {
		return 0
	}
	return len(internalapp.EmbeddedTrustedKeys())
}

// TrustedKeys resolves the trusted Minisign public key set.
func (s *Service) TrustedKeys() ([]index.PublicKey, error) {
	s.mu.RLock()
	pubkeys := append([]string(nil), s.cfg.Pubkeys...)
	disableEmbedded := s.cfg.DisableEmbeddedKeys
	s.mu.RUnlock()
	return internalapp.ResolveTrustedKeys(pubkeys, disableEmbedded)
}

// IndexClient builds the signed registry index client over the shared
// store manager with the resolved trusted keys.
func (s *Service) IndexClient() (*index.Client, error) {
	keys, err := s.TrustedKeys()
	if err != nil {
		return nil, err
	}
	c := index.NewClient(s.effPaths(), s.Stores(), s.ResolvedRegistryURL(), keys)
	if s.registryClock != nil {
		c.Clock = s.registryClock
	}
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
		Paths:     s.effPaths(),
		Stores:    s.Stores(),
		Index:     idx,
		Downloads: s.DownloadClient(),
	}, nil
}

// AdapterRegistry builds the compiled-in adapter registry augmented with any
// enabled, valid user-managed external engines from external-engines.toml.
func (s *Service) AdapterRegistry() *adapters.Registry {
	return s.AdapterRegistryForExternal(s.ExternalEngines())
}

// AdapterRegistryForExternal builds the compiled-in adapter registry augmented
// with enabled, valid user-managed external engines from a single immutable
// snapshot of external-engines.toml.
func (s *Service) AdapterRegistryForExternal(extCfg config.ExternalEnginesConfig) *adapters.Registry {
	return internalapp.AdapterRegistryWithExternal(extCfg)
}

// NewSupervisor builds a supervisor over the shared stores with the given
// state-change callback (the RuntimeManager wires the TUI event channel).
func (s *Service) NewSupervisor(onState func(adapters.StateEvent)) (*supervisor.Supervisor, error) {
	return s.NewSupervisorWithTimeout(0, onState)
}

// NewSupervisorWithTimeout builds a supervisor with an explicit startup
// readiness timeout (0 selects supervisor.DefaultStartupTimeout without
// overriding per-adapter defaults such as external health.startup_timeout).
func (s *Service) NewSupervisorWithTimeout(startupTimeout time.Duration, onState func(adapters.StateEvent)) (*supervisor.Supervisor, error) {
	var opts []supervisor.Option
	if startupTimeout > 0 {
		opts = append(opts, supervisor.WithExplicitStartupTimeout(startupTimeout))
	}
	return s.newSupervisor(s.AdapterRegistry(), startupTimeout, onState, opts...)
}

// Use the same launch-time trust check for runs, benchmarks and router
// starts, including supervisors created for a custom startup timeout.
func (s *Service) newSupervisor(reg *adapters.Registry, startupTimeout time.Duration, onState func(adapters.StateEvent), opts ...supervisor.Option) (*supervisor.Supervisor, error) {
	return supervisor.NewSupervisor(supervisor.Config{
		Paths:                  s.effPaths(),
		Store:                  s.Stores(),
		CheckLaunchModel:       s.workloadsWithExternal(nil).CheckLaunchModel,
		CheckLaunchRevocations: installer.CheckLaunchRevocations,
		Registry:               reg,
		StartupTimeout:         startupTimeout,
		OnStateChange:          onState,
	}, opts...)
}

// DetectHardware probes the host hardware snapshot (ARCHITECTURE.md §8)
// through the shared cached prober.
func (s *Service) DetectHardware(ctx context.Context) (hwdetect.Snapshot, error) {
	return s.prober.Detect(ctx)
}
