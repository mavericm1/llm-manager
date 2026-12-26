package main

import (
	"context"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/signal"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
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

// App is the shared wiring of every llmmgr subcommand (workstream 1L):
// the XDG paths, the loaded configuration and aliases, the I/O streams
// (swapped in tests), the build information and the lazy component
// factories (store manager, registry index client, verified installer,
// model manager, adapter registry, supervisor).
//
// The CLI owns composition only: every behavior lives in the frozen
// internal packages (ARCHITECTURE.md §10); this package adds flags,
// printing and process lifecycle.
type App struct {
	// Paths is the resolved XDG layout with the config.toml [paths]
	// storage overrides applied (the effective layout every component
	// uses). BasePaths() returns the un-overridden XDG base.
	Paths config.Paths
	// basePaths is the resolved XDG layout WITHOUT config.toml path
	// overrides. It exists so reloading the config (and the TUI, which
	// re-applies overrides from a freshly saved config.toml) never loses
	// the XDG defaults when an override is cleared.
	basePaths config.Paths
	// Config is the loaded config.toml (defaults applied).
	Config *config.Config
	// Aliases is the loaded aliases.toml (empty document when absent).
	Aliases *config.Aliases
	// ExternalEngines is the last successfully loaded external-engines.toml
	// document (empty schema-1 config when absent). Guarded by extMu for
	// concurrent SIGHUP reloads during `llmmgr serve`.
	ExternalEngines *config.ExternalEnginesConfig
	// ExternalEnginesErr records a parse/validation error from loading
	// external-engines.toml so unrelated managed commands keep functioning
	// while external engine commands surface the error cleanly.
	ExternalEnginesErr error
	extMu              sync.RWMutex
	verificationFiles  atomic.Int64

	// Stdout, Stderr and Stdin are the process streams; tests redirect
	// them. Never print secrets (API keys, tokens) to any of them.
	Stdout io.Writer
	Stderr io.Writer
	Stdin  io.Reader

	// Version, Commit and Date are injected via -X ldflags by the Nix
	// build (flake.nix packages.llmmgr).
	Version string
	Commit  string
	Date    string

	// RegistryURL overrides config.Engine.RegistryURL (--registry-url).
	RegistryURL string
	// Channel overrides config.Engine.Channel (--channel).
	Channel string
	// Pubkeys are trusted Minisign public keys supplied via --pubkey
	// (repeatable). Each value is either a path to a 2-line public key
	// file or the inline key content itself.
	Pubkeys []string

	// AllowInsecureLoopback permits plaintext HTTP to loopback hosts for
	// the registry index and archive downloads. It is set ONLY by tests
	// that run local fixture servers; production never sets it.
	AllowInsecureLoopback bool

	// ctxOverride, when non-nil, replaces the signal-derived context that
	// long-running commands (run, serve) block on. Tests inject a
	// cancellable context here to drive clean shutdown deterministically;
	// production leaves it nil and relies on SIGINT/SIGTERM.
	ctxOverride context.Context

	// loaderOverride, when non-nil, replaces the supervisor-backed
	// workload loader for `bench`. Tests inject a fake.Loader here to
	// exercise the server-API benchmark path hermetically; production
	// leaves it nil (the 1M supervisor is the loader).
	loaderOverride adapters.WorkloadLoader

	// RecipesFS overrides the recipe catalog filesystem used by the
	// cold-start auto-install of matching embedded prebuilt-upstream
	// engines. nil (production) selects the catalog EMBEDDED in this
	// binary (llmmanager.EmbeddedRecipes); tests inject a synthetic
	// fs.FS to drive the selection hermetically.
	RecipesFS fs.FS

	// RecipesRoot is the catalog root inside RecipesFS (the directory
	// DiscoverRecipes walks). Empty selects the default "recipes" root
	// (the //go:embed prefix of the embedded catalog).
	RecipesRoot string

	// DisableEmbeddedAutoInstall turns OFF the cold-start auto-install of
	// a matching embedded prebuilt-upstream recipe. `run` leaves it false
	// (auto-install on); it exists for tests and for operators who want
	// the strict "never download implicitly" behaviour. serve NEVER
	// auto-installs regardless (its AllowAcquire is false).
	DisableEmbeddedAutoInstall bool

	// DisableEmbeddedKeys omits the production public keys embedded in
	// registry/keys/*.pub from TrustedKeys(). Production always leaves it
	// false; unit tests set it true so hermetic test Apps never dial the
	// live registry or depend on whether a production key is provisioned.
	DisableEmbeddedKeys bool

	// stores is the lazily built 1A store manager (shared by all
	// components so every command sees one consistent state view).
	stores *store.Manager
	// prober is the lazily built hardware prober shared across subcommand
	// steps so the 10-second snapshot cache is actually reused.
	prober *hwdetect.Prober
}

// newApp builds the App from the process environment: default XDG paths,
// loaded config.toml and aliases.toml, and the standard streams.
func newApp() (*App, error) {
	base := config.DefaultPaths()
	a := &App{
		Paths:     base,
		basePaths: base,
		Stdout:    os.Stdout,
		Stderr:    os.Stderr,
		Stdin:     os.Stdin,
		Version:   version,
		Commit:    commit,
		Date:      date,
	}
	if err := a.loadConfig(); err != nil {
		return nil, err
	}
	return a, nil
}

// loadConfig (re)loads config.toml, aliases.toml, and external-engines.toml
// from the current paths. A missing file yields the documented defaults;
// invalid config.toml or aliases.toml files are rejected loudly. An invalid
// external-engines.toml is recorded in ExternalEnginesErr without failing
// initialization so unrelated managed commands continue working. The
// config.toml [paths] storage overrides are applied on top of the XDG base
// layout (Paths becomes the effective layout); reloading never loses the XDG
// defaults because the base is kept separately.
func (a *App) loadConfig() error {
	if a.basePaths.ConfigHome() == "" {
		// Manually constructed App (tests): Paths IS the base layout.
		a.basePaths = a.Paths
	}
	cfg, err := config.LoadConfig(a.basePaths.ConfigFile())
	if err != nil {
		return err
	}
	a.Config = cfg
	al, err := config.LoadAliases(a.basePaths.AliasesFile())
	if err != nil {
		return err
	}
	a.Aliases = al
	a.Paths = a.basePaths.ApplyOverrides(cfg.Paths)

	extCfg, extErr := config.LoadExternalEngines(a.BasePaths().ExternalEnginesFile())
	if extErr != nil {
		a.extMu.Lock()
		if a.ExternalEngines == nil {
			empty := config.DefaultExternalEnginesConfig()
			a.ExternalEngines = &empty
		}
		a.ExternalEnginesErr = extErr
		a.extMu.Unlock()
	} else {
		a.setExternalEnginesSnapshot(extCfg)
	}
	return nil
}

// ReloadExternalEngines re-reads and validates external-engines.toml from disk.
// On validation or parse failure, the previously loaded valid ExternalEngines
// configuration is preserved untouched and the error is returned.
func (a *App) ReloadExternalEngines() error {
	cfg, err := config.LoadExternalEngines(a.BasePaths().ExternalEnginesFile())
	if err != nil {
		a.recordExternalEnginesError(err)
		return err
	}
	a.setExternalEnginesSnapshot(cfg)
	return nil
}

func (a *App) setExternalEnginesSnapshot(cfg config.ExternalEnginesConfig) {
	cloned := cloneExternalEnginesConfig(cfg)
	a.extMu.Lock()
	a.ExternalEngines = &cloned
	a.ExternalEnginesErr = nil
	a.extMu.Unlock()
}

func (a *App) recordExternalEnginesError(err error) {
	a.extMu.Lock()
	a.ExternalEnginesErr = err
	a.extMu.Unlock()
}

// ExternalEnginesSnapshot returns a deep-cloned copy of the currently active
// validated external engine configuration (or an empty default when none is loaded).
func (a *App) ExternalEnginesSnapshot() config.ExternalEnginesConfig {
	a.extMu.RLock()
	ext := a.ExternalEngines
	a.extMu.RUnlock()
	if ext == nil {
		return config.DefaultExternalEnginesConfig()
	}
	return cloneExternalEnginesConfig(*ext)
}

func cloneExternalEnginesConfig(cfg config.ExternalEnginesConfig) config.ExternalEnginesConfig {
	out := config.ExternalEnginesConfig{
		Schema:  cfg.Schema,
		Engines: make(map[string]config.ExternalEngineConfig, len(cfg.Engines)),
	}
	for name, def := range cfg.Engines {
		out.Engines[name] = cloneExternalEngineConfig(def)
	}
	return out
}

func cloneExternalEngineConfig(def config.ExternalEngineConfig) config.ExternalEngineConfig {
	out := def
	if def.Enabled != nil {
		v := *def.Enabled
		out.Enabled = &v
	}
	out.Formats = slices.Clone(def.Formats)
	out.Args = slices.Clone(def.Args)
	if len(def.OptionalArgs) > 0 {
		out.OptionalArgs = make([]config.ExternalOptionalArgGroup, len(def.OptionalArgs))
		for i, grp := range def.OptionalArgs {
			out.OptionalArgs[i] = config.ExternalOptionalArgGroup{
				When: grp.When,
				Args: slices.Clone(grp.Args),
			}
		}
	}
	if def.Defaults.GPULayers != nil {
		v := *def.Defaults.GPULayers
		out.Defaults.GPULayers = &v
	}
	out.Health.ReadyStatus = slices.Clone(def.Health.ReadyStatus)
	out.Health.LoadingStatus = slices.Clone(def.Health.LoadingStatus)
	if len(def.Environment) > 0 {
		out.Environment = make(map[string]string, len(def.Environment))
		for k, v := range def.Environment {
			out.Environment[k] = v
		}
	}
	if def.Resources.GPUIndex != nil {
		v := *def.Resources.GPUIndex
		out.Resources.GPUIndex = &v
	}
	if def.Resources.Exclusive != nil {
		v := *def.Resources.Exclusive
		out.Resources.Exclusive = &v
	}
	return out
}

// BasePaths returns the resolved XDG layout WITHOUT the config.toml
// [paths] storage overrides (Paths carries the effective layout). Apps
// built manually in tests (without newApp) fall back to Paths.
func (a *App) BasePaths() config.Paths {
	if a.basePaths.ConfigHome() == "" {
		return a.Paths
	}
	return a.basePaths
}

// Stores returns the shared store manager, building it on first use.
func (a *App) Stores() *store.Manager {
	if a.stores == nil {
		a.stores = store.NewManager(a.Paths)
	}
	return a.stores
}

// Prober returns the shared cached hardware prober, building it on first use.
func (a *App) Prober() *hwdetect.Prober {
	if a.prober == nil {
		a.prober = hwdetect.NewProber()
	}
	return a.prober
}

// Secrets resolves the HF token and router API key from the configured
// environment variables (config.ResolveSecrets). Secrets are never
// printed or logged.
func (a *App) Secrets() config.Secrets {
	return config.ResolveSecrets(a.Config.Download.TokenEnv, a.Config.Router.APIKeyEnv)
}

// ResolvedRegistryURL returns the effective registry base URL: the
// --registry-url override, else the configured value.
func (a *App) ResolvedRegistryURL() string {
	if strings.TrimSpace(a.RegistryURL) != "" {
		return strings.TrimSpace(a.RegistryURL)
	}
	return a.Config.Engine.RegistryURL
}

// ChannelOrDefault returns the effective registry channel: the --channel
// override, else the configured value, else "stable".
func (a *App) ChannelOrDefault() string {
	if c := strings.TrimSpace(a.Channel); c != "" {
		return c
	}
	if c := strings.TrimSpace(a.Config.Engine.Channel); c != "" {
		return c
	}
	return store.ChannelStable
}

const embeddedTrustedKeysPattern = internalapp.EmbeddedTrustedKeysPattern

func parseEmbeddedTrustedKeys(fsys fs.FS, pattern string) ([]index.PublicKey, error) {
	return internalapp.ParseEmbeddedTrustedKeys(fsys, pattern)
}

func embeddedTrustedKeys() []index.PublicKey {
	return internalapp.EmbeddedTrustedKeys()
}

// TrustedKeys resolves the trusted Minisign public key set.
func (a *App) TrustedKeys() ([]index.PublicKey, error) {
	return internalapp.ResolveTrustedKeys(a.Pubkeys, a.DisableEmbeddedKeys)
}

// IndexClient builds the signed registry index client over the shared
// store manager with the resolved trusted keys.
func (a *App) IndexClient() (*index.Client, error) {
	keys, err := a.TrustedKeys()
	if err != nil {
		return nil, err
	}
	c := index.NewClient(a.Paths, a.Stores(), a.ResolvedRegistryURL(), keys)
	c.AllowInsecureLoopback = a.AllowInsecureLoopback
	return c, nil
}

// DownloadClient builds the verified transfer client with the configured
// HF token (sent only to the trusted Hub origin).
func (a *App) DownloadClient() *download.Client {
	return &download.Client{
		Token:                 a.Secrets().HFToken,
		AllowInsecureLoopback: a.AllowInsecureLoopback,
	}
}

// ModelManager builds the 1C/1D-backed model manager: alias expansion,
// Hub pinning and the verified downloader.
func (a *App) ModelManager() (*modelstore.Manager, error) {
	secrets := a.Secrets()
	hub, err := aliases.NewHubClient(a.Config.Download.HFEndpoint, secrets.HFToken)
	if err != nil {
		return nil, fmt.Errorf("llmmgr: hub client: %w", err)
	}
	mgr := modelstore.NewManager(a.Paths, a.Stores(), aliases.NewResolver(a.Aliases, hub), a.DownloadClient())
	mgr.SetMaxConcurrent(a.Config.Download.Concurrent)
	return a.withVerificationProgress(mgr), nil
}

// Installer builds the verified engine installer over the index client
// and the transfer client.
func (a *App) Installer() (*installer.Installer, error) {
	idx, err := a.IndexClient()
	if err != nil {
		return nil, err
	}
	return &installer.Installer{
		Paths:     a.Paths,
		Stores:    a.Stores(),
		Index:     idx,
		Downloads: a.DownloadClient(),
	}, nil
}

// AdapterRegistry builds the compiled-in adapter registry augmented with
// immutable external engine adapters from the active external-engines.toml.
func (a *App) AdapterRegistry() *adapters.Registry {
	return internalapp.AdapterRegistryWithExternal(a.ExternalEnginesSnapshot())
}

// Supervisor builds the engine process supervisor with default timeouts
// (ARCHITECTURE.md §7).
func (a *App) Supervisor() (*supervisor.Supervisor, error) {
	return a.SupervisorWithOptions(0, nil)
}

// SupervisorWithTimeout builds the engine process supervisor with a startup
// readiness timeout (0 selects supervisor.DefaultStartupTimeout) and optional
// supervisor options (such as supervisor.WithExplicitStartupTimeout).
func (a *App) SupervisorWithTimeout(startupTimeout time.Duration, opts ...supervisor.Option) (*supervisor.Supervisor, error) {
	return a.SupervisorWithOptions(startupTimeout, nil, opts...)
}

// SupervisorWithOptions builds the engine process supervisor with optional
// startup timeout, explicit adapter registry (defaulting to a.AdapterRegistry()
// when nil), and functional supervisor options.
func (a *App) SupervisorWithOptions(startupTimeout time.Duration, reg *adapters.Registry, opts ...supervisor.Option) (*supervisor.Supervisor, error) {
	if reg == nil {
		reg = a.AdapterRegistry()
	}
	return supervisor.NewSupervisor(supervisor.Config{
		Paths:                  a.Paths,
		Store:                  a.Stores(),
		CheckLaunchModel:       a.workloads().CheckLaunchModel,
		CheckLaunchRevocations: installer.CheckLaunchRevocations,
		Registry:               reg,
		StartupTimeout:         startupTimeout,
	}, opts...)
}

// SignalContext returns a context canceled on SIGINT or SIGTERM plus its
// cancel function. Long-running commands (run, serve) block on it for
// clean shutdown (ARCHITECTURE.md §7: graceful shutdown on signals).
func SignalContext() (context.Context, context.CancelFunc) {
	return signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
}

// commandContext returns the context commands block on. When a test has
// injected a context (App.ctxOverride) it is returned as-is; otherwise a
// fresh signal-derived context is used. The returned cancel is a no-op for
// an injected context (the test owns its lifecycle).
func (a *App) commandContext() (context.Context, context.CancelFunc) {
	if a.ctxOverride != nil {
		return a.ctxOverride, func() {}
	}
	return SignalContext()
}
