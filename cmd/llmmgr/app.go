package main

import (
	"context"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/signal"
	"sort"
	"strings"
	"syscall"
	"time"

	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/ikllama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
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

// loadConfig (re)loads config.toml and aliases.toml from the current
// paths. A missing file yields the documented defaults; invalid files are
// rejected loudly. The config.toml [paths] storage overrides are applied
// on top of the XDG base layout (Paths becomes the effective layout);
// reloading never loses the XDG defaults because the base is kept
// separately.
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
	return nil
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

// embeddedTrustedKeysPattern is the glob inside EmbeddedRegistryKeys that
// selects every trusted Minisign Ed25519 public key embedded in llmmgr
// (overlapping key rotation: docs/contracts/registry-schema.md §10).
const embeddedTrustedKeysPattern = "registry/keys/*.pub"

// parseEmbeddedTrustedKeys parses every Minisign Ed25519 public key file
// matching pattern inside fsys in deterministic lexical path order. An
// empty match set returns nil (fail closed); a malformed .pub file returns
// an error.
func parseEmbeddedTrustedKeys(fsys fs.FS, pattern string) ([]index.PublicKey, error) {
	matches, err := fs.Glob(fsys, pattern)
	if err != nil {
		return nil, fmt.Errorf("llmmgr: glob embedded public keys (%s): %w", pattern, err)
	}
	if len(matches) == 0 {
		return nil, nil
	}
	sort.Strings(matches)
	keys := make([]index.PublicKey, 0, len(matches))
	for _, path := range matches {
		data, rerr := fs.ReadFile(fsys, path)
		if rerr != nil {
			return nil, fmt.Errorf("llmmgr: read embedded public key %s: %w", path, rerr)
		}
		k, perr := index.ParsePublicKey(data)
		if perr != nil {
			return nil, fmt.Errorf("llmmgr: parse embedded public key %s: %w", path, perr)
		}
		keys = append(keys, k)
	}
	return keys, nil
}

// embeddedTrustedKeys returns the production trusted Minisign public keys
// embedded in the binary from registry/keys/*.pub (ARCHITECTURE.md §6 step
// 1: "Embed trusted Ed25519 public keys in llmmgr").
//
// When no .pub file has been provisioned yet, this returns nil and fails
// closed (operators must supply --pubkey or LLMMGR_TRUSTED_PUBKEY). Once
// registry/keys/release-trusted.pub (and any overlapping rotation *.pub
// files) are committed, they are automatically embedded and verified here.
func embeddedTrustedKeys() []index.PublicKey {
	keys, err := parseEmbeddedTrustedKeys(llmmanager.EmbeddedRegistryKeys, embeddedTrustedKeysPattern)
	if err != nil {
		// Unreachable unless a malformed .pub file is committed to
		// registry/keys/; panic loudly rather than silently dropping trust.
		panic(err.Error())
	}
	return keys
}

// TrustedKeys resolves the trusted Minisign public key set, in precedence
// order: --pubkey flags, then the LLMMGR_TRUSTED_PUBKEY environment
// variable (a key file path or inline key content), then the embedded
// production keys from registry/keys/*.pub (unless DisableEmbeddedKeys is
// set for hermetic tests). Every value is parsed with index.ParsePublicKey;
// malformed keys are rejected loudly.
func (a *App) TrustedKeys() ([]index.PublicKey, error) {
	var keys []index.PublicKey
	appendKey := func(raw string) error {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			return nil
		}
		data := []byte(raw)
		// A value that names an existing readable file is the key file;
		// anything else is interpreted as inline key content.
		if st, err := os.Stat(raw); err == nil && !st.IsDir() {
			b, rerr := os.ReadFile(raw)
			if rerr != nil {
				return fmt.Errorf("llmmgr: read public key file %s: %w", raw, rerr)
			}
			data = b
		}
		k, err := index.ParsePublicKey(data)
		if err != nil {
			return fmt.Errorf("llmmgr: parse public key: %w", err)
		}
		keys = append(keys, k)
		return nil
	}
	for _, p := range a.Pubkeys {
		if err := appendKey(p); err != nil {
			return nil, err
		}
	}
	if env := strings.TrimSpace(os.Getenv("LLMMGR_TRUSTED_PUBKEY")); env != "" {
		if err := appendKey(env); err != nil {
			return nil, err
		}
	}
	if !a.DisableEmbeddedKeys {
		keys = append(keys, embeddedTrustedKeys()...)
	}
	return keys, nil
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
	return mgr, nil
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

// AdapterRegistry builds the adapter registry with the v1 llama-server
// adapter, the experimental ik-llama-server adapter, the workstream 3B
// mistral.rs adapter AND the stable-diffusion.cpp sd-server adapter
// registered (ARCHITECTURE.md §7). mistral.rs is a separate engine family
// with its own adapter record (§5 P2 "Rust driver, safetensors set support
// and adapter conformance", §11 Phase 3 task 3B); sd-server is the
// diffusion engine family serving the OpenAI-compatible image endpoints:
// all adapters coexist side by side, resolved by (name, version).
func (a *App) AdapterRegistry() *adapters.Registry {
	reg := adapters.NewRegistry()
	// The adapters take no HTTP client at construction; the supervisor
	// owns process lifecycle. Registration cannot fail for the built-in
	// adapters, but the error is surfaced regardless.
	if err := llama.NewAdapter(nil).Register(reg); err != nil {
		// Unreachable for the built-in adapter; panic loudly rather
		// than serve a broken registry.
		panic(fmt.Sprintf("llmmgr: register llama adapter: %v", err))
	}
	if err := ikllama.NewAdapter(nil).Register(reg); err != nil {
		// Unreachable for the built-in adapter; panic loudly rather
		// than serve a broken registry.
		panic(fmt.Sprintf("llmmgr: register ik-llama-server adapter: %v", err))
	}
	if err := mistralrs.NewAdapter(nil).Register(reg); err != nil {
		// Unreachable for the built-in adapter; panic loudly rather
		// than serve a broken registry.
		panic(fmt.Sprintf("llmmgr: register mistralrs adapter: %v", err))
	}
	if err := sdcpp.NewAdapter(nil).Register(reg); err != nil {
		// Unreachable for the built-in adapter; panic loudly rather
		// than serve a broken registry.
		panic(fmt.Sprintf("llmmgr: register sd-server adapter: %v", err))
	}
	if err := reg.Register(vllm.Adapter{}); err != nil {
		panic(err)
	}
	if err := seppia.NewAdapter(nil).Register(reg); err != nil {
		// Unreachable for the built-in adapter; panic loudly rather
		// than serve a broken registry.
		panic(fmt.Sprintf("llmmgr: register seppia adapter: %v", err))
	}
	return reg
}

// Supervisor builds the engine process supervisor with default timeouts
// (ARCHITECTURE.md §7).
func (a *App) Supervisor() (*supervisor.Supervisor, error) {
	return a.SupervisorWithTimeout(0)
}

// SupervisorWithTimeout builds the engine process supervisor with an
// explicit startup readiness timeout (0 selects supervisor.DefaultStartupTimeout).
func (a *App) SupervisorWithTimeout(startupTimeout time.Duration) (*supervisor.Supervisor, error) {
	return supervisor.NewSupervisor(supervisor.Config{
		Paths:          a.Paths,
		Store:          a.Stores(),
		Registry:       a.AdapterRegistry(),
		StartupTimeout: startupTimeout,
	})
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
