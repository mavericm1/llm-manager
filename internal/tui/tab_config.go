package tui

// Config tab: the `version` information (version, commit, build date),
// the XDG path layout, the redacted secrets status, the interactive
// config.toml editor (every field, validated + atomic) and the session
// registry overrides (--registry-url / --channel / --pubkey equivalents).

import (
	"fmt"
	"net/url"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// refreshConfig reloads config.toml from disk so external CLI edits appear
// on tab switch / F5.
func (m *Model) refreshConfig() tea.Cmd {
	if err := m.svc.ReloadConfig(); err != nil {
		m.setStatusErr("config: %v", err)
	}
	return nil
}

// updateConfig routes the config tab keys.
func (m *Model) updateConfig(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "C":
		return m, m.routerConfigForm(true)
	case "c":
		return m, m.openClusterMonitor()
	case "e": // edit config.toml
		return m, m.openConfigForm()
	case "p": // edit storage paths (config.toml [paths] overrides)
		return m, m.openPathsForm()
	case "R": // session registry overrides
		return m, m.openRegistryOverrideForm()
	case "r": // refresh
		return m, m.refreshTab()
	}
	return m, nil
}

// openConfigForm edits every config.toml field (validated + atomic save).
func (m *Model) openConfigForm() tea.Cmd { return m.routerConfigForm(false) }

func clusterRoleField(c config.ClusterConfig) formField {
	roles := []string{string(config.ClusterRoleStandalone), string(config.ClusterRoleMaster), string(config.ClusterRoleWorker), string(config.ClusterRoleMesh)}
	role := newChoiceField("cluster.role", roles, slices.Index(roles, string(c.Role.Normalized())))
	role.optionLabels = []string{"standalone", "master", "worker · master URL in cluster.join", "mesh · comma-separated URLs in cluster.mesh_peers"}
	return role
}

func clusterFormFields(c config.ClusterConfig, joinHint string) []formField {
	join := newTextField("cluster.join", c.Join, joinHint)
	join.input.Placeholder = "Worker only · master URL"
	peers := newTextField("cluster.mesh_peers", "", "Other nodes only, e.g. http://a:8080,http://b:8080")
	peers.input.Placeholder = "Mesh only · comma-separated peer URLs"
	peers.input.CharLimit = 0
	peers.input.SetValue(c.MeshPeers)
	return []formField{
		clusterRoleField(c),
		newBoolField("cluster.prefix_worker_models", c.PrefixWorkerModels),
		newBoolField("cluster.replicate_on_busy", c.ReplicateOnBusy),
		join, peers,
	}
}

func clusterFromForm(values map[string]string, flags map[string]bool) config.ClusterConfig {
	c := config.ClusterConfig{Role: config.ClusterRole(values["cluster.role"]), PrefixWorkerModels: flags["cluster.prefix_worker_models"], ReplicateOnBusy: flags["cluster.replicate_on_busy"]}
	if c.Role == config.ClusterRoleMesh {
		c.MeshPeers = strings.TrimSpace(values["cluster.mesh_peers"])
	}
	if c.Role == config.ClusterRoleWorker {
		c.Join = strings.TrimSpace(values["cluster.join"])
	}
	return c
}

func validateClusterForm(values map[string]string) map[string]string {
	if err := clusterFromForm(values, nil).Validate(); err != nil {
		if values["cluster.role"] == "mesh" {
			return map[string]string{"cluster.mesh_peers": err.Error()}
		}
		return map[string]string{"cluster.join": err.Error()}
	}
	return nil
}

func credentialNote(cfg config.Config, saved config.RouterCredentials, f *formModal) string {
	host := cfg.Router.Bind
	var apiKey, token string
	if f != nil {
		role := f.findField("cluster.role")
		cfg.Cluster = config.ClusterConfig{Role: config.ClusterRole(role.options[role.idx])}
		if cfg.Cluster.Role == config.ClusterRoleMesh {
			cfg.Cluster.MeshPeers = f.findField("cluster.mesh_peers").text()
		}
		if cfg.Cluster.Role == config.ClusterRoleWorker {
			cfg.Cluster.Join = f.findField("cluster.join").text()
		}
		if bind := f.findField("router.bind"); bind != nil {
			host = bind.text()
			cfg.Router.APIKeyEnv = f.findField("router.api_key_env").text()
			saved = formCredentials(f)
		} else {
			if h := f.findField("host").text(); h != "" {
				host = h
			}
			apiKey, token = f.findField("api-key").text(), f.findField("cluster-token").text()
		}
	}
	c := saved.Resolve(cfg.Router, apiKey, token)
	cluster := router.ClusterConfig{Master: cfg.Cluster.Role == config.ClusterRoleMaster, MeshPeers: cfg.Cluster.MeshPeers, Join: cfg.Cluster.Join, Token: c.ClusterToken}
	var missing []string
	if router.ValidateBindPolicy(host, c.APIKey) != nil {
		missing = append(missing, "router API key")
	}
	networkRole := cfg.Cluster.Role.IsClustered() && !router.IsLoopbackHost(host)
	if (networkRole || cluster.NeedsToken(host)) && c.ClusterToken == "" {
		missing = append(missing, "cluster token")
	}
	if len(missing) > 0 {
		return "Warning: non-loopback requires " + strings.Join(missing, " and ")
	}
	if cfg.Cluster.Role.IsClustered() {
		if err := router.ValidateClusterToken(c.ClusterToken, c.APIKey); err != nil {
			return "Warning: " + err.Error()
		}
	}
	return fmt.Sprintf("Router API key set: %s · Cluster token set: %s", yesNo(c.APIKey != ""), yesNo(c.ClusterToken != ""))
}

func formCredentials(f *formModal) config.RouterCredentials {
	return config.RouterCredentials{APIKey: f.findField("router_api_key").text(), ClusterToken: f.findField("cluster_token").text()}
}

func (m *Model) savedCredentialNote(cfg config.Config) string {
	saved, err := m.svc.savedCredentials()
	if err != nil {
		return "Warning: check credentials.toml"
	}
	return credentialNote(cfg, saved, nil)
}

// Dashboard shortcuts can open either form without visiting the Config tab.
func (m *Model) routerFormSettings() (config.Config, config.RouterCredentials, bool) {
	if err := m.svc.ReloadConfig(); err != nil {
		m.setStatusErr("config: %v", err)
		return config.Config{}, config.RouterCredentials{}, false
	}
	saved, err := m.svc.savedCredentials()
	if err != nil {
		m.setStatusErr("credentials: %v", err)
		return config.Config{}, config.RouterCredentials{}, false
	}
	return m.svc.GetConfig(), saved, true
}

func (m *Model) routerConfigForm(routerOnly bool) tea.Cmd {
	cfg, saved, ok := m.routerFormSettings()
	if !ok {
		return nil
	}
	policyOpts := []string{"default", "single-first", "tensor-split", "cpu-only"}
	policyIdx := 0
	for i, opt := range policyOpts {
		if opt == cfg.Router.PlacementPolicy {
			policyIdx = i
			break
		}
	}
	f := &formModal{
		title:    "Edit config.toml (validated, atomic)",
		validate: validateClusterForm,
		note:     func(f *formModal) string { return credentialNote(cfg, saved, f) },
		fields: append(clusterFormFields(cfg.Cluster, "worker only · master URL, e.g. http://10.0.0.10:8080"),
			newTextField("router.bind", cfg.Router.Bind, "serve bind address, e.g. 127.0.0.1:8080"),
			newPasswordField("router_api_key", saved.APIKey, "credentials.toml · clear to remove · environment takes priority"),
			newPasswordField("cluster_token", saved.ClusterToken, "credentials.toml · shared by nodes · clear to remove"),
			newTextField("router.max_loaded", fmt.Sprintf("%d", cfg.Router.MaxLoaded), "concurrently resident models (>= 1)"),
			newTextField("router.idle_ttl_seconds", fmt.Sprintf("%d", cfg.Router.IdleTTLSeconds), "idle engine unload TTL in seconds"),
			newTextField("router.api_key_env", cfg.Router.APIKeyEnv, "environment variable holding the router API key"),
			newTextField("router.load_timeout_seconds", fmt.Sprintf("%d", cfg.Router.LoadTimeoutSeconds), fmt.Sprintf("engine readiness or free slot timeout in seconds (0 = default %ds)", router.DefaultLoadTimeout/time.Second)),
			newTextField("router.startup_timeout_seconds", fmt.Sprintf("%d", cfg.Router.StartupTimeoutSeconds), "engine startup readiness timeout in seconds (0 = default max(300s, load_timeout))"),
			newTextField("router.orphan_load_grace_seconds", fmt.Sprintf("%d", cfg.Router.OrphanLoadGraceSeconds), "keep orphaned cold load alive in seconds (0 = default 30s; <0 disables)"),
			newTextField("router.min_residency_seconds", fmt.Sprintf("%d", cfg.Router.MinResidencySeconds), "minimum resident time before switch in seconds (0 = default 10s)"),
			newTextField("router.max_queue", fmt.Sprintf("%d", cfg.Router.MaxQueue), "maximum queued waiters (0 = default 32)"),
			newTextField("router.max_body_mb", fmt.Sprintf("%d", cfg.Router.MaxBodyMB), "per-request body limit in MiB (0 = default 16)"),
			newChoiceField("router.placement_policy", policyOpts, policyIdx),
		),
		onSubmit: func(m *Model, values map[string]string, flags map[string]bool, _ map[string]int) tea.Cmd {
			next := cfg
			var perr error
			setInt := func(label string, dst *int) {
				if perr != nil {
					return
				}
				n, err := parseOptInt(label, values[label])
				if err != nil {
					perr = err
					return
				}
				*dst = n
			}
			setInt("router.max_loaded", &next.Router.MaxLoaded)
			setInt("router.idle_ttl_seconds", &next.Router.IdleTTLSeconds)
			setInt("router.load_timeout_seconds", &next.Router.LoadTimeoutSeconds)
			setInt("router.startup_timeout_seconds", &next.Router.StartupTimeoutSeconds)
			setInt("router.orphan_load_grace_seconds", &next.Router.OrphanLoadGraceSeconds)
			setInt("router.min_residency_seconds", &next.Router.MinResidencySeconds)
			setInt("router.max_queue", &next.Router.MaxQueue)
			setInt("router.max_body_mb", &next.Router.MaxBodyMB)
			if !routerOnly {
				setInt("download.concurrent", &next.Download.Concurrent)
			}
			next.Cluster = clusterFromForm(values, flags)
			if perr != nil {
				m.setStatusErr("%v", perr)
				return nil
			}
			next.Router.Bind = strings.TrimSpace(values["router.bind"])
			next.Router.APIKeyEnv = strings.TrimSpace(values["router.api_key_env"])
			next.Router.PlacementPolicy = placementPolicyFromForm(values["router.placement_policy"])
			if !routerOnly {
				next.Engine.Channel = strings.TrimSpace(values["engine.channel"])
				next.Engine.RegistryURL = strings.TrimSpace(values["engine.registry_url"])
				next.Download.HFEndpoint = strings.TrimSpace(values["download.hf_endpoint"])
				next.Download.TokenEnv = strings.TrimSpace(values["download.token_env"])
			}
			edited := config.RouterCredentials{APIKey: values["router_api_key"], ClusterToken: values["cluster_token"]}
			if err := m.svc.saveRouterSettings(&next, saved, edited); err != nil {
				m.setStatusErr("config: %v", err)
				return nil
			}
			if note := m.savedCredentialNote(next); strings.HasPrefix(note, "Warning") {
				m.setStatus("Saved · %s", note)
			} else if m.server.Running {
				m.setStatus("Saved · restart the router to apply router and cluster changes")
			} else {
				m.setStatus("config.toml saved")
			}
			return nil
		},
	}
	if routerOnly {
		f.title = "Router & cluster · defaults for the next start"
	} else {
		f.fields = append(f.fields,
			newTextField("engine.channel", cfg.Engine.Channel, "registry channel: stable or experimental"),
			newTextField("engine.registry_url", cfg.Engine.RegistryURL, "registry base URL"),
			newTextField("download.hf_endpoint", cfg.Download.HFEndpoint, "HTTPS Hub endpoint (empty uses HF_ENDPOINT, then huggingface.co)"),
			newTextField("download.token_env", cfg.Download.TokenEnv, "environment variable holding the HF token"),
			newTextField("download.concurrent", fmt.Sprintf("%d", cfg.Download.Concurrent), "concurrent file transfers"),
		)
	}
	return m.openModal(f)
}

// openPathsForm edits the config.toml [paths] storage-path overrides
// (validated + atomic save). Every field pre-fills the CURRENT override
// value; leaving a field empty reverts that directory to its XDG default.
func (m *Model) openPathsForm() tea.Cmd {
	cfg := m.svc.GetConfig()
	f := &formModal{
		title: "Edit storage paths — config.toml [paths] (empty = XDG default)",
		fields: []formField{
			newTextField("models_dir", cfg.Paths.ModelsDir, "model storage directory (empty = XDG default <data>/models)"),
			newTextField("engines_dir", cfg.Paths.EnginesDir, "engine install directory (empty = XDG default <data>/engines)"),
			newTextField("data_dir", cfg.Paths.DataDir, "data home (empty = XDG default)"),
			newTextField("cache_dir", cfg.Paths.CacheDir, "cache home (empty = XDG default)"),
			newTextField("state_dir", cfg.Paths.StateDir, "state home — the five JSON stores (empty = XDG default)"),
			newTextField("logs_dir", cfg.Paths.LogsDir, "log directory (empty = XDG default <state>/logs)"),
		},
		validate: func(values map[string]string) map[string]string {
			errs := map[string]string{}
			for _, label := range []string{"models_dir", "engines_dir", "data_dir", "cache_dir", "state_dir", "logs_dir"} {
				if err := config.ValidatePathOverride("paths."+label, values[label]); err != nil {
					errs[label] = err.Error()
				}
			}
			return errs
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			next := cfg
			next.Paths = config.PathsConfig{
				DataDir:    strings.TrimSpace(values["data_dir"]),
				ModelsDir:  strings.TrimSpace(values["models_dir"]),
				EnginesDir: strings.TrimSpace(values["engines_dir"]),
				CacheDir:   strings.TrimSpace(values["cache_dir"]),
				StateDir:   strings.TrimSpace(values["state_dir"]),
				LogsDir:    strings.TrimSpace(values["logs_dir"]),
			}
			svc := m.svc
			if err := svc.SaveConfig(&next); err != nil {
				m.setStatusErr("paths: %v", err)
				return nil
			}
			// The effective paths (and the store manager, when the state
			// home moved) are updated live by SaveConfig; the view
			// re-renders from svc.Paths() immediately.
			m.setStatus("storage paths saved — effective immediately")
			p := svc.Paths()
			m.addActivity(fmt.Sprintf("storage paths updated: models=%s engines=%s state=%s",
				p.ModelsDir(), p.EnginesDir(), p.StateHome()))
			var models tea.Cmd
			if m.tab != TabModels {
				models = m.refreshModels()
			}
			return tea.Batch(models, m.refreshAfterSettings())
		},
	}
	return m.openModal(f)
}

func (m *Model) refreshAfterSettings() tea.Cmd {
	switch m.tab {
	case TabCatalog:
		// A scan already in flight must follow up with the new settings.
		return m.refreshCatalog()
	case TabConfig:
		return nil // rendered directly from the service
	default:
		return m.refreshTab()
	}
}

func validateRegistryOverrides(values map[string]string) map[string]string {
	errs := make(map[string]string)
	switch strings.TrimSpace(values["channel"]) {
	case "", store.ChannelStable, store.ChannelExperimental:
	default:
		errs["channel"] = "Use stable, experimental, or leave blank."
	}
	if raw := strings.TrimSpace(values["registry-url"]); raw != "" {
		u, err := url.Parse(raw)
		if err != nil || u.Scheme != "https" || u.Hostname() == "" || u.User != nil ||
			u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.HasSuffix(u.Host, ":") {
			errs["registry-url"] = "Use an HTTPS base URL without credentials, query or fragment."
		} else if port := u.Port(); port != "" {
			if n, err := strconv.ParseUint(port, 10, 16); err != nil || n == 0 {
				errs["registry-url"] = "Port must be between 1 and 65535."
			}
		}
	}
	return errs
}

// openRegistryOverrideForm updates the session registry overrides (the
// CLI's --registry-url / --channel / --pubkey flags).
func (m *Model) openRegistryOverrideForm() tea.Cmd {
	registryURL, channel, keys := m.svc.registryOverrides()
	pubkeys := newTextField("pubkeys", "", "additional Minisign public keys, comma-separated (empty clears)")
	pubkeys.input.CharLimit = 0
	pubkeys.input.SetValue(strings.Join(keys, ","))
	f := &formModal{
		title: "Session registry overrides",
		fields: []formField{
			newTextField("registry-url", registryURL, "HTTPS registry base URL (empty uses config.toml)"),
			newTextField("channel", channel, "stable or experimental (empty uses config.toml)"),
			pubkeys,
		},
		validate: validateRegistryOverrides,
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			m.svc.SetRegistryOverrides(values["registry-url"], values["channel"], parseCSV(values["pubkeys"]))
			m.setStatus("registry overrides updated: %s (channel %s)", m.svc.ResolvedRegistryURL(), m.svc.ChannelOrDefault())
			return m.refreshAfterSettings()
		},
	}
	return m.openModal(f)
}

// viewConfig renders the version/about panel, paths (with the config.toml
// [paths] override markers), secrets and config.
func (m *Model) viewConfig() string {
	version, commit, date := m.svc.BuildInfo()
	var b strings.Builder
	fmt.Fprintf(&b, "version: llmmgr %s\ncommit:  %s\nbuilt:   %s\n\n", version, commit, date)

	p := m.svc.Paths()
	cfg := m.svc.GetConfig()
	fmt.Fprintf(&b, "Router & cluster  [C] edit defaults  [c] monitor\n  %s · %s · %d slots\n", cfg.Cluster.Role.Normalized(), cfg.Router.Bind, cfg.Router.MaxLoaded)
	switch cfg.Cluster.Role {
	case config.ClusterRoleMesh:
		fmt.Fprintf(&b, "  cluster.mesh_peers: %s\n", cfg.Cluster.MeshPeers)
		fallthrough
	case config.ClusterRoleMaster:
		fmt.Fprintf(&b, "  cluster.prefix_worker_models: %t\n", cfg.Cluster.PrefixWorkerModels)
		fmt.Fprintf(&b, "  cluster.replicate_on_busy: %t\n", cfg.Cluster.ReplicateOnBusy)
	case config.ClusterRoleWorker:
		fmt.Fprintf(&b, "  cluster.join: %s\n", cfg.Cluster.Join)
	}
	fmt.Fprintf(&b, "  %s\n\n", m.savedCredentialNote(cfg))
	// pathMarker flags whether a directory is overridden by config.toml
	// or still follows the XDG default.
	pathMarker := func(override string) string {
		if strings.TrimSpace(override) != "" {
			return mutedStyle.Render("  (config override)")
		}
		return mutedStyle.Render("  (XDG)")
	}
	b.WriteString("paths (p to edit; XDG base with config.toml [paths] overrides):\n")
	fmt.Fprintf(&b, "  config:  %s\n", p.ConfigFile())
	fmt.Fprintf(&b, "  aliases: %s\n", p.AliasesFile())
	fmt.Fprintf(&b, "  models:  %s%s\n", p.ModelsDir(), pathMarker(cfg.Paths.ModelsDir))
	fmt.Fprintf(&b, "  engines: %s%s\n", p.EnginesDir(), pathMarker(cfg.Paths.EnginesDir))
	fmt.Fprintf(&b, "  data:    %s%s\n", p.DataHome(), pathMarker(cfg.Paths.DataDir))
	fmt.Fprintf(&b, "  state:   %s%s\n", p.StateHome(), pathMarker(cfg.Paths.StateDir))
	fmt.Fprintf(&b, "  logs:    %s%s\n", p.LogsDir(), pathMarker(cfg.Paths.LogsDir))
	fmt.Fprintf(&b, "  cache:   %s%s\n\n", p.CacheHome(), pathMarker(cfg.Paths.CacheDir))

	b.WriteString("secrets (never displayed):\n")
	secrets := m.svc.RedactedSecrets()
	names := make([]string, 0, len(secrets))
	for name := range secrets {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		fmt.Fprintf(&b, "  %s: %s\n", name, secrets[name])
	}
	b.WriteString("\n")

	optIntVal := func(v int, def string) string {
		if v == 0 {
			return mutedStyle.Render(fmt.Sprintf("default (%s)", def))
		}
		return fmt.Sprintf("%d", v)
	}
	optGraceVal := func(v int) string {
		if v == 0 {
			return mutedStyle.Render("default (30s)")
		}
		if v < 0 {
			return fmt.Sprintf("%d (disabled)", v)
		}
		return fmt.Sprintf("%d", v)
	}
	optPolicyVal := func(v string) string {
		if strings.TrimSpace(v) == "" {
			return mutedStyle.Render("default (single-first)")
		}
		return v
	}

	b.WriteString("config.toml (e to edit):\n")
	fmt.Fprintf(&b, "  router.bind:                      %s\n", cfg.Router.Bind)
	fmt.Fprintf(&b, "  router.max_loaded:                %d\n", cfg.Router.MaxLoaded)
	fmt.Fprintf(&b, "  router.idle_ttl_seconds:          %d\n", cfg.Router.IdleTTLSeconds)
	fmt.Fprintf(&b, "  router.api_key_env:               %s\n", cfg.Router.APIKeyEnv)
	fmt.Fprintf(&b, "  router.load_timeout_seconds:      %s\n", optIntVal(cfg.Router.LoadTimeoutSeconds, fmt.Sprintf("%ds", router.DefaultLoadTimeout/time.Second)))
	fmt.Fprintf(&b, "  router.startup_timeout_seconds:   %s\n", optIntVal(cfg.Router.StartupTimeoutSeconds, "max(300s, load_timeout)"))
	fmt.Fprintf(&b, "  router.orphan_load_grace_seconds: %s\n", optGraceVal(cfg.Router.OrphanLoadGraceSeconds))
	fmt.Fprintf(&b, "  router.min_residency_seconds:     %s\n", optIntVal(cfg.Router.MinResidencySeconds, "10s"))
	fmt.Fprintf(&b, "  router.max_queue:                 %s\n", optIntVal(cfg.Router.MaxQueue, "32"))
	fmt.Fprintf(&b, "  router.max_body_mb:               %s\n", optIntVal(cfg.Router.MaxBodyMB, "16 MiB"))
	fmt.Fprintf(&b, "  router.placement_policy:          %s\n", optPolicyVal(cfg.Router.PlacementPolicy))
	fmt.Fprintf(&b, "  engine.channel:                   %s\n", cfg.Engine.Channel)
	fmt.Fprintf(&b, "  engine.registry_url:              %s\n", cfg.Engine.RegistryURL)
	endpoint := cfg.Download.HFEndpoint
	if endpoint == "" {
		endpoint = aliases.DefaultHubBaseURL
		if os.Getenv(aliases.EnvHFEndpoint) != "" {
			endpoint = "from " + aliases.EnvHFEndpoint
		}
	}
	fmt.Fprintf(&b, "  download.hf_endpoint:             %s\n", endpoint)
	fmt.Fprintf(&b, "  download.token_env:               %s\n", cfg.Download.TokenEnv)
	fmt.Fprintf(&b, "  download.concurrent:              %d\n\n", cfg.Download.Concurrent)

	b.WriteString("registry overrides (R to edit):\n")
	fmt.Fprintf(&b, "  registry-url: %s\n", m.svc.ResolvedRegistryURL())
	fmt.Fprintf(&b, "  channel:      %s\n", m.svc.ChannelOrDefault())
	fmt.Fprintf(&b, "  pubkeys:      %d embedded · %d override(s)\n", m.svc.EmbeddedPubkeyCount(), len(m.svc.pubkeysSnapshot()))

	return pane("Config & About (version)", true, b.String(), m.width, m.bodyBudget())
}
