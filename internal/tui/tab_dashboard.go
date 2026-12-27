package tui

// Dashboard tab: the live server control panel (start/stop/hot-reload,
// metrics snapshot, /healthz + /v1/models probes), the unified instance
// table (TUI runs, router residents, external leases — the `ps` surface)
// with clean stop actions, direct model runs (`run`) and the activity feed.

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/mavericm1/llm-manager/internal/router"
)

// dashboardState is the dashboard tab state.
type dashboardState struct {
	ips             []interfaceIP
	starting        bool
	cluster, models bool
	clusterCursor   int
	cursor          int
	probe           string
}

// updateDashboard routes the dashboard keys.
func (m *Model) updateDashboard(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "c":
		if m.dash.cluster {
			m.dash.cluster = false
			return m, nil
		}
		return m, m.openClusterMonitor()
	case "C":
		return m, m.routerConfigForm(true)
	}
	switch key.String() {
	case "down", "j":
		cursor := m.activeCursorPtr()
		*cursor = min(*cursor+1, max(0, m.tableRowCount()-1))
		return m, nil
	case "up", "k":
		cursor := m.activeCursorPtr()
		*cursor = max(*cursor-1, 0)
		return m, nil
	}
	if m.dash.cluster {
		switch key.String() {
		case "esc":
			m.dash.cluster = false
			return m, nil
		case "v", "left", "right":
			m.dash.models = !m.dash.models
			m.dash.clusterCursor = 0
			return m, nil
		case "enter":
			return m, m.clusterDetail()
		case "s", "S", "x", "R", "r", "m":
		default:
			return m, nil
		}
	}
	switch key.String() {
	case "s": // quick start with configured defaults
		return m, m.startServer(ServerStartOpts{})
	case "S": // configure & start
		return m, m.openServeForm()
	case "x": // stop server
		return m, m.stopServer()
	case "R": // hot-reload the running server catalog
		return m, m.reloadServerCatalog()
	case "t": // probe the running server (/healthz then /v1/models)
		return m, m.probeServer()
	case "n": // direct model run
		prefill := ""
		if inst, ok := m.selectedInstance(); ok && inst.Source == "tui-run" {
			prefill = inst.ModelLabel
		}
		return m, m.openRunForm(prefill)
	case "X": // stop the selected instance
		return m, m.stopSelectedInstance()
	case "l": // open the logs tab for the selected instance
		if inst, ok := m.selectedInstance(); ok {
			logID := inst.LogID
			if logID == "" {
				logID = inst.InstanceID
			}
			m.tab = TabLogs
			m.logs.openedID = logID
			m.logs.cursor = 0
			return m, m.refreshLogs()
		}
		return m, nil
	case "m": // metrics snapshot viewer
		return m, m.showMetrics()
	case "r": // refresh
		return m, m.refreshTab()
	case "q": // quit
		return m.requestQuit()
	}
	return m, nil
}

// selectedInstance returns the cursor-selected instance.
func (m *Model) selectedInstance() (InstanceInfo, bool) {
	if m.dash.cursor >= len(m.instances) {
		return InstanceInfo{}, false
	}
	return m.instances[m.dash.cursor], true
}

// startServer starts the router server as a job.
func (m *Model) startServer(opts ServerStartOpts) tea.Cmd {
	if m.dash.starting {
		m.setStatus("router server is starting")
		return nil
	}
	if m.server.Running {
		m.setStatusErr("the router server is already running")
		return nil
	}
	rt := m.rt
	m.dash.starting = true
	return m.startJob("serve", func(ctx context.Context, emit jobEmitter) (any, error) {
		emit("starting", "resolving catalog", -1, 0, 0)
		return nil, rt.StartServer(ctx, opts)
	}, func(_ any, err error) tea.Cmd {
		m.dash.starting = false
		refresh := m.refreshServerView()
		if err != nil {
			m.setStatusErr("serve: %v", err)
			return refresh
		}
		if m.server.Running {
			m.setStatus("server running · Bind: %s (auth %s)", m.server.Address, yesNo(m.server.AuthEnabled))
		}
		return tea.Batch(m.refreshInstances(), refresh)
	})
}

// openServeForm opens the full serve configuration form (every `llmmgr
// serve` flag). The API key field is NEVER echoed: its value is used for
// the request auth only and only its presence is displayed afterwards.
func (m *Model) openServeForm() tea.Cmd {
	if m.server.Running {
		return m.routerConfigForm(true)
	}
	cfg, saved, ok := m.routerFormSettings()
	if !ok {
		return nil
	}
	host, _ := splitBind(cfg.Router.Bind)
	cfgHintDur := func(secs int, fallback string) string {
		if secs > 0 {
			return fmt.Sprintf("empty = config %ds", secs)
		}
		return "empty = " + fallback
	}
	cfgHintGrace := func(secs int) string {
		if secs > 0 {
			return fmt.Sprintf("empty = config %ds; -1s disables", secs)
		}
		if secs < 0 {
			return "empty = config disabled; e.g. 30s"
		}
		return "empty = default 30s; -1s disables"
	}
	cfgHintInt := func(n int, fallback string) string {
		if n > 0 {
			return fmt.Sprintf("empty = config %d", n)
		}
		return "empty = " + fallback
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
		title:    "Start router server · this launch only",
		validate: validateClusterForm,
		note:     func(f *formModal) string { return credentialNote(cfg, saved, f) },
		fields: slices.Concat([]formField{
			newTextField("host", host, "bind host (config router.bind)"),
			newTextField("port", "-1", "bind port; 0 = ephemeral; -1 = configured"),
			newPasswordField("api-key", "", "bearer API key · empty uses environment or credentials.toml"),
		}, clusterFormFields(cfg.Cluster, "worker only · master URL"), []formField{
			newPasswordField("cluster-token", "", "shared token · empty uses environment or credentials.toml"),
			newTextField("idle-ttl", "", fmt.Sprintf("unload idle engines after, e.g. 30s, 5m (empty = config %ds)", cfg.Router.IdleTTLSeconds)),
			newTextField("load-timeout", "", fmt.Sprintf("engine readiness or free slot wait per request (%s)", cfgHintDur(cfg.Router.LoadTimeoutSeconds, fmt.Sprintf("default %dm", router.DefaultLoadTimeout/time.Minute)))),
			newTextField("startup-timeout", "", fmt.Sprintf("engine startup readiness bound, e.g. 5m (%s)", cfgHintDur(cfg.Router.StartupTimeoutSeconds, "max(5m, load-timeout)"))),
			newTextField("orphan-load-grace", "", fmt.Sprintf("keep orphaned cold load alive for retries (%s)", cfgHintGrace(cfg.Router.OrphanLoadGraceSeconds))),
			newTextField("min-residency", "", fmt.Sprintf("minimum resident time before a switch, e.g. 10s (%s)", cfgHintDur(cfg.Router.MinResidencySeconds, "default 10s"))),
			newTextField("max-queue", "", fmt.Sprintf("maximum queued waiters (%s)", cfgHintInt(cfg.Router.MaxQueue, "default 32"))),
			newTextField("max-body-mb", "", fmt.Sprintf("per-request body limit in MiB (%s)", cfgHintInt(cfg.Router.MaxBodyMB, "default 16"))),
			newTextField("max-loaded", "", fmt.Sprintf("concurrently resident models, >= 1 (empty = config %d)", cfg.Router.MaxLoaded)),
			newChoiceField("placement-policy", policyOpts, policyIdx),
		}),
		onSubmit: func(m *Model, values map[string]string, flags map[string]bool, _ map[string]int) tea.Cmd {
			cluster := clusterFromForm(values, flags)
			opts := ServerStartOpts{
				Cluster:         &cluster,
				Host:            strings.TrimSpace(values["host"]),
				APIKey:          strings.TrimSpace(values["api-key"]),
				ClusterToken:    strings.TrimSpace(values["cluster-token"]),
				PlacementPolicy: placementPolicyFromForm(values["placement-policy"]),
			}
			// Tri-state port: "" / "-1" = the configured port (nil),
			// "0" = ephemeral (&0), any other N = explicit (&N).
			if p := strings.TrimSpace(values["port"]); p != "" && p != "-1" {
				n, err := parseOptInt("port", p)
				if err != nil {
					m.setStatusErr("%v", err)
					return nil
				}
				opts.Port = &n
			}
			var derr error
			if v := strings.TrimSpace(values["idle-ttl"]); v != "" {
				d, err := time.ParseDuration(v)
				if err != nil {
					derr = fmt.Errorf("idle-ttl: %w", err)
				} else {
					opts.IdleTTL = d
				}
			}
			if v := strings.TrimSpace(values["load-timeout"]); v != "" && derr == nil {
				d, err := time.ParseDuration(v)
				if err != nil {
					derr = fmt.Errorf("load-timeout: %w", err)
				} else {
					opts.LoadTimeout = d
				}
			}
			if v := strings.TrimSpace(values["startup-timeout"]); v != "" && derr == nil {
				d, err := time.ParseDuration(v)
				if err != nil {
					derr = fmt.Errorf("startup-timeout: %w", err)
				} else {
					opts.StartupTimeout = d
				}
			}
			if v := strings.TrimSpace(values["orphan-load-grace"]); v != "" && derr == nil {
				d, err := time.ParseDuration(v)
				if err != nil {
					derr = fmt.Errorf("orphan-load-grace: %w", err)
				} else {
					opts.OrphanLoadGrace = d
				}
			}
			if v := strings.TrimSpace(values["min-residency"]); v != "" && derr == nil {
				d, err := time.ParseDuration(v)
				if err != nil {
					derr = fmt.Errorf("min-residency: %w", err)
				} else {
					opts.MinResidency = d
				}
			}
			if v := strings.TrimSpace(values["max-queue"]); v != "" && derr == nil {
				n, err := parseOptInt("max-queue", v)
				if err != nil {
					derr = err
				} else {
					opts.MaxQueue = n
				}
			}
			if v := strings.TrimSpace(values["max-body-mb"]); v != "" && derr == nil {
				n, err := parseOptInt("max-body-mb", v)
				if err != nil {
					derr = err
				} else {
					opts.MaxBodyMB = n
				}
			}
			if v := strings.TrimSpace(values["max-loaded"]); v != "" && derr == nil {
				n, err := parseOptInt("max-loaded", v)
				if err != nil {
					derr = err
				} else {
					opts.MaxLoaded = n
				}
			}
			if derr != nil {
				m.setStatusErr("%v", derr)
				return nil
			}
			return m.startServer(opts)
		},
	}
	return m.openModal(f)
}

func placementPolicyFromForm(v string) string {
	if v == "" || v == "default" {
		return ""
	}
	return v
}

// stopServer stops the running router server.
func (m *Model) stopServer() tea.Cmd {
	if !m.server.Running {
		m.setStatusErr("the router server is not running")
		return nil
	}
	rt := m.rt
	return m.startJob("stop server", func(ctx context.Context, _ jobEmitter) (any, error) {
		return nil, rt.StopServer(ctx)
	}, func(_ any, err error) tea.Cmd {
		refresh := m.refreshServerView()
		if err != nil {
			m.setStatusErr("stop: %v", err)
			return refresh
		}
		if !m.server.Running {
			m.setStatus("server stopped")
		}
		return tea.Batch(m.refreshInstances(), refresh)
	})
}

// reloadServerCatalog hot-reloads the running server catalog (the SIGHUP
// equivalent).
func (m *Model) reloadServerCatalog() tea.Cmd {
	if !m.server.Running {
		m.setStatusErr("the router server is not running")
		return nil
	}
	return m.reloadCatalog(false)
}

// After a local edit, rebuild the preview even if the router rejects it.
// An explicit reload of unchanged settings can reuse the current display.
func (m *Model) reloadCatalog(afterEdit bool) tea.Cmd {
	rt := m.rt
	svc := m.svc
	status := m.statusMsg
	onCatalog := m.tab == TabCatalog
	m.catalog.reloads++
	return m.startJob("catalog reload", func(ctx context.Context, _ jobEmitter) (any, error) {
		total, prov, err := rt.ReloadServerCatalog(ctx)
		if err != nil {
			return nil, err
		}
		result := catalogReloadResult{total: total, provisioned: prov}
		if !afterEdit && onCatalog && svc.catalogPreview.FilesUnchanged(ctx, svc.workloads()) {
			// A missing snapshot forces a normal recheck which surfaces the
			// read error without misreporting the outcome of the reload.
			result.saved, _ = svc.Stores().DownloadableModels().Read(ctx)
		}
		return result, nil
	}, func(value any, err error) tea.Cmd {
		m.catalog.reloads--
		changed := m.refreshServerStatus()
		if err != nil {
			// A poll may already have resolved an unconfirmed SIGHUP.
			if _, pending := errors.AsType[*unconfirmedReload](err); !pending && !errors.Is(err, errReloadRejected) {
				m.setStatusErr("Server catalog reload failed: %v", err)
			}
			if afterEdit || (changed && m.tab == TabCatalog) {
				return m.refreshCatalog()
			}
			return nil
		}
		result := value.(catalogReloadResult)
		if afterEdit {
			if !m.statusIsErr && m.statusMsg == status {
				m.setStatus("%s · server catalog reloaded", status)
			}
			return m.refreshCatalog()
		}
		m.setStatus("catalog reloaded: %d model(s), %d provisioned", result.total, result.provisioned)
		// The router already checked hardware. Only repeat the local
		// preview when the displayed catalog needs to change.
		if m.tab == TabCatalog && !m.catalog.matchesReload(result, m.server.Metrics.CatalogModelsVerifying) {
			if result.saved == nil {
				return m.refreshCatalog()
			}
			return m.recheckTab()
		}
		if m.hw.Vulkan.ProbeFailed() {
			return m.loadHardware()
		}
		return nil
	})
}

// probeServer probes the running server's /healthz and /v1/models.
func (m *Model) probeServer() tea.Cmd {
	if !m.server.Running {
		m.setStatusErr("the router server is not running")
		return nil
	}
	rt := m.rt
	listener := m.server
	return m.startJob("probe", func(ctx context.Context, _ jobEmitter) (any, error) {
		health, herr := rt.ProbeServer(ctx, "/healthz")
		models, merr := rt.ProbeServer(ctx, "/v1/models")
		parts := []string{"healthz: " + health}
		if merr != nil {
			parts = append(parts, "models: "+merr.Error())
		} else {
			parts = append(parts, "models: "+models)
		}
		if herr != nil {
			return nil, herr
		}
		return strings.Join(parts, "\n"), nil
	}, func(value any, err error) tea.Cmd {
		refresh := m.refreshServerView()
		if !listener.sameListener(m.server) {
			return refresh
		}
		if err != nil {
			m.dash.probe = ""
			m.setStatusErr("probe: %v", err)
			return refresh
		}
		m.dash.probe, _ = value.(string)
		m.setStatus("probe ok")
		return refresh
	})
}

// stopSelectedInstance cleanly stops the selected TUI-managed instance or
// signals a verified external lease.
func (m *Model) stopSelectedInstance() tea.Cmd {
	inst, ok := m.selectedInstance()
	if !ok {
		m.setStatusErr("no instance selected")
		return nil
	}
	if inst.Source == "tui-router" {
		return m.stopServer()
	}
	rt := m.rt
	lease := inst.Lease
	managed := inst.Managed
	id := inst.InstanceID
	return m.startJob("stop "+id, func(ctx context.Context, _ jobEmitter) (any, error) {
		if managed {
			return nil, rt.StopInstance(ctx, id)
		}
		if lease == nil {
			return nil, fmt.Errorf("instance %s has no lease record", id)
		}
		return nil, rt.StopExternalLease(ctx, *lease)
	}, func(_ any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("stop: %v", err)
			return nil
		}
		m.setStatus("stopped %s", id)
		return m.refreshInstances()
	})
}

// showMetrics renders the live /metrics snapshot as a viewer report.
func (m *Model) showMetrics() tea.Cmd {
	st := m.rt.ServerStatus()
	if !st.Running {
		m.setStatusErr("the router server is not running")
		return nil
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Bind: %s\n", st.Address)
	for _, u := range routerURLs(st.Address, m.dash.ips) {
		separator := " "
		if len(u.label)+2+len(u.address) > m.width-8 {
			separator = "\n"
		}
		fmt.Fprintf(&b, "%s:%s%s\n", u.label, separator, u.address)
	}
	fmt.Fprintf(&b, "auth: %s\nstarted: %s\n\n", yesNo(st.AuthEnabled), st.StartedAt.Format("2006-01-02 15:04:05"))
	if st.MetricsUnavailable {
		b.WriteString("Metrics unavailable\n")
	} else {
		if c := st.Metrics.Cluster; c != nil {
			fmt.Fprintln(&b, clusterSummary(c))
		}
		b.WriteString(renderMetricsSnapshot(st.Metrics))
	}
	if m.dash.probe != "" {
		fmt.Fprintln(&b, m.dash.probe)
	}
	if st.LastError != "" {
		fmt.Fprintf(&b, "\nlast error: %s\n", st.LastError)
	}
	m.openModal(newViewerModal("Router Metrics", strings.Join(wrapModalLines(b.String(), m.width-8), "\n"), m.width, m.height))
	return nil
}

// renderMetricsSnapshot formats the router telemetry snapshot.
func renderMetricsSnapshot(snap router.MetricsSnapshot) string {
	var b strings.Builder
	fmt.Fprintf(&b, "requests:        total %d · ok %d · failed %d\n", snap.RequestsTotal, snap.RequestsSucceeded, snap.RequestsFailed)
	fmt.Fprintf(&b, "loads:           cold %d · failed %d\n", snap.ColdLoadsTotal, snap.LoadFailuresTotal)
	fmt.Fprintf(&b, "evictions:       %d · queue rejects: %d · catalog reloads: %d\n", snap.EvictionsTotal, snap.QueueRejectsTotal, snap.CatalogReloadsTotal)
	fmt.Fprintf(&b, "local slots:     %d/%d resident · %d loading · %d stopping\n", snap.ActiveResidents, snap.MaxLoaded, snap.LoadingSlots, snap.StoppingSlots)
	fmt.Fprintf(&b, "in-flight:       %d · queued waiters: %d\n", snap.InFlightRequests, snap.QueuedWaiters)
	fmt.Fprintf(&b, "local catalog:   %d model(s), %d provisioned\n", snap.CatalogModelsTotal, snap.CatalogModelsProvisioned)
	writeRouterTimings(&b, snap)
	if len(snap.Devices) > 0 {
		b.WriteString("\ndevices:\n")
		for _, d := range snap.Devices {
			fmt.Fprintf(&b, "  %s (%s): %s reserved of %s\n", d.Device, d.Kind,
				HumanBytes(int64(d.ReservedBytes)), HumanBytes(int64(d.TotalBytes)))
		}
	}
	return b.String()
}

func writeRouterTimings(b *strings.Builder, snap router.MetricsSnapshot) {
	started := false
	row := func(name string, h *router.LatencyHistogram) string {
		if h == nil || h.Count == 0 {
			return ""
		}
		if !started {
			b.WriteString("\nMean timings since startup (samples)\n")
			started = true
		}
		mean := time.Duration(h.SumSeconds / float64(h.Count) * float64(time.Second))
		elapsed := mean.Round(time.Millisecond).String()
		if mean < time.Millisecond {
			elapsed = "<1ms"
		}
		return fmt.Sprintf("%s %s (%d)", name, elapsed, h.Count)
	}
	if load := row("Engine start", snap.ColdLoad); load != "" {
		fmt.Fprintln(b, load)
	}
	if failed := row("Failed start", snap.FailedLoad); failed != "" {
		fmt.Fprintln(b, failed)
	}
	for _, ep := range snap.Endpoints {
		var fields []string
		for _, field := range []string{row("admission", ep.Admission), row("first body", ep.FirstBody), row("stream", ep.Stream)} {
			if field != "" {
				fields = append(fields, field)
			}
		}
		if len(fields) != 0 {
			fmt.Fprintf(b, "%s\n  %s\n", ep.Path, strings.Join(fields, " · "))
		}
	}
}

// yesNo renders a boolean presence flag.
func yesNo(b bool) string {
	if b {
		return "yes"
	}
	return "no"
}

// Keep each diagnostic on its own row for sizing and mouse hit-testing.
func (m *Model) routerDiagnostics() []string {
	var lines []string
	if n := m.server.Metrics.LoadFailuresTotal; n > 0 {
		lines = append(lines, errStyle.Render(fmt.Sprintf("load failures: %d — engine failed to start (press 8 for Logs)", n)))
	}
	if m.server.LastError != "" {
		lines = append(lines, errStyle.Render("last error: "+m.server.LastError))
	}
	if m.dash.probe != "" {
		lines = append(lines, strings.Split(m.dash.probe, "\n")...)
	}
	return lines
}

func (m *Model) dashboardServerLines() []string {
	var serverLines []string
	if m.server.Running {
		st := m.server
		mt := st.Metrics
		serverLines = append(serverLines, "Bind: "+st.Address+"  auth: "+yesNo(st.AuthEnabled))
		urls := routerURLs(st.Address, m.dash.ips)
		shown := map[string]bool{}
		for _, u := range urls {
			if !shown[u.label] {
				serverLines = append(serverLines, u.label+": "+u.address)
				shown[u.label] = true
			}
		}
		serverLines = append(serverLines, m.routerDiagnostics()...)
		if st.MetricsUnavailable {
			serverLines = append(serverLines, "Metrics unavailable")
		} else {
			catalog := fmt.Sprintf("Local catalog: %d · %d provisioned", st.TotalCatalogCount, st.ProvisionedCount)
			if mt.CatalogModelsVerifying > 0 {
				catalog += fmt.Sprintf(" · %d verifying", mt.CatalogModelsVerifying)
			}
			serverLines = append(serverLines,
				catalog,
				fmt.Sprintf("Local resident: %d/%d · %d in-flight", mt.ActiveResidents, mt.MaxLoaded, mt.InFlightRequests),
				fmt.Sprintf("%d queued · %d requests", mt.QueuedWaiters, mt.RequestsTotal))
		}
	} else {
		serverLines = append(serverLines, "status: "+badge("muted", "stopped")+"  press S to configure & start, s for defaults")
	}
	if !m.server.Running && m.server.LastError != "" {
		serverLines = append(serverLines, errStyle.Render("last error: "+m.server.LastError))
	}

	return serverLines
}

// Keep the instance table and Activity visible when two rows cannot fit.
func dashboardTopRowHeight(height, serverLines int) int {
	if height < 8 {
		return height
	}
	return min(height-4, max(5, height*3/5, serverLines+3))
}

func (m *Model) viewDashboard() string {
	if m.dash.cluster {
		return m.viewCluster()
	}
	serverLines := m.dashboardServerLines()
	serverTitle := "Router Server"
	if c := m.server.Metrics.Cluster; m.width < 96 && m.server.Running && !m.server.MetricsUnavailable && c != nil {
		serverTitle = clusterSummary(c)
		if lipglossWidth("Router · "+serverTitle) <= m.width-6 {
			serverTitle = "Router · " + serverTitle
		}
	}

	// Height budget: shared with the mouse hit-testing (mouse.go) so the
	// instance table geometry never drifts from the render.
	topHeight, activityHeight := m.dashboardLayoutBudget()
	leftWidth := m.width / 2
	rightWidth := m.width - leftWidth

	// Instance table (the ps surface).
	rows := make([][]string, 0, len(m.instances))
	for _, inst := range m.instances {
		instanceDisplay := inst.InstanceID
		if inst.Source == "tui-router" {
			instanceDisplay = "router"
		} else if len(instanceDisplay) > 12 {
			instanceDisplay = instanceDisplay[:12]
		}
		rows = append(rows, []string{
			instanceDisplay,
			inst.Source,
			badge(statusClass(inst.State), inst.State),
			fmt.Sprintf("%d", inst.PID),
			orDash(inst.ModelLabel),
			orDash(inst.EngineLabel),
			inst.Endpoint,
		})
	}
	instanceHeaders := []string{"instance", "source", "state", "pid", "model", "engine", "endpoint"}

	// Keep the URL column readable when the full table would squash it.
	tableWidth := m.width - 4
	if m.width >= 96 {
		tableWidth = rightWidth - 4
	}
	if m.server.Running {
		instanceHeaders, rows = fitInstanceColumns(instanceHeaders, rows, tableWidth)
	}

	// Instance detail pane beneath Instances: full readable
	// model, engine, and runtime metadata for the selected instance.
	var detailLines []string
	if inst, ok := m.selectedInstance(); ok {
		endpoint := "endpoint: " + orDash(inst.Endpoint)
		if inst.Source == "tui-router" {
			detailLines = append(detailLines, endpoint)
		}
		detailLines = append(detailLines,
			"model:    "+orDash(inst.ModelLabel),
			"engine:   "+orDash(inst.EngineLabel),
			"state:    "+badge(statusClass(inst.State), inst.State)+fmt.Sprintf("  pid: %d  source: %s", inst.PID, inst.Source),
		)
		if inst.Source != "tui-router" {
			detailLines = append(detailLines, endpoint)
		}
		detailLines = append(detailLines, "id:       "+inst.InstanceID)
		if inst.CreatedAt != "" {
			detailLines = append(detailLines, "created:  "+inst.CreatedAt)
		}
		if inst.Managed {
			detailLines = append(detailLines, "managed:  yes (X stop · l logs)")
		}
	} else {
		detailLines = append(detailLines, mutedStyle.Render("no instance selected (j/k to navigate)"))
	}

	var top string
	if m.width >= 96 {
		rowHeight := dashboardTopRowHeight(topHeight, len(serverLines))
		bottomHeight := topHeight - rowHeight
		if rowHeight == 4 {
			instanceHeaders = nil // Only the selected row fits.
		}
		serverPane := pane(serverTitle, true,
			clipPaneLines(serverLines, leftWidth-4, rowHeight-3), leftWidth, rowHeight)
		instancePane := pane("Instances (ps)", false,
			fitToHeight(renderTable(instanceHeaders, rows, m.dash.cursor, max(1, rowHeight-4), rightWidth-4), rowHeight-3), rightWidth, rowHeight)
		top = lipgloss.JoinHorizontal(lipgloss.Top, serverPane, instancePane)
		if bottomHeight > 0 {
			clusterPane := pane("Cluster · c expand", false,
				m.dashboardClusterStatus(leftWidth-4, bottomHeight-3), leftWidth, bottomHeight)
			detailPane := pane("Instance Details", false,
				clipPaneLines(compactDetailLines(detailLines, bottomHeight-3), rightWidth-4, bottomHeight-3), rightWidth, bottomHeight)
			top = lipgloss.JoinVertical(lipgloss.Left, top,
				lipgloss.JoinHorizontal(lipgloss.Top, clusterPane, detailPane))
		}
	} else {
		serverHeight, instHeight, detailHeight := m.dashboardNarrowHeights(topHeight)
		innerW := max(m.width-4, 10)
		detailMaxLines := max(detailHeight-3, 1)
		serverPane := pane(clipCellANSI(serverTitle, innerW-2), true,
			clipPaneLines(serverLines, innerW, max(serverHeight-3, 1)), m.width, serverHeight)
		instancePane := pane("Instances (ps)", false,
			fitToHeight(renderTable(instanceHeaders, rows, m.dash.cursor, instHeight-4, m.width-4), instHeight-3), m.width, instHeight)
		detailPane := pane("Instance Details", false,
			clipPaneLines(compactDetailLines(detailLines, detailMaxLines), innerW, detailMaxLines), m.width, detailHeight)

		top = lipgloss.JoinVertical(lipgloss.Left, serverPane, instancePane, detailPane)
	}

	// Activity feed under the instance pane(s).
	if activityHeight == 0 {
		return top
	}
	activity := m.activity
	activityPane := pane("Activity", false, mutedStyle.Render(clipPaneLines(activity, m.width-4, activityHeight-3)), m.width, activityHeight)

	return lipgloss.JoinVertical(lipgloss.Left, top, activityPane)
}

// dashboardNarrowHeights partitions the dashboard top height across the
// stacked Server, Instances, and Instance Details panes on narrow terminals
// (< 96 columns). Shared with mouse.go so hit-testing never drifts.
func (m *Model) dashboardNarrowHeights(topHeight int) (serverH, instH, detailH int) {
	if m.server.Running {
		serverH = max(4, min(10+len(m.routerDiagnostics()), topHeight-9))
		instH = max(5, (topHeight-serverH)/2)
		return serverH, instH, max(topHeight-serverH-instH, 4)
	}
	serverH = max(topHeight/3, 4)
	instH = max(topHeight/3, 5)
	detailH = max(topHeight-serverH-instH, 4)
	return serverH, instH, detailH
}

// compactDetailLines folds the model and engine lines onto a single line when
// a very short terminal leaves only one inner line for the Instance Details
// pane, so both names remain visible.
func compactDetailLines(lines []string, maxLines int) []string {
	if maxLines >= 2 || len(lines) < 2 {
		return lines
	}
	if strings.HasPrefix(lines[0], "model:") && strings.HasPrefix(lines[1], "engine:") {
		mVal := strings.TrimSpace(strings.TrimPrefix(lines[0], "model:"))
		eVal := strings.TrimSpace(strings.TrimPrefix(lines[1], "engine:"))
		return []string{fmt.Sprintf("model: %s · engine: %s", mVal, eVal)}
	}
	return lines
}

// clipPaneLines expands embedded newlines, truncates each line to maxW
// columns, and caps the line count to maxLines so lipgloss.Style.Height
// never expands a pane beyond its layout budget.
func clipPaneLines(lines []string, maxW, maxLines int) string {
	if maxLines < 1 {
		maxLines = 1
	}
	out := make([]string, 0, min(len(lines), maxLines))
	for _, raw := range lines {
		for _, part := range strings.Split(raw, "\n") {
			if len(out) >= maxLines {
				return strings.Join(out, "\n")
			}
			out = append(out, truncateLine(part, maxW))
		}
	}
	return strings.Join(out, "\n")
}

// Keep the instance ID and client URL together. Drop optional columns only
// as needed, leaving the same fields available in the selection details.
func fitInstanceColumns(headers []string, rows [][]string, width int) ([]string, [][]string) {
	widths := make([]int, len(headers))
	for i, h := range headers {
		widths[i] = len(h)
		for _, row := range rows {
			widths[i] = max(widths[i], lipglossWidth(row[i]))
		}
	}
	for _, field := range []string{"engine", "model", "source", "pid", "state"} {
		if tableTotalWidth(widths) <= width {
			break
		}
		i := slices.Index(headers, field)
		headers = slices.Delete(headers, i, i+1)
		widths = slices.Delete(widths, i, i+1)
		for j, row := range rows {
			rows[j] = slices.Delete(row, i, i+1)
		}
	}
	return headers, rows
}
