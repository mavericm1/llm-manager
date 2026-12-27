package tui

// The root Bubble Tea model: the persistent header (brand, hardware badge,
// live server pill, active runs pill), the tab strip, the
// ten tab views, the global keybindings, the modal stack and the
// background-job plumbing.

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Tab identifies one TUI tab.
type Tab int

const (
	TabDashboard Tab = iota
	TabModels
	TabHub
	TabInfer
	TabEngines
	TabCatalog
	TabAliasesProfiles
	TabLogs
	TabBench
	TabConfig
)

// tabNames lists the tabs in strip order.
var tabNames = []string{
	"Dashboard", "Models", "Hub", "Infer", "Engines", "Catalog", "Aliases/Profiles", "Logs", "Bench", "Config",
}

// TabFromName maps a --tab name onto a tab ID.
func TabFromName(name string) (Tab, bool) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "dashboard":
		return TabDashboard, true
	case "models":
		return TabModels, true
	case "hub", "downloads":
		return TabHub, true
	case "infer", "inference", "chat":
		return TabInfer, true
	case "engines":
		return TabEngines, true
	case "catalog":
		return TabCatalog, true
	case "aliases":
		return TabAliasesProfiles, true
	case "profiles":
		return TabAliasesProfiles, true
	case "logs":
		return TabLogs, true
	case "bench":
		return TabBench, true
	case "config":
		return TabConfig, true
	}
	return 0, false
}

// TabWantsDownloadsView reports whether a --tab name selects the DOWNLOADS
// sub-view of the Hub tab.
func TabWantsDownloadsView(name string) bool {
	return strings.EqualFold(strings.TrimSpace(name), "downloads")
}

// SetHubDownloadsView presets the Hub Downloads sub-view.
func (m *Model) SetHubDownloadsView(v bool) {
	m.hub.inDownloads = v
	if v {
		m.hub.inQuants = false
	}
}

// TabWantsProfilesView reports whether a --tab name selects the PROFILES
// sub-view of the shared aliases/profiles tab.
func TabWantsProfilesView(name string) bool {
	return strings.EqualFold(strings.TrimSpace(name), "profiles")
}

// SetAliasesProfilesView presets the aliases/profiles sub-view
// (0 = aliases, 1 = profiles).
func (m *Model) SetAliasesProfilesView(v int) {
	if v == 1 {
		m.aliasesProfiles.view = 1
	}
}

// tickMsg drives the periodic refresh (server status, job progress,
// instance table).
type tickMsg time.Time

func tickCmd() tea.Cmd {
	return tea.Tick(400*time.Millisecond, func(t time.Time) tea.Msg { return tickMsg(t) })
}

// runtimeEventMsg wraps one asynchronous runtime event.
type runtimeEventMsg struct{ event RuntimeEvent }

// watchEvents subscribes to the runtime event channel.
func (m *Model) watchEvents() tea.Cmd {
	return func() tea.Msg {
		e, ok := <-m.rt.Events()
		if !ok {
			return nil
		}
		return runtimeEventMsg{event: e}
	}
}

// activeModal is one open modal (form, confirm, viewer, palette).
type activeModal interface {
	update(m *Model, msg tea.Msg) (tea.Cmd, bool)
	view(width, height int) string
}

// Model is the root TUI model.
type Model struct {
	svc  *Service
	rt   *RuntimeManager
	jobs *jobRunner

	width, height int
	tab           Tab

	// Keep mouse hit-testing aligned with the last frame even if a job
	// finishes between rendering and the next click.
	progressVisible bool
	progressID      int
	rotateAt        time.Time

	// Global live state (refreshed by the tick).
	hw                 hwdetect.Snapshot
	hwErr              string
	hwLoaded           bool
	server             ServerStatus
	detachedRefreshing bool
	instances          []InstanceInfo

	// activity is the recent event feed (newest first, bounded).
	activity []string

	// Per-tab state.
	dash            dashboardState
	models          modelsState
	hub             hubState
	downloads       downloadsState
	infer           inferState
	engines         enginesState
	catalog         catalogState
	aliasesProfiles aliasesProfilesState
	logs            logsState
	bench           benchState

	// modal is the open modal, if any.
	modal activeModal

	// inputMode is the inline text-input mode ("" = none, otherwise the
	// prompt label, e.g. "/" filters).
	inputMode string
	input     textinput.Model

	// Only replace an unconfirmed reload while it still owns the footer.
	statusMsg     string
	statusIsErr   bool
	pendingReload *unconfirmedReload

	// pending maps job IDs to their completion handlers (invoked in
	// Update; the returned tea.Cmd is chained into the next batch).
	pending map[int]func(value any, err error) tea.Cmd
	// supersededJobs holds job IDs replaced by a newer load so their late
	// errors or cancellations do not overwrite footer status or activity.
	supersededJobs map[int]bool

	// quitting gates the final tea.Quit; detached marks an exit that leaves
	// detached `serve`/`run` subprocesses running for automatic reattach.
	quitting            bool
	detached            bool
	tickCount           int
	instancesRefreshing bool

	// lastClick* track table-row clicks for double-click detection (a
	// second click on the same row within doubleClickDelay dispatches
	// Enter). See mouse.go.
	lastClickTab Tab
	lastClickRow int
	lastClickAt  time.Time
}

// New builds the root model with the CLI-equivalent defaults: the log
// viewer tails 64 KiB and the hub search defaults to GGUF models sorted by
// download count with the catalog's default result limit.
func New(svc *Service, rt *RuntimeManager, startTab Tab) *Model {
	m := &Model{
		svc:            svc,
		rt:             rt,
		jobs:           newJobRunner(),
		pending:        map[int]func(any, error) tea.Cmd{},
		supersededJobs: map[int]bool{},
		tab:            startTab,
	}
	m.input = textinput.New()
	m.input.CharLimit = 256
	m.input.Width = 60
	m.logs.tailBytes = 64 * 1024
	m.logs.follow = true
	m.hub.format = aliases.SearchFormatGGUF
	m.hub.sort = aliases.SearchSortDownloads
	m.hub.limit = aliases.SearchDefaultLimit
	m.infer = initInferState()
	return m
}

// Detached reports whether the user exited by detaching rather than
// stopping the active background server/model runs.
func (m *Model) Detached() bool { return m.detached }

// DetachedSummary returns a concise summary of the background runtime left
// running after a detach exit.
func (m *Model) DetachedSummary() string { return m.rt.ActiveSummary() }

// CancelJobs cancels every in-flight background job context (called on TUI
// exit so background goroutines terminate cleanly).
func (m *Model) CancelJobs() {
	m.jobs.CancelAll()
	if m.infer.cancel != nil {
		m.infer.cancel()
	}
}

// NotifyReattached seeds the model state and status banner when `llmmgr
// tui` automatically reattaches to detached sessions on startup.
func (m *Model) NotifyReattached(summary ReattachSummary) {
	if summary.Empty() {
		return
	}
	m.refreshServerStatus()
	msg := "reattached: " + summary.Summary()
	m.addActivity(msg)
	m.setStatus("%s", msg)
}

func (s ServerStatus) sameListener(other ServerStatus) bool {
	return s.Running && other.Running && s.Address == other.Address && s.StartedAt.Equal(other.StartedAt)
}

func (s ServerStatus) verifyingCatalog() bool {
	return s.Running && !s.MetricsUnavailable && s.Metrics.CatalogModelsVerifying > 0
}

// A reload by another client (or a late SIGHUP) can replace the catalog
// without changing a single count.
func (m *Model) refreshServerStatus() bool {
	current := m.rt.ServerStatus()
	changed := current.Metrics.CatalogModelsVerifying != m.server.Metrics.CatalogModelsVerifying ||
		current.verifyingCatalog() != m.server.verifyingCatalog() ||
		current.Metrics.CatalogReloadsTotal != m.server.Metrics.CatalogReloadsTotal
	if !current.sameListener(m.server) {
		m.dash.probe = ""
		m.pendingReload = nil
	} else if m.catalog.reloads == 0 {
		before := m.server.Metrics
		// A timed-out job has a more precise baseline than the dashboard.
		// With no baseline, only act on changes since the last poll.
		if u := m.pendingReload; u != nil && u.cause != nil {
			before.CatalogReloadsTotal, before.CatalogReloadFailuresTotal = u.reloads, u.failures
		}
		switch {
		case current.Metrics.CatalogReloadFailuresTotal > before.CatalogReloadFailuresTotal && m.statusMsg != errReloadRejected.Error():
			m.setStatusErr("%v", errReloadRejected)
			m.addActivity(m.statusMsg)
		case m.pendingReload != nil && current.Metrics.CatalogReloadsTotal > before.CatalogReloadsTotal:
			m.setStatus("catalog reloaded: %d model(s), %d provisioned", current.TotalCatalogCount, current.ProvisionedCount)
			m.addActivity(m.statusMsg)
		}
	}
	m.server = current
	m.clampClusterCursor()
	if m.catalog.reloads > 0 {
		m.catalog.reloadChanged = m.catalog.reloadChanged || changed
		return false
	}
	changed = changed || m.catalog.reloadChanged
	m.catalog.reloadChanged = false
	return changed
}

// Publish listener changes before accepting another key. A server event
// can also carry a catalog change while the user is on the Catalog tab.
func (m *Model) refreshServerView() tea.Cmd {
	if m.refreshServerStatus() && m.tab == TabCatalog {
		return m.refreshCatalog()
	}
	return nil
}

// detachedRefreshedMsg marks the completion of an async detached-session
// liveness + /metrics poll.
type detachedRefreshedMsg struct{ summaryOnly bool }

func (m *Model) refreshDetachedCmd() tea.Cmd {
	if m.detachedRefreshing {
		return nil
	}
	m.detachedRefreshing = true
	rt := m.rt
	includeCluster := m.tab == TabDashboard
	return func() tea.Msg {
		rt.refreshDetached(context.Background(), includeCluster)
		return detachedRefreshedMsg{summaryOnly: !includeCluster}
	}
}

// Only the event loop writes to the visible feed.
func (m *Model) drainActivity() {
	if m.svc == nil {
		return
	}
	q := &m.svc.pendingActivity
	q.Lock()
	lines, omitted := q.lines, q.omitted
	q.lines, q.omitted = nil, 0
	q.Unlock()
	for _, line := range lines {
		m.addActivity(line)
	}
	if omitted > 0 {
		// The notice itself takes one of the available feed lines.
		m.addActivity(fmt.Sprintf("warning: %d earlier service messages omitted", omitted+1))
	}
}

// Init starts the hardware probe, the tick, the (single) runtime event
// subscription and the initial data load of the start tab.
func (m *Model) Init() tea.Cmd {
	var checkModels tea.Cmd
	if m.tab != TabModels {
		checkModels = m.refreshModels()
	}
	warm := m.warmCatalog()
	return tea.Batch(m.loadHardware(), tickCmd(), m.watchEvents(), m.refreshTab(), m.refreshInstances(), checkModels, warm)
}

// loadHardware probes the host asynchronously through the shared cached
// service prober.
func (m *Model) loadHardware() tea.Cmd {
	return func() tea.Msg {
		snap, err := m.svc.DetectHardware(context.Background())
		return hardwareMsg{snap: snap, err: err}
	}
}

// hardwareMsg carries the hardware probe result.
type hardwareMsg struct {
	snap hwdetect.Snapshot
	err  error
}

// A catalog refresh or another job may have completed a newer scan before
// a startup message arrives. Updating the badge must never start a probe.
func (m *Model) syncHardwareBadge() {
	if snap, ok := m.svc.prober.Latest(); ok {
		m.hw, m.hwLoaded, m.hwErr = snap, true, ""
	}
}

// startJob launches one background job with an optional completion
// handler (invoked in Update, so tab state mutates safely). The handler's
// returned tea.Cmd (e.g. a follow-up refresh) is chained into the next
// message batch.
func (m *Model) startJob(label string, fn func(ctx context.Context, emit jobEmitter) (any, error), onDone func(value any, err error) tea.Cmd) tea.Cmd {
	id, cmd := m.jobs.start(label, fn)
	if onDone != nil {
		m.pending[id] = onDone
	}
	return cmd
}

func (m *Model) startReplaceableJob(slot *int, label string, fn func(ctx context.Context, emit jobEmitter) (any, error), onDone func(value any, err error) tea.Cmd) tea.Cmd {
	if slot != nil && *slot != 0 {
		prev := *slot
		if _, stillPending := m.pending[prev]; stillPending {
			m.jobs.Cancel(prev)
			delete(m.pending, prev)
			if m.supersededJobs == nil {
				m.supersededJobs = map[int]bool{}
			}
			m.supersededJobs[prev] = true
		}
	}
	id, cmd := m.jobs.start(label, fn)
	if onDone != nil {
		m.pending[id] = onDone
	}
	if slot != nil {
		*slot = id
	}
	return cmd
}

// setStatus records the footer status message.
func (m *Model) setStatus(format string, args ...any) {
	m.pendingReload = nil
	m.statusMsg = fmt.Sprintf(format, args...)
	m.statusIsErr = false
}

// setStatusErr records the footer error message.
func (m *Model) setStatusErr(format string, args ...any) {
	m.setStatus(format, args...)
	m.statusIsErr = true
}

const activityLimit = 200

// addActivity appends one event to the bounded activity feed.
func (m *Model) addActivity(text string) {
	if len(m.activity) < activityLimit {
		m.activity = append(m.activity, "")
	}
	copy(m.activity[1:], m.activity[:len(m.activity)-1])
	m.activity[0] = text
}

// openModal opens one modal.
func (m *Model) openModal(mod activeModal) tea.Cmd {
	m.modal = mod
	if f, ok := mod.(*formModal); ok {
		return f.focusInput()
	}
	if p, ok := mod.(*paletteModal); ok {
		return p.filter.Focus()
	}
	return nil
}

// setTab switches to one tab (refreshing its data).
func (m *Model) setTab(t Tab) tea.Cmd {
	if m.tab == t {
		return m.refreshTab()
	}
	if m.inputMode != "" {
		m.inputMode = ""
		m.input.Blur()
		m.input.SetValue("")
	}
	if m.infer.inPrompt {
		m.infer.inPrompt = false
		m.infer.promptInput.Blur()
	}
	m.tab = t
	return m.refreshTab()
}

// Only an explicit refresh asks for another full provisioning check.
func (m *Model) recheckTab() tea.Cmd {
	if m.tab == TabCatalog {
		if m.catalog.duringRefresh != nil {
			if !m.catalog.refreshForced || m.catalog.refreshPending {
				m.catalog.refreshPending = true
				m.catalog.forcePending = true
			}
			return nil
		}
		return m.loadCatalog(true)
	}
	return m.refreshTab()
}

// refreshTab reloads the active tab's data.
func (m *Model) refreshTab() tea.Cmd {
	switch m.tab {
	case TabDashboard:
		return tea.Batch(m.refreshDetachedCmd(), m.refreshInstances())
	case TabModels:
		return tea.Batch(m.refreshModels(), m.refreshInstances())
	case TabHub:
		return m.refreshHub()
	case TabInfer:
		return m.refreshInfer()
	case TabEngines:
		return m.refreshEngines()
	case TabCatalog:
		if m.catalog.duringRefresh != nil {
			return nil
		}
		return m.refreshCatalog()
	case TabAliasesProfiles:
		return m.refreshAliasesProfiles()
	case TabLogs:
		return m.refreshLogs()
	case TabBench:
		return m.refreshBench()
	case TabConfig:
		return m.refreshConfig()
	}
	return nil
}

// Update is the root message router.
func (m *Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		return m, nil

	case hardwareMsg:
		if msg.err != nil {
			m.hwErr = msg.err.Error()
		} else {
			m.hw = msg.snap
			m.hwErr = ""
			m.hwLoaded = true
		}
		m.syncHardwareBadge()
		return m, nil

	case runtimeEventMsg:
		m.addActivity(msg.event.Message)
		if msg.event.IsError {
			m.setStatusErr("%s", msg.event.Message)
		}
		// Re-arm the (single) event subscription; lifecycle events
		// also refresh the instance table.
		cmd := m.watchEvents()
		if msg.event.Kind == EventServer {
			refresh := m.refreshServerView()
			return m, tea.Batch(cmd, refresh, m.refreshInstances())
		}
		if msg.event.Kind == EventRun {
			return m, tea.Batch(cmd, m.refreshInstances())
		}
		return m, cmd

	case jobResult:
		// Drain the job's warnings before posting its summary, so the
		// newest-first feed shows both together even before the next tick.
		m.drainActivity()
		m.syncHardwareBadge()
		if m.supersededJobs[msg.ID] {
			delete(m.supersededJobs, msg.ID)
			delete(m.pending, msg.ID)
			return m, nil
		}
		handler, ok := m.pending[msg.ID]
		delete(m.pending, msg.ID)
		if u, ok := errors.AsType[*unconfirmedReload](msg.Err); ok || errors.Is(msg.Err, errReloadRejected) {
			m.setStatusErr("%v", msg.Err)
			m.pendingReload = u
			m.addActivity(m.statusMsg)
		} else if errors.Is(msg.Err, context.Canceled) {
			m.setStatus("stopped %s", msg.Label)
			m.addActivity(fmt.Sprintf("job %s stopped", msg.Label))
		} else if msg.Err != nil {
			m.setStatusErr("%s: %v", msg.Label, msg.Err)
			m.addActivity(fmt.Sprintf("job %s failed: %v", msg.Label, msg.Err))
		} else {
			m.addActivity(fmt.Sprintf("job %s finished", msg.Label))
		}
		if ok && handler != nil {
			return m, handler(msg.Value, msg.Err)
		}
		return m, nil

	case instancesMsg:
		m.instancesRefreshing = false
		m.instances = msg.instances
		m.clampClusterCursor()
		if !msg.checkedIPs && m.needsRouterIPs() {
			// The dashboard opened during an off-tab refresh. Keep the
			// previous addresses until the new discovery finishes.
			return m, m.refreshInstances()
		}
		m.dash.ips = msg.ips
		return m, nil

	case downloadsMsg:
		m.applyDownloadsMsg(msg)
		return m, nil

	case logEntriesMsg:
		if msg.err != nil {
			m.setStatusErr("logs: %v", msg.err)
			return m, nil
		}
		return m, m.applyLogEntries(msg.entries)

	case logPreviewMsg:
		if cur, ok := m.selectedLogEntry(); ok && cur.ID == msg.id {
			m.logs.previewID = msg.id
			m.logs.previewContent = msg.content
			m.logs.previewErr = msg.err
		}
		return m, nil

	case logContentMsg:
		if msg.err != "" {
			m.setStatusErr("log %s: %s", msg.id, msg.err)
			return m, nil
		}
		if msg.id == m.logs.openedID {
			m.logs.content = msg.content
			if vm, ok := m.modal.(*viewerModal); ok && strings.Contains(vm.title, msg.id) {
				vm.vp.SetContent(msg.content)
				vm.vp.GotoBottom()
			}
		}
		return m, nil

	case detachedRefreshedMsg:
		m.detachedRefreshing = false
		if msg.summaryOnly && m.tab == TabDashboard {
			// The user returned to the dashboard during a background poll.
			return m, tea.Batch(m.refreshServerView(), m.refreshDetachedCmd())
		}
		return m, m.refreshServerView()

	case inferModelsMsg:
		m.handleInferModelsMsg(msg)
		return m, nil

	case inferStreamMsg:
		return m, m.handleInferStreamMsg(msg)

	case tickMsg:
		m.drainActivity()
		catalogChanged := m.refreshServerStatus()
		m.tickCount++
		cmds := []tea.Cmd{tickCmd(), m.tickLogs()}
		select {
		case <-m.catalog.warming:
			catalogChanged = true
		default:
		}
		if catalogChanged && m.tab == TabCatalog {
			cmds = append(cmds, m.refreshCatalog())
		}
		// Pace external-lease/instance store polling (every ~2s when idle,
		// ~0.8s while a runtime is active) instead of hammering flock+JSON on
		// every 400ms tick; lifecycle events still trigger instant refreshes.
		instEvery := 5
		active := m.rt.HasActiveRuntime()
		if active {
			instEvery = 2
		}
		if m.tickCount%instEvery == 0 {
			if cmd := m.refreshInstances(); cmd != nil {
				cmds = append(cmds, cmd)
			}
		}
		if m.tickCount%3 == 0 && (active || m.tab == TabDashboard) {
			cmds = append(cmds, m.refreshDetachedCmd())
		}
		// While the Downloads sub-tab is open, periodically rescan so
		// CLI-started pulls (other processes) appear and their progress
		// keeps updating without a manual refresh. refreshDownloads
		// coalesces concurrent rescans and runs silently via downloadsMsg.
		if m.tab == TabHub && m.hub.inDownloads && m.tickCount%5 == 0 {
			cmds = append(cmds, m.refreshDownloads())
		}
		return m, tea.Batch(cmds...)
	}

	// Terminal-native copy/selection: ignore Shift-modified mouse events on
	// BOTH modals and the root screen (docs/tui.md).
	if mouseMsg, ok := msg.(tea.MouseMsg); ok && mouseMsg.Shift {
		return m, nil
	}

	// Modal routing has priority (modals handle their own mouse events).
	if m.modal != nil {
		cur := m.modal
		cmd, closed := cur.update(m, msg)
		if closed && m.modal == cur {
			m.modal = nil
		}
		return m, cmd
	}

	// Mouse events on the root screen: tab strip, action buttons, table
	// rows and the wheel (see mouse.go).
	if mouseMsg, ok := msg.(tea.MouseMsg); ok {
		return m.handleMouse(mouseMsg)
	}

	// Inline input mode (filters).
	if m.inputMode != "" {
		if keyMsg, ok := msg.(tea.KeyMsg); ok {
			switch keyMsg.Type {
			case tea.KeyCtrlC:
				m.inputMode = ""
				m.input.Blur()
				m.input.SetValue("")
				return m.requestQuit()
			case tea.KeyEsc:
				m.inputMode = ""
				m.input.Blur()
				m.input.SetValue("")
				return m, nil
			case tea.KeyEnter:
				value := strings.TrimSpace(m.input.Value())
				m.inputMode = ""
				m.input.Blur()
				m.input.SetValue("")
				return m, m.submitFilter(value)
			}
			var cmd tea.Cmd
			m.input, cmd = m.input.Update(msg)
			return m, cmd
		}
		return m, nil
	}

	if keyMsg, ok := msg.(tea.KeyMsg); ok {
		// Inline Infer prompt mode captures typing directly (Ctrl+C still quits).
		if m.tab == TabInfer && m.infer.inPrompt {
			if keyMsg.Type == tea.KeyCtrlC {
				m.infer.inPrompt = false
				m.infer.promptInput.Blur()
				return m.requestQuit()
			}
			return m.updateInfer(keyMsg)
		}
		// Global keys. Tabs that bind "q" or "r" to their own actions
		// (Hub quants, Models run, …) keep those bindings.
		switch {
		case keyMsg.Type == tea.KeyCtrlC:
			return m.requestQuit()
		case keyMsg.String() == "q" && (m.tab != TabHub || m.hub.inDownloads) && m.tab != TabAliasesProfiles:
			return m.requestQuit()
		case keyMsg.Type == tea.KeyCtrlP || keyMsg.String() == ":":
			return m, m.openModal(newPaletteModal(m.paletteActions()))
		case keyMsg.String() == "?":
			return m, m.openModal(newViewerModal("Keyboard Shortcuts", helpText(), m.width, m.height))
		case keyMsg.Type == tea.KeyTab:
			next := (int(m.tab) + 1) % len(tabNames)
			return m, m.setTab(Tab(next))
		case keyMsg.Type == tea.KeyShiftTab:
			prev := (int(m.tab) - 1 + len(tabNames)) % len(tabNames)
			return m, m.setTab(Tab(prev))
		case keyMsg.Type == tea.KeyF5:
			return m, m.recheckTab()
		case (keyMsg.Type == tea.KeyPgUp || keyMsg.Type == tea.KeyPgDown) && m.tab != TabInfer:
			dir := 1
			if keyMsg.Type == tea.KeyPgUp {
				dir = -1
			}
			return m, m.pageTable(dir)
		case keyMsg.Type == tea.KeyEsc:
			if cmd, cleared := m.clearActiveFilter(); cleared {
				return m, cmd
			}
		}
		if keyMsg.Type == tea.KeyRunes && len(keyMsg.Runes) == 1 {
			d := keyMsg.Runes[0]
			if d >= '1' && d <= '9' {
				return m, m.setTab(Tab(int(d) - '1'))
			}
			// With ten tabs the tenth (Config) keeps a digit: '0'.
			if d == '0' && len(tabNames) >= 10 {
				return m, m.setTab(Tab(len(tabNames) - 1))
			}
		}
		// Tab-specific keys.
		return m.updateTab(keyMsg)
	}
	return m, nil
}

// viewTab renders the active tab's body.
func (m *Model) viewTab() string {
	switch m.tab {
	case TabDashboard:
		return m.viewDashboard()
	case TabModels:
		return m.viewModels()
	case TabHub:
		return m.viewHub()
	case TabInfer:
		return m.viewInfer()
	case TabEngines:
		return m.viewEngines()
	case TabCatalog:
		return m.viewCatalog()
	case TabAliasesProfiles:
		return m.viewAliasesProfiles()
	case TabLogs:
		return m.viewLogs()
	case TabBench:
		return m.viewBench()
	case TabConfig:
		return m.viewConfig()
	}
	return ""
}

// paletteActions lists every quick action of the command palette.
func (m *Model) paletteActions() []paletteAction {
	actions := make([]paletteAction, 0, len(tabNames)+12)
	for i, name := range tabNames {
		tab := Tab(i)
		keyNum := i + 1
		if i == 9 {
			keyNum = 0
		}
		actions = append(actions, paletteAction{
			Title: "Go to " + name,
			Hint:  fmt.Sprintf("tab %d", keyNum),
			Run: func(m *Model) tea.Cmd {
				return m.setTab(tab)
			},
		})
	}
	actions = append(actions,
		paletteAction{Title: "Refresh current view", Hint: "F5", Run: func(m *Model) tea.Cmd { return m.recheckTab() }},
		paletteAction{Title: "Start router server (defaults)", Hint: "serve", Run: func(m *Model) tea.Cmd { return m.startServer(ServerStartOpts{}) }},
		paletteAction{Title: "Monitor cluster", Hint: "Dashboard c", Run: func(m *Model) tea.Cmd { return m.openClusterMonitor() }},
		paletteAction{Title: "Edit router & cluster defaults", Hint: "Config C", Run: func(m *Model) tea.Cmd { return m.routerConfigForm(true) }},
		paletteAction{Title: "Configure & start router server", Hint: "serve options", Run: func(m *Model) tea.Cmd { return m.openServeForm() }},
		paletteAction{Title: "Stop router server", Hint: "serve", Run: func(m *Model) tea.Cmd { return m.stopServer() }},
		paletteAction{Title: "Hot-reload server catalog", Hint: "serve", Run: func(m *Model) tea.Cmd { return m.reloadServerCatalog() }},
		paletteAction{Title: "Pull a model", Hint: "pull", Run: func(m *Model) tea.Cmd { return m.openPullForm("") }},
		paletteAction{Title: "Check model updates", Hint: "downloads", Run: func(m *Model) tea.Cmd { return m.checkModelUpdatesJob("", "") }},
		paletteAction{Title: "Import a local model", Hint: "import", Run: func(m *Model) tea.Cmd { return m.openImportForm("") }},
		paletteAction{Title: "Scan-import a directory", Hint: "import --scan", Run: func(m *Model) tea.Cmd { return m.openScanImportForm() }},
		paletteAction{Title: "Add external engine", Hint: "external-engines.toml", Run: func(m *Model) tea.Cmd { return m.openExternalEngineForm("") }},
		paletteAction{Title: "Edit storage paths (config.toml overrides)", Hint: "config", Run: func(m *Model) tea.Cmd { return m.openPathsForm() }},
		paletteAction{Title: "Edit session registry overrides", Hint: "Config R", Run: func(m *Model) tea.Cmd { return m.openRegistryOverrideForm() }},
		paletteAction{Title: "Search Hugging Face", Hint: "search", Run: func(m *Model) tea.Cmd { return m.openSearchForm() }},
		paletteAction{Title: "Quant browser", Hint: "quants", Run: func(m *Model) tea.Cmd { return m.openQuantsForm("") }},
		paletteAction{Title: "Run a model", Hint: "run", Run: func(m *Model) tea.Cmd { return m.openRunForm("") }},
		paletteAction{Title: "Quit", Hint: "q", Run: func(m *Model) tea.Cmd {
			_, cmd := m.requestQuit()
			return cmd
		}},
	)
	return actions
}

func (m *Model) activeFilterTarget() (filter *string, cursor *int, resetOnSubmit bool, onChange func() tea.Cmd) {
	switch m.tab {
	case TabModels:
		return &m.models.filter, &m.models.cursor, false, m.refreshModels
	case TabHub:
		if m.hub.inDownloads {
			return &m.downloads.filter, &m.downloads.cursor, true, nil
		}
	case TabEngines:
		return &m.engines.filter, &m.engines.cursor, true, nil
	case TabCatalog:
		return &m.catalog.filter, &m.catalog.cursor, true, nil
	case TabAliasesProfiles:
		if m.aliasesProfiles.view == 0 {
			return &m.aliasesProfiles.filter, &m.aliasesProfiles.cursor, true, nil
		}
	case TabBench:
		return &m.bench.filter, &m.bench.cursor, false, m.refreshBench
	case TabLogs:
		return &m.logs.filter, &m.logs.cursor, true, m.loadSelectedLogPreview
	}
	return nil, nil, false, nil
}

// submitFilter routes a committed inline filter to the active tab.
func (m *Model) submitFilter(value string) tea.Cmd {
	filter, cursor, resetCursor, onChange := m.activeFilterTarget()
	if filter == nil {
		return nil
	}
	*filter = value
	if resetCursor && cursor != nil {
		*cursor = 0
	}
	if onChange != nil {
		return onChange()
	}
	return nil
}

// clearActiveFilter clears the active tab's inline filter when non-empty.
func (m *Model) clearActiveFilter() (tea.Cmd, bool) {
	filter, cursor, _, onChange := m.activeFilterTarget()
	if filter == nil || *filter == "" {
		return nil, false
	}
	*filter = ""
	if cursor != nil {
		*cursor = 0
	}
	m.setStatus("filter cleared")
	if onChange != nil {
		return onChange(), true
	}
	return nil, true
}

// updateTab routes a key message to the active tab's handler.
func (m *Model) updateTab(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch m.tab {
	case TabDashboard:
		return m.updateDashboard(key)
	case TabModels:
		return m.updateModels(key)
	case TabHub:
		return m.updateHub(key)
	case TabInfer:
		return m.updateInfer(key)
	case TabEngines:
		return m.updateEngines(key)
	case TabCatalog:
		return m.updateCatalog(key)
	case TabAliasesProfiles:
		return m.updateAliasesProfiles(key)
	case TabLogs:
		return m.updateLogs(key)
	case TabBench:
		return m.updateBench(key)
	case TabConfig:
		return m.updateConfig(key)
	}
	return m, nil
}

// requestQuit prompts to detach or stop active server/runs when any are
// live, then quits (when detached, cmd_tui leaves background subprocesses
// alive for automatic reattach; otherwise it guarantees ShutdownAll).
func (m *Model) requestQuit() (tea.Model, tea.Cmd) {
	if m.rt.HasActiveRuntime() {
		cmd := m.openModal(&quitModal{
			title:     "Quit llmmgr TUI",
			summary:   m.rt.ActiveSummary(),
			canDetach: m.rt.CanDetach(),
			onDetach: func(m *Model) tea.Cmd {
				m.detached = true
				m.quitting = true
				return tea.Quit
			},
			onStopAll: func(m *Model) tea.Cmd {
				m.detached = false
				m.quitting = true
				return tea.Quit
			},
		})
		return m, cmd
	}
	m.detached = false
	m.quitting = true
	return m, tea.Quit
}

// View renders the full screen.
func (m *Model) View() string {
	if m.width == 0 || m.height == 0 {
		return "loading…"
	}
	progress := m.viewProgress(time.Now())
	m.progressVisible = progress != ""
	height := m.layoutHeight()
	if height == 0 {
		return progress
	}
	if m.modal != nil {
		out := m.modal.view(m.width, height)
		if m.progressVisible {
			return fitToHeight(out, height) + "\n" + progress
		}
		return out
	}

	// Leave the footer and its click targets on the last terminal row.
	var rows []string
	if height > 1 {
		content := strings.Join([]string{m.viewHeader(), m.viewTabs(), m.viewButtonBar(), m.viewTab()}, "\n")
		rows = append(rows, fitToHeight(content, height-1))
	}
	if m.progressVisible {
		rows = append(rows, progress)
	}
	return strings.Join(append(rows, m.viewFooter()), "\n")
}

// layoutHeight excludes the optional job row from tab and modal layouts.
func (m *Model) layoutHeight() int {
	return m.height - boolInt(m.progressVisible)
}

// viewHeader renders the persistent top bar.
func (m *Model) viewHeader() string {
	version := m.svc.cfg.Version
	if version == "" {
		version = "dev"
	}
	brand := brandStyle.Render("llmmgr") + mutedStyle.Render(" "+version)

	// Hardware badge.
	hwBadge := badge("muted", "hardware: unknown")
	if m.hwErr != "" {
		hwBadge = badge("err", "hw: "+m.hwErr)
	} else if m.hwLoaded {
		hwBadge = hardwareBadge(m.hw)
	}

	// Server pill.
	serverPill := pill("○ SERVE stopped", "muted")
	if m.server.Running {
		serverPill = pill("● SERVE running", "ok")
	}

	// Active runs pill.
	runCount := 0
	for _, inst := range m.instances {
		if inst.Source == "tui-run" {
			runCount++
		}
	}
	runStyle := "muted"
	if runCount > 0 {
		runStyle = "active"
	}
	runs := fmt.Sprintf("● %d model runs", runCount)
	if runCount == 1 {
		runs = "● 1 model run"
	}
	runsPill := pill(runs, runStyle)

	line := fmt.Sprintf("%s  %s  %s  %s", brand, hwBadge, serverPill, runsPill)
	if lipglossWidth(line) > m.width {
		line = fmt.Sprintf("%s  %s  %s", brand, serverPill, runsPill)
	}
	if lipglossWidth(line) > m.width {
		line = serverPill + "  " + runsPill
	}
	if lipglossWidth(line) > m.width {
		line = truncateLine(line, m.width)
	}
	return line
}

// compactTabNames are the compact tab labels used when the full-width tab
// strip does not fit the terminal (100–120 column terminals keep every tab
// visible, Config included).
var compactTabNames = []string{
	"Dash", "Models", "Hub", "AI", "Engines", "Catalog", "Aliases", "Logs", "Bench", "Config",
}

// viewTabs renders the tab strip: the full "[n] Name" labels while they
// fit the terminal width, otherwise the compact "n:Name" labels with zero
// padding so all ten tabs (Config included) stay on one line.
func (m *Model) viewTabs() string {
	full := m.renderTabStrip(false)
	if m.width <= 0 || lipglossWidth(full) <= m.width {
		return full
	}
	compact := m.renderTabStrip(true)
	if m.width > 0 && lipglossWidth(compact) > m.width {
		return truncateLine(compact, m.width)
	}
	return compact
}

// renderTabStrip renders one tab strip via the shared layoutTabStrip
// helper so rendering and mouse hit-testing can never drift.
func (m *Model) renderTabStrip(compact bool) string {
	_, strip := m.layoutTabStrip(compact)
	return strip
}

// viewFooter renders the status line, key hints and the clickable quick
// buttons ([? Help] / [: Palette]) — or the inline filter bar while a
// text-input mode is active. The layout is shared with the mouse
// hit-testing (layoutFooter in mouse.go), so clicks land exactly on the
// rendered buttons.
func (m *Model) viewFooter() string {
	line, _ := m.layoutFooter()
	return line
}

// tabHint returns the contextual key hints of the active tab.
func (m *Model) tabHint() string {
	switch m.tab {
	case TabDashboard:
		if m.dash.cluster {
			return "v nodes/models · j/k move · Enter details · C defaults · c back · r refresh"
		}
		return "s start · S configure · c cluster · C defaults · x stop · R reload · t probe · n run · X stop instance · l logs · ? help · : palette · q quit"
	case TabModels:
		return "enter inspect · r run · i import · I scan-import · p pull · a aliases · c catalog · e explain · b bench · o optimize · d remove · g/G top/bottom · / filter · ? help"
	case TabHub:
		if m.hub.inDownloads {
			return "Esc hub · j/k move · p pull/resume · x stop · space pause/resume · Enter detail · D discard · U/u check updates · / filter · r refresh · d drop finished"
		}
		if m.hub.inQuants {
			return "j/k move · Enter/p pull · a alias · c catalog · q other ref · D downloads · r reload · Esc back"
		}
		return "s search · f format · o sort · Enter quants · q quant ref · p pull · a alias · c catalog · D downloads"
	case TabInfer:
		return "m model · u unselect · i prompt · t target · p params · x abort · c clear · j/k scroll · r refresh · q quit"
	case TabEngines:
		if m.engines.view == 1 {
			return "v external · [ installed · / filter · h actions · I advanced · Enter/a install+activate · i stage · B build · D details · m mode · f compat · S sync recipes"
		}
		if m.engines.view == 2 {
			return "v installed · [ recipes · n add · E edit · t toggle · Enter/i inspect · e explain · r reload · / filter · h actions"
		}
		return "v recipes · [ external · / filter · h actions · I registry · R check · U update selected · W update all · r reload local"
	case TabCatalog:
		return "Enter detail · r run · n add · e edit · c clone · t toggle router · d remove · g/G top/bottom · R reload server · p pull · / filter · F5 refresh"
	case TabAliasesProfiles:
		if m.aliasesProfiles.view == 0 {
			return "f source filter · / filter · g/G top/bottom · e edit · d delete · p pull · q quants · r run · Enter detail · c catalog · t router · n add global · C add catalog · v profiles"
		}
		return "v switch view · n add · e edit · d delete · r refresh · g/G top/bottom · Enter/s show"
	case TabLogs:
		return "Enter full viewer · d delete · P prune · a live only · v preview/activity · f follow · +/- tail · / filter · c clear activity · r refresh"
	case TabBench:
		return "b benchmark · o optimize · c import community · / filter"
	case TabConfig:
		return "C router & cluster · c monitor · e edit config · p edit storage paths · R registry overrides"
	}
	return "? help"
}

// The instance endpoint maps wildcard listeners to loopback. Use the actual
// bind to decide whether to discover LAN or Tailscale addresses.
func (m *Model) needsRouterIPs() bool {
	return m.tab == TabDashboard && m.server.Running && needsRouterInterfaces(m.server.Address)
}

// refreshInstances reloads the unified instance table (async, coalesced so
// overlapping ticks never pile up concurrent store reads).
func (m *Model) refreshInstances() tea.Cmd {
	if m.instancesRefreshing {
		return nil
	}
	m.instancesRefreshing = true
	rt := m.rt
	discoverIPs := m.needsRouterIPs()
	return func() tea.Msg {
		msg := instancesMsg{instances: rt.ListInstances(context.Background()), checkedIPs: discoverIPs}
		if discoverIPs {
			msg.ips = routerInterfaces()
		}
		return msg
	}
}

// instancesMsg carries the instance table refresh.
type instancesMsg struct {
	instances  []InstanceInfo
	checkedIPs bool
	ips        []interfaceIP
}

// fitToHeight pads or truncates a rendered string to EXACTLY n lines so
// the footer row always lands on terminal row m.height-1.
func fitToHeight(s string, n int) string {
	if n <= 0 {
		return ""
	}
	lines := strings.Split(s, "\n")
	if len(lines) > n {
		return strings.Join(lines[:n], "\n")
	}
	for len(lines) < n {
		lines = append(lines, "")
	}
	return strings.Join(lines, "\n")
}
