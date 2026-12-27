package tui

import (
	"fmt"
	"slices"
	"strings"
	"unicode"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/router"
)

func (m *Model) openClusterMonitor() tea.Cmd {
	m.dash.cluster = true
	m.dash.clusterCursor = 0
	return m.setTab(TabDashboard)
}

func clusterSummary(c *router.ClusterStatus) string {
	if c.Role == config.ClusterRoleWorker {
		state := "retrying"
		if c.Registered {
			state = "registered"
		}
		return "worker · " + state + " · " + c.Master
	}
	count := func(n int, label string) string {
		if n != 1 {
			label += "s"
		}
		return fmt.Sprintf("%d %s", n, label)
	}
	return string(c.Role) + " · " + count(len(c.Nodes), "node") + " · " + count(len(c.Models), "cluster model")
}

// Direct runs have their own endpoints. Keep them separate from router
// offers even if their labels match a catalog ID exactly.
func (m *Model) readyDirectRuns() []InstanceInfo {
	var runs []InstanceInfo
	for _, inst := range m.instances {
		if inst.Source == "tui-run" && inst.ready() {
			runs = append(runs, inst)
		}
	}
	return runs
}

func (m *Model) nodeReadyModels(address string, models []router.ClusterModel) string {
	var names []string
	if address == "local" {
		for _, run := range m.readyDirectRuns() {
			names = append(names, "direct: "+displayID(run.ModelLabel))
		}
	}
	for _, model := range models {
		if slices.Contains(model.Ready, address) {
			names = append(names, displayID(model.ID))
		}
	}
	return orDash(strings.Join(names, ", "))
}

// Either a router snapshot or a direct run update can remove rows.
func (m *Model) clampClusterCursor() {
	m.dash.clusterCursor = min(m.dash.clusterCursor, max(0, m.clusterRowCount()-1))
}

func (m *Model) clusterRowCount() int {
	c := m.server.Metrics.Cluster
	if c == nil {
		return 0
	}
	if m.dash.models {
		return len(m.readyDirectRuns()) + len(c.Models)
	}
	return len(c.Nodes)
}

func (m *Model) clusterRows() int { return max(1, m.bodyBudget()-10) }

func displayID(id string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return '�'
		}
		return r
	}, id)
}

func (m *Model) clusterSelection() string {
	c := m.server.Metrics.Cluster
	count := m.clusterRowCount()
	if count == 0 {
		return ""
	}
	idx := min(m.dash.clusterCursor, count-1)
	if m.dash.models {
		runs := m.readyDirectRuns()
		if idx < len(runs) {
			run := runs[idx]
			return fmt.Sprintf("%s · ready\nLocal direct run · outside the router\nInstance   %s", displayID(run.ModelLabel), displayID(run.InstanceID))
		}
		model := c.Models[idx-len(runs)]
		if model.Status == router.StatusConflict {
			return fmt.Sprintf("%s · conflicting model digests\nWorkers   %s\nUse distinct model IDs or matching weights.", displayID(model.ID), strings.Join(model.Conflicts, ", "))
		}
		return fmt.Sprintf("%s · %s\nReady on   %s\nAvailable  %s", displayID(model.ID), model.Status, orDash(strings.Join(model.Ready, ", ")), strings.Join(model.Providers, ", "))
	}
	node := c.Nodes[idx]
	return fmt.Sprintf("%s · %d/%d slots · %d active · %d queued\nReady on this node   %s", node.Address, node.Occupied, node.MaxLoaded, node.Active, node.Queued, m.nodeReadyModels(node.Address, c.Models))
}

func (m *Model) clusterDetail() tea.Cmd {
	if text := m.clusterSelection(); text != "" {
		return m.openModal(newViewerModal("Cluster details", text, m.width, m.height))
	}
	return nil
}

func (m *Model) viewCluster() string {
	c := m.server.Metrics.Cluster
	if c == nil {
		cfg := m.svc.GetConfig()
		msg := "Router stopped. Press s to start with saved defaults or S for a one-time launch."
		if m.server.Running {
			msg = "No cluster reported. Save a master, worker or mesh role and restart the router."
		}
		if m.server.ClusterPending {
			msg = "Loading cluster status…"
		}
		if m.server.MetricsUnavailable {
			msg = "Metrics unavailable. Check the local router and its API key."
		}
		return pane("Cluster", true, fmt.Sprintf("%s\n\nSaved defaults   %s · %s\n%s\n\n[C] Edit router & cluster defaults    [c] Back", msg, cfg.Cluster.Role.Normalized(), cfg.Router.Bind, m.savedCredentialNote(cfg)), m.width, m.bodyBudget())
	}
	title := "Nodes"
	headers := []string{"node", "seen", "slots", "active", "queued", "ready models"}
	var rows [][]string
	if m.dash.models {
		title = "Models"
		headers = []string{"model", "status", "ready on", "available on"}
		for _, run := range m.readyDirectRuns() {
			rows = append(rows, []string{displayID(run.ModelLabel), badge("ok", "ready"), "local (direct)", "—"})
		}
		for _, model := range c.Models {
			if model.Status == router.StatusConflict {
				rows = append(rows, []string{displayID(model.ID), badge("err", "conflict"), "—", "hidden"})
				continue
			}
			st := string(model.Status)
			rows = append(rows, []string{displayID(model.ID), badge(statusClass(st), st), orDash(strings.Join(model.Ready, ", ")), strings.Join(model.Providers, ", ")})
		}
	} else {
		for _, n := range c.Nodes {
			rows = append(rows, []string{n.Address, clusterSeen(n), fmt.Sprintf("%d/%d", n.Occupied, n.MaxLoaded), fmt.Sprint(n.Active), fmt.Sprint(n.Queued), m.nodeReadyModels(n.Address, c.Models)})
		}
	}
	width := m.paneTableWidth()
	cursor := min(m.dash.clusterCursor, max(0, len(rows)-1))
	table := renderTable(headers, rows, cursor, m.clusterRows(), width)
	if len(rows) == 0 {
		table = mutedStyle.Render("No provisioned models on connected nodes.")
	}
	top := pane(clipCellANSI(title+" · "+clusterSummary(c), width-2), true, table, m.width, m.clusterRows()+4)
	detail := clipPaneLines(strings.Split(m.clusterSelection(), "\n"), width, 3)
	return lipgloss.JoinVertical(lipgloss.Left, top, pane("Selection · Enter for details", false, detail, m.width, 6))
}

// dashboardClusterStatus uses the same live snapshot as the full monitor.
func (m *Model) dashboardClusterStatus(width, height int) string {
	c := m.server.Metrics.Cluster
	switch {
	case !m.server.Running:
		return mutedStyle.Render("Router stopped · C configure")
	case m.server.MetricsUnavailable:
		return errStyle.Render("Metrics unavailable")
	case m.server.ClusterPending:
		return mutedStyle.Render("Loading cluster status…")
	case c == nil:
		return mutedStyle.Render("Standalone · C configure")
	}

	lines := []string{clusterSummary(c)}
	if height >= 3 && len(c.Nodes) > 0 && (height > 3 || len(c.Nodes) == 1) {
		visible := min(height-2, len(c.Nodes))
		if visible < len(c.Nodes) {
			lines[0] = fmt.Sprintf("%s · %d of %d nodes · %d models", c.Role, visible, len(c.Nodes), len(c.Models))
		}
		rows := make([][]string, 0, visible)
		for _, n := range c.Nodes[:visible] {
			rows = append(rows, []string{displayID(n.Address), clusterSeen(n),
				fmt.Sprintf("%d/%d", n.Occupied, n.MaxLoaded), fmt.Sprint(n.Active), fmt.Sprint(n.Queued)})
		}
		lines = append(lines, renderTable([]string{"node", "seen", "slots", "active", "queued"}, rows, -1, height-2, width))
	} else if height >= 2 && len(c.Nodes) > 0 {
		var occupied, capacity, active, queued int
		for _, n := range c.Nodes {
			occupied += n.Occupied
			capacity += n.MaxLoaded
			active += n.Active
			queued += n.Queued
		}
		lines = append(lines, fmt.Sprintf("%d/%d slots · %d active · %d queued", occupied, capacity, active, queued))
	}
	return clipPaneLines(lines, width, height)
}

func clusterSeen(n router.ClusterNode) string {
	if n.Address == "local" {
		return "now"
	}
	seen := fmt.Sprintf("%ds ago", n.AgeSeconds)
	if n.AgeSeconds >= 10 {
		return badge("warn", seen)
	}
	return seen
}
