package tui

// Logs tab: the `llmmgr logs` surface — every instance log (including
// failed starts), a configurable tail size, follow-tail, search filter and
// the app activity feed.

import (
	"context"
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// logsState is the logs tab state.
type logsState struct {
	ids       []string
	cursor    int
	filter    string
	follow    bool
	tailBytes int
	content   string
	openedID  string
	loaded    bool
}

// refreshLogs reloads the instance log list.
func (m *Model) refreshLogs() tea.Cmd {
	svc := m.svc
	return m.startJob("logs", func(_ context.Context, _ jobEmitter) (any, error) {
		return svc.ListLogIDs()
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("logs: %v", err)
			return nil
		}
		m.logs.ids, _ = value.([]string)
		m.logs.loaded = true
		if m.logs.cursor >= len(m.logs.ids) {
			m.logs.cursor = max(0, len(m.logs.ids)-1)
		}
		// Auto-open the requested instance (dashboard "l").
		if m.logs.openedID != "" {
			for i, id := range m.logs.ids {
				if id == m.logs.openedID {
					m.logs.cursor = i
					break
				}
			}
			m.logs.openedID = ""
			m.readLog()
		}
		return nil
	})
}

// readLog loads the selected log into the viewer content.
func (m *Model) readLog() {
	svc := m.svc
	id, ok := m.selectedLogID()
	if !ok {
		return
	}
	content, err := svc.ReadLog(id, m.logs.tailBytes)
	if err != nil {
		m.setStatusErr("%v", err)
		return
	}
	m.logs.content = content
	m.logs.openedID = id
	m.openModal(newViewerModal("Log — "+id, content, m.width, m.height))
}

// selectedLogID returns the cursor-selected log ID (filtered).
func (m *Model) selectedLogID() (string, bool) {
	ids := m.filteredLogIDs()
	if m.logs.cursor >= len(ids) {
		return "", false
	}
	return ids[m.logs.cursor], true
}

// filteredLogIDs applies the search filter to the log list.
func (m *Model) filteredLogIDs() []string {
	q := strings.ToLower(strings.TrimSpace(m.logs.filter))
	if q == "" {
		return m.logs.ids
	}
	var out []string
	for _, id := range m.logs.ids {
		if strings.Contains(strings.ToLower(id), q) {
			out = append(out, id)
		}
	}
	return out
}

// tickLogs re-reads the opened log while follow-tail is on.
func (m *Model) tickLogs() tea.Cmd {
	if !m.logs.follow || m.logs.openedID == "" {
		return nil
	}
	svc := m.svc
	id := m.logs.openedID
	return func() tea.Msg {
		content, err := svc.ReadLog(id, m.logs.tailBytes)
		if err != nil {
			return logContentMsg{id: id, err: err.Error()}
		}
		return logContentMsg{id: id, content: content}
	}
}

// logContentMsg carries a follow-tail re-read.
type logContentMsg struct {
	id      string
	content string
	err     string
}

// updateLogs routes the logs tab keys.
func (m *Model) updateLogs(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	ids := m.filteredLogIDs()
	switch key.String() {
	case "j", "down":
		if m.logs.cursor < len(ids)-1 {
			m.logs.cursor++
		}
		return m, nil
	case "k", "up":
		if m.logs.cursor > 0 {
			m.logs.cursor--
		}
		return m, nil
	case "g":
		m.logs.cursor = 0
		return m, nil
	case "G":
		if len(ids) > 0 {
			m.logs.cursor = len(ids) - 1
		}
		return m, nil
	case "enter":
		m.readLog()
		return m, nil
	case "f": // follow-tail toggle
		m.logs.follow = !m.logs.follow
		m.setStatus("follow-tail: %v", yesNo(m.logs.follow))
		return m, nil
	case "/":
		m.inputMode = "filter logs"
		m.input.SetValue(m.logs.filter)
		m.input.Focus()
		return m, nil
	case "c": // clear the activity feed
		m.activity = nil
		m.setStatus("activity cleared")
		return m, nil
	case "r": // refresh
		return m, m.refreshTab()
	case "+", "=": // grow the tail size
		m.logs.tailBytes = min(m.logs.tailBytes*2, 16*1024*1024)
		m.setStatus("tail size: %s", HumanBytes(int64(m.logs.tailBytes)))
		return m, nil
	case "-": // shrink the tail size
		m.logs.tailBytes = max(m.logs.tailBytes/2, 1024)
		m.setStatus("tail size: %s", HumanBytes(int64(m.logs.tailBytes)))
		return m, nil
	}
	return m, nil
}

// viewLogs renders the log list plus the activity feed.
func (m *Model) viewLogs() string {
	bodyHeight := m.logsPaneHeight()
	leftWidth := m.width / 2
	rightWidth := m.width - leftWidth
	leftInnerW := leftWidth - 4
	headerLine := fmt.Sprintf("tail: %s · follow: %v  (Enter open · f follow · +/- tail · / filter)",
		HumanBytes(int64(m.logs.tailBytes)), yesNo(m.logs.follow))
	header := mutedStyle.Render(truncateLine(headerLine, leftInnerW)) + "\n"
	if m.logs.filter != "" {
		header += mutedStyle.Render(truncateLine("filter: "+m.logs.filter+"  (/ to edit)", leftInnerW)) + "\n"
	}
	ids := m.filteredLogIDs()
	rows := make([][]string, 0, len(ids))
	for _, id := range ids {
		rows = append(rows, []string{id})
	}
	left := pane("Instance Logs (logs)", true, header+renderTable([]string{"instance"}, rows, m.logs.cursor, m.logsTableMaxRows(), leftInnerW), leftWidth, bodyHeight)
	activity := m.activity
	if len(activity) > bodyHeight-4 {
		activity = activity[:max(bodyHeight-4, 1)]
	}
	right := pane("Activity Feed", false, mutedStyle.Render(strings.Join(activity, "\n")), rightWidth, bodyHeight)
	return lipgloss.JoinHorizontal(lipgloss.Top, left, right)
}
