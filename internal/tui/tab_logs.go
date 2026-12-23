package tui

// Logs tab: the `llmmgr logs` surface — every instance & server log
// (including failed starts), live open-writer highlighting (`● LIVE` with
// writer PID/process and resolved model/engine source), live-only filtering,
// an auto-updating inline tail preview pane, full-screen scrollable viewer,
// configurable tail size, follow-tail and toggleable activity feed.

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// logsState is the logs tab state.
type logsState struct {
	entries        []LogEntry
	cursor         int
	filter         string
	liveOnly       bool
	follow         bool
	showActivity   bool
	tailBytes      int
	content        string
	openedID       string
	previewID      string
	previewContent string
	previewErr     string
	loaded         bool
}

// logEntriesMsg carries an asynchronous refresh of the enriched log table.
type logEntriesMsg struct {
	entries []LogEntry
	err     error
}

// logPreviewMsg carries an asynchronous inline tail preview load.
type logPreviewMsg struct {
	id      string
	content string
	err     string
}

// logContentMsg carries a follow-tail re-read for an open full-screen viewer.
type logContentMsg struct {
	id      string
	content string
	err     string
}

// refreshLogs reloads the enriched instance log list (including live
// open-writer detection) asynchronously without flashing the header job
// indicator on periodic polls.
func (m *Model) refreshLogs() tea.Cmd {
	svc := m.svc
	instances := append([]InstanceInfo(nil), m.instances...)
	return func() tea.Msg {
		entries, err := svc.ListLogEntries(context.Background(), instances)
		return logEntriesMsg{entries: entries, err: err}
	}
}

// applyLogEntries updates the log list while preserving selection on the
// currently highlighted log ID across refreshes.
func (m *Model) applyLogEntries(entries []LogEntry) tea.Cmd {
	prevID := ""
	if cur, ok := m.selectedLogEntry(); ok {
		prevID = cur.ID
	}
	m.logs.entries = entries
	m.logs.loaded = true

	// Auto-open a specific log requested from Dashboard ("l").
	if target := m.logs.openedID; target != "" && m.modal == nil {
		m.logs.liveOnly = false
		filtered := m.filteredLogEntries()
		for i, e := range filtered {
			if e.ID == target {
				m.logs.cursor = i
				break
			}
		}
		m.logs.openedID = ""
		m.readLog()
		return m.loadSelectedLogPreview()
	}

	filtered := m.filteredLogEntries()
	if prevID != "" {
		found := false
		for i, e := range filtered {
			if e.ID == prevID {
				m.logs.cursor = i
				found = true
				break
			}
		}
		if !found && m.logs.cursor >= len(filtered) {
			m.logs.cursor = max(0, len(filtered)-1)
		}
	} else if m.logs.cursor >= len(filtered) {
		m.logs.cursor = max(0, len(filtered)-1)
	}
	return m.loadSelectedLogPreview()
}

// loadSelectedLogPreview asynchronously loads the tail of the currently
// selected log for the inline right-hand preview pane.
func (m *Model) loadSelectedLogPreview() tea.Cmd {
	if m.logs.showActivity {
		return nil
	}
	entry, ok := m.selectedLogEntry()
	if !ok {
		m.logs.previewID = ""
		m.logs.previewContent = ""
		m.logs.previewErr = ""
		return nil
	}
	svc := m.svc
	id := entry.ID
	tailBytes := m.logs.tailBytes
	if tailBytes <= 0 || tailBytes > 64*1024 {
		// Inline preview only displays the bottom ~30 lines; cap its read
		// to 32 KiB for snappy cursor movement even when full viewer tail
		// is configured to megabytes.
		tailBytes = 32 * 1024
	}
	return func() tea.Msg {
		content, err := svc.ReadLog(id, tailBytes)
		if err != nil {
			return logPreviewMsg{id: id, err: err.Error()}
		}
		return logPreviewMsg{id: id, content: content}
	}
}

// readLog loads the selected log into the full-screen scrollable viewer modal.
func (m *Model) readLog() {
	svc := m.svc
	entry, ok := m.selectedLogEntry()
	if !ok {
		return
	}
	content, err := svc.ReadLog(entry.ID, m.logs.tailBytes)
	if err != nil {
		m.setStatusErr("%v", err)
		return
	}
	m.logs.content = content
	m.logs.openedID = entry.ID
	title := "Log — " + entry.ID
	if entry.Active {
		title = "● LIVE Log — " + entry.ID
		if entry.WriterPID > 0 {
			title += fmt.Sprintf(" (pid %d)", entry.WriterPID)
		}
	}
	vm := newViewerModal(title, content, m.width, m.height)
	vm.vp.GotoBottom()
	vm.onClose = func(m *Model) {
		m.logs.openedID = ""
	}
	m.openModal(vm)
}

// selectedLogEntry returns the cursor-selected log entry (after filters).
func (m *Model) selectedLogEntry() (LogEntry, bool) {
	entries := m.filteredLogEntries()
	if m.logs.cursor < 0 || m.logs.cursor >= len(entries) {
		return LogEntry{}, false
	}
	return entries[m.logs.cursor], true
}

// filteredLogEntries applies the live-only toggle and substring search
// filter (matching ID, source, writer process, or PID).
func (m *Model) filteredLogEntries() []LogEntry {
	q := strings.ToLower(strings.TrimSpace(m.logs.filter))
	if q == "" && !m.logs.liveOnly {
		return m.logs.entries
	}
	out := make([]LogEntry, 0, len(m.logs.entries))
	for _, e := range m.logs.entries {
		if m.logs.liveOnly && !e.Active {
			continue
		}
		if q != "" {
			pidStr := ""
			if e.WriterPID > 0 {
				pidStr = strconv.Itoa(e.WriterPID)
			}
			hay := strings.ToLower(e.ID + " " + e.Source + " " + e.ModelName + " " + e.EngineName + " " + e.WriterProc + " " + pidStr)
			if !strings.Contains(hay, q) {
				continue
			}
		}
		out = append(out, e)
	}
	return out
}

// activeLogCount reports how many logs are currently being written to by
// open processes.
func (m *Model) activeLogCount() int {
	n := 0
	for _, e := range m.logs.entries {
		if e.Active {
			n++
		}
	}
	return n
}

// tickLogs drives live follow-tail updates for an open full-screen log
// viewer and (when on TabLogs) periodic live-writer & inline-preview refresh.
func (m *Model) tickLogs() tea.Cmd {
	var cmds []tea.Cmd
	if m.logs.follow && m.logs.openedID != "" {
		svc := m.svc
		id := m.logs.openedID
		tailBytes := m.logs.tailBytes
		cmds = append(cmds, func() tea.Msg {
			content, err := svc.ReadLog(id, tailBytes)
			if err != nil {
				return logContentMsg{id: id, err: err.Error()}
			}
			return logContentMsg{id: id, content: content}
		})
	}
	if m.tab == TabLogs {
		// Refresh the log directory & open-writer PIDs every ~4.8s (12 ticks)
		// to avoid scanning /proc/<pid>/fd every second while still picking up
		// newly started or stopped processes automatically.
		if m.tickCount%12 == 0 {
			cmds = append(cmds, m.refreshLogs())
		} else if m.tickCount%2 == 0 && m.logs.follow && !m.logs.showActivity {
			// Stream the inline preview smoothly on intermediate ticks when
			// inspecting an active log.
			if cur, ok := m.selectedLogEntry(); ok && cur.Active {
				cmds = append(cmds, m.loadSelectedLogPreview())
			}
		}
	}
	if len(cmds) == 0 {
		return nil
	}
	return tea.Batch(cmds...)
}

// updateLogs routes the logs tab keys.
func (m *Model) updateLogs(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	entries := m.filteredLogEntries()
	switch key.String() {
	case "j", "down":
		if m.logs.cursor < len(entries)-1 {
			m.logs.cursor++
			return m, m.loadSelectedLogPreview()
		}
		return m, nil
	case "k", "up":
		if m.logs.cursor > 0 {
			m.logs.cursor--
			return m, m.loadSelectedLogPreview()
		}
		return m, nil
	case "g":
		if m.logs.cursor != 0 {
			m.logs.cursor = 0
			return m, m.loadSelectedLogPreview()
		}
		return m, nil
	case "G":
		if len(entries) > 0 && m.logs.cursor != len(entries)-1 {
			m.logs.cursor = len(entries) - 1
			return m, m.loadSelectedLogPreview()
		}
		return m, nil
	case "enter":
		m.readLog()
		return m, nil
	case "d", "delete", "backspace": // delete selected inactive log
		return m, m.openDeleteLogConfirm()
	case "P": // prune all inactive logs
		return m, m.openPruneLogsConfirm()
	case "a": // toggle live-only filter
		m.logs.liveOnly = !m.logs.liveOnly
		m.logs.cursor = 0
		if m.logs.liveOnly {
			m.setStatus("showing only LIVE logs (%d active)", m.activeLogCount())
		} else {
			m.setStatus("showing all logs (%d total, %d live)", len(m.logs.entries), m.activeLogCount())
		}
		return m, m.loadSelectedLogPreview()
	case "v": // toggle right pane: live log preview <-> activity feed
		m.logs.showActivity = !m.logs.showActivity
		if m.logs.showActivity {
			m.setStatus("right pane: Activity Feed")
			return m, nil
		}
		m.setStatus("right pane: Live Log Preview")
		return m, m.loadSelectedLogPreview()
	case "f": // follow-tail toggle
		m.logs.follow = !m.logs.follow
		m.setStatus("follow-tail: %v", yesNo(m.logs.follow))
		if m.logs.follow {
			return m, m.loadSelectedLogPreview()
		}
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
		return m, m.refreshLogs()
	case "+", "=": // grow the tail size
		m.logs.tailBytes = min(m.logs.tailBytes*2, 16*1024*1024)
		m.setStatus("tail size: %s", HumanBytes(int64(m.logs.tailBytes)))
		return m, m.loadSelectedLogPreview()
	case "-": // shrink the tail size
		m.logs.tailBytes = max(m.logs.tailBytes/2, 1024)
		m.setStatus("tail size: %s", HumanBytes(int64(m.logs.tailBytes)))
		return m, m.loadSelectedLogPreview()
	}
	return m, nil
}

// openDeleteLogConfirm validates that the selected log is inactive and opens
// a confirmation modal before deleting it. Active logs are refused immediately
// with a clear error status (and re-verified inside Service.DeleteLog).
func (m *Model) openDeleteLogConfirm() tea.Cmd {
	entry, ok := m.selectedLogEntry()
	if !ok {
		m.setStatusErr("no log selected")
		return nil
	}
	if entry.Active {
		if entry.WriterPID > 0 {
			m.setStatusErr("cannot delete active log %s (still written by pid %d)", entry.ID, entry.WriterPID)
		} else {
			m.setStatusErr("cannot delete active log %s (still active)", entry.ID)
		}
		return nil
	}
	svc := m.svc
	instances := append([]InstanceInfo(nil), m.instances...)
	body := fmt.Sprintf("Delete log %s (%s)?\nSource: %s",
		entry.ID, HumanBytes(entry.Size), orDash(entry.Source))
	return m.openModal(&confirmModal{
		title: "Delete log",
		body:  body,
		onConfirm: func(m *Model) tea.Cmd {
			return m.startJob("delete log", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.DeleteLog(ctx, instances, entry.ID, false)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("delete log: %v", err)
					return m.refreshLogs()
				}
				res, _ := value.(DeleteLogResult)
				if m.logs.previewID == res.ID {
					m.logs.previewID = ""
					m.logs.previewContent = ""
					m.logs.previewErr = ""
				}
				m.setStatus("deleted log %s (%s freed)", res.ID, HumanBytes(res.BytesFreed))
				m.addActivity(fmt.Sprintf("deleted log %s (%s)", res.ID, HumanBytes(res.BytesFreed)))
				return m.refreshLogs()
			})
		},
	})
}

// openPruneLogsConfirm counts inactive logs and opens a confirmation modal
// showing how many files and bytes will be freed, or reports a friendly status
// when there are 0 inactive logs to prune.
func (m *Model) openPruneLogsConfirm() tea.Cmd {
	var inactiveCount, activeCount int
	var inactiveBytes int64
	for _, e := range m.logs.entries {
		if e.Active {
			activeCount++
			continue
		}
		inactiveCount++
		inactiveBytes += e.Size
	}
	if inactiveCount == 0 {
		if activeCount > 0 {
			m.setStatus("no inactive logs to prune (%d active kept)", activeCount)
		} else {
			m.setStatus("no inactive logs to prune")
		}
		return nil
	}
	body := fmt.Sprintf("Delete %d inactive log(s) (%s)?", inactiveCount, HumanBytes(inactiveBytes))
	if activeCount > 0 {
		body += fmt.Sprintf("\n(%d active LIVE log(s) will be kept.)", activeCount)
	} else {
		body += "\n(Active logs are never pruned.)"
	}
	svc := m.svc
	instances := append([]InstanceInfo(nil), m.instances...)
	return m.openModal(&confirmModal{
		title: "Prune inactive logs",
		body:  body,
		onConfirm: func(m *Model) tea.Cmd {
			return m.startJob("prune logs", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.PruneLogs(ctx, instances, false)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("prune logs: %v", err)
					return m.refreshLogs()
				}
				res, _ := value.(PruneLogsResult)
				if len(res.Removed) == 0 {
					m.setStatus("no inactive logs to prune")
				} else {
					m.setStatus("pruned %d log(s), freed %s", len(res.Removed), HumanBytes(res.BytesFreed))
					m.addActivity(fmt.Sprintf("pruned %d inactive log(s), freed %s", len(res.Removed), HumanBytes(res.BytesFreed)))
				}
				return m.refreshLogs()
			})
		},
	})
}

// formatLogRowSource builds the concise human-readable source column for a
// log row: highlights writer PID for live logs and includes a short ID hint.
func formatLogRowSource(e LogEntry) string {
	label := e.Source
	if label == "" {
		label = e.ID
	}
	if e.Active && e.WriterPID > 0 {
		return fmt.Sprintf("%s [pid %d]", label, e.WriterPID)
	}
	// Show the log ID alongside resolved source when they differ so users
	// can distinguish multiple runs of the same model at a glance.
	if label != e.ID {
		return fmt.Sprintf("%s · %s", label, shortLogID(e.ID))
	}
	return label
}

// shortLogID compacts long `<12hex>-<12hex>-<N>` or `tui-serve-<ts>` stems
// for the table while preserving the distinguishing suffix.
func shortLogID(id string) string {
	if strings.HasPrefix(id, "tui-serve-") && len(id) > 16 {
		return "serve-…" + id[len(id)-4:]
	}
	if strings.HasPrefix(id, "tui-run-") && len(id) > 14 {
		return "run-…" + id[len(id)-4:]
	}
	parts := strings.Split(id, "-")
	if len(parts) >= 3 && len(parts[0]) == 12 && len(parts[1]) == 12 {
		return "#" + strings.Join(parts[2:], "-")
	}
	return id
}

// viewLogs renders the enriched instance log list on the left (highlighting
// logs currently being written to by open processes) and either the live
// inline log preview or the activity feed on the right.
func (m *Model) viewLogs() string {
	bodyHeight := m.logsPaneHeight()
	leftWidth := m.width / 2
	rightWidth := m.width - leftWidth
	leftInnerW := leftWidth - 4

	liveCount := m.activeLogCount()
	totalCount := len(m.logs.entries)
	livePart := mutedStyle.Render("0 live")
	if liveCount > 0 {
		livePart = okStyle.Render(fmt.Sprintf("● %d live", liveCount))
	}
	modeTag := ""
	if m.logs.liveOnly {
		modeTag = " · LIVE ONLY"
	}
	metaTail := fmt.Sprintf(" · %d total%s · tail: %s · follow: %s",
		totalCount, modeTag, HumanBytes(int64(m.logs.tailBytes)), yesNo(m.logs.follow))
	header := truncateLine(livePart+mutedStyle.Render(metaTail), leftInnerW) + "\n"
	if m.logs.filter != "" {
		header += mutedStyle.Render(truncateLine("filter: "+m.logs.filter+"  (/ to edit, Esc clears)", leftInnerW)) + "\n"
	}

	now := time.Now()
	entries := m.filteredLogEntries()
	rows := make([][]string, 0, len(entries))
	for _, e := range entries {
		state := badge("muted", "○ idle")
		if e.Active {
			state = badge("ok", "● LIVE")
		}
		rows = append(rows, []string{
			state,
			formatLogRowSource(e),
			HumanBytes(e.Size),
			formatRelativeAge(e.ModTime, now),
		})
	}
	leftTitle := "Instance Logs (logs)"
	if liveCount > 0 {
		leftTitle = fmt.Sprintf("Instance Logs — %d LIVE", liveCount)
	}
	leftBody := header + renderTable(
		[]string{"state", "source / log", "size", "age"},
		rows, m.logs.cursor, m.logsTableMaxRows(), leftInnerW,
	)
	if len(entries) == 0 && m.logs.liveOnly {
		leftBody = header + mutedStyle.Render("  no active open logs (press a to show all logs)")
	}
	left := pane(leftTitle, true, leftBody, leftWidth, bodyHeight)

	var right string
	if m.logs.showActivity {
		activity := m.activity
		if len(activity) > bodyHeight-4 {
			activity = activity[:max(bodyHeight-4, 1)]
		}
		rightBody := mutedStyle.Render("  (no activity yet)")
		if len(activity) > 0 {
			rightBody = mutedStyle.Render(strings.Join(activity, "\n"))
		}
		right = pane("Activity Feed (v for preview)", false, rightBody, rightWidth, bodyHeight)
	} else {
		right = m.viewLogPreviewPane(rightWidth, bodyHeight, now)
	}
	return lipgloss.JoinHorizontal(lipgloss.Top, left, right)
}

// viewLogPreviewPane renders the right-hand inline live tail preview of the
// currently selected log entry.
func (m *Model) viewLogPreviewPane(width, height int, now time.Time) string {
	innerW := width - 4
	if innerW < 10 {
		innerW = 10
	}
	entry, ok := m.selectedLogEntry()
	if !ok {
		return pane("Log Preview", false, mutedStyle.Render("  select a log on the left (Enter for full viewer)"), width, height)
	}

	title := "Log Preview — " + entry.ID
	if entry.Active {
		title = "● LIVE Preview — " + entry.ID
	}
	title = truncateLine(title, innerW)

	// Two-line metadata banner + rule.
	var statusLine string
	if entry.Active {
		writer := "open process"
		switch {
		case entry.WriterPID > 0 && entry.WriterProc != "":
			writer = fmt.Sprintf("pid %d (%s)", entry.WriterPID, entry.WriterProc)
		case entry.WriterPID > 0:
			writer = fmt.Sprintf("pid %d", entry.WriterPID)
		case entry.WriterProc != "":
			writer = entry.WriterProc
		}
		statusLine = badge("ok", "● WRITING") + " " + titleStyle.Render(writer) +
			mutedStyle.Render(fmt.Sprintf(" · %s · updated %s", HumanBytes(entry.Size), formatRelativeAge(entry.ModTime, now)))
	} else {
		statusLine = badge("muted", "○ CLOSED") +
			mutedStyle.Render(fmt.Sprintf(" · %s · updated %s", HumanBytes(entry.Size), formatRelativeAge(entry.ModTime, now)))
	}
	var infoText string
	switch {
	case entry.ModelName != "" && entry.EngineName != "":
		infoText = fmt.Sprintf("model: %s · engine: %s  (Enter full · f follow · v activity)", entry.ModelName, entry.EngineName)
	case entry.ModelName != "":
		infoText = fmt.Sprintf("model: %s  (Enter full viewer · f follow · v activity)", entry.ModelName)
	case entry.EngineName != "":
		infoText = fmt.Sprintf("engine: %s  (Enter full viewer · f follow · v activity)", entry.EngineName)
	default:
		infoText = fmt.Sprintf("source: %s  (Enter full viewer · f follow · v activity)", orDash(entry.Source))
	}
	infoLine := mutedStyle.Render(infoText)

	var b strings.Builder
	b.WriteString(truncateLine(statusLine, innerW) + "\n")
	b.WriteString(truncateLine(infoLine, innerW) + "\n")
	b.WriteString(mutedStyle.Render(strings.Repeat("─", min(innerW, 60))) + "\n")

	// Remaining vertical budget inside pane: height - 2 (borders) - 1 (title) - 3 (banner).
	availLines := height - 6
	if availLines < 1 {
		availLines = 1
	}

	switch {
	case m.logs.previewErr != "" && m.logs.previewID == entry.ID:
		b.WriteString(errStyle.Render(truncateLine(m.logs.previewErr, innerW)))
	case m.logs.previewID != entry.ID:
		b.WriteString(mutedStyle.Render("  loading tail…"))
	case strings.TrimSpace(m.logs.previewContent) == "":
		b.WriteString(mutedStyle.Render("  (log file is currently empty)"))
	default:
		rawLines := strings.Split(strings.TrimRight(m.logs.previewContent, "\n"), "\n")
		if len(rawLines) > availLines {
			rawLines = rawLines[len(rawLines)-availLines:]
		}
		for i, ln := range rawLines {
			if i > 0 {
				b.WriteString("\n")
			}
			b.WriteString(truncateLine(sanitizeLogLine(ln), innerW))
		}
	}
	return pane(title, entry.Active, b.String(), width, height)
}
