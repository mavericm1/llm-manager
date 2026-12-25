package tui

// Mouse navigation: pure, deterministic hit-testing shared by the render
// path and the mouse handlers, so a click lands on EXACTLY the rendered
// target at any terminal size (zero coordinate drift). The handlers never
// duplicate business logic: a button click dispatches the tab's exact key
// through updateTab, the wheel scrolls through the exact j/k key path and
// a table-row double-click dispatches Enter.

import (
	"fmt"
	"math"
	"strings"
	"time"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
)

// doubleClickDelay is the maximum gap between two left-clicks on the same
// table row that counts as a double-click (dispatches Enter).
const doubleClickDelay = 400 * time.Millisecond

// ---------------------------------------------------------------------------
// Key synthesis.
// ---------------------------------------------------------------------------

// keyMsgFromString builds the tea.KeyMsg a key action is dispatched with:
// the named keys "enter"/"esc" map onto their key types, every other single
// rune maps onto a rune key message (exactly what typing it produces).
func keyMsgFromString(s string) tea.KeyMsg {
	switch s {
	case "enter":
		return tea.KeyMsg{Type: tea.KeyEnter}
	case "esc":
		return tea.KeyMsg{Type: tea.KeyEsc}
	}
	if utf8.RuneCountInString(s) == 1 {
		return tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(s)}
	}
	return tea.KeyMsg{Type: tea.KeyRunes}
}

// ---------------------------------------------------------------------------
// Tab strip hit-testing.
// ---------------------------------------------------------------------------

// tabLayout is one rendered tab with its exact absolute span on the tab
// strip row: [startX, endX).
type tabLayout struct {
	rendered string // the styled label as rendered
	startX   int
	endX     int // exclusive
	tab      Tab
}

// layoutTabStrip lays out the tab strip — the SINGLE source of truth shared
// by renderTabStrip (rendering) and tabSpans (hit-testing): compact selects
// the zero-padding "n:Name" labels, otherwise the padded "[n] Name" labels.
// It returns the per-tab layouts plus the exact joined strip string.
func (m *Model) layoutTabStrip(compact bool) ([]tabLayout, string) {
	normal := tabStyle
	active := activeTabStyle
	if compact {
		normal = normal.Padding(0, 0)
		active = active.Padding(0, 0)
	}
	layouts := make([]tabLayout, 0, len(tabNames))
	var b strings.Builder
	x := 0
	for i := range tabNames {
		// Digit label: 1-9 for the first nine tabs, 0 for the tenth
		// (Config) — the same digit the jump keybinding uses.
		digit := (i + 1) % 10
		label := fmt.Sprintf("[%d] %s", digit, tabNames[i])
		if compact {
			label = fmt.Sprintf("%d:%s", digit, compactTabNames[i])
		}
		style := normal
		if Tab(i) == m.tab {
			style = active
		}
		rendered := style.Render(label)
		w := lipglossWidth(rendered)
		layouts = append(layouts, tabLayout{rendered: rendered, startX: x, endX: x + w, tab: Tab(i)})
		b.WriteString(rendered)
		x += w
		// Separator: every tab in the full layout (matching the
		// historical trailing space), only between tabs when compact.
		if !compact || i < len(tabNames)-1 {
			b.WriteString(" ")
			x++
		}
	}
	return layouts, b.String()
}

// tabSpans returns the clickable spans of the tab strip AS RENDERED: the
// full "[n] Name" layout while it fits the terminal, otherwise the compact
// "n:Name" layout (the exact same decision viewTabs makes).
func (m *Model) tabSpans() []tabLayout {
	full, fullStr := m.layoutTabStrip(false)
	if m.width <= 0 || lipglossWidth(fullStr) <= m.width {
		return full
	}
	compact, _ := m.layoutTabStrip(true)
	return compact
}

// ---------------------------------------------------------------------------
// Clickable action buttons.
// ---------------------------------------------------------------------------

// uiButton is one clickable action button of the action bar or the footer.
type uiButton struct {
	// Label is the rendered text, brackets included (e.g. "[s Start]").
	Label string
	// Key is the key action dispatched on click, parsed by
	// keyMsgFromString ("" = no-op).
	Key string
	// slot reserves space after shorter labels without making the gap clickable.
	slot int
}

// modeButtons keeps each column anchored to its widest label across modes.
// Put shared actions in matching columns and mode-specific extras at the end.
func modeButtons(active int, modes ...[]uiButton) []uiButton {
	buttons := modes[active]
	for i := range buttons {
		for _, mode := range modes {
			if i < len(mode) {
				buttons[i].slot = max(buttons[i].slot, lipglossWidth(mode[i].Label))
			}
		}
	}
	return buttons
}

// buttonSpan is one laid-out button with its exact absolute span.
type buttonSpan struct {
	uiButton
	startX int
	endX   int // exclusive
}

// layoutButtonBar packs the buttons into ONE line from startX, stopping
// before the first button that would overflow maxWidth (the bar never
// wraps) and returning each button's exact span.
func layoutButtonBar(buttons []uiButton, maxWidth, startX int) []buttonSpan {
	if maxWidth <= 0 {
		return nil
	}
	var spans []buttonSpan
	x := startX
	for _, b := range buttons {
		rendered := buttonStyle.Render(b.Label)
		w := lipglossWidth(rendered)
		sep := 0
		if len(spans) > 0 {
			sep = 1
		}
		if x+sep+max(w, b.slot) > maxWidth {
			break // stay strictly on one line
		}
		x += sep
		spans = append(spans, buttonSpan{uiButton: b, startX: x, endX: x + w})
		x += max(w, b.slot)
	}
	return spans
}

// renderButtonSpans renders the laid-out buttons with measured
// separators (exactly the strings layoutButtonBar measured).
func renderButtonSpans(spans []buttonSpan) string {
	var b strings.Builder
	for i, s := range spans {
		if i > 0 {
			b.WriteString(strings.Repeat(" ", s.startX-spans[i-1].endX))
		}
		b.WriteString(buttonStyle.Render(s.Label))
	}
	return b.String()
}

// hitTestButton returns the button whose span contains x.
func hitTestButton(spans []buttonSpan, x int) (uiButton, bool) {
	for _, s := range spans {
		if x >= s.startX && x < s.endX {
			return s.uiButton, true
		}
	}
	return uiButton{}, false
}

func (m *Model) buttonBarHeight() int {
	if m.tab == TabEngines {
		return 2
	}
	return 1
}

// buttonRows supplies the same spans for drawing and mouse clicks.
func (m *Model) buttonRows() [][]buttonSpan {
	buttons := tabButtons(m)
	if m.tab != TabEngines {
		return [][]buttonSpan{layoutButtonBar(buttons, m.width, 0)}
	}
	split := engineButtonSplit(len(buttons))
	return [][]buttonSpan{
		layoutButtonBar(buttons[:split], m.width, 0),
		layoutButtonBar(buttons[split:], m.width, 0),
	}
}

func (m *Model) viewButtonBar() string {
	var lines []string
	for _, row := range m.buttonRows() {
		lines = append(lines, renderButtonSpans(row))
	}
	return strings.Join(lines, "\n")
}

func (m *Model) clickButtonBar(x, row int) (tea.Cmd, bool) {
	btn, ok := hitTestButton(m.buttonRows()[row], x)
	if !ok {
		return nil, false
	}
	_, cmd := m.updateTab(keyMsgFromString(btn.Key))
	return cmd, true
}

// tabButtons returns the contextual action buttons of the active tab (and
// sub-view). Every Key dispatches through updateTab, so a click runs the
// EXACT same code path as the keyboard shortcut.
func tabButtons(m *Model) []uiButton {
	switch m.tab {
	case TabDashboard:
		if m.dash.cluster {
			view := "[v Models]"
			if m.dash.models {
				view = "[v Nodes]"
			}
			buttons := []uiButton{{Label: "[c Back]", Key: "c"}, {Label: view, Key: "v"}, {Label: "[C Configure]", Key: "C"}}
			if m.server.Running {
				return append(buttons, uiButton{Label: "[x Stop]", Key: "x"}, uiButton{Label: "[r Refresh]", Key: "r"}, uiButton{Label: "[Enter Detail]", Key: "enter"})
			}
			return append(buttons, uiButton{Label: "[s Start]", Key: "s"}, uiButton{Label: "[S Options]", Key: "S"})
		}
		buttons := []uiButton{
			{Label: "[s Start]", Key: "s", slot: 9},
			{Label: "[S Configure]", Key: "S"},
			{Label: "[c Cluster]", Key: "c"},
			{Label: "[n Run]", Key: "n"},
			{Label: "[X Stop Inst]", Key: "X"},
			{Label: "[l Logs]", Key: "l"},
		}
		if m.server.Running {
			buttons[0] = uiButton{Label: "[x Stop]", Key: "x", slot: 9}
			buttons = append(buttons,
				uiButton{Label: "[R Reload]", Key: "R"},
				uiButton{Label: "[t Probe]", Key: "t"},
				uiButton{Label: "[m Metrics]", Key: "m"},
			)
		}
		return buttons
	case TabModels:
		// Acquisition buttons FIRST: [p Pull], [i Import] and [I Scan]
		// stay visible on 80-column terminals (and with an empty model
		// list); the selection-bound actions follow.
		return []uiButton{
			{Label: "[p Pull]", Key: "p"},
			{Label: "[i Import]", Key: "i"},
			{Label: "[I Scan]", Key: "I"},
			{Label: "[Enter Inspect]", Key: "enter"},
			{Label: "[r Run]", Key: "r"},
			{Label: "[a Aliases]", Key: "a"},
			{Label: "[c Catalog]", Key: "c"},
			{Label: "[e Explain]", Key: "e"},
			{Label: "[b Bench]", Key: "b"},
			{Label: "[o Optimize]", Key: "o"},
			{Label: "[d Remove]", Key: "d"},
			{Label: "[/ Filter]", Key: "/"},
		}
	case TabHub:
		mode := 0
		if m.hub.inDownloads {
			mode = 2
		} else if m.hub.inQuants {
			mode = 1
		}
		return modeButtons(mode, []uiButton{
			{Label: "[s Search]", Key: "s"},
			{Label: "[D Downloads]", Key: "D"},
			{Label: "[p Pull]", Key: "p"},
			{Label: "[Enter Quants]", Key: "enter"},
			{Label: "[a Alias]", Key: "a"},
			{Label: "[c Catalog]", Key: "c"},
			{Label: "[q Ref]", Key: "q"},
			{Label: "[f Format]", Key: "f"},
			{Label: "[o Sort]", Key: "o"},
		}, []uiButton{
			{Label: "[Esc Back]", Key: "esc"},
			{Label: "[D Downloads]", Key: "D"},
			{Label: "[p Pull]", Key: "p"},
			{Label: "[Enter Pull]", Key: "enter"},
			{Label: "[a Alias]", Key: "a"},
			{Label: "[c Catalog]", Key: "c"},
			{Label: "[q Other]", Key: "q"},
			{Label: "[r Refresh]", Key: "r"},
		}, []uiButton{
			{Label: "[Esc Hub]", Key: "esc"},
			{Label: "[Space Pause]", Key: " "},
			{Label: "[p Pull/Resume]", Key: "p"},
			{Label: "[Enter Detail]", Key: "enter"},
			{Label: "[x Stop]", Key: "x"},
			{Label: "[u Check All]", Key: "u"},
			{Label: "[U Check]", Key: "U"},
			{Label: "[r Refresh]", Key: "r"},
			{Label: "[/ Filter]", Key: "/"},
			{Label: "[D Discard]", Key: "D"},
			{Label: "[d Drop]", Key: "d"},
		})
	case TabInfer:
		return []uiButton{
			{Label: "[i Prompt]", Key: "i"},
			{Label: "[t Target]", Key: "t"},
			{Label: "[m Model]", Key: "m"},
			{Label: "[u Unselect]", Key: "u"},
			{Label: "[p Params]", Key: "p"},
			{Label: "[x Abort]", Key: "x"},
			{Label: "[c Clear]", Key: "c"},
			{Label: "[r Refresh]", Key: "r"},
		}
	case TabEngines:
		return m.engineButtons()
	case TabCatalog:
		return []uiButton{
			{Label: "[Enter Details]", Key: "enter"},
			{Label: "[r Run]", Key: "r"},
			{Label: "[n Add]", Key: "n"},
			{Label: "[e Edit]", Key: "e"},
			{Label: "[c Clone]", Key: "c"},
			{Label: "[t Toggle]", Key: "t"},
			{Label: "[R Reload]", Key: "R"},
			{Label: "[p Pull]", Key: "p"},
			{Label: "[d Remove]", Key: "d"},
			{Label: "[/ Filter]", Key: "/"},
		}
	case TabAliasesProfiles:
		return modeButtons(m.aliasesProfiles.view, []uiButton{
			{Label: "[v Profiles]", Key: "v"},
			{Label: "[Enter Detail]", Key: "enter"},
			{Label: "[n +Global]", Key: "n"},
			{Label: "[e Edit]", Key: "e"},
			{Label: "[d Delete]", Key: "d"},
			{Label: "[f Source]", Key: "f"},
			{Label: "[/ Filter]", Key: "/"},
			{Label: "[r Run]", Key: "r"},
			{Label: "[C +Catalog]", Key: "C"},
		}, []uiButton{
			{Label: "[v Aliases]", Key: "v"},
			{Label: "[Enter Show]", Key: "enter"},
			{Label: "[n Add]", Key: "n"},
			{Label: "[e Edit]", Key: "e"},
			{Label: "[d Delete]", Key: "d"},
		})
	case TabLogs:
		liveBtn := uiButton{Label: "[a Live Only]", Key: "a"}
		if m.logs.liveOnly {
			liveBtn = uiButton{Label: "[a All Logs]", Key: "a", slot: 13}
		}
		viewBtn := uiButton{Label: "[v Activity]", Key: "v"}
		if m.logs.showActivity {
			viewBtn = uiButton{Label: "[v Preview]", Key: "v", slot: 12}
		}
		buttons := []uiButton{
			{Label: "[Enter Open]", Key: "enter"},
			liveBtn,
			viewBtn,
			{Label: "[d Delete]", Key: "d"},
			{Label: "[P Prune]", Key: "P"},
			{Label: "[f Follow]", Key: "f"},
			{Label: "[+ Tail]", Key: "+"},
			{Label: "[- Tail]", Key: "-"},
			{Label: "[/ Filter]", Key: "/"},
			{Label: "[r Refresh]", Key: "r"},
		}
		if m.logs.showActivity {
			buttons = append(buttons, uiButton{Label: "[c Clear]", Key: "c"})
		}
		return buttons
	case TabBench:
		return []uiButton{
			{Label: "[Enter Detail]", Key: "enter"},
			{Label: "[b Bench]", Key: "b"},
			{Label: "[o Optimize]", Key: "o"},
			{Label: "[c Community]", Key: "c"},
			{Label: "[/ Filter]", Key: "/"},
		}
	case TabConfig:
		return []uiButton{
			{Label: "[e Edit Config]", Key: "e"},
			{Label: "[C Router & Cluster]", Key: "C"}, {Label: "[c Monitor]", Key: "c"},
			{Label: "[p Edit Paths]", Key: "p"},
			{Label: "[R Registry]", Key: "R"},
			{Label: "[r Refresh]", Key: "r"},
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Footer quick buttons.
// ---------------------------------------------------------------------------

// footerQuickButtons are the right-aligned clickable footer buttons.
func footerQuickButtons() []uiButton {
	return []uiButton{
		{Label: "[? Help]", Key: "?"},
		{Label: "[: Palette]", Key: ":"},
	}
}

// layoutFooter returns the footer line and the clickable spans of the
// right-aligned quick buttons (nil when the filter bar is active or the
// buttons do not fit beside the status). Shared by viewFooter (rendering)
// and clickFooter (hit-testing).
func (m *Model) layoutFooter() (string, []buttonSpan) {
	if m.inputMode != "" {
		bar := promptStyle.Render(m.inputMode+" › ") + m.input.View()
		if lipglossWidth(bar) > m.width {
			bar = truncateLine(bar, m.width)
		}
		return bar, nil
	}
	var status string
	if m.statusMsg != "" {
		if m.statusIsErr {
			status = errStyle.Render("✗ " + m.statusMsg)
		} else {
			status = okStyle.Render("✓ " + m.statusMsg)
		}
	} else {
		status = mutedStyle.Render(m.tabHint())
	}
	if lipglossWidth(status) > m.width {
		status = truncateLine(status, m.width)
	}
	// Right-align the quick buttons; they stay visible whenever the
	// terminal is wide enough for them, truncating the status line to
	// make room (the full hint is one "?" keystroke away).
	buttons := footerQuickButtons()
	rendered := make([]string, len(buttons))
	total := 0
	for i, b := range buttons {
		rendered[i] = buttonStyle.Render(b.Label)
		total += lipglossWidth(rendered[i])
		if i < len(buttons)-1 {
			total++
		}
	}
	if m.width < total+4 {
		return status, nil
	}
	avail := m.width - total - 2
	if lipglossWidth(status) > avail {
		status = truncateLine(status, avail)
	}
	pad := m.width - lipglossWidth(status) - total
	var b strings.Builder
	b.WriteString(status)
	b.WriteString(strings.Repeat(" ", pad))
	x := lipglossWidth(status) + pad
	var spans []buttonSpan
	for i, r := range rendered {
		if i > 0 {
			b.WriteString(" ")
			x++
		}
		w := lipglossWidth(r)
		spans = append(spans, buttonSpan{uiButton: buttons[i], startX: x, endX: x + w})
		b.WriteString(r)
		x += w
	}
	return b.String(), spans
}

// clickFooter dispatches the footer quick button under x.
func (m *Model) clickFooter(x int) (tea.Cmd, bool) {
	_, spans := m.layoutFooter()
	btn, ok := hitTestButton(spans, x)
	if !ok {
		return nil, false
	}
	switch btn.Key {
	case "?":
		return m.openModal(newViewerModal("Keyboard Shortcuts", helpText(), m.width, m.height)), true
	case ":":
		return m.openModal(newPaletteModal(m.paletteActions())), true
	}
	return nil, false
}

// ---------------------------------------------------------------------------
// Per-tab pane height budgets (shared with the view functions).
// ---------------------------------------------------------------------------

// Reserve the header, tab strip, action rows and footer.
func (m *Model) bodyBudget() int {
	return max(3, m.layoutHeight()-3-m.buttonBarHeight())
}

func (m *Model) tableRows() int {
	return max(1, m.bodyBudget()-8)
}

// dashboardLayoutBudget mirrors viewDashboard's height split: the activity
// feed gets 8 rows (half the body on short terminals), the server/instance
// panes share the rest.
func (m *Model) dashboardLayoutBudget() (topHeight, activityHeight int) {
	bodyHeight := m.bodyBudget()
	if bodyHeight < 8 {
		bodyHeight = 8
	}
	activityHeight = 8
	if activityHeight*2 > bodyHeight {
		activityHeight = bodyHeight / 2
	}
	if m.server.Running {
		target := 16
		if m.width < 96 {
			target = 19 + len(m.routerDiagnostics())
		}
		activityHeight = min(activityHeight, max(0, bodyHeight-target))
		if activityHeight < 4 {
			activityHeight = 0
		}
	}
	return bodyHeight - activityHeight, activityHeight
}

// logsPaneHeight mirrors viewLogs's pane height budget.
func (m *Model) logsPaneHeight() int {
	h := m.bodyBudget()
	if h < 6 {
		h = 6
	}
	return h
}

// logsTableMaxRows returns the visible row count of the Logs left-pane
// table (shared by viewLogs and tableGeometry).
func (m *Model) logsTableMaxRows() int {
	rows := m.logsPaneHeight() - 6 - boolInt(m.logs.filter != "")
	if rows < 3 {
		rows = 3
	}
	return rows
}

// ---------------------------------------------------------------------------
// Table row geometry & scrolling.
// ---------------------------------------------------------------------------

// tableScrollWindow returns the visible row window [start, end) of a table
// with total rows, keeping the cursor visible — the SINGLE source of truth
// shared by renderTable (rendering) and the mouse row hit-testing, so the
// scroll offset never drifts.
func tableScrollWindow(cursor, total, maxRows int) (start, end int) {
	if maxRows <= 0 {
		maxRows = 10
	}
	start = 0
	if cursor >= maxRows {
		start = cursor - maxRows + 1
	}
	end = start + maxRows
	if end > total {
		end = total
	}
	return start, end
}

// tableGeom is the exact on-screen geometry of one table's data rows.
type tableGeom struct {
	firstRowY int // absolute terminal row of the first data row
	maxRows   int // data rows rendered by renderTable
	total     int // total data rows
	minX      int // first clickable column (inclusive)
	maxX      int // last clickable column (exclusive)
}

// tableGeometry returns the active tab's table geometry (nil when the tab
// renders no table right now). The constants mirror the pane chrome of the
// view functions exactly: the body starts at row 3, or row 4 on
// Engines where the action bar has two rows.
func (m *Model) tableGeometry() *tableGeom {
	switch m.tab {
	case TabDashboard:
		if m.dash.cluster {
			return &tableGeom{firstRowY: 6, maxRows: m.clusterRows(), total: m.clusterRowCount(), maxX: m.width}
		}
		return m.dashboardTableGeom()
	case TabModels:
		return &tableGeom{
			firstRowY: 6 + boolInt(m.models.filter != ""),
			maxRows:   m.tableRows(),
			total:     len(m.models.sets),
			minX:      0, maxX: m.width,
		}
	case TabHub:
		if m.hub.inDownloads {
			if !m.downloads.loaded {
				return nil
			}
			return &tableGeom{
				firstRowY: 6 + boolInt(m.downloads.filter != ""),
				maxRows:   m.tableRows(),
				total:     len(m.downloadsRows()),
				minX:      0, maxX: m.width,
			}
		}
		if m.hub.inQuants {
			if m.hub.quants == nil {
				return nil
			}
			r := m.hub.quants.Report
			return &tableGeom{
				// Account for all optional lines above the quant table.
				firstRowY: 13 + boolInt(len(r.Notes) > 0) + boolInt(len(r.Companions) > 0) + boolInt(m.hubQuantFile() != ""),
				maxRows:   max(1, m.tableRows()-4),
				total:     len(m.hub.quants.Report.Quants),
				minX:      0, maxX: m.width,
			}
		}
		if !m.hub.loaded {
			return nil
		}
		return &tableGeom{
			firstRowY: 7, // always-present header row + table header
			maxRows:   m.tableRows(),
			total:     len(m.hub.results),
			minX:      0, maxX: m.width,
		}
	case TabEngines:
		banner := len(m.externalBannerLines())
		return &tableGeom{
			firstRowY: 6 + m.buttonBarHeight() + banner,
			maxRows:   max(1, m.tableRows()-banner),
			total:     m.tableRowCount(),
			minX:      0, maxX: m.width,
		}
	case TabCatalog:
		if !m.catalog.loaded {
			return nil
		}
		return &tableGeom{
			firstRowY: 6 + boolInt(m.catalog.filter != ""),
			maxRows:   m.tableRows(),
			total:     len(m.catalog.filteredRows()),
			minX:      0, maxX: m.width,
		}
	case TabAliasesProfiles:
		if m.aliasesProfiles.view == 0 {
			return &tableGeom{
				firstRowY: 7,
				maxRows:   m.tableRows(),
				total:     len(m.aliasesProfiles.filteredUnified()),
				minX:      0, maxX: m.width,
			}
		}
		return &tableGeom{
			firstRowY: 7,
			maxRows:   m.tableRows(),
			total:     len(m.aliasesProfiles.profiles),
			minX:      0, maxX: m.width,
		}
	case TabLogs:
		return &tableGeom{
			// The always-present header line sits at row 5, the
			// optional filter line at row 6, then the table header.
			firstRowY: 7 + boolInt(m.logs.filter != ""),
			maxRows:   m.logsTableMaxRows(),
			total:     len(m.filteredLogEntries()),
			minX:      0, maxX: m.width / 2, // left pane only
		}
	case TabBench:
		if !m.bench.loaded {
			return nil
		}
		return &tableGeom{
			firstRowY: 6 + boolInt(m.bench.filter != ""),
			maxRows:   m.tableRows(),
			total:     len(m.bench.records),
			minX:      0, maxX: m.width,
		}
	}
	return nil
}

// dashboardTableGeom returns the instance-table geometry of the dashboard,
// mirroring viewDashboard's wide (side-by-side) and narrow (stacked)
// layouts exactly.
func (m *Model) dashboardTableGeom() *tableGeom {
	topHeight, _ := m.dashboardLayoutBudget()
	if m.width >= 96 {
		rowHeight := dashboardTopRowHeight(topHeight, len(m.dashboardServerLines()))
		return &tableGeom{
			firstRowY: 5 + boolInt(rowHeight > 4),
			maxRows:   max(1, rowHeight-4),
			total:     len(m.instances),
			minX:      m.width / 2, maxX: m.width,
		}
	}
	// Narrow: panes stacked, full-width table.
	serverHeight, instHeight, _ := m.dashboardNarrowHeights(topHeight)
	return &tableGeom{
		firstRowY: 6 + serverHeight,
		maxRows:   instHeight - 4,
		total:     len(m.instances),
		minX:      0, maxX: m.width,
	}
}

// boolInt converts a condition into 0/1 (row offsets).
func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func (m *Model) activeCursorPtr() *int {
	switch m.tab {
	case TabDashboard:
		if m.dash.cluster {
			return &m.dash.clusterCursor
		}
		return &m.dash.cursor
	case TabModels:
		return &m.models.cursor
	case TabHub:
		if m.hub.inDownloads {
			return &m.downloads.cursor
		}
		if m.hub.inQuants {
			return &m.hub.quantCursor
		}
		return &m.hub.cursor
	case TabEngines:
		return &m.engines.cursor
	case TabCatalog:
		return &m.catalog.cursor
	case TabAliasesProfiles:
		return &m.aliasesProfiles.cursor
	case TabLogs:
		return &m.logs.cursor
	case TabBench:
		return &m.bench.cursor
	}
	return nil
}

// tableCursor returns the active tab's table cursor.
func (m *Model) tableCursor() int {
	if p := m.activeCursorPtr(); p != nil {
		return *p
	}
	return 0
}

// setTableCursor sets the active tab's table cursor (clamped).
func (m *Model) setTableCursor(row int) {
	if p := m.activeCursorPtr(); p != nil {
		*p = max(0, row)
	}
}

// tableRowCount returns the total row count of the active tab's list/table
// (0 when the active tab has no list).
func (m *Model) tableRowCount() int {
	switch m.tab {
	case TabDashboard:
		if m.dash.cluster {
			return m.clusterRowCount()
		}
		return len(m.instances)
	case TabModels:
		return len(m.models.sets)
	case TabHub:
		if m.hub.inDownloads {
			return len(m.downloadsRows())
		}
		if m.hub.inQuants {
			if m.hub.quants == nil {
				return 0
			}
			return len(m.hub.quants.Report.Quants)
		}
		return len(m.hub.results)
	case TabEngines:
		return m.engines.rowCount()
	case TabCatalog:
		return len(m.catalog.filteredRows())
	case TabAliasesProfiles:
		if m.aliasesProfiles.view == 1 {
			return len(m.aliasesProfiles.profiles)
		}
		return len(m.aliasesProfiles.filteredUnified())
	case TabLogs:
		return len(m.filteredLogEntries())
	case TabBench:
		return len(m.bench.records)
	}
	return 0
}

// pageTable advances (dir > 0) or rewinds (dir < 0) the active tab's table
// cursor by one visible page, clamped to [0, total-1].
func (m *Model) pageTable(dir int) tea.Cmd {
	total := m.tableRowCount()
	if total == 0 {
		return nil
	}
	step := m.tableRows()
	if geom := m.tableGeometry(); geom != nil && geom.maxRows > 0 {
		step = geom.maxRows
	}
	cur := m.tableCursor()
	next := cur + dir*step
	if next < 0 {
		next = 0
	}
	if next >= total {
		next = total - 1
	}
	m.setTableCursor(next)
	if m.tab == TabLogs && next != cur {
		return m.loadSelectedLogPreview()
	}
	return nil
}

// ---------------------------------------------------------------------------
// Mouse routing.
// ---------------------------------------------------------------------------

// handleMouse routes one mouse message on the root screen (modals get
// priority in Update): the wheel scrolls the active table through the
// exact j/k key path, a left-click selects a table row (double-click
// dispatches Enter), and the tab strip, the action button bar and the
// footer quick buttons are directly clickable.
func (m *Model) handleMouse(msg tea.MouseMsg) (tea.Model, tea.Cmd) {
	if m.width <= 0 || m.height <= 0 || msg.Action != tea.MouseActionPress {
		return m, nil
	}
	switch msg.Button {
	case tea.MouseButtonWheelUp:
		_, cmd := m.updateTab(keyMsgFromString("k"))
		return m, cmd
	case tea.MouseButtonWheelDown:
		_, cmd := m.updateTab(keyMsgFromString("j"))
		return m, cmd
	case tea.MouseButtonLeft:
		return m.mouseLeftClick(msg)
	}
	return m, nil
}

// mouseLeftClick routes one left-click: tab strip (row 1), action button
// bar (starting on row 2), footer quick buttons (last row) or a table row.
func (m *Model) mouseLeftClick(msg tea.MouseMsg) (tea.Model, tea.Cmd) {
	// Tab strip.
	if msg.Y == 1 {
		for _, s := range m.tabSpans() {
			if msg.X >= s.startX && msg.X < s.endX {
				return m, m.setTab(s.tab)
			}
		}
		return m, nil
	}
	// Action button bar.
	if row := msg.Y - 2; row >= 0 && row < m.buttonBarHeight() {
		cmd, _ := m.clickButtonBar(msg.X, row)
		return m, cmd
	}
	// Footer quick buttons (only while no filter bar is active).
	if msg.Y == m.height-1 && m.inputMode == "" {
		cmd, _ := m.clickFooter(msg.X)
		return m, cmd
	}
	if m.tab == TabInfer && !m.infer.inPrompt {
		indices, cursor, page := m.inferList()
		start, end := tableScrollWindow(cursor, len(indices), page)
		// Header, tabs, actions, pane border and title, target, model, rule and list heading.
		if offset := msg.Y - 9; offset >= 0 && start+offset < end {
			return m, m.selectInferModel(indices[start+offset])
		}
	}
	// Table rows (click selects, double-click dispatches Enter).
	if geom := m.tableGeometry(); geom != nil {
		if cmd, ok := m.clickTableRow(msg, geom); ok {
			return m, cmd
		}
	}
	return m, nil
}

// clickTableRow selects the clicked table row; a second click on the same
// row within doubleClickDelay dispatches Enter (the tab's open/detail
// action). It reports whether the click landed on a visible row.
func (m *Model) clickTableRow(msg tea.MouseMsg, geom *tableGeom) (tea.Cmd, bool) {
	if msg.X < geom.minX || msg.X >= geom.maxX {
		return nil, false
	}
	offset := msg.Y - geom.firstRowY
	if offset < 0 || offset >= geom.maxRows {
		return nil, false
	}
	start, end := tableScrollWindow(m.tableCursor(), geom.total, geom.maxRows)
	row := start + offset
	if row < 0 || row >= end || row >= geom.total {
		return nil, false
	}
	m.setTableCursor(row)
	// Double-click on the same row: dispatch Enter.
	if m.lastClickTab == m.tab && m.lastClickRow == row &&
		!m.lastClickAt.IsZero() && time.Since(m.lastClickAt) < doubleClickDelay {
		m.lastClickAt = time.Time{}
		_, cmd := m.updateTab(keyMsgFromString("enter"))
		return cmd, true
	}
	m.lastClickTab = m.tab
	m.lastClickRow = row
	m.lastClickAt = time.Now()
	if m.tab == TabLogs {
		return m.loadSelectedLogPreview(), true
	}
	return nil, true
}

// ---------------------------------------------------------------------------
// Modal box geometry (shared by every modal's mouse handling).
// ---------------------------------------------------------------------------

// centeredOffset mirrors lipgloss.Place's centering gap split exactly:
// left/top = gap - round(gap * 0.5), clamped at 0.
func centeredOffset(gap int) int {
	if gap <= 0 {
		return 0
	}
	return gap - int(math.Round(float64(gap)*0.5))
}

// modalBoxOrigin returns the absolute position and size of a modal box
// rendered by centerModal (lipgloss.Place with Center/Center), matching
// lipgloss's rounding exactly.
func modalBoxOrigin(box string, width, height int) (boxX, boxY, boxW, boxH int) {
	boxW = lipglossWidth(box)
	boxH = strings.Count(box, "\n") + 1
	return centeredOffset(width - boxW), centeredOffset(height - boxH), boxW, boxH
}

// modalContentPos maps a click onto the content line/column of a modal box
// rendered with modalStyle (rounded border + Padding(1, 2)): the border is
// 1 column/row and the padding 2 columns/1 row. ok is false when the click
// lands outside the box or on its border/padding.
func modalContentPos(box string, width, height int, msg tea.MouseMsg) (row, col int, ok bool) {
	boxX, boxY, boxW, boxH := modalBoxOrigin(box, width, height)
	if msg.X < boxX || msg.X >= boxX+boxW || msg.Y < boxY || msg.Y >= boxY+boxH {
		return 0, 0, false
	}
	row = msg.Y - boxY - 2 // border (1) + top padding (1)
	col = msg.X - boxX - 3 // border (1) + left padding (2)
	if row < 0 || col < 0 {
		return 0, 0, false
	}
	return row, col, true
}
