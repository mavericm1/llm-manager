package tui

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
)

// ---------------------------------------------------------------------------
// Confirm dialog.
// ---------------------------------------------------------------------------

// confirmModal is the action confirmation dialog: y/Enter confirm, n/Esc
// cancel. Long bodies (bulk-scan previews with many candidates or skipped
// files) scroll cleanly with j/k, arrows, PgUp/PgDn, g/G and the mouse
// wheel while the title and the Confirm/Cancel buttons stay pinned and
// clickable; wide lines are wrapped to the modal width so long paths never
// break the layout.
type confirmModal struct {
	title     string
	body      string
	onConfirm func(m *Model) tea.Cmd
	onCancel  func(m *Model) tea.Cmd

	// offset is the first visible body line (scroll state).
	offset int
}

// confirmChromeLines is the non-body vertical chrome of the dialog content:
// title(1) + blank(1) + blank(1) + buttons(1) + blank(1) + hint(1) = 6
// lines, plus the modal border (2) and vertical padding (2) = 10 terminal
// rows. A further 1 row is reserved for the scroll indicator when the body
// does not fit.
const confirmChromeLines = 10

// confirmWindow wraps the body to the modal content width and computes the
// visible window [start, start+count) of body lines, clamping the scroll
// offset. Shared by view, the key handlers and the mouse hit-testing, so
// the scroll state and the geometry never drift.
func (c *confirmModal) confirmWindow(width, height int) (lines []string, start, count int) {
	wrapW := width - 8
	if wrapW < 20 {
		wrapW = 20
	}
	lines = wrapModalLines(c.body, wrapW)
	total := len(lines)
	if total <= height-confirmChromeLines {
		// Everything fits: no scrolling, no indicator.
		c.offset = 0
		return lines, 0, total
	}
	count = height - confirmChromeLines - 1 // reserve the indicator row
	if count < 1 {
		count = 1
	}
	if c.offset > total-count {
		c.offset = total - count
	}
	if c.offset < 0 {
		c.offset = 0
	}
	return lines, c.offset, count
}

// scrollBy moves the scroll window by delta lines (clamped); it is a no-op
// when the whole body already fits.
func (c *confirmModal) scrollBy(m *Model, delta int) {
	lines, _, count := c.confirmWindow(m.width, m.layoutHeight())
	if len(lines) <= count {
		return
	}
	c.offset += delta
	if c.offset > len(lines)-count {
		c.offset = len(lines) - count
	}
	if c.offset < 0 {
		c.offset = 0
	}
}

// scrollBottom pins the scroll window to the last body line.
func (c *confirmModal) scrollBottom(m *Model) {
	lines, _, count := c.confirmWindow(m.width, m.layoutHeight())
	if len(lines) <= count {
		return
	}
	c.offset = len(lines) - count
}

// confirmContent renders the dialog content with the clickable
// Confirm/Cancel button row (the unscrolled form; the geometry source of
// the short-dialog mouse hit-testing).
func (c *confirmModal) confirmContent() string {
	return modalTitleStyle.Render(c.title) + "\n\n" + c.body + "\n\n" +
		"  " + buttonStyle.Render("[ Confirm (y) ]") + "  " + buttonStyle.Render("[ Cancel (n) ]") +
		"\n\n" + mutedStyle.Render("y/Enter confirm · n/Esc cancel")
}

// confirmButtonRow is the content row of the button line: title(1) +
// blank(1) + body lines + blank(1).
func (c *confirmModal) confirmButtonRow() int {
	return 3 + strings.Count(c.body, "\n") + 1
}

// confirmLayout renders the dialog content for the given terminal size and
// returns it with the exact content row of the pinned Confirm/Cancel button
// row. When the body fits, the result is byte-identical to confirmContent
// (short dialogs never change behavior); when it overflows, the body
// scrolls in a fixed-height window with ▲/▼ indicators while the title and
// the buttons stay pinned.
func (c *confirmModal) confirmLayout(width, height int) (content string, buttonRow int) {
	lines, start, count := c.confirmWindow(width, height)
	confirmRow := "  " + buttonStyle.Render("[ Confirm (y) ]") + "  " + buttonStyle.Render("[ Cancel (n) ]")
	if start == 0 && count >= len(lines) {
		// Fits: the exact historical layout.
		return modalTitleStyle.Render(c.title) + "\n\n" + strings.Join(lines, "\n") + "\n\n" +
			confirmRow + "\n\n" + mutedStyle.Render("y/Enter confirm · n/Esc cancel"), 3 + len(lines)
	}
	// Scrolling: pinned title, scrollable body window, indicator row,
	// pinned buttons and hint.
	var indicator []string
	if start > 0 {
		indicator = append(indicator, fmt.Sprintf("▲ %d above", start))
	}
	if below := len(lines) - start - count; below > 0 {
		indicator = append(indicator, fmt.Sprintf("▼ %d below", below))
	}
	ind := ""
	if len(indicator) > 0 {
		ind = mutedStyle.Render("  "+strings.Join(indicator, " · ")) + "\n"
	}
	content = modalTitleStyle.Render(c.title) + "\n\n" +
		strings.Join(lines[start:start+count], "\n") + "\n" + ind + "\n" +
		confirmRow + "\n\n" +
		mutedStyle.Render("y/Enter confirm · n/Esc cancel · j/k scroll · g/G top/bottom")
	// Content rows: title(0), blank(1), body [2, 2+count), indicator,
	// blank, buttons.
	return content, 4 + count
}

// mouse routes one mouse message: the wheel scrolls the body window and the
// Confirm/Cancel buttons are clickable (the exact y / Esc actions) at their
// pinned row.
func (c *confirmModal) mouse(m *Model, msg tea.MouseMsg) (tea.Cmd, bool) {
	if msg.Action != tea.MouseActionPress {
		return nil, false
	}
	switch msg.Button {
	case tea.MouseButtonWheelUp:
		c.scrollBy(m, -3)
		return nil, false
	case tea.MouseButtonWheelDown:
		c.scrollBy(m, 3)
		return nil, false
	case tea.MouseButtonLeft:
	default:
		return nil, false
	}
	content, buttonRow := c.confirmLayout(m.width, m.layoutHeight())
	box := modalStyle.Render(content)
	row, col, ok := modalContentPos(box, m.width, m.layoutHeight(), msg)
	if !ok || row != buttonRow {
		return nil, false
	}
	confirmW := lipglossWidth(buttonStyle.Render("[ Confirm (y) ]"))
	cancelW := lipglossWidth(buttonStyle.Render("[ Cancel (n) ]"))
	switch {
	case col >= 2 && col < 2+confirmW:
		var cmd tea.Cmd
		if c.onConfirm != nil {
			cmd = c.onConfirm(m)
		}
		return cmd, true
	case col >= 2+confirmW+2 && col < 2+confirmW+2+cancelW:
		if c.onCancel != nil {
			return c.onCancel(m), true
		}
		return nil, true
	}
	return nil, false
}

// keyRune returns the single typed rune of a key message ("" otherwise).
func keyRune(msg tea.KeyMsg) string {
	if msg.Type == tea.KeyRunes && len(msg.Runes) == 1 {
		return string(msg.Runes)
	}
	return ""
}

func (c *confirmModal) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	if mouseMsg, ok := msg.(tea.MouseMsg); ok {
		return c.mouse(m, mouseMsg)
	}
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	switch {
	case keyMsg.Type == tea.KeyEsc || keyRune(keyMsg) == "n":
		if c.onCancel != nil {
			return c.onCancel(m), true
		}
		return nil, true
	case keyRune(keyMsg) == "y" || keyMsg.Type == tea.KeyEnter:
		var cmd tea.Cmd
		if c.onConfirm != nil {
			cmd = c.onConfirm(m)
		}
		return cmd, true
	case keyRune(keyMsg) == "j" || keyMsg.Type == tea.KeyDown:
		c.scrollBy(m, 1)
		return nil, false
	case keyRune(keyMsg) == "k" || keyMsg.Type == tea.KeyUp:
		c.scrollBy(m, -1)
		return nil, false
	case keyMsg.Type == tea.KeyPgDown:
		c.scrollBy(m, 10)
		return nil, false
	case keyMsg.Type == tea.KeyPgUp:
		c.scrollBy(m, -10)
		return nil, false
	case keyRune(keyMsg) == "g":
		c.offset = 0
		return nil, false
	case keyRune(keyMsg) == "G":
		c.scrollBottom(m)
		return nil, false
	}
	return nil, false
}

func (c *confirmModal) view(width, height int) string {
	content, _ := c.confirmLayout(width, height)
	return centerModal(modalStyle.Render(content), width, height)
}

// wrapModalLines hard-wraps every body line to at most width display
// columns, so wide paths never break the modal layout. An empty body yields
// a single empty line.
func wrapModalLines(body string, width int) []string {
	if width < 1 {
		width = 1
	}
	var out []string
	for _, line := range strings.Split(body, "\n") {
		out = append(out, wrapModalLine(line, width)...)
	}
	if len(out) == 0 {
		out = []string{""}
	}
	return out
}

// wrapModalLine hard-wraps one line to at most width display columns.
func wrapModalLine(s string, width int) []string {
	if lipglossWidth(s) <= width {
		return []string{s}
	}
	var out []string
	cur := make([]rune, 0, width)
	curW := 0
	for _, r := range s {
		rw := lipglossWidth(string(r))
		if curW+rw > width && len(cur) > 0 {
			out = append(out, string(cur))
			cur = cur[:0]
			curW = 0
		}
		cur = append(cur, r)
		curW += rw
	}
	if len(cur) > 0 {
		out = append(out, string(cur))
	}
	return out
}

// ---------------------------------------------------------------------------
// 3-way Quit dialog (Detach & quit / Stop all & quit / Cancel).
// ---------------------------------------------------------------------------

// quitModal asks how to exit when a router server or model run is active:
// detach (leaving detached subprocesses running for automatic reattach on
// the next `llmmgr tui`), stop all cleanly, or cancel.
type quitModal struct {
	title     string
	summary   string
	canDetach bool
	onDetach  func(m *Model) tea.Cmd
	onStopAll func(m *Model) tea.Cmd
}

func (q *quitModal) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	if mouseMsg, ok := msg.(tea.MouseMsg); ok {
		return q.mouse(m, mouseMsg)
	}
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	r := strings.ToLower(keyRune(keyMsg))
	switch {
	case keyMsg.Type == tea.KeyEsc || r == "c" || (!q.canDetach && r == "n"):
		return nil, true
	case q.canDetach && (r == "d" || r == "q" || keyMsg.Type == tea.KeyCtrlC):
		if q.onDetach != nil {
			return q.onDetach(m), true
		}
		return nil, true
	case r == "s" || (!q.canDetach && (r == "y" || r == "q" || keyMsg.Type == tea.KeyEnter || keyMsg.Type == tea.KeyCtrlC)):
		if q.onStopAll != nil {
			return q.onStopAll(m), true
		}
		return nil, true
	}
	return nil, false
}

// quitContent renders the dialog content and returns the content rows of
// the clickable choices (detach/stop/cancel; -1 when the choice is not
// offered). Shared by view and the mouse hit-testing.
func (q *quitModal) quitContent() (content string, detachRow, stopRow, cancelRow int) {
	var b strings.Builder
	b.WriteString(modalTitleStyle.Render(q.title) + "\n\n")
	b.WriteString("Active runtime:\n")
	b.WriteString("  " + titleStyle.Render(q.summary) + "\n\n")
	row := 5 // title(1) + blank(1) + summary(2) + blank(1)
	detachRow = -1
	if q.canDetach {
		b.WriteString("  " + badge("active", "[d]") + " Detach & quit   — leave server/models running in background\n")
		b.WriteString("                        " + mutedStyle.Render("(reattaches automatically on next `llmmgr tui`)") + "\n")
		detachRow = row
		stopRow = row + 2 // choice + note line
		b.WriteString("  " + badge("err", "[s]") + " Stop all & quit — shut down server and all runs cleanly\n")
		cancelRow = row + 3
		b.WriteString("  " + badge("muted", "[c]") + " Cancel / Esc    — stay in TUI\n")
	} else {
		stopRow = row
		b.WriteString("  " + badge("err", "[s]") + " Stop all & quit (s / y / Enter)\n")
		cancelRow = row + 1
		b.WriteString("  " + badge("muted", "[c]") + " Cancel          (c / n / Esc)\n")
	}
	return b.String(), detachRow, stopRow, cancelRow
}

// mouse routes one mouse message: the d/s/c choice lines are clickable
// (the exact d / s / c key actions).
func (q *quitModal) mouse(m *Model, msg tea.MouseMsg) (tea.Cmd, bool) {
	if msg.Action != tea.MouseActionPress || msg.Button != tea.MouseButtonLeft {
		return nil, false
	}
	content, detachRow, stopRow, cancelRow := q.quitContent()
	box := modalStyle.Render(content)
	row, _, ok := modalContentPos(box, m.width, m.layoutHeight(), msg)
	if !ok {
		return nil, false
	}
	switch row {
	case detachRow:
		if q.canDetach && q.onDetach != nil {
			return q.onDetach(m), true
		}
	case stopRow:
		if q.onStopAll != nil {
			return q.onStopAll(m), true
		}
	case cancelRow:
		return nil, true
	}
	return nil, false
}

func (q *quitModal) view(width, height int) string {
	content, _, _, _ := q.quitContent()
	return centerModal(modalStyle.Render(content), width, height)
}
