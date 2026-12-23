package tui

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
)

// ---------------------------------------------------------------------------
// Command palette.
// ---------------------------------------------------------------------------

// paletteAction is one command palette entry.
type paletteAction struct {
	// Title is the displayed action name.
	Title string
	// Hint is the optional description.
	Hint string
	// Run executes the action.
	Run func(m *Model) tea.Cmd
}

// paletteModal is the filterable command palette (":" or Ctrl+P) and
// reusable list-picker modal (e.g. vision projector or model selection).
type paletteModal struct {
	title   string
	actions []paletteAction
	filter  textinput.Model
	cursor  int
	scroll  int
	matches []int
	// onCancel, when non-nil, runs on Esc or an outside-box click (e.g. to
	// restore a parent form modal).
	onCancel func(m *Model) tea.Cmd
}

func newPaletteModal(actions []paletteAction) *paletteModal {
	return newPickerModal("Command Palette", actions)
}

func newPickerModal(title string, actions []paletteAction) *paletteModal {
	ti := textinput.New()
	ti.Prompt = ": "
	ti.CharLimit = 128
	ti.Width = 60
	ti.Focus()
	p := &paletteModal{title: title, actions: actions, filter: ti}
	p.recompute()
	return p
}

func (p *paletteModal) recompute() {
	q := strings.ToLower(strings.TrimSpace(p.filter.Value()))
	p.matches = p.matches[:0]
	for i, a := range p.actions {
		if q == "" || strings.Contains(strings.ToLower(a.Title), q) || strings.Contains(strings.ToLower(a.Hint), q) {
			p.matches = append(p.matches, i)
		}
	}
	if p.cursor >= len(p.matches) {
		p.cursor = max(0, len(p.matches)-1)
	}
	p.clampScroll()
}

// clampScroll keeps p.cursor inside the visible [scroll, scroll+paletteLimit)
// window whenever the match list overflows paletteLimit.
func (p *paletteModal) clampScroll() {
	n := len(p.matches)
	if n <= paletteLimit {
		p.scroll = 0
		return
	}
	if p.cursor < p.scroll {
		p.scroll = p.cursor
	}
	if p.cursor >= p.scroll+paletteLimit {
		p.scroll = p.cursor - paletteLimit + 1
	}
	if maxScroll := n - paletteLimit; p.scroll > maxScroll {
		p.scroll = maxScroll
	}
	if p.scroll < 0 {
		p.scroll = 0
	}
}

// paletteWindow returns the visible [start, end) slice of p.matches.
func (p *paletteModal) paletteWindow() (start, end int) {
	p.clampScroll()
	start = p.scroll
	end = min(len(p.matches), start+paletteLimit)
	return start, end
}

func (p *paletteModal) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	if mouseMsg, ok := msg.(tea.MouseMsg); ok {
		return p.mouse(m, mouseMsg)
	}
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	switch keyMsg.Type {
	case tea.KeyEsc:
		if p.onCancel != nil {
			return p.onCancel(m), true
		}
		return nil, true
	case tea.KeyUp:
		if p.cursor > 0 {
			p.cursor--
			p.clampScroll()
		}
		return nil, false
	case tea.KeyDown:
		if p.cursor < len(p.matches)-1 {
			p.cursor++
			p.clampScroll()
		}
		return nil, false
	case tea.KeyPgUp:
		if p.cursor > 0 {
			p.cursor = max(0, p.cursor-paletteLimit)
			p.clampScroll()
		}
		return nil, false
	case tea.KeyPgDown:
		if len(p.matches) > 0 && p.cursor < len(p.matches)-1 {
			p.cursor = min(len(p.matches)-1, p.cursor+paletteLimit)
			p.clampScroll()
		}
		return nil, false
	case tea.KeyEnter:
		if p.cursor < len(p.matches) {
			action := p.actions[p.matches[p.cursor]]
			return action.Run(m), true
		}
		return nil, true
	}
	var cmd tea.Cmd
	p.filter, cmd = p.filter.Update(msg)
	p.recompute()
	return cmd, false
}

// paletteLimit is the number of match rows the palette renders at once.
const paletteLimit = 12

// paletteContent renders the palette content (shared by view and the mouse
// hit-testing).
func (p *paletteModal) paletteContent() string {
	var b strings.Builder
	title := p.title
	if title == "" {
		title = "Command Palette"
	}
	b.WriteString(modalTitleStyle.Render(title) + "\n")
	b.WriteString(p.filter.View() + "\n\n")
	start, end := p.paletteWindow()
	if start > 0 {
		b.WriteString(mutedStyle.Render(fmt.Sprintf("  ▲ %d more above", start)) + "\n")
	}
	for i := start; i < end; i++ {
		a := p.actions[p.matches[i]]
		line := fmt.Sprintf("  %-38s %s", a.Title, mutedStyle.Render(a.Hint))
		if i == p.cursor {
			line = selectedRowStyle.Render(fmt.Sprintf("> %-37s %s", a.Title, a.Hint))
		}
		b.WriteString(line + "\n")
	}
	if end < len(p.matches) {
		b.WriteString(mutedStyle.Render(fmt.Sprintf("  ▼ %d more below", len(p.matches)-end)) + "\n")
	}
	if len(p.matches) == 0 {
		b.WriteString(mutedStyle.Render("  no matching actions") + "\n")
	}
	return b.String()
}

// mouse routes one mouse message: the wheel moves the match cursor (any
// position — the palette stays open), a match-row click runs the action
// (the exact Enter behavior) and a left-click outside the box closes it.
func (p *paletteModal) mouse(m *Model, msg tea.MouseMsg) (tea.Cmd, bool) {
	if msg.Action != tea.MouseActionPress {
		return nil, false
	}
	switch msg.Button {
	case tea.MouseButtonWheelUp:
		if p.cursor > 0 {
			p.cursor--
			p.clampScroll()
		}
		return nil, false
	case tea.MouseButtonWheelDown:
		if p.cursor < len(p.matches)-1 {
			p.cursor++
			p.clampScroll()
		}
		return nil, false
	case tea.MouseButtonLeft:
	default:
		return nil, false
	}
	box := modalStyle.Render(p.paletteContent())
	boxX, boxY, boxW, boxH := modalBoxOrigin(box, m.width, m.layoutHeight())
	inside := msg.X >= boxX && msg.X < boxX+boxW && msg.Y >= boxY && msg.Y < boxY+boxH
	if !inside {
		if p.onCancel != nil {
			return p.onCancel(m), true
		}
		return nil, true // click outside closes the palette
	}
	row, _, ok := modalContentPos(box, m.width, m.layoutHeight(), msg)
	if !ok {
		return nil, false // border / padding
	}
	// Content rows: title(0), filter(1), blank(2), [▲], match rows.
	start, end := p.paletteWindow()
	firstMatchRow := 3
	if start > 0 {
		firstMatchRow++
	}
	if row < firstMatchRow {
		return nil, false
	}
	i := start + (row - firstMatchRow)
	if i >= end || i >= len(p.matches) {
		return nil, false
	}
	action := p.actions[p.matches[i]]
	return action.Run(m), true
}

func (p *paletteModal) view(width, height int) string {
	return centerModal(modalStyle.Render(p.paletteContent()), width, height)
}
