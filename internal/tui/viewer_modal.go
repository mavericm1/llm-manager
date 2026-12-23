package tui

import (
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
)

// ---------------------------------------------------------------------------
// Text / report viewer modal.
// ---------------------------------------------------------------------------

// viewerModal is the scrollable viewport for explain output, optimize
// reports, inspect dumps and the help overlay.
type viewerModal struct {
	title   string
	vp      viewport.Model
	text    string
	onClose func(m *Model)
	onPull  func(m *Model) tea.Cmd
}

func newViewerModal(title, text string, width, height int) *viewerModal {
	vw := width - 8
	if vw < 20 {
		vw = 20
	}
	vh := height - 8
	if vh < 6 {
		vh = 6
	}
	vp := viewport.New(vw, vh)
	vp.SetContent(text)
	return &viewerModal{title: title, vp: vp, text: text}
}

func (v *viewerModal) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	if mouseMsg, ok := msg.(tea.MouseMsg); ok {
		return v.mouse(m, mouseMsg)
	}
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	switch {
	case keyMsg.Type == tea.KeyEsc || keyRune(keyMsg) == "q" || (keyRune(keyMsg) == "?" && v.title == "Keyboard Shortcuts"):
		if v.onClose != nil {
			v.onClose(m)
		}
		return nil, true
	case keyRune(keyMsg) == "p" && v.onPull != nil:
		return v.onPull(m), true
	case keyMsg.Type == tea.KeyHome || keyRune(keyMsg) == "g":
		v.vp.GotoTop()
		return nil, false
	case keyMsg.Type == tea.KeyEnd || keyRune(keyMsg) == "G":
		v.vp.GotoBottom()
		return nil, false
	default:
		var cmd tea.Cmd
		v.vp, cmd = v.vp.Update(msg)
		return cmd, false
	}
}

// headerLine renders the viewer header with the clickable Close button.
func (v *viewerModal) headerLine() string {
	if v.onPull != nil {
		return modalTitleStyle.Render(v.title) + "  " + buttonStyle.Render("[ p Pull update ]") + "  " + buttonStyle.Render("[ Close ]")
	}
	return modalTitleStyle.Render(v.title) +
		mutedStyle.Render("  (↑/↓ k/j scroll · g/G top/bottom · Esc close)") +
		"  " + buttonStyle.Render("[ Close ]")
}

// mouse routes one mouse message: the wheel scrolls the viewport (the
// viewport's own wheel handling, 3 lines per notch) and the header's
// [ Close ] button closes the viewer.
func (v *viewerModal) mouse(m *Model, msg tea.MouseMsg) (tea.Cmd, bool) {
	if msg.Action != tea.MouseActionPress {
		return nil, false
	}
	if msg.Button == tea.MouseButtonWheelUp || msg.Button == tea.MouseButtonWheelDown {
		var cmd tea.Cmd
		v.vp, cmd = v.vp.Update(msg)
		return cmd, false
	}
	if msg.Button != tea.MouseButtonLeft {
		return nil, false
	}
	header := v.headerLine()
	closeW := lipglossWidth(buttonStyle.Render("[ Close ]"))
	box := modalStyle.Render(header + "\n\n" + v.vp.View())
	row, col, ok := modalContentPos(box, m.width, m.layoutHeight(), msg)
	if !ok || row != 0 {
		return nil, false
	}
	if v.onPull != nil {
		start := lipglossWidth(modalTitleStyle.Render(v.title)) + 2
		if col >= start && col < start+lipglossWidth(buttonStyle.Render("[ p Pull update ]")) {
			return v.onPull(m), true
		}
	}
	if col >= lipglossWidth(header)-closeW {
		if v.onClose != nil {
			v.onClose(m)
		}
		return nil, true
	}
	return nil, false
}

func (v *viewerModal) view(width, height int) string {
	content := v.headerLine() + "\n\n" + v.vp.View()
	return centerModal(modalStyle.Render(content), width, height)
}
