package tui

// Reusable interactive modals: a multi-field form (text inputs, boolean
// toggles, enum cyclers) with inline validation, a confirm dialog, a
// scrollable text/report viewer and the command palette — everything is
// 1–2 keystrokes away.

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// ---------------------------------------------------------------------------
// Form fields.
// ---------------------------------------------------------------------------

// fieldKind is one form field kind.
type fieldKind int

const (
	fieldText fieldKind = iota
	fieldBool
	fieldChoice
)

// formField is one form field.
type formField struct {
	// Kind is the field kind.
	Kind fieldKind
	// Label is the displayed label.
	Label string
	// Hint is the optional inline hint.
	Hint string

	// Text state.
	input textinput.Model
	// Bool state.
	value bool
	// Choice state.
	options []string
	idx     int
	// Error is the inline validation error.
	Error string
	// Required marks a field that must not be empty (submitForm blocks
	// with an inline error).
	Required bool
}

func newTextField(label, value, hint string) formField {
	ti := textinput.New()
	ti.Prompt = ""
	ti.CharLimit = 512
	ti.Width = 48
	ti.SetValue(value)
	return formField{Kind: fieldText, Label: label, Hint: hint, input: ti}
}

// newRequiredTextField is newTextField with the inline "required"
// validation: submitting with an empty value is blocked.
func newRequiredTextField(label, value, hint string) formField {
	f := newTextField(label, value, hint)
	f.Required = true
	return f
}

// newPasswordField is a masked text field (API keys and similar secrets):
// the value is NEVER echoed in plaintext — only the mask character is
// rendered.
func newPasswordField(label, value, hint string) formField {
	ti := textinput.New()
	ti.Prompt = ""
	ti.CharLimit = 512
	ti.Width = 48
	ti.EchoMode = textinput.EchoPassword
	ti.EchoCharacter = '•'
	ti.SetValue(value)
	return formField{Kind: fieldText, Label: label, Hint: hint, input: ti}
}

func newBoolField(label string, value bool) formField {
	return formField{Kind: fieldBool, Label: label, value: value}
}

func newChoiceField(label string, options []string, idx int) formField {
	if idx < 0 || idx >= len(options) {
		idx = 0
	}
	return formField{Kind: fieldChoice, Label: label, options: append([]string(nil), options...), idx: idx}
}

// text returns the text value.
func (f *formField) text() string { return strings.TrimSpace(f.input.Value()) }

// textView renders the field's current value for display.
func (f *formField) textView(focused bool) string {
	switch f.Kind {
	case fieldText:
		v := f.input.View()
		if focused {
			v = lipgloss.NewStyle().Foreground(colorCyan).Render(v)
		}
		return v
	case fieldBool:
		box := "[ ]"
		if f.value {
			box = "[x]"
		}
		if focused {
			return lipgloss.NewStyle().Foreground(colorCyan).Render(box)
		}
		return box
	case fieldChoice:
		v := fmt.Sprintf("‹ %s ›", f.options[f.idx])
		if focused {
			v = lipgloss.NewStyle().Foreground(colorCyan).Render(v)
		}
		return v
	}
	return ""
}

// cycleLeft / cycleRight move a choice field.
func (f *formField) cycleLeft() {
	if f.Kind == fieldChoice && len(f.options) > 0 {
		f.idx = (f.idx - 1 + len(f.options)) % len(f.options)
	}
}

func (f *formField) cycleRight() {
	if f.Kind == fieldChoice && len(f.options) > 0 {
		f.idx = (f.idx + 1) % len(f.options)
	}
}

func (f *formField) toggle() {
	if f.Kind == fieldBool {
		f.value = !f.value
	}
}

// ---------------------------------------------------------------------------
// Form modal.
// ---------------------------------------------------------------------------

// formModal is the multi-field interactive form: Tab/↓/Shift+Tab/↑ field
// navigation, Enter to submit (on the submit row or via Ctrl+S anywhere),
// Esc to cancel, inline validation errors.
type formModal struct {
	title  string
	fields []formField
	cursor int // len(fields) == the submit button
	// validate, when non-nil, receives the text values and returns
	// per-label inline validation errors.
	validate func(values map[string]string) map[string]string

	// onSubmit receives the form values when the user submits.
	onSubmit func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd
}

// focusInput focuses the active text field.
func (f *formModal) focusInput() tea.Cmd {
	if f.cursor < len(f.fields) && f.fields[f.cursor].Kind == fieldText {
		return f.fields[f.cursor].input.Focus()
	}
	return textinput.Blink
}

func (f *formModal) blurAll() {
	for i := range f.fields {
		f.fields[i].input.Blur()
	}
}

// update routes one key message; it returns the command and whether the
// modal closed (submitted or cancelled).
func (f *formModal) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	// Ctrl+S submits from anywhere.
	if keyMsg.Type == tea.KeyCtrlS {
		return f.submitForm(m)
	}
	// Left/Right cycle choice fields; on text fields they move the text
	// cursor (the input router below handles them).
	if (keyMsg.Type == tea.KeyLeft || keyMsg.Type == tea.KeyRight) &&
		f.cursor < len(f.fields) && f.fields[f.cursor].Kind == fieldChoice {
		if keyMsg.Type == tea.KeyLeft {
			f.fields[f.cursor].cycleLeft()
		} else {
			f.fields[f.cursor].cycleRight()
		}
		return nil, false
	}
	// Space types a space into text fields (it falls through to the
	// input router); it toggles bools and cycles choices.
	if keyMsg.Type == tea.KeySpace && f.cursor < len(f.fields) {
		switch f.fields[f.cursor].Kind {
		case fieldBool:
			f.fields[f.cursor].toggle()
			return nil, false
		case fieldChoice:
			f.fields[f.cursor].cycleRight()
			return nil, false
		}
		// fieldText: fall through to the input router.
	}
	switch keyMsg.Type {
	case tea.KeyEsc, tea.KeyCtrlC:
		f.blurAll()
		return nil, true
	case tea.KeyTab, tea.KeyDown:
		f.blurAll()
		if f.cursor < len(f.fields) {
			f.cursor++
		} else {
			f.cursor = 0
		}
		return f.focusInput(), false
	case tea.KeyShiftTab, tea.KeyUp:
		f.blurAll()
		if f.cursor > 0 {
			f.cursor--
		} else {
			f.cursor = len(f.fields)
		}
		return f.focusInput(), false
	case tea.KeyEnter:
		if f.cursor >= len(f.fields) {
			return f.submitForm(m)
		}
		field := &f.fields[f.cursor]
		switch field.Kind {
		case fieldText:
			// Enter on a text field advances to the next field.
			if f.cursor < len(f.fields)-1 {
				f.blurAll()
				f.cursor++
				return f.focusInput(), false
			}
			return f.submitForm(m)
		case fieldBool:
			field.toggle()
			return nil, false
		case fieldChoice:
			field.cycleRight()
			return nil, false
		}
		return nil, false
	}
	// Everything else routes to the focused text input.
	if f.cursor < len(f.fields) && f.fields[f.cursor].Kind == fieldText {
		var cmd tea.Cmd
		f.fields[f.cursor].input, cmd = f.fields[f.cursor].input.Update(msg)
		return cmd, false
	}
	return nil, false
}

// submitForm validates and invokes the onSubmit callback. Inline errors
// (required fields, the optional validate hook) BLOCK the submission: the
// modal stays open with the errors rendered.
func (f *formModal) submitForm(m *Model) (tea.Cmd, bool) {
	values := map[string]string{}
	checks := map[string]bool{}
	choices := map[string]int{}
	for i := range f.fields {
		field := &f.fields[i]
		field.Error = ""
		switch field.Kind {
		case fieldText:
			v := field.text()
			if v == "" && field.Required {
				field.Error = "required"
			}
			values[field.Label] = v
		case fieldBool:
			checks[field.Label] = field.value
		case fieldChoice:
			choices[field.Label] = field.idx
			values[field.Label] = field.options[field.idx]
		}
	}
	if f.validate != nil {
		errs := f.validate(values)
		for label, msg := range errs {
			for i := range f.fields {
				if f.fields[i].Label == label {
					f.fields[i].Error = msg
				}
			}
		}
	}
	// Unconditional inline-error check (required fields AND validate).
	for i := range f.fields {
		if f.fields[i].Error != "" {
			return nil, false
		}
	}
	f.blurAll()
	var cmd tea.Cmd
	if f.onSubmit != nil {
		cmd = f.onSubmit(m, values, checks, choices)
	}
	return cmd, true
}

// view renders the modal box. Long forms scroll: the cursor field is
// always inside the visible window, ▲/▼ indicators mark hidden fields and
// the Submit/Cancel row is always visible.
func (f *formModal) view(width, height int) string {
	// Line budget inside the box: border(2) + padding(2) + title(1) +
	// blank(1) + blank(1) + submit row(1) + the trailing newline the
	// border renderer adds (1) = 9 lines of chrome; one more line is
	// reserved for the scroll indicator.
	budget := height - 9
	if budget < 3 {
		budget = 3
	}
	maxLines := budget - 1
	if maxLines < 2 {
		maxLines = 2
	}

	n := len(f.fields)
	// Per-field line cost (error line / focused hint line).
	cost := make([]int, n)
	for i := range f.fields {
		cost[i] = 1
		if f.fields[i].Error != "" {
			cost[i] = 2
		} else if i == f.cursor && f.fields[i].Hint != "" {
			cost[i] = 2
		}
	}

	// The window must contain the anchor (the cursor field, or the
	// submit row); grow forward, then backward, while the budget holds.
	anchor := f.cursor
	if anchor > n {
		anchor = n
	}
	start, end := anchor, anchor+1
	if end > n {
		end = n
	}
	used := 0
	for i := start; i < end; i++ {
		used += cost[i]
	}
	for end < n && used+cost[end] <= maxLines {
		used += cost[end]
		end++
	}
	for start > 0 && used+cost[start-1] <= maxLines {
		used += cost[start-1]
		start--
	}

	var b strings.Builder
	b.WriteString(modalTitleStyle.Render(f.title) + "\n\n")
	if start > 0 {
		b.WriteString(mutedStyle.Render(fmt.Sprintf("  ▲ %d more above", start)) + "\n")
	}
	for i := start; i < end; i++ {
		field := &f.fields[i]
		focused := i == f.cursor
		marker := "  "
		if focused {
			marker = "> "
		}
		label := mutedStyle.Render(field.Label)
		if focused {
			label = titleStyle.Render(field.Label)
		}
		line := fmt.Sprintf("%s%-18s %s", marker, label, field.textView(focused))
		b.WriteString(line + "\n")
		if field.Error != "" {
			b.WriteString(errStyle.Render("    ⚠ "+field.Error) + "\n")
		} else if field.Hint != "" && focused {
			b.WriteString(mutedStyle.Render("    "+field.Hint) + "\n")
		}
	}
	if end < n {
		b.WriteString(mutedStyle.Render(fmt.Sprintf("  ▼ %d more below", n-end)) + "\n")
	}
	b.WriteString("\n")
	if f.cursor >= len(f.fields) {
		b.WriteString("  " + selectedRowStyle.Render(" Submit ") + "  " + mutedStyle.Render(" Cancel ") +
			"   (Tab navigate · Enter select · Ctrl+S submit · Esc cancel)\n")
	} else {
		b.WriteString("  " + mutedStyle.Render(" Submit ") + "  " + mutedStyle.Render(" Cancel ") +
			"   (Tab navigate · Enter select · Ctrl+S submit · Esc cancel)\n")
	}
	content := b.String()
	box := modalStyle.Render(content)
	return centerModal(box, width, height)
}

// ---------------------------------------------------------------------------
// Confirm dialog.
// ---------------------------------------------------------------------------

// confirmModal is the destructive-action confirmation: y/Enter confirm,
// n/Esc cancel.
type confirmModal struct {
	title     string
	body      string
	onConfirm func(m *Model) tea.Cmd
}

func (c *confirmModal) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	switch {
	case keyMsg.Type == tea.KeyEsc || keyRune(keyMsg) == "n":
		return nil, true
	case keyRune(keyMsg) == "y" || keyMsg.Type == tea.KeyEnter:
		var cmd tea.Cmd
		if c.onConfirm != nil {
			cmd = c.onConfirm(m)
		}
		return cmd, true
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

func (c *confirmModal) view(width, height int) string {
	content := modalTitleStyle.Render(c.title) + "\n\n" + c.body +
		"\n\n" + mutedStyle.Render("y/Enter confirm · n/Esc cancel")
	return centerModal(modalStyle.Render(content), width, height)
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
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	r := strings.ToLower(keyRune(keyMsg))
	switch {
	case keyMsg.Type == tea.KeyEsc || r == "c" || (!q.canDetach && r == "n"):
		return nil, true
	case q.canDetach && r == "d":
		if q.onDetach != nil {
			return q.onDetach(m), true
		}
		return nil, true
	case r == "s" || (!q.canDetach && (r == "y" || keyMsg.Type == tea.KeyEnter)):
		if q.onStopAll != nil {
			return q.onStopAll(m), true
		}
		return nil, true
	}
	return nil, false
}

func (q *quitModal) view(width, height int) string {
	var b strings.Builder
	b.WriteString(modalTitleStyle.Render(q.title) + "\n\n")
	b.WriteString("Active runtime:\n")
	b.WriteString("  " + titleStyle.Render(q.summary) + "\n\n")
	if q.canDetach {
		b.WriteString("  " + badge("active", "[d]") + " Detach & quit   — leave server/models running in background\n")
		b.WriteString("                        " + mutedStyle.Render("(reattaches automatically on next `llmmgr tui`)") + "\n")
		b.WriteString("  " + badge("err", "[s]") + " Stop all & quit — shut down server and all runs cleanly\n")
		b.WriteString("  " + badge("muted", "[c]") + " Cancel / Esc    — stay in TUI\n")
	} else {
		b.WriteString("  " + badge("err", "[s]") + " Stop all & quit (s / y / Enter)\n")
		b.WriteString("  " + badge("muted", "[c]") + " Cancel          (c / n / Esc)\n")
	}
	return centerModal(modalStyle.Render(b.String()), width, height)
}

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
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	switch {
	case keyMsg.Type == tea.KeyEsc || keyRune(keyMsg) == "q":
		if v.onClose != nil {
			v.onClose(m)
		}
		return nil, true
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

func (v *viewerModal) view(width, height int) string {
	header := modalTitleStyle.Render(v.title) + mutedStyle.Render("  (↑/↓ k/j scroll · g/G top/bottom · Esc close)")
	body := v.vp.View()
	content := header + "\n\n" + body
	return centerModal(modalStyle.Render(content), width, height)
}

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

// paletteModal is the filterable command palette (":" or Ctrl+P): every
// quick action across the entire app.
type paletteModal struct {
	actions []paletteAction
	filter  textinput.Model
	cursor  int
	matches []int
}

func newPaletteModal(actions []paletteAction) *paletteModal {
	ti := textinput.New()
	ti.Prompt = ": "
	ti.CharLimit = 128
	ti.Width = 60
	ti.Focus()
	p := &paletteModal{actions: actions, filter: ti}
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
}

func (p *paletteModal) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	switch keyMsg.Type {
	case tea.KeyEsc:
		return nil, true
	case tea.KeyUp:
		if p.cursor > 0 {
			p.cursor--
		}
		return nil, false
	case tea.KeyDown:
		if p.cursor < len(p.matches)-1 {
			p.cursor++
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

func (p *paletteModal) view(width, height int) string {
	var b strings.Builder
	b.WriteString(modalTitleStyle.Render("Command Palette") + "\n")
	b.WriteString(p.filter.View() + "\n\n")
	limit := 12
	for i, idx := range p.matches {
		if i >= limit {
			b.WriteString(mutedStyle.Render(fmt.Sprintf("  … %d more", len(p.matches)-limit)) + "\n")
			break
		}
		a := p.actions[idx]
		line := fmt.Sprintf("  %-38s %s", a.Title, mutedStyle.Render(a.Hint))
		if i == p.cursor {
			line = selectedRowStyle.Render(fmt.Sprintf("> %-37s %s", a.Title, a.Hint))
		}
		b.WriteString(line + "\n")
	}
	if len(p.matches) == 0 {
		b.WriteString(mutedStyle.Render("  no matching actions") + "\n")
	}
	return centerModal(modalStyle.Render(b.String()), width, height)
}

// ---------------------------------------------------------------------------
// Modal helpers.
// ---------------------------------------------------------------------------

// centerModal centers a rendered modal box in the terminal (lipgloss.Place
// handles the ANSI-aware centering and clipping).
func centerModal(box string, width, height int) string {
	if width <= 0 || height <= 0 {
		return box
	}
	return lipgloss.Place(width, height, lipgloss.Center, lipgloss.Center, box)
}
