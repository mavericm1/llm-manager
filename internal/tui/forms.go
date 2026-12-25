package tui

// Reusable interactive modals: a multi-field form (text inputs, boolean
// toggles, enum cyclers) with inline validation, a confirm dialog, a
// scrollable text/report viewer and the command palette — everything is
// 1–2 keystrokes away.

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/bubbles/textinput"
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
	fieldAction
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
	// Bool state. Optional caption keeps a file name visible next to the checkbox.
	caption string
	value   bool
	// Choice state.
	options      []string
	optionLabels []string
	onCycle      func(int)
	onFocus      func()
	idx          int
	// Error is the inline validation error.
	Error string
	// Required marks a field that must not be empty (submitForm blocks
	// with an inline error).
	Required bool
	// pickLabel and onPick optionally attach a clickable / Ctrl+L / F2
	// picker button to a text field (e.g. choosing a local model for ref)
	// while still allowing free-form typing.
	pickLabel string
	onPick    func(m *Model, f *formModal) tea.Cmd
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
	ti.CharLimit = max(512, len(value))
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

// attachModelPicker turns a text formField into a picker-enabled field
// (keyboard Ctrl+L / F2 or clicking [Pick]) while keeping free-form typing.
func attachModelPicker(field formField, onPick func(m *Model, fm *formModal) tea.Cmd) formField {
	field.input.Width = 41 // leaves room for " [Pick]" within the 48-col column
	field.pickLabel = "[Pick]"
	field.onPick = onPick
	return field
}

// pickButton renders the optional inline picker button for a text field.
func (f *formField) pickButton() string {
	if f.onPick == nil {
		return ""
	}
	lbl := f.pickLabel
	if lbl == "" {
		lbl = "[Pick]"
	}
	return buttonStyle.Render(lbl)
}

// textView renders the field's current value for display.
func (f *formField) textView(focused bool) string {
	switch f.Kind {
	case fieldAction:
		return f.pickButton()
	case fieldText:
		v := f.input.View()
		if focused {
			v = lipgloss.NewStyle().Foreground(colorCyan).Render(v)
		}
		if btn := f.pickButton(); btn != "" {
			v += " " + btn
		}
		return v
	case fieldBool:
		box := "[ ]"
		if f.value {
			box = "[x]"
		}
		if f.caption != "" {
			box += " " + f.caption
		}
		if focused {
			return lipgloss.NewStyle().Foreground(colorCyan).Render(box)
		}
		return box
	case fieldChoice:
		label := f.options[f.idx]
		if len(f.optionLabels) == len(f.options) {
			label = f.optionLabels[f.idx]
		}
		v := fmt.Sprintf("‹ %s ›", label)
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
		if f.onCycle != nil {
			f.onCycle(f.idx)
		}
	}
}

func (f *formField) cycleRight() {
	if f.Kind == fieldChoice && len(f.options) > 0 {
		f.idx = (f.idx + 1) % len(f.options)
		if f.onCycle != nil {
			f.onCycle(f.idx)
		}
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

	onCancel func(*Model) tea.Cmd
	// onSubmit receives the form values when the user submits.
	onSubmit func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd

	// onBoolToggle, when non-nil, is called with the toggled field's index
	// after a bool field flips (Space, Enter or mouse click all route
	// through toggleBool).
	onBoolToggle func(f *formModal, idx int)
	// note, when non-nil, renders one extra muted line just above the
	// Submit/Cancel row (the form's line budget reserves for it).
	note func(f *formModal) string
}

// toggleBool flips the bool field at idx and fires the onBoolToggle hook;
// every bool-toggle path (Space, Enter, mouse click) routes through here so
// the hook never misses a flip.
func (f *formModal) toggleBool(idx int) {
	f.fields[idx].toggle()
	if f.onBoolToggle != nil {
		f.onBoolToggle(f, idx)
	}
}

// findField returns the field with the given label, or nil when the form has
// no such field.
func (f *formModal) findField(label string) *formField {
	for i := range f.fields {
		if f.fields[i].Label == label {
			return &f.fields[i]
		}
	}
	return nil
}

// hasPicker reports whether any field in the form exposes a picker button.
func (f *formModal) hasPicker() bool {
	for i := range f.fields {
		if f.fields[i].onPick != nil {
			return true
		}
	}
	return false
}

// pickerFieldIndex returns the focused field's index when it has an onPick
// callback. Otherwise prefer the model reference over the draft picker.
func (f *formModal) pickerFieldIndex() int {
	if f.cursor >= 0 && f.cursor < len(f.fields) && f.fields[f.cursor].onPick != nil {
		return f.cursor
	}
	found := -1
	for i := range f.fields {
		if f.fields[i].onPick != nil {
			if f.fields[i].Label == "ref" || f.fields[i].Label == "model ref" || f.fields[i].Label == "model" {
				return i
			}
			if found >= 0 {
				return -1
			}
			found = i
		}
	}
	return found
}

// fieldLine renders one field row (shared by formContent and mouse hit-testing).
func (f *formModal) fieldLine(i int, focused bool) string {
	field := &f.fields[i]
	marker := "  "
	if focused {
		marker = "> "
	}
	label := mutedStyle.Render(field.Label)
	if focused {
		label = titleStyle.Render(field.Label)
	}
	return fmt.Sprintf("%s%-18s %s", marker, label, field.textView(focused))
}

// focusInput focuses the active text field.
func (f *formModal) focusInput() tea.Cmd {
	if f.cursor < len(f.fields) && f.fields[f.cursor].onFocus != nil {
		f.fields[f.cursor].onFocus()
	}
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
	if mouseMsg, ok := msg.(tea.MouseMsg); ok {
		return f.mouse(m, mouseMsg)
	}
	keyMsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return nil, false
	}
	// Ctrl+S submits from anywhere.
	if keyMsg.Type == tea.KeyCtrlS {
		return f.submitForm(m)
	}
	// Ctrl+L / F2 opens the picker attached to the focused field (or the
	// sole picker-enabled field in the form when another field is focused).
	if keyMsg.Type == tea.KeyCtrlL || keyMsg.Type == tea.KeyF2 {
		if idx := f.pickerFieldIndex(); idx >= 0 {
			f.blurAll()
			f.cursor = idx
			return f.fields[idx].onPick(m, f), false
		}
		return nil, false
	}
	if f.cursor < len(f.fields) && f.fields[f.cursor].Kind == fieldAction && (keyMsg.Type == tea.KeyEnter || keyMsg.Type == tea.KeySpace) {
		return f.fields[f.cursor].onPick(m, f), false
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
			f.toggleBool(f.cursor)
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
		if f.onCancel != nil {
			return f.onCancel(m), true
		}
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
	case tea.KeyPgDown:
		f.blurAll()
		_, maxLines := f.formLineBudget(m.layoutHeight())
		_, start, end := f.formWindow(maxLines)
		step := max(1, end-start)
		f.cursor = min(len(f.fields), f.cursor+step)
		return f.focusInput(), false
	case tea.KeyPgUp:
		f.blurAll()
		_, maxLines := f.formLineBudget(m.layoutHeight())
		_, start, end := f.formWindow(maxLines)
		step := max(1, end-start)
		f.cursor = max(0, f.cursor-step)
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
			f.toggleBool(f.cursor)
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

// formLineBudget is the line budget inside the form box: border(2) +
// padding(2) + title(1) + blank(1) + blank(1) + submit row(1) + the
// trailing newline the border renderer adds (1) = 9 lines of chrome; one
// more line is reserved for the scroll indicator, and one more for the
// optional note line (formModal.note). Shared by view and the mouse
// hit-testing so the geometry never drifts.
func (f *formModal) formLineBudget(height int) (budget, maxLines int) {
	budget = height - 9
	if f.note != nil {
		budget--
	}
	if budget < 3 {
		budget = 3
	}
	maxLines = budget - 1
	if maxLines < 2 {
		maxLines = 2
	}
	return budget, maxLines
}

// formWindow computes the per-field line costs (error line / focused hint
// line) and the visible field window [start, end): the window always
// contains the anchor (the cursor field, or the submit row), grown forward
// then backward while the budget holds. Shared by view and the mouse
// hit-testing.
func (f *formModal) formWindow(maxLines int) (cost []int, start, end int) {
	n := len(f.fields)
	cost = make([]int, n)
	for i := range f.fields {
		cost[i] = 1
		if f.fields[i].Error != "" {
			cost[i] = 2
		} else if i == f.cursor && f.fields[i].Hint != "" {
			cost[i] = 2
		}
	}
	anchor := f.cursor
	if anchor > n {
		anchor = n
	}
	start, end = anchor, anchor+1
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
	return cost, start, end
}

// view renders the modal box. Long forms scroll: the cursor field is
// always inside the visible window, ▲/▼ indicators mark hidden fields and
// the Submit/Cancel row is always visible.
func (f *formModal) view(width, height int) string {
	_, maxLines := f.formLineBudget(height)
	cost, start, end := f.formWindow(maxLines)
	box := modalStyle.Render(f.formContent(cost, start, end))
	return centerModal(box, width, height)
}

// formContent renders the modal content for the given field window.
func (f *formModal) formContent(cost []int, start, end int) string {
	n := len(f.fields)
	var b strings.Builder
	b.WriteString(modalTitleStyle.Render(f.title) + "\n\n")
	if start > 0 {
		b.WriteString(mutedStyle.Render(fmt.Sprintf("  ▲ %d more above", start)) + "\n")
	}
	for i := start; i < end; i++ {
		field := &f.fields[i]
		focused := i == f.cursor
		b.WriteString(f.fieldLine(i, focused) + "\n")
		if field.Error != "" {
			b.WriteString(errStyle.Render("    ⚠ "+field.Error) + "\n")
		} else if field.Hint != "" && focused {
			b.WriteString(mutedStyle.Render("    "+field.Hint) + "\n")
		}
	}
	if end < n {
		b.WriteString(mutedStyle.Render(fmt.Sprintf("  ▼ %d more below", n-end)) + "\n")
	}
	if f.note != nil {
		if s := f.note(f); s != "" {
			b.WriteString(mutedStyle.Render("  "+s) + "\n")
		}
	}
	b.WriteString("\n")
	footerHints := "   (Tab navigate · Enter select · Ctrl+S submit · Esc cancel)\n"
	if f.hasPicker() {
		footerHints = "   (Tab navigate · Ctrl+L pick · Ctrl+S submit · Esc cancel)\n"
	}
	if f.cursor >= len(f.fields) {
		b.WriteString("  " + selectedRowStyle.Render(" Submit ") + "  " + mutedStyle.Render(" Cancel ") + footerHints)
	} else {
		b.WriteString("  " + mutedStyle.Render(" Submit ") + "  " + mutedStyle.Render(" Cancel ") + footerHints)
	}
	return b.String()
}

// formBox renders the modal box exactly as view does (shared with the
// mouse hit-testing).
func (f *formModal) formBox(m *Model) string {
	_, maxLines := f.formLineBudget(m.layoutHeight())
	cost, start, end := f.formWindow(maxLines)
	return modalStyle.Render(f.formContent(cost, start, end))
}

// mouse routes one mouse message on the form: the wheel moves the field
// window through the cursor (exactly like Tab/Shift+Tab), a field click
// focuses text fields and toggles bools / cycles choices (exactly like
// Enter on that field), and the Submit/Cancel row is clickable.
func (f *formModal) mouse(m *Model, msg tea.MouseMsg) (tea.Cmd, bool) {
	if msg.Action != tea.MouseActionPress {
		return nil, false
	}
	switch msg.Button {
	case tea.MouseButtonWheelUp:
		f.blurAll()
		if f.cursor > 0 {
			f.cursor--
		} else {
			f.cursor = len(f.fields)
		}
		return f.focusInput(), false
	case tea.MouseButtonWheelDown:
		f.blurAll()
		if f.cursor < len(f.fields) {
			f.cursor++
		} else {
			f.cursor = 0
		}
		return f.focusInput(), false
	case tea.MouseButtonLeft:
	default:
		return nil, false
	}
	_, maxLines := f.formLineBudget(m.layoutHeight())
	cost, start, end := f.formWindow(maxLines)
	row, col, ok := modalContentPos(f.formBox(m), m.width, m.layoutHeight(), msg)
	if !ok {
		return nil, false
	}
	n := len(f.fields)
	// Content rows: title(0), blank(1), [▲], field rows, [▼], blank,
	// submit row.
	r := row
	if r <= 1 {
		return nil, false
	}
	r -= 2 // skip the title and the blank line
	if start > 0 {
		if r == 0 { // ▲ indicator
			return nil, false
		}
		r--
	}
	for i := start; i < end; i++ {
		if r < cost[i] {
			field := &f.fields[i]
			if r == 0 && field.onPick != nil {
				lineW := lipglossWidth(f.fieldLine(i, i == f.cursor))
				btnW := lipglossWidth(field.pickButton())
				if (field.Kind == fieldAction || col >= lineW-btnW) && col < lineW {
					f.blurAll()
					f.cursor = i
					return field.onPick(m, f), false
				}
			}
			f.blurAll()
			f.cursor = i
			switch field.Kind {
			case fieldBool:
				f.toggleBool(i)
			case fieldChoice:
				field.cycleRight()
			}
			return f.focusInput(), false
		}
		r -= cost[i]
	}
	if end < n && r == 0 { // ▼ indicator
		return nil, false
	}
	// Blank line, then the submit row.
	want := 1
	if end < n {
		want = 2 // ▼ + blank
	}
	if f.note != nil && f.note(f) != "" {
		want++ // the note line sits above the blank line
	}
	if r != want {
		return nil, false
	}
	// Submit row: "  " (0..1) + " Submit " (2..9) + "  " (10..11) + " Cancel " (12..19).
	switch {
	case col >= 2 && col < 10:
		f.cursor = n
		return f.submitForm(m)
	case col >= 12 && col < 20:
		f.blurAll()
		if f.onCancel != nil {
			return f.onCancel(m), true
		}
		return nil, true
	}
	return nil, false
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
