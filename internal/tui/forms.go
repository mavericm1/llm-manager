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
// callback, or the unique picker-enabled field index across the form (-1 if
// none or ambiguous).
func (f *formModal) pickerFieldIndex() int {
	if f.cursor >= 0 && f.cursor < len(f.fields) && f.fields[f.cursor].onPick != nil {
		return f.cursor
	}
	found := -1
	for i := range f.fields {
		if f.fields[i].onPick != nil {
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
		_, maxLines := f.formLineBudget(m.height)
		_, start, end := f.formWindow(maxLines)
		step := max(1, end-start)
		f.cursor = min(len(f.fields), f.cursor+step)
		return f.focusInput(), false
	case tea.KeyPgUp:
		f.blurAll()
		_, maxLines := f.formLineBudget(m.height)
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
	_, maxLines := f.formLineBudget(m.height)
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
	_, maxLines := f.formLineBudget(m.height)
	cost, start, end := f.formWindow(maxLines)
	row, col, ok := modalContentPos(f.formBox(m), m.width, m.height, msg)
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
				if col >= lineW-btnW && col < lineW {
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
		return nil, true
	}
	return nil, false
}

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
	lines, _, count := c.confirmWindow(m.width, m.height)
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
	lines, _, count := c.confirmWindow(m.width, m.height)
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
	content, buttonRow := c.confirmLayout(m.width, m.height)
	box := modalStyle.Render(content)
	row, col, ok := modalContentPos(box, m.width, m.height, msg)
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
	row, _, ok := modalContentPos(box, m.width, m.height, msg)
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
	row, col, ok := modalContentPos(box, m.width, m.height, msg)
	if !ok || row != 0 {
		return nil, false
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
	boxX, boxY, boxW, boxH := modalBoxOrigin(box, m.width, m.height)
	inside := msg.X >= boxX && msg.X < boxX+boxW && msg.Y >= boxY && msg.Y < boxY+boxH
	if !inside {
		if p.onCancel != nil {
			return p.onCancel(m), true
		}
		return nil, true // click outside closes the palette
	}
	row, _, ok := modalContentPos(box, m.width, m.height, msg)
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
