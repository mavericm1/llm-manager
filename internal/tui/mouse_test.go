package tui

// Hermetic mouse-navigation tests: every hit test is verified against the
// ACTUAL rendered frame (the selected-row marker "›" pins the table
// geometry, the rendered strip/buttons pin the click targets), so the mouse
// can never drift from the render at any terminal size.

import (
	"fmt"
	"regexp"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/store"
)

// mousePress builds a left-button press at (x, y).
func mousePress(x, y int) tea.MouseMsg {
	return tea.MouseMsg{X: x, Y: y, Action: tea.MouseActionPress, Button: tea.MouseButtonLeft}
}

// mouseWheel builds a wheel press.
func mouseWheel(button tea.MouseButton) tea.MouseMsg {
	return tea.MouseMsg{Action: tea.MouseActionPress, Button: button}
}

// updateMouse applies one mouse message through the root Update routing.
func updateMouse(t *testing.T, m *Model, msg tea.MouseMsg) *Model {
	t.Helper()
	updated, _ := m.Update(msg)
	return updated.(*Model)
}

// ansiSGR matches SGR escape sequences (for plain-text strip assertions).
var ansiSGR = regexp.MustCompile("\x1b\\[[0-9;]*m")

// selectedRowY returns the absolute screen row of the line that renders the
// selected table row (the "›"-prefixed line) AND contains needle.
func selectedRowY(t *testing.T, view, needle string) int {
	t.Helper()
	lines := strings.Split(view, "\n")
	for i, line := range lines {
		if strings.Contains(line, "›") && strings.Contains(line, needle) {
			return i
		}
	}
	t.Fatalf("rendered view has no selected row containing %q", needle)
	return -1
}

// seedModels fills the models tab with n synthetic sets.
func seedModels(m *Model, n int) {
	m.models.loaded = true
	m.models.sets = make([]store.ModelSet, 0, n)
	for i := range n {
		m.models.sets = append(m.models.sets, store.ModelSet{
			SetDigest: fmt.Sprintf("deadbeef%02d", i),
			Org:       "testorg",
			Repo:      fmt.Sprintf("model-%02d", i),
			Quant:     "Q4_K_M",
			Format:    "gguf",
		})
	}
}

// ---------------------------------------------------------------------------
// Tab strip.
// ---------------------------------------------------------------------------

// TestTabSpansClickEveryTab verifies that clicking the center of every tab
// span switches to that tab — at wide (full "[n] Name") and narrow (compact
// "n:Name") terminal widths.
func TestTabSpansClickEveryTab(t *testing.T) {
	for _, size := range []struct{ width, height int }{
		{150, 35}, // full strip fits (ten tabs)
		{100, 30}, // compact strip
		{80, 30},  // compact strip
	} {
		for tab := range tabNames {
			m := newTestModel(t, TabDashboard)
			m.width, m.height = size.width, size.height
			spans := m.tabSpans()
			if len(spans) != len(tabNames) {
				t.Fatalf("width %d: tabSpans = %d, want %d", size.width, len(spans), len(tabNames))
			}
			s := spans[tab]
			// Spans are contiguous and start at column 0.
			if tab == 0 && s.startX != 0 {
				t.Errorf("width %d: first span starts at %d, want 0", size.width, s.startX)
			}
			if tab > 0 && s.startX != spans[tab-1].endX+1 {
				t.Errorf("width %d: span %d not contiguous with previous", size.width, tab)
			}
			got := updateMouse(t, m, mousePress((s.startX+s.endX)/2, 1))
			if got.tab != Tab(tab) {
				t.Errorf("width %d: click on span %d switched to tab %d", size.width, tab, got.tab)
			}
		}
	}
}

// TestTabSpansMatchRenderedStrip verifies the hit-test spans are laid out
// from EXACTLY the rendered strip labels (no coordinate drift): the plain
// text of every span must appear in the rendered tab strip row.
func TestTabSpansMatchRenderedStrip(t *testing.T) {
	for _, width := range []int{140, 100, 80} {
		m := newTestModel(t, TabDashboard)
		m.width, m.height = width, 30
		stripRow := strings.Split(m.View(), "\n")[1]
		plain := ansiSGR.ReplaceAllString(stripRow, "")
		for _, s := range m.tabSpans() {
			label := ansiSGR.ReplaceAllString(s.rendered, "")
			if !strings.Contains(plain, label) {
				t.Errorf("width %d: span label %q not in rendered strip %q", width, label, plain)
			}
		}
	}
}

// TestTabStripLayoutChoice verifies the full/compact layout decision of
// tabSpans matches viewTabs.
func TestTabStripLayoutChoice(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width, m.height = 150, 30
	if label := ansiSGR.ReplaceAllString(m.tabSpans()[0].rendered, ""); !strings.Contains(label, "[1] Dashboard") {
		t.Errorf("wide terminal: first tab label = %q, want the full [1] Dashboard layout", label)
	}
	m.width = 80
	if label := ansiSGR.ReplaceAllString(m.tabSpans()[0].rendered, ""); !strings.Contains(label, "1:Dash") {
		t.Errorf("narrow terminal: first tab label = %q, want the compact 1:Dash layout", label)
	}
	// The tenth tab (Config) keeps a digit: '0' in both layouts.
	m.width = 80
	if label := ansiSGR.ReplaceAllString(m.tabSpans()[TabConfig].rendered, ""); !strings.Contains(label, "0:Config") {
		t.Errorf("compact strip: tenth tab label = %q, want 0:Config", label)
	}
	m.width = 150
	if label := ansiSGR.ReplaceAllString(m.tabSpans()[TabConfig].rendered, ""); !strings.Contains(label, "[0] Config") {
		t.Errorf("full strip: tenth tab label = %q, want [0] Config", label)
	}
}

// ---------------------------------------------------------------------------
// Table scroll window & row clicks.
// ---------------------------------------------------------------------------

func TestTableScrollWindow(t *testing.T) {
	cases := []struct {
		cursor, total, maxRows     int
		wantStart, wantEnd         int
	}{
		{0, 5, 10, 0, 5},
		{3, 25, 10, 0, 10},
		{9, 25, 10, 0, 10},
		{10, 25, 10, 1, 11},
		{20, 25, 10, 11, 21},
		{24, 25, 10, 15, 25},
		{0, 0, 10, 0, 0},
		{5, 3, 10, 0, 3},
	}
	for _, c := range cases {
		start, end := tableScrollWindow(c.cursor, c.total, c.maxRows)
		if start != c.wantStart || end != c.wantEnd {
			t.Errorf("tableScrollWindow(%d, %d, %d) = (%d, %d), want (%d, %d)",
				c.cursor, c.total, c.maxRows, start, end, c.wantStart, c.wantEnd)
		}
	}
}

// TestModelsRowClickMatchesRenderedRow verifies the row hit test lands on
// EXACTLY the rendered row (the "›" marker pins the geometry) and that
// clicks select, the wheel scrolls through the exact j/k key path.
func TestModelsRowClickMatchesRenderedRow(t *testing.T) {
	m := newTestModel(t, TabModels)
	seedModels(m, 3)

	geom := m.tableGeometry()
	if geom == nil {
		t.Fatal("models tab has no table geometry")
	}
	// The selected row (cursor 0) renders at firstRowY.
	if y := selectedRowY(t, m.View(), "model-00"); y != geom.firstRowY {
		t.Fatalf("selected row rendered at %d, hit test says %d", y, geom.firstRowY)
	}
	// Click the third visible row.
	m = updateMouse(t, m, mousePress(10, geom.firstRowY+2))
	if m.models.cursor != 2 {
		t.Errorf("row click set cursor = %d, want 2", m.models.cursor)
	}
	// The selection moved in the render too (no drift).
	if y := selectedRowY(t, m.View(), "model-02"); y != geom.firstRowY+2 {
		t.Errorf("selected row rendered at %d, want %d", y, geom.firstRowY+2)
	}
	// Wheel up = k, wheel down = j.
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelUp))
	if m.models.cursor != 1 {
		t.Errorf("wheel up set cursor = %d, want 1", m.models.cursor)
	}
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelDown))
	if m.models.cursor != 2 {
		t.Errorf("wheel down set cursor = %d, want 2", m.models.cursor)
	}
	// Wheel past the end clamps (the j/k key path).
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelDown))
	if m.models.cursor != 2 {
		t.Errorf("wheel down past end set cursor = %d, want 2", m.models.cursor)
	}
}

// TestModelsRowClickScrolled verifies clicks map through the scroll window
// when the cursor scrolled the table.
func TestModelsRowClickScrolled(t *testing.T) {
	m := newTestModel(t, TabModels)
	seedModels(m, 25)
	m.models.cursor = 20

	geom := m.tableGeometry()
	if geom == nil {
		t.Fatal("models tab has no table geometry")
	}
	start, end := tableScrollWindow(m.models.cursor, geom.total, geom.maxRows)
	if start != 3 || end != 21 {
		t.Fatalf("scroll window = (%d, %d), want (3, 21)", start, end)
	}
	// The selected row (20) renders at firstRowY + (20 - start).
	wantY := geom.firstRowY + (m.models.cursor - start)
	if y := selectedRowY(t, m.View(), "model-20"); y != wantY {
		t.Fatalf("selected row rendered at %d, want %d", y, wantY)
	}
	// Click the FIRST visible row (model-03).
	m = updateMouse(t, m, mousePress(10, geom.firstRowY))
	if m.models.cursor != 3 {
		t.Errorf("click on first visible row set cursor = %d, want 3", m.models.cursor)
	}
	// Click below the last visible row is a no-op.
	before := m.models.cursor
	m = updateMouse(t, m, mousePress(10, geom.firstRowY+geom.maxRows))
	if m.models.cursor != before {
		t.Errorf("click below the window moved cursor to %d, want %d", m.models.cursor, before)
	}
}

// TestDashboardInstanceRowClick verifies the instance-table geometry of
// BOTH dashboard layouts (wide side-by-side and narrow stacked): the
// rendered "›" row pins firstRowY and clicks on the right half select.
func TestDashboardInstanceRowClick(t *testing.T) {
	seedInstances := func(m *Model) {
		m.instances = []InstanceInfo{
			{InstanceID: "inst-aaa", Source: "tui-run", State: "running", PID: 111, ModelLabel: "alpha", EngineLabel: "llama.cpp", Endpoint: "http://127.0.0.1:1111"},
			{InstanceID: "inst-bbb", Source: "tui-run", State: "running", PID: 222, ModelLabel: "beta", EngineLabel: "llama.cpp", Endpoint: "http://127.0.0.1:2222"},
		}
	}

	// Wide (≥ 96 columns): instance pane right of the server pane.
	m := newTestModel(t, TabDashboard)
	seedInstances(m)
	geom := m.dashboardTableGeom()
	if geom == nil {
		t.Fatal("dashboard has no table geometry")
	}
	if y := selectedRowY(t, m.View(), "alpha"); y != geom.firstRowY {
		t.Errorf("wide: selected row rendered at %d, hit test says %d", y, geom.firstRowY)
	}
	m = updateMouse(t, m, mousePress(m.width/2+10, geom.firstRowY+1))
	if m.dash.cursor != 1 {
		t.Errorf("wide: row click set cursor = %d, want 1", m.dash.cursor)
	}
	// Clicks in the LEFT half (server pane) never touch the table.
	m2 := newTestModel(t, TabDashboard)
	seedInstances(m2)
	geom2 := m2.dashboardTableGeom()
	m2 = updateMouse(t, m2, mousePress(m2.width/4, geom2.firstRowY))
	if m2.dash.cursor != 0 {
		t.Errorf("wide: left-half click moved cursor to %d", m2.dash.cursor)
	}

	// Narrow (< 96 columns): panes stacked, full-width table.
	m3 := newTestModel(t, TabDashboard)
	m3.width = 80
	seedInstances(m3)
	geom3 := m3.dashboardTableGeom()
	if geom3.minX != 0 {
		t.Errorf("narrow: minX = %d, want 0", geom3.minX)
	}
	if y := selectedRowY(t, m3.View(), "alpha"); y != geom3.firstRowY {
		t.Errorf("narrow: selected row rendered at %d, hit test says %d", y, geom3.firstRowY)
	}
	m3 = updateMouse(t, m3, mousePress(10, geom3.firstRowY+1))
	if m3.dash.cursor != 1 {
		t.Errorf("narrow: row click set cursor = %d, want 1", m3.dash.cursor)
	}
}

// TestDoubleClickDispatchesEnter verifies a second click on the same row
// within the delay dispatches Enter (bench opens the record detail modal),
// and a slow second click does not.
func TestDoubleClickDispatchesEnter(t *testing.T) {
	seedBench := func(m *Model) {
		m.bench.records = []bench.Record{{
			ModelRef:   "testorg/model-00",
			EngineName: "llama.cpp",
			EngineBackend: "cpu",
			MeasuredAt: "2026-12-19T00:00:00Z",
		}}
		m.bench.loaded = true
	}

	// Fast double-click: opens the detail viewer.
	m := newTestModel(t, TabBench)
	seedBench(m)
	geom := m.tableGeometry()
	if geom == nil {
		t.Fatal("bench tab has no table geometry")
	}
	m = updateMouse(t, m, mousePress(10, geom.firstRowY))
	if m.modal != nil {
		t.Fatal("single click opened a modal")
	}
	if m.bench.cursor != 0 {
		t.Fatalf("click set cursor = %d, want 0", m.bench.cursor)
	}
	m = updateMouse(t, m, mousePress(10, geom.firstRowY))
	if m.modal == nil {
		t.Fatal("double-click did not dispatch Enter (no detail modal)")
	}
	if _, ok := m.modal.(*viewerModal); !ok {
		t.Errorf("double-click modal = %T, want *viewerModal", m.modal)
	}

	// Slow second click: no Enter.
	m2 := newTestModel(t, TabBench)
	seedBench(m2)
	m2 = updateMouse(t, m2, mousePress(10, geom.firstRowY))
	m2.lastClickAt = time.Now().Add(-2 * doubleClickDelay) // simulate a slow gap
	m2 = updateMouse(t, m2, mousePress(10, geom.firstRowY))
	if m2.modal != nil {
		t.Error("slow second click opened a modal")
	}
}

// ---------------------------------------------------------------------------
// Action button bar & footer quick buttons.
// ---------------------------------------------------------------------------

// TestButtonBarRenderedAndClickable verifies the action bar renders on
// row 2 and its buttons dispatch through the exact tab key handlers.
func TestButtonBarRenderedAndClickable(t *testing.T) {
	// Dashboard: [S Configure] opens the serve form.
	m := newTestModel(t, TabDashboard)
	barRow := strings.Split(m.View(), "\n")[2]
	if !strings.Contains(barRow, "[S Configure]") {
		t.Fatalf("dashboard action bar missing [S Configure]: %q", ansiSGR.ReplaceAllString(barRow, ""))
	}
	spans := layoutButtonBar(tabButtons(m), m.width, 0)
	var target buttonSpan
	for _, s := range spans {
		if s.Key == "S" {
			target = s
		}
	}
	if target.Label == "" {
		t.Fatal("no [S Configure] button span")
	}
	m = updateMouse(t, m, mousePress((target.startX+target.endX)/2, 2))
	if _, ok := m.modal.(*formModal); !ok {
		t.Errorf("click [S Configure] opened %T, want *formModal", m.modal)
	}

	// Models: [ / Filter] enters the inline filter mode (the "/" key
	// path). At 100 columns the bar drops buttons that overflow (the
	// keyboard shortcuts stay), so verify at a width where all fit.
	m2 := newTestModel(t, TabModels)
	m2.width = 140
	spans2 := layoutButtonBar(tabButtons(m2), m2.width, 0)
	var filter buttonSpan
	for _, s := range spans2 {
		if s.Key == "/" {
			filter = s
		}
	}
	if filter.Label == "" {
		t.Fatal("no [/ Filter] button span")
	}
	m2 = updateMouse(t, m2, mousePress((filter.startX+filter.endX)/2, 2))
	if m2.inputMode != "filter models" {
		t.Errorf("click [/ Filter] set inputMode = %q, want %q", m2.inputMode, "filter models")
	}

	// Overflowing buttons are dropped (never wrapped, never clipped).
	m3 := newTestModel(t, TabModels)
	spans3 := layoutButtonBar(tabButtons(m3), m3.width, 0)
	if len(spans3) >= len(tabButtons(m3)) {
		t.Error("100-column models bar kept every button (expected overflow drop)")
	}
	for i := 1; i < len(spans3); i++ {
		if spans3[i].startX != spans3[i-1].endX+1 {
			t.Error("button bar spans are not contiguous")
		}
	}
}

// TestFooterQuickButtons verifies the [? Help] / [: Palette] footer buttons
// render right-aligned on the exact bottom terminal row (m.height-1) across
// ALL 9 tabs and open the right modals; the filter bar suppresses them.
func TestFooterQuickButtons(t *testing.T) {
	for i, name := range tabNames {
		tab := Tab(i)
		t.Run(name, func(t *testing.T) {
			m := newTestModel(t, tab)
			lines := strings.Split(m.View(), "\n")
			if len(lines) != m.height {
				t.Fatalf("tab %s rendered %d lines, want %d", name, len(lines), m.height)
			}
			plainFooter := ansiSGR.ReplaceAllString(lines[m.height-1], "")
			if !strings.Contains(plainFooter, "[? Help]") || !strings.Contains(plainFooter, "[: Palette]") {
				t.Fatalf("tab %s bottom row missing quick buttons: %q", name, plainFooter)
			}

			_, spans := m.layoutFooter()
			if len(spans) != 2 {
				t.Fatalf("footer spans = %d, want 2", len(spans))
			}
			var help, palette buttonSpan
			for _, s := range spans {
				switch s.Key {
				case "?":
					help = s
				case ":":
					palette = s
				}
			}
			// Click Help.
			m = updateMouse(t, m, mousePress((help.startX+help.endX)/2, m.height-1))
			vm, ok := m.modal.(*viewerModal)
			if !ok {
				t.Fatalf("tab %s: click [? Help] opened %T, want *viewerModal", name, m.modal)
			}
			if vm.title != "Keyboard Shortcuts" {
				t.Errorf("tab %s: help modal title = %q", name, vm.title)
			}

			// Click Palette (fresh model: the help modal is open).
			m2 := newTestModel(t, tab)
			m2 = updateMouse(t, m2, mousePress((palette.startX+palette.endX)/2, m2.height-1))
			if _, ok := m2.modal.(*paletteModal); !ok {
				t.Errorf("tab %s: click [: Palette] opened %T, want *paletteModal", name, m2.modal)
			}
		})
	}

	// While the filter bar is active there are no footer buttons.
	m3 := newTestModel(t, TabDashboard)
	m3.inputMode = "filter"
	if _, spans := m3.layoutFooter(); spans != nil {
		t.Error("filter bar footer exposes quick-button spans")
	}
}

// ---------------------------------------------------------------------------
// Modal mouse support.
// ---------------------------------------------------------------------------

// TestFormModalMouse verifies field clicks (focus/toggle/cycle), wheel
// navigation and the clickable Submit/Cancel row.
func TestFormModalMouse(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	submitted := false
	f := &formModal{
		title: "Test Form",
		fields: []formField{
			newTextField("name", "abc", ""),
			newBoolField("flag", false),
		},
		onSubmit: func(_ *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			submitted = true
			if values["name"] != "abc" || !checks["flag"] {
				t.Errorf("submitted values = %v / %v, want abc + flag=true", values, checks)
			}
			return nil
		},
	}
	m.openModal(f)

	box := f.formBox(m)
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	click := func(row, col int) {
		m = updateMouse(t, m, mousePress(boxX+3+col, boxY+2+row))
	}

	// Content rows: 0 title, 1 blank, 2 field0, 3 field1, 4 blank, 5 submit.
	// Click field1 (bool): focuses AND toggles it (the Enter behavior).
	click(3, 5)
	if f.cursor != 1 {
		t.Errorf("field click set cursor = %d, want 1", f.cursor)
	}
	if !f.fields[1].value {
		t.Error("bool field click did not toggle the value")
	}
	// Wheel up = Shift+Tab: cursor wraps to field0.
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelUp))
	if f.cursor != 0 {
		t.Errorf("wheel up set cursor = %d, want 0", f.cursor)
	}
	// Wheel down = Tab: back to field1.
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelDown))
	if f.cursor != 1 {
		t.Errorf("wheel down set cursor = %d, want 1", f.cursor)
	}
	// Click Submit.
	click(5, 5)
	if !submitted {
		t.Error("Submit click did not submit the form")
	}
	if m.modal != nil {
		t.Error("submitted form modal did not close")
	}

	// Cancel click closes without submitting.
	m2 := newTestModel(t, TabDashboard)
	f2 := &formModal{
		title:  "Cancel Me",
		fields: []formField{newTextField("name", "", "")},
		onSubmit: func(*Model, map[string]string, map[string]bool, map[string]int) tea.Cmd {
			t.Error("cancelled form submitted")
			return nil
		},
	}
	m2.openModal(f2)
	box2 := f2.formBox(m2)
	boxX2, boxY2, _, _ := modalBoxOrigin(box2, m2.width, m2.height)
	// Rows: 0 title, 1 blank, 2 field, 3 blank, 4 submit ("  Submit  Cancel").
	// Clicking the 2-space gap between Submit [2..10) and Cancel [12..20)
	// must NOT dismiss the modal.
	m2 = updateMouse(t, m2, mousePress(boxX2+3+10, boxY2+2+4))
	if m2.modal == nil {
		t.Error("clicking gap between Submit and Cancel unexpectedly closed the form")
	}
	// Clicking the right half of " Cancel " (col 18) must close the form.
	m2 = updateMouse(t, m2, mousePress(boxX2+3+18, boxY2+2+4))
	if m2.modal != nil {
		t.Error("Cancel click at right end of button did not close the form")
	}
}

// TestNarrowHeadersNeverDriftTableRows verifies that long pane sub-headers
// on Logs, Engines, Aliases/Profiles and Catalog are truncated to a single
// line so tableGeometry().firstRowY stays pinned to the actual rendered
// "›" row even on 100-column terminals.
func TestNarrowHeadersNeverDriftTableRows(t *testing.T) {
	for _, width := range []int{100, 120} {
		// TabLogs: left pane is width/2 (50–60 cols) — long header would
		// wrap if not clamped.
		ml := newTestModel(t, TabLogs)
		ml.width = width
		ml.logs.entries = []LogEntry{
			{ID: "tui-serve-1", Active: true, WriterPID: 4242, Source: "router server", Size: 2048},
			{ID: "tui-serve-2", Active: false, Source: "router server", Size: 1024},
		}
		geom := ml.tableGeometry()
		if geom == nil {
			t.Fatalf("width=%d logs: nil tableGeometry", width)
		}
		if y := selectedRowY(t, ml.View(), "LIVE"); y != geom.firstRowY {
			t.Errorf("width=%d logs: rendered row Y=%d, geom.firstRowY=%d", width, y, geom.firstRowY)
		}
		ml = updateMouse(t, ml, mousePress(4, geom.firstRowY+1))
		if ml.logs.cursor != 1 {
			t.Errorf("width=%d logs: click row 1 set cursor=%d, want 1", width, ml.logs.cursor)
		}

		// TabAliasesProfiles: long unified-alias header line.
		ma := newTestModel(t, TabAliasesProfiles)
		ma.width = width
		ma.aliasesProfiles.unified = []unifiedAliasRow{
			{Name: "alias-a", Source: aliasSourceCatalog, Target: "local:a"},
			{Name: "alias-b", Source: aliasSourceGlobal, Target: "hf:org/b"},
		}
		ageom := ma.tableGeometry()
		if y := selectedRowY(t, ma.View(), "alias-a"); y != ageom.firstRowY {
			t.Errorf("width=%d aliases: rendered row Y=%d, geom.firstRowY=%d", width, y, ageom.firstRowY)
		}
		ma = updateMouse(t, ma, mousePress(4, ageom.firstRowY+1))
		if ma.aliasesProfiles.cursor != 1 {
			t.Errorf("width=%d aliases: click row 1 set cursor=%d, want 1", width, ma.aliasesProfiles.cursor)
		}
	}
}

// TestShiftMouseIgnoredHelpToggleAndEscClearsFilter verifies three spec
// contracts: Shift-modified mouse events are ignored (native copy), '?'
// toggles the Help viewer closed, and Esc clears an active tab filter.
func TestShiftMouseIgnoredHelpToggleAndEscClearsFilter(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	spans := m.tabSpans()
	modelsSpan := spans[TabModels]
	shiftClick := mousePress((modelsSpan.startX+modelsSpan.endX)/2, 1)
	shiftClick.Shift = true
	m = updateMouse(t, m, shiftClick)
	if m.tab != TabDashboard {
		t.Fatalf("Shift+click switched tab to %v, want TabDashboard", m.tab)
	}

	// '?' opens Help, second '?' toggles it closed.
	_, _ = m.Update(keyMsgFromString("?"))
	if _, ok := m.modal.(*viewerModal); !ok {
		t.Fatalf("first '?' opened %T, want *viewerModal", m.modal)
	}
	_, _ = m.Update(keyMsgFromString("?"))
	if m.modal != nil {
		t.Fatalf("second '?' left modal open: %T", m.modal)
	}

	// Esc clears an active filter on TabModels and TabLogs.
	m.tab = TabModels
	m.models.filter = "qwen"
	_, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.models.filter != "" {
		t.Errorf("Esc did not clear Models filter: %q", m.models.filter)
	}
	m.tab = TabLogs
	m.logs.filter = "serve"
	_, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.logs.filter != "" {
		t.Errorf("Esc did not clear Logs filter: %q", m.logs.filter)
	}
}

// TestFormModalScrollsLongFormWithWheel verifies the wheel scrolls a long
// form through the cursor window.
func TestFormModalScrollsLongFormWithWheel(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width, m.height = 80, 24
	fields := make([]formField, 0, 10)
	for i := range 10 {
		fields = append(fields, newTextField(fmt.Sprintf("field-%02d", i), "", ""))
	}
	f := &formModal{title: "Long", fields: fields}
	m.openModal(f)
	// Wheel down 5 times: cursor walks to field5.
	for range 5 {
		m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelDown))
	}
	if f.cursor != 5 {
		t.Errorf("wheel cursor = %d, want 5", f.cursor)
	}
	// The rendered form must contain the cursor field (window follows).
	if !strings.Contains(m.View(), "field-05") {
		t.Error("scrolled form view does not render the cursor field")
	}
}

// TestConfirmModalMouse verifies the clickable Confirm/Cancel buttons.
func TestConfirmModalMouse(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	confirmed := false
	c := &confirmModal{
		title: "Remove model?",
		body:  "This deletes the model set.",
		onConfirm: func(*Model) tea.Cmd {
			confirmed = true
			return nil
		},
	}
	m.openModal(c)
	box := modalStyle.Render(c.confirmContent())
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	confirmW := lipglossWidth(buttonStyle.Render("[ Confirm (y) ]"))

	// Click Confirm.
	m = updateMouse(t, m, mousePress(boxX+3+4, boxY+2+c.confirmButtonRow()))
	if !confirmed {
		t.Error("Confirm click did not run onConfirm")
	}
	if m.modal != nil {
		t.Error("confirmed dialog did not close")
	}

	// Click Cancel.
	m2 := newTestModel(t, TabDashboard)
	c2 := &confirmModal{
		title: "Remove?",
		body:  "body",
		onConfirm: func(*Model) tea.Cmd {
			t.Error("cancelled confirm ran onConfirm")
			return nil
		},
	}
	m2.openModal(c2)
	box2 := modalStyle.Render(c2.confirmContent())
	boxX2, boxY2, _, _ := modalBoxOrigin(box2, m2.width, m2.height)
	cancelCol := 2 + confirmW + 2 + 2
	m2 = updateMouse(t, m2, mousePress(boxX2+3+cancelCol, boxY2+2+c2.confirmButtonRow()))
	if m2.modal != nil {
		t.Error("Cancel click did not close the dialog")
	}
}

// TestQuitModalMouse verifies the clickable d/s/c choice lines.
func TestQuitModalMouse(t *testing.T) {
	newQuit := func(detach, stop *bool) *quitModal {
		return &quitModal{
			title: "Quit", summary: "1 running", canDetach: true,
			onDetach:  func(*Model) tea.Cmd { *detach = true; return nil },
			onStopAll: func(*Model) tea.Cmd { *stop = true; return nil },
		}
	}

	// Detach click.
	m := newTestModel(t, TabDashboard)
	detachCalled, stopCalled := false, false
	q := newQuit(&detachCalled, &stopCalled)
	m.openModal(q)
	content, detachRow, _, _ := q.quitContent()
	box := modalStyle.Render(content)
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	m = updateMouse(t, m, mousePress(boxX+3+5, boxY+2+detachRow))
	if !detachCalled {
		t.Error("detach click did not run onDetach")
	}
	if m.modal != nil {
		t.Error("detach click did not close the dialog")
	}

	// Stop click.
	m2 := newTestModel(t, TabDashboard)
	detachCalled2, stopCalled2 := false, false
	q2 := newQuit(&detachCalled2, &stopCalled2)
	m2.openModal(q2)
	content2, _, stopRow, _ := q2.quitContent()
	box2 := modalStyle.Render(content2)
	boxX2, boxY2, _, _ := modalBoxOrigin(box2, m2.width, m2.height)
	m2 = updateMouse(t, m2, mousePress(boxX2+3+5, boxY2+2+stopRow))
	if !stopCalled2 {
		t.Error("stop click did not run onStopAll")
	}
	if detachCalled2 {
		t.Error("stop click ran onDetach")
	}
	if m2.modal != nil {
		t.Error("stop click did not close the dialog")
	}

	// Cancel click.
	m3 := newTestModel(t, TabDashboard)
	detachCalled3, stopCalled3 := false, false
	q3 := newQuit(&detachCalled3, &stopCalled3)
	m3.openModal(q3)
	content3, _, _, cancelRow := q3.quitContent()
	box3 := modalStyle.Render(content3)
	boxX3, boxY3, _, _ := modalBoxOrigin(box3, m3.width, m3.height)
	m3 = updateMouse(t, m3, mousePress(boxX3+3+5, boxY3+2+cancelRow))
	if m3.modal != nil {
		t.Error("cancel click did not close the dialog")
	}
	if detachCalled3 || stopCalled3 {
		t.Error("cancel click ran an action")
	}

	// !canDetach: only stop/cancel offered; the detach row is inert.
	m4 := newTestModel(t, TabDashboard)
	q4 := &quitModal{title: "Quit", summary: "s", canDetach: false}
	m4.openModal(q4)
	content4, detach4, _, cancel4 := q4.quitContent()
	if detach4 != -1 {
		t.Errorf("no-detach detachRow = %d, want -1", detach4)
	}
	box4 := modalStyle.Render(content4)
	boxX4, boxY4, _, _ := modalBoxOrigin(box4, m4.width, m4.height)
	m4 = updateMouse(t, m4, mousePress(boxX4+3+5, boxY4+2+cancel4))
	if m4.modal != nil {
		t.Error("no-detach cancel click did not close")
	}
}

// TestViewerModalMouse verifies wheel scrolling and the [ Close ] button.
func TestViewerModalMouse(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	text := strings.Repeat("scrollable line\n", 200)
	v := newViewerModal("Test Viewer", text, m.width, m.height)
	closed := false
	v.onClose = func(*Model) { closed = true }
	m.openModal(v)

	// Wheel down scrolls the viewport (the viewport's own wheel path).
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelDown))
	if v.vp.YOffset == 0 {
		t.Error("wheel down did not scroll the viewport")
	}
	down := v.vp.YOffset
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelUp))
	if v.vp.YOffset >= down {
		t.Errorf("wheel up: YOffset = %d, want < %d", v.vp.YOffset, down)
	}

	// Click the header's [ Close ] button.
	header := v.headerLine()
	closeW := lipglossWidth(buttonStyle.Render("[ Close ]"))
	box := modalStyle.Render(header + "\n\n" + v.vp.View())
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	closeCol := lipglossWidth(header) - closeW + 1
	m = updateMouse(t, m, mousePress(boxX+3+closeCol, boxY+2))
	if !closed {
		t.Error("Close click did not run onClose")
	}
	if m.modal != nil {
		t.Error("Close click did not close the viewer")
	}
}

// TestPaletteModalMouse verifies wheel navigation, match-row clicks and
// click-outside-to-close.
func TestPaletteModalMouse(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	ran := ""
	mk := func(name string) paletteAction {
		return paletteAction{Title: name, Hint: "hint", Run: func(*Model) tea.Cmd {
			ran = name
			return nil
		}}
	}
	actions := []paletteAction{mk("Alpha"), mk("Beta"), mk("Gamma")}
	p := newPaletteModal(actions)
	m.openModal(p)

	// Wheel down moves the match cursor.
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelDown))
	if p.cursor != 1 {
		t.Errorf("wheel down cursor = %d, want 1", p.cursor)
	}
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelUp))
	if p.cursor != 0 {
		t.Errorf("wheel up cursor = %d, want 0", p.cursor)
	}

	// Click the first match row (content row 3: title, filter, blank, match).
	box := modalStyle.Render(p.paletteContent())
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	m = updateMouse(t, m, mousePress(boxX+3+5, boxY+2+3))
	if ran != "Alpha" {
		t.Errorf("match click ran %q, want Alpha", ran)
	}
	if m.modal != nil {
		t.Error("palette did not close after running an action")
	}

	// Click outside the box closes the palette.
	m2 := newTestModel(t, TabDashboard)
	m2.openModal(newPaletteModal(actions))
	m2 = updateMouse(t, m2, mousePress(0, 0))
	if m2.modal != nil {
		t.Error("click outside did not close the palette")
	}
}

// TestModalBoxOriginMatchesCenteredRender pins modalBoxOrigin against the
// ACTUAL centerModal render (border position in the output) at several
// sizes, so modal clicks can never drift from the render.
func TestModalBoxOriginMatchesCenteredRender(t *testing.T) {
	for _, size := range []struct{ width, height int }{
		{100, 30}, {140, 40}, {80, 24}, {60, 20},
	} {
		m := newTestModel(t, TabDashboard)
		m.width, m.height = size.width, size.height
		c := &confirmModal{title: "Geometry check", body: "line one\nline two\nline three"}
		content := c.confirmContent()
		box := modalStyle.Render(content)
		rendered := centerModal(box, m.width, m.height)

		boxX, boxY, boxW, boxH := modalBoxOrigin(box, m.width, m.height)
		lines := strings.Split(rendered, "\n")
		if boxY >= len(lines) {
			t.Fatalf("size %v: origin row %d beyond render (%d lines)", size, boxY, len(lines))
		}
		plainTop := ansiSGR.ReplaceAllString(lines[boxY], "")
		if got := strings.Index(plainTop, "╭"); got != boxX {
			t.Errorf("size %v: rendered box left = %d, origin says %d", size, got, boxX)
		}
		if boxW <= 0 || boxH <= 0 {
			t.Errorf("size %v: box size (%d, %d) not positive", size, boxW, boxH)
		}
		// The box's bottom-right corner must sit inside the terminal.
		if boxX+boxW > m.width && boxW <= m.width {
			t.Errorf("size %v: box wider than terminal", size)
		}
	}
}

// ---------------------------------------------------------------------------
// Robustness: mouse events never panic on any tab / state.
// ---------------------------------------------------------------------------

func TestMouseNeverPanics(t *testing.T) {
	for tab := TabDashboard; tab <= TabConfig; tab++ {
		m := newTestModel(t, tab)
		// Wheel over every row band + clicks at representative positions.
		for _, msg := range []tea.MouseMsg{
			mouseWheel(tea.MouseButtonWheelUp),
			mouseWheel(tea.MouseButtonWheelDown),
			mousePress(0, 0),
			mousePress(m.width-1, 0),
			mousePress(5, 1),
			mousePress(m.width-1, m.height-1),
			mousePress(10, m.height/2),
			{Action: tea.MouseActionRelease, Button: tea.MouseButtonLeft},
			{Action: tea.MouseActionMotion, Button: tea.MouseButtonNone},
			{Action: tea.MouseActionPress, Button: tea.MouseButtonRight},
			{Action: tea.MouseActionPress, Button: tea.MouseButtonWheelLeft},
		} {
			_ = updateMouse(t, m, msg)
		}
	}
}

// TestKeyMsgFromString verifies the key synthesis used by button clicks.
func TestKeyMsgFromString(t *testing.T) {
	if got := keyMsgFromString("enter"); got.Type != tea.KeyEnter {
		t.Errorf("enter = %v, want KeyEnter", got.Type)
	}
	if got := keyMsgFromString("esc"); got.Type != tea.KeyEsc {
		t.Errorf("esc = %v, want KeyEsc", got.Type)
	}
	if got := keyMsgFromString("s"); got.Type != tea.KeyRunes || string(got.Runes) != "s" {
		t.Errorf("s = %v/%q, want runes s", got.Type, string(got.Runes))
	}
	if got := keyMsgFromString("/"); got.Type != tea.KeyRunes || string(got.Runes) != "/" {
		t.Errorf("/ = %v/%q, want runes /", got.Type, string(got.Runes))
	}
}

func TestStableModeButtons(t *testing.T) {
	for _, width := range []int{80, 100, 140, 180} {
		m := newTestModel(t, TabEngines)
		m.width = width
		positions := func() map[string][2]int {
			out := map[string][2]int{}
			for row, spans := range m.buttonRows() {
				line := ansiSGR.ReplaceAllString(renderButtonSpans(spans), "")
				for _, s := range spans {
					if !strings.HasPrefix(line[s.startX:], ansiSGR.ReplaceAllString(s.Label, "")) {
						t.Fatalf("rendered position drift: %s", line)
					}
					out[s.Key] = [2]int{row, s.startX}
				}
			}
			return out
		}
		check := func(tab Tab, change func(), keys ...string) {
			t.Helper()
			m.tab = tab
			before := positions()
			change()
			after := positions()
			for _, k := range keys {
				a, ok := before[k]
				b, ok2 := after[k]
				if ok != ok2 || a != b || width >= 140 && !ok {
					t.Fatalf("width %d tab %v key %s: %v -> %v", width, tab, k, before, after)
				}
			}
		}
		check(TabEngines, func() { m.Update(key('v')) }, "v", "h", "/", "I", "B", "r", "S", "m", "D")
		check(TabDashboard, func() { m.server.Running = true }, "S", "n", "X", "l")
		check(TabAliasesProfiles, func() { m.aliasesProfiles.view = 1 }, "v", "enter", "n", "e", "d")
		check(TabLogs, func() { m.logs.liveOnly = true; m.logs.showActivity = true }, "enter", "a", "v", "d", "P", "f", "+", "-", "/", "r")
		check(TabHub, func() { m.hub.inQuants = true }, "p", "D", "q", "a", "c", "enter")
		check(TabHub, func() { m.hub.inDownloads = true }, "esc", "p", "enter", "r")
	}
}
