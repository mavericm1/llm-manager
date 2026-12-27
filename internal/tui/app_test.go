package tui

import (
	"context"
	"errors"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file provides the hermetic root-model (Update/View) test suite:
// every tab renders, the global keybindings (tabs, palette, help, quit),
// the inline filter bar, the form behaviours (space on text, choice
// cycling, required validation, password masking, scrolling at 80×24),
// the viewer g/G navigation and the secret-redaction guarantee (no token
// or API key value ever reaches a rendered frame).

var (
	sharedTUIProbersMu sync.Mutex
	sharedTUIProbers   = map[string]*hwdetect.Prober{}
)

func testTUIProber() *hwdetect.Prober {
	path := os.Getenv("PATH")
	sharedTUIProbersMu.Lock()
	defer sharedTUIProbersMu.Unlock()
	p, ok := sharedTUIProbers[path]
	if !ok {
		p = &hwdetect.Prober{CacheTTL: time.Hour}
		sharedTUIProbers[path] = p
	}
	return p
}

// newTestModel builds a Model over a temp-rooted service and sizes it.
func newTestModel(t *testing.T, tab Tab) *Model {
	t.Helper()
	svc, err := NewService(ServiceConfig{
		Paths:   config.PathsFromRoot(t.TempDir()),
		Version: "test-1.2.3",
		Commit:  "abc1234",
		Date:    "2026-12-19",
	})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	svc.prober = testTUIProber()
	m := New(svc, NewRuntimeManager(svc), tab)
	updated, _ := m.Update(tea.WindowSizeMsg{Width: 100, Height: 30})
	model := updated.(*Model)
	return model
}

// key builds a key message.
func key(runes ...rune) tea.KeyMsg {
	if len(runes) == 0 {
		return tea.KeyMsg{Type: tea.KeyRunes}
	}
	return tea.KeyMsg{Type: tea.KeyRunes, Runes: runes}
}

func TestTabNavigationKeys(t *testing.T) {
	m := newTestModel(t, TabDashboard)

	// Tab cycles forward through every tab.
	seen := map[Tab]bool{TabDashboard: true}
	for i := 0; i < len(tabNames)-1; i++ {
		updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyTab})
		m = updated.(*Model)
		seen[m.tab] = true
	}
	if len(seen) != len(tabNames) {
		t.Errorf("Tab visited %d distinct tabs, want %d", len(seen), len(tabNames))
	}

	// Shift+Tab cycles back one step.
	before := int(m.tab)
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyShiftTab})
	m = updated.(*Model)
	if want := (before + len(tabNames) - 1) % len(tabNames); int(m.tab) != want {
		t.Errorf("Shift+Tab: tab = %d, want %d", m.tab, want)
	}

	// Digit keys jump directly ('0' is the tenth tab, Config).
	updated, _ = m.Update(key('6'))
	m = updated.(*Model)
	if m.tab != TabCatalog {
		t.Errorf("key 6 landed on tab %d, want Catalog", m.tab)
	}
	updated, _ = m.Update(key('4'))
	m = updated.(*Model)
	if m.tab != TabInfer {
		t.Errorf("key 4 landed on tab %d, want Infer", m.tab)
	}
	updated, _ = m.Update(key('0'))
	m = updated.(*Model)
	if m.tab != TabConfig {
		t.Errorf("key 0 landed on tab %d, want Config", m.tab)
	}
}

func TestPaletteOpensFiltersAndCloses(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	if len(m.paletteActions()) == 0 {
		t.Fatal("palette has no actions")
	}

	// ":" opens the palette.
	updated, _ := m.Update(key(':'))
	m = updated.(*Model)
	if m.modal == nil {
		t.Fatal("':' did not open the palette")
	}
	p, ok := m.modal.(*paletteModal)
	if !ok {
		t.Fatalf("modal = %T, want *paletteModal", m.modal)
	}
	if len(p.matches) == 0 {
		t.Error("palette has no initial matches")
	}

	// A nonsense filter matches nothing.
	for _, r := range "zzzznotarealaction" {
		m.Update(key(r))
	}
	if len(p.matches) != 0 {
		t.Errorf("nonsense filter kept %d matches, want 0", len(p.matches))
	}

	// Esc closes without running anything.
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m = updated.(*Model)
	if m.modal != nil {
		t.Error("Esc did not close the palette")
	}
}

func TestDashboardServerActionsBeforeNextTick(t *testing.T) {
	for _, detached := range []bool{false, true} {
		name := "embedded"
		if detached {
			name = "detached"
		}
		t.Run(name, func(t *testing.T) {
			m := newTestModel(t, TabDashboard)
			if detached {
				exe, err := os.Executable()
				if err != nil {
					t.Fatal(err)
				}
				t.Setenv(fakeHelperEnv, "1")
				m.svc.cfg.SelfBinary = exe
			}
			defer func() { _ = m.rt.ShutdownAll(t.Context()) }()
			zero := 0
			opts := ServerStartOpts{Host: "127.0.0.1", Port: &zero}
			for range 2 {
				start := m.startServer(opts)
				if start == nil {
					t.Fatalf("start refused: %s", m.statusMsg)
				}
				if duplicate := m.startServer(opts); duplicate != nil {
					t.Error("scheduled a second listener before the first start completed")
				}
				drainTUICmds(t, m, start)
				if !m.server.sameListener(m.rt.ServerStatus()) || m.statusIsErr {
					t.Fatalf("dashboard missed startup: %s", m.statusMsg)
				}
				_, reload := m.Update(key('R'))
				drainTUICmds(t, m, reload)
				if m.statusIsErr || m.server.Metrics.CatalogReloadsTotal != 1 {
					t.Fatalf("immediate reload: %s", m.statusMsg)
				}
				_, stop := m.Update(key('x'))
				drainTUICmds(t, m, stop)
				if m.server.Running || m.rt.ServerStatus().Running || m.statusIsErr {
					t.Fatalf("dashboard missed stop: %s", m.statusMsg)
				}
			}
		})
	}
}

func TestViewerGotoTopBottom(t *testing.T) {
	long := strings.Repeat("line\n", 500)
	m := newTestModel(t, TabDashboard)
	m.openModal(newViewerModal("Report", long, 100, 30))
	vm := m.modal.(*viewerModal)

	m.Update(key('G')) // bottom
	if vm.vp.YOffset == 0 {
		t.Error("'G' did not scroll to the bottom")
	}
	m.Update(key('g')) // top
	if vm.vp.YOffset != 0 {
		t.Errorf("'g' did not scroll to the top (YOffset %d)", vm.vp.YOffset)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnd})
	if vm.vp.YOffset == 0 {
		t.Error("End did not scroll to the bottom")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyHome})
	if vm.vp.YOffset != 0 {
		t.Errorf("Home did not scroll to the top (YOffset %d)", vm.vp.YOffset)
	}
}

func TestCatalogFilterBar(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	m.catalog.rows = []CatalogRow{
		{Model: store.DownloadableModel{ID: "alpha-model"}},
		{Model: store.DownloadableModel{ID: "beta-model"}},
	}
	m.catalog.cursor = 1

	// "/" opens the inline filter, pre-seeded with the current filter.
	m.Update(key('/'))
	if m.inputMode == "" {
		t.Fatal("'/' did not open the inline filter")
	}
	for _, r := range "bet" {
		m.Update(key(r))
	}
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(*Model)

	if m.inputMode != "" {
		t.Error("Enter did not close the filter bar")
	}
	if m.catalog.filter != "bet" {
		t.Errorf("catalog.filter = %q, want bet", m.catalog.filter)
	}
	if m.catalog.cursor != 0 {
		t.Errorf("cursor = %d after filter commit, want 0", m.catalog.cursor)
	}
	if got := len(m.catalog.filteredRows()); got != 1 {
		t.Errorf("filteredRows = %d, want 1", got)
	}
	if !strings.Contains(m.View(), "filter: bet") {
		t.Error("view does not show the active filter")
	}

	// Esc cancels the filter without committing.
	m.Update(key('/'))
	m.Update(key('x'))
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m = updated.(*Model)
	if m.catalog.filter != "bet" {
		t.Errorf("Esc clobbered the filter: %q", m.catalog.filter)
	}
}

func TestFormSpaceTypesIntoTextField(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	f := &formModal{title: "space test", fields: []formField{
		newTextField("name", "", "type here"),
	}}
	m.openModal(f)

	for _, r := range "hello world" {
		m.Update(key(r))
	}
	if got := f.fields[0].text(); got != "hello world" {
		t.Errorf("text field value = %q, want %q (space must type, not toggle)", got, "hello world")
	}
}

func TestFormChoiceCyclingAndBoolToggle(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	f := &formModal{title: "choice test", fields: []formField{
		newChoiceField("goal", []string{"balanced", "throughput", "latency"}, 0),
		newBoolField("force", false),
	}}
	m.openModal(f)

	// Right/Left cycle the choice field.
	m.Update(tea.KeyMsg{Type: tea.KeyRight})
	if f.fields[0].idx != 1 {
		t.Errorf("Right: choice idx = %d, want 1", f.fields[0].idx)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyLeft})
	if f.fields[0].idx != 0 {
		t.Errorf("Left: choice idx = %d, want 0", f.fields[0].idx)
	}
	// Space cycles the choice and toggles the bool.
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if f.fields[0].idx != 1 {
		t.Errorf("space on choice: idx = %d, want 1", f.fields[0].idx)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyTab}) // move to the bool field
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !f.fields[1].value {
		t.Error("space on bool did not toggle it")
	}
}

func TestFormRequiredBlocksSubmit(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	submitted := false
	f := &formModal{
		title: "required test",
		fields: []formField{
			newRequiredTextField("model", "", "must not be empty"),
		},
		onSubmit: func(*Model, map[string]string, map[string]bool, map[string]int) tea.Cmd {
			submitted = true
			return nil
		},
	}
	m.openModal(f)

	// Ctrl+S with an empty required field is blocked with an inline error.
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if submitted {
		t.Error("submit succeeded with an empty required field")
	}
	if m.modal == nil {
		t.Fatal("modal closed despite the validation error")
	}
	if f.fields[0].Error != "required" {
		t.Errorf("field error = %q, want required", f.fields[0].Error)
	}
	if !strings.Contains(m.View(), "required") {
		t.Error("inline error not rendered")
	}

	// Filling the field lets the submission through.
	for _, r := range "some-model" {
		m.Update(key(r))
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if !submitted {
		t.Error("submit blocked even after filling the required field")
	}
	if m.modal != nil {
		t.Error("modal did not close on a valid submit")
	}
}

func TestFormValidateHookBlocksSubmit(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	f := &formModal{
		title: "validate test",
		fields: []formField{
			newTextField("port", "99999", "out of range"),
		},
		validate: func(values map[string]string) map[string]string {
			if values["port"] == "99999" {
				return map[string]string{"port": "port out of range"}
			}
			return nil
		},
		onSubmit: func(*Model, map[string]string, map[string]bool, map[string]int) tea.Cmd { return nil },
	}
	m.openModal(f)
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal == nil {
		t.Error("validate-hook error did not block the submit")
	}
	if f.fields[0].Error != "port out of range" {
		t.Errorf("field error = %q, want the validate message", f.fields[0].Error)
	}
}

func TestFormScrollsAtSmallHeight(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	fields := make([]formField, 0, 20)
	for i := range 20 {
		fields = append(fields, newTextField(labelN(i), "", ""))
	}
	f := &formModal{title: "long form", fields: fields}
	m.openModal(f)
	// Shrink the terminal to 80×24.
	updated, _ := m.Update(tea.WindowSizeMsg{Width: 80, Height: 24})
	m = updated.(*Model)

	view := m.View()
	if !strings.Contains(view, "long form") {
		t.Fatal("form title missing")
	}
	if !strings.Contains(view, "Submit") || !strings.Contains(view, "Cancel") {
		t.Error("Submit/Cancel row not visible in the scrolled form")
	}
	// With the cursor at the top, the tail must be flagged as hidden.
	if !strings.Contains(view, "more below") {
		t.Error("scroll indicator 'more below' missing at 80×24")
	}
	// Scrolling to the submit row flips the indicator.
	for range 20 {
		m.Update(tea.KeyMsg{Type: tea.KeyTab})
	}
	view = m.View()
	if !strings.Contains(view, "more above") {
		t.Error("scroll indicator 'more above' missing after scrolling down")
	}
	// Every rendered frame stays within the terminal height.
	if lines := strings.Count(view, "\n") + 1; lines > 24 {
		t.Errorf("form frame is %d lines at height 24", lines)
	}
}

func labelN(i int) string {
	return "field-" + strings.Repeat("x", i%5) + "-" + itoaSmall(i)
}

func itoaSmall(i int) string {
	if i == 0 {
		return "0"
	}
	digits := ""
	for i > 0 {
		digits = string(rune('0'+i%10)) + digits
		i /= 10
	}
	return digits
}

func TestQuitGate(t *testing.T) {
	// Without active runtime, q quits immediately.
	m := newTestModel(t, TabDashboard)
	_, cmd := m.requestQuit()
	if !m.quitting {
		t.Error("quitting not set without active runtime")
	}
	if cmd == nil {
		t.Error("no tea.Quit command without active runtime")
	}

	// With an active in-process run handle, q opens the quit modal instead
	// (confirming 's' stops all and quits).
	m2 := newTestModel(t, TabDashboard)
	fh := newNeverExitHandle()
	m2.rt.mu.Lock()
	m2.rt.runs[fh.ID()] = &runHandle{info: InstanceInfo{InstanceID: fh.ID()}, handle: fh, cancel: func() {}}
	m2.rt.mu.Unlock()
	m2.requestQuit()
	if m2.quitting {
		t.Error("quit gate skipped the quit modal with active runtime")
	}
	if _, ok := m2.modal.(*quitModal); !ok {
		t.Errorf("modal = %T, want *quitModal", m2.modal)
	}
	// Confirming Stop all & quit quits with Detached() == false.
	if qm, ok := m2.modal.(*quitModal); ok {
		if cmd := qm.onStopAll(m2); cmd == nil || !m2.quitting || m2.Detached() {
			t.Error("onStopAll did not set quitting / Detached=false / return tea.Quit")
		}
	}
}

func TestVerificationActivity(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	manager, err := m.svc.ModelManager()
	if err != nil {
		t.Fatal(err)
	}
	manager.OnVerification("cache missing", 32<<20)
	manager.OnCacheWarning("cache write failed")
	m.drainActivity()
	if len(m.activity) < 2 || m.activity[0] != "warning: imported model verification: cache write failed" ||
		!strings.HasPrefix(m.activity[1], "verifying imported file (") || !strings.Contains(m.activity[1], "cache missing") {
		t.Fatalf("expected one warning followed by ordinary progress, got %v", m.activity)
	}
	n := len(m.activity)
	m.drainActivity()
	if len(m.activity) != n {
		t.Fatal("drained messages appeared twice")
	}
}

func TestServiceWarningsAppearBeforeJobCompletion(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	m.svc.warn("catalog alpha: verification failed")
	m.svc.warn("catalog beta: verification failed")
	m.Update(jobResult{Label: "catalog cache", Err: errors.New("failed verification")})
	if len(m.activity) != 3 || !strings.HasPrefix(m.activity[0], "job catalog cache failed") ||
		!strings.Contains(m.activity[1], "catalog beta") || !strings.Contains(m.activity[2], "catalog alpha") {
		t.Fatalf("expected a newest-first summary and its diagnostics without waiting for a tick: %v", m.activity)
	}
	m.Update(tickMsg{})
	if len(m.activity) != 3 {
		t.Fatalf("tick repeated warnings: %v", m.activity)
	}
}

func TestServiceActivityBurst(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 60 {
				m.svc.recordActivity("verifying imported file")
			}
		})
	}
	wg.Wait()
	m.svc.warn("warning: cache write failed")
	m.drainActivity()
	if len(m.activity) != activityLimit || !strings.Contains(m.activity[0], "42 earlier") || m.activity[1] != "warning: cache write failed" {
		t.Fatalf("burst hid the latest failure or omitted the overflow count: %d events, %v", len(m.activity), m.activity[:min(len(m.activity), 2)])
	}
	m.svc.warn("update last-used: %s", "failed")
	m.drainActivity()
	if m.activity[0] != "warning: update last-used: failed" {
		t.Fatalf("overflow notice repeated or lost the next warning: %v", m.activity[0])
	}
}

// ---------------------------------------------------------------------------
// Secret redaction.
// ---------------------------------------------------------------------------

func TestSecretsNeverRendered(t *testing.T) {
	const hfToken = "hf-tok-SECRET-a1b2c3d4e5f6"
	const routerKey = "LLMGR-KEY-SECRET-9z8y7x6w"
	t.Setenv("HF_TOKEN", hfToken)
	t.Setenv("LLMGR_ROUTER_API_KEY", routerKey)
	t.Setenv("LLMMGR_API_KEY", routerKey)

	svc, err := NewService(ServiceConfig{Paths: config.PathsFromRoot(t.TempDir())})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}

	// The service resolves both secrets but only ever redacts them.
	secrets := svc.Secrets()
	if secrets.HFToken != hfToken || secrets.RouterAPIKey != routerKey {
		t.Fatal("secrets did not resolve from the environment")
	}
	redacted := svc.RedactedSecrets()
	for k, v := range redacted {
		if strings.Contains(v, hfToken) || strings.Contains(v, routerKey) {
			t.Errorf("RedactedSecrets[%s] = %q leaks a secret value", k, v)
		}
		if v != "<set>" {
			t.Errorf("RedactedSecrets[%s] = %q, want <set>", k, v)
		}
	}
	if strings.Contains(secrets.String(), hfToken) || strings.Contains(secrets.String(), routerKey) {
		t.Error("Secrets.String() leaks a secret value")
	}

	rt := NewRuntimeManager(svc)
	// Start a server with the ambient key and render every tab: no frame
	// may contain the key.
	zero := 0
	if err := rt.StartServer(context.Background(), ServerStartOpts{Host: "127.0.0.1", Port: &zero}); err != nil {
		t.Fatalf("StartServer: %v", err)
	}
	defer func() { _ = rt.StopServer(context.Background()) }()

	m := New(svc, rt, TabDashboard)
	updated, _ := m.Update(tea.WindowSizeMsg{Width: 120, Height: 40})
	m = updated.(*Model)
	m.server = rt.ServerStatus()

	for tab := TabDashboard; tab <= TabConfig; tab++ {
		m.tab = tab
		view := m.View()
		if strings.Contains(view, hfToken) {
			t.Errorf("tab %d renders the HF token", tab)
		}
		if strings.Contains(view, routerKey) {
			t.Errorf("tab %d renders the router API key", tab)
		}
	}

	// The running server's key is present (AuthEnabled) but never
	// rendered by ServerStatus.
	st := rt.ServerStatus()
	if !st.AuthEnabled {
		t.Error("AuthEnabled false with an ambient key")
	}
}

func TestServeFormPasswordFieldMasked(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	cmd := m.openServeForm()
	_ = cmd
	f, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}
	var keyField *formField
	for i := range f.fields {
		if f.fields[i].Label == "api-key" {
			keyField = &f.fields[i]
			break
		}
	}
	if keyField == nil {
		t.Fatal("serve form has no api-key field")
	}
	if keyField.input.EchoMode != textinput.EchoPassword {
		t.Error("api-key field is not a password field")
	}
	// Navigate to the api-key field (host → port → api-key) and type a
	// secret: it must stay out of the rendered frame.
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	if m.modal == nil {
		t.Fatal("modal closed while navigating")
	}
	for _, r := range "super-secret-key" {
		m.Update(key(r))
	}
	if !strings.Contains(keyField.text(), "super-secret-key") {
		t.Error("typed value not stored in the api-key field")
	}
	if view := m.View(); strings.Contains(view, "super-secret-key") {
		t.Error("typed API key leaked into the serve form frame")
	}
	if !strings.Contains(m.View(), "•") {
		t.Error("password mask not rendered in the serve form frame")
	}
}

// ---------------------------------------------------------------------------
// Fix 2: strict single-line table width clamping + compact tab strip.
// ---------------------------------------------------------------------------

func TestRenderTableClampsWidthSingleLine(t *testing.T) {
	headers := []string{"model", "digest", "format", "size", "members", "aliases / catalog", "last used"}
	longName := strings.Repeat("x", 80)
	rows := [][]string{
		{
			longName,
			strings.Repeat("ab", 6),
			"gguf",
			"20.5 GiB",
			"3",
			badge("ok", "catalog") + " " + longName + "-atx-4.6bpw-ct256k-extra-long-suffix",
			"2026-12-19T10:00:00Z",
		},
		{
			longName + "-second",
			strings.Repeat("cd", 6),
			"gguf",
			"1.0 GiB",
			"1",
			badge("active", "model") + " my-alias " + badge("pinned", "global"),
			"2026-12-18T09:30:00Z",
		},
	}
	for _, maxWidth := range []int{80, 116} {
		out := renderTable(headers, rows, 1, 10, maxWidth)
		lines := strings.Split(strings.TrimRight(out, "\n"), "\n")
		// Header + 2 rows: NO row may wrap onto a second line.
		if len(lines) != 3 {
			t.Errorf("maxWidth %d: rendered %d lines, want 3 (header + 2 single-line rows)", maxWidth, len(lines))
		}
		for i, line := range lines {
			if w := lipglossWidth(line); w > maxWidth {
				t.Errorf("maxWidth %d: line %d is %d columns wide (want <= %d): %q", maxWidth, i, w, maxWidth, line)
			}
		}
	}

	// The scroll footer also stays within the budget.
	many := make([][]string, 0, 29)
	for range 29 {
		many = append(many, []string{longName, badge("ok", "catalog")})
	}
	out := renderTable([]string{"model", "source"}, many, 28, 10, 80)
	lines := strings.Split(strings.TrimRight(out, "\n"), "\n")
	// Header + 10 rows + "19-29 of 29" scroll indicator.
	if len(lines) != 12 {
		t.Errorf("scroll render = %d lines, want 12 (header + 10 rows + indicator)", len(lines))
	}
	for i, line := range lines {
		if w := lipglossWidth(line); w > 80 {
			t.Errorf("scroll line %d is %d columns wide (want <= 80)", i, w)
		}
	}
}

func TestViewTabsFitsNarrowWidth(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	for _, width := range []int{100, 120} {
		m.width = width
		strip := m.viewTabs()
		if strings.Contains(strip, "\n") {
			t.Errorf("width %d: tab strip rendered multiple lines", width)
		}
		if w := lipglossWidth(strip); w > width {
			t.Errorf("width %d: tab strip is %d columns wide", width, w)
		}
		// Every tab — Config included — must stay visible (not clipped).
		if !strings.Contains(strip, "Config") {
			t.Errorf("width %d: tab strip clips [9] Config: %q", width, strip)
		}
		for _, name := range []string{"Dash", "Models", "Hub", "Engines", "Catalog", "Aliases", "Logs", "Bench"} {
			if !strings.Contains(strip, name) {
				t.Errorf("width %d: tab strip missing %q", width, name)
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Fix 1 + Fix 3: unified alias sources and the Models ↔ catalog link.
// ---------------------------------------------------------------------------

func TestUnifiedAliasesAndModelsCatalogLink(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	svc, err := NewService(ServiceConfig{Paths: paths})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	ctx := context.Background()

	// Seed ONE local model set with an alias. NO aliases.toml exists.
	members := []store.FileMember{{Role: "primary", RelativePath: "model.gguf", Size: 1234, SHA256: strings.Repeat("ab", 32)}}
	digest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("ComputeSetDigest: %v", err)
	}
	set := store.ModelSet{
		SetDigest: digest,
		Source:    "local:qwen4",
		Org:       "jakeatx",
		Repo:      "qwen4-35b-a3b-atx-24gb",
		Quant:     "4.6bpw",
		Format:    "gguf",
		Origin:    store.OriginImportSymlink,
		Members:   members,
		Aliases:   []string{"jakeatx-qwen4-alias"},
	}
	if err := svc.Stores().ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		d.Sets[digest] = set
		return nil
	}); err != nil {
		t.Fatalf("seed inventory: %v", err)
	}

	// Seed the catalog entry pointing at that set (sha256: ref form).
	entry := store.DownloadableModel{
		ID:            "qwen4-atx-4.6bpw-ct256k",
		HFRef:         store.RefPrefixSetDigest + digest,
		Quant:         "4.6bpw",
		EnginePolicy:  "llamAmpere",
		RouterExposed: true,
		RuntimeOptions: map[string]any{
			profiles.KeyContextSize: 256000,
			profiles.KeyExtraArgs:   []string{"--ple", "/tmp/ple.gguf"},
		},
	}
	if err := svc.UpsertCatalogEntry(ctx, entry); err != nil {
		t.Fatalf("seed catalog: %v", err)
	}

	m := New(svc, NewRuntimeManager(svc), TabAliasesProfiles)
	updated, _ := m.Update(tea.WindowSizeMsg{Width: 120, Height: 32})
	m = updated.(*Model)
	m.refreshAliasesProfiles()

	// Tab 6 shows BOTH the model alias AND the catalog entry (no
	// aliases.toml anywhere).
	var sawModel, sawCatalog bool
	for _, row := range m.aliasesProfiles.unified {
		switch row.Name {
		case "jakeatx-qwen4-alias":
			sawModel = row.Source == aliasSourceModel && row.HasSet && row.Target == ModelDisplayID(set)
		case "qwen4-atx-4.6bpw-ct256k":
			sawCatalog = row.Source == aliasSourceCatalog && row.HasModel &&
				row.Details != "" && strings.Contains(row.Details, "ctx=256000")
		}
	}
	if !sawModel {
		t.Error("unified alias table misses the model-set alias row")
	}
	if !sawCatalog {
		t.Error("unified alias table misses the catalog entry row (with ctx detail)")
	}

	// "/" filter "ct256" (wired through submitFilter) matches the catalog
	// entry only.
	m.Update(key('/'))
	if m.inputMode == "" {
		t.Fatal("'/' did not open the inline filter on Tab 6")
	}
	for _, r := range "ct256" {
		m.Update(key(r))
	}
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(*Model)
	filtered := m.aliasesProfiles.filteredUnified()
	if len(filtered) != 1 || filtered[0].Name != "qwen4-atx-4.6bpw-ct256k" {
		t.Errorf("filter ct256 = %+v, want exactly the ct256k catalog entry", filtered)
	}

	// Clear the filter and cycle the source filter: all → catalog →
	// model → global → all.
	m.aliasesProfiles.filter = ""
	wantCycle := []string{"catalog", "model", "global", "all"}
	for _, want := range wantCycle {
		m.Update(key('f'))
		if m.aliasesProfiles.sourceFilter != want {
			t.Errorf("source filter = %q, want %q", m.aliasesProfiles.sourceFilter, want)
		}
	}
	// The catalog filter shows only catalog rows.
	m.Update(key('f')) // → catalog
	for _, row := range m.aliasesProfiles.filteredUnified() {
		if row.Source != aliasSourceCatalog {
			t.Errorf("source=catalog filter kept a %q row", row.Source)
		}
	}
	m.aliasesProfiles.sourceFilter = "all"
	m.aliasesProfiles.cursor = 0

	// Tab 2 (Models) links the catalog ID to the set and filters by it.
	m.tab = TabModels
	msg := m.refreshModels()()
	m.Update(msg)
	got := m.models.catalogIDs[digest]
	if len(got) != 1 || got[0] != "qwen4-atx-4.6bpw-ct256k" {
		t.Errorf("catalogIDs[%s] = %v, want [qwen4-atx-4.6bpw-ct256k]", ShortDigest(digest), got)
	}
	m.models.filter = "ct256"
	msg = m.refreshModels()()
	m.Update(msg)
	if len(m.models.sets) != 1 || m.models.sets[0].SetDigest != digest {
		t.Errorf("Models /ct256 filter = %+v, want the linked set", m.models.sets)
	}
	// The Models view shows the linked catalog ID in the combined
	// "aliases / catalog" column (wide enough that nothing is clipped).
	updated, _ = m.Update(tea.WindowSizeMsg{Width: 200, Height: 40})
	m = updated.(*Model)
	if view := m.viewModels(); !strings.Contains(view, "qwen4-atx-4.6bpw-ct256k") {
		t.Error("Models view does not show the linked catalog ID")
	}
	// The inspect report lists the catalog IDs.
	report := formatInspectReport(modelstore.InspectReport{Set: set}, got)
	if !strings.Contains(report, "catalog ids: qwen4-atx-4.6bpw-ct256k") {
		t.Error("inspect report misses the 'catalog ids' line")
	}

	// openRunFormFromCatalog pre-fills every persisted field.
	m.models.filter = ""
	m.openRunFormFromCatalog(entry)
	f, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}
	values := map[string]string{}
	for i := range f.fields {
		if f.fields[i].Kind == fieldText {
			values[f.fields[i].Label] = f.fields[i].text()
		}
	}
	if values["model ref"] != CatalogModelRef(entry) {
		t.Errorf("model ref = %q, want %q", values["model ref"], CatalogModelRef(entry))
	}
	if values["alias"] != "qwen4-atx-4.6bpw-ct256k" {
		t.Errorf("alias = %q", values["alias"])
	}
	if values["engine family"] != "llamAmpere" {
		t.Errorf("engine family = %q, want llamAmpere", values["engine family"])
	}
	if values["ctx"] != "256000" {
		t.Errorf("ctx = %q, want 256000", values["ctx"])
	}
	if values["extra-arg"] != "--ple /tmp/ple.gguf" {
		t.Errorf("extra-arg = %q, want --ple /tmp/ple.gguf", values["extra-arg"])
	}
}

func TestJobProgressRow(t *testing.T) {
	for i, name := range tabNames {
		t.Run(name, func(t *testing.T) {
			m := newTestModel(t, Tab(i))
			m.width, m.height = 48, 16
			idle := m.View()
			idleBudget := m.bodyBudget()
			id, finish := m.jobs.start("pull "+strings.Repeat("模型", 40), func(context.Context, jobEmitter) (any, error) {
				return nil, nil
			})
			m.jobs.jobs[id].Percent = 42
			lines := strings.Split(m.View(), "\n")
			if len(lines) != m.height || m.bodyBudget() != idleBudget-1 {
				t.Fatalf("active frame has %d rows and body budget %d", len(lines), m.bodyBudget())
			}
			row := lines[m.height-2]
			if lipglossWidth(row) > m.width || !strings.Contains(row, "42%") || !strings.Contains(row, "█") || !strings.Contains(row, "pull") {
				t.Fatalf("progress row = %q", row)
			}
			if lines[m.height-1] != m.viewFooter() || strings.Contains(lines[0], "42%") {
				t.Fatalf("unexpected header or footer placement:\n%s", m.View())
			}
			finish()
			if m.View() != idle {
				t.Fatal("idle layout did not return after completion")
			}
		})
	}
}

func TestJobProgressDuringFilterAndModal(t *testing.T) {
	m := newTestModel(t, TabModels)
	m.width, m.height = 80, 24
	m.jobs.start("engine update", func(context.Context, jobEmitter) (any, error) { return nil, nil })
	defer m.jobs.CancelAll()
	m.inputMode = "filter"
	lines := strings.Split(m.View(), "\n")
	if !strings.Contains(lines[m.height-2], "engine update") || !strings.Contains(lines[m.height-1], "filter") {
		t.Fatal("filter hid job progress")
	}
	m.inputMode = ""
	_, spans := m.layoutFooter()
	m = updateMouse(t, m, mousePress(spans[0].startX, m.height-1))
	lines = strings.Split(m.View(), "\n")
	if m.modal == nil || len(lines) != m.height || !strings.Contains(lines[m.height-1], "engine update") {
		t.Fatal("expected progress below help modal")
	}
}

func TestProgressRotation(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.width = 40
	start := func(label string) tea.Cmd {
		id, finish := m.jobs.start(label, func(context.Context, jobEmitter) (any, error) { return nil, nil })
		m.jobs.jobs[id].Percent = 75
		return finish
	}
	now := time.Unix(100, 0)
	check := func(seconds int, count, label string) {
		t.Helper()
		row := m.viewProgress(now.Add(time.Duration(seconds) * time.Second))
		plain := ansiSGR.ReplaceAllString(row, "")
		if lipglossWidth(row) > m.width || !strings.HasPrefix(plain, count) || !strings.Contains(plain, label) ||
			!strings.Contains(plain, "75%") || !strings.Contains(plain, "█") {
			t.Fatalf("at %ds expected %q and %q in %q", seconds, count, label, plain)
		}
	}
	first := start("pull first")
	check(0, "█", "pull first")
	second := start("pull second")
	third := start("install engine")
	check(1, "[1/3]", "install engine")
	check(3, "[1/3]", "install engine")
	check(4, "[2/3]", "pull second")
	check(7, "[3/3]", "pull first")
	check(10, "[1/3]", "install engine")
	fourth := start("pull fourth")
	check(11, "[2/4]", "install engine")
	third()
	check(12, "[2/3]", "pull second")
	m.width = 10
	check(13, "█", "")
	m.width = 40
	second()
	check(14, "[2/2]", "pull first")
	first()
	check(15, "█", "pull fourth")
	fourth()
	if row := m.viewProgress(now.Add(16 * time.Second)); row != "" {
		t.Fatalf("idle row = %q", row)
	}
}

type recoveringBadgeRunner struct{ calls int }

func (r *recoveringBadgeRunner) Run(_ context.Context, name string, _ ...string) ([]byte, []byte, error) {
	if name != "vulkaninfo" {
		return nil, nil, os.ErrNotExist
	}
	r.calls++
	if r.calls == 1 {
		return nil, nil, context.DeadlineExceeded
	}
	return []byte("Devices:\nGPU0:\n    deviceName = Recovered GPU\n    deviceType = DISCRETE_GPU\n"), nil, nil
}

func TestHardwareBadgeShowsFirstProbeError(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	m.svc.prober = hwdetect.NewProber()
	m.width = 180
	m.Update(hardwareMsg{err: errors.New("probe interrupted")})
	if !strings.Contains(m.viewHeader(), "hw: probe interrupted") {
		t.Fatal(m.viewHeader())
	}
	m.Update(hardwareMsg{snap: hwdetect.Snapshot{}})
	if strings.Contains(m.viewHeader(), "probe interrupted") {
		t.Fatal("successful scan retained a startup error")
	}
}

func TestHardwareBadgeRecoversWithoutResolvableCatalog(t *testing.T) {
	for _, mode := range []string{"empty", "missing model", "F5"} {
		t.Run(mode, func(t *testing.T) {
			m := newTestModel(t, TabCatalog)
			if mode != "F5" {
				zero := 0
				if err := m.rt.StartServer(t.Context(), ServerStartOpts{Host: "127.0.0.1", Port: &zero}); err != nil {
					t.Fatal(err)
				}
				defer func() { _ = m.rt.StopServer(t.Context()) }()
				m.refreshServerStatus()
			}
			if mode == "missing model" {
				if err := m.svc.UpsertCatalogEntry(t.Context(), store.DownloadableModel{
					ID: "missing", HFRef: "hf:org/missing", EnginePolicy: "auto", RouterExposed: true,
				}); err != nil {
					t.Fatal(err)
				}
			}
			runner := &recoveringBadgeRunner{}
			m.svc.prober = &hwdetect.Prober{ReadFile: os.ReadFile, Runner: runner}
			m.Update(m.loadHardware()())
			if mode == "F5" {
				drainTUICmds(t, m, m.recheckTab())
			} else {
				drainTUICmds(t, m, m.reloadCatalog(true))
			}
			if m.statusIsErr || !m.catalog.loaded || runner.calls != 2 || acceleratorLabel(m.hw) != "Recovered GPU" {
				t.Fatalf("reload %q, loaded %t, calls %d, badge %q", m.statusMsg, m.catalog.loaded, runner.calls, acceleratorLabel(m.hw))
			}
		})
	}
}

func TestHardwareBadgeFollowsLatestCompletedScan(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	runner := &recoveringBadgeRunner{}
	m.svc.prober = &hwdetect.Prober{ReadFile: os.ReadFile, Runner: runner}
	first := m.loadHardware()()
	m.Update(first)
	if !m.hwLoaded || acceleratorLabel(m.hw) != "" {
		t.Fatalf("startup: %+v", m.hw.Vulkan)
	}
	drainTUICmds(t, m, m.startJob("catalog", func(ctx context.Context, _ jobEmitter) (any, error) {
		return m.svc.prober.DetectFresh(ctx)
	}, nil))
	for _, phase := range []string{"catalog refresh", "late startup message"} {
		if got := acceleratorLabel(m.hw); got != "Recovered GPU" || runner.calls != 2 {
			t.Errorf("%s: badge %q, calls %d", phase, got, runner.calls)
		}
		m.Update(first)
	}
}

func TestHardwareBadgeAccelerators(t *testing.T) {
	vulkan := func(devices ...hwdetect.VulkanDevice) hwdetect.Snapshot {
		return hwdetect.Snapshot{Vulkan: hwdetect.VulkanInfo{Available: true, Devices: devices}}
	}
	for _, tc := range []struct {
		name string
		snap hwdetect.Snapshot
		want string
	}{
		{"integrated", vulkan(hwdetect.VulkanDevice{Name: "Intel Arc", DeviceType: "INTEGRATED_GPU"}), "Intel Arc"},
		{"physical", vulkan(
			hwdetect.VulkanDevice{Name: "llvmpipe", DeviceType: "PHYSICAL_DEVICE_TYPE_CPU"},
			hwdetect.VulkanDevice{Name: "Intel(R) Arc(tm) B390 (PTL)", DeviceType: "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU"},
		), "Intel(R) Arc(tm) B390"},
		{"software", vulkan(hwdetect.VulkanDevice{Name: "llvmpipe", DeviceType: "CPU"}), "CPU"},
		{"discrete", vulkan(hwdetect.VulkanDevice{Name: "Radeon", DeviceType: "DISCRETE_GPU"}), "Radeon"},
		{"hybrid", vulkan(
			hwdetect.VulkanDevice{Name: "Integrated", DeviceType: "INTEGRATED_GPU"},
			hwdetect.VulkanDevice{Name: "Discrete", DeviceType: "VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"},
		), "Discrete"},
		{"virtual first", vulkan(
			hwdetect.VulkanDevice{Name: "Virtual", DeviceType: "VIRTUAL_GPU"},
			hwdetect.VulkanDevice{Name: "Integrated", DeviceType: "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU"},
		), "Integrated"},
		{"metal", hwdetect.Snapshot{Metal: hwdetect.MetalInfo{Available: true, DeviceName: "Apple M4"}}, "Apple M4"},
		{"rocm", hwdetect.Snapshot{ROCM: hwdetect.ROCmInfo{Available: true, GPUs: []hwdetect.ROCmGPU{{MarketingName: "Radeon 890M"}}}}, "Radeon 890M"},
		{"sycl", hwdetect.Snapshot{SYCL: hwdetect.SYCLInfo{Available: true, Devices: []hwdetect.SYCLDevice{{Name: "Intel Arc"}}}}, "Intel Arc"},
		{"cuda", hwdetect.Snapshot{CUDA: hwdetect.CUDAInfo{GPUs: []hwdetect.CUDAGPU{{Name: "small", TotalVRAMBytes: 1 << 30}, {Name: "large", TotalVRAMBytes: 4 << 30}}}}, "large 4.0GiB VRAM"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.snap.Memory.TotalBytes = 64 << 30
			got := hardwareBadge(tc.snap)
			if !strings.Contains(got, tc.want) || !strings.Contains(got, "64.0GiB RAM") || (tc.name != "cuda" && strings.Contains(got, "VRAM")) {
				t.Errorf("badge %q, want %q and system RAM", got, tc.want)
			}
		})
	}
}

func TestSupersededReplaceableJobIgnoresLateError(t *testing.T) {
	m := newTestModel(t, TabEngines)
	var slot int
	cmd1 := m.startReplaceableJob(&slot, "engines", func(context.Context, jobEmitter) (any, error) {
		return nil, errors.New("stale failure")
	}, func(any, error) tea.Cmd {
		m.setStatusErr("stale handler ran")
		return nil
	})
	firstID := slot
	cmd2 := m.startReplaceableJob(&slot, "engines", func(context.Context, jobEmitter) (any, error) {
		return "ok", nil
	}, func(any, error) tea.Cmd {
		m.setStatus("latest succeeded")
		return nil
	})

	// Run the newer job first, then deliver the stale job's late failure.
	m.Update(cmd2())
	if m.statusMsg != "latest succeeded" || m.statusIsErr {
		t.Fatalf("after latest job: status=(%q, err=%t), want latest succeeded", m.statusMsg, m.statusIsErr)
	}
	m.Update(cmd1())
	if m.statusMsg != "latest succeeded" || m.statusIsErr {
		t.Errorf("stale job overwrote status: (%q, err=%t), want latest succeeded", m.statusMsg, m.statusIsErr)
	}
	if m.supersededJobs[firstID] {
		t.Errorf("superseded job ID %d was not cleaned up", firstID)
	}
}

func TestEventServerRefreshesServerBeforeInstances(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.rt.mu.Lock()
	m.rt.serverRunning = true
	m.rt.detachedServer = &DetachedSession{ID: "srv-1", Address: "0.0.0.0:8080", PID: 1234}
	m.rt.mu.Unlock()
	// m.server still reflects the previous stopped state before EventServer.
	if m.needsRouterIPs() {
		t.Fatal("precondition failed: m.server should start stopped")
	}

	_, cmd := m.Update(runtimeEventMsg{event: RuntimeEvent{Kind: EventServer, Message: "server started"}})
	if !m.server.Running || !m.needsRouterIPs() {
		t.Fatalf("EventServer did not refresh m.server before evaluating needsRouterIPs: %+v", m.server)
	}
	m.rt.emit(EventServer, "unblock", "")
	batch, ok := cmd().(tea.BatchMsg)
	if !ok {
		t.Fatalf("expected tea.BatchMsg from EventServer, got %T", cmd())
	}
	foundCheckedIPs := false
	for _, sub := range batch {
		if sub == nil {
			continue
		}
		if msg, ok := sub().(instancesMsg); ok && msg.checkedIPs {
			foundCheckedIPs = true
		}
	}
	if !foundCheckedIPs {
		t.Error("refreshInstances did not observe updated wildcard server state (checkedIPs=false)")
	}
}
