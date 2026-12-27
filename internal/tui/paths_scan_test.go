package tui

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/modelstore"
)

// Storage-path & scan-import TUI tests: the config.toml [paths] overrides
// flow through the Service (NewService / SaveConfig / ReloadConfig), the
// Config-tab paths form saves + clears them live, the import/scan forms
// expand a leading "~", the bulk-scan preview scrolls with many candidates
// (and shows a plain viewer for zero candidates), and the Models-tab
// acquisition buttons ([p Pull] [i Import] [I Scan]) fit an 80-column bar.

// ---------------------------------------------------------------------------
// Service-level path overrides.
// ---------------------------------------------------------------------------

func TestNewServiceAppliesTildePathOverride(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	base := config.PathsFromRoot(t.TempDir())
	cfg := config.DefaultConfig()
	cfg.Paths = config.PathsConfig{ModelsDir: "~/big-models"}

	svc, err := NewService(ServiceConfig{Paths: base, Config: cfg})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	if want := filepath.Join(home, "big-models"); svc.Paths().ModelsDir() != want {
		t.Errorf("Paths().ModelsDir() = %q, want %q", svc.Paths().ModelsDir(), want)
	}
	// The XDG base layout is kept separately for clean clearing.
	if svc.BasePaths() != base {
		t.Errorf("BasePaths() = %+v, want the XDG base %+v", svc.BasePaths(), base)
	}
}

func TestServiceSaveConfigUpdatesAndClearsPaths(t *testing.T) {
	base := config.PathsFromRoot(t.TempDir())
	svc, err := NewService(ServiceConfig{Paths: base})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}

	// Setting an override takes effect immediately and persists.
	modelsDir := filepath.Join(t.TempDir(), "big-models")
	cfg := svc.GetConfig()
	cfg.Paths.ModelsDir = modelsDir
	if err := svc.SaveConfig(&cfg); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}
	if got := svc.Paths().ModelsDir(); got != modelsDir {
		t.Errorf("Paths().ModelsDir() = %q, want %q", got, modelsDir)
	}
	data, err := os.ReadFile(base.ConfigFile())
	if err != nil {
		t.Fatalf("read config.toml: %v", err)
	}
	if !strings.Contains(string(data), "models_dir") {
		t.Errorf("config.toml missing models_dir:\n%s", data)
	}

	// ReloadConfig picks the override up from disk (external edit flow).
	if err := svc.ReloadConfig(); err != nil {
		t.Fatalf("ReloadConfig: %v", err)
	}
	if got := svc.Paths().ModelsDir(); got != modelsDir {
		t.Errorf("after reload ModelsDir() = %q, want %q", got, modelsDir)
	}

	// Clearing the override reverts EXACTLY to the XDG base layout.
	cfg = svc.GetConfig()
	cfg.Paths = config.PathsConfig{}
	if err := svc.SaveConfig(&cfg); err != nil {
		t.Fatalf("SaveConfig (clear): %v", err)
	}
	if svc.Paths() != base {
		t.Errorf("cleared layout = %+v, want the XDG base %+v", svc.Paths(), base)
	}
}

// ---------------------------------------------------------------------------
// Config-tab paths form.
// ---------------------------------------------------------------------------

func TestConfigTabPathsFormSavesAndClearsOverrides(t *testing.T) {
	m := newTestModel(t, TabConfig)
	base := m.svc.BasePaths()
	modelsDir := t.TempDir()
	// Keep the entire path and override marker on one line even with a long TMPDIR.
	m.width = max(m.width, len(modelsDir)+64)

	// "p" opens the paths form pre-filled with the current overrides.
	m.Update(key('p'))
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("'p' opened %T, want *formModal", m.modal)
	}
	if fm.fields[0].Label != "models_dir" {
		t.Fatalf("first field = %q, want models_dir", fm.fields[0].Label)
	}

	// Fill models_dir and submit: the effective paths update live.
	fm.fields[0].input.SetValue(modelsDir)
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal != nil {
		t.Fatal("submit did not close the paths form")
	}
	if got := m.svc.Paths().ModelsDir(); got != modelsDir {
		t.Errorf("Paths().ModelsDir() = %q, want %q", got, modelsDir)
	}
	// The Config view marks the override and the XDG defaults.
	plain := ansiSGR.ReplaceAllString(m.View(), "")
	if !strings.Contains(plain, "(config override)") {
		t.Error("config view missing the (config override) marker")
	}
	if !strings.Contains(plain, modelsDir) {
		t.Error("config view does not show the overridden models dir")
	}

	// Reopen, clear the field, submit: the XDG default is restored.
	m.Update(key('p'))
	fm, ok = m.modal.(*formModal)
	if !ok {
		t.Fatalf("reopen opened %T, want *formModal", m.modal)
	}
	if fm.fields[0].text() != modelsDir {
		t.Errorf("form pre-fill = %q, want the current override %q", fm.fields[0].text(), modelsDir)
	}
	fm.fields[0].input.SetValue("")
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal != nil {
		t.Fatal("clear submit did not close the paths form")
	}
	if got := m.svc.Paths().ModelsDir(); got != base.ModelsDir() {
		t.Errorf("after clear ModelsDir() = %q, want the XDG default %q", got, base.ModelsDir())
	}
	plain = ansiSGR.ReplaceAllString(m.View(), "")
	if strings.Contains(plain, "(config override)") {
		t.Error("(config override) marker survived the clear")
	}
}

func TestConfigTabPathsFormRejectsRelativePath(t *testing.T) {
	m := newTestModel(t, TabConfig)
	m.Update(key('p'))
	fm := m.modal.(*formModal)
	fm.fields[0].input.SetValue("relative/models")
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal == nil {
		t.Fatal("relative path was accepted by the paths form")
	}
	if fm.fields[0].Error == "" {
		t.Error("no inline validation error for the relative path")
	}
}

// ---------------------------------------------------------------------------
// Scan-import: "~" expansion, scrollable preview, 0-candidate viewer.
// ---------------------------------------------------------------------------

func TestScanImportFormExpandsTilde(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	scanDir := filepath.Join(home, "scan-dir")
	if err := os.MkdirAll(scanDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fixture, err := os.ReadFile(filepath.Join("..", "..", "testdata", "models", "stories260K-f32.gguf"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	if err := os.WriteFile(filepath.Join(scanDir, "stories.gguf"), fixture, 0o644); err != nil {
		t.Fatal(err)
	}

	m := newTestModel(t, TabModels)
	m.openScanImportForm()
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("scan form = %T, want *formModal", m.modal)
	}
	// Type the home-relative directory and submit.
	fm.fields[0].input.SetValue("~/scan-dir")
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if cmd == nil {
		t.Fatal("scan submit returned no job command")
	}
	// Run the job synchronously: the jobResult opens the scan preview.
	updated, _ := m.Update(cmd())
	m = updated.(*Model)

	c, ok := m.modal.(*confirmModal)
	if !ok {
		t.Fatalf("after scan the modal is %T, want *confirmModal", m.modal)
	}
	// The preview title carries the EXPANDED directory.
	if !strings.Contains(c.title, scanDir) {
		t.Errorf("preview title = %q, want it to contain %q", c.title, scanDir)
	}
	if !strings.Contains(c.body, "stories") {
		t.Error("preview body does not list the discovered candidate")
	}
}

func TestScanPreviewScrollsWithManyCandidates(t *testing.T) {
	m := newTestModel(t, TabModels)
	m.width, m.height = 80, 24

	var scan modelstore.ScanResult
	for i := range 60 {
		scan.Candidates = append(scan.Candidates, modelstore.ScannedCandidate{
			PrimaryPath: fmt.Sprintf("/some/very/long/path/with/dirs/model-number-%02d.gguf", i),
			ShardPaths:  []string{fmt.Sprintf("/some/very/long/path/with/dirs/model-number-%02d.gguf", i)},
			DisplayName: fmt.Sprintf("model-number-%02d", i),
			Alias:       fmt.Sprintf("model-number-%02d", i),
			Quant:       "Q4_K_M",
			TotalBytes:  int64(4_000_000_000 + i),
			Format:      "gguf",
		})
	}
	m.openScanPreview("/data/models", scan, false, false)
	c, ok := m.modal.(*confirmModal)
	if !ok {
		t.Fatalf("preview = %T, want *confirmModal", m.modal)
	}

	// The overflow body scrolls: a ▼ indicator shows while at the top ...
	plain := ansiSGR.ReplaceAllString(m.View(), "")
	if !strings.Contains(plain, "▼") {
		t.Error("preview at the top shows no ▼ below indicator")
	}
	// ... and the pinned Confirm/Cancel buttons stay rendered.
	if !strings.Contains(plain, "[ Confirm (y) ]") || !strings.Contains(plain, "[ Cancel (n) ]") {
		t.Error("preview lost the pinned Confirm/Cancel buttons")
	}

	// The wheel scrolls the body window.
	m = updateMouse(t, m, mouseWheel(tea.MouseButtonWheelDown))
	if c.offset <= 0 {
		t.Errorf("wheel down left offset at %d", c.offset)
	}
	plain = ansiSGR.ReplaceAllString(m.View(), "")
	if !strings.Contains(plain, "above") {
		t.Error("scrolled preview shows no ▲ above indicator")
	}

	// j scrolls down one more line, G pins to the bottom.
	m.Update(key('j'))
	afterJ := c.offset
	m.Update(key('G'))
	if c.offset <= afterJ {
		t.Errorf("G did not pin to the bottom (offset %d -> %d)", afterJ, c.offset)
	}

	// The buttons stay clickable at their pinned row: Cancel closes.
	content, buttonRow := c.confirmLayout(m.width, m.height)
	box := modalStyle.Render(content)
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	confirmW := lipglossWidth(buttonStyle.Render("[ Confirm (y) ]"))
	cancelCol := 2 + confirmW + 2 + 2
	m = updateMouse(t, m, mousePress(boxX+3+cancelCol, boxY+2+buttonRow))
	if m.modal != nil {
		t.Error("Cancel click did not close the scrolled preview")
	}
}

func TestScanPreviewZeroCandidatesOpensViewer(t *testing.T) {
	m := newTestModel(t, TabModels)
	m.openScanPreview("/empty/dir", modelstore.ScanResult{}, false, false)
	if _, ok := m.modal.(*viewerModal); !ok {
		t.Fatalf("0-candidate preview = %T, want *viewerModal", m.modal)
	}
	plain := ansiSGR.ReplaceAllString(m.View(), "")
	if !strings.Contains(plain, "no importable models") {
		t.Error("0-candidate viewer missing the title")
	}
	if !strings.Contains(plain, "[ Close ]") {
		t.Error("0-candidate viewer missing the [ Close ] button")
	}
	if strings.Contains(plain, "Import all 0") {
		t.Error("0-candidate preview still offers a pointless bulk import")
	}
	// Esc closes the viewer.
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if updated.(*Model).modal != nil {
		t.Error("Esc did not close the 0-candidate viewer")
	}
}

// ---------------------------------------------------------------------------
// Models-tab button bar: acquisition buttons fit 80 columns.
// ---------------------------------------------------------------------------

func TestModelsTabAcquisitionButtonsFitAt80Cols(t *testing.T) {
	m := newTestModel(t, TabModels)
	m.width = 80
	spans := layoutButtonBar(tabButtons(m), m.width, 0)

	seen := map[string]bool{}
	for _, s := range spans {
		seen[s.Key] = true
	}
	for _, k := range []string{"p", "i", "I"} {
		if !seen[k] {
			t.Errorf("80-column models bar dropped the [%s ...] button", k)
		}
	}
	// The acquisition buttons come FIRST (they must never be the ones
	// dropped on narrow terminals).
	if len(spans) < 3 || spans[0].Key != "p" || spans[1].Key != "i" || spans[2].Key != "I" {
		t.Errorf("first buttons = %v, want p, i, I", spans[:min(3, len(spans))])
	}

	// Clicking [I Scan] opens the scan-import form.
	var target buttonSpan
	for _, s := range spans {
		if s.Key == "I" {
			target = s
		}
	}
	m = updateMouse(t, m, mousePress((target.startX+target.endX)/2, 2))
	if _, ok := m.modal.(*formModal); !ok {
		t.Errorf("click [I Scan] opened %T, want *formModal", m.modal)
	}
}

func TestModelsDetectMissingAndRestoredFiles(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	path := seedSingleMMProj(t, m)
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	m.Init()
	defer m.jobs.CancelAll()
	checks := 0
	for _, j := range m.jobs.snapshot() {
		if j.Label == "models" {
			checks++
		}
	}
	if checks != 1 {
		t.Errorf("startup checks = %d, want one", checks)
	}
	m.Update(m.setTab(TabModels)())
	if !strings.Contains(m.viewModels(), "missing") {
		t.Errorf("missing projector not flagged in Models")
	}
	m.Update(key('r'))
	if m.modal != nil || !m.statusIsErr {
		t.Error("run offered for an incomplete model")
	}
	m.modal = nil
	if err := os.WriteFile(path, []byte("stub"), 0644); err != nil {
		t.Fatal(err)
	}
	m.setTab(TabDashboard)
	m.Update(m.setTab(TabModels)())
	if strings.Contains(m.viewModels(), "missing") {
		t.Fatal("restored file still marked missing")
	}
	m.Update(key('r'))
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatal("restored model cannot run")
	}
	ref := formTextField(t, fm, "model ref")
	got, err := m.rt.lookupRunModel(t.Context(), RunModelOpts{Ref: ref})
	if err != nil || got.SetDigest != m.models.sets[0].SetDigest {
		t.Fatalf("restored model reference %q failed to resolve: %v", ref, err)
	}
}

func TestTinyModelStorageChange(t *testing.T) {
	m := newTestModel(t, TabModels)
	ctx := t.Context()
	fixture, err := filepath.Abs("../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatal(err)
	}
	set, err := m.svc.ImportModel(ctx, fixture, ImportOpts{Copy: true, Aliases: []string{"tiny"}})
	if err != nil {
		t.Fatal(err)
	}
	cfg := m.svc.GetConfig()
	cfg.Paths.ModelsDir = t.TempDir()
	if err := m.svc.SaveConfig(&cfg); err != nil {
		t.Fatal(err)
	}
	m.Update(m.refreshModels()())
	if m.models.unavailable[set.SetDigest] != "missing" {
		t.Fatal("old directory still treated as available")
	}
	report, err := m.svc.InspectModel(ctx, "tiny")
	if err != nil {
		t.Fatal(err)
	}
	dest := report.Members[0].AbsPath
	if err := os.MkdirAll(filepath.Dir(dest), 0755); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(fixture)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dest, data, 0644); err != nil {
		t.Fatal(err)
	}
	m.Update(m.refreshModels()())
	m.Update(key('r'))
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("restored model unavailable: %s", m.statusMsg)
	}
	got, err := m.rt.lookupRunModel(ctx, RunModelOpts{Ref: formTextField(t, fm, "model ref")})
	if err != nil || got.SetDigest != set.SetDigest {
		t.Fatalf("restored tiny model lookup failed: %v", err)
	}
}

func TestBulkImportScanCountsMutuallyExclusive(t *testing.T) {
	m := newTestModel(t, TabModels)
	ctx := t.Context()
	scanDir := t.TempDir()
	fixture, err := os.ReadFile(filepath.Join("..", "..", "testdata", "models", "stories260K-f32.gguf"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	if err := os.WriteFile(filepath.Join(scanDir, "stories.gguf"), fixture, 0o644); err != nil {
		t.Fatal(err)
	}

	first, err := m.svc.BulkImportScan(ctx, scanDir, true, false, nil)
	if err != nil {
		t.Fatalf("first BulkImportScan: %v", err)
	}
	if first.Imported != 1 || first.AlreadyPresent != 0 || first.Failed != 0 {
		t.Fatalf("first counts = %+v, want Imported=1 AlreadyPresent=0 Failed=0", first)
	}

	second, err := m.svc.BulkImportScan(ctx, scanDir, true, false, nil)
	if err != nil {
		t.Fatalf("second BulkImportScan: %v", err)
	}
	if second.Imported != 0 || second.AlreadyPresent != 1 || second.Failed != 0 {
		t.Fatalf("second counts = %+v, want Imported=0 AlreadyPresent=1 Failed=0", second)
	}

	// Corrupt downloadableModels.json so catalog registration fails and ensure
	// the candidate is counted only as Failed.
	catPath := m.svc.effPaths().DownloadableModelsPath()
	if err := os.MkdirAll(filepath.Dir(catPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(catPath, []byte("{corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	third, err := m.svc.BulkImportScan(ctx, scanDir, true, true, nil)
	if err != nil {
		t.Fatalf("third BulkImportScan: %v", err)
	}
	if third.Imported != 0 || third.AlreadyPresent != 0 || third.Failed != 1 || len(third.Errors) != 1 {
		t.Fatalf("third counts = %+v, want Imported=0 AlreadyPresent=0 Failed=1 Errors=1", third)
	}
}
