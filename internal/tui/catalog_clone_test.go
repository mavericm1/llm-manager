package tui

// Clone-catalog-entry tests: the "c" key (and the [c Clone] action button)
// opens the catalog form prefilled with EVERY persisted field of the
// selected entry under a "Clone catalog entry — <source id>" title, with a
// non-colliding "<id>-copy" ID; submitting persists the copy and leaves the
// source entry byte-for-byte unchanged.

import (
	"context"
	"reflect"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// seedCloneSource writes one fully-populated catalog entry and loads the
// catalog tab rows through the real ListCatalog path.
func seedCloneSource(t *testing.T, m *Model) {
	t.Helper()
	entry := store.DownloadableModel{
		ID:            "src-model",
		HFRef:         "hf:org/repo",
		Quant:         "q4_k_m",
		Revision:      "abc123",
		Description:   "source entry",
		EnginePolicy:  "llamAmpere",
		Capabilities:  []string{"chat", "completions"},
		RouterExposed: true,
		RuntimeOptions: map[string]any{
			profiles.KeyContextSize: 256000,
			profiles.KeyExtraArgs:   []string{"--ple", "/tmp/ple.gguf"},
		},
	}
	if err := m.svc.UpsertCatalogEntry(context.Background(), entry); err != nil {
		t.Fatalf("seed catalog entry: %v", err)
	}
	msg := m.refreshCatalog()()
	m.Update(msg)
	if len(m.catalog.rows) != 1 {
		t.Fatalf("catalog rows = %d, want 1 after refresh", len(m.catalog.rows))
	}
}

// formTextField returns the text value of one labeled field.
func formTextField(t *testing.T, f *formModal, label string) string {
	t.Helper()
	for i := range f.fields {
		if f.fields[i].Label == label {
			return f.fields[i].text()
		}
	}
	t.Fatalf("clone form has no %q field", label)
	return ""
}

// formFieldBool returns the checked value of one labeled bool field.
func formFieldBool(t *testing.T, f *formModal, label string) bool {
	t.Helper()
	for i := range f.fields {
		if f.fields[i].Label == label {
			return f.fields[i].value
		}
	}
	t.Fatalf("clone form has no %q field", label)
	return false
}

// formFieldChoice returns the selected value of one labeled choice field.
func formFieldChoice(t *testing.T, f *formModal, label string) string {
	t.Helper()
	for i := range f.fields {
		if f.fields[i].Label == label {
			return f.fields[i].options[f.fields[i].idx]
		}
	}
	t.Fatalf("clone form has no %q field", label)
	return ""
}

func TestCatalogCloneOpensPrefilledForm(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)

	updated, _ := m.Update(key('c'))
	m = updated.(*Model)
	f, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal (clone form)", m.modal)
	}
	if want := "Clone catalog entry — src-model"; f.title != want {
		t.Errorf("title = %q, want %q", f.title, want)
	}

	// Every persisted field is carried into the form, with a non-colliding ID.
	for label, want := range map[string]string{
		"id":           "src-model-copy",
		"ref":          "hf:org/repo",
		"quant":        "q4_k_m",
		"revision":     "abc123",
		"description":  "source entry",
		"capabilities": "chat,completions",
		"profile":      "",
		// Persisted runtime options.
		"ctx":       "256000",
		"extra-arg": "--ple /tmp/ple.gguf",
	} {
		if got := formTextField(t, f, label); got != want {
			t.Errorf("field %q = %q, want %q", label, got, want)
		}
	}
	// The source engine policy is not among the active engines, so it is
	// preserved (appended + pre-selected) exactly like the edit form.
	if got := formFieldChoice(t, f, "engine-policy"); got != "llamAmpere" {
		t.Errorf("engine-policy = %q, want llamAmpere", got)
	}
	if !formFieldBool(t, f, "router-exposed") {
		t.Error("router-exposed = false, want true")
	}
	if formFieldBool(t, f, "embeddings") || formFieldBool(t, f, "vision") {
		t.Error("embeddings/vision pre-checked, want both false")
	}
}

func TestCatalogCloneSubmitPersistsOriginalUnchanged(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)
	// Snapshot the persisted source entry (UpdatedAt included).
	doc, err := m.svc.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	origBefore := doc.Models["src-model"]

	// Open the clone form and submit it as-is (Ctrl+S).
	updated, _ := m.Update(key('c'))
	m = updated.(*Model)
	updated, cmd := m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	m = updated.(*Model)
	if m.modal != nil {
		t.Fatal("submitted clone form did not close")
	}
	if cmd == nil {
		t.Fatal("submit returned no job command")
	}
	// Run the save job and its completion handler (refreshCatalog).
	msg := cmd()
	if jr, ok := msg.(jobResult); ok && jr.Err != nil {
		t.Fatalf("clone save job failed: %v", jr.Err)
	}
	updated, cmd = m.Update(msg)
	m = updated.(*Model)
	if !strings.Contains(m.statusMsg, "catalog src-model-copy saved") {
		t.Errorf("status = %q, want the clone-save message", m.statusMsg)
	}
	if cmd != nil {
		updated, _ = m.Update(cmd())
		m = updated.(*Model)
	}

	// Both entries exist; the source is byte-for-byte unchanged.
	doc, err = m.svc.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	if len(doc.Models) != 2 {
		t.Fatalf("catalog has %d entries, want 2 (source + clone): %v", len(doc.Models), doc.Models)
	}
	if got := doc.Models["src-model"]; !reflect.DeepEqual(got, origBefore) {
		t.Errorf("source entry changed after cloning:\n before: %+v\n after:  %+v", origBefore, got)
	}
	clone, ok := doc.Models["src-model-copy"]
	if !ok {
		t.Fatalf("clone entry src-model-copy missing: %v", doc.Models)
	}
	if clone.HFRef != "hf:org/repo" || clone.Quant != "q4_k_m" || clone.Revision != "abc123" ||
		clone.Description != "source entry" || clone.EnginePolicy != "llamAmpere" || !clone.RouterExposed {
		t.Errorf("clone entry lost source fields: %+v", clone)
	}
	if !reflect.DeepEqual(clone.Capabilities, []string{"chat", "completions"}) {
		t.Errorf("clone capabilities = %v, want [chat completions]", clone.Capabilities)
	}
	// The persisted runtime options carried over (plus the fingerprint).
	if clone.RuntimeOptions[profiles.KeyContextSize] != float64(256000) &&
		clone.RuntimeOptions[profiles.KeyContextSize] != int(256000) {
		t.Errorf("clone runtime ctx = %v, want 256000", clone.RuntimeOptions[profiles.KeyContextSize])
	}
	if _, ok := clone.RuntimeOptions[profiles.FingerprintKey]; !ok {
		t.Error("clone runtime options missing the fingerprint key")
	}
	if extra, _ := clone.RuntimeOptions[profiles.KeyExtraArgs].([]any); len(extra) == 0 {
		t.Errorf("clone runtime extra_args = %v, want [--ple /tmp/ple.gguf]", clone.RuntimeOptions[profiles.KeyExtraArgs])
	}
}

func TestCatalogCloneIDNeverCollides(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	m.catalog.rows = []CatalogRow{
		{Model: store.DownloadableModel{ID: "src-model"}},
		{Model: store.DownloadableModel{ID: "src-model-copy"}},
	}
	if got := m.uniqueCloneID("src-model"); got != "src-model-copy-2" {
		t.Errorf("uniqueCloneID = %q, want src-model-copy-2", got)
	}
	m.catalog.rows = append(m.catalog.rows, CatalogRow{Model: store.DownloadableModel{ID: "src-model-copy-2"}})
	if got := m.uniqueCloneID("src-model"); got != "src-model-copy-3" {
		t.Errorf("uniqueCloneID = %q, want src-model-copy-3", got)
	}
	// A free "<id>-copy" is taken first.
	m.catalog.rows = nil
	if got := m.uniqueCloneID("fresh-model"); got != "fresh-model-copy" {
		t.Errorf("uniqueCloneID = %q, want fresh-model-copy", got)
	}
	// The clone prefill uses the generated ID, names the source and is not
	// flagged as an existing entry.
	p := m.cloneCatalogPrefill(store.DownloadableModel{ID: "fresh-model", HFRef: "hf:org/repo"})
	if p.ID != "fresh-model-copy" || p.CloneFrom != "fresh-model" || p.Existing {
		t.Errorf("clone prefill = {ID %q CloneFrom %q Existing %v}, want fresh-model-copy/fresh-model/false",
			p.ID, p.CloneFrom, p.Existing)
	}
}

func TestCatalogCloneButtonAndHints(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)

	// The action bar exposes [c Clone] and the click opens the clone form
	// through the exact "c" key path.
	var hasCloneButton bool
	for _, b := range tabButtons(m) {
		if b.Key == "c" && b.Label == "[c Clone]" {
			hasCloneButton = true
		}
	}
	if !hasCloneButton {
		t.Fatalf("catalog action bar has no [c Clone] button: %+v", tabButtons(m))
	}
	m.width = 160
	spans := layoutButtonBar(tabButtons(m), m.width, 0)
	var clone buttonSpan
	for _, s := range spans {
		if s.Key == "c" {
			clone = s
		}
	}
	if clone.Label == "" {
		t.Fatal("[c Clone] did not fit the 160-column action bar")
	}
	m = updateMouse(t, m, mousePress((clone.startX+clone.endX)/2, 2))
	f, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("click [c Clone] opened %T, want *formModal", m.modal)
	}
	if want := "Clone catalog entry — src-model"; f.title != want {
		t.Errorf("title = %q, want %q", f.title, want)
	}

	// The footer hint and the help overlay document the clone key.
	if hint := m.tabHint(); !strings.Contains(hint, "c clone") {
		t.Errorf("catalog tab hint missing 'c clone': %q", hint)
	}
	if help := helpText(); !strings.Contains(help, "clone the selected entry") {
		t.Error("help overlay missing the catalog clone entry")
	}
}

func TestCatalogCloneNoopWithoutSelection(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	m.catalog.loaded = true // loaded but empty: nothing selected

	updated, cmd := m.Update(key('c'))
	m = updated.(*Model)
	if m.modal != nil {
		t.Errorf("'c' opened %T with no catalog entry selected", m.modal)
	}
	if cmd != nil {
		t.Error("'c' returned a command with no catalog entry selected")
	}
}

func TestCatalogSaveShowsModelMismatchOnce(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	m := newTestModel(t, TabCatalog)
	host, err := m.svc.DetectHardware(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	seedLocalModelSet(t, m, "org", "repo", strings.Repeat("c", 40), "q4_k_m", "", false, nil)
	const policy = "strata/prebuilt-sycl"
	digest := strings.Repeat("b", 64)
	err = m.svc.Stores().EngineInventory().Update(t.Context(), func(inv *store.EngineInventoryDoc) error {
		inv.Installs[digest] = store.EngineInstall{Name: "strata", Variant: "prebuilt-sycl", Adapter: "strata", Origin: store.OriginPrebuiltUpstream, Backend: "sycl", Digest: digest, Version: "v1", Compatibility: &store.CompatibilitySummary{OS: host.OS, Arch: host.Arch, Backend: "sycl", Formats: []string{"strata"}}}
		inv.Pointers[policy] = store.EnginePointer{ActiveDigest: digest}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	values := map[string]string{"id": "copy", "ref": "hf:org/repo", "quant": "q4_k_m", "engine-policy": policy}
	save := m.submitCatalogForm(false, values, map[string]bool{"router-exposed": true}, nil, nil)
	if save == nil {
		t.Fatal(m.statusMsg)
	}
	_, refresh := m.Update(save())
	if refresh == nil {
		t.Fatal(m.statusMsg)
	}
	m.Update(refresh())
	v, ok := m.modal.(*viewerModal)
	if !ok {
		t.Fatalf("expected guidance dialog, got %T %s", m.modal, m.statusMsg)
	}
	message := strings.Join(strings.Fields(v.text), " ")
	if !strings.Contains(message, "Strata pack") || !strings.Contains(message, "gguf") {
		t.Fatalf("expected model guidance, got %q", v.text)
	}
	row, ok := m.selectedCatalogRow()
	if !ok || row.Model.EnginePolicy != policy || !row.ModelMismatch || row.Provisioned {
		t.Fatalf("expected saved incompatible entry: %+v", row)
	}
	m.modal = nil
	m.Update(m.refreshCatalog()())
	if m.modal != nil {
		t.Fatal("repeated mismatch dialog on refresh")
	}
}
