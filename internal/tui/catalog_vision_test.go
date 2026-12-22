package tui

// Catalog-form vision tests: toggling the vision bool keeps the capabilities
// CSV in step (the "vision" slug is appended/removed), the note line names
// the mmproj that will load by default, and the mmproj choice appears for
// exactly one local projector (not only >1).

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// seedSingleMMProj writes one local model set with weights + exactly one
// mmproj file and returns the projector's absolute path.
func seedSingleMMProj(t *testing.T, m *Model) string {
	t.Helper()
	ctx := context.Background()
	rev := strings.Repeat("a", 40)
	modelDir := filepath.Join(m.svc.effPaths().ModelsDir(), "vlmorg", "vlmrepo", rev)
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	weights := filepath.Join(modelDir, "model-q4_k_m.gguf")
	mmPath := filepath.Join(modelDir, "mmproj-Q8_0.gguf")
	for _, p := range []string{weights, mmPath} {
		if err := os.WriteFile(p, []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	members := []store.FileMember{
		{Role: "model", RelativePath: "model-q4_k_m.gguf", Size: 4, SHA256: strings.Repeat("1", 64)},
	}
	digest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatal(err)
	}
	set := store.ModelSet{
		SetDigest: digest,
		Source:    "hf:vlmorg/vlmrepo",
		Org:       "vlmorg",
		Repo:      "vlmrepo",
		Revision:  rev,
		Quant:     "q4_k_m",
		Format:    "gguf",
		Origin:    store.OriginHub,
		BaseDir:   "models/vlmorg/vlmrepo/" + rev,
		Members:   members,
	}
	if err := m.svc.Stores().ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		d.Sets[digest] = set
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return mmPath
}

// setFormCursor moves the form cursor onto the labeled field.
func setFormCursor(t *testing.T, f *formModal, label string) {
	t.Helper()
	for i := range f.fields {
		if f.fields[i].Label == label {
			f.cursor = i
			return
		}
	}
	t.Fatalf("form has no %q field", label)
}

func TestCatalogFormVisionToggleSyncsCapabilitiesAndNote(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	mmPath := seedSingleMMProj(t, m)

	m.openCatalogForm(catalogPrefill{
		ID:           "vlm-one",
		Ref:          "hf:vlmorg/vlmrepo",
		Quant:        "q4_k_m",
		Capabilities: []string{"chat"},
	})
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}

	// Exactly one local projector: the mmproj choice must exist now (not
	// only when there are >1).
	mmField := fm.findField("mmproj")
	if mmField == nil || mmField.Kind != fieldChoice {
		t.Fatalf("catalog form with one local mmproj missing the choice field: %+v", mmField)
	}
	if len(mmField.options) != 2 || mmField.options[0] != "(auto)" ||
		!strings.Contains(mmField.options[1], "mmproj-Q8_0.gguf") {
		t.Fatalf("mmproj options = %v, want [(auto), mmproj-Q8_0.gguf …]", mmField.options)
	}

	// Vision starts unchecked: no vision slug, empty note.
	if formFieldBool(t, fm, "vision") {
		t.Error("vision pre-checked, want false")
	}
	if got := formTextField(t, fm, "capabilities"); got != "chat" {
		t.Errorf("capabilities = %q, want chat", got)
	}
	if fm.note == nil {
		t.Fatal("catalog form has no note func")
	}
	if s := fm.note(fm); s != "" {
		t.Errorf("note with vision off = %q, want empty", s)
	}

	// Space on vision: the capabilities CSV gains the slug and the note
	// names the default projector (auto = engine's pick).
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !formFieldBool(t, fm, "vision") {
		t.Error("space on vision did not toggle it")
	}
	if got := formTextField(t, fm, "capabilities"); got != "chat,vision" {
		t.Errorf("capabilities after vision on = %q, want chat,vision", got)
	}
	if s := fm.note(fm); !strings.Contains(s, "(auto)") {
		t.Errorf("note with vision on + (auto) = %q, want the auto-picker summary", s)
	}

	// Cycle the mmproj choice onto the sole projector: the note names it.
	setFormCursor(t, fm, "mmproj")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if mmField.idx != 1 {
		t.Fatalf("mmproj idx after cycle = %d, want 1", mmField.idx)
	}
	if s := fm.note(fm); !strings.Contains(s, filepath.Base(mmPath)) {
		t.Errorf("note with vision on + chosen projector = %q, want it to name %s", s, filepath.Base(mmPath))
	}

	// Toggling vision off removes the slug again and clears the note.
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if formFieldBool(t, fm, "vision") {
		t.Error("second space on vision did not toggle it back")
	}
	if got := formTextField(t, fm, "capabilities"); got != "chat" {
		t.Errorf("capabilities after vision off = %q, want chat", got)
	}
	if s := fm.note(fm); s != "" {
		t.Errorf("note with vision off = %q, want empty", s)
	}
}

func TestCatalogFormVisionNoteWithoutLocalMMProj(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	// No ref → no projector discovery → no mmproj field at all.
	m.openCatalogForm(catalogPrefill{ID: "vlm-none", Ref: ""})
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}
	if fm.findField("mmproj") != nil {
		t.Error("form shows an mmproj field with no local projectors")
	}
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !formFieldBool(t, fm, "vision") {
		t.Fatal("space on vision did not toggle it")
	}
	if got := formTextField(t, fm, "capabilities"); got != "vision" {
		t.Errorf("capabilities = %q, want vision", got)
	}
	if s := fm.note(fm); !strings.Contains(s, "no local mmproj") {
		t.Errorf("note = %q, want the no-local-mmproj summary", s)
	}
}

func TestCatalogFormNoteLineMouseSubmit(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedSingleMMProj(t, m)
	m.openCatalogForm(catalogPrefill{ID: "vlm-one", Ref: "hf:vlmorg/vlmrepo", Quant: "q4_k_m"})
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if fm.note(fm) == "" {
		t.Fatal("note line empty with vision on")
	}

	// The note line shifts the Submit row down one; a mouse click on the
	// (last) content row must still submit the form.
	box := fm.formBox(m)
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	_, maxLines := fm.formLineBudget(m.height)
	cost, start, end := fm.formWindow(maxLines)
	// Every content line ends with "\n", so the newline count is the line
	// count; the Submit row is the last one.
	contentRows := strings.Count(fm.formContent(cost, start, end), "\n")
	m = updateMouse(t, m, mousePress(boxX+3+5, boxY+2+contentRows-1))
	if m.modal != nil {
		t.Fatalf("mouse click on the Submit row did not close the form (modal = %T)", m.modal)
	}
}

func TestCatalogFormVisionSubmitAppendsDefaultMMProj(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	mmPath := seedSingleMMProj(t, m)

	m.openCatalogForm(catalogPrefill{
		ID:           "vlm-one",
		Ref:          "hf:vlmorg/vlmrepo",
		Quant:        "q4_k_m",
		Capabilities: []string{"chat"},
	})
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}

	// Vision on + the sole projector chosen, then submit (Ctrl+S).
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	setFormCursor(t, fm, "mmproj")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})

	updated, cmd := m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	m = updated.(*Model)
	if m.modal != nil {
		t.Fatal("submitted catalog form did not close")
	}
	if cmd == nil {
		t.Fatal("submit returned no job command")
	}
	msg := cmd()
	if jr, ok := msg.(jobResult); ok && jr.Err != nil {
		t.Fatalf("catalog save job failed: %v", jr.Err)
	}
	updated, _ = m.Update(msg)
	m = updated.(*Model)

	doc, err := m.svc.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	entry, ok := doc.Models["vlm-one"]
	if !ok {
		t.Fatalf("catalog entry vlm-one missing: %v", doc.Models)
	}
	// The capabilities CSV gained the vision slug.
	var caps []string
	for _, c := range entry.Capabilities {
		caps = append(caps, c)
	}
	if len(caps) != 2 || caps[0] != "chat" || caps[1] != "vision" {
		t.Errorf("entry capabilities = %v, want [chat vision]", entry.Capabilities)
	}
	// Submitting with vision checked pins --mmproj to the chosen projector.
	extra, _ := entry.RuntimeOptions[profiles.KeyExtraArgs].([]any)
	var args []string
	for _, a := range extra {
		s, _ := a.(string)
		args = append(args, s)
	}
	for i, a := range args {
		if a == "--mmproj" && i+1 < len(args) && args[i+1] == mmPath {
			return
		}
	}
	t.Errorf("entry runtime extra_args = %v, want --mmproj %s", args, mmPath)
}
