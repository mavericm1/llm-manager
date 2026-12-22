package tui

// Catalog-form vision, local model picker and add-flow prefill tests:
//   - toggling the vision bool keeps the capabilities CSV in step (including
//     when "vision"/"Vision" is already present),
//   - the note line accurately names the recorded default mmproj or warns
//     when none is registered,
//   - the mmproj choice appears for >= 1 local projector and preserves
//     custom unmatched --mmproj paths,
//   - Ctrl+L / [Pick] on ref opens a filterable picker of local/running
//     models while still allowing free-form typing,
//   - Aliases-tab n/a and C prefill from global, catalog and model rows
//     while keeping name/id blank.

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// seedLocalModelSet writes one local model set (weights + optional mmproj
// file, optionally recorded as a RoleMMProj member) and returns the mmproj
// path (empty when mmprojFilename == "").
func seedLocalModelSet(t *testing.T, m *Model, org, repo, rev, quant, mmprojFilename string, recordMMProj bool, aliases []string) string {
	t.Helper()
	ctx := context.Background()
	modelDir := filepath.Join(m.svc.effPaths().ModelsDir(), org, repo, rev)
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	weightsName := "model-" + quant + ".gguf"
	weightsPath := filepath.Join(modelDir, weightsName)
	if err := os.WriteFile(weightsPath, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	members := []store.FileMember{
		{Role: "model", RelativePath: weightsName, Size: 4, SHA256: strings.Repeat("1", 64)},
	}
	var mmPath string
	if mmprojFilename != "" {
		mmPath = filepath.Join(modelDir, mmprojFilename)
		if err := os.WriteFile(mmPath, []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
		if recordMMProj {
			members = append(members, store.FileMember{
				Role:         "mmproj",
				RelativePath: mmprojFilename,
				Size:         4,
				SHA256:       strings.Repeat("2", 64),
			})
		}
	}
	digest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatal(err)
	}
	set := store.ModelSet{
		SetDigest: digest,
		Source:    "hf:" + org + "/" + repo,
		Org:       org,
		Repo:      repo,
		Revision:  rev,
		Quant:     quant,
		Format:    "gguf",
		Origin:    store.OriginHub,
		BaseDir:   filepath.Join("models", org, repo, rev),
		Members:   members,
		Aliases:   aliases,
	}
	if err := m.svc.Stores().ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		d.Sets[digest] = set
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return mmPath
}

// seedSingleMMProj writes one local model set with weights + one recorded
// RoleMMProj projector and returns the projector's absolute path.
func seedSingleMMProj(t *testing.T, m *Model) string {
	t.Helper()
	return seedLocalModelSet(t, m, "vlmorg", "vlmrepo", strings.Repeat("a", 40), "q4_k_m", "mmproj-Q8_0.gguf", true, nil)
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
	// names the recorded default mmproj that will load on (auto).
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !formFieldBool(t, fm, "vision") {
		t.Error("space on vision did not toggle it")
	}
	if got := formTextField(t, fm, "capabilities"); got != "chat,vision" {
		t.Errorf("capabilities after vision on = %q, want chat,vision", got)
	}
	if s := fm.note(fm); !strings.Contains(s, "default mmproj") || !strings.Contains(s, filepath.Base(mmPath)) {
		t.Errorf("note with vision on + (auto) = %q, want default mmproj %s", s, filepath.Base(mmPath))
	}

	// Cycle the mmproj choice onto the explicit projector: the note names it.
	setFormCursor(t, fm, "mmproj")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if mmField.idx != 1 {
		t.Fatalf("mmproj idx after cycle = %d, want 1", mmField.idx)
	}
	if s := fm.note(fm); !strings.Contains(s, "mmproj: "+filepath.Base(mmPath)) {
		t.Errorf("note with vision on + chosen projector = %q, want mmproj: %s", s, filepath.Base(mmPath))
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

func TestCatalogFormVisionTogglePreservesExistingVisionSlug(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	// Capabilities already carries "Vision" (mixed case) while the vision
	// bool starts false: checking vision ON must normalize and keep it
	// (never delete it) without creating duplicates.
	m.openCatalogForm(catalogPrefill{
		ID:           "vlm-existing-cap",
		Ref:          "hf:vlmorg/vlmrepo",
		Capabilities: []string{"chat", "Vision", "vision"},
	})
	fm := m.modal.(*formModal)
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !formFieldBool(t, fm, "vision") {
		t.Fatal("vision did not toggle on")
	}
	if got := formTextField(t, fm, "capabilities"); got != "chat,vision" {
		t.Errorf("capabilities after toggling vision on = %q, want chat,vision", got)
	}
}

func TestCatalogFormVisionNoteUnrecordedSiblingVsMissing(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	// Seed a model set with an unrecorded sibling mmproj file on disk
	// (recordMMProj = false): (auto) must warn that no mmproj is registered.
	mmPath := seedLocalModelSet(t, m, "vlmorg", "sibling", strings.Repeat("b", 40), "q4_k_m", "mmproj-F16.gguf", false, nil)

	m.openCatalogForm(catalogPrefill{
		ID:    "vlm-sib",
		Ref:   "hf:vlmorg/sibling",
		Quant: "q4_k_m",
	})
	fm := m.modal.(*formModal)
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if s := fm.note(fm); !strings.Contains(s, "no registered mmproj") {
		t.Errorf("note with unrecorded sibling + (auto) = %q, want no-registered-mmproj warning", s)
	}
	// Selecting the sibling explicitly names it in the note.
	setFormCursor(t, fm, "mmproj")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if s := fm.note(fm); !strings.Contains(s, filepath.Base(mmPath)) {
		t.Errorf("note after picking sibling = %q, want %s", s, filepath.Base(mmPath))
	}

	// No ref -> no projectors -> warns that the engine rejects vision.
	m.openCatalogForm(catalogPrefill{ID: "vlm-none", Ref: ""})
	fm = m.modal.(*formModal)
	if fm.findField("mmproj") != nil {
		t.Error("form shows an mmproj field with no local projectors")
	}
	setFormCursor(t, fm, "vision")
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if got := formTextField(t, fm, "capabilities"); got != "vision" {
		t.Errorf("capabilities = %q, want vision", got)
	}
	if s := fm.note(fm); !strings.Contains(s, "no local mmproj registered") {
		t.Errorf("note = %q, want no-local-mmproj warning", s)
	}
}

func TestCatalogFormPreservesUnmatchedCustomMMProj(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedSingleMMProj(t, m)
	customMM := "/opt/custom/my-mmproj.gguf"

	m.openCatalogForm(catalogPrefill{
		ID:       "vlm-custom",
		Ref:      "hf:vlmorg/vlmrepo",
		Quant:    "q4_k_m",
		Existing: true,
		Options: &presetOptions{
			Vision:    true,
			ExtraArgs: []string{"--mmproj", customMM, "--temp", "0.6"},
		},
	})
	fm := m.modal.(*formModal)
	mmField := fm.findField("mmproj")
	if mmField == nil || mmField.Kind != fieldChoice {
		t.Fatalf("missing mmproj choice field: %+v", mmField)
	}
	if got := mmField.options[mmField.idx]; got != "my-mmproj.gguf" {
		t.Errorf("selected mmproj = %q, want my-mmproj.gguf", got)
	}

	updated, cmd := m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	m = updated.(*Model)
	if cmd == nil {
		t.Fatal("submit returned no job command")
	}
	msg := cmd()
	if jr, ok := msg.(jobResult); ok && jr.Err != nil {
		t.Fatalf("save job failed: %v", jr.Err)
	}
	m.Update(msg)

	doc, err := m.svc.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	entry := doc.Models["vlm-custom"]
	extra, _ := entry.RuntimeOptions[profiles.KeyExtraArgs].([]any)
	var args []string
	for _, a := range extra {
		s, _ := a.(string)
		args = append(args, s)
	}
	found := false
	for i, a := range args {
		if a == "--mmproj" && i+1 < len(args) && args[i+1] == customMM {
			found = true
		}
	}
	if !found {
		t.Errorf("custom --mmproj dropped on save: extra_args = %v, want --mmproj %s", args, customMM)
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
	if !slices.Equal(entry.Capabilities, []string{"chat", "vision"}) {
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

func TestCatalogFormRefModelPickerKeyboardAndMouse(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedLocalModelSet(t, m, "alphaorg", "textmodel", strings.Repeat("1", 40), "q4_k_m", "", false, []string{"alpha"})
	seedLocalModelSet(t, m, "zetaorg", "visionmodel", strings.Repeat("2", 40), "q8_0", "mmproj-BF16.gguf", true, []string{"zvis"})
	// Mark zetaorg/visionmodel as currently running so it sorts first.
	m.instances = []InstanceInfo{
		{InstanceID: "run-1", Source: "tui-run", ModelLabel: "zetaorg/visionmodel:q8_0", State: "running"},
	}

	// Open a blank catalog add form (cursor starts on "id").
	m.openCatalogForm(catalogPrefill{EnginePolicy: "auto", RouterExposed: true})
	fm := m.modal.(*formModal)
	if fm.findField("mmproj") != nil {
		t.Fatal("blank catalog form should not have mmproj before a model is chosen")
	}

	// Ctrl+L opens the local/running model picker even while on "id".
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyCtrlL})
	m = updated.(*Model)
	pm, ok := m.modal.(*paletteModal)
	if !ok {
		t.Fatalf("Ctrl+L opened %T, want *paletteModal", m.modal)
	}
	if pm.title != "Select Local Model (ref)" {
		t.Errorf("picker title = %q, want Select Local Model (ref)", pm.title)
	}
	if len(pm.actions) != 2 {
		t.Fatalf("picker actions = %d, want 2", len(pm.actions))
	}
	// Running model sorts first with a "running" hint.
	if pm.actions[0].Title != "zetaorg/visionmodel:q8_0" || !strings.Contains(pm.actions[0].Hint, "running") {
		t.Errorf("first picker entry = %q (%q), want running zetaorg/visionmodel:q8_0", pm.actions[0].Title, pm.actions[0].Hint)
	}

	// Esc cancels the picker and restores the catalog form intact.
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m = updated.(*Model)
	if m.modal != fm {
		t.Fatalf("Esc did not restore parent form (got %T)", m.modal)
	}

	// Typing directly into ref still works as normal free-form text.
	setFormCursor(t, fm, "ref")
	fm.focusInput()
	for _, r := range "hf:manual/typed" {
		m.Update(key(r))
	}
	if got := formTextField(t, fm, "ref"); got != "hf:manual/typed" {
		t.Errorf("typed ref = %q, want hf:manual/typed", got)
	}

	// Mouse click on the [Pick] button on the ref row opens the picker.
	box := fm.formBox(m)
	boxX, boxY, _, _ := modalBoxOrigin(box, m.width, m.height)
	refIdx := 1 // id(0), ref(1)
	lineW := lipglossWidth(fm.fieldLine(refIdx, refIdx == fm.cursor))
	// Content rows: title(0), blank(1), id(2), ref(3).
	m = updateMouse(t, m, mousePress(boxX+3+lineW-2, boxY+2+3))
	_, ok = m.modal.(*paletteModal)
	if !ok {
		t.Fatalf("clicking [Pick] opened %T, want *paletteModal", m.modal)
	}

	// Press Enter on the first (running vision) model: populates ref, quant,
	// empty id, dynamically inserts the mmproj choice field, and restores fm.
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(*Model)
	if m.modal != fm {
		t.Fatalf("Enter on picker did not restore parent form (got %T)", m.modal)
	}
	if got := formTextField(t, fm, "ref"); got != "hf:zetaorg/visionmodel" {
		t.Errorf("picked ref = %q, want hf:zetaorg/visionmodel", got)
	}
	if got := formTextField(t, fm, "quant"); got != "q8_0" {
		t.Errorf("picked quant = %q, want q8_0", got)
	}
	if got := formTextField(t, fm, "id"); got != "zetaorg/visionmodel:q8_0" {
		t.Errorf("picked id = %q, want zetaorg/visionmodel:q8_0", got)
	}
	if mm := fm.findField("mmproj"); mm == nil || len(mm.options) != 2 || !strings.Contains(mm.options[1], "mmproj-BF16.gguf") {
		t.Errorf("picked vision model did not populate mmproj field: %+v", mm)
	}

	// Picking a second model when id is ALREADY filled preserves the user's id
	// and removes the mmproj field for a non-vision model.
	fm.findField("id").input.SetValue("my-custom-id")
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlL})
	m.Update(tea.KeyMsg{Type: tea.KeyDown}) // move to alphaorg/textmodel
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if got := formTextField(t, fm, "id"); got != "my-custom-id" {
		t.Errorf("non-empty id overwritten to %q, want my-custom-id", got)
	}
	if got := formTextField(t, fm, "ref"); got != "hf:alphaorg/textmodel" {
		t.Errorf("second picked ref = %q, want hf:alphaorg/textmodel", got)
	}
	if fm.findField("mmproj") != nil {
		t.Error("mmproj field was not cleared after picking a non-vision model")
	}
}

func TestAliasesTabAddFormsPrefillFromSelectedRow(t *testing.T) {
	m := newTestModel(t, TabAliasesProfiles)
	ctx := context.Background()

	// Seed one global alias, one catalog entry and one local model set with an alias.
	if err := m.svc.SetAlias("g-alias", config.AliasEntry{
		HFRef:       "hf:gorg/grepo",
		Quant:       "q4_k_m",
		Description: "global desc",
	}); err != nil {
		t.Fatal(err)
	}
	if err := m.svc.UpsertCatalogEntry(ctx, store.DownloadableModel{
		ID:            "c-entry",
		HFRef:         "hf:corg/crepo",
		Quant:         "q6_k",
		Revision:      "rev1",
		Description:   "catalog desc",
		EnginePolicy:  "auto",
		Capabilities:  []string{"chat"},
		RouterExposed: true,
	}); err != nil {
		t.Fatal(err)
	}
	seedLocalModelSet(t, m, "morg", "mrepo", strings.Repeat("3", 40), "q8_0", "", false, []string{"m-alias"})

	m.refreshAliasesProfiles()
	rows := m.aliasesProfiles.filteredUnified()
	if len(rows) != 3 {
		t.Fatalf("unified rows = %d, want 3: %+v", len(rows), rows)
	}

	selectByName := func(name string) {
		for i, r := range m.aliasesProfiles.filteredUnified() {
			if r.Name == name {
				m.aliasesProfiles.cursor = i
				return
			}
		}
		t.Fatalf("row %q not found", name)
	}

	// 1. Global row: 'n' prefills alias form (blank name); 'C' prefills catalog form (blank id, with quant + desc).
	selectByName("g-alias")
	m.Update(key('n'))
	fm := m.modal.(*formModal)
	if formTextField(t, fm, "name") != "" || formTextField(t, fm, "hf_ref") != "hf:gorg/grepo" ||
		formTextField(t, fm, "quant") != "q4_k_m" || formTextField(t, fm, "description") != "global desc" {
		t.Errorf("alias form from global row: name=%q hf_ref=%q quant=%q desc=%q",
			formTextField(t, fm, "name"), formTextField(t, fm, "hf_ref"),
			formTextField(t, fm, "quant"), formTextField(t, fm, "description"))
	}
	m.modal = nil

	m.Update(key('C'))
	fm = m.modal.(*formModal)
	if formTextField(t, fm, "id") != "" || formTextField(t, fm, "ref") != "hf:gorg/grepo" ||
		formTextField(t, fm, "quant") != "q4_k_m" || formTextField(t, fm, "description") != "global desc" {
		t.Errorf("catalog form from global row: id=%q ref=%q quant=%q desc=%q",
			formTextField(t, fm, "id"), formTextField(t, fm, "ref"),
			formTextField(t, fm, "quant"), formTextField(t, fm, "description"))
	}
	m.modal = nil

	// 2. Catalog row: 'n' prefills alias form; 'C' prefills full catalog fields with blank id.
	selectByName("c-entry")
	m.Update(key('n'))
	fm = m.modal.(*formModal)
	if formTextField(t, fm, "name") != "" || formTextField(t, fm, "hf_ref") != "hf:corg/crepo" ||
		formTextField(t, fm, "quant") != "q6_k" || formTextField(t, fm, "description") != "catalog desc" {
		t.Errorf("alias form from catalog row: name=%q hf_ref=%q quant=%q desc=%q",
			formTextField(t, fm, "name"), formTextField(t, fm, "hf_ref"),
			formTextField(t, fm, "quant"), formTextField(t, fm, "description"))
	}
	m.modal = nil

	m.Update(key('C'))
	fm = m.modal.(*formModal)
	if formTextField(t, fm, "id") != "" || formTextField(t, fm, "ref") != "hf:corg/crepo" ||
		formTextField(t, fm, "revision") != "rev1" || formTextField(t, fm, "capabilities") != "chat" {
		t.Errorf("catalog form from catalog row: id=%q ref=%q rev=%q caps=%q",
			formTextField(t, fm, "id"), formTextField(t, fm, "ref"),
			formTextField(t, fm, "revision"), formTextField(t, fm, "capabilities"))
	}
	m.modal = nil

	// 3. Model-set row: 'n' prefills hf_ref + quant (blank name); 'C' prefills ref + quant (blank id).
	selectByName("m-alias")
	m.Update(key('n'))
	fm = m.modal.(*formModal)
	if formTextField(t, fm, "name") != "" || formTextField(t, fm, "hf_ref") != "hf:morg/mrepo" ||
		formTextField(t, fm, "quant") != "q8_0" {
		t.Errorf("alias form from model row: name=%q hf_ref=%q quant=%q",
			formTextField(t, fm, "name"), formTextField(t, fm, "hf_ref"), formTextField(t, fm, "quant"))
	}
	m.modal = nil

	m.Update(key('C'))
	fm = m.modal.(*formModal)
	if formTextField(t, fm, "id") != "" || formTextField(t, fm, "ref") != "hf:morg/mrepo" ||
		formTextField(t, fm, "quant") != "q8_0" {
		t.Errorf("catalog form from model row: id=%q ref=%q quant=%q",
			formTextField(t, fm, "id"), formTextField(t, fm, "ref"), formTextField(t, fm, "quant"))
	}
}
