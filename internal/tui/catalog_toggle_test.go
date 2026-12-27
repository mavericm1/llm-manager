package tui

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestCatalogReloadReusesMatchingPreview(t *testing.T) {
	doc := store.NewDownloadableModelsDoc()
	listed := store.DownloadableModel{ID: "listed", RouterExposed: true, EnginePolicy: "llama.cpp/prebuilt-vulkan"}
	hidden := store.DownloadableModel{ID: "hidden"}
	doc.Models[listed.ID], doc.Models[hidden.ID] = listed, hidden
	cat := catalogState{filter: "hidden", rows: []CatalogRow{
		{Model: listed, Provisioned: true},
		{Model: hidden, Provisioned: true},
	}}
	got := catalogReloadResult{total: 1, provisioned: 1, saved: &doc}
	if !cat.matchesReload(got, 0) {
		t.Fatal("unchanged catalog would force another hardware check")
	}
	if cat.matchesReload(catalogReloadResult{total: 1, provisioned: 1}, 0) {
		t.Fatal("missing saved snapshot suppressed recheck")
	}
	got.provisioned = 0
	if cat.matchesReload(got, 0) {
		t.Fatal("changed provisioning suppressed recheck")
	}
	cat.rows[0].Provisioned = false
	cat.rows[0].Verifying = true
	if cat.matchesReload(got, 0) || !cat.matchesReload(got, 1) {
		t.Fatal("failed to distinguish a pending row from a failed row")
	}
	listed.EnginePolicy = "llama.cpp/prebuilt-cpu"
	doc.Models[listed.ID] = listed
	if cat.matchesReload(got, 1) {
		t.Fatal("same-count CLI edit suppressed recheck")
	}
}

func TestCatalogRefreshAfterSessionEdits(t *testing.T) {
	for _, edit := range []string{"storage paths", "registry overrides"} {
		t.Run(edit, func(t *testing.T) {
			m := newTestModel(t, TabCatalog)
			seedCloneSource(t, m)
			m.Update(key(':'))
			for _, r := range edit {
				m.Update(key(r))
			}
			m.Update(tea.KeyMsg{Type: tea.KeyEnter})
			fm, ok := m.modal.(*formModal)
			if !ok || !strings.Contains(strings.ToLower(fm.title), edit) {
				t.Fatalf("palette did not open %s from Catalog", edit)
			}
			values := map[string]string{"channel": "experimental"}
			if edit == "storage paths" {
				values = map[string]string{"state_dir": t.TempDir()}
			}
			m.catalog.loaded = false
			drainTUICmds(t, m, fm.onSubmit(m, values, nil, nil))
			if !m.catalog.loaded || (edit == "storage paths" && len(m.catalog.rows) != 0) ||
				(edit == "registry overrides" && m.svc.ChannelOrDefault() != "experimental") {
				t.Fatalf("catalog did not refresh after %s edit: loaded=%t, rows=%d, status=%q", edit, m.catalog.loaded, len(m.catalog.rows), m.statusMsg)
			}
		})
	}
}

func TestCatalogToggleOnlyUpdatesSavedRow(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	m.Update(tea.WindowSizeMsg{Width: 120, Height: 64})
	seedCloneSource(t, m)
	m.refreshAliasesProfiles()
	m.catalog.rows = append([]CatalogRow{{Model: store.DownloadableModel{ID: "other", RouterExposed: true}}}, m.catalog.rows...)
	m.catalog.filter = "src-model"
	row := &m.catalog.rows[1]
	row.Provisioned, row.Status, row.Version = true, "provisioned", "b123"
	row.Endpoints = []string{"/v1/chat/completions"}
	row.Operations = []string{"GET /v1/realtime"}
	for _, want := range []bool{false, true} {
		_, toggle := m.Update(key('t'))
		if toggle == nil || row.Model.RouterExposed == want {
			t.Fatal("toggle should wait for the save")
		}
		_, next := m.Update(toggle())
		if next != nil {
			t.Fatal("a toggle should not schedule another catalog scan")
		}
		doc, err := m.svc.Stores().DownloadableModels().Read(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		saved := doc.Models["src-model"]
		if saved.RouterExposed != want || row.Model.RouterExposed != want || row.Model.UpdatedAt != saved.UpdatedAt ||
			!m.catalog.rows[0].Model.RouterExposed || row.Version != "b123" || !row.Provisioned {
			t.Fatalf("wrong row after toggle: %+v", m.catalog.rows)
		}
		if alias, ok := m.selectedUnifiedRow(); !ok || alias.Model.RouterExposed != want || strings.Contains(alias.Details, "router=no") == want {
			t.Fatalf("catalog alias not synchronized: %+v", alias)
		}
		m.Update(tea.KeyMsg{Type: tea.KeyEnter})
		view := m.View()
		if strings.Contains(view, "/v1/chat/completions") != want || strings.Contains(view, "GET /v1/realtime") != want {
			t.Fatalf("incorrect routes in detail view for exposed=%t:\n%s", want, view)
		}
		m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	}
}

func TestCatalogToggleDuringRefresh(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)
	slow := m.refreshCatalog()()
	_, cmd := m.Update(key('t'))
	m.Update(cmd())
	m.Update(slow)
	if row, ok := m.selectedCatalogRow(); !ok || row.Model.RouterExposed {
		t.Fatal("an older provisioning result undid the completed toggle")
	}
}

func TestCatalogToggleBurstAndFailure(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)
	_, first := m.Update(key('t'))
	for range 5 {
		if _, extra := m.Update(key('t')); extra != nil {
			t.Fatal("simultaneous writes for the same row can finish out of order")
		}
	}
	for first != nil {
		_, first = m.Update(first())
	}
	doc, err := m.svc.Stores().DownloadableModels().Read(t.Context())
	if err != nil || !doc.Models["src-model"].RouterExposed || !m.catalog.rows[0].Model.RouterExposed || len(m.pending) != 0 {
		t.Fatal("six toggles must leave the original state on disk and in the view")
	}
	if err := m.svc.RemoveCatalogEntry(t.Context(), "src-model"); err != nil {
		t.Fatal(err)
	}
	_, cmd := m.Update(key('t'))
	m.Update(cmd())
	if !m.statusIsErr || !m.catalog.rows[0].Model.RouterExposed {
		t.Fatal("a failed save changed the view or lost the error")
	}
}

func TestAliasToggleUpdatesCatalogWithoutReloadingOtherSources(t *testing.T) {
	m := newTestModel(t, TabAliasesProfiles)
	seedCloneSource(t, m)
	m.refreshAliasesProfiles()
	m.aliasesProfiles.filter = "router=no"
	if len(m.aliasesProfiles.filteredUnified()) != 0 {
		t.Fatal("expected an exposed model")
	}
	m.aliasesProfiles.filter = ""
	_, cmd := m.Update(key('t'))
	m.Update(cmd())
	if m.catalog.rows[0].Model.RouterExposed {
		t.Fatal("alias toggle did not update the catalog")
	}
	m.aliasesProfiles.filter = "router=no"
	_, cmd = m.Update(key('t'))
	m.Update(cmd())
	if rows := m.aliasesProfiles.filteredUnified(); len(rows) != 0 || m.aliasesProfiles.cursor != 0 || !m.catalog.rows[0].Model.RouterExposed {
		t.Fatal("alias filter did not follow the change")
	}
}

func TestCatalogCoalescesRefreshesAndRechecksAfterEdits(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)
	_, scan := m.Update(tea.KeyMsg{Type: tea.KeyF5})
	if scan == nil {
		t.Fatal("expected explicit refresh")
	}
	for range 20 {
		if m.setTab(TabCatalog) != nil || m.recheckTab() != nil {
			t.Fatal("queued duplicate scans")
		}
	}
	_, next := m.Update(scan())
	if next != nil || len(m.pending) != 0 {
		t.Fatal("navigation triggered a second scan")
	}

	older := m.refreshCatalog()()
	entry := m.catalog.rows[0].Model
	entry.Description = "edited"
	if err := m.svc.UpsertCatalogEntry(t.Context(), entry); err != nil {
		t.Fatal(err)
	}
	for range 10 {
		if m.refreshCatalog() != nil {
			t.Fatal("started overlapping refresh after edit")
		}
	}
	_, next = m.Update(older)
	if next == nil {
		t.Fatal("missing post-edit refresh")
	}
	_, next = m.Update(next())
	if next != nil || m.catalog.rows[0].Model.Description != "edited" || len(m.pending) != 0 {
		t.Fatal("expected exactly one follow-up with current data")
	}
}

func TestCatalogToggleDetectsConcurrentPolicyEdit(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)
	edited := m.catalog.rows[0].Model
	edited.EnginePolicy = "auto"
	m.catalog.rows[0].Endpoints = []string{"/old"}
	if err := m.svc.UpsertCatalogEntry(t.Context(), edited); err != nil {
		t.Fatal(err)
	}
	_, save := m.Update(key('t'))
	_, refresh := m.Update(save())
	if refresh == nil || len(m.catalog.rows[0].Endpoints) > 0 {
		t.Fatal("retained previous policy's endpoints")
	}
	m.Update(refresh())
	if row := m.catalog.rows[0]; row.Model.EnginePolicy != "auto" || row.Model.RouterExposed || row.Status == "checking" {
		t.Fatalf("concurrent edit was lost: %+v", row)
	}
}

func TestCatalogRecheckQueuedDuringCachedRefresh(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	seedCloneSource(t, m)
	cached := m.refreshCatalog()
	if cached == nil || m.catalog.refreshForced {
		t.Fatal("expected non-forced initial catalog refresh")
	}
	// Pressing F5 while a non-forced refresh is running must queue a forced follow-up.
	_, during := m.Update(tea.KeyMsg{Type: tea.KeyF5})
	if during != nil || !m.catalog.refreshPending || !m.catalog.forcePending {
		t.Fatalf("expected queued forced recheck, got cmd=%v pending=%v force=%v", during != nil, m.catalog.refreshPending, m.catalog.forcePending)
	}
	_, followUp := m.Update(cached())
	if followUp == nil || !m.catalog.refreshForced || m.catalog.forcePending {
		t.Fatalf("expected forced follow-up refresh, got cmd=%v forced=%v pendingForce=%v", followUp != nil, m.catalog.refreshForced, m.catalog.forcePending)
	}
	_, done := m.Update(followUp())
	if done != nil || m.catalog.refreshForced || m.catalog.refreshPending || m.catalog.forcePending {
		t.Fatalf("unexpected remaining refresh state: cmd=%v forced=%v pending=%v forcePending=%v", done != nil, m.catalog.refreshForced, m.catalog.refreshPending, m.catalog.forcePending)
	}
}
