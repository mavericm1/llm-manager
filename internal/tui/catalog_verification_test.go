package tui

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestWarmCatalogOnDashboardWithoutRouter(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	defer m.CancelJobs()
	m.Update(tea.WindowSizeMsg{Width: 180, Height: 36})
	path := filepath.Join(t.TempDir(), "large.gguf")
	data, err := os.ReadFile("../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, 16<<20); err != nil {
		t.Fatal(err)
	}
	set, err := m.svc.ImportModel(t.Context(), path, ImportOpts{})
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"on", "off"} {
		err := m.svc.UpsertCatalogEntry(t.Context(), store.DownloadableModel{
			ID: id, HFRef: store.RefPrefixSetDigest + set.SetDigest, RouterExposed: id == "on", EnginePolicy: "auto",
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Remove(filepath.Join(m.svc.Paths().CacheHome(), "symlink-verify.json")); err != nil {
		t.Fatal(err)
	}
	m.Init()
	if m.catalog.warming == nil || m.server.Running {
		t.Fatal("Dashboard should start warming the cache without starting serve")
	}
	m.Update(m.refreshCatalog()())
	if len(m.catalog.rows) != 2 || !m.catalog.rows[0].Verifying || !m.catalog.rows[1].Verifying {
		t.Fatalf("expected two pending rows, got %+v", m.catalog.rows)
	}
	if table := m.viewCatalog(); !strings.Contains(table, "wait") || !strings.Contains(table, "Verifying") {
		t.Fatalf("pending status missing: %s", table)
	}
	var starts, ends int
	err = m.svc.verifyCatalogImports(t.Context(), func(phase, detail string, percent float64, done, total int64) {
		if phase == "checking" {
			return
		}
		if phase != "verifying" || !strings.Contains(detail, "cache missing") || total != 16<<20 {
			t.Fatalf("unexpected progress: %s, %s, %d", phase, detail, total)
		}
		if done == 0 {
			starts++
		}
		if percent == 100 {
			ends++
		}
	}, m.catalog.warming)
	if err != nil || starts != 1 || ends != 1 {
		t.Fatalf("shared import verification: starts %d, ends %d, err %v", starts, ends, err)
	}
	m.Update(m.refreshCatalog()())
	for _, row := range m.catalog.rows {
		if row.Verifying || row.Model.RouterExposed != (row.Model.ID == "on") {
			t.Fatalf("wrong visibility after warming: %+v", row)
		}
	}
	doc, err := m.svc.Stores().DownloadableModels().Read(t.Context())
	if err != nil || !doc.Models["on"].RouterExposed || doc.Models["off"].RouterExposed || m.rt.ServerStatus().Running {
		t.Fatalf("verification changed a saved toggle or started the router: %v", err)
	}
}
