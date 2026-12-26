package tui

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestCatalogRefreshesWhenVerificationFinishes(t *testing.T) {
	for _, msg := range []tea.Msg{tickMsg{}, detachedRefreshedMsg{}} {
		m := newTestModel(t, TabCatalog)
		defer m.CancelJobs()
		m.server.Metrics.CatalogModelsVerifying = 1
		m.Update(msg)
		if m.catalog.duringRefresh == nil || m.server.Metrics.CatalogModelsVerifying != 0 {
			t.Fatalf("%T missed completion of verification", msg)
		}
		m.Update(detachedRefreshedMsg{})
		if m.catalog.refreshPending {
			t.Fatalf("%T requested a second scan without a status change", msg)
		}
	}
}

func TestCancelCatalogWarmupDoesNotRestartVerification(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	defer m.CancelJobs()
	cmd := m.warmCatalog()
	m.CancelJobs()
	result := cmd().(jobResult)
	if !errors.Is(result.Err, context.Canceled) {
		t.Fatalf("canceled startup check returned %v", result.Err)
	}
	_, next := m.Update(result)
	if next != nil || m.catalog.warming != nil || m.statusIsErr || m.statusMsg != "stopped catalog cache" {
		t.Fatalf("cancel restarted the scan or reported an error: %s", m.statusMsg)
	}
}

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
