package tui

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/store"
)

// TestExternalLeaseResolvesModelAndEngineNames verifies that external leases
// (such as engines spawned by a detached router server) resolve their
// ModelSetDigest and EngineDigest to human-readable model and engine/variant
// labels instead of raw digest hashes.
func TestExternalLeaseResolvesModelAndEngineNames(t *testing.T) {
	svc, rt := newTestRuntime(t)
	ctx := context.Background()

	members := []store.FileMember{{
		Role:         "model",
		RelativePath: "qwen4-35b-a3b.gguf",
		Size:         4096,
		SHA256:       strings.Repeat("a", 64),
	}}
	modelDigest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("ComputeSetDigest: %v", err)
	}
	engineDigest := strings.Repeat("b", 64)

	if err := svc.stores.ModelInventory().Update(ctx, func(doc *store.ModelInventoryDoc) error {
		if doc.Sets == nil {
			doc.Sets = map[string]store.ModelSet{}
		}
		doc.Sets[modelDigest] = store.ModelSet{
			SetDigest: modelDigest,
			Source:    "hf:Qwen/Qwen4-35B-A3B-GGUF",
			Org:       "Qwen",
			Repo:      "Qwen4-35B-A3B-GGUF",
			Quant:     "Q4_K_M",
			Format:    "gguf",
			Origin:    store.OriginHub,
			Members:   members,
			Aliases:   []string{"qwen4-35b-a3b"},
		}
		return nil
	}); err != nil {
		t.Fatalf("seed modelInventory: %v", err)
	}

	startTime, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("ReadProcStartTime: %v", err)
	}
	if err := svc.stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		if doc.Installs == nil {
			doc.Installs = map[string]store.EngineInstall{}
		}
		doc.Installs[engineDigest] = store.EngineInstall{
			Digest:           engineDigest,
			Name:             "llamAmpere",
			Variant:          "cuda12",
			Version:          "v1.0.0",
			Adapter:          "llama-server",
			AdapterVersion:   1,
			Executable:       "llama-server",
			ExecutableSHA256: engineDigest,
			InstallDir:       "/tmp/engine",
			Origin:           store.OriginRegistry,
			Linkage:          "static",
			Backend:          "cuda",
		}
		doc.Leases = append(doc.Leases, store.ProcessLease{
			LeaseID:        ShortDigest(modelDigest) + "-" + ShortDigest(engineDigest) + "-1",
			WorkloadID:     "w-1",
			ModelSetDigest: modelDigest,
			EngineDigest:   engineDigest,
			PID:            os.Getpid(),
			ProcStartTime:  startTime,
			Endpoint:       "127.0.0.1:18080",
			State:          "ready",
			CreatedAt:      time.Now().UTC().Format(time.RFC3339),
		})
		return nil
	}); err != nil {
		t.Fatalf("seed engineInventory: %v", err)
	}

	instances := rt.ListInstances(ctx)
	if len(instances) != 1 {
		t.Fatalf("len(instances) = %d, want 1", len(instances))
	}
	inst := instances[0]
	if inst.ModelLabel != "qwen4-35b-a3b" {
		t.Errorf("ModelLabel = %q, want %q", inst.ModelLabel, "qwen4-35b-a3b")
	}
	if inst.EngineLabel != "llamAmpere/cuda12" {
		t.Errorf("EngineLabel = %q, want %q", inst.EngineLabel, "llamAmpere/cuda12")
	}

	m := newTestModel(t, TabModels)
	m.models.loaded = true
	m.models.sets = []store.ModelSet{
		{SetDigest: modelDigest, Org: "demo", Repo: "one"},
		{SetDigest: engineDigest, Org: "demo", Repo: "two"},
	}
	m.Update(instancesMsg{instances: instances})
	if view := m.viewModels(); !strings.Contains(view, "loaded demo/one") || strings.Contains(view, "loaded demo/two") {
		t.Errorf("wrong inventory residency for external lease:\n%s", view)
	}

	// Reattaching replaces the external row with the direct run. The lease
	// still identifies the exact set, even when the displayed name differs.
	rt.detachedRuns["session"] = DetachedSession{ID: "session", InstanceID: inst.InstanceID, ModelLabel: "other-label"}
	instances = rt.ListInstances(ctx)
	if len(instances) != 1 || instances[0].Source != "tui-run" {
		t.Fatalf("expected one direct run, got %+v", instances)
	}
	m.Update(instancesMsg{instances: instances})
	if view := m.viewModels(); !strings.Contains(view, "loaded demo/one") {
		t.Errorf("missing direct run in inventory:\n%s", view)
	}
	if err := svc.stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Leases[0].State = "starting"
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	m.Update(instancesMsg{instances: rt.ListInstances(ctx)})
	if len(m.readyDirectRuns()) != 0 {
		t.Error("non-ready detached lease appeared in cluster ready models")
	}
	if view := m.viewModels(); strings.Contains(view, "loaded demo/one") {
		t.Errorf("stale inventory residency:\n%s", view)
	}
}

func TestManualRefreshClearsExitedRuns(t *testing.T) {
	for _, tab := range []Tab{TabDashboard, TabModels} {
		m := newTestModel(t, tab)
		m.dash.cluster = tab == TabDashboard
		m.instances = []InstanceInfo{{Source: "tui-run", State: "ready", ModelSetDigest: "exited"}}
		_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyF5})
		drainTUICmds(t, m, cmd)
		if len(m.instances) != 0 {
			t.Errorf("tab %v kept an exited run after F5", tab)
		}
	}
}

// TestDashboardInstanceDetailsRendersAndClampsHeight verifies the Instance
// Details pane under Instances displays readable model/engine names and
// stays within the terminal height budget on both wide and narrow terminals.
func TestDashboardInstanceDetailsRendersAndClampsHeight(t *testing.T) {
	for _, tc := range []struct {
		name   string
		width  int
		height int
	}{
		{"wide", 120, 30},
		{"narrow", 80, 24},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newTestModel(t, TabDashboard)
			updated, _ := m.Update(tea.WindowSizeMsg{Width: tc.width, Height: tc.height})
			m = updated.(*Model)
			m.instances = []InstanceInfo{{
				InstanceID:  "abcdef123456-9876543210ab-1",
				Source:      "external",
				State:       "ready",
				PID:         4242,
				ModelLabel:  "qwen4-35b-a3b",
				EngineLabel: "llamAmpere/cuda12",
				Endpoint:    "127.0.0.1:18080",
				CreatedAt:   "2026-12-21T14:30:00Z",
				Managed:     true,
			}}

			view := m.View()
			if !strings.Contains(view, "Instance Details") {
				t.Errorf("%s: missing Instance Details pane", tc.name)
			}
			if !strings.Contains(view, "qwen4-35b-a3b") {
				t.Errorf("%s: missing readable model name in dashboard view", tc.name)
			}
			if !strings.Contains(view, "llamAmpere/cuda12") {
				t.Errorf("%s: missing readable engine name in dashboard view", tc.name)
			}
			lines := strings.Split(view, "\n")
			if len(lines) > tc.height+1 {
				t.Errorf("%s: rendered %d lines, exceeds terminal height %d (vertical overflow)", tc.name, len(lines), tc.height)
			}
		})
	}
}

// TestLogsPreviewShowsModelAndEngine verifies that the Logs tab preview pane
// explicitly shows model and engine names and that filtering matches them.
func TestLogsPreviewShowsModelAndEngine(t *testing.T) {
	m := newTestModel(t, TabLogs)
	updated, _ := m.Update(tea.WindowSizeMsg{Width: 140, Height: 30})
	m = updated.(*Model)

	m.logs.entries = []LogEntry{
		{
			ID:         "abcdef123456-9876543210ab-1",
			Active:     true,
			WriterPID:  4242,
			WriterProc: "llama-server",
			Source:     "qwen4-35b-a3b · llamAmpere/cuda12",
			ModelName:  "qwen4-35b-a3b",
			EngineName: "llamAmpere/cuda12",
			Size:       2048,
			ModTime:    time.Now(),
		},
		{
			ID:      "tui-serve-123456",
			Active:  true,
			Source:  "router server",
			Size:    512,
			ModTime: time.Now(),
		},
	}
	m.logs.previewID = m.logs.entries[0].ID
	m.logs.previewContent = "server listening on 127.0.0.1:18080\n"

	view := m.View()
	if !strings.Contains(view, "model: qwen4-35b-a3b · engine: llamAmpere/cuda12") {
		t.Errorf("logs preview banner missing explicit model/engine line:\n%s", view)
	}

	// Filtering by engine variant matches only the engine log.
	m.logs.filter = "cuda12"
	filtered := m.filteredLogEntries()
	if len(filtered) != 1 || filtered[0].ID != "abcdef123456-9876543210ab-1" {
		t.Errorf("filteredLogEntries(cuda12) = %+v, want 1 matching engine log", filtered)
	}
}

// TestDashboardQKeyQuits verifies that pressing 'q' on the Dashboard tab
// quits immediately when idle, still quits after switching from a tab with an
// open inline filter, and detaches/quits cleanly on a second 'q' when a
// detached server is running.
func TestDashboardQKeyQuits(t *testing.T) {
	// 1. Idle Dashboard: 'q' quits immediately.
	m := newTestModel(t, TabDashboard)
	updated, cmd := m.Update(key('q'))
	m = updated.(*Model)
	if !m.quitting || cmd == nil {
		t.Fatalf("idle dashboard 'q': quitting=%v cmd=%v, want true + tea.Quit", m.quitting, cmd != nil)
	}

	// 2. Switching from a filtered tab to Dashboard clears inputMode so 'q' quits.
	m2 := newTestModel(t, TabLogs)
	m2.inputMode = "filter logs"
	m2.setTab(TabDashboard)
	if m2.inputMode != "" {
		t.Fatalf("setTab(TabDashboard) left inputMode=%q", m2.inputMode)
	}
	updated2, cmd2 := m2.Update(key('q'))
	m2 = updated2.(*Model)
	if !m2.quitting || cmd2 == nil {
		t.Fatalf("dashboard 'q' after tab switch: quitting=%v cmd=%v, want true + tea.Quit", m2.quitting, cmd2 != nil)
	}

	// 3. Active detached server: first 'q' opens quitModal, second 'q' detaches & quits.
	m3 := newTestModel(t, TabDashboard)
	m3.rt.mu.Lock()
	m3.rt.serverRunning = true
	m3.rt.detachedServer = &DetachedSession{ID: "srv-1", Kind: SessionKindServe, PID: os.Getpid(), Address: "127.0.0.1:18080"}
	m3.rt.mu.Unlock()
	updated3, _ := m3.Update(key('q'))
	m3 = updated3.(*Model)
	if _, ok := m3.modal.(*quitModal); !ok {
		t.Fatalf("active dashboard first 'q': modal=%T, want *quitModal", m3.modal)
	}
	updated3, cmd3 := m3.Update(key('q'))
	m3 = updated3.(*Model)
	if !m3.quitting || !m3.Detached() || cmd3 == nil {
		t.Fatalf("active dashboard second 'q': quitting=%v detached=%v cmd=%v, want true/true/tea.Quit", m3.quitting, m3.Detached(), cmd3 != nil)
	}
}
