package tui

import (
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestRecipeRefreshIgnoresLateFilterResults(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.svc.prober = &hwdetect.Prober{ReadFile: os.ReadFile, Runner: &recoveringBadgeRunner{}}
	m.engines.view = 1
	_, prebuilt := m.Update(key('m'))
	_, build := m.Update(key('m'))
	drainTUICmds(t, m, build)
	drainTUICmds(t, m, prebuilt)
	if m.statusIsErr || m.engines.modeFilter != ModeBuild || len(m.engines.recipes) == 0 {
		t.Fatalf("expected build recipes, got %d rows: %s", len(m.engines.recipes), m.statusMsg)
	}
	for _, recipe := range m.engines.recipes {
		if recipe.Entry.Mode != ModeBuild {
			t.Fatal("older prebuilt results replaced the current build filter")
		}
	}
}

func TestEngineViewRefreshesAfterSessionEdits(t *testing.T) {
	m := newTestModel(t, TabEngines)
	stale := m.refreshEngines()()
	submit := func(label, value string) {
		t.Helper()
		f := m.modal.(*formModal)
		f.findField(label).input.SetValue(value)
		cmd, ok := f.submitForm(m)
		if !ok {
			t.Fatal("edit rejected")
		}
		m.modal = nil
		drainTUICmds(t, m, cmd)
		if !m.engines.loaded || m.statusIsErr || !strings.Contains(m.engines.registryStatus, "experimental") {
			t.Fatalf("engine list did not refresh after %s: %q, %q", label, m.engines.registryStatus, m.statusMsg)
		}
	}
	m.openRegistryOverrideForm()
	submit("channel", store.ChannelExperimental)
	m.Update(stale)
	if !strings.Contains(m.engines.registryStatus, "experimental") {
		t.Fatal("a delayed registry read replaced the current channel")
	}
	m.engines.loaded = false
	m.openPathsForm()
	submit("state_dir", t.TempDir())
}

func TestEngineRegistryActions(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		switch r.URL.Path {
		case "/stable/snapshot.json", "/stable/snapshot.json.minisig":
			http.ServeFile(w, r, "../../testdata/registry/valid/stable-snapshot-1.json"+strings.TrimPrefix(r.URL.Path, "/stable/snapshot.json"))
		default:
			t.Errorf("unexpected download %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	m := newTestModel(t, TabEngines)
	m.width = 80
	m.svc.cfg.AllowInsecureLoopback = true
	m.svc.SetRegistryOverrides(srv.URL, "stable", []string{"../../testdata/registry/test-signing.pub"})
	now := time.Date(2026, 12, 21, 0, 0, 0, 0, time.UTC)
	m.svc.registryClock = func() time.Time { return now }
	if err := m.svc.Stores().EngineInventory().Update(t.Context(), func(doc *store.EngineInventoryDoc) error {
		for variant, version := range map[string]string{"cpu-avx2": "b13449", "cpu-generic": "b13448"} {
			doc.Installs[variant] = store.EngineInstall{Name: "llama.cpp", Variant: variant, Digest: variant, UpstreamVersion: version, Version: version + "-r1", RecipeRevision: 1, Origin: "registry"}
		}
		doc.Pointers["llama.cpp/cpu-generic"] = store.EnginePointer{PinnedDigest: "cpu-generic"}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	run := func(cmd tea.Cmd) {
		t.Helper()
		for cmd != nil {
			_, cmd = m.Update(cmd())
		}
		if m.statusIsErr {
			t.Fatal(m.statusMsg)
		}
	}
	run(m.refreshEngines())
	if hits.Load() != 0 || !strings.Contains(m.viewEngines(), "no cached registry") {
		t.Fatal(m.viewEngines())
	}
	for _, label := range []string{"Check", "Update", "Update all", "Menu"} {
		if !strings.Contains(m.viewButtonBar(), label) {
			t.Fatal(m.viewButtonBar())
		}
	}
	click := func(k string) tea.Cmd {
		t.Helper()
		for row, spans := range m.buttonRows() {
			for _, span := range spans {
				if span.Key == k {
					cmd, ok := m.clickButtonBar(span.startX, row)
					if !ok {
						t.Fatalf("click %s", k)
					}
					return cmd
				}
			}
		}
		t.Fatalf("missing button %s", k)
		return nil
	}
	run(click("R"))
	if hits.Load() != 2 || len(m.engines.available) != 1 || m.engines.available["llama.cpp/cpu-generic"] != "b13449-r1" || !strings.Contains(m.viewEngines(), "cached #1") {
		t.Fatal(m.viewEngines())
	}
	_, cmd := m.Update(key('r'))
	run(cmd)
	if hits.Load() != 2 {
		t.Fatal("local reload contacted registry")
	}
	click("U")
	form, ok := m.modal.(*formModal)
	if !ok || !strings.Contains(form.title, "llama.cpp/cpu-avx2") || form.findField("engine") != nil {
		t.Fatalf("selected modal = %+v", form)
	}
	_, cmd = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	run(cmd)
	if hits.Load() != 4 || !strings.Contains(m.statusMsg, "no eligible updates") {
		t.Fatal(m.statusMsg)
	}
	click("W")
	form = m.modal.(*formModal)
	if !strings.Contains(form.title, "all installed") || form.findField("engine") == nil {
		t.Fatal(form.title)
	}
	_, cmd = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	run(cmd)
	if hits.Load() != 6 || len(m.engines.installed) != 2 {
		t.Fatal("bulk update should only refresh metadata when pinned or current")
	}
	now = now.AddDate(1, 0, 0)
	run(m.refreshEngines())
	if len(m.engines.available) != 0 || !strings.Contains(m.viewEngines(), "expired") {
		t.Fatal(m.viewEngines())
	}
}

func TestUpdateSelectedNeedsAnEngine(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.Update(key('j'))
	m.Update(key('U'))
	if m.modal != nil || !m.statusIsErr {
		t.Fatal("empty selection opened bulk update")
	}
}

func TestEngineUpdateRefreshesCatalogAndRouter(t *testing.T) {
	ctx := t.Context()
	m := newTestModel(t, TabEngines)
	seedLocalModelSet(t, m, "org", "repo", strings.Repeat("a", 40), "q4_k_m", "", false, nil)
	const policy = "llama.cpp/cpu-generic"
	policies := map[string]string{"chat": "auto", "family": "llama.cpp", "local": policy}
	for id, enginePolicy := range policies {
		if err := m.svc.UpsertCatalogEntry(ctx, store.DownloadableModel{ID: id, HFRef: "hf:org/repo", Quant: "q4_k_m", EnginePolicy: enginePolicy, RouterExposed: id == "chat"}); err != nil {
			t.Fatal(err)
		}
	}
	activate := func(version string) store.EngineInstall {
		digest := fmt.Sprintf("%x", sha256.Sum256([]byte(version)))
		in := store.EngineInstall{
			Name: "llama.cpp", Variant: "cpu-generic", Digest: digest, Version: version + "-r1", UpstreamVersion: version, RecipeRevision: 1,
			Adapter: "llama-server", AdapterVersion: 1, Executable: "llama-server", ExecutableSHA256: digest, InstallDir: t.TempDir(),
			Origin: "registry", Backend: "cpu", Linkage: "fully-static",
		}
		if err := os.WriteFile(filepath.Join(in.InstallDir, in.Executable), []byte(version), 0755); err != nil {
			t.Fatal(err)
		}
		if err := m.svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
			doc.Installs[digest] = in
			doc.Pointers[policy] = store.EnginePointer{ActiveDigest: digest, PinnedDigest: digest}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		return in
	}
	old := activate("b10")
	m.Update(m.refreshCatalog()())
	if len(m.catalog.rows) != len(policies) || m.catalog.rows[0].Version != old.Version {
		t.Fatalf("initial catalog: %+v", m.catalog.rows)
	}
	port := 0
	if err := m.rt.StartServer(ctx, ServerStartOpts{Host: "127.0.0.1", Port: &port}); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = m.rt.StopServer(ctx) }()
	// The refreshed snapshot still advertises a removed variant that
	// sorts ahead of the installed one in automatic selection.
	host, err := m.svc.DetectHardware(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.svc.Stores().EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		doc.Channels["stable"] = store.ChannelState{LastSnapshot: 1, Expires: time.Now().Add(time.Hour).UTC().Format(time.RFC3339), Artifacts: []store.RegistryArtifact{
			{Name: "llama.cpp", Variant: "cpu-baseline", Mode: store.ModePrebuilt, Backend: "cpu", Linkage: "fully-static", UpstreamVersion: "b10", SHA256: strings.Repeat("c", 64), OS: host.OS, Arch: host.Arch, Formats: []string{"gguf"}},
		}}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	next := activate("b11")
	var run func(tea.Cmd)
	run = func(cmd tea.Cmd) {
		if cmd == nil {
			return
		}
		msg := cmd()
		if batch, ok := msg.(tea.BatchMsg); ok {
			for _, child := range batch {
				run(child)
			}
			return
		}
		_, nextCmd := m.Update(msg)
		run(nextCmd)
	}
	run(m.finishEngineUpdate([]store.EngineInstall{next}, nil))
	if m.statusIsErr {
		t.Fatal(m.statusMsg)
	}
	for _, row := range m.catalog.rows {
		if row.Engine != policy || row.Version != next.Version || row.Model.EnginePolicy != policies[row.Model.ID] {
			t.Fatalf("catalog after update: %+v", row)
		}
	}
	if !strings.Contains(m.viewCatalog(), next.Version) {
		t.Fatal(m.viewCatalog())
	}
	if got := m.rt.rt.MetricsSnapshot(); got.CatalogReloadsTotal != 1 || got.CatalogModelsProvisioned != 1 {
		t.Fatalf("router after update: %+v", got)
	}
}

func TestCatalogAfterLastEngineDeleted(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	ctx := t.Context()
	seedLocalModelSet(t, m, "org", "repo", strings.Repeat("a", 40), "q4_k_m", "", false, nil)
	const policy = "llama.cpp/prebuilt-cpu"
	if err := m.svc.UpsertCatalogEntry(ctx, store.DownloadableModel{ID: "chat", HFRef: "hf:org/repo", Quant: "q4_k_m", EnginePolicy: policy}); err != nil {
		t.Fatal(err)
	}
	if err := m.svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Installs["old"] = store.EngineInstall{Name: "llama.cpp", Variant: "prebuilt-cpu", Digest: "old", Origin: "registry"}
		doc.Pointers[policy] = store.EnginePointer{ActiveDigest: "old"}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	m.Update(m.refreshEngines()())
	if _, err := m.svc.RemoveEngine(ctx, "old", true); err != nil {
		t.Fatal(err)
	}
	if opts, _ := m.catalogEnginePolicyOptions("auto"); len(opts) != 1 {
		t.Fatalf("stale engine offered: %v", opts)
	}
	rows, err := m.svc.ListCatalog(ctx)
	if err != nil || len(rows) != 1 || !strings.Contains(rows[0].Status, "Choose engine") || !strings.Contains(rows[0].Status, policy) {
		t.Fatalf("rows = %+v, error = %v", rows, err)
	}
}

func TestEngineActionRows(t *testing.T) {
	for _, view := range []int{0, 1} {
		m := newTestModel(t, TabEngines)
		m.engines.view = view
		for i := range 30 {
			name := fmt.Sprintf("engine%02d", i)
			m.engines.installed = append(m.engines.installed, installer.InstalledView{Install: store.EngineInstall{Name: name, Variant: "cpu"}})
			m.engines.recipes = append(m.engines.recipes, RecipeView{Entry: installer.RecipeEntry{Name: name, Variant: "cpu"}})
		}
		for _, width := range []int{80, 100, 140, 64} {
			m.Update(tea.WindowSizeMsg{Width: width, Height: 24})
			frame := m.View()
			lines := strings.Split(frame, "\n")
			if len(lines) != 24 || lines[23] != m.viewFooter() {
				t.Fatalf("wrong footer position at width %d: %s", width, frame)
			}
			rows := m.buttonRows()
			if len(rows) != 2 || len(rows[1]) == 0 {
				t.Fatal("expected two action rows")
			}
			if width >= 80 && len(rows[0])+len(rows[1]) != len(m.engineActions()) {
				t.Fatalf("clipped at width %d: %s", width, m.viewButtonBar())
			}
			for i := range rows {
				if lipglossWidth(lines[2+i]) > width {
					t.Fatalf("row %d too wide: %q", i, lines[2+i])
				}
			}
			if width == 140 && view == 0 {
				for _, label := range []string{"Check registry", "Update selected", "Update all", "Actions"} {
					if !strings.Contains(lines[2], label) {
						t.Fatalf("missing %q on wide terminal: %s", label, lines[2])
					}
				}
			}
			if width != 80 {
				continue
			}
			y := selectedRowY(t, frame, "engine00")
			updateMouse(t, m, mousePress(4, y+2))
			if m.engines.cursor != 2 {
				t.Fatalf("clicked third engine, cursor = %d", m.engines.cursor)
			}
			m.Update(tea.KeyMsg{Type: tea.KeyPgDown})
			if m.engines.cursor != 13 {
				t.Fatalf("page down cursor = %d", m.engines.cursor)
			}
			selectedRowY(t, m.View(), "engine13")
			label := "Del"
			if view == 1 {
				label = "Details"
			}
			x := strings.Index(ansiSGR.ReplaceAllString(lines[3], ""), label)
			if x < 0 {
				t.Fatalf("missing %s in %s", label, lines[3])
			}
			updateMouse(t, m, mousePress(x, 3))
			if view == 0 {
				if _, ok := m.modal.(*confirmModal); !ok {
					t.Fatalf("delete opened %T", m.modal)
				}
			} else if _, ok := m.modal.(*viewerModal); !ok {
				t.Fatalf("details opened %T", m.modal)
			}
			m.modal = nil
		}
	}
}

func TestCatalogShowsInstalledVersionWhenVulkanProbeUnavailable(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	m := newTestModel(t, TabCatalog)
	ctx := t.Context()
	host, err := m.svc.DetectHardware(ctx)
	if err != nil {
		t.Fatal(err)
	}
	seedLocalModelSet(t, m, "org", "repo", strings.Repeat("a", 40), "q4_k_m", "", false, nil)
	const policy = "llama.cpp/prebuilt-vulkan"
	if err := m.svc.UpsertCatalogEntry(ctx, store.DownloadableModel{ID: "chat", HFRef: "hf:org/repo", Quant: "q4_k_m", EnginePolicy: policy}); err != nil {
		t.Fatal(err)
	}
	digest := strings.Repeat("b", 64)
	if err := m.svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Installs[digest] = store.EngineInstall{Name: "llama.cpp", Variant: "prebuilt-vulkan", Backend: "vulkan", Digest: digest, Version: "b12-r1", Origin: "registry"}
		doc.Pointers[policy] = store.EnginePointer{ActiveDigest: digest}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := m.svc.Stores().EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		doc.Channels["stable"] = store.ChannelState{LastSnapshot: 1, Expires: time.Now().Add(time.Hour).UTC().Format(time.RFC3339), Artifacts: []store.RegistryArtifact{
			{Name: "llama.cpp", Variant: "prebuilt-vulkan", Mode: store.ModePrebuilt, Backend: "vulkan", SHA256: digest, OS: host.OS, Arch: host.Arch, Formats: []string{"gguf"}},
		}}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	m.Update(m.refreshCatalog()())
	row, ok := m.selectedCatalogRow()
	if !ok || row.Provisioned || row.Version != "b12-r1" || !strings.HasPrefix(row.Status, "Vulkan check") || !strings.Contains(row.Status, "vulkaninfo") {
		t.Fatalf("catalog row: %+v, status %s", row, m.statusMsg)
	}
}

func TestEngineFilter(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.width, m.height = 80, 24
	for _, name := range []string{"other", "llama-one", "unrelated", "llama-two"} {
		m.engines.installed = append(m.engines.installed, installer.InstalledView{Install: store.EngineInstall{Name: name, Variant: "cpu"}})
		m.engines.recipes = append(m.engines.recipes, RecipeView{Entry: installer.RecipeEntry{Name: name, Variant: "cuda"}})
	}
	m.Update(key('G'))
	m.Update(key('/'))
	m.Update(key([]rune("LLama")...))
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.tableRowCount() != 2 || m.engines.cursor != 0 || len(m.engines.installed) != 4 {
		t.Fatal("filter should select the first match and preserve inventory")
	}
	frame := m.View()
	if !strings.Contains(frame, "filter: LLama") || strings.Contains(frame, "unrelated") {
		t.Fatalf("unexpected filtered frame:\n%s", frame)
	}
	y := selectedRowY(t, frame, "llama-one")
	updateMouse(t, m, mousePress(4, y+1))
	if v, ok := m.selectedEngine(); !ok || v.Install.Name != "llama-two" {
		t.Fatalf("wrong filtered selection: %+v", v)
	}
	m.Update(key('v'))
	defer m.jobs.CancelAll()
	m.Update(key('G'))
	m.Update(key('j'))
	if v, ok := m.selectedRecipe(); !ok || v.Entry.Name != "llama-two" || m.tableRowCount() != 2 {
		t.Fatalf("wrong filtered recipe: %+v", v)
	}
	m.Update(key('/'))
	if m.input.Value() != "LLama" {
		t.Fatal("missing existing filter")
	}
	m.input.SetValue("no-matches")
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if _, ok := m.selectedRecipe(); ok || m.tableRowCount() != 0 {
		t.Fatal("empty results must not select a hidden recipe")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.tableRowCount() != 4 || m.engines.cursor != 0 {
		t.Fatal("Esc did not restore all recipes")
	}
}

func TestRegistryCompanionProgress(t *testing.T) {
	a := store.RegistryArtifact{Size: 100, Companions: []store.CompanionArchive{{Size: 300}}}
	var pct float64
	progress := registryProgress(a, downloadEmitter(func(phase, detail string, p float64, done, total int64) {
		pct = p
		if total != 400 {
			t.Errorf("total=%d", total)
		}
	}))
	progress(download.ProgressEvent{Phase: download.PhaseComplete, BytesTransferred: 100, TotalBytes: 100})
	if pct != 25 {
		t.Fatalf("after main archive: %v", pct)
	}
	progress(download.ProgressEvent{Phase: download.PhaseDownloading, BytesTransferred: 100, TotalBytes: 300})
	if pct != 50 {
		t.Fatalf("during companion: %v", pct)
	}
}
