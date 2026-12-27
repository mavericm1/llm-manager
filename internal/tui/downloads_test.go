package tui

// Hermetic tests for the Downloads tab: tab routing, action buttons, the
// key handlers over the three row kinds (active pull jobs, interrupted
// partials, recent completions), the job cancel/pause semantics and the
// read-only revision check against a stubbed Hub.

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

func newDownloadsTestModel(t *testing.T) *Model {
	t.Helper()
	m := newTestModel(t, TabHub)
	m.SetHubDownloadsView(true)
	return m
}

func TestHubMirrorSurvivesUnrelatedSettingsSave(t *testing.T) {
	t.Setenv(aliases.EnvHFEndpoint, "https://mirror.example")
	m := newDownloadsTestModel(t)
	cfg := m.svc.GetConfig()
	cfg.Download.Concurrent = 2
	if err := m.svc.SaveConfig(&cfg); err != nil {
		t.Fatal(err)
	}
	if err := m.svc.ReloadConfig(); err != nil {
		t.Fatal(err)
	}
	hub, err := m.svc.HubClient()
	if err != nil || hub.BaseURL != "https://mirror.example" {
		t.Fatalf("missing mirror after save: %v", err)
	}
	if view := m.viewConfig(); !strings.Contains(view, "from HF_ENDPOINT") || strings.Contains(view, "mirror.example") {
		t.Fatal("config should identify the environment override without printing its value")
	}
	t.Setenv(aliases.EnvHFEndpoint, "")
	hub, err = m.svc.HubClient()
	if err != nil || hub.BaseURL != aliases.DefaultHubBaseURL {
		t.Fatalf("environment override persisted to disk: %v", err)
	}
}

func TestInvalidHubMirrorKeepsLocalModelsAvailable(t *testing.T) {
	t.Setenv(aliases.EnvHFEndpoint, "http://invalid.example")
	m := newDownloadsTestModel(t)
	if _, err := m.svc.ListModels(t.Context()); err != nil {
		t.Fatalf("listing local models should not need the Hub: %v", err)
	}
	if _, err := m.svc.PullModel(t.Context(), "hf:org/story:Q4_0", PullOpts{}); err == nil || !strings.Contains(err.Error(), "HF_ENDPOINT") {
		t.Fatalf("pull should report the invalid mirror: %v", err)
	}
}

func TestTabFromNameDownloads(t *testing.T) {
	tab, ok := TabFromName("downloads")
	if !ok || tab != TabHub || !TabWantsDownloadsView("downloads") {
		t.Fatalf("TabFromName(downloads) = (%v, %v, wants=%v), want (TabHub, true, true)",
			tab, ok, TabWantsDownloadsView("downloads"))
	}
	// Pressing D on Hub opens the Downloads sub-tab; Esc returns to Hub.
	m := newTestModel(t, TabHub)
	updated, _ := m.Update(key('D'))
	m = updated.(*Model)
	if !m.hub.inDownloads {
		t.Fatal("pressing D in Hub did not open Downloads sub-tab")
	}
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m = updated.(*Model)
	if m.hub.inDownloads {
		t.Fatal("pressing Esc in Hub Downloads did not return to Hub")
	}
}

func TestDownloadsTabButtons(t *testing.T) {
	m := newDownloadsTestModel(t)
	m.width = 140
	keys := map[string]bool{}
	for _, b := range tabButtons(m) {
		keys[b.Key] = true
	}
	for _, k := range []string{"esc", "p", "x", " ", "enter", "D", "U", "u", "/", "r", "d"} {
		if !keys[k] {
			t.Errorf("downloads action bar missing the %q button", k)
		}
	}
	// Clicking [/ Filter] dispatches the exact "/" key path.
	spans := layoutButtonBar(tabButtons(m), m.width, 0)
	var filter buttonSpan
	for _, s := range spans {
		if s.Key == "/" {
			filter = s
		}
	}
	if filter.Label == "" {
		t.Fatal("no [/ Filter] button span")
	}
	m = updateMouse(t, m, mousePress((filter.startX+filter.endX)/2, 2))
	if m.inputMode != "filter downloads" {
		t.Errorf("click [/ Filter] set inputMode = %q, want %q", m.inputMode, "filter downloads")
	}
}

// seedDownloads fills the tab with one partial and one recent history row.
func seedDownloads(m *Model) {
	m.downloads.loaded = true
	m.downloads.partials = []PartialTransfer{{
		PartialPath:  filepath.Join(m.svc.effPaths().ModelsDir(), "testorg", "testrepo", strings.Repeat("c", 40), "model.gguf.partial"),
		DestPath:     filepath.Join(m.svc.effPaths().ModelsDir(), "testorg", "testrepo", strings.Repeat("c", 40), "model.gguf"),
		Size:         2048,
		Age:          5 * time.Minute,
		ExpectedSize: 4096,
	}}
	m.downloads.recent = []downloadHistory{{
		Ref:     "hf:org/repo",
		Display: "org/repo",
		At:      time.Now(),
	}}
}

func TestDownloadsKeyRouting(t *testing.T) {
	m := newDownloadsTestModel(t)
	seedDownloads(m)

	// Two rows: the partial first, then the recent completion.
	if rows := m.downloadsRows(); len(rows) != 2 {
		t.Fatalf("rows = %d, want 2", len(rows))
	}
	m.Update(key('j'))
	if m.downloads.cursor != 1 {
		t.Errorf("j: cursor = %d, want 1", m.downloads.cursor)
	}
	m.Update(key('k'))
	if m.downloads.cursor != 0 {
		t.Errorf("k: cursor = %d, want 0", m.downloads.cursor)
	}
	m.Update(key('G'))
	if m.downloads.cursor != 1 {
		t.Errorf("G: cursor = %d, want 1", m.downloads.cursor)
	}
	m.Update(key('g'))
	if m.downloads.cursor != 0 {
		t.Errorf("g: cursor = %d, want 0", m.downloads.cursor)
	}

	// The inline filter narrows the combined table (submitFilter path).
	m.Update(key('/'))
	if m.inputMode != "filter downloads" {
		t.Fatalf("'/' did not open the filter (inputMode = %q)", m.inputMode)
	}
	for _, r := range "org" {
		m.Update(key(r))
	}
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(*Model)
	if m.downloads.filter != "org" {
		t.Errorf("filter = %q, want org", m.downloads.filter)
	}
	if got := len(m.downloadsRows()); got != 2 {
		t.Errorf("filter org: %d rows, want 2 (both mention org)", got)
	}
	// Esc clears the filter (clearActiveFilter path).
	_, cleared := m.clearActiveFilter()
	if !cleared || m.downloads.filter != "" {
		t.Error("Esc did not clear the downloads filter")
	}

	// Enter opens the detail viewer (bytes / resumed-from / bookkeeping).
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(*Model)
	vm, ok := m.modal.(*viewerModal)
	if !ok {
		t.Fatalf("Enter opened %T, want *viewerModal", m.modal)
	}
	for _, needle := range []string{"partial:", "size:", "bookkeeping:", "dest:"} {
		if !strings.Contains(vm.text, needle) {
			t.Errorf("detail viewer missing %q (text: %q)", needle, vm.text)
		}
	}
	m.modal = nil

	// x / space / D on a partial row: x and space are refused (they apply
	// to active downloads), D opens the discard confirm.
	m.Update(key('x'))
	if !m.statusIsErr || !strings.Contains(m.statusMsg, "active") {
		t.Errorf("x on a partial: status = %q (err)", m.statusMsg)
	}
	m.Update(key(' '))
	if !m.statusIsErr {
		t.Errorf("space on a partial: status = %q, want an error", m.statusMsg)
	}
	updated, _ = m.Update(key('D'))
	m = updated.(*Model)
	if _, ok := m.modal.(*confirmModal); !ok {
		t.Fatalf("D on a partial opened %T, want *confirmModal", m.modal)
	}
	m.modal = nil

	// d removes the finished recent row (files untouched).
	m.Update(key('G'))
	updated, _ = m.Update(key('d'))
	m = updated.(*Model)
	if len(m.downloads.recent) != 0 {
		t.Errorf("d did not remove the recent row: %+v", m.downloads.recent)
	}
	if got := len(m.downloadsRows()); got != 1 {
		t.Errorf("rows after d = %d, want 1", got)
	}

	// u runs the read-only update check (no pinned local sets here: the
	// report says so) through the job pipeline.
	_, cmd := m.Update(key('u'))
	if cmd == nil {
		t.Fatal("'u' returned no command")
	}
	m.Update(cmd()) // jobResult → handler opens the report viewer
	if vm, ok := m.modal.(*viewerModal); !ok {
		t.Fatalf("'u' modal = %T, want *viewerModal", m.modal)
	} else if !strings.Contains(vm.text, "No local models pinned") {
		t.Errorf("update check report = %q", vm.text)
	}
}

// startBlockingPullJob starts a real "pull …" job that blocks until its
// context is cancelled and returns its terminal result on a channel.
func startBlockingPullJob(m *Model, ref string) (int, chan jobResult) {
	id, cmd := m.jobs.start("pull "+ref, func(ctx context.Context, emit jobEmitter) (any, error) {
		emit("download", "model.gguf", 50, 512, 1024)
		<-ctx.Done()
		return nil, ctx.Err()
	})
	done := make(chan jobResult, 1)
	go func() { done <- cmd().(jobResult) }()
	return id, done
}

func TestDownloadsActiveJobStopAndPause(t *testing.T) {
	m := newDownloadsTestModel(t)

	// An active pull job with NO registered transfer: space cancels it with
	// the resume note (re-pulling resumes from the .partial).
	id1, done1 := startBlockingPullJob(m, "hf:org/nopausetransfer")
	rows := m.downloadsRows()
	if len(rows) != 1 || rows[0].Kind != downloadKindActive || rows[0].JobID != id1 {
		t.Fatalf("rows = %+v, want one active row for job %d", rows, id1)
	}
	m.Update(key(' '))
	select {
	case res := <-done1:
		if res.Err == nil {
			t.Error("canceled pull job returned no error")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("space did not cancel the unregistered pull job")
	}
	if !strings.Contains(m.statusMsg, "re-pull") {
		t.Errorf("status = %q, want the re-pull resume note", m.statusMsg)
	}

	// An active pull job WITH a registered tracker transfer: space pauses
	// and unpauses it through the tracker.
	id2, done2 := startBlockingPullJob(m, "hf:org/pausable")
	if rows := m.downloadsRows(); len(rows) != 1 || rows[0].JobID != id2 {
		t.Fatalf("rows = %+v, want one active row for job %d", rows, id2)
	}
	tr := m.svc.DownloadTracker()
	trID := tr.Register(download.TransferMeta{DestPath: "/tmp/pausable.gguf", Label: "hf:org/pausable"})
	m.Update(key(' '))
	if info, ok := tr.FindByLabel("hf:org/pausable"); !ok || !info.Paused {
		t.Fatalf("space did not pause the transfer: %+v", info)
	}
	if !strings.Contains(m.statusMsg, "paused") {
		t.Errorf("status = %q, want the paused note", m.statusMsg)
	}
	m.Update(key(' '))
	if info, _ := tr.FindByLabel("hf:org/pausable"); info.Paused {
		t.Error("second space did not unpause the transfer")
	}
	tr.Unregister(trID)

	// x cancels the job through jobRunner.Cancel.
	m.Update(key('G')) // newest active job first: G lands on it
	m.Update(key('g'))
	_, _ = m.Update(key('x'))
	select {
	case res := <-done2:
		if res.Err == nil {
			t.Error("x-canceled pull job returned no error")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("x did not cancel the pull job")
	}
	if !strings.Contains(m.statusMsg, "stopped") {
		t.Errorf("status = %q, want the stopped note", m.statusMsg)
	}
}

func TestCheckModelUpdatesStubHub(t *testing.T) {
	const localSHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	const newerSHA = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

	// Stub Hub: testorg/newer-repo moved past the local pin;
	// testorg/same-repo did not.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/models/testorg/newer-repo/revision/main":
			_, _ = w.Write([]byte(`{"sha":"` + newerSHA + `"}`))
		case "/api/models/testorg/newer-repo/tree/" + newerSHA:
			_, _ = w.Write([]byte(`[{"type":"file","path":"model-Q4_K_M.gguf","size":10}]`))
		case "/api/models/testorg/same-repo/revision/main":
			_, _ = w.Write([]byte(`{"sha":"` + localSHA + `"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	cfgDoc := config.DefaultConfig()
	cfgDoc.Download.HFEndpoint = srv.URL
	svc, err := NewService(ServiceConfig{Paths: config.PathsFromRoot(t.TempDir()), Config: cfgDoc})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	ctx := context.Background()

	seedSet := func(org, repo, rev, quant string) {
		// Unique member paths per set: the set digest is derived from the
		// members, so identical members would collide in the inventory map.
		members := []store.FileMember{{Role: "primary", RelativePath: org + "/" + repo + "/model.gguf", Size: 10, SHA256: strings.Repeat("ab", 32)}}
		digest, derr := store.ComputeSetDigest(members)
		if derr != nil {
			t.Fatalf("ComputeSetDigest: %v", derr)
		}
		set := store.ModelSet{
			SetDigest: digest, Source: "hf:" + org + "/" + repo, Org: org, Repo: repo,
			Revision: rev, Quant: quant, Format: "gguf", Origin: store.OriginHub,
			Members: members,
		}
		if uerr := svc.Stores().ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
			d.Sets[digest] = set
			return nil
		}); uerr != nil {
			t.Fatalf("seed inventory: %v", uerr)
		}
	}
	seedSet("testorg", "newer-repo", localSHA, "Q4_K_M")
	seedSet("testorg", "same-repo", localSHA, "Q8_0")
	// A non-Hub set is never checked.
	seedSet("localorg", "ignored", "", "")

	reports, err := svc.CheckModelUpdates(ctx)
	if err != nil {
		t.Fatalf("CheckModelUpdates: %v", err)
	}
	if len(reports) != 2 {
		t.Fatalf("reports = %d, want 2 (the local set is excluded)", len(reports))
	}
	byRepo := map[string]ModelUpdateReport{}
	for _, r := range reports {
		byRepo[r.Repo] = r
	}
	newer := byRepo["newer-repo"]
	if !newer.Newer || newer.LocalRev != localSHA[:12] || newer.RemoteRev != newerSHA[:12] {
		t.Errorf("newer-repo report = %+v", newer)
	}
	if same := byRepo["same-repo"]; same.Newer || same.LocalRev != same.RemoteRev {
		t.Errorf("same-repo report = %+v, want up to date", same)
	}

	// The report explains how to update (never automatically).
	text := formatModelUpdateReports(reports)
	if !strings.Contains(text, "NEWER") || !strings.Contains(text, "Press p") ||
		newer.PullRef != "hf:testorg/newer-repo:Q4_K_M@"+newerSHA {
		t.Errorf("report text = %q", text)
	}
}

func TestListPartialTransfersAndDiscard(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	svc, err := NewService(ServiceConfig{Paths: paths})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	rev := strings.Repeat("c", 40)
	modelDir := filepath.Join(paths.ModelsDir(), "testorg", "testrepo", rev)
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(modelDir, "model.gguf")
	partial := dest + ".partial"
	if err := os.WriteFile(partial, []byte("0123456789"), 0o644); err != nil {
		t.Fatal(err)
	}
	// The resume bookkeeping entry (keyed by the SHA-256 of the dest path).
	bkPath := bookkeepingPathFor(paths.DownloadsCacheDir(), dest)
	if err := os.MkdirAll(filepath.Dir(bkPath), 0o755); err != nil {
		t.Fatal(err)
	}
	bkDoc := `{"expected_sha256":"` + strings.Repeat("d", 64) + `","expected_size":4096,"dest_path":"` + dest + `"}`
	if err := os.WriteFile(bkPath, []byte(bkDoc), 0o644); err != nil {
		t.Fatal(err)
	}

	list, err := svc.ListPartialTransfers()
	if err != nil {
		t.Fatalf("ListPartialTransfers: %v", err)
	}
	if len(list) != 1 {
		t.Fatalf("partials = %d, want 1", len(list))
	}
	pt := list[0]
	if pt.PartialPath != partial || pt.DestPath != dest || pt.Size != 10 {
		t.Errorf("partial = %+v", pt)
	}
	if pt.BookkeepingPath != bkPath || pt.ExpectedSize != 4096 {
		t.Errorf("bookkeeping join = %q / %d", pt.BookkeepingPath, pt.ExpectedSize)
	}
	if org, repo, gotRev := partialOrgRepoRev(paths.ModelsDir(), dest); org != "testorg" || repo != "testrepo" || gotRev != rev {
		t.Errorf("partialOrgRepoRev = %q/%q@%q, want testorg/testrepo@%q", org, repo, gotRev, rev)
	}

	// Discard refuses paths outside the model store and non-partials.
	if err := svc.DiscardPartialTransfer(filepath.Join(t.TempDir(), "x.partial")); err == nil {
		t.Error("DiscardPartialTransfer accepted a path outside the store")
	}
	if err := svc.DiscardPartialTransfer(filepath.Join(modelDir, "model.gguf")); err == nil {
		t.Error("DiscardPartialTransfer accepted a non-.partial path")
	}

	// Discard deletes the .partial AND the bookkeeping entry.
	if err := svc.DiscardPartialTransfer(partial); err != nil {
		t.Fatalf("DiscardPartialTransfer: %v", err)
	}
	if _, err := os.Stat(partial); !os.IsNotExist(err) {
		t.Error("partial file survived the discard")
	}
	if _, err := os.Stat(bkPath); !os.IsNotExist(err) {
		t.Error("bookkeeping entry survived the discard")
	}
	if list, err := svc.ListPartialTransfers(); err != nil || len(list) != 0 {
		t.Errorf("partials after discard = %d (%v), want 0", len(list), err)
	}
}

func TestPartialRowDerivesRefAndHidesActiveDest(t *testing.T) {
	m := newDownloadsTestModel(t)
	rev := strings.Repeat("e", 40)
	dest := filepath.Join(m.svc.effPaths().ModelsDir(), "org", "repo", rev, "model.gguf")
	m.downloads.loaded = true
	m.downloads.partials = []PartialTransfer{{
		PartialPath: dest + ".partial",
		DestPath:    dest,
		Size:        128,
		ModifiedAt:  time.Now(),
	}}

	rows := m.downloadsRows()
	if len(rows) != 1 {
		t.Fatalf("rows = %d, want 1", len(rows))
	}
	wantRef := "hf:org/repo@" + rev
	if rows[0].Ref != wantRef {
		t.Errorf("partial row Ref = %q, want %q", rows[0].Ref, wantRef)
	}

	// Registering an active transfer for the exact same destination hides
	// the duplicate partial row until the transfer finishes/unregisters.
	trID := m.svc.DownloadTracker().Register(download.TransferMeta{
		DestPath: dest,
		Label:    wantRef,
	})
	defer m.svc.DownloadTracker().Unregister(trID)
	if got := m.downloadsRows(); len(got) != 0 {
		t.Errorf("rows while dest is actively tracked = %d, want 0", len(got))
	}
}

func TestHubMultiMMProjPicker(t *testing.T) {
	m := newTestModel(t, TabHub)
	projectors := []aliases.ProjectorSummary{
		{Filename: "mmproj-BF16.gguf", RelativePath: "mmproj-BF16.gguf", Size: 1024 * 1024 * 500},
		{Filename: "mmproj-F16.gguf", RelativePath: "mmproj-F16.gguf", Size: 1024 * 1024 * 600},
		{Filename: "mmproj-F16.gguf", RelativePath: "other/mmproj-F16.gguf", Size: 1024 * 1024 * 300},
	}

	// Opening the pull form with multiple projectors uses a choice field
	// instead of forcing the user to type a filename.
	m.openPullFormWithProjectors("hf:org/vlm:q4_k_m", projectors)
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}
	var mmField *formField
	for i := range fm.fields {
		if fm.fields[i].Label == "mmproj" {
			mmField = &fm.fields[i]
			break
		}
	}
	if mmField == nil {
		t.Fatal("pull form missing mmproj field")
	}
	if mmField.Kind != fieldChoice {
		t.Fatalf("mmproj field kind = %v, want fieldChoice", mmField.Kind)
	}
	if len(mmField.options) != len(projectors)+1 {
		t.Fatalf("mmproj options = %d, want %d", len(mmField.options), len(projectors)+1)
	}

	// Submitting with include-vision=true and choice=0 ("choose from list")
	// opens the vertical picker modal listing every projector.
	fm.onSubmit(m,
		map[string]string{"model ref": "hf:org/vlm:q4_k_m"},
		map[string]bool{"include-vision": true},
		map[string]int{"mmproj": 0},
	)
	pm, ok := m.modal.(*paletteModal)
	if !ok {
		t.Fatalf("modal after submit = %T, want *paletteModal picker", m.modal)
	}
	if pm.title != "Select Vision Projector (mmproj)" {
		t.Errorf("picker title = %q, want Select Vision Projector (mmproj)", pm.title)
	}
	if len(pm.actions) != len(projectors) {
		t.Fatalf("picker actions = %d, want %d", len(pm.actions), len(projectors))
	}
	for i, p := range projectors {
		if pm.actions[i].Title != p.RelativePath {
			t.Errorf("picker action[%d].Title = %q, want %q", i, pm.actions[i].Title, p.RelativePath)
		}
	}
}

func TestCatalogEditMultiMMProjSelector(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	ctx := context.Background()
	rev := strings.Repeat("a", 40)
	modelDir := filepath.Join(m.svc.effPaths().ModelsDir(), "vlmorg", "vlmrepo", rev)
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	weightsPath := filepath.Join(modelDir, "model-q4_k_m.gguf")
	mmA := filepath.Join(modelDir, "mmproj-BF16.gguf")
	mmB := filepath.Join(modelDir, "mmproj-F16.gguf")
	for _, p := range []string{weightsPath, mmA, mmB} {
		if err := os.WriteFile(p, []byte("stub"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Seed a local model set referencing weights + one mmproj; the second
	// mmproj sits in the same model directory.
	members := []store.FileMember{
		{Role: "model", RelativePath: "model-q4_k_m.gguf", Size: 4, SHA256: strings.Repeat("1", 64)},
		{Role: "mmproj", RelativePath: "mmproj-BF16.gguf", Size: 4, SHA256: strings.Repeat("2", 64)},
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
		d.Sets[set.SetDigest] = set
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	got := m.svc.ListModelMMProjs(ctx, "hf:vlmorg/vlmrepo:q4_k_m")
	if len(got) != 2 {
		t.Fatalf("ListModelMMProjs = %d, want 2 (%+v)", len(got), got)
	}
	if got[0].Filename != "mmproj-BF16.gguf" || got[1].Filename != "mmproj-F16.gguf" {
		t.Fatalf("ListModelMMProjs filenames = [%s, %s]", got[0].Filename, got[1].Filename)
	}

	// Open the catalog edit form with an existing --mmproj override for mmB:
	// the mmproj choice field must appear with "(auto)" + both projectors,
	// pre-selected to mmB (index 2), and --mmproj stripped from extra-arg.
	pre := catalogPrefill{
		ID:            "vlm-test",
		Ref:           "hf:vlmorg/vlmrepo",
		Quant:         "q4_k_m",
		EnginePolicy:  "auto",
		RouterExposed: true,
		Existing:      true,
		Options: &presetOptions{
			Vision:    true,
			ExtraArgs: []string{"--mmproj", mmB, "--temp", "0.7"},
		},
	}
	m.openCatalogForm(pre)
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}
	var mmField, extraField *formField
	for i := range fm.fields {
		switch fm.fields[i].Label {
		case "mmproj":
			mmField = &fm.fields[i]
		case "extra-arg":
			extraField = &fm.fields[i]
		}
	}
	if mmField == nil || mmField.Kind != fieldChoice {
		t.Fatalf("catalog edit form missing choice mmproj field: %+v", mmField)
	}
	if len(mmField.options) != 3 || mmField.options[0] != "(auto)" {
		t.Fatalf("mmproj options = %v, want [(auto), mmproj-BF16..., mmproj-F16...]", mmField.options)
	}
	if mmField.idx != 2 {
		t.Errorf("mmproj pre-selected idx = %d, want 2 (mmproj-F16.gguf)", mmField.idx)
	}
	if extraField == nil || strings.Contains(extraField.input.Value(), "--mmproj") {
		t.Errorf("extra-arg should have --mmproj stripped when managed by choice field, got %q", extraField.input.Value())
	}
}

// TestExternalDownloadsRowsAndRecent covers CLI-started pulls reaching the
// Downloads tab through the activity journal: a live external download
// becomes an "external" row (with progress), its .partial is not
// double-listed, its terminal record surfaces as recent history, 'x'
// refuses to stop it from the TUI, and 'd' dismisses the journal-backed
// recent row for good.
func TestExternalDownloadsRowsAndRecent(t *testing.T) {
	m := newDownloadsTestModel(t)
	modelsDir := m.svc.effPaths().ModelsDir()
	rev := strings.Repeat("f", 40)
	coveredDest := filepath.Join(modelsDir, "extorg", "extrepo", rev, "model.gguf")
	otherDest := filepath.Join(modelsDir, "otherorg", "otherrepo", rev, "model.gguf")
	now := time.Now()

	m.downloads.loaded = true
	m.downloads.partials = []PartialTransfer{
		{PartialPath: coveredDest + ".partial", DestPath: coveredDest, Size: 50, ModifiedAt: now},
		{PartialPath: otherDest + ".partial", DestPath: otherDest, Size: 10, ModifiedAt: now},
	}
	m.downloads.external = []download.ActivityRecord{
		{
			PID: os.Getpid(), Ref: "hf:extorg/extrepo", CanonicalRef: "hf:extorg/extrepo@" + rev,
			Phase: "downloading", Detail: "model.gguf", DestPath: coveredDest,
			BytesDone: 50, TotalBytes: 100, Status: download.ActivityActive,
			StartedAt: now.Add(-time.Minute), UpdatedAt: now, Path: "/tmp/journal-active.json",
		},
		{
			PID: 424242, Ref: "hf:doneorg/donerepo", Phase: "complete",
			Status: download.ActivityComplete, Display: "doneorg/donerepo@abc",
			StartedAt: now.Add(-10 * time.Minute), UpdatedAt: now.Add(-time.Minute),
			Path: "/tmp/journal-done.json",
		},
	}

	rows := m.downloadsRows()
	if len(rows) != 3 {
		t.Fatalf("rows = %d, want 3 (external + uncovered partial + journal recent): %+v", len(rows), rows)
	}
	if rows[0].Kind != downloadKindExternal || rows[0].Percent != 50 || rows[0].PID != os.Getpid() {
		t.Errorf("external row = %+v", rows[0])
	}
	if rows[1].Kind != downloadKindPartial || rows[1].DestPath != otherDest {
		t.Errorf("partial row = %+v, want the uncovered partial only", rows[1])
	}
	if rows[2].Kind != downloadKindRecent || rows[2].Ref != "hf:doneorg/donerepo" || rows[2].ActivityPath != "/tmp/journal-done.json" {
		t.Errorf("journal recent row = %+v", rows[2])
	}

	// x on the external row refuses (it belongs to another process).
	m.Update(key('x'))
	if !m.statusIsErr || !strings.Contains(m.statusMsg, "outside the TUI") {
		t.Errorf("x on external: status = %q, want outside-the-TUI refusal", m.statusMsg)
	}

	// Detail viewer names the owning process.
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(*Model)
	if vm, ok := m.modal.(*viewerModal); !ok {
		t.Fatalf("Enter opened %T, want *viewerModal", m.modal)
	} else if !strings.Contains(vm.text, "external process") {
		t.Errorf("detail viewer = %q, want external-process source", vm.text)
	}
	m.modal = nil

	// d on the journal-backed recent row dismisses it permanently.
	m.Update(key('G'))
	if row, ok := m.selectedDownloadRow(); !ok || row.Kind != downloadKindRecent {
		t.Fatalf("G did not land on the journal recent row: %+v", row)
	}
	updated, _ = m.Update(key('d'))
	m = updated.(*Model)
	if !m.downloads.dismissed["/tmp/journal-done.json"] {
		t.Fatal("d did not dismiss the journal record")
	}
	if got := len(m.downloadsRows()); got != 2 {
		t.Errorf("rows after dismiss = %d, want 2", got)
	}

	// A journal record duplicating an in-memory recent entry (same ref,
	// same finish time) is not double-listed.
	m.downloads.recent = []downloadHistory{{Ref: "hf:extorg/extrepo", Display: "extorg/extrepo", At: now}}
	dup := download.ActivityRecord{
		PID: os.Getpid(), Ref: "hf:extorg/extrepo", Status: download.ActivityComplete,
		Display: "extorg/extrepo@abc", UpdatedAt: now, Path: "/tmp/journal-dup.json",
	}
	if !journalDuplicatesRecent(dup, m.downloads.recent) {
		t.Error("journalDuplicatesRecent = false, want true for same ref/time")
	}
}

// TestListExternalDownloadsLiveness: alive actives and terminal records
// are listed; a dead active (PID recycled / start-time mismatch) is not.
func TestListExternalDownloadsLiveness(t *testing.T) {
	m := newDownloadsTestModel(t)
	selfStart, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Skipf("process start time unavailable: %v", err)
	}
	dir := download.ActivityDir(m.svc.effPaths().CacheHome())

	write := func(ref, status string, pid int, start uint64) {
		t.Helper()
		w, werr := download.NewActivityWriter(dir, ref, "", pid, start)
		if werr != nil {
			t.Fatalf("writer %s: %v", ref, werr)
		}
		if status == download.ActivityComplete {
			w.Finalize(download.ActivityComplete, "org/repo@abc", nil)
		}
	}
	write("hf:alive/repo", download.ActivityActive, os.Getpid(), selfStart)
	write("hf:dead/repo", download.ActivityActive, os.Getpid(), selfStart+1)
	write("hf:done/repo", download.ActivityComplete, os.Getpid(), selfStart+1)

	got := m.svc.ListExternalDownloads()
	refs := map[string]bool{}
	for _, r := range got {
		refs[r.Ref] = true
	}
	if !refs["hf:alive/repo"] || refs["hf:dead/repo"] || !refs["hf:done/repo"] {
		t.Fatalf("ListExternalDownloads refs = %v, want alive+done only (records %+v)", refs, got)
	}
}

// TestRefreshDownloadsCoalesces: while a rescan is in flight, further
// refresh requests (e.g. from the periodic tick) are no-ops.
func TestRefreshDownloadsCoalesces(t *testing.T) {
	m := newDownloadsTestModel(t)
	if cmd := m.refreshDownloads(); cmd == nil {
		t.Fatal("initial refreshDownloads returned nil, want a command")
	}
	if cmd := m.refreshDownloads(); cmd != nil {
		t.Fatal("refreshDownloads during an in-flight rescan returned a command, want nil")
	}
}

func TestResumePartialRestoresJournalQuantAtPinnedCommit(t *testing.T) {
	m := newDownloadsTestModel(t)
	paths := m.svc.effPaths()
	rev := strings.Repeat("a", 40)
	dir, err := paths.ModelDir("org", "repo", rev)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	const name = "Qwen4-35B-A3B-PLE-Q8_0.gguf"
	dest := filepath.Join(dir, name)
	if err = os.WriteFile(dest+".partial", []byte("saved prefix"), 0600); err != nil {
		t.Fatal(err)
	}
	record, err := download.NewActivityWriter(download.ActivityDir(paths.CacheHome()), "local-alias", "", 99999999, 1)
	if err != nil {
		t.Fatal(err)
	}
	check := func(canonical, want string) {
		t.Helper()
		record.Update(download.ActivityUpdate{CanonicalRef: canonical, DestPath: dest, Detail: canonical})
		partials, err := m.svc.ListPartialTransfers()
		if err != nil || len(partials) != 1 {
			t.Fatalf("partials %+v: %v", partials, err)
		}
		m.downloads.partials = partials
		row := m.downloadsRows()[0]
		if row.Ref != want || !strings.Contains(m.formatDownloadDetail(row), "PLE table only") {
			t.Fatalf("row: %+v", row)
		}
		m.updateDownloads(key('p'))
		if got := formTextField(t, m.modal.(*formModal), "model ref"); got != want {
			t.Fatalf("resume ref %q, want %q", got, want)
		}
	}
	check("hf:org/repo:Q8_0@main", "hf:org/repo:Q8_0@"+rev)
	check("hf:other/repo:Q4@main", "hf:org/repo@"+rev)
	check("hf:org/repo:Q4@"+strings.Repeat("b", 40), "hf:org/repo@"+rev)
	if data, err := os.ReadFile(dest + ".partial"); err != nil || string(data) != "saved prefix" {
		t.Fatalf("partial changed: %s %v", data, err)
	}
}

func TestDownloadsVisibleProgress(t *testing.T) {
	m := newDownloadsTestModel(t)
	m.downloads.loaded = true
	m.downloads.external = []download.ActivityRecord{{
		Ref: "hf:example/" + strings.Repeat("long-model-", 6), Status: download.ActivityActive,
		Phase: "downloading", BytesDone: 3 << 30, TotalBytes: 4 << 30, StartedAt: time.Now(),
	}}
	for _, width := range []int{60, 80, 120} {
		m.width = width
		frame := ansiSGR.ReplaceAllString(m.viewDownloads(), "")
		if !strings.Contains(frame, "75%") || (width >= 80 && !strings.Contains(frame, "░")) {
			t.Errorf("missing progress at %d columns: %s", width, strings.Split(frame, "\n")[3])
		}
	}
}

func TestConcurrentPullProgressMatchesFooter(t *testing.T) {
	m := newDownloadsTestModel(t)
	m.downloads.loaded = true
	m.width = 80
	_, cmd := m.jobs.start("pull example", func(_ context.Context, emit jobEmitter) (any, error) {
		report := pullProgressEmitter(emit)
		for _, event := range []modelstore.PullProgress{
			{Phase: modelstore.PullPhaseComplete, RelativePath: "small", BytesTransferred: 10, TotalBytes: 10, SetBytesTransferred: 300, SetTotalBytes: 1000, MembersDone: 1, MembersTotal: 2},
			{Phase: modelstore.PullPhaseDownloading, RelativePath: "large", BytesTransferred: 989, TotalBytes: 990, SetBytesTransferred: 999, SetTotalBytes: 1000, MembersDone: 1, MembersTotal: 2},
		} {
			report(event)
			want := "30%"
			if event.RelativePath == "large" {
				want = "99%"
			}
			if !strings.Contains(m.viewDownloads(), want) || !strings.Contains(m.viewProgress(time.Now()), want) {
				t.Errorf("expected %s on both rows: %s", want, m.View())
			}
			if row := m.downloadsRows()[0]; row.TotalBytes != 1000 || row.Phase != "downloading" {
				t.Errorf("unexpected progress: %+v", row)
			}
		}
		return nil, nil
	})
	cmd()
}

func TestPauseWholePull(t *testing.T) {
	m := newDownloadsTestModel(t)
	defer m.jobs.CancelAll()
	ref := "hf:org/shards"
	_, done := startBlockingPullJob(m, ref)
	tr := m.svc.DownloadTracker()
	tr.Register(download.TransferMeta{Label: ref, DestPath: "one"})
	tr.Register(download.TransferMeta{Label: ref, DestPath: "two"})
	tr.Register(download.TransferMeta{Label: "other", DestPath: "unrelated"})
	m.Update(key(' '))
	tr.Register(download.TransferMeta{Label: ref, DestPath: "queued"})
	for _, info := range tr.Snapshot() {
		if info.Paused != (info.Label == ref) {
			t.Errorf("%s paused = %v", info.DestPath, info.Paused)
		}
	}
	if row := m.downloadsRows()[0]; !row.Paused || row.Phase != "paused" || !strings.Contains(m.viewProgress(time.Now()), "paused") {
		t.Error("paused pull still looks active")
	}
	m.Update(key('p'))
	if m.modal != nil {
		t.Fatal("resuming a paused job should keep its existing plan")
	}
	for _, info := range tr.Snapshot() {
		if info.Paused {
			t.Errorf("%s still paused", info.DestPath)
		}
	}
	m.jobs.CancelAll()
	<-done
}

func TestRestartGroupsInterruptedShards(t *testing.T) {
	m := newDownloadsTestModel(t)
	paths := m.svc.effPaths()
	rev := strings.Repeat("e", 40)
	dir, err := paths.ModelDir("org", "repo", rev)
	if err != nil {
		t.Fatal(err)
	}
	dir = filepath.Join(dir, "UD-IQ1_S")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	var dest string
	for _, name := range []string{"model-00002-of-00005.gguf", "model-00003-of-00005.gguf"} {
		dest = filepath.Join(dir, name)
		if err := os.WriteFile(dest+".partial", []byte("saved"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	// Older journals identify only the last shard touched by the pull.
	writer, err := download.NewActivityWriter(download.ActivityDir(paths.CacheHome()), "hf:org/repo:IQ1_S", "", 99999999, 1)
	if err != nil {
		t.Fatal(err)
	}
	writer.Update(download.ActivityUpdate{CanonicalRef: "hf:org/repo:IQ1_S@main", DestPath: dest})
	m.Update(m.refreshDownloads()())
	rows := m.downloadsRows()
	if len(rows) != 1 {
		t.Fatalf("after restart, got %d rows for one interrupted model", len(rows))
	}
	row := rows[0]
	want := "hf:org/repo:IQ1_S@" + rev
	if row.Ref != want || row.Size != 10 || !strings.Contains(row.Label, "org/repo") {
		t.Fatalf("group = %+v", row)
	}
	detail := m.formatDownloadDetail(row)
	for _, name := range []string{"00002-of-00005", "00003-of-00005"} {
		if !strings.Contains(detail, name) {
			t.Fatalf("missing %s in %s", name, detail)
		}
	}
	writer.Finalize(download.ActivityFailed, "", errors.New("checksum mismatch"))
	m.Update(m.refreshDownloads()())
	if rows := m.downloadsRows(); len(rows) != 1 || rows[0].Err == "" {
		t.Fatal("failed journal entry should merge into its resumable row")
	}
	m.Update(key('D'))
	if _, ok := m.modal.(*paletteModal); !ok {
		t.Fatal("discard should offer individual files")
	}
	m.modal = nil
	m.Update(key('p'))
	if got := formTextField(t, m.modal.(*formModal), "model ref"); got != want {
		t.Fatalf("resume ref %q, want %q", got, want)
	}
}

func TestResumeVisionProjector(t *testing.T) {
	m := newDownloadsTestModel(t)
	paths := m.svc.effPaths()
	rev := strings.Repeat("d", 40)
	dir, err := paths.ModelDir("org", "repo", rev)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(dir, "model-Q4_K_M.gguf")
	if err := os.WriteFile(dest+".partial", []byte("saved"), 0600); err != nil {
		t.Fatal(err)
	}
	// Existing journals can include the projector even if only weights are partial.
	const projector = "vision/mmproj-BF16.gguf"
	writer, err := download.NewActivityWriter(download.ActivityDir(paths.CacheHome()), "hf:org/repo:Q4_K_M", "", 99999999, 1)
	if err != nil {
		t.Fatal(err)
	}
	check := func(want string) {
		t.Helper()
		m.modal = nil
		m.Update(m.refreshDownloads()())
		m.Update(key('p'))
		form := m.modal.(*formModal)
		if !formFieldBool(t, form, "include-vision") || formTextField(t, form, "mmproj") != want {
			t.Fatalf("resume lost projector: vision=%v mmproj=%q", formFieldBool(t, form, "include-vision"), formTextField(t, form, "mmproj"))
		}
	}
	writer.Update(download.ActivityUpdate{DestPath: filepath.Join(dir, projector)})
	writer.Update(download.ActivityUpdate{DestPath: dest})
	check(projector)

	// A new pull selects a different projector but stops before that file starts.
	next, err := download.NewActivityWriter(download.ActivityDir(paths.CacheHome()), "hf:org/repo:Q4_K_M", "", 99999999, 1)
	if err != nil {
		t.Fatal(err)
	}
	next.Update(download.ActivityUpdate{DestPath: dest, MMProj: "other/mmproj-BF16.gguf"})
	next.Finalize(download.ActivityFailed, "", context.Canceled)
	check("other/mmproj-BF16.gguf")
}

func TestDiscardAllPartialsForSelectedModel(t *testing.T) {
	m := newDownloadsTestModel(t)
	paths := m.svc.effPaths()
	dir := filepath.Join(paths.ModelsDir(), "org", "repo", strings.Repeat("c", 40))
	for _, d := range []string{dir, paths.DownloadsCacheDir()} {
		if err := os.MkdirAll(d, 0755); err != nil {
			t.Fatal(err)
		}
	}
	var selected, kept []string
	for _, name := range []string{"model-00001-of-00003.gguf", "model-00002-of-00003.gguf", "other.gguf"} {
		dest := filepath.Join(dir, name)
		bk := bookkeepingPathFor(paths.DownloadsCacheDir(), dest)
		if err := os.WriteFile(bk, []byte(`{"dest_path":"`+dest+`"}`), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(dest+".partial", []byte("saved"), 0600); err != nil {
			t.Fatal(err)
		}
		if name == "other.gguf" {
			kept = append(kept, dest+".partial", bk)
		} else {
			selected = append(selected, dest+".partial", bk)
		}
	}
	complete := filepath.Join(dir, "model-00003-of-00003.gguf")
	if err := os.WriteFile(complete, []byte("complete"), 0600); err != nil {
		t.Fatal(err)
	}
	kept = append(kept, complete)
	m.Update(m.refreshDownloads()())
	m.downloads.filter = "model-00001"
	openAll := func() {
		t.Helper()
		m.Update(key('D'))
		picker, ok := m.modal.(*paletteModal)
		if !ok || len(picker.actions) != 3 {
			t.Fatalf("want both shards and Discard all, got %T", m.modal)
		}
		for _, r := range "all" {
			m.Update(key(r))
		}
		m.Update(tea.KeyMsg{Type: tea.KeyEnter})
		c, ok := m.modal.(*confirmModal)
		if !ok || !strings.Contains(c.body, "00001") || !strings.Contains(c.body, "00002") || strings.Contains(c.body, "other.gguf") {
			t.Fatalf("wrong discard confirmation: %+v", m.modal)
		}
	}
	openAll()
	m.Update(key('n'))
	openAll()
	// A resume while the confirmation is open must protect the whole group.
	tr := m.svc.DownloadTracker()
	id := tr.Register(download.TransferMeta{DestPath: strings.TrimSuffix(selected[2], ".partial")})
	_, cmd := m.Update(key('y'))
	_, refresh := m.Update(cmd())
	if !m.statusIsErr {
		t.Fatal("expected active transfer to block discard")
	}
	tr.Unregister(id)
	if refresh != nil {
		m.Update(refresh())
	}
	for _, path := range selected {
		if _, err := os.Stat(path); err != nil {
			t.Fatal(err)
		}
	}
	openAll()
	_, cmd = m.Update(key('y'))
	_, refresh = m.Update(cmd())
	m.Update(refresh())
	if rows := m.downloadsRows(); len(rows) != 0 {
		t.Fatalf("discarded row still visible: %+v", rows)
	}
	for _, path := range selected {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Errorf("expected %q to be discarded, stat error %v", path, err)
		}
	}
	for _, path := range kept {
		if _, err := os.Stat(path); err != nil {
			t.Error(err)
		}
	}
}

func TestStopPullKeepsOnlyResumableRows(t *testing.T) {
	m := newDownloadsTestModel(t)
	paths := m.svc.effPaths()
	for _, repo := range []string{"one", "two"} {
		dir := filepath.Join(paths.ModelsDir(), "org", repo, strings.Repeat("a", 40))
		if err := os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
		dest := filepath.Join(dir, "model.gguf")
		if err := os.WriteFile(dest+".partial", []byte("saved"), 0600); err != nil {
			t.Fatal(err)
		}
		ref := "hf:org/" + repo
		// A previous version recorded a manual stop as a wrapped failure.
		w, err := download.NewActivityWriter(download.ActivityDir(paths.CacheHome()), ref, "", os.Getpid(), 0)
		if err != nil {
			t.Fatal(err)
		}
		w.Update(download.ActivityUpdate{DestPath: dest})
		w.Finalize(download.ActivityFailed, "", errors.New("download model.gguf: context canceled"))

		cmd := m.startPullJob(ref, PullOpts{})
		m.Update(key('x')) // cancel before the worker contacts the Hub
		_, refresh := m.Update(cmd())
		if refresh != nil {
			m.Update(refresh())
		}
		if m.statusIsErr || len(m.downloads.recent) != 0 {
			t.Errorf("manual stop marked as failure: %s, history %+v", m.statusMsg, m.downloads.recent)
		}
	}
	for _, view := range []*Model{m, newDownloadsTestModel(t)} {
		view.svc = m.svc
		view.Update(view.refreshDownloads()())
		rows := view.downloadsRows()
		if len(rows) != 2 {
			t.Fatalf("stopping two models left %d rows, want two", len(rows))
		}
		for _, row := range rows {
			if row.Kind != downloadKindPartial || row.Err != "" {
				t.Errorf("stop should be resumable: %+v", row)
			}
		}
	}
}

func TestDiscardDownloadIncludesCompletedMembers(t *testing.T) {
	for _, mode := range []string{"discard", "resume", "legacy", "installed", "other interrupted pull", "changed", "single file"} {
		t.Run(mode, func(t *testing.T) {
			m := newDownloadsTestModel(t)
			paths := m.svc.effPaths()
			rev := strings.Repeat("a", 40)
			dir := filepath.Join(paths.ModelsDir(), "org", "repo", rev)
			if err := os.MkdirAll(dir, 0755); err != nil {
				t.Fatal(err)
			}
			write := func(name string) string {
				t.Helper()
				path := filepath.Join(dir, name)
				if err := os.WriteFile(path, []byte("stub"), 0600); err != nil {
					t.Fatal(err)
				}
				return path
			}
			newPull := func(quant string) *download.ActivityWriter {
				t.Helper()
				w, err := download.NewActivityWriter(download.ActivityDir(paths.CacheHome()), "hf:org/repo:"+quant, "", os.Getpid(), 0)
				if err != nil {
					t.Fatal(err)
				}
				return w
			}
			reused := write("tokenizer.json")
			old := time.Now().Add(-time.Hour)
			if err := os.Chtimes(reused, old, old); err != nil {
				t.Fatal(err)
			}
			w := newPull("Q4_K_M")
			partial := write("model-00001-of-00002.gguf.partial")
			shard := write("model-00002-of-00002.gguf")
			projector := write("mmproj-F16.gguf")
			if mode == "installed" {
				seedLocalModelSet(t, m, "org", "repo", rev, "Q8_0", "mmproj-F16.gguf", true, nil)
			}
			other := write("mmproj-BF16.gguf")
			for _, p := range []string{shard, projector} {
				w.Update(download.ActivityUpdate{DestPath: p, Downloaded: true})
			}
			w.Update(download.ActivityUpdate{DestPath: reused})
			w.Update(download.ActivityUpdate{DestPath: strings.TrimSuffix(partial, ".partial")})
			if mode == "single file" {
				second := write("more.gguf.partial")
				w.Update(download.ActivityUpdate{DestPath: strings.TrimSuffix(second, ".partial")})
			}
			w.Finalize(download.ActivityStopped, "", nil)
			switch mode {
			case "resume":
				w = newPull("Q4_K_M")
				for _, p := range []string{shard, projector, strings.TrimSuffix(partial, ".partial")} {
					w.Update(download.ActivityUpdate{DestPath: p})
				}
				w.Finalize(download.ActivityStopped, "", nil)
			case "legacy":
				records, err := download.ListActivityRecords(download.ActivityDir(paths.CacheHome()))
				if err != nil || len(records) != 1 {
					t.Fatalf("journal records: %v %v", records, err)
				}
				rec := records[0]
				rec.Downloaded = nil
				rec.StartedAt = time.Now().Add(-time.Minute)
				data, err := json.Marshal(rec)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(w.Path(), data, 0600); err != nil {
					t.Fatal(err)
				}
			case "other interrupted pull":
				another := newPull("Q8_0")
				another.Update(download.ActivityUpdate{DestPath: projector})
				another.Update(download.ActivityUpdate{DestPath: strings.TrimSuffix(write("other.gguf.partial"), ".partial")})
				another.Finalize(download.ActivityStopped, "", nil)
			}
			m.Update(m.refreshDownloads()())
			m.downloads.filter = "model-00001"
			m.Update(key('D'))
			if mode == "single file" {
				m.Update(tea.KeyMsg{Type: tea.KeyEnter})
			}
			c, ok := m.modal.(*confirmModal)
			if !ok {
				t.Fatalf("expected confirmation, got %T", m.modal)
			}
			keepProjector := mode == "installed" || mode == "other interrupted pull" || mode == "single file"
			if strings.Contains(c.body, projector) == keepProjector || strings.Contains(c.body, reused) || strings.Contains(c.body, other) || strings.Contains(c.body, shard) == (mode == "single file") {
				t.Fatalf("unexpected confirmation %s", c.body)
			}
			if !keepProjector && !strings.Contains(c.body, "12 B") {
				t.Fatalf("missing total including completed files: %s", c.body)
			}
			if mode == "changed" {
				if err := os.WriteFile(projector, []byte("replacement"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			_, cmd := m.Update(key('y'))
			m.Update(cmd())
			if m.statusIsErr != (mode == "changed") {
				t.Fatalf("unexpected result: %s", m.statusMsg)
			}
			for path, keep := range map[string]bool{
				other: true, reused: true, projector: keepProjector, shard: mode == "single file",
				partial: mode == "single file" && !strings.Contains(c.body, partial),
			} {
				_, err := os.Stat(path)
				if (keep || mode == "changed") != (err == nil) {
					t.Errorf("unexpected file state for %s: %v", path, err)
				}
			}
		})
	}
}

func TestHubCompanionOnlyPicker(t *testing.T) {
	m := newTestModel(t, TabHub)
	commit := strings.Repeat("a", 40)
	m.hub.quants = &QuantListing{Report: aliases.RepoQuantsReport{Org: "test", Repo: "drafts", ResolvedCommit: commit, Companions: []aliases.FileSummary{{RelativePath: "dflash/head.gguf"}}}}
	m.updateHubQuants(tea.KeyMsg{Type: tea.KeyEnter})
	fm := m.modal.(*formModal)
	if !fm.findField("companions-only").value || fm.findField("model ref").text() != "hf:test/drafts@"+commit {
		t.Fatal("expected pinned companion-only pull")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal != fm || fm.findField("Companion files").Error == "" {
		t.Fatal("expected missing file error")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlL})
	picker := m.modal.(*formModal)
	if picker.fields[1].Hint != "dflash/head.gguf" {
		t.Fatal("missing companion")
	}
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal != fm || !fm.findField("companions-only").value || !strings.Contains(fm.view(100, 24), "1 of 1 selected") {
		t.Fatal("missing companion-only selection")
	}
}

func hubWithCompanionRepo(t *testing.T) *Model {
	commit := strings.Repeat("a", 40)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/testorg/demo/revision/main":
			_, _ = w.Write([]byte(`{"sha":"` + commit + `"}`))
		case "/api/models/testorg/demo/tree/" + commit:
			_, _ = w.Write([]byte(`[{"type":"file","path":"model-Q4_K_M.gguf","size":100},{"type":"file","path":"mtp-head.gguf","size":10},{"type":"file","path":"dflash/head.gguf","size":20}]`))
		default:
			t.Errorf("unexpected request %q", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	cfg := config.DefaultConfig()
	cfg.Download.HFEndpoint = srv.URL
	svc, err := NewService(ServiceConfig{Paths: config.PathsFromRoot(t.TempDir()), Config: cfg})
	if err != nil {
		t.Fatal(err)
	}
	m := newTestModel(t, TabHub)
	m.svc = svc
	return m
}

func TestHubSearchPullCompanions(t *testing.T) {
	m := hubWithCompanionRepo(t)
	m.hub.results = []aliases.SearchResult{{ID: "testorg/demo", CanonicalRef: "hf:testorg/demo"}}
	m.hub.loaded = true
	_, cmd := m.Update(key('p'))
	if cmd != nil {
		m.Update(cmd())
	}
	parent, ok := m.modal.(*formModal)
	if !ok || parent.findField("Companion files") == nil || parent.findField("Select all") != nil || !strings.Contains(parent.view(100, 24), "0 of 2 selected") {
		t.Fatalf("expected companion submenu: %T %s", m.modal, m.statusMsg)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyTab})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	f := m.modal.(*formModal)
	view := f.view(100, 24)
	for _, label := range []string{"Select all", "mtp-head.gguf", "dflash/head.gguf", "0 selected"} {
		if !strings.Contains(view, label) {
			t.Fatalf("missing %q in %s", label, view)
		}
	}
	if parent.findField("model ref").text() != "hf:testorg/demo@"+strings.Repeat("a", 40) {
		t.Fatal("missing pinned revision")
	}

	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !strings.Contains(f.note(f), "2 selected") {
		t.Fatal(f.note(f))
	}
	for _, label := range []string{"include-vision", "refresh", "companions-only"} {
		if parent.findField(label).value {
			t.Fatalf("Select all changed %s", label)
		}
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if f.findField("Select all").value || !strings.Contains(f.note(f), "1 selected") {
		t.Fatal(f.note(f))
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal != parent || !strings.Contains(parent.view(100, 24), "1 of 2 selected") {
		t.Fatal("missing selection summary")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !m.modal.(*formModal).fields[2].value {
		t.Fatal("missing saved selection")
	}
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.modal != parent || !strings.Contains(parent.view(100, 24), "1 of 2 selected") {
		t.Fatal("cancel changed selection")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.modal != nil || m.hub.inQuants {
		t.Fatal("expected to be back at search")
	}

}

func TestPullOffersCompanionsBeforeTransfer(t *testing.T) {
	m := hubWithCompanionRepo(t)
	m.openPullForm("hf:testorg/demo:Q4_K_M")
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	m.Update(cmd())
	f, ok := m.modal.(*formModal)
	if !ok || len(f.fields) != 3 || f.fields[0].value || f.fields[1].value || f.fields[2].value {
		t.Fatalf("expected two optional downloads, got %T, %s", m.modal, m.statusMsg)
	}
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if !strings.Contains(f.note(f), "2 selected") || !f.fields[1].value || !f.fields[2].value {
		t.Fatal(f.note(f))
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	if f.fields[0].value || !strings.Contains(f.note(f), "1 selected") {
		t.Fatal(f.note(f))
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.modal != nil {
		t.Fatal("cancel did not close offer")
	}
}

func TestCompanionChecklistSubmit(t *testing.T) {
	files := []aliases.FileSummary{{RelativePath: "dflash/a.gguf"}, {RelativePath: "dflash/b.gguf"}, {RelativePath: "mtp.gguf"}}
	for _, tc := range []struct {
		toggles []int
		want    string
	}{
		{[]int{0}, "dflash/a.gguf dflash/b.gguf mtp.gguf"},
		{[]int{0, 2}, "dflash/a.gguf mtp.gguf"},
		{[]int{1, 3}, "dflash/a.gguf mtp.gguf"},
		{[]int{0, 0}, ""},
	} {
		got := "not submitted"
		f := companionChecklist("hf:org/model", files, nil, func(_ *Model, paths []string) tea.Cmd { got = strings.Join(paths, " "); return nil })
		for _, idx := range tc.toggles {
			f.toggleBool(idx)
		}
		f.submitForm(nil)
		if got != tc.want {
			t.Errorf("toggles %v: got %q want %q", tc.toggles, got, tc.want)
		}
	}
}

func TestPullCompanionFieldPicker(t *testing.T) {
	m := hubWithCompanionRepo(t)
	m.openPullForm("hf:testorg/demo")
	parent := m.modal.(*formModal)
	if parent.findField("companions").onPick == nil {
		t.Fatal("companions field has no picker")
	}
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyCtrlL})
	m.Update(cmd())
	picker := m.modal.(*formModal)
	if picker.findField("Select all") == nil {
		t.Fatal("picker did not open")
	}
	m.Update(tea.KeyMsg{Type: tea.KeySpace})
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlS})
	if m.modal != parent || parent.findField("companions").text() != "dflash/head.gguf mtp-head.gguf" {
		t.Fatal("did not return selected files to Pull")
	}
}
