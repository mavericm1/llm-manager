package tui

// Hermetic tests for the Downloads tab: tab routing, action buttons, the
// key handlers over the three row kinds (active pull jobs, interrupted
// partials, recent completions), the job cancel/pause semantics and the
// read-only revision check against a stubbed Hub.

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestTabFromNameDownloads(t *testing.T) {
	tab, ok := TabFromName("downloads")
	if !ok || tab != TabDownloads {
		t.Fatalf("TabFromName(downloads) = (%v, %v), want (TabDownloads, true)", tab, ok)
	}
	// The tab sits directly after Hub in the strip order.
	if tabNames[TabDownloads] != "Downloads" || tabNames[TabHub] != "Hub" {
		t.Errorf("strip order = %v, want Downloads directly after Hub", tabNames)
	}
	if compactTabNames[TabDownloads] != "Dl" {
		t.Errorf("compact label = %q, want Dl", compactTabNames[TabDownloads])
	}
}

func TestDownloadsTabButtons(t *testing.T) {
	m := newTestModel(t, TabDownloads)
	m.width = 140
	keys := map[string]bool{}
	for _, b := range tabButtons(m) {
		keys[b.Key] = true
	}
	for _, k := range []string{"p", "x", " ", "enter", "D", "U", "u", "/", "r", "d"} {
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
	m := newTestModel(t, TabDownloads)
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
	m := newTestModel(t, TabDownloads)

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
	if !strings.Contains(text, "NEWER") || !strings.Contains(text, "re-pull") ||
		!strings.Contains(text, "NEVER applied automatically") {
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
	if org, repo := partialOrgRepo(paths.ModelsDir(), dest); org != "testorg" || repo != "testrepo" {
		t.Errorf("partialOrgRepo = %q/%q", org, repo)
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
