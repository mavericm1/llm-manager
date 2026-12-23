package tui

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestPullModelUpdateCatalog(t *testing.T) {
	ctx := context.Background()
	oldRev, rev := strings.Repeat("a", 40), strings.Repeat("b", 40)
	data, err := os.ReadFile("../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatal(err)
	}
	sum := fmt.Sprintf("%x", sha256.Sum256(data))
	file := func(name string) string {
		return fmt.Sprintf(`{"type":"file","path":%q,"size":%d,"lfs":{"size":%d,"oid":%q}}`, name, len(data), len(data), sum)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/org/repo/revision/main":
			_, _ = fmt.Fprintf(w, `{"sha":%q}`, rev)
		case "/api/models/org/repo/tree/" + oldRev:
			_, _ = fmt.Fprintf(w, "[%s]", strings.Replace(file("model-Q4_K_M.gguf"), sum, strings.Repeat("1", 64), 1))
		case "/api/models/org/repo/tree/" + rev:
			// The original set remains in the tree with its installed SHA.
			old := strings.Replace(file("model-Q4_K_M.gguf"), sum, strings.Repeat("1", 64), 1)
			proj := file("mmproj-F16.gguf")
			_, _ = fmt.Fprintf(w, "[%s,%s,%s,%s]", old, file("v2/model-Q4_K_M.gguf"), proj, file("mmproj-Q8.gguf"))
		case "/org/repo/resolve/" + rev + "/v2/model-Q4_K_M.gguf", "/org/repo/resolve/" + rev + "/mmproj-F16.gguf":
			w.Header().Set("Content-Length", fmt.Sprint(len(data)))
			w.Header().Set("X-Linked-Etag", sum)
			_, _ = w.Write(data)
		default:
			t.Errorf("unexpected URL %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	m := newDownloadsTestModel(t)
	m.svc.cfg.Config.Download.HFEndpoint = srv.URL
	m.svc.cfg.AllowInsecureLoopback = true
	oldPath := seedLocalModelSet(t, m, "org", "repo", oldRev, "Q4_K_M", "mmproj-F16.gguf", true, nil)
	sets, err := m.svc.ListModels(ctx)
	if err != nil {
		t.Fatal(err)
	}
	old := sets[0]
	entry := store.DownloadableModel{
		ID: "my-vision", HFRef: "hf:org/repo", Quant: "q4_k_m", EnginePolicy: "llama.cpp/cpu", RouterExposed: true,
		Capabilities: []string{"vision"}, Description: "keep this",
		RuntimeOptions: map[string]any{"extra_args": []string{"--mmproj", oldPath, "--other"}, "threads": 3},
	}
	pinned := store.DownloadableModel{ID: "digest", HFRef: "sha256:" + old.SetDigest}
	for _, e := range []store.DownloadableModel{entry, pinned} {
		if err := m.svc.UpsertCatalogEntry(ctx, e); err != nil {
			t.Fatal(err)
		}
	}
	_, check := m.Update(key('u'))
	m.Update(check())
	if !strings.Contains(m.modal.(*viewerModal).headerLine(), "Pull update") {
		t.Fatal("missing update action")
	}
	m.Update(key('p'))
	c := m.modal.(*confirmModal)
	if !strings.Contains(c.body, "v2/model-Q4_K_M.gguf") || !strings.Contains(c.body, rev) || !strings.Contains(c.body, entry.ID) || strings.Contains(c.body, pinned.ID) {
		t.Fatal(c.body)
	}
	m.Update(key('n'))
	sets, err = m.svc.ListModels(ctx)
	if err != nil || len(sets) != 1 {
		t.Fatal("cancel should keep inventory unchanged")
	}
	_, check = m.Update(key('u'))
	m.Update(check())
	m.Update(key('p'))
	_, pull := m.Update(key('y'))
	result := pull().(jobResult)
	if result.Err != nil {
		t.Fatal(result.Err)
	}
	_, apply := m.Update(result)
	done := apply().(jobResult)
	if done.Err != nil {
		t.Fatal(done.Err)
	}
	m.Update(done)
	doc, err := m.svc.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	got := doc.Models[entry.ID]
	if got.EnginePolicy != entry.EnginePolicy || !got.RouterExposed || got.Description != entry.Description || got.Capabilities[0] != "vision" || doc.Models[pinned.ID].HFRef != pinned.HFRef {
		t.Fatalf("lost catalog settings: %+v", doc.Models)
	}
	opts, err := profiles.FromMap(got.RuntimeOptions)
	if err != nil || opts.Threads != 3 || opts.ExtraArgs[1] != strings.Replace(oldPath, oldRev, rev, 1) || opts.ExtraArgs[2] != "--other" || got.RuntimeOptions[profiles.FingerprintKey] != profiles.Fingerprint(opts) {
		t.Fatalf("projector override: %+v %v", opts, err)
	}
	report, err := m.svc.InspectModel(ctx, CatalogModelRef(got))
	if err != nil || report.Set.Revision != rev || len(report.Set.Members) != 2 {
		t.Fatalf("new catalog target: %+v %v", report, err)
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(oldPath), "model-Q4_K_M.gguf")); err != nil {
		t.Fatal(err)
	}
	updates, err := m.svc.CheckModelUpdates(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, u := range updates {
		if u.Newer {
			t.Fatalf("already installed update offered again: %+v", u)
		}
	}
}

func TestModelUpdatePicker(t *testing.T) {
	m := newDownloadsTestModel(t)
	m.showModelUpdates([]ModelUpdateReport{{Newer: true, DisplayID: "first", PullRef: "hf:org/first"}, {DisplayID: "current"}, {Newer: true, DisplayID: "second", PullRef: "hf:org/second"}})
	m.Update(key('p'))
	picker := m.modal.(*paletteModal)
	if len(picker.actions) != 2 {
		t.Fatal("expected only available updates")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !strings.Contains(m.modal.(*confirmModal).body, "hf:org/second") {
		t.Fatal("wrong selection")
	}
}

func TestResumeModelUpdate(t *testing.T) {
	m := newDownloadsTestModel(t)
	paths := m.svc.effPaths()
	oldRev, rev := strings.Repeat("a", 40), strings.Repeat("b", 40)
	seedLocalModelSet(t, m, "org", "repo", oldRev, "Q4_K_M", "", false, nil)
	sets, err := m.svc.ListModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	old := sets[0]
	ref := updateRef(old, rev)
	dir, err := paths.ModelDir(old.Org, old.Repo, rev)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	dest := filepath.Join(dir, "model-Q4_K_M.gguf")
	if err := os.WriteFile(dest+".partial", []byte("partial"), 0600); err != nil {
		t.Fatal(err)
	}
	w, err := download.NewActivityWriter(download.ActivityDir(paths.CacheHome()), ref, "", os.Getpid(), 0)
	if err != nil {
		t.Fatal(err)
	}
	w.Update(download.ActivityUpdate{DestPath: dest, UpdateFrom: old.SetDigest, GGUFFile: filepath.Base(dest)})
	w.Finalize(download.ActivityStopped, "", nil)
	entry := store.DownloadableModel{ID: "added-after-stop", HFRef: "hf:org/repo", Revision: oldRev}
	if err := m.svc.UpsertCatalogEntry(context.Background(), entry); err != nil {
		t.Fatal(err)
	}
	m.Update(m.refreshDownloads()())
	_, cmd := m.Update(key('p'))
	m.Update(cmd())
	c, ok := m.modal.(*confirmModal)
	if !ok || !strings.Contains(c.body, filepath.Base(dest)) || !strings.Contains(c.body, ref) || !strings.Contains(c.body, entry.ID) {
		t.Fatalf("missing update confirmation: %+v", m.modal)
	}
}

func TestGGUFUpdateChoices(t *testing.T) {
	file := func(path, digest string) aliases.TreeEntry {
		return aliases.TreeEntry{Path: path, Type: aliases.TreeTypeFile, Size: 100, LFS: &aliases.TreeLFS{OID: strings.Repeat(digest, 64), Size: 100}}
	}
	old := file("step90000-BF16.gguf", "1")
	sibling := file("other-BF16.gguf", "2")
	omni := file("omni_v0.2/new-BF16.gguf", "3")
	tree := []aliases.TreeEntry{old, sibling}
	prior := treeHashes(tree)
	r := ModelUpdateReport{Newer: true, LocalSet: store.ModelSet{Quant: "BF16", Members: []store.FileMember{{Role: "model", RelativePath: old.Path, SHA256: old.LFS.OID}}}}
	if got := ggufUpdates(r, tree, prior, nil); len(got) != 1 || got[0].Newer || !got[0].Unchanged {
		t.Fatalf("metadata-only change: %+v", got)
	}
	tree = append(tree, omni)
	if got := ggufUpdates(r, tree, prior, nil); len(got) != 1 || got[0].GGUFFile != omni.Path {
		t.Fatalf("wanted only new Omni weights: %+v", got)
	}
	tree = append(tree, file("another-BF16.gguf", "4"))
	if got := ggufUpdates(r, tree, prior, nil); len(got) != 2 || got[0].GGUFFile == got[1].GGUFFile {
		t.Fatalf("wanted distinct choices: %+v", got)
	}
}

func TestHubQuantPullPinsFile(t *testing.T) {
	m := newTestModel(t, TabHub)
	ref := "hf:org/repo:BF16"
	rev := strings.Repeat("b", 40)
	m.hub.inQuants = true
	m.hub.quants = &QuantListing{Report: aliases.RepoQuantsReport{ResolvedCommit: rev, Quants: []aliases.QuantSummary{
		{Format: "gguf", PullRef: ref, Files: []string{"old-BF16.gguf"}},
		{Format: "gguf", PullRef: ref, Files: []string{"v2/new-BF16.gguf"}},
	}}}
	m.hub.quantCursor = 1
	m.Update(key('p'))
	f := m.modal.(*formModal)
	if formTextField(t, f, "gguf-file") != "v2/new-BF16.gguf" || formTextField(t, f, "model ref") != ref+"@"+rev {
		t.Fatal("selected GGUF file or revision was lost")
	}
}
