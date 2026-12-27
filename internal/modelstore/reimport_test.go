package modelstore

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestReimportChecksHubCopy(t *testing.T) {
	hub, srv := newMockHub(t)
	data := readFixture(t)
	hub.addFile("model.gguf", bytes.Clone(data))
	ms, _ := newTestManager(t, srv.URL, nil)
	set := mustPull(t, ms, "hf:TestOrg/Shared@"+hub.commit, PullOptions{})
	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, data, 0600); err != nil {
		t.Fatal(err)
	}
	stage := &importStage{stores: ms.stores, origin: store.OriginImportCopy, spaceErr: syscall.ENOSPC}
	if err := stage.add(t.Context(), "model", "model.gguf", src); err != nil {
		t.Errorf("intact Hub file was excluded from low-space reuse: %v", err)
	} else {
		got, err := ms.finishImport(t.Context(), stage, "localname", "gguf", "F32", store.GGUFMetadata{}, []string{"reused"})
		if err != nil || got.SetDigest != set.SetDigest || got.Origin != store.OriginHub {
			t.Fatalf("low-space reuse: %+v %v", got, err)
		}
	}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)-1] ^= 1
	if err := os.WriteFile(filepath.Join(base, "model.gguf"), data, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.Import(t.Context(), src, ImportOptions{Copy: true, Aliases: []string{"damaged"}}); err == nil {
		t.Error("reimport accepted a damaged Hub file")
	}
	if _, err := ms.Lookup(t.Context(), "damaged"); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("alias published for damaged Hub file: %v", err)
	}
}

func TestReimportChecksManagedLink(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(realTempDir(t), "model.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	initial, err := ms.Import(t.Context(), src, ImportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := ms.Import(t.Context(), src, ImportOptions{Aliases: []string{"intact"}}); err != nil || got.SetDigest != initial.SetDigest {
		t.Fatalf("reimport of intact link: %+v %v", got, err)
	}
	base, err := ms.baseDirFor(initial)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(base, "model.gguf")
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"missing", "retargeted"} {
		if name == "retargeted" {
			if err := os.Symlink(src+".other", path); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := ms.Import(t.Context(), src, ImportOptions{Aliases: []string{name}}); err == nil {
			t.Errorf("accepted %s link", name)
		}
		if _, err := ms.Lookup(t.Context(), name); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("alias published for %s link: %v", name, err)
		}
	}
}

func TestReimportLocksPublishedIdentity(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	set, err := ms.Import(t.Context(), src, ImportOptions{Copy: true, Name: "alpha"})
	if err != nil {
		t.Fatal(err)
	}
	lock, err := ms.LockModel(t.Context(), set.Org, set.Repo, set.Revision)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Unlock()
	ctx, cancel := context.WithTimeout(t.Context(), 150*time.Millisecond)
	defer cancel()
	opts := ImportOptions{Copy: true, Name: "beta", Aliases: []string{"busy"}}
	if _, err := ms.Import(ctx, src, opts); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("expected existing model lock contention, got %v", err)
	}
	if _, err := ms.Lookup(t.Context(), "busy"); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("published alias while the model was locked: %v", err)
	}
	lock.Unlock()
	if got, err := ms.Import(t.Context(), src, opts); err != nil || got.Repo != "alpha" || got.SetDigest != set.SetDigest {
		t.Fatalf("reuse after unlock: %+v %v", got, err)
	}
}

func TestPinnedPullRejectsRedirectedBaseOffline(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("model.gguf", readFixture(t))
	ms, _ := newTestManager(t, srv.URL, nil)
	ref := "hf:TestOrg/Pinned@" + hub.commit
	set := mustPull(t, ms, ref, PullOptions{})
	offline := NewManager(ms.paths, ms.stores, nil, nil)
	lock, err := ms.LockModel(t.Context(), set.Org, set.Repo, set.Revision)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	_, err = offline.Pull(ctx, ref, PullOptions{})
	lock.Unlock()
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("pinned reuse bypassed the revision lock: %v", err)
	}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(base, base+".other"); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(base+".other", base); err != nil {
		t.Fatal(err)
	}
	if _, err := offline.Pull(t.Context(), ref, PullOptions{}); !errors.Is(err, config.ErrPathEscape) {
		t.Fatalf("pinned pull lost local path error: %v", err)
	}
}

func TestConcurrentImportSameDigestPublishesOneCopy(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	src := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	names := []string{"one", "two", "three", "four"}
	start := make(chan struct{})
	results := make(chan error, len(names))
	for _, name := range names {
		go func() {
			<-start
			_, err := ms.Import(ctx, src, ImportOptions{Copy: true, Name: name, Aliases: []string{name}})
			results <- err
		}()
	}
	close(start)
	for range names {
		if err := <-results; err != nil {
			t.Error(err)
		}
	}
	sets, err := ms.List(ctx)
	if err != nil || len(sets) != 1 || len(sets[0].Aliases) != len(names) {
		t.Fatalf("expected one set with all aliases: %+v %v", sets, err)
	}
	dirs, err := os.ReadDir(filepath.Join(ms.paths.ModelsDir(), LocalOrg))
	if err != nil || len(dirs) != 1 || dirs[0].Name() != sets[0].Repo {
		t.Fatalf("unexpected copies on disk: %v %v", dirs, err)
	}
}
