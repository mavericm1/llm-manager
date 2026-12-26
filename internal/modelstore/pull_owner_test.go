package modelstore

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestPullReusesOnlyVerifiedOwner(t *testing.T) {
	hub, srv := newMockHub(t)
	data := readFixture(t)
	hub.addFile("model.gguf", data)
	ms, _ := newTestManager(t, srv.URL, nil)
	owner := importLocalGGUF(t, ms, "local-copy", "F32", data)
	ref := "hf:TestOrg/Other"
	lock, err := ms.LockModel(t.Context(), owner.Org, owner.Repo, owner.Revision)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Unlock()
	ctx, cancel := context.WithTimeout(t.Context(), 150*time.Millisecond)
	defer cancel()
	if _, err := ms.Pull(ctx, ref, PullOptions{}); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("pull bypassed the existing revision lock: %v", err)
	}
	lock.Unlock()
	var last PullProgress
	got := mustPull(t, ms, ref, PullOptions{OnProgress: func(p PullProgress) { last = p }})
	if last.Phase != PullPhaseComplete || last.SetBytesTransferred != int64(len(data)) || last.SetBytesTransferred != last.SetTotalBytes {
		t.Errorf("reused model left incomplete progress: %+v", last)
	}
	if got.SetDigest != owner.SetDigest || got.BaseDir != owner.BaseDir || got.VerifiedOrigin != VerifiedOriginLocalImport {
		t.Fatalf("pull changed the identity of the local owner: %+v", got)
	}
	base, err := ms.baseDirFor(owner)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(base, "model.gguf")
	bad := readFixture(t)
	bad[len(bad)-1] ^= 1
	if err := os.WriteFile(path, bad, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.Pull(t.Context(), ref, PullOptions{}); err == nil {
		t.Error("pull returned a damaged owner")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.Pull(t.Context(), ref, PullOptions{}); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("pull returned a missing owner: %v", err)
	}
	if n, _, _ := hub.counts(); n != 0 {
		t.Errorf("downloaded %d files despite a known duplicate", n)
	}
	if _, err := ms.Remove(t.Context(), owner.SetDigest); err != nil {
		t.Fatal(err)
	}
	if set := mustPull(t, ms, ref, PullOptions{}); set.Origin != store.OriginHub {
		t.Fatalf("pull after removal failed to publish the Hub copy: %+v", set)
	}
}

func TestPullLateDuplicateKeepsChangedDownload(t *testing.T) {
	for _, change := range []string{"replace", "edit"} {
		t.Run(change, func(t *testing.T) {
			hub, srv := newMockHub(t)
			data := readFixture(t)
			hub.addFile("model.gguf", data)
			hub.addFile("dflash/a.gguf", buildSyntheticGGUF(t, "dflash", 1, nil))
			ms, _ := newTestManager(t, srv.URL, nil)
			owner := mustPull(t, ms, "hf:TestOrg/First", PullOptions{})
			// Requesting a companion defers deduplication until after transfer.
			// Change the destination on the first completion callback, before
			// Download has even returned to the model store.
			replacement := append(bytes.Clone(data), 42)
			var path string
			var changeErr error
			got := mustPull(t, ms, "hf:TestOrg/Other", PullOptions{
				Companions: []string{"dflash/a.gguf"},
				OnProgress: func(p PullProgress) {
					if path != "" || p.Phase != PullPhaseComplete || p.RelativePath != "model.gguf" {
						return
					}
					path = p.DestPath
					if change == "replace" {
						// Even an identical replacement belongs to someone else.
						replacement = data
						changeErr = os.Rename(path, path+".orig")
					}
					if changeErr == nil {
						changeErr = os.WriteFile(path, replacement, 0600)
					}
				},
			})
			if path == "" || changeErr != nil {
				t.Fatalf("changing download %q: %v", path, changeErr)
			}
			if got.BaseDir != owner.BaseDir {
				t.Fatalf("expected original owner, got %s", got.BaseDir)
			}
			if contents, err := os.ReadFile(path); err != nil || !bytes.Equal(contents, replacement) {
				t.Fatalf("duplicate cleanup damaged changed file %q: %v", path, err)
			}
		})
	}
}

func TestPullLateDuplicatePreservesSharedAndCompanionFiles(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("model-Q4_K_M.gguf", readFixture(t))
	hub.addFile("model-Q8_0.gguf", buildSyntheticGGUF(t, "llama", 4, nil))
	hub.addFile("mmproj-model-f16.gguf", buildMMProjGGUF(t))
	hub.addFile("dflash/a.gguf", buildSyntheticGGUF(t, "dflash", 1, nil))
	ms, paths := newTestManager(t, srv.URL, nil)
	opts := PullOptions{IncludeVision: true}
	owner := mustPull(t, ms, "hf:TestOrg/First:Q4_K_M", opts)
	shared := mustPull(t, ms, "hf:TestOrg/Other:Q8_0", opts)
	base, err := paths.ModelDir("TestOrg", "Other", hub.commit)
	if err != nil {
		t.Fatal(err)
	}
	// Repair a shared file during the duplicate pull. It must survive even
	// though this pull freshly downloaded it.
	if err := os.Remove(filepath.Join(base, "mmproj-model-f16.gguf")); err != nil {
		t.Fatal(err)
	}
	opts.Companions = []string{"dflash/a.gguf"}
	got := mustPull(t, ms, "hf:TestOrg/Other:Q4_K_M", opts)
	if got.BaseDir != owner.BaseDir || got.SetDigest != owner.SetDigest {
		t.Fatalf("unexpected duplicate owner: %+v", got)
	}
	if _, err := os.Lstat(filepath.Join(base, "model-Q4_K_M.gguf")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("duplicate download was orphaned: %v", err)
	}
	if _, err := os.Stat(filepath.Join(base, "dflash", "a.gguf")); err != nil {
		t.Errorf("explicit companion lost: %v", err)
	}
	if _, err := ms.ResolveMembers(t.Context(), shared); err != nil {
		t.Errorf("damaged shared model: %v", err)
	}
}

func TestRemoveWaitsForPublication(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	set := importLocalGGUF(t, ms, "busy", "F32", readFixture(t))
	lock, err := ms.lockPublication(t.Context(), set.SetDigest)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Unlock()
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	if _, err := ms.Remove(ctx, set.SetDigest); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("removal bypassed publication lock: %v", err)
	}
	if _, err := ms.Lookup(t.Context(), set.SetDigest); err != nil {
		t.Errorf("inventory changed during publication: %v", err)
	}
}

func TestConcurrentPullsPublishOneCopy(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("model.gguf", readFixture(t))
	ms, paths := newTestManager(t, srv.URL, nil)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	// Both repositories must finish downloading before either can publish.
	arrived := make(chan struct{}, 2)
	release := make(chan struct{})
	opts := PullOptions{OnProgress: func(p PullProgress) {
		if p.Phase == PullPhaseParsingGGUF {
			arrived <- struct{}{}
			select {
			case <-release:
			case <-ctx.Done():
			}
		}
	}}
	type outcome struct {
		set store.ModelSet
		err error
	}
	results := make(chan outcome, 2)
	for _, repo := range []string{"First", "Second"} {
		go func() {
			set, err := ms.Pull(ctx, "hf:TestOrg/"+repo, opts)
			results <- outcome{set, err}
		}()
	}
	for range 2 {
		select {
		case <-arrived:
		case out := <-results:
			t.Fatalf("pull returned before both transfers completed: %v", out.err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
	}
	close(release)
	first, second := <-results, <-results
	if first.err != nil || second.err != nil || first.set.BaseDir != second.set.BaseDir {
		t.Fatalf("pulls disagree: %+v, %+v", first, second)
	}
	files, err := filepath.Glob(filepath.Join(paths.ModelsDir(), "TestOrg", "*", hub.commit, "model.gguf"))
	if err != nil || len(files) != 1 {
		t.Fatalf("expected a single managed copy: %v %v", files, err)
	}
	if _, err := ms.ResolveMembers(ctx, first.set); err != nil {
		t.Fatalf("published set is not usable: %v", err)
	}
}
