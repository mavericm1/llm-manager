package modelstore

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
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

func TestPullRejectsChangedMemberBeforePublication(t *testing.T) {
	for _, mode := range []string{"new", "reuse", "repair"} {
		t.Run(mode, func(t *testing.T) {
			hub, srv := newMockHub(t)
			data := readFixture(t)
			hub.addFile("model.gguf", data)
			ms, paths := newTestManager(t, srv.URL, nil)
			const ref = "hf:TestOrg/First"
			base, err := paths.ModelDir("TestOrg", "First", hub.commit)
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(base, "model.gguf")
			phase := PullPhaseCommitting
			wantSets := 0
			switch mode {
			case "reuse":
				writeFile(t, path, data)
			case "repair":
				mustPull(t, ms, ref, PullOptions{})
				if err := os.Remove(path); err != nil {
					t.Fatal(err)
				}
				// The same owner is already published, so there is no commit event.
				phase = PullPhaseParsingGGUF
				wantSets = 1
			}
			changed := bytes.Clone(data)
			changed[len(changed)-1] ^= 1
			_, err = ms.Pull(t.Context(), ref, PullOptions{OnProgress: func(p PullProgress) {
				if p.Phase != phase {
					return
				}
				writeFile(t, path, changed)
				past := time.Unix(100, 0)
				if err := os.Chtimes(path, past, past); err != nil {
					t.Fatal(err)
				}
			}})
			if err == nil || !strings.Contains(err.Error(), "model.gguf") {
				t.Fatalf("pull failed to flag changed member: %v", err)
			}
			if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, changed) {
				t.Fatalf("changed file was lost: %v", err)
			}
			sets, err := ms.List(t.Context())
			if err != nil || len(sets) != wantSets {
				t.Fatalf("unexpected inventory change: %v %v", sets, err)
			}
		})
	}
}

func TestPullLateDuplicatePreservesImportedTarget(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("model.gguf", readFixture(t))
	hub.addFile("dflash/a.gguf", buildSyntheticGGUF(t, "dflash", 1, nil))
	ms, paths := newTestManager(t, srv.URL, nil)
	// Imports resolve symlinks, including an operator's configured models root.
	if err := os.MkdirAll(paths.DataHome(), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(realTempDir(t), paths.ModelsDir()); err != nil {
		t.Fatal(err)
	}
	owner := mustPull(t, ms, "hf:TestOrg/First", PullOptions{})
	var path string
	var imported store.ModelSet
	got := mustPull(t, ms, "hf:TestOrg/Other", PullOptions{
		Companions: []string{"dflash/a.gguf"},
		OnProgress: func(p PullProgress) {
			if p.Phase == PullPhaseComplete && p.RelativePath == "model.gguf" {
				path = p.DestPath
			}
			if p.Phase == PullPhaseParsingGGUF {
				var err error
				imported, err = ms.Import(t.Context(), path, ImportOptions{})
				if err != nil {
					t.Fatal(err)
				}
			}
		},
	})
	if got.BaseDir != owner.BaseDir || imported.SetDigest == "" {
		t.Fatalf("expected original owner and new link import: %v %v", got, imported)
	}
	if _, err := ms.ResolveMembers(t.Context(), imported); err != nil {
		t.Fatalf("duplicate cleanup damaged symlink import: %v", err)
	}
}

func TestSymlinkTargetLockProtectsImportAndCleanup(t *testing.T) {
	ms, paths := newTestManager(t, "", nil)
	const name = "model.gguf"
	set := store.ModelSet{
		BaseDir: "models/TestOrg/Other/revision",
		Members: []store.FileMember{{Role: "model", RelativePath: name}},
	}
	path := filepath.Join(paths.ModelsDir(), "TestOrg", "Other", "revision", name)
	writeFile(t, path, readFixture(t))
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	states := map[string]pullMemberState{name: {verified: fi, downloaded: true}}
	lock, err := ms.lockSymlinkTargets(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Unlock()

	// The two operations need unrelated revision and digest locks. Neither
	// may pass the shared target check while another process holds it.
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	if _, err := ms.Import(ctx, path, ImportOptions{}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("import bypassed the target lock: %v", err)
	}
	ctx, cancel = context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	if err := ms.discardDuplicate(ctx, set, states); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("duplicate cleanup bypassed the target lock: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("lost the target: %v", err)
	}
	if sets, err := ms.List(t.Context()); err != nil || len(sets) != 0 {
		t.Fatalf("unexpected publication: %v %v", sets, err)
	}
	lock.Unlock()
	states[name] = pullMemberState{downloaded: true}
	if err := ms.discardDuplicate(t.Context(), set, states); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("cleanup removed a download without a verified identity: %v", err)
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

func TestPullLateDuplicateKeepsIndirectShardTarget(t *testing.T) {
	hub, srv := newMockHub(t)
	const first = "model-Q4_K_M-00001-of-00002.gguf"
	const second = "model-Q4_K_M-00002-of-00002.gguf"
	part1 := buildShardGGUF(t, 0, 2, 3)
	hub.addFile(first, part1)
	hub.addFile(second, buildShardGGUF(t, 1, 2, 4))
	hub.addFile("dflash/a.gguf", buildSyntheticGGUF(t, "dflash", 1, nil))
	ms, _ := newTestManager(t, srv.URL, nil)
	owner := mustPull(t, ms, "hf:TestOrg/First", PullOptions{})
	dir := t.TempDir()
	writeFile(t, filepath.Join(dir, first), part1)
	var path string
	var imported store.ModelSet
	got := mustPull(t, ms, "hf:TestOrg/Other", PullOptions{
		Companions: []string{"dflash/a.gguf"},
		OnProgress: func(p PullProgress) {
			if p.Phase == PullPhaseComplete && p.RelativePath == second {
				path = p.DestPath
			}
			if p.Phase != PullPhaseParsingGGUF {
				return
			}
			if path == "" {
				t.Fatal("second shard has not been downloaded")
			}
			if err := os.Symlink(path, filepath.Join(dir, second)); err != nil {
				t.Fatal(err)
			}
			var err error
			imported, err = ms.Import(t.Context(), filepath.Join(dir, first), ImportOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := ms.ResolveMembers(t.Context(), imported); err != nil {
				t.Fatal(err)
			}
		},
	})
	if got.BaseDir != owner.BaseDir || imported.SetDigest == "" {
		t.Fatal("expected original owner and published import")
	}
	if _, err := os.Stat(path); err != nil {
		t.Errorf("second shard lost: %v", err)
	}
	if _, err := ms.ResolveMembers(t.Context(), imported); err != nil {
		t.Errorf("published import no longer resolves: %v", err)
	}
}
