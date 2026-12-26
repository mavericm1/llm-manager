package modelstore

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

// TestRemoveSharedMember verifies that two quant sets sharing an mmproj file
// can be removed independently: removing the first set preserves the shared
// mmproj on disk; removing the second deletes it.
func TestRemoveSharedMember(t *testing.T) {
	q4 := buildSyntheticGGUF(t, "llama", 3, func(b *ggufBuilder) { b.kvUint("llama.block_count", 4, 2) })
	q8 := buildSyntheticGGUF(t, "llama", 4, func(b *ggufBuilder) { b.kvUint("llama.block_count", 4, 3) })
	mmproj := buildMMProjGGUF(t)

	hub, srv := newMockHub(t)
	hub.addFile("model-Q4_K_M.gguf", q4)
	hub.addFile("model-Q8_0.gguf", q8)
	hub.addFile("mmproj-model-f16.gguf", mmproj)

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := context.Background()

	setA := mustPull(t, ms, "hf:TestOrg/SharedRepo:Q4_K_M", PullOptions{IncludeVision: true})
	setB := mustPull(t, ms, "hf:TestOrg/SharedRepo:Q8_0", PullOptions{IncludeVision: true})
	if setA.SetDigest == setB.SetDigest {
		t.Fatal("two quants produced the same set digest")
	}

	modelDir, err := paths.ModelDir("TestOrg", "SharedRepo", hub.commit)
	if err != nil {
		t.Fatalf("ModelDir: %v", err)
	}
	q4Path := filepath.Join(modelDir, "model-Q4_K_M.gguf")
	q8Path := filepath.Join(modelDir, "model-Q8_0.gguf")
	mmPath := filepath.Join(modelDir, "mmproj-model-f16.gguf")
	for _, p := range []string{q4Path, q8Path, mmPath} {
		if _, serr := os.Stat(p); serr != nil {
			t.Fatalf("missing %s: %v", p, serr)
		}
	}

	// Even a shared member must pass the same path and type checks as
	// actual removal before the preview can promise to keep it.
	if err := os.Rename(mmPath, mmPath+".saved"); err != nil {
		t.Fatal(err)
	}
	missing, err := ms.PreviewRemoval(ctx, setA.SetDigest)
	if err != nil || missing.ManagedBytes != int64(len(q4)) || len(missing.Files) != 2 {
		t.Fatalf("preview with missing projector: %+v, %v", missing, err)
	}
	for _, file := range missing.Files {
		if file.RelativePath == filepath.Base(mmPath) && file.Action != "missing" {
			t.Errorf("missing shared projector: %+v", file)
		}
	}
	if err := os.Mkdir(mmPath, 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.PreviewRemoval(ctx, setA.SetDigest); err == nil {
		t.Error("preview accepted a directory in place of the shared projector")
	}
	if _, err := ms.Remove(ctx, setA.SetDigest); err == nil {
		t.Fatal("removal accepted a directory in place of the shared projector")
	}
	if sets, err := ms.List(ctx); err != nil || len(sets) != 2 {
		t.Fatalf("inventory changed after failed removal: %d sets, %v", len(sets), err)
	}
	for _, path := range []string{q4Path, q8Path} {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("weight file after failed removal: %v", err)
		}
	}
	if err := os.Remove(mmPath); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(mmPath+".saved", mmPath); err != nil {
		t.Fatal(err)
	}

	plan, err := ms.PreviewRemoval(ctx, setA.SetDigest)
	if err != nil || plan.Active || plan.ManagedBytes != int64(len(q4)) || len(plan.Files) != 2 {
		t.Fatalf("preview of shared set: %+v, %v", plan, err)
	}
	for _, file := range plan.Files {
		want := "remove"
		if file.RelativePath == filepath.Base(mmPath) {
			want = "keep_shared"
		}
		if file.Action != want {
			t.Errorf("preview: %+v, want %s", file, want)
		}
	}

	// Remove set A (Q4_K_M): its weight file goes, the shared mmproj stays.
	resA, err := ms.Remove(ctx, "hf:TestOrg/SharedRepo:Q4_K_M")
	if err != nil {
		t.Fatalf("Remove(Q4_K_M): %v", err)
	}
	if resA.Set.SetDigest != setA.SetDigest {
		t.Errorf("removed set = %q, want %q", resA.Set.SetDigest, setA.SetDigest)
	}
	if _, serr := os.Stat(q4Path); !errors.Is(serr, os.ErrNotExist) {
		t.Errorf("Q4 weight file still on disk: %v", serr)
	}
	if _, serr := os.Stat(mmPath); serr != nil {
		t.Errorf("shared mmproj was deleted!: %v", serr)
	}
	if len(resA.KeptSharedFiles) != 1 || resA.KeptSharedFiles[0] != mmPath {
		t.Errorf("KeptSharedFiles = %v, want [%s]", resA.KeptSharedFiles, mmPath)
	}
	// Set B is untouched and still resolvable.
	if _, err := ms.Lookup(ctx, setB.SetDigest); err != nil {
		t.Fatalf("Lookup(setB) after removing setA: %v", err)
	}
	resolvedB, err := ms.ResolveMembers(ctx, setB)
	if err != nil {
		t.Fatalf("ResolveMembers(setB): %v", err)
	}
	if len(resolvedB) != 2 {
		t.Errorf("setB members = %d, want 2", len(resolvedB))
	}

	// Remove set B (Q8_0): now nothing references the mmproj — it goes too.
	resB, err := ms.Remove(ctx, "hf:TestOrg/SharedRepo:Q8_0")
	if err != nil {
		t.Fatalf("Remove(Q8_0): %v", err)
	}
	if _, serr := os.Stat(q8Path); !errors.Is(serr, os.ErrNotExist) {
		t.Errorf("Q8 weight file still on disk: %v", serr)
	}
	if _, serr := os.Stat(mmPath); !errors.Is(serr, os.ErrNotExist) {
		t.Errorf("shared mmproj survived the last referencing set: %v", serr)
	}
	if len(resB.RemovedFiles) != 2 {
		t.Errorf("RemovedFiles = %v, want 2 files", resB.RemovedFiles)
	}

	// The emptied model directory tree was pruned up to the models dir.
	if _, serr := os.Stat(modelDir); !errors.Is(serr, os.ErrNotExist) {
		t.Errorf("model dir survived pruning: %v", serr)
	}
	if _, serr := os.Stat(paths.ModelsDir()); serr != nil {
		t.Errorf("models dir itself was removed: %v", serr)
	}
	if len(resB.PrunedDirs) == 0 {
		t.Error("no directories were pruned")
	}

	// Inventory is empty.
	sets, err := ms.List(ctx)
	if err != nil || len(sets) != 0 {
		t.Fatalf("List after removals = %d sets, %v", len(sets), err)
	}
	// Removing a missing model fails with ErrModelNotFound.
	if _, err := ms.Remove(ctx, "hf:TestOrg/SharedRepo:Q4_K_M"); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("Remove(missing) = %v, want ErrModelNotFound", err)
	}
}

// seedLease writes one process lease into engineInventory.json.
func seedLease(t *testing.T, ms *Manager, setDigest string, pid int, startTime uint64) {
	t.Helper()
	err := ms.Stores().EngineInventory().Update(context.Background(), func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, store.ProcessLease{
			LeaseID:        "lease-test-1",
			WorkloadID:     "workload-test-1",
			ModelSetDigest: setDigest,
			EngineDigest:   "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
			PID:            pid,
			ProcStartTime:  startTime,
			Endpoint:       "127.0.0.1:34567",
			State:          "ready",
			CreatedAt:      nowRFC3339(),
		})
		return nil
	})
	if err != nil {
		t.Fatalf("seed lease: %v", err)
	}
}

// TestRemoveActiveLease verifies that a live lease (current PID + recorded
// process start identity) refuses removal with ErrModelSetActive, leaving
// state and disk untouched; a stale lease (dead PID) is reconciled and the
// removal then succeeds. A recycled PID (alive but wrong start time) is also
// reconciled.
func TestRemoveActiveLease(t *testing.T) {
	fixture := readFixture(t)
	hub, srv := newMockHub(t)
	hub.addFile("stories260K-f32.gguf", fixture)

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := context.Background()
	set := mustPull(t, ms, "hf:TestOrg/TinyRepo", PullOptions{})

	modelDir, err := paths.ModelDir("TestOrg", "TinyRepo", hub.commit)
	if err != nil {
		t.Fatalf("ModelDir: %v", err)
	}
	memberPath := filepath.Join(modelDir, "stories260K-f32.gguf")

	// A live lease: our own PID with its true process start identity.
	startTime, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("ReadProcStartTime: %v", err)
	}
	seedLease(t, ms, set.SetDigest, os.Getpid(), startTime)

	if plan, err := ms.PreviewRemoval(ctx, set.SetDigest); err != nil || !plan.Active {
		t.Fatalf("preview of leased set: %+v, %v", plan, err)
	}
	if _, err := ms.Remove(ctx, set.SetDigest); !errors.Is(err, ErrModelSetActive) {
		t.Fatalf("Remove(active) = %v, want ErrModelSetActive", err)
	}
	// State and disk untouched.
	if _, err := ms.Lookup(ctx, set.SetDigest); err != nil {
		t.Fatalf("Lookup after refused removal: %v", err)
	}
	if _, serr := os.Stat(memberPath); serr != nil {
		t.Fatalf("member file touched by refused removal: %v", serr)
	}

	// A recycled PID: alive, but the recorded start time does not match —
	// reconciled as stale, removal succeeds.
	if err := ms.Stores().EngineInventory().Update(ctx, func(d *store.EngineInventoryDoc) error {
		if len(d.Leases) == 0 {
			return errors.New("no lease to corrupt")
		}
		d.Leases[0].ProcStartTime = startTime + 12345 // wrong start identity
		return nil
	}); err != nil {
		t.Fatalf("corrupt lease start time: %v", err)
	}
	if _, err := ms.Remove(ctx, set.SetDigest); err != nil {
		t.Fatalf("Remove(recycled PID lease): %v", err)
	}
	if _, serr := os.Stat(memberPath); !errors.Is(serr, os.ErrNotExist) {
		t.Errorf("member file survived removal: %v", serr)
	}
	// The stale lease was reconciled out of engineInventory.json.
	doc, err := ms.Stores().EngineInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read engine inventory: %v", err)
	}
	if len(doc.Leases) != 0 {
		t.Errorf("stale lease survived reconciliation: %+v", doc.Leases)
	}

	// A dead PID lease: also reconciled; removal of a re-pulled set succeeds.
	set2 := mustPull(t, ms, "hf:TestOrg/TinyRepo", PullOptions{})
	deadPID := deadProcessPID(t)
	seedLease(t, ms, set2.SetDigest, deadPID, 42)
	if _, err := ms.Remove(ctx, set2.SetDigest); err != nil {
		t.Fatalf("Remove(dead PID lease): %v", err)
	}
}

// deadProcessPID starts and reaps a trivial child process, returning its
// (now definitely dead) PID.
func deadProcessPID(t *testing.T) int {
	t.Helper()
	cmd := exec.Command("true")
	if err := cmd.Start(); err != nil {
		t.Fatalf("start helper process: %v", err)
	}
	pid := cmd.Process.Pid
	if err := cmd.Wait(); err != nil {
		t.Fatalf("wait helper process: %v", err)
	}
	return pid
}

// TestRemovePrunesNestedDirs verifies that removal of a set with nested
// member directories prunes the empty directories but keeps the models root.
func TestRemovePrunesNestedDirs(t *testing.T) {
	shard0 := buildShardGGUF(t, 0, 2, 3)
	shard1 := buildShardGGUF(t, 1, 2, 4)
	hub, srv := newMockHub(t)
	hub.addFile("nested/deep/model-00001-of-00002.gguf", shard0)
	hub.addFile("nested/deep/model-00002-of-00002.gguf", shard1)

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := context.Background()
	set := mustPull(t, ms, "hf:TestOrg/NestedRepo", PullOptions{})

	modelDir, err := paths.ModelDir("TestOrg", "NestedRepo", hub.commit)
	if err != nil {
		t.Fatalf("ModelDir: %v", err)
	}
	if _, err := ms.Remove(ctx, set.SetDigest); err != nil {
		t.Fatalf("Remove: %v", err)
	}
	if _, serr := os.Stat(filepath.Join(modelDir, "nested", "deep")); !errors.Is(serr, os.ErrNotExist) {
		t.Errorf("nested member dir survived pruning: %v", serr)
	}
	if _, serr := os.Stat(modelDir); !errors.Is(serr, os.ErrNotExist) {
		t.Errorf("model dir survived pruning: %v", serr)
	}
	if _, serr := os.Stat(paths.ModelsDir()); serr != nil {
		t.Errorf("models root was removed: %v", serr)
	}
}

// TestModelLockSerializesPullAndRemove is a regression guard for the lock
// plumbing: acquiring the same model lock twice from one context blocks
// until released, and a canceled context fails acquisition promptly.
func TestModelLockSerialization(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())

	lock, err := acquireModelLock(ctx, paths.LocksDir(), ModelLockKey("Org", "Repo", "rev1"))
	if err != nil {
		t.Fatalf("acquireModelLock: %v", err)
	}
	// A second acquisition with a context that is canceled while contended
	// must fail with the context error, not hang.
	ctx2, cancel2 := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel2()
	if _, err := acquireModelLock(ctx2, paths.LocksDir(), ModelLockKey("Org", "Repo", "rev1")); err == nil {
		t.Fatal("second acquisition succeeded while lock held, want contention error")
	}
	lock.Unlock()
	lock.Unlock() // idempotent

	// After release, acquisition succeeds again.
	lock2, err := acquireModelLock(context.Background(), paths.LocksDir(), ModelLockKey("Org", "Repo", "rev1"))
	if err != nil {
		t.Fatalf("acquireModelLock after release: %v", err)
	}
	lock2.Unlock()
	cancel()
}

func TestLeaseAndRemovalSerialize(t *testing.T) {
	for _, order := range []string{"lease-first", "remove-first", "concurrent"} {
		t.Run(order, func(t *testing.T) {
			ms, _ := newTestManager(t, "", nil)
			src := filepath.Join(t.TempDir(), "model.gguf")
			if err := os.WriteFile(src, readFixture(t), 0600); err != nil {
				t.Fatal(err)
			}
			ctx := t.Context()
			set, err := ms.Import(ctx, src, ImportOptions{Copy: true})
			if err != nil {
				t.Fatal(err)
			}
			start, err := store.ReadProcStartTime(os.Getpid())
			if err != nil {
				t.Fatal(err)
			}
			lease := store.ProcessLease{LeaseID: "test", WorkloadID: "test", ModelSetDigest: set.SetDigest, EngineDigest: set.SetDigest, PID: os.Getpid(), ProcStartTime: start, Endpoint: "127.0.0.1:1234", State: "starting", CreatedAt: nowRFC3339()}
			record := func() error { return ms.Stores().RecordProcessLease(ctx, lease, set.BaseDir) }
			remove := func() error { _, err := ms.Remove(ctx, set.SetDigest); return err }
			var leaseErr, removeErr error
			switch order {
			case "lease-first":
				leaseErr = record()
				removeErr = remove()
			case "remove-first":
				removeErr = remove()
				leaseErr = record()
			default:
				done := make(chan error, 1)
				go func() { done <- record() }()
				removeErr = remove()
				leaseErr = <-done
			}
			if (leaseErr == nil) == (removeErr == nil) || (leaseErr == nil && !errors.Is(removeErr, ErrModelSetActive)) {
				t.Fatalf("lease: %v, remove: %v", leaseErr, removeErr)
			}
			active, err := ms.Stores().IsModelSetActive(ctx, set.SetDigest)
			if err != nil || active != (leaseErr == nil) {
				t.Fatalf("active=%v: %v", active, err)
			}
			_, err = ms.Lookup(ctx, set.SetDigest)
			if (err == nil) != active {
				t.Fatalf("active=%v, lookup: %v", active, err)
			}
		})
	}
}

func TestRemoveValidatesNestedMemberBeforeUpdatingInventory(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("nested/model.gguf", readFixture(t))
	ms, paths := newTestManager(t, srv.URL, nil)
	set := mustPull(t, ms, "hf:TestOrg/Relocated", PullOptions{})
	dir, err := paths.ModelDir(set.Org, set.Repo, set.Revision)
	if err != nil {
		t.Fatal(err)
	}
	nested := filepath.Join(dir, "nested")
	moved := filepath.Join(t.TempDir(), "moved")
	if err := os.Rename(nested, moved); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(moved, nested); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.Remove(t.Context(), set.SetDigest); !errors.Is(err, config.ErrPathEscape) {
		t.Fatalf("remove: %v", err)
	}
	if _, err := ms.Lookup(t.Context(), set.SetDigest); err != nil {
		t.Fatalf("inventory changed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(moved, "model.gguf")); err != nil {
		t.Fatalf("relocated member changed: %v", err)
	}
}

func TestRemoveRejectsRedirectToAnotherManagedSet(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	a := importLocalGGUF(t, ms, "first", "F32", readFixture(t))
	b := importLocalGGUF(t, ms, "second", "F32", buildSyntheticGGUF(t, "llama", 0, nil))
	first, err := ms.baseDirFor(a)
	if err != nil {
		t.Fatal(err)
	}
	second, err := ms.baseDirFor(b)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(first, first+".old"); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(second, first); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.Remove(t.Context(), a.SetDigest); !errors.Is(err, config.ErrPathEscape) {
		t.Fatalf("redirected removal: %v", err)
	}
	if _, err := ms.ResolveMembers(t.Context(), b); err != nil {
		t.Fatal(err)
	}
}

func TestPreviewLeavesStaleLeaseUntouched(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	set := importLocalGGUF(t, ms, "stale", "F32", readFixture(t))
	seedLease(t, ms, set.SetDigest, deadProcessPID(t), 1)
	plan, err := ms.PreviewRemoval(t.Context(), set.SetDigest)
	if err != nil || plan.Active {
		t.Fatalf("preview: %+v %v", plan, err)
	}
	engines, err := ms.Stores().EngineInventory().Read(t.Context())
	if err != nil || len(engines.Leases) != 1 {
		t.Fatalf("preview changed leases: %+v %v", engines, err)
	}
}

func TestPreviewCountsLegacyDuplicatePathOnce(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	set := importLocalGGUF(t, ms, "duplicate", "F32", readFixture(t))
	original := set.SetDigest
	extra := set.Members[0]
	extra.Role = "mmproj"
	set.Members = append(set.Members, extra)
	digest, err := store.ComputeSetDigest(set.Members)
	if err != nil {
		t.Fatal(err)
	}
	set.SetDigest = digest
	if err := ms.Stores().ModelInventory().Update(t.Context(), func(doc *store.ModelInventoryDoc) error {
		delete(doc.Sets, original)
		doc.Sets[digest] = set
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	plan, err := ms.PreviewRemoval(t.Context(), digest)
	if err != nil || plan.ManagedBytes != extra.Size || len(plan.Files) != 1 {
		t.Fatalf("duplicate: %+v %v", plan, err)
	}
}

func TestPreviewBeforeModelsDirOverride(t *testing.T) {
	ms, set, old := importBeforeOverride(t)
	plan, err := ms.PreviewRemoval(t.Context(), set.SetDigest)
	if err != nil || plan.ManagedBytes != 0 || len(plan.Files) != 1 || plan.Files[0].Action != "keep_default_link" {
		t.Fatalf("preview %+v: %v", plan, err)
	}
	result, err := ms.Remove(t.Context(), set.SetDigest)
	if err != nil || len(result.RemovedFiles) != 0 {
		t.Fatalf("removal %+v: %v", result, err)
	}
	if target, err := os.Readlink(old); err != nil || target != set.Members[0].SymlinkTarget {
		t.Fatalf("original link changed: %q %v", target, err)
	}
	if _, err := os.Stat(old); err != nil {
		t.Fatalf("external target missing: %v", err)
	}
}

func TestRemoveMatchesPreviewForMissingAndDuplicateSharedMembers(t *testing.T) {
	q4 := buildSyntheticGGUF(t, "llama", 3, func(b *ggufBuilder) { b.kvUint("llama.block_count", 4, 2) })
	q8 := buildSyntheticGGUF(t, "llama", 4, func(b *ggufBuilder) { b.kvUint("llama.block_count", 4, 3) })
	mmproj := buildMMProjGGUF(t)

	hub, srv := newMockHub(t)
	hub.addFile("model-Q4_K_M.gguf", q4)
	hub.addFile("model-Q8_0.gguf", q8)
	hub.addFile("mmproj-model-f16.gguf", mmproj)

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := t.Context()

	setA := mustPull(t, ms, "hf:TestOrg/SharedEdge:Q4_K_M", PullOptions{IncludeVision: true})
	setB := mustPull(t, ms, "hf:TestOrg/SharedEdge:Q8_0", PullOptions{IncludeVision: true})

	modelDir, err := paths.ModelDir("TestOrg", "SharedEdge", hub.commit)
	if err != nil {
		t.Fatal(err)
	}
	mmPath := filepath.Join(modelDir, "mmproj-model-f16.gguf")

	// 1. Duplicate legacy shared member path should appear once in KeptSharedFiles.
	origDigest := setA.SetDigest
	for _, mem := range setA.Members {
		if mem.RelativePath == "mmproj-model-f16.gguf" {
			dup := mem
			dup.Role = "aux"
			setA.Members = append(setA.Members, dup)
			break
		}
	}
	dupDigest, err := store.ComputeSetDigest(setA.Members)
	if err != nil {
		t.Fatal(err)
	}
	setA.SetDigest = dupDigest
	if err := ms.Stores().ModelInventory().Update(ctx, func(doc *store.ModelInventoryDoc) error {
		delete(doc.Sets, origDigest)
		doc.Sets[dupDigest] = setA
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	resA, err := ms.Remove(ctx, dupDigest)
	if err != nil {
		t.Fatalf("Remove(dupDigest): %v", err)
	}
	if len(resA.KeptSharedFiles) != 1 || resA.KeptSharedFiles[0] != mmPath {
		t.Fatalf("KeptSharedFiles = %v, want single [%s]", resA.KeptSharedFiles, mmPath)
	}

	// 2. Re-pull setA, delete the shared mmproj on disk, and verify Remove does
	// not claim a missing file was kept.
	setA2 := mustPull(t, ms, "hf:TestOrg/SharedEdge:Q4_K_M", PullOptions{IncludeVision: true})
	if err := os.Remove(mmPath); err != nil {
		t.Fatal(err)
	}
	plan, err := ms.PreviewRemoval(ctx, setA2.SetDigest)
	if err != nil {
		t.Fatalf("PreviewRemoval: %v", err)
	}
	for _, file := range plan.Files {
		if file.RelativePath == "mmproj-model-f16.gguf" && file.Action != "missing" {
			t.Fatalf("preview missing shared member: %+v", file)
		}
	}
	resA2, err := ms.Remove(ctx, setA2.SetDigest)
	if err != nil {
		t.Fatalf("Remove(missing shared): %v", err)
	}
	if len(resA2.KeptSharedFiles) != 0 {
		t.Fatalf("KeptSharedFiles = %v, want empty when shared file is missing", resA2.KeptSharedFiles)
	}
	if _, err := ms.Lookup(ctx, setB.SetDigest); err != nil {
		t.Fatalf("setB should remain: %v", err)
	}
}
