package store

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
)

func testManager(t *testing.T) (*Manager, config.Paths) {
	t.Helper()
	paths := config.PathsFromRoot(t.TempDir())
	return NewManager(paths), paths
}

func TestReadDefaultsWhenMissing(t *testing.T) {
	m, paths := testManager(t)
	ctx := context.Background()

	k, err := m.KnownRecipes().Read(ctx)
	if err != nil || k.Schema != 1 || len(k.Recipes) != 0 {
		t.Errorf("knownRecipes default: %+v, %v", k, err)
	}
	d, err := m.DownloadableModels().Read(ctx)
	if err != nil || d.Schema != 1 || len(d.Models) != 0 {
		t.Errorf("downloadableModels default: %+v, %v", d, err)
	}
	mi, err := m.ModelInventory().Read(ctx)
	if err != nil || mi.Schema != 1 || len(mi.Sets) != 0 {
		t.Errorf("modelInventory default: %+v, %v", mi, err)
	}
	el, err := m.EngineList().Read(ctx)
	if err != nil || el.Schema != 1 || len(el.Channels) != 0 {
		t.Errorf("engineList default: %+v, %v", el, err)
	}
	ei, err := m.EngineInventory().Read(ctx)
	if err != nil || ei.Schema != 1 || len(ei.Installs) != 0 || len(ei.Pointers) != 0 || len(ei.Leases) != 0 {
		t.Errorf("engineInventory default: %+v, %v", ei, err)
	}
	for _, p := range []string{
		paths.KnownRecipesPath(),
		paths.DownloadableModelsPath(),
		paths.ModelInventoryPath(),
		paths.EngineListPath(),
		paths.EngineInventoryPath(),
	} {
		if _, err := os.Stat(p); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("reading a missing store created %q", p)
		}
	}
}

func TestRoundTrip(t *testing.T) {
	m, _ := testManager(t)
	ctx := context.Background()

	err := m.KnownRecipes().Update(ctx, func(d *KnownRecipesDoc) error {
		d.Recipes["llama.cpp/cpu-generic"] = KnownRecipe{
			Name: "llama.cpp", Variant: "cpu-generic", Mode: ModeBuild, Revision: 1,
			UpstreamVersion: "b13449", Commit: strings.Repeat("a", 40),
			RecipeSHA256: strings.Repeat("b", 64),
			Compatibility: CompatibilitySummary{
				OS: "linux", Arch: "x86_64", Backend: "cpu", Linkage: "fully-static",
				CPUFeatures: []string{}, Formats: []string{"gguf"},
			},
			UpdatedAt: "2026-12-17T00:00:00Z",
		}
		return nil
	})
	if err != nil {
		t.Fatalf("knownRecipes update: %v", err)
	}
	k, err := m.KnownRecipes().Read(ctx)
	if err != nil {
		t.Fatalf("knownRecipes read: %v", err)
	}
	if len(k.Recipes) != 1 || k.Recipes["llama.cpp/cpu-generic"].Commit != strings.Repeat("a", 40) {
		t.Errorf("round-trip mismatch: %+v", k.Recipes)
	}

	err = m.DownloadableModels().Update(ctx, func(d *DownloadableModelsDoc) error {
		d.Models["qwen3:8b"] = DownloadableModel{
			ID: "qwen3:8b", HFRef: "hf:Qwen/Qwen3-8B-GGUF", Quant: "q4_k_m",
			Revision: "main", EnginePolicy: "auto",
			RuntimeOptions: map[string]any{"ctx": 8192},
			Capabilities:   []string{"chat"}, RouterExposed: true,
			UpdatedAt: "2026-12-17T00:00:00Z",
		}
		return nil
	})
	if err != nil {
		t.Fatalf("downloadableModels update: %v", err)
	}
	dm, err := m.DownloadableModels().Read(ctx)
	if err != nil || len(dm.Models) != 1 || !dm.Models["qwen3:8b"].RouterExposed {
		t.Errorf("downloadableModels round-trip: %+v, %v", dm, err)
	}
}

// readStoreErr reads the store identified by id through its concrete typed
// reader, discarding the document.
func readStoreErr(ctx context.Context, m *Manager, id StoreID) error {
	switch id {
	case StoreKnownRecipes:
		_, err := m.KnownRecipes().Read(ctx)
		return err
	case StoreDownloadableModels:
		_, err := m.DownloadableModels().Read(ctx)
		return err
	case StoreModelInventory:
		_, err := m.ModelInventory().Read(ctx)
		return err
	case StoreEngineList:
		_, err := m.EngineList().Read(ctx)
		return err
	case StoreEngineInventory:
		_, err := m.EngineInventory().Read(ctx)
		return err
	}
	return fmt.Errorf("unknown store id %d", int(id))
}

// TestUnknownSchemaFailsLoudly writes unsupported-schema documents for all
// five files and requires a loud ErrUnsupportedSchema.
func TestUnknownSchemaFailsLoudly(t *testing.T) {
	badDocs := map[StoreID][]string{
		StoreKnownRecipes: {
			`{"schema": 2, "recipes": {}}`,
			`{"recipes": {}}`,
			`{"schema": "1", "recipes": {}}`,
			`{"schema": 1.0, "recipes": {}}`,
			`{"schema": true, "recipes": {}}`,
		},
		StoreDownloadableModels: {
			`{"schema": 2, "models": {}}`,
			`{"models": {}}`,
		},
		StoreModelInventory: {
			`{"schema": 2, "sets": {}}`,
			`{"sets": {}}`,
		},
		StoreEngineList: {
			`{"schema": 2, "channels": {}}`,
			`{"channels": {}}`,
		},
		StoreEngineInventory: {
			`{"schema": 2, "installs": {}, "pointers": {}, "leases": []}`,
			`{"installs": {}, "pointers": {}, "leases": []}`,
		},
	}
	for id, docs := range badDocs {
		for i, doc := range docs {
			t.Run(fmt.Sprintf("%s/%d", id, i), func(t *testing.T) {
				m, paths := testManager(t)
				path := jsonPathFor(paths, id)
				if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
					t.Fatal(err)
				}
				err := readStoreErr(context.Background(), m, id)
				if err == nil {
					t.Fatalf("accepted document %q", doc)
				}
				if !errors.Is(err, ErrUnsupportedSchema) {
					t.Errorf("error is not ErrUnsupportedSchema for %q: %v", doc, err)
				}
			})
		}
	}
}

// TestCorruptJSONFails verifies corrupt documents fail loudly for all five
// stores.
func TestCorruptJSONFails(t *testing.T) {
	const corrupt = `{"schema": 1, this is not json`
	m, paths := testManager(t)
	ctx := context.Background()
	if err := os.MkdirAll(paths.StateHome(), 0o755); err != nil {
		t.Fatal(err)
	}
	storePaths := map[StoreID]string{
		StoreKnownRecipes:       paths.KnownRecipesPath(),
		StoreDownloadableModels: paths.DownloadableModelsPath(),
		StoreModelInventory:     paths.ModelInventoryPath(),
		StoreEngineList:         paths.EngineListPath(),
		StoreEngineInventory:    paths.EngineInventoryPath(),
	}
	for id, p := range storePaths {
		if err := os.WriteFile(p, []byte(corrupt), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := readStoreErr(ctx, m, id); !errors.Is(err, ErrCorruptStore) {
			t.Errorf("%s corrupt read error = %v, want ErrCorruptStore", id, err)
		}
	}
}

// TestAtomicWriteCanonicalAndNoTmpLeftovers verifies the published file is
// canonical 2-space-indented JSON with a trailing newline and that no
// stray .tmp files survive.
func TestAtomicWriteCanonicalAndNoTmpLeftovers(t *testing.T) {
	m, paths := testManager(t)
	ctx := context.Background()
	err := m.EngineList().Update(ctx, func(d *EngineListDoc) error {
		d.Channels[ChannelStable] = ChannelState{LastSnapshot: 1}
		return nil
	})
	if err != nil {
		t.Fatalf("update: %v", err)
	}
	data, err := os.ReadFile(paths.EngineListPath())
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(string(data), "}\n") {
		t.Errorf("document does not end with a trailing newline: %q", string(data[len(data)-4:]))
	}
	if !strings.Contains(string(data), "\n  \"schema\": 1") {
		t.Errorf("document is not 2-space indented:\n%s", data)
	}
	entries, err := os.ReadDir(filepath.Dir(paths.EngineListPath()))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") {
			t.Errorf("stray temp file left behind: %s", e.Name())
		}
	}
}

func TestCanonicalOrderSortsAndDeduplicates(t *testing.T) {
	got := CanonicalOrder([]StoreID{
		StoreEngineInventory, StoreKnownRecipes, StoreEngineList,
		StoreKnownRecipes, StoreModelInventory, StoreDownloadableModels,
		StoreEngineInventory,
	})
	want := []StoreID{
		StoreKnownRecipes, StoreDownloadableModels, StoreModelInventory,
		StoreEngineList, StoreEngineInventory,
	}
	if len(got) != len(want) {
		t.Fatalf("CanonicalOrder() = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("CanonicalOrder() = %v, want %v", got, want)
		}
	}
	if got := CanonicalOrder([]StoreID{StoreEngineList, StoreEngineList}); len(got) != 1 || got[0] != StoreEngineList {
		t.Errorf("dedup failed: %v", got)
	}
}

func TestUpdateFailsOnCanceledContext(t *testing.T) {
	m, _ := testManager(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := m.ModelInventory().Update(ctx, func(d *ModelInventoryDoc) error { return nil })
	if !errors.Is(err, context.Canceled) {
		t.Errorf("Update with canceled ctx error = %v, want context.Canceled", err)
	}
}

// TestExclusiveLockBlocksOtherUpdater verifies an Update on one store does
// not block readers of a *different* store, but a second writer on the same
// store serializes (no corruption under contention).
func TestConcurrentUpdatesSerialize(t *testing.T) {
	m, _ := testManager(t)
	const writers, iters = 4, 10
	errCh := make(chan error, writers*iters)
	for w := 0; w < writers; w++ {
		go func(w int) {
			for i := 0; i < iters; i++ {
				err := m.ModelInventory().Update(context.Background(), func(d *ModelInventoryDoc) error {
					members := []FileMember{{
						Role: "model", RelativePath: fmt.Sprintf("model-%d-%02d.gguf", w, i),
						Size: 1, SHA256: fmt.Sprintf("%064x", w*100+i),
					}}
					digest, err := ComputeSetDigest(members)
					if err != nil {
						return err
					}
					d.Sets[digest] = ModelSet{
						SetDigest: digest, Origin: OriginHub, Members: members,
						CreatedAt: "2026-12-17T00:00:00Z",
					}
					return nil
				})
				if err != nil {
					errCh <- err
					return
				}
			}
			errCh <- nil
		}(w)
	}
	for i := 0; i < writers; i++ {
		if err := <-errCh; err != nil {
			t.Fatalf("concurrent update failed: %v", err)
		}
	}
	doc, err := m.ModelInventory().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(doc.Sets) != writers*iters {
		t.Fatalf("lost updates: %d sets, want %d", len(doc.Sets), writers*iters)
	}
}

// TestMultiProcessConcurrentUpdates proves zero lost updates under real OS
// flock contention between separate processes, using the standard Go
// helper-process pattern (exec.Command(os.Args[0], "-test.run=...")).
func TestMultiProcessConcurrentUpdates(t *testing.T) {
	dir := t.TempDir()
	barrierDir := t.TempDir()
	const procs, iters = 4, 10
	type procResult struct {
		out []byte
		err error
	}
	results := make([]procResult, procs)
	var wg sync.WaitGroup
	for p := 0; p < procs; p++ {
		wg.Add(1)
		go func(p int) {
			defer wg.Done()
			cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestHelperProcess$")
			cmd.Env = append(os.Environ(),
				"LLMMGR_TEST_HELPER=1",
				"LLMMGR_TEST_STORE_DIR="+dir,
				"LLMMGR_TEST_ITERS="+strconv.Itoa(iters),
				"LLMMGR_TEST_BARRIER_DIR="+barrierDir,
				"LLMMGR_TEST_PROC_ID="+strconv.Itoa(p),
			)
			out, err := cmd.CombinedOutput()
			results[p] = procResult{out: out, err: err}
		}(p)
	}
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	// Wait for all helper processes to finish startup before releasing them
	// simultaneously so they actually contend on the OS file lock.
	deadline := time.Now().Add(15 * time.Second)
	ready := false
	for time.Now().Before(deadline) {
		allReady := true
		for p := 0; p < procs; p++ {
			if _, err := os.Stat(filepath.Join(barrierDir, fmt.Sprintf("ready-%d", p))); err != nil {
				allReady = false
				break
			}
		}
		if allReady {
			ready = true
			break
		}
		select {
		case <-done:
			deadline = time.Time{}
		case <-time.After(5 * time.Millisecond):
		}
	}
	if err := os.WriteFile(filepath.Join(barrierDir, "go"), []byte("go"), 0o600); err != nil {
		t.Fatalf("write barrier release file: %v", err)
	}
	<-done
	if !ready {
		for p, res := range results {
			if res.err != nil {
				t.Fatalf("helper process %d failed before barrier: %v\n%s", p, res.err, res.out)
			}
		}
		t.Fatalf("timed out waiting for %d helper processes to reach readiness barrier", procs)
	}
	for p, res := range results {
		if res.err != nil {
			t.Fatalf("helper process %d failed: %v\n%s", p, res.err, res.out)
		}
	}
	m := NewManager(config.PathsFromRoot(dir))
	doc, err := m.EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(doc.Leases) != procs*iters {
		t.Fatalf("lost updates across processes: %d leases, want %d", len(doc.Leases), procs*iters)
	}
	seen := map[string]bool{}
	pidCounts := map[int]int{}
	for _, l := range doc.Leases {
		if seen[l.LeaseID] {
			t.Fatalf("duplicate lease id across processes: %q", l.LeaseID)
		}
		seen[l.LeaseID] = true
		pidCounts[l.PID]++
	}
	if len(pidCounts) != procs {
		t.Fatalf("saw %d distinct helper PIDs, want %d (%v)", len(pidCounts), procs, pidCounts)
	}
}

// TestHelperProcess is a no-op in the parent test run; when re-executed by
// TestMultiProcessConcurrentUpdates with LLMMGR_TEST_HELPER=1 it performs
// the store updates and exits.
func TestHelperProcess(t *testing.T) {
	if os.Getenv("LLMMGR_TEST_HELPER") != "1" {
		t.Skip("helper process only")
	}
	dir := os.Getenv("LLMMGR_TEST_STORE_DIR")
	iters, err := strconv.Atoi(os.Getenv("LLMMGR_TEST_ITERS"))
	if err != nil || iters <= 0 {
		t.Fatalf("bad LLMMGR_TEST_ITERS: %q", os.Getenv("LLMMGR_TEST_ITERS"))
	}
	if barrierDir := os.Getenv("LLMMGR_TEST_BARRIER_DIR"); barrierDir != "" {
		procID := os.Getenv("LLMMGR_TEST_PROC_ID")
		if err := os.WriteFile(filepath.Join(barrierDir, "ready-"+procID), []byte("ready"), 0o600); err != nil {
			t.Fatalf("write ready marker: %v", err)
		}
		goPath := filepath.Join(barrierDir, "go")
		deadline := time.Now().Add(15 * time.Second)
		for {
			if _, err := os.Stat(goPath); err == nil {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("helper %s timed out waiting for barrier release", procID)
			}
			time.Sleep(5 * time.Millisecond)
		}
	}
	m := NewManager(config.PathsFromRoot(dir))
	for i := 0; i < iters; i++ {
		err := m.EngineInventory().Update(context.Background(), func(d *EngineInventoryDoc) error {
			d.Leases = append(d.Leases, ProcessLease{
				LeaseID:        fmt.Sprintf("proc-lease-%d-%d", os.Getpid(), i),
				ModelSetDigest: strings.Repeat("m", 64),
				EngineDigest:   strings.Repeat("e", 64),
				PID:            os.Getpid(),
				ProcStartTime:  1,
				State:          "ready",
				CreatedAt:      "2026-12-17T00:00:00Z",
			})
			return nil
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, "helper update failed:", err)
			os.Exit(1)
		}
	}
	// Exit without running the rest of the test binary's tests.
	os.Exit(0)
}

func TestCheckSchemaBytesRejectsCaseAndEscapedOverrides(t *testing.T) {
	cases := []struct {
		name string
		raw  string
	}{
		{"uppercase_override", `{"schema":1,"SCHEMA":2}`},
		{"mixedcase_string_override", `{"schema":1,"Schema":"1"}`},
		{"unicode_escape_null_override", `{"schema":1,"sch\u0065ma":null}`},
		{"unicode_escape_v2_override", `{"schema":1,"sch\u0065ma":2}`},
		{"long_s_override", "{\"schema\":1,\"\u017fchema\":2}"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := CheckSchemaBytes([]byte(tc.raw)); !errors.Is(err, ErrUnsupportedSchema) {
				t.Fatalf("CheckSchemaBytes(%s) = %v, want ErrUnsupportedSchema", tc.raw, err)
			}
			m, paths := testManager(t)
			if err := os.MkdirAll(filepath.Dir(paths.ModelInventoryPath()), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(paths.ModelInventoryPath(), []byte(tc.raw), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := m.ModelInventory().Read(context.Background()); !errors.Is(err, ErrUnsupportedSchema) {
				t.Fatalf("Store.Read(%s) = %v, want ErrUnsupportedSchema", tc.raw, err)
			}
		})
	}
}
