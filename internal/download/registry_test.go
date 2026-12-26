package download

// Hermetic tests for the live transfer registry (registry.go): register/
// unregister/snapshot semantics, pause/resume wait behavior, Stop via the
// stored context, Cancel deleting the .partial + bookkeeping, nil-safety
// and the Client.Download tracker wiring.

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func TestTrackerRegisterSnapshotUnregister(t *testing.T) {
	tr := NewTracker()
	if got := tr.Snapshot(); len(got) != 0 {
		t.Fatalf("fresh tracker snapshot = %d, want 0", len(got))
	}
	id := tr.Register(TransferMeta{DestPath: "/tmp/model.gguf", Label: "hf:org/repo"})
	if id == "" {
		t.Fatal("Register returned an empty ID")
	}
	snap := tr.Snapshot()
	if len(snap) != 1 || snap[0].ID != id || snap[0].DestPath != "/tmp/model.gguf" ||
		snap[0].Label != "hf:org/repo" || snap[0].Paused || snap[0].Phase != PhaseProbing {
		t.Fatalf("snapshot = %+v, want one probing unpaused transfer", snap)
	}
	tr.Update(id, PhaseDownloading, 4096, 8192, 1024)
	snap = tr.Snapshot()
	if snap[0].Phase != PhaseDownloading || snap[0].BytesDone != 4096 ||
		snap[0].TotalBytes != 8192 || snap[0].ResumedFrom != 1024 {
		t.Fatalf("after Update: %+v", snap[0])
	}
	tr.Unregister(id)
	if got := tr.Snapshot(); len(got) != 0 {
		t.Fatalf("after Unregister: %d transfers, want 0", len(got))
	}
	// Unknown IDs are no-ops.
	tr.Unregister("nope")
	if tr.Pause("nope") || tr.Unpause("nope") || tr.Stop("nope") || tr.Cancel("nope") {
		t.Error("operations on an unknown ID reported success")
	}
}

func TestTrackerPauseUnpauseWaitSemantics(t *testing.T) {
	tr := NewTracker()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	id := tr.Register(TransferMeta{DestPath: "/tmp/m.gguf", Label: "l", Cancel: cancel})

	// Unpaused: wait returns immediately.
	if err := tr.wait(id, ctx); err != nil {
		t.Fatalf("wait on an unpaused transfer: %v", err)
	}

	// Paused: wait blocks until Unpause.
	if !tr.Pause(id) {
		t.Fatal("Pause reported the transfer missing")
	}
	done := make(chan error, 1)
	go func() { done <- tr.wait(id, ctx) }()
	select {
	case err := <-done:
		t.Fatalf("wait returned while paused: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	if !tr.Unpause(id) {
		t.Fatal("Unpause reported the transfer missing")
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("wait after Unpause: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("wait did not unblock after Unpause")
	}
	if snap := tr.Snapshot(); snap[0].Paused {
		t.Error("Paused flag still set after Unpause")
	}

	// A paused transfer unblocks through its context too.
	tr.Pause(id)
	done2 := make(chan error, 1)
	go func() { done2 <- tr.wait(id, ctx) }()
	cancel()
	select {
	case err := <-done2:
		if err == nil {
			t.Fatal("wait after ctx cancel returned nil")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("wait did not unblock after ctx cancel")
	}
}

func TestTrackerStopCancelsContext(t *testing.T) {
	tr := NewTracker()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	id := tr.Register(TransferMeta{DestPath: "/tmp/m.gguf", Label: "l", Cancel: cancel})
	if !tr.Stop(id) {
		t.Fatal("Stop reported the transfer missing")
	}
	if ctx.Err() == nil {
		t.Error("Stop did not cancel the transfer context")
	}
}

func TestTrackerCancelDeletesPartialAndBookkeeping(t *testing.T) {
	tr := NewTracker()
	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	partial := dest + ".partial"
	bk := filepath.Join(dir, "bookkeeping.json")
	if err := os.WriteFile(partial, []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bk, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	id := tr.Register(TransferMeta{DestPath: dest, Label: "l", BookkeepingPath: bk, Cancel: cancel})
	if !tr.Cancel(id) {
		t.Fatal("Cancel reported the transfer missing")
	}
	if ctx.Err() == nil {
		t.Error("Cancel did not cancel the transfer context")
	}
	if _, err := os.Stat(partial); !os.IsNotExist(err) {
		t.Error("Cancel did not delete the .partial file")
	}
	if _, err := os.Stat(bk); !os.IsNotExist(err) {
		t.Error("Cancel did not delete the bookkeeping entry")
	}
	if got := tr.Snapshot(); len(got) != 0 {
		t.Error("Cancel did not unregister the transfer")
	}
}

func TestTrackerNilSafety(t *testing.T) {
	var tr *Tracker
	// Every method is a no-op on a nil tracker (no panic).
	if id := tr.Register(TransferMeta{DestPath: "/x"}); id != "" {
		t.Errorf("nil Register returned %q", id)
	}
	tr.Unregister("x")
	tr.Update("x", PhaseDownloading, 1, 2, 0)
	if tr.Pause("x") || tr.Unpause("x") || tr.Stop("x") || tr.Cancel("x") {
		t.Error("nil tracker control methods reported success")
	}
	if got := tr.Snapshot(); got != nil {
		t.Errorf("nil Snapshot = %v, want nil", got)
	}
	if _, ok := tr.FindByLabel("x"); ok {
		t.Error("nil FindByLabel reported a match")
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := tr.wait("x", ctx); err != nil {
		t.Errorf("nil wait: %v", err)
	}
	// A Client without a Tracker exposes no transfers.
	c := &Client{}
	if got := c.Transfers(); got != nil {
		t.Errorf("Client.Transfers without a tracker = %v, want nil", got)
	}
}

func TestDownloadRegistersInTracker(t *testing.T) {
	content := testPayload(t)
	tr := NewTracker()
	var (
		seenLabel   string
		seenPaused  bool
		seenProbing bool
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Mid-transfer the registry must hold exactly this transfer.
		for _, info := range tr.Snapshot() {
			if info.Label == "my-pull-ref" {
				seenLabel = info.Label
				seenPaused = info.Paused
				seenProbing = true
			}
		}
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	c := newTestClient()
	c.Tracker = tr
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       dest,
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
		Label:          "my-pull-ref",
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if res.Size != int64(len(content)) {
		t.Errorf("result size = %d, want %d", res.Size, len(content))
	}
	if !seenProbing || seenLabel != "my-pull-ref" || seenPaused {
		t.Errorf("tracker saw label=%q probing=%v paused=%v", seenLabel, seenProbing, seenPaused)
	}
	// Unregistered on return.
	if got := tr.Snapshot(); len(got) != 0 {
		t.Errorf("transfer still registered after Download: %+v", got)
	}
	// The accessor exposes the (now empty) registry.
	if got := c.Transfers(); len(got) != 0 {
		t.Errorf("Client.Transfers = %+v, want empty", got)
	}
}

func TestDownloadTrackerLabelDefaultsToBaseName(t *testing.T) {
	content := testPayload(t)
	tr := NewTracker()
	var (
		mu       sync.Mutex
		observed []TransferInfo
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		snap := tr.Snapshot()
		mu.Lock()
		observed = append(observed, snap...)
		mu.Unlock()
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()

	c := newTestClient()
	c.Tracker = tr
	_, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/remote-weights.bin"},
		DestPath:       filepath.Join(t.TempDir(), "model.gguf"),
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(observed) == 0 {
		t.Fatal("tracker never observed active transfer during download")
	}
	for _, info := range observed {
		// The empty Request.Label defaults to the dest base name.
		if info.Label != "model.gguf" {
			t.Errorf("tracker label = %q, want model.gguf", info.Label)
		}
	}
}

func TestDownloadWithoutTrackerIsUnchanged(t *testing.T) {
	// A Client without a Tracker behaves exactly as before (nil-safe).
	content := testPayload(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()

	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       filepath.Join(t.TempDir(), "model.gguf"),
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if res.Size != int64(len(content)) {
		t.Errorf("result size = %d, want %d", res.Size, len(content))
	}
	if got := c.Transfers(); got != nil {
		t.Errorf("Transfers = %v, want nil without a tracker", got)
	}
}

func TestPausedPullBlocksQueuedRequests(t *testing.T) {
	tr := NewTracker()
	const label = "model"
	first := tr.Register(TransferMeta{Label: label})
	if !tr.SetLabelPaused(label, true) {
		t.Fatal("could not pause model")
	}
	tr.Unregister(first)
	// No shard is currently registered. The next worker must still wait.
	content := testPayload(t)
	requests := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests <- struct{}{}
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	c := newTestClient()
	c.Tracker = tr
	dest := filepath.Join(t.TempDir(), "shard")
	done := make(chan error, 1)
	go func() {
		_, err := c.Download(ctx, Request{
			URLs: []string{srv.URL + "/shard"}, DestPath: dest, Label: label,
			ExpectedSHA256: hexSHA256(content), ExpectedSize: int64(len(content)),
		})
		done <- err
	}()
	for {
		if info, ok := tr.FindByLabel(label); ok && info.Paused {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal("queued shard never paused")
		case err := <-done:
			t.Fatalf("download ended before resume: %v", err)
		case <-time.After(time.Millisecond):
		}
	}
	select {
	case <-requests:
		t.Fatal("queued shard started a request while paused")
	case <-time.After(50 * time.Millisecond):
	}
	tr.SetLabelPaused(label, false)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}
