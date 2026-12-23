package download

// Live transfer registry: a thread-safe view of the in-flight transfers of
// one Client (or of several Clients sharing a Tracker), so a UI can list
// active downloads, pause/resume a streaming transfer between chunk writes,
// stop it via its context or cancel it (deleting the .partial and its
// bookkeeping entry). The registry is OPTIONAL: a nil *Tracker (the default)
// disables every hook and Client.Download behaves exactly as before.
//
// Security rules: tracked metadata never contains URLs, signed query
// parameters or tokens (Label is a caller-chosen human-readable name and
// BookkeepingPath/PartialPath are local filesystem paths).

import (
	"context"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// TransferInfo is a snapshot of one tracked transfer.
type TransferInfo struct {
	// ID is the registry ID (passed to Pause/Unpause/Stop/Cancel).
	ID string
	// DestPath is the final destination file of the transfer.
	DestPath string
	// Label is the human-readable transfer label (Request.Label or the
	// destination base name).
	Label string
	// BytesDone / TotalBytes are the latest reported byte counts (TotalBytes
	// is 0 when unknown).
	BytesDone  int64
	TotalBytes int64
	// ResumedFrom is the byte offset the latest attempt resumed from.
	ResumedFrom int64
	// Phase is the latest reported transfer phase.
	Phase Phase
	// Paused reports whether the transfer is currently paused between chunk
	// writes.
	Paused bool
	// StartedAt is when the transfer registered.
	StartedAt time.Time
}

// TransferMeta describes one transfer at registration time.
type TransferMeta struct {
	// DestPath is the final destination file.
	DestPath string
	// Label is the human-readable transfer label.
	Label string
	// BookkeepingPath is the resume-identity file of the transfer ("" when
	// the transfer runs without bookkeeping); Cancel deletes it.
	BookkeepingPath string
	// Cancel, when non-nil, is invoked by Stop/Cancel to abort the transfer
	// through its context.
	Cancel context.CancelFunc
}

// Tracker is the thread-safe registry of in-flight transfers. Every method
// is safe on a nil *Tracker (all operations become no-ops), so callers never
// need a nil check.
type Tracker struct {
	mu           sync.Mutex
	seq          atomic.Int64
	order        []string
	items        map[string]*trackedTransfer
	pausedLabels map[string]bool
}

// trackedTransfer is one registered transfer.
type trackedTransfer struct {
	info            TransferInfo
	bookkeepingPath string        // resume-identity file ("" = none)
	paused          atomic.Bool   // fast-path lock-free check for wait()
	discarded       atomic.Bool   // set by Cancel so Download cleans up after closing .partial
	resume          chan struct{} // signaled (buffered) on Unpause
	cancel          context.CancelFunc
}

// NewTracker returns an empty Tracker.
func NewTracker() *Tracker {
	return &Tracker{items: map[string]*trackedTransfer{}}
}

// Register records one in-flight transfer and returns its registry ID. A nil
// Tracker returns "" (no-op).
func (t *Tracker) Register(meta TransferMeta) string {
	if t == nil {
		return ""
	}
	id := fmt.Sprintf("x%d", t.seq.Add(1))
	tr := &trackedTransfer{
		info: TransferInfo{
			ID:        id,
			DestPath:  meta.DestPath,
			Label:     meta.Label,
			Phase:     PhaseProbing,
			StartedAt: time.Now(),
		},
		bookkeepingPath: meta.BookkeepingPath,
		resume:          make(chan struct{}, 1),
		cancel:          meta.Cancel,
	}
	t.mu.Lock()
	if t.pausedLabels[meta.Label] {
		tr.setPaused(true)
	}
	t.items[id] = tr
	t.order = append(t.order, id)
	t.mu.Unlock()
	return id
}

// Unregister removes one transfer from the registry (no-op for unknown IDs
// and nil trackers).
func (t *Tracker) Unregister(id string) {
	if t == nil || id == "" {
		return
	}
	t.mu.Lock()
	if _, ok := t.items[id]; ok {
		delete(t.items, id)
		for i, oid := range t.order {
			if oid == id {
				t.order = append(t.order[:i], t.order[i+1:]...)
				break
			}
		}
	}
	t.mu.Unlock()
}

// Update records the latest progress of one transfer (no-op for unknown IDs
// and nil trackers).
func (t *Tracker) Update(id string, phase Phase, bytesDone, totalBytes, resumedFrom int64) {
	if t == nil || id == "" {
		return
	}
	t.mu.Lock()
	if tr, ok := t.items[id]; ok {
		tr.info.Phase = phase
		tr.info.BytesDone = bytesDone
		tr.info.TotalBytes = totalBytes
		tr.info.ResumedFrom = resumedFrom
	}
	t.mu.Unlock()
}

// setPaused runs under Tracker.mu. Each transfer has one streaming loop.
func (tr *trackedTransfer) setPaused(paused bool) {
	tr.paused.Store(paused)
	tr.info.Paused = paused
	if !paused {
		select {
		case tr.resume <- struct{}{}:
		default:
		}
	}
}

func (t *Tracker) setPaused(id string, paused bool) bool {
	if t == nil || id == "" {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	tr, ok := t.items[id]
	if ok {
		tr.setPaused(paused)
	}
	return ok
}

// Pause blocks one transfer between chunks until Unpause or cancellation.
func (t *Tracker) Pause(id string) bool { return t.setPaused(id, true) }

// Unpause resumes one paused transfer.
func (t *Tracker) Unpause(id string) bool { return t.setPaused(id, false) }

// SetLabelPaused controls all files of a pull, including workers registering
// after the pause. The caller must clear the pause when the pull exits.
// It returns false when a pause request has no live transfer to pause.
func (t *Tracker) SetLabelPaused(label string, paused bool) bool {
	if t == nil || label == "" {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	found := false
	for _, tr := range t.items {
		if tr.info.Label == label {
			tr.setPaused(paused)
			found = true
		}
	}
	if !paused {
		delete(t.pausedLabels, label)
		return true
	}
	if found {
		if t.pausedLabels == nil {
			t.pausedLabels = make(map[string]bool)
		}
		t.pausedLabels[label] = true
	}
	return found
}

// LabelPaused reports the pull state even between file transfers.
func (t *Tracker) LabelPaused(label string) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.pausedLabels[label]
}

// Stop cancels one transfer through its context (a paused transfer unblocks
// and aborts). It reports whether the transfer exists.
func (t *Tracker) Stop(id string) bool {
	if t == nil || id == "" {
		return false
	}
	t.mu.Lock()
	tr, ok := t.items[id]
	t.mu.Unlock()
	if !ok {
		return false
	}
	if tr.cancel != nil {
		tr.cancel()
	}
	return true
}

// Cancel aborts one transfer through its context, deletes the staged .partial
// and its bookkeeping entry and unregisters it. It reports whether the
// transfer exists.
func (t *Tracker) Cancel(id string) bool {
	if t == nil || id == "" {
		return false
	}
	t.mu.Lock()
	tr, ok := t.items[id]
	t.mu.Unlock()
	if !ok {
		return false
	}
	tr.discarded.Store(true)
	if tr.cancel != nil {
		tr.cancel()
	}
	if tr.info.DestPath != "" {
		_ = os.Remove(tr.info.DestPath + ".partial")
	}
	if tr.bookkeepingPath != "" {
		_ = os.Remove(tr.bookkeepingPath)
	}
	t.Unregister(id)
	return true
}

// Snapshot returns a consistent copy of the registry (registration order).
// A nil Tracker returns nil.
func (t *Tracker) Snapshot() []TransferInfo {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]TransferInfo, 0, len(t.order))
	for _, id := range t.order {
		if tr, ok := t.items[id]; ok {
			out = append(out, tr.info)
		}
	}
	return out
}

// FindByLabel returns the first registered transfer with the given label
// (the pull reference the TUI matches jobs against).
func (t *Tracker) FindByLabel(label string) (TransferInfo, bool) {
	if t == nil || label == "" {
		return TransferInfo{}, false
	}
	for _, info := range t.Snapshot() {
		if info.Label == label {
			return info, true
		}
	}
	return TransferInfo{}, false
}

// lookupTransfer returns the live *trackedTransfer for id so hot-path
// streaming code can check its atomic paused/discarded flags without locking
// Tracker.mu on every chunk.
func (t *Tracker) lookupTransfer(id string) *trackedTransfer {
	if t == nil || id == "" {
		return nil
	}
	t.mu.Lock()
	tr := t.items[id]
	t.mu.Unlock()
	return tr
}

// waitTransfer blocks while tr is paused (fast-path lock-free check when
// unpaused) and returns as soon as it is unpaused or ctx is canceled.
func waitTransfer(tr *trackedTransfer, ctx context.Context) error {
	if tr == nil {
		return ctx.Err()
	}
	for tr.paused.Load() {
		select {
		case <-tr.resume:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return ctx.Err()
}

// wait blocks while the transfer is paused and returns as soon as it is
// unpaused; a cancelled context unblocks it immediately with ctx.Err(). An
// unknown or nil-tracked ID returns ctx.Err() (nil when live).
func (t *Tracker) wait(id string, ctx context.Context) error {
	if t == nil || id == "" {
		return ctx.Err()
	}
	return waitTransfer(t.lookupTransfer(id), ctx)
}
