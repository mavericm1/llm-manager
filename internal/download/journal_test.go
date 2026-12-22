package download

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestActivityWriterRoundTrip(t *testing.T) {
	dir := ActivityDir(t.TempDir())
	w, err := NewActivityWriter(dir, "hf:org/repo", "", 4242, 777)
	if err != nil {
		t.Fatalf("NewActivityWriter: %v", err)
	}
	// The initial resolving snapshot is visible cross-process at once.
	recs, err := ListActivityRecords(dir)
	if err != nil || len(recs) != 1 {
		t.Fatalf("initial records = %d (%v), want 1", len(recs), err)
	}
	if recs[0].Status != ActivityActive || recs[0].Phase != "resolving" || recs[0].PID != 4242 || recs[0].ProcStartTime != 777 {
		t.Fatalf("initial record = %+v", recs[0])
	}

	w.Update(ActivityUpdate{
		CanonicalRef: "hf:org/repo@abc123",
		Phase:        "downloading",
		Detail:       "model.gguf",
		DestPath:     "/models/org/repo/abc/model.gguf",
		BytesDone:    50, TotalBytes: 100, ResumedFrom: 10,
		MembersDone: 0, MembersTotal: 1,
	})
	w.Finalize(ActivityComplete, "org/repo@abc123", nil)
	// A second finalize is a no-op (the first terminal status stands).
	w.Finalize(ActivityFailed, "", errors.New("late failure"))

	recs, err = ListActivityRecords(dir)
	if err != nil || len(recs) != 1 {
		t.Fatalf("records = %d (%v), want 1", len(recs), err)
	}
	r := recs[0]
	if r.Status != ActivityComplete || r.Display != "org/repo@abc123" || r.CanonicalRef != "hf:org/repo@abc123" ||
		r.BytesDone != 50 || r.TotalBytes != 100 || r.ResumedFrom != 10 || r.DestPath == "" || r.Err != "" {
		t.Fatalf("finalized record = %+v", r)
	}
	if _, err := os.Stat(r.Path); err != nil {
		t.Fatalf("record file missing: %v", err)
	}
	// No .tmp litter from the atomic writes.
	if matches, _ := filepath.Glob(filepath.Join(dir, "*.tmp")); len(matches) != 0 {
		t.Fatalf("tmp files left behind: %v", matches)
	}
}

func TestListActivityRecordsSkipsMalformedAndMissing(t *testing.T) {
	dir := ActivityDir(t.TempDir())
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "junk.json"), []byte("{nope"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "empty.json"), []byte(`{"pid":0,"ref":""}`), 0o600); err != nil {
		t.Fatal(err)
	}
	recs, err := ListActivityRecords(dir)
	if err != nil || len(recs) != 0 {
		t.Fatalf("records = %d (%v), want 0", len(recs), err)
	}
	recs, err = ListActivityRecords(filepath.Join(t.TempDir(), "does-not-exist"))
	if err != nil || recs != nil {
		t.Fatalf("missing dir = %v (%v), want nil,nil", recs, err)
	}
}

func TestActivityWriterRejectsBadArgs(t *testing.T) {
	if got := ActivityDir(""); got != "" {
		t.Fatalf("ActivityDir(\"\") = %q, want empty", got)
	}
	if w, err := NewActivityWriter("", "hf:o/r", "", 1, 1); err == nil || w != nil {
		t.Fatalf("empty dir = %v,%v, want nil,error", w, err)
	}
	if w, err := NewActivityWriter("x", " ", "", 1, 1); err == nil || w != nil {
		t.Fatalf("empty ref = %v,%v, want nil,error", w, err)
	}
	// Now must be monotonic-ish sane for liveness fallbacks.
	if time.Now().IsZero() {
		t.Fatal("clock sanity")
	}
}
