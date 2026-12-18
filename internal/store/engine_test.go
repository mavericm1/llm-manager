package store

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestReadProcStartTimeCurrentProcess(t *testing.T) {
	start, err := ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("ReadProcStartTime(self): %v", err)
	}
	if start == 0 {
		t.Error("start time of self is 0")
	}
	// Deterministic across calls.
	start2, err := ReadProcStartTime(os.Getpid())
	if err != nil || start2 != start {
		t.Errorf("start time not stable: %d vs %d (%v)", start, start2, err)
	}
}

func TestReadProcStartTimeInvalidPID(t *testing.T) {
	if _, err := ReadProcStartTime(0); err == nil {
		t.Error("pid 0 accepted")
	}
	if _, err := ReadProcStartTime(-1); err == nil {
		t.Error("negative pid accepted")
	}
	// A PID that cannot exist: beyond the kernel pid_max on Linux.
	if _, err := ReadProcStartTime(4194305); err == nil {
		t.Error("nonexistent pid accepted")
	}
}

func TestReconcileStaleLeases(t *testing.T) {
	selfPID := os.Getpid()
	selfStart, err := ReadProcStartTime(selfPID)
	if err != nil {
		t.Fatal(err)
	}

	// Spawn a short-lived child (this same test binary, exiting
	// immediately) and use its now-dead PID. Hermetic: no /bin/true
	// dependency inside the Nix sandbox.
	cmd := exec.Command(os.Args[0], "-test.run=TestHelperProcessNothing")
	if err := cmd.Run(); err != nil {
		t.Fatalf("spawn helper: %v", err)
	}
	deadPID := cmd.Process.Pid

	live := ProcessLease{
		LeaseID: "live", PID: selfPID, ProcStartTime: selfStart,
		ModelSetDigest: strings.Repeat("m", 64), EngineDigest: strings.Repeat("e", 64),
		State: "ready",
	}
	dead := ProcessLease{
		LeaseID: "dead", PID: deadPID, ProcStartTime: 12345,
		ModelSetDigest: strings.Repeat("m", 64), EngineDigest: strings.Repeat("e", 64),
		State: "ready",
	}
	recycled := ProcessLease{
		LeaseID: "recycled", PID: selfPID, ProcStartTime: selfStart + 999999,
		ModelSetDigest: strings.Repeat("m", 64), EngineDigest: strings.Repeat("e", 64),
		State: "ready",
	}

	doc := NewEngineInventoryDoc()
	doc.Leases = []ProcessLease{live, dead, recycled}

	removed, err := ReconcileStaleLeases(&doc)
	if err != nil {
		t.Fatalf("ReconcileStaleLeases: %v", err)
	}
	if len(doc.Leases) != 1 || doc.Leases[0].LeaseID != "live" {
		t.Errorf("live lease not kept: %+v", doc.Leases)
	}
	if len(removed) != 2 {
		t.Fatalf("removed %d leases, want 2", len(removed))
	}
	ids := map[string]bool{}
	for _, r := range removed {
		ids[r.LeaseID] = true
	}
	if !ids["dead"] || !ids["recycled"] {
		t.Errorf("wrong leases removed: %v", ids)
	}
}
