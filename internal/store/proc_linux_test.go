//go:build linux

package store

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func TestProcStartTimeAndThreadGroup(t *testing.T) {
	for _, tc := range []struct {
		state   string
		threads int
		exited  bool
	}{
		{"S", 1, false},
		{"T", 1, false},
		{"Z", 2, false}, // the leader exited, a worker remains
		{"Z", 1, true},
		{"Z", 0, true},
		{"X", 1, true},
		{"X", 0, true},
		{"x", 1, true},
	} {
		// A command name can itself contain a closing parenthesis and a
		// space-delimited state. Fields 4 through 19 are unused here.
		stat := fmt.Sprintf("7 (worker) Z (a) %s %s%d 0 12345 0", tc.state, strings.Repeat("0 ", 16), tc.threads)
		start, err := parseProcStartTime(7, stat)
		if tc.exited {
			if !errors.Is(err, os.ErrNotExist) {
				t.Errorf("state %s, threads %d: want exited, got %d, %v", tc.state, tc.threads, start, err)
			}
		} else if err != nil || start != 12345 {
			t.Errorf("state %s, threads %d: want live, got %d, %v", tc.state, tc.threads, start, err)
		}
	}
	stat := "7 (worker) Z " + strings.Repeat("0 ", 16) + "invalid 0 12345 0"
	if _, err := parseProcStartTime(7, stat); err == nil || errors.Is(err, os.ErrNotExist) {
		t.Fatalf("invalid thread count should be a parse error: %v", err)
	}
}

// Keep the child unreaped until after reconciliation. A slow init process
// can leave an engine in this state after its manager dies unexpectedly.
func TestReconcileUnreapedLease(t *testing.T) {
	const helper = "LLMMGR_TEST_UNREAPED_CHILD"
	if os.Getenv(helper) == "1" {
		_, _ = os.Stdin.Read(make([]byte, 1))
		return
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestReconcileUnreapedLease$")
	cmd.Env = append(os.Environ(), helper+"=1")
	in, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = in.Close()
		_ = cmd.Wait()
	}()
	pid := cmd.Process.Pid
	start, err := ReadProcStartTime(pid)
	if err != nil {
		t.Fatal(err)
	}
	doc := NewEngineInventoryDoc()
	doc.Leases = []ProcessLease{{LeaseID: "engine", PID: pid, ProcStartTime: start}}
	if removed, err := ReconcileStaleLeases(&doc); err != nil || len(removed) != 0 {
		t.Fatalf("live child lost its lease: %v, %v", removed, err)
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	stat := fmt.Sprintf("/proc/%d/stat", pid)
	deadline := time.Now().Add(3 * time.Second)
	for {
		data, err := os.ReadFile(stat)
		if err != nil {
			t.Fatal(err)
		}
		line := string(data)
		fields := strings.Fields(line[strings.LastIndexByte(line, ')')+1:])
		if len(fields) > 17 && fields[0] == "Z" && (fields[17] == "0" || fields[17] == "1") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("child did not reach zombie state")
		}
		time.Sleep(time.Millisecond)
	}
	removed, err := ReconcileStaleLeases(&doc)
	if err != nil || len(removed) != 1 || len(doc.Leases) != 0 {
		t.Fatalf("unreaped child still leased: kept %d, removed %d, err %v", len(doc.Leases), len(removed), err)
	}
}
