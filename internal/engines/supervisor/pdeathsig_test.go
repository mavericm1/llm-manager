package supervisor

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// Test 6 — forced manager death Pdeathsig proof: a parent helper subprocess
// (the test binary re-executed in helper mode) starts a long-lived child
// through a real Supervisor and prints the child PID. The test then sends
// SIGKILL to the parent: Linux must deliver the owner thread's Pdeathsig
// SIGKILL to the child, so the child is gone within 3 seconds — zero
// orphans (ARCHITECTURE.md §7 step 6, §11 phase-1 exit: "killing the
// manager leaves no engine holding resources").
//
// The helper is the test binary itself (os.Args[0]), so this test is fully
// hermetic and also passes inside the Nix check sandbox.
func TestForcedManagerDeathReapsChild(t *testing.T) {
	workdir := t.TempDir()

	cmd := exec.Command(helperExePath,
		"-test.run=TestSupervisorHelperProcess",
		"--",
		"parent-pdeathsig-harness",
		"--workdir", workdir,
	)
	cmd.Env = []string{helperEnv + "=1"}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("stdout pipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start parent helper: %v", err)
	}
	// Reap the parent exactly once, in the background, to avoid a zombie
	// inside the test process.
	parentDone := make(chan error, 1)
	go func() { parentDone <- cmd.Wait() }()

	// Read the child PID the harness printed after its own Supervisor
	// reported readiness.
	scanner := bufio.NewScanner(stdout)
	if !scanner.Scan() {
		t.Fatalf("parent helper produced no output: %v", scanner.Err())
	}
	line := strings.TrimSpace(scanner.Text())
	var childPID int
	if _, err := fmt.Sscanf(line, "CHILD_PID %d", &childPID); err != nil {
		t.Fatalf("parse harness line %q: %v", line, err)
	}
	if childPID <= 0 {
		t.Fatalf("harness reported invalid child PID %d", childPID)
	}
	t.Logf("parent helper pid %d supervises child pid %d", cmd.Process.Pid, childPID)

	// Force-kill the manager (the parent helper process).
	if err := cmd.Process.Kill(); err != nil {
		t.Fatalf("SIGKILL parent helper: %v", err)
	}

	// The kernel must reap the child via Pdeathsig: gone (or zombie — the
	// signal was delivered, reaping is the new parent's job) within 3s.
	deadline := time.Now().Add(3 * time.Second)
	gone := false
	for time.Now().Before(deadline) {
		if processGone(childPID) {
			gone = true
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !gone {
		// Diagnostics: had the parent already exited?
		parentGone := processGone(cmd.Process.Pid)
		t.Fatalf("child pid %d survived forced manager death by >3s (Pdeathsig failed? parent already exited: %v)",
			childPID, parentGone)
	}

	// The parent helper must be reaped cleanly by the test process.
	select {
	case err := <-parentDone:
		if err == nil {
			t.Error("parent helper exited normally; expected SIGKILL termination")
		}
		// cmd.Wait after Kill returns *exec.ExitError (signal) — any error
		// confirms the process was terminated, not gracefully exited.
	case <-time.After(5 * time.Second):
		t.Fatal("parent helper was not reaped within 5s of SIGKILL")
	}
}

// TestSpawnProcessGroupAndPdeathsigWiring verifies the Linux spawn contract
// directly: the child runs in its own process group (Setpgid — the group ID
// equals the child PID, which is what kill(-pid, ...) targets) and is
// spawned by a thread-locked owner goroutine whose Pdeathsig SIGKILL Test 6
// proves end-to-end.
func TestSpawnProcessGroupAndPdeathsigWiring(t *testing.T) {
	port, err := ReserveLoopbackPort()
	if err != nil {
		t.Fatalf("reserve port: %v", err)
	}
	cmd := exec.Command(helperExePath,
		"-test.run=TestSupervisorHelperProcess",
		"--",
		"ready-after-ticks",
		"--port", strconv.Itoa(port),
		"--ticks", "1000000", // never ready: stays alive until reaped
	)
	cmd.Env = []string{helperEnv + "=1"}

	child := startChild(cmd, true, 2*time.Second)
	select {
	case err := <-child.started:
		if err != nil {
			t.Fatalf("startChild: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("cmd.Start did not report within 10s")
	}
	t.Cleanup(func() {
		terminateProcessGroup(child.pid, 2*time.Second, child.reaped)
		<-child.exited
	})

	// Setpgid: the child's process group ID equals its PID (group leader),
	// so terminateProcessGroup's kill(-pid, ...) reaches the whole group.
	pgid, err := procProcessGroupID(child.pid)
	if err != nil {
		t.Fatalf("read process group of pid %d: %v", child.pid, err)
	}
	if pgid != child.pid {
		t.Errorf("child pgid = %d, want %d (Setpgid group leader)", pgid, child.pid)
	}
}

// procProcessGroupID reads the process group ID for pid.
func procProcessGroupID(pid int) (int, error) {
	if runtime.GOOS != "linux" {
		return syscall.Getpgid(pid)
	}
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0, err
	}
	idx := strings.LastIndexByte(string(data), ')')
	if idx < 0 {
		return 0, fmt.Errorf("malformed /proc/%d/stat", pid)
	}
	// After comm: state(3), ppid(4), pgrp(5) → indexes 0, 1, 2.
	fields := strings.Fields(string(data[idx+2:]))
	if len(fields) < 3 {
		return 0, fmt.Errorf("malformed /proc/%d/stat: too few fields", pid)
	}
	return strconv.Atoi(fields[2])
}
