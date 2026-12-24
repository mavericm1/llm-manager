//go:build linux || darwin

package supervisor

import (
	"os/exec"
	"strconv"
	"syscall"
	"testing"
	"time"
)

// An independent worker has no parent-death signal. Closing the manager
// pipe without a clean sentinel must stop the entire group.
func TestWatchdogPipeEOFStopsGroup(t *testing.T) {
	t.Setenv(watchdogGraceEnv, "100")
	port, err := ReserveLoopbackPort()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(helperExePath, "-test.run=TestSupervisorHelperProcess", "--", "ignore-sigterm", "--port", strconv.Itoa(port))
	cmd.Env = []string{helperEnv + "=1"}
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cmd.Process.Kill() }()
	pipe, watchdog, err := spawnWatchdog(cmd.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	if err := pipe.Close(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case <-time.After(6 * time.Second):
		t.Fatal("worker survived watchdog EOF")
	case err := <-done:
		if err == nil {
			t.Fatal("worker exited without signal")
		}
		if !cmd.ProcessState.Sys().(syscall.WaitStatus).Signaled() {
			t.Fatal("worker did not exit on signal")
		}
	}
	if err := watchdog.Wait(); err != nil {
		t.Fatal(err)
	}
}
