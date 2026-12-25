//go:build darwin

package supervisor

import (
	"os/exec"
	"syscall"
	"time"
)

// startChild spawns cmd in its own process group on Darwin and attaches a
// pipe-monitored watchdog so abrupt manager death (including SIGKILL)
// terminates the engine process group instead of orphaning it.
func startChild(cmd *exec.Cmd, watchWorkers bool, shutdownGrace time.Duration) *ownedChild {
	if watchWorkers {
		cmd.WaitDelay = 2 * time.Second
	}
	c := &ownedChild{
		cmd:          cmd,
		watchWorkers: watchWorkers,
		started:      make(chan error, 1),
		exited:       make(chan exitOutcome, 1),
		reaped:       make(chan struct{}),
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{
		Setpgid: true,
	}
	go func() {
		if err := cmd.Start(); err != nil {
			c.started <- err
			return
		}
		pid := cmd.Process.Pid
		wdPipe, wdCmd, err := spawnWatchdog(pid)
		if err != nil {
			_ = syscall.Kill(-pid, syscall.SIGKILL)
			_ = cmd.Wait()
			c.started <- err
			return
		}
		c.pid = pid
		c.started <- nil

		outcome := waitExitOutcome(cmd)
		if watchWorkers && processGroupAlive(pid) {
			terminateProcessGroupUntilGone(pid, shutdownGrace)
		}
		// Disarm watchdog cleanly once the process group is gone.
		if !watchWorkers || !processGroupAlive(pid) {
			_, _ = wdPipe.Write([]byte{watchdogCleanMsg})
			_ = wdPipe.Close()
			go func() { _ = wdCmd.Wait() }()
		} else {
			_ = wdPipe.Close()
			_ = wdCmd.Wait()
		}

		c.exited <- outcome
		close(c.reaped)
	}()
	return c
}
