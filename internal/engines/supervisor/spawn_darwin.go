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
func startChild(cmd *exec.Cmd, watchWorkers bool) *ownedChild {
	if watchWorkers {
		cmd.WaitDelay = 2 * time.Second
	}
	c := &ownedChild{
		cmd:     cmd,
		started: make(chan error, 1),
		exited:  make(chan exitOutcome, 1),
		reaped:  make(chan struct{}),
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

		outcome := exitOutcome{err: cmd.Wait(), code: -1}
		if ps := cmd.ProcessState; ps != nil {
			outcome.code = ps.ExitCode()
			if ws, ok := ps.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
				outcome.signal = signalName(ws.Signal())
			}
		}
		// Disarm watchdog cleanly unless workers may have survived a crash.
		if !watchWorkers || outcome.err == nil {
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

// terminateProcessGroup gracefully terminates the process group led by pid
// (Setpgid sets PGID == pid): SIGTERM to -pid, wait up to gracePeriod on
// reaped, then escalate to SIGKILL on -pid and wait until reaped.
func terminateProcessGroup(pid int, gracePeriod time.Duration, reaped <-chan struct{}) {
	if pid <= 0 {
		return
	}
	select {
	case <-reaped:
		return
	default:
	}
	_ = syscall.Kill(-pid, syscall.SIGTERM)
	timer := time.NewTimer(gracePeriod)
	defer timer.Stop()
	select {
	case <-reaped:
		return
	case <-timer.C:
	}
	_ = syscall.Kill(-pid, syscall.SIGKILL)
	<-reaped
}

// signalName renders a signal as its canonical SIGxxx name.
func signalName(sig syscall.Signal) string {
	switch sig {
	case syscall.SIGHUP:
		return "SIGHUP"
	case syscall.SIGINT:
		return "SIGINT"
	case syscall.SIGQUIT:
		return "SIGQUIT"
	case syscall.SIGILL:
		return "SIGILL"
	case syscall.SIGTRAP:
		return "SIGTRAP"
	case syscall.SIGABRT:
		return "SIGABRT"
	case syscall.SIGBUS:
		return "SIGBUS"
	case syscall.SIGFPE:
		return "SIGFPE"
	case syscall.SIGKILL:
		return "SIGKILL"
	case syscall.SIGUSR1:
		return "SIGUSR1"
	case syscall.SIGSEGV:
		return "SIGSEGV"
	case syscall.SIGUSR2:
		return "SIGUSR2"
	case syscall.SIGPIPE:
		return "SIGPIPE"
	case syscall.SIGALRM:
		return "SIGALRM"
	case syscall.SIGTERM:
		return "SIGTERM"
	case syscall.SIGCHLD:
		return "SIGCHLD"
	case syscall.SIGCONT:
		return "SIGCONT"
	case syscall.SIGSTOP:
		return "SIGSTOP"
	case syscall.SIGTSTP:
		return "SIGTSTP"
	default:
		return sig.String()
	}
}
