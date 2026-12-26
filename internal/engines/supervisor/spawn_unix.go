//go:build linux || darwin

package supervisor

import (
	"errors"
	"os/exec"
	"syscall"
	"time"
)

func waitExitOutcome(cmd *exec.Cmd) exitOutcome {
	outcome := exitOutcome{err: cmd.Wait(), code: -1}
	if ps := cmd.ProcessState; ps != nil {
		outcome.code = ps.ExitCode()
		if ws, ok := ps.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
			outcome.signal = signalName(ws.Signal())
		}
	}
	return outcome
}

// processGroupAlive reports whether any process still belongs to process group
// pgid. Only ESRCH proves the group is completely gone.
func processGroupAlive(pgid int) bool {
	if pgid <= 0 {
		return false
	}
	err := syscall.Kill(-pgid, 0)
	return !errors.Is(err, syscall.ESRCH)
}

// terminateProcessGroupUntilGone sends SIGTERM to -pgid, polls
// processGroupAlive up to grace, and if any member survives escalates to
// SIGKILL on -pgid and polls briefly (up to 2s) until ESRCH.
func terminateProcessGroupUntilGone(pgid int, grace time.Duration) {
	if pgid <= 0 || !processGroupAlive(pgid) {
		return
	}
	_ = syscall.Kill(-pgid, syscall.SIGTERM)
	const pollInterval = 20 * time.Millisecond
	if grace > 0 {
		deadline := time.Now().Add(grace)
		for time.Now().Before(deadline) {
			if !processGroupAlive(pgid) {
				return
			}
			remaining := time.Until(deadline)
			if remaining <= 0 {
				break
			}
			if remaining > pollInterval {
				remaining = pollInterval
			}
			time.Sleep(remaining)
		}
	}
	if !processGroupAlive(pgid) {
		return
	}
	_ = syscall.Kill(-pgid, syscall.SIGKILL)
	const killWait = 2 * time.Second
	killDeadline := time.Now().Add(killWait)
	for time.Now().Before(killDeadline) {
		if !processGroupAlive(pgid) {
			return
		}
		remaining := time.Until(killDeadline)
		if remaining <= 0 {
			break
		}
		if remaining > pollInterval {
			remaining = pollInterval
		}
		time.Sleep(remaining)
	}
}

// terminateProcessGroup gracefully terminates the process group led by pid
// (Setpgid sets PGID == pid): SIGTERM to -pid, wait up to gracePeriod on
// reaped, then escalate to SIGKILL on -pid and wait until reaped. Report
// only signals successfully sent, since the child can exit before either.
func terminateProcessGroup(pid int, gracePeriod time.Duration, reaped <-chan struct{}) (sent shutdownSignals) {
	if pid <= 0 {
		return sent
	}
	select {
	case <-reaped:
		return sent
	default:
	}
	sent.term = syscall.Kill(-pid, syscall.SIGTERM) == nil
	timer := time.NewTimer(gracePeriod)
	defer timer.Stop()
	select {
	case <-reaped:
		return sent
	case <-timer.C:
	}
	sent.kill = syscall.Kill(-pid, syscall.SIGKILL) == nil
	<-reaped
	return sent
}

// signalName renders a POSIX signal as its canonical SIGxxx name.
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
