//go:build linux || darwin

package supervisor

import (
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
