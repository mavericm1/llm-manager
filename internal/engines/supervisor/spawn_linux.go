//go:build linux

package supervisor

import (
	"os"
	"os/exec"
	"runtime"
	"syscall"
	"time"
)

// startChild spawns cmd on a dedicated owner goroutine that applies the
// Linux process semantics ARCHITECTURE.md §7 step 6 demands:
//
//   - The child runs in its own process group (Setpgid), so termination can
//     signal the whole group and descendants die with it.
//   - Pdeathsig = SIGKILL guarantees the child is killed when the manager
//     dies abruptly. Linux ties Pdeathsig to the CREATING OS THREAD, not the
//     parent process: if an ordinary goroutine spawned the child and then
//     exited, the Go runtime could tear down that OS thread and the kernel
//     would SIGKILL the live child. The owner goroutine therefore calls
//     runtime.LockOSThread(), performs cmd.Start() ON that locked thread,
//     and then stays locked on that EXACT thread blocked in cmd.Wait()
//     until the child exits and is reaped. UnlockOSThread is never called
//     before reaping.
//
// The spawn result is reported on started (buffered, exactly one delivery);
// the terminal wait outcome is delivered on exited (buffered, exactly one
// delivery) and reaped is closed once the child is fully reaped.
func startChild(cmd *exec.Cmd, watchWorkers bool) *ownedChild {
	// A worker may keep the log pipes open after the API process crashes.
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
		Setpgid:   true,
		Pdeathsig: syscall.SIGKILL,
	}
	go func() {
		runtime.LockOSThread()
		// Deliberately NO runtime.UnlockOSThread() below: this goroutine
		// keeps the creating thread alive (blocked in Wait) for the entire
		// child lifetime, which is what makes Pdeathsig correct.
		if err := cmd.Start(); err != nil {
			c.started <- err
			return
		}
		c.pid = cmd.Process.Pid
		// Pdeathsig protects only the direct child. An independent watchdog
		// owns the group cleanup if the manager dies before workers exit.
		var pipe *os.File
		var watchdog *exec.Cmd
		if watchWorkers {
			var err error
			pipe, watchdog, err = spawnWatchdog(c.pid)
			if err != nil {
				_ = syscall.Kill(-c.pid, syscall.SIGKILL)
				_ = cmd.Wait()
				c.started <- err
				return
			}
		}
		c.started <- nil
		outcome := exitOutcome{err: cmd.Wait(), code: -1}
		if ps := cmd.ProcessState; ps != nil {
			outcome.code = ps.ExitCode()
			if ws, ok := ps.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
				outcome.signal = signalName(ws.Signal())
			}
		}
		if watchWorkers {
			// On a crash, closing without the clean sentinel also cleans up
			// any remaining workers before releasing the placement reservation.
			if outcome.err == nil {
				_, _ = pipe.Write([]byte{watchdogCleanMsg})
			}
			_ = pipe.Close()
			_ = watchdog.Wait()
		}
		c.exited <- outcome
		close(c.reaped)
	}()
	return c
}

// terminateProcessGroup gracefully terminates the process group led by pid
// (the child was spawned with Setpgid, so the group ID equals the child
// PID): it sends SIGTERM to the whole group, waits up to gracePeriod on the
// single wait channel reaped (closed by the owner goroutine once the child
// is reaped), then escalates to SIGKILL on the group if the child is still
// alive and waits until it is fully reaped (ARCHITECTURE.md §7 step 5:
// "signal the process group with SIGTERM, allow a bounded grace period,
// then SIGKILL survivors and reap").
func terminateProcessGroup(pid int, gracePeriod time.Duration, reaped <-chan struct{}) {
	if pid <= 0 {
		return
	}
	// Never signal a group that is already reaped: the PID/PGID could have
	// been recycled by an unrelated process in the meantime.
	select {
	case <-reaped:
		return
	default:
	}
	// Negative PID: signal every member of the group whose PGID == pid.
	_ = syscall.Kill(-pid, syscall.SIGTERM)
	timer := time.NewTimer(gracePeriod)
	defer timer.Stop()
	select {
	case <-reaped:
		return
	case <-timer.C:
	}
	// Survivors: SIGKILL cannot be caught, blocked or ignored.
	_ = syscall.Kill(-pid, syscall.SIGKILL)
	<-reaped
}

// signalName renders a signal as its canonical SIGxxx name. syscall's own
// String() method yields POSIX names ("terminated", "killed"); the frozen
// ExitResult contract documents signal names like "SIGTERM"/"SIGKILL".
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
	case syscall.SIGSTKFLT:
		return "SIGSTKFLT"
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
