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
func startChild(cmd *exec.Cmd, watchWorkers bool, shutdownGrace time.Duration) *ownedChild {
	// A worker may keep the log pipes open after the API process crashes.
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
		outcome := waitExitOutcome(cmd)
		if watchWorkers {
			// Even on a clean exit (code 0), a cooperative parent may exit
			// while a detached grandchild worker in -pgid ignores SIGTERM.
			// Terminate any remaining group members BEFORE disarming the
			// watchdog or releasing reservations.
			if processGroupAlive(c.pid) {
				terminateProcessGroupUntilGone(c.pid, shutdownGrace)
			}
			if !processGroupAlive(c.pid) {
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
