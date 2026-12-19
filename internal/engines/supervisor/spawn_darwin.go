//go:build darwin

package supervisor

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"syscall"
	"time"
)

const (
	darwinWatchdogEnv      = "LLMMGR_INTERNAL_DARWIN_WATCHDOG"
	darwinWatchdogPGIDEnv  = "LLMMGR_INTERNAL_DARWIN_WATCHDOG_PGID"
	darwinWatchdogGraceEnv = "LLMMGR_INTERNAL_DARWIN_WATCHDOG_GRACE_MS"
	darwinWatchdogGraceMs  = 2000
	darwinWatchdogCleanMsg = 'C'
)

func init() {
	if os.Getenv(darwinWatchdogEnv) == "1" {
		runDarwinWatchdog()
		os.Exit(0)
	}
}

// runDarwinWatchdog runs inside the detached watchdog helper process. It
// blocks reading a 1-byte sentinel from inherited pipe fd 3 (whose write
// end is held exclusively by the manager process):
//
//   - Reading 'C' means the manager reaped the engine cleanly; the watchdog
//     exits immediately without signaling any process group (no PID-recycle
//     hazard).
//   - Reading EOF (0 bytes) means the manager died abruptly (e.g. SIGKILL)
//     and the kernel closed the pipe; the watchdog sends SIGTERM to the
//     engine's process group, waits up to the grace period, and escalates
//     to SIGKILL so no engine process is orphaned.
func runDarwinWatchdog() {
	pgid, err := strconv.Atoi(os.Getenv(darwinWatchdogPGIDEnv))
	if err != nil || pgid <= 0 {
		return
	}
	graceMs := darwinWatchdogGraceMs
	if raw := os.Getenv(darwinWatchdogGraceEnv); raw != "" {
		if parsed, perr := strconv.Atoi(raw); perr == nil && parsed > 0 {
			graceMs = parsed
		}
	}
	pipe := os.NewFile(3, "watchdog-pipe")
	if pipe == nil {
		return
	}
	defer func() { _ = pipe.Close() }()

	var buf [1]byte
	n, _ := pipe.Read(buf[:])
	if n == 1 && buf[0] == darwinWatchdogCleanMsg {
		return
	}

	// Abrupt manager death: terminate the engine process group.
	_ = syscall.Kill(-pgid, syscall.SIGTERM)
	deadline := time.Now().Add(time.Duration(graceMs) * time.Millisecond)
	for time.Now().Before(deadline) {
		if err := syscall.Kill(-pgid, 0); errors.Is(err, syscall.ESRCH) {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	_ = syscall.Kill(-pgid, syscall.SIGKILL)
}

// spawnDarwinWatchdog launches a detached self-reexec watchdog holding the
// read end of a pipe whose write end stays open in the manager for the
// lifetime of childPGID.
func spawnDarwinWatchdog(childPGID int) (*os.File, *exec.Cmd, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, nil, fmt.Errorf("supervisor: resolve executable for darwin watchdog: %w", err)
	}
	r, w, err := os.Pipe()
	if err != nil {
		return nil, nil, fmt.Errorf("supervisor: create darwin watchdog pipe: %w", err)
	}
	wd := exec.Command(exe)
	wd.Env = []string{
		darwinWatchdogEnv + "=1",
		darwinWatchdogPGIDEnv + "=" + strconv.Itoa(childPGID),
		darwinWatchdogGraceEnv + "=" + strconv.Itoa(darwinWatchdogGraceMs),
	}
	wd.ExtraFiles = []*os.File{r}
	wd.SysProcAttr = &syscall.SysProcAttr{
		Setsid: true,
	}
	if err := wd.Start(); err != nil {
		_ = r.Close()
		_ = w.Close()
		return nil, nil, fmt.Errorf("supervisor: start darwin watchdog: %w", err)
	}
	_ = r.Close()
	return w, wd, nil
}

// startChild spawns cmd in its own process group on Darwin and attaches a
// pipe-monitored watchdog so abrupt manager death (including SIGKILL)
// terminates the engine process group instead of orphaning it.
func startChild(cmd *exec.Cmd) *ownedChild {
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
		wdPipe, wdCmd, err := spawnDarwinWatchdog(pid)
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
		// Disarm watchdog cleanly now that the child is reaped, and reap the
		// watchdog process in the background.
		_, _ = wdPipe.Write([]byte{darwinWatchdogCleanMsg})
		_ = wdPipe.Close()
		go func() { _ = wdCmd.Wait() }()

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
