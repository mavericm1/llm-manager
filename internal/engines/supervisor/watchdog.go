//go:build darwin || linux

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
	watchdogEnv      = "LLMMGR_INTERNAL_GROUP_WATCHDOG"
	watchdogPGIDEnv  = "LLMMGR_INTERNAL_GROUP_WATCHDOG_PGID"
	watchdogGraceEnv = "LLMMGR_INTERNAL_GROUP_WATCHDOG_GRACE_MS"
	watchdogGraceMs  = 2000
	watchdogCleanMsg = 'C'
)

func init() {
	if os.Getenv(watchdogEnv) == "1" {
		runWatchdog()
		os.Exit(0)
	}
}

// runWatchdog runs inside the detached watchdog helper process. It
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
func runWatchdog() {
	pgid, err := strconv.Atoi(os.Getenv(watchdogPGIDEnv))
	if err != nil || pgid <= 0 {
		return
	}
	graceMs := watchdogGraceMs
	if raw := os.Getenv(watchdogGraceEnv); raw != "" {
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
	if n == 1 && buf[0] == watchdogCleanMsg {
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

// spawnWatchdog launches a detached self-reexec watchdog holding the
// read end of a pipe whose write end stays open in the manager for the
// lifetime of childPGID.
func spawnWatchdog(childPGID int) (*os.File, *exec.Cmd, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, nil, fmt.Errorf("supervisor: resolve executable for group watchdog: %w", err)
	}
	r, w, err := os.Pipe()
	if err != nil {
		return nil, nil, fmt.Errorf("supervisor: create group watchdog pipe: %w", err)
	}
	grace := strconv.Itoa(watchdogGraceMs)
	if v := os.Getenv(watchdogGraceEnv); v != "" {
		grace = v
	}
	wd := exec.Command(exe)
	wd.Env = []string{
		watchdogEnv + "=1",
		watchdogPGIDEnv + "=" + strconv.Itoa(childPGID),
		watchdogGraceEnv + "=" + grace,
	}
	wd.ExtraFiles = []*os.File{r}
	wd.SysProcAttr = &syscall.SysProcAttr{
		Setsid: true,
	}
	if err := wd.Start(); err != nil {
		_ = r.Close()
		_ = w.Close()
		return nil, nil, fmt.Errorf("supervisor: start group watchdog: %w", err)
	}
	_ = r.Close()
	return w, wd, nil
}
