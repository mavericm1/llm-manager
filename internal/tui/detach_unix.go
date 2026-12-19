//go:build linux || darwin

package tui

import (
	"os/exec"
	"syscall"
)

// configureDetachedCmd places a spawned llmmgr serve/run child into its own
// session (Setsid: true) so it survives TUI detachment without receiving
// terminal HUP/INT signals when the TUI exits.
func configureDetachedCmd(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}

// signalProcess delivers sig to pid.
func signalProcess(pid int, sig syscall.Signal) error {
	return syscall.Kill(pid, sig)
}
