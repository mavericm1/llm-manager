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

// signalProcessGroup delivers sig to the detached child's process group
// (-pid, since Setsid: true places the child in pgid == pid), falling back
// to pid directly if the group no longer exists.
func signalProcessGroup(pid int, sig syscall.Signal) error {
	if err := syscall.Kill(-pid, sig); err != nil {
		return syscall.Kill(pid, sig)
	}
	return nil
}
