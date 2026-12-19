//go:build !linux && !darwin

package tui

import (
	"os"
	"os/exec"
	"syscall"
)

// configureDetachedCmd is a no-op on platforms without POSIX Setsid.
func configureDetachedCmd(_ *exec.Cmd) {}

// signalProcess delivers sig to pid via os.FindProcess.
func signalProcess(pid int, sig syscall.Signal) error {
	proc, err := os.FindProcess(pid)
	if err != nil {
		return err
	}
	return proc.Signal(sig)
}

// signalProcessGroup falls back to signalProcess on non-POSIX hosts.
func signalProcessGroup(pid int, sig syscall.Signal) error {
	return signalProcess(pid, sig)
}
