//go:build !linux && !darwin

package supervisor

import (
	"context"
	"errors"
	"os/exec"
	"time"
)

// ErrUnsupportedPlatform marks process supervision on platforms without
// Linux Pdeathsig or Darwin watchdog process-group semantics.
var ErrUnsupportedPlatform = errors.New("supervisor: process supervision requires Linux or Darwin")

func verifyListener(context.Context, int, int) error { return ErrUnsupportedPlatform }

// startChild is the non-Linux stub: v1 targets Linux x86_64 only, and the
// Pdeathsig guarantee cannot be approximated elsewhere, so every spawn
// fails loudly instead of silently running without death handling.
func startChild(*exec.Cmd, bool, time.Duration) *ownedChild {
	c := &ownedChild{
		started: make(chan error, 1),
		exited:  make(chan exitOutcome, 1),
		reaped:  make(chan struct{}),
	}
	go func() {
		c.started <- ErrUnsupportedPlatform
	}()
	return c
}

// processGroupAlive is unreachable on non-Linux/Darwin.
func processGroupAlive(_ int) bool { return false }

// terminateProcessGroupUntilGone is unreachable on non-Linux/Darwin.
func terminateProcessGroupUntilGone(_ int, _ time.Duration) {}

// terminateProcessGroup is unreachable on non-Linux: startChild always
// fails there, so no child process group ever exists.
func terminateProcessGroup(_ int, _ time.Duration, _ <-chan struct{}) shutdownSignals {
	return shutdownSignals{}
}
