//go:build !linux

package supervisor

import (
	"errors"
	"os/exec"
	"time"
)

// ErrUnsupportedPlatform marks process supervision on platforms without the
// Linux Pdeathsig/process-group semantics ARCHITECTURE.md §7 step 6 demands.
var ErrUnsupportedPlatform = errors.New("supervisor: process supervision requires Linux (v1 target)")

// startChild is the non-Linux stub: v1 targets Linux x86_64 only, and the
// Pdeathsig guarantee cannot be approximated elsewhere, so every spawn
// fails loudly instead of silently running without death handling.
func startChild(*exec.Cmd) *ownedChild {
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

// terminateProcessGroup is unreachable on non-Linux: startChild always
// fails there, so no child process group ever exists.
func terminateProcessGroup(_ int, _ time.Duration, _ <-chan struct{}) {}
