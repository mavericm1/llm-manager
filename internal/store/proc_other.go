//go:build !linux && !darwin

package store

import (
	"fmt"
	"os"
)

// ReadProcStartTime is unsupported on this platform.
func ReadProcStartTime(pid int) (uint64, error) {
	return 0, fmt.Errorf("store: process start time unavailable on this platform for pid %d: %w", pid, os.ErrNotExist)
}
