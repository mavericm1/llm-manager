//go:build linux

package store

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ReadProcStartTime reads the process start time (field 22 of
// /proc/<pid>/stat, in clock ticks since boot) for pid. It exists so a
// recycled PID can never impersonate a previously leased engine process
// (ARCHITECTURE.md §3: "Validate PID plus process start identity when
// reconciling stale leases").
func ReadProcStartTime(pid int) (uint64, error) {
	if pid <= 0 {
		return 0, fmt.Errorf("store: invalid pid %d", pid)
	}
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return 0, fmt.Errorf("store: read /proc/%d/stat: %w", pid, err)
	}
	// The comm field (field 2) may contain spaces and parentheses; find the
	// LAST ')' so the split is unambiguous.
	idx := strings.LastIndexByte(string(data), ')')
	if idx < 0 || idx+2 >= len(data) {
		return 0, fmt.Errorf("store: malformed /proc/%d/stat", pid)
	}
	// After comm: field 3 is state (index 0), so field 22 (starttime) is
	// index 19 of the remaining space-separated fields.
	fields := strings.Fields(string(data[idx+2:]))
	if len(fields) < 20 {
		return 0, fmt.Errorf("store: malformed /proc/%d/stat: too few fields", pid)
	}
	startTime, err := strconv.ParseUint(fields[19], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("store: parse /proc/%d/stat starttime: %w", pid, err)
	}
	return startTime, nil
}
