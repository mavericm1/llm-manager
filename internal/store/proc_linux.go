//go:build linux

package store

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ReadProcStartTime reads the live process identity (field 22 of
// /proc/<pid>/stat, in clock ticks since boot). An exited process has no
// live identity and returns an error wrapping os.ErrNotExist.
func ReadProcStartTime(pid int) (uint64, error) {
	if pid <= 0 {
		return 0, fmt.Errorf("store: invalid pid %d", pid)
	}
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return 0, fmt.Errorf("store: read /proc/%d/stat: %w", pid, err)
	}
	return parseProcStartTime(pid, string(data))
}

func parseProcStartTime(pid int, stat string) (uint64, error) {
	// The comm field (field 2) may contain spaces and parentheses; find the
	// LAST ')' so the split is unambiguous.
	idx := strings.LastIndexByte(stat, ')')
	if idx < 0 || idx+2 >= len(stat) {
		return 0, fmt.Errorf("store: malformed /proc/%d/stat", pid)
	}
	// After comm: field 3 is state (index 0), so field 22 (starttime) is
	// index 19 of the remaining space-separated fields.
	fields := strings.Fields(stat[idx+2:])
	if len(fields) < 20 {
		return 0, fmt.Errorf("store: malformed /proc/%d/stat: too few fields", pid)
	}
	// Signal 0 still succeeds for an unreaped child, and its start time
	// does not change. Check the state in the same snapshot. A thread
	// group leader can exit before its workers, so retain the lease if
	// field 20 (num_threads) still includes other threads.
	switch fields[0] {
	case "Z", "X", "x":
		threads, err := strconv.ParseUint(fields[17], 10, 64)
		if err != nil {
			return 0, fmt.Errorf("store: parse /proc/%d/stat num_threads: %w", pid, err)
		}
		if threads <= 1 {
			return 0, fmt.Errorf("store: pid %d exited: %w", pid, os.ErrNotExist)
		}
	}
	startTime, err := strconv.ParseUint(fields[19], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("store: parse /proc/%d/stat starttime: %w", pid, err)
	}
	return startTime, nil
}
