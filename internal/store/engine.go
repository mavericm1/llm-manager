package store

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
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

// ProcessAlive reports whether pid currently exists. A process owned by
// another user (EPERM) still counts as alive.
func ProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}

// ReconcileStaleLeases prunes leases whose process is gone or whose PID has
// been recycled (the recorded process start time no longer matches the live
// process). It returns the removed leases and mutates doc in place. A lease
// is kept only when its PID is alive AND its start time matches — both
// conditions per ARCHITECTURE.md §3.
func ReconcileStaleLeases(doc *EngineInventoryDoc) ([]ProcessLease, error) {
	if doc == nil {
		return nil, errors.New("store: nil engine inventory document")
	}
	kept := doc.Leases[:0:0]
	var removed []ProcessLease
	for _, lease := range doc.Leases {
		live, err := leaseProcessMatches(lease)
		if err != nil {
			return nil, err
		}
		if live {
			kept = append(kept, lease)
		} else {
			removed = append(removed, lease)
		}
	}
	doc.Leases = kept
	return removed, nil
}

// leaseProcessMatches reports whether the lease's PID is alive and its
// recorded start time matches the live process.
func leaseProcessMatches(lease ProcessLease) (bool, error) {
	if !ProcessAlive(lease.PID) {
		return false, nil
	}
	startTime, err := ReadProcStartTime(lease.PID)
	if err != nil {
		// The process existed a moment ago but /proc is unreadable
		// (exiting race): treat as not matching rather than failing the
		// whole reconciliation.
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, fmt.Errorf("store: lease %q: %w", lease.LeaseID, err)
	}
	return startTime == lease.ProcStartTime, nil
}
