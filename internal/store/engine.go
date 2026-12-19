package store

import (
	"errors"
	"fmt"
	"os"
	"syscall"
)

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
