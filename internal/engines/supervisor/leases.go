package supervisor

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/store"
)

// This file implements the engineInventory.json lease lifecycle (frozen
// store contract, docs/contracts/store-layout.md §3.5) and the operator
// inspection helpers for `llmmgr ps` / `llmmgr logs` (workstream 1L).
//
// All persistence goes through store.Manager's typed EngineInventory store:
// every mutation is a read-modify-write transaction under the engineInventory
// flock, published atomically (sibling temp file → fsync → rename → directory
// fsync). The store is optional: a nil *store.Manager makes the supervisor
// purely in-memory (lease calls are no-ops), which keeps unit tests hermetic.

// recordLease appends one process lease to engineInventory.json.
func (s *Supervisor) recordLease(ctx context.Context, lease store.ProcessLease) error {
	if s.store == nil {
		return nil
	}
	if err := s.store.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, lease)
		return nil
	}); err != nil {
		return fmt.Errorf("supervisor: record lease %q: %w", lease.LeaseID, err)
	}
	return nil
}

// setLeaseState updates the State field of one lease (starting → ready). A
// lease that is already gone is a no-op, never an error.
func (s *Supervisor) setLeaseState(ctx context.Context, leaseID, state string) error {
	if s.store == nil {
		return nil
	}
	if err := s.store.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		for i := range doc.Leases {
			if doc.Leases[i].LeaseID == leaseID {
				doc.Leases[i].State = state
				return nil
			}
		}
		return nil
	}); err != nil {
		return fmt.Errorf("supervisor: set lease %q state: %w", leaseID, err)
	}
	return nil
}

// removeLease atomically removes one LeaseID from engineInventory.json. It
// is called by the single process waiter when the child is reaped — normal
// Stop, startup abort or crash alike.
func (s *Supervisor) removeLease(ctx context.Context, leaseID string) error {
	if s.store == nil {
		return nil
	}
	if err := s.store.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		kept := doc.Leases[:0:0]
		for _, lease := range doc.Leases {
			if lease.LeaseID != leaseID {
				kept = append(kept, lease)
			}
		}
		doc.Leases = kept
		return nil
	}); err != nil {
		return fmt.Errorf("supervisor: remove lease %q: %w", leaseID, err)
	}
	return nil
}

// removeLeaseQuiet releases one lease on a best-effort basis: a failed
// removal leaves a stale lease that the next ListLeases reconciliation
// prunes (PID gone or start-time mismatch), so it never fails a shutdown.
func (s *Supervisor) removeLeaseQuiet(ctx context.Context, leaseID string) {
	if s.store == nil {
		return
	}
	_ = s.removeLease(ctx, leaseID)
}

// ListLeases reconciles stale leases via store.ReconcileStaleLeases (a lease
// survives only when its PID is alive AND its recorded process start time
// still matches — the PID-recycling guard) and returns the active leases.
// The reconciliation result is persisted. It is the `llmmgr ps` inspection
// seam. A supervisor without a store has no leases to list.
func (s *Supervisor) ListLeases(ctx context.Context) ([]store.ProcessLease, error) {
	if s.store == nil {
		return nil, errors.New("supervisor: no store configured; no leases to list")
	}
	var leases []store.ProcessLease
	if err := s.store.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		if _, err := store.ReconcileStaleLeases(doc); err != nil {
			return err
		}
		leases = append([]store.ProcessLease(nil), doc.Leases...)
		return nil
	}); err != nil {
		return nil, fmt.Errorf("supervisor: list leases: %w", err)
	}
	return leases, nil
}

// ReadLogFile returns up to maxBytes of the persisted per-instance log file
// under paths.LogsDir() — including the output of the last failed start
// (the file survives crashes and aborts). maxBytes <= 0 returns the whole
// file. It is the `llmmgr logs` inspection seam.
func (s *Supervisor) ReadLogFile(instanceID string, maxBytes int) (string, error) {
	if err := config.ValidateSegment(instanceID); err != nil {
		return "", fmt.Errorf("supervisor: invalid instance id %q: %w", instanceID, err)
	}
	path := filepath.Join(s.paths.LogsDir(), instanceID+".log")
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("supervisor: no log file for instance %q", instanceID)
		}
		return "", fmt.Errorf("supervisor: read log file %q: %w", path, err)
	}
	if maxBytes > 0 && len(data) > maxBytes {
		data = data[len(data)-maxBytes:]
	}
	return string(data), nil
}
