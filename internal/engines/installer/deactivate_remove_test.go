package installer

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestDeactivateAndRemoveLifecycle(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)

	art1, _, rec1 := installVersion(t, ctx, inst, "b2001", 1, true)
	_, _, rec2 := installVersion(t, ctx, inst, "b2002", 1, false, art1)

	// rec1 is active; Remove without force must refuse.
	if _, err := inst.Remove(ctx, rec1.Digest, false); err == nil || !strings.Contains(err.Error(), "active") {
		t.Fatalf("Remove(active, force=false) = %v, want active error", err)
	}

	// Deactivate clears the active pointer (idempotent on second call).
	if err := inst.Deactivate(ctx, rec1.Name, rec1.Variant); err != nil {
		t.Fatalf("Deactivate: %v", err)
	}
	if err := inst.Deactivate(ctx, rec1.Name, rec1.Variant); err != nil {
		t.Fatalf("Deactivate (idempotent): %v", err)
	}
	views, err := inst.List(ctx)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	for _, v := range views {
		if v.Active {
			t.Fatalf("expected no active engine after Deactivate, got %s", v.Install.Digest)
		}
	}

	// Remove inactive rec1 by short (>=8 char) prefix succeeds and removes dir.
	res, err := inst.Remove(ctx, rec1.Digest[:12], false)
	if err != nil {
		t.Fatalf("Remove(inactive, prefix): %v", err)
	}
	if res.Digest != rec1.Digest {
		t.Fatalf("Remove digest = %s, want %s", res.Digest, rec1.Digest)
	}
	if _, statErr := os.Stat(rec1.InstallDir); !os.IsNotExist(statErr) {
		t.Fatalf("expected install dir %s to be deleted, stat err = %v", rec1.InstallDir, statErr)
	}

	// Pin and promote rec2: Remove without force refuses, Remove with force=true clears pointers & deletes.
	if err := inst.Promote(ctx, rec2.Digest[:12]); err != nil {
		t.Fatalf("Promote(prefix): %v", err)
	}
	if err := inst.Pin(ctx, rec2.Name, rec2.Variant, rec2.Digest); err != nil {
		t.Fatalf("Pin: %v", err)
	}
	if _, err := inst.Remove(ctx, rec2.Digest, false); err == nil {
		t.Fatal("Remove(active+pinned, force=false) succeeded; want error")
	}

	// Attach a live process lease (current PID): Remove MUST refuse even with force=true.
	startTime, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("ReadProcStartTime: %v", err)
	}
	if err := inst.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, store.ProcessLease{
			LeaseID:       "live-test-lease",
			EngineDigest:  rec2.Digest,
			PID:           os.Getpid(),
			ProcStartTime: startTime,
		})
		return nil
	}); err != nil {
		t.Fatalf("add live lease: %v", err)
	}
	if _, err := inst.Remove(ctx, rec2.Digest, true); err == nil || !strings.Contains(err.Error(), "lease") {
		t.Fatalf("Remove(live lease, force=true) = %v, want lease refusal", err)
	}

	// Clear the live lease; Remove with force=true now succeeds and cleans pointers + dir.
	if err := inst.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Leases = nil
		return nil
	}); err != nil {
		t.Fatalf("clear lease: %v", err)
	}
	if _, err := inst.Remove(ctx, rec2.Digest, true); err != nil {
		t.Fatalf("Remove(active+pinned, force=true): %v", err)
	}
	if _, statErr := os.Stat(rec2.InstallDir); !os.IsNotExist(statErr) {
		t.Fatalf("expected install dir %s to be deleted, stat err = %v", rec2.InstallDir, statErr)
	}
	remaining, err := inst.List(ctx)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(remaining) != 0 {
		t.Fatalf("remaining installs = %d, want 0", len(remaining))
	}
}
