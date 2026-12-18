package store

import (
	"context"
	"testing"
)

func TestIsModelSetActive(t *testing.T) {
	m, _ := testManager(t)
	ctx := context.Background()
	digest := "aaaa"
	err := m.EngineInventory().Update(ctx, func(d *EngineInventoryDoc) error {
		d.Leases = append(d.Leases, ProcessLease{
			LeaseID: "l1", ModelSetDigest: digest, EngineDigest: "eeee",
			PID: 1, ProcStartTime: 1, State: "ready",
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	active, err := m.IsModelSetActive(ctx, digest)
	if err != nil {
		t.Fatal(err)
	}
	if !active {
		t.Error("leased model set reported inactive")
	}
	active, err = m.IsModelSetActive(ctx, "bbbb")
	if err != nil {
		t.Fatal(err)
	}
	if active {
		t.Error("unleased model set reported active")
	}
}

func TestIsEngineDigestProtected(t *testing.T) {
	m, _ := testManager(t)
	ctx := context.Background()
	err := m.EngineInventory().Update(ctx, func(d *EngineInventoryDoc) error {
		d.Pointers["llama.cpp/cpu-generic"] = EnginePointer{
			ActiveDigest:        "active-digest",
			LastKnownGoodDigest: "lkg-digest",
			PinnedDigest:        "pinned-digest",
		}
		d.Leases = append(d.Leases, ProcessLease{
			LeaseID: "l1", ModelSetDigest: "m", EngineDigest: "leased-digest",
			PID: 1, ProcStartTime: 1, State: "ready",
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, digest := range []string{"active-digest", "lkg-digest", "pinned-digest", "leased-digest"} {
		protected, err := m.IsEngineDigestProtected(ctx, digest)
		if err != nil {
			t.Fatal(err)
		}
		if !protected {
			t.Errorf("digest %q reported unprotected", digest)
		}
	}
	protected, err := m.IsEngineDigestProtected(ctx, "free-digest")
	if err != nil {
		t.Fatal(err)
	}
	if protected {
		t.Error("unreferenced digest reported protected")
	}
}
