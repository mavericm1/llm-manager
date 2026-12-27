package router

import (
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

const (
	testGib = uint64(1) << 30
	testMib = uint64(1) << 20
)

// testGPU builds a CUDA ledger device with usable == total (headroom is a
// LedgerFromSnapshot concern; manual constructors stay exact for tests).
func testGPU(idx int, total uint64) DeviceCapacity {
	return DeviceCapacity{
		ID:          GPUDeviceID(DeviceKindCUDA, idx),
		Kind:        DeviceKindCUDA,
		Index:       idx,
		Name:        fmt.Sprintf("NVIDIA GeForce RTX 3090 %d", idx),
		TotalBytes:  total,
		UsableBytes: total,
	}
}

// testHostRAM builds the host RAM ledger device with usable == total.
func testHostRAM(total uint64) DeviceCapacity {
	return DeviceCapacity{
		ID:          HostRAMDeviceID,
		Kind:        DeviceKindRAM,
		Index:       0,
		Name:        "System RAM",
		TotalBytes:  total,
		UsableBytes: total,
	}
}

// mustNewLedger builds a ledger or fails the test.
func mustNewLedger(t *testing.T, devices ...DeviceCapacity) *ResourceLedger {
	t.Helper()
	l, err := NewResourceLedger(devices)
	if err != nil {
		t.Fatalf("NewResourceLedger: %v", err)
	}
	return l
}

func BenchmarkLedgerTracksKind(b *testing.B) {
	devices := []DeviceCapacity{testHostRAM(64 * testGib)}
	for i := range 8 {
		devices = append(devices, testGPU(i, 24*testGib))
	}
	ledger, err := NewResourceLedger(devices)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if ledger.tracksKind(DeviceKindVulkan) {
			b.Fatal("unexpected Vulkan device")
		}
	}
}

func TestLedgerTracksOnlyPresentKinds(t *testing.T) {
	t.Parallel()
	kinds := []DeviceKind{DeviceKindRAM, DeviceKindCUDA, DeviceKindVulkan, DeviceKindSYCL, DeviceKindROCm, DeviceKindMetal}
	queries := append(kinds, "", "unknown")
	for _, kind := range kinds {
		d := DeviceCapacity{ID: GPUDeviceID(kind, 0), Kind: kind}
		if kind == DeviceKindRAM {
			d.ID = HostRAMDeviceID
		}
		ledger := mustNewLedger(t, d)
		for _, query := range queries {
			if ledger.tracksKind(query) != (query == kind) {
				t.Errorf("inventory %q incorrectly classified %q", kind, query)
			}
		}
	}
}

// deviceOf returns the snapshot entry with the given ID.
func deviceOf(t *testing.T, l *ResourceLedger, id DeviceID) DeviceCapacity {
	t.Helper()
	d, ok := findDevice(l.Snapshot(), id)
	if !ok {
		t.Fatalf("ledger has no device %q (snapshot: %+v)", id, l.Snapshot())
	}
	return d
}

func TestLedgerFromSnapshotInventory(t *testing.T) {
	t.Parallel()
	snap := hwdetect.Snapshot{
		OS:   "linux",
		Arch: "x86_64",
		Memory: hwdetect.MemoryInfo{
			TotalBytes:     64 * testGib,
			AvailableBytes: 48 * testGib,
			Confidence:     hwdetect.ConfidenceVerified,
		},
		CUDA: hwdetect.CUDAInfo{
			Available:  true,
			Confidence: hwdetect.ConfidenceVerified,
			GPUs: []hwdetect.CUDAGPU{
				{
					Index:          1, // emitted sorted by index
					Name:           "NVIDIA GeForce RTX 3090",
					TotalVRAMBytes: 24 * testGib,
					FreeVRAMBytes:  20 * testGib,
					FreeVRAMKnown:  true,
				},
				{
					Index:          0,
					Name:           "NVIDIA GeForce RTX 3090",
					TotalVRAMBytes: 24 * testGib,
					FreeVRAMBytes:  0,
					FreeVRAMKnown:  false, // "[N/A]": fall back to total
				},
			},
		},
		// Vulkan devices carry no memory fields in hwdetect: they must
		// NOT appear in the ledger (honest absence, never fabricated
		// capacity).
		Vulkan: hwdetect.VulkanInfo{
			Available:  true,
			Confidence: hwdetect.ConfidenceVerified,
			Devices: []hwdetect.VulkanDevice{
				{Name: "Some GPU", DeviceType: "DISCRETE_GPU"},
			},
		},
	}

	l := LedgerFromSnapshot(snap, DefaultHeadroomPercent)

	devices := l.Snapshot()
	if len(devices) != 3 {
		t.Fatalf("ledger devices = %d, want 3 (host-ram + 2 CUDA, no vulkan): %+v", len(devices), devices)
	}
	// Deterministic order: host-ram first, then CUDA GPUs by index.
	if devices[0].ID != HostRAMDeviceID || devices[1].ID != "cuda:0" || devices[2].ID != "cuda:1" {
		t.Errorf("device order = [%s %s %s], want [host-ram cuda:0 cuda:1]", devices[0].ID, devices[1].ID, devices[2].ID)
	}

	// Host RAM: base = MemAvailable (48 GiB), headroom 5% floored.
	host := devices[0]
	if host.Kind != DeviceKindRAM || host.TotalBytes != 64*testGib {
		t.Errorf("host RAM total = %+v, want 64 GiB total", host)
	}
	wantHostUsable := uint64(48*testGib) * 95 / 100 // exact integer reference
	if host.UsableBytes != wantHostUsable {
		t.Errorf("host RAM usable = %d, want %d (48 GiB with 5%% headroom)", host.UsableBytes, wantHostUsable)
	}

	// cuda:0 (Index 0, FreeVRAMUnknown) → base = TotalVRAMBytes (24 GiB).
	g0 := devices[1]
	if g0.Kind != DeviceKindCUDA || g0.Index != 0 || g0.TotalBytes != 24*testGib {
		t.Errorf("cuda:0 = %+v, want 24 GiB total", g0)
	}
	if want := uint64(24*testGib) * 95 / 100; g0.UsableBytes != want {
		t.Errorf("cuda:0 usable = %d, want %d (24 GiB total with 5%% headroom)", g0.UsableBytes, want)
	}

	// cuda:1 (Index 1, FreeVRAMKnown) → base = FreeVRAMBytes (20 GiB).
	g1 := devices[2]
	if want := uint64(20*testGib) * 95 / 100; g1.UsableBytes != want {
		t.Errorf("cuda:1 usable = %d, want %d (20 GiB free with 5%% headroom)", g1.UsableBytes, want)
	}
	for _, d := range devices {
		if d.ReservedBytes != 0 {
			t.Errorf("device %s starts with ReservedBytes %d, want 0", d.ID, d.ReservedBytes)
		}
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("InvariantCheck after snapshot: %v", err)
	}
}

func TestLedgerFromSnapshotUnknownAndZeroVRAM(t *testing.T) {
	snap := hwdetect.Snapshot{CUDA: hwdetect.CUDAInfo{GPUs: []hwdetect.CUDAGPU{
		{Index: 0}, // unified memory with neither counter reported
		{Index: 1, TotalVRAMBytes: 16 * testGib, FreeVRAMKnown: true},
		{Index: 2, TotalVRAMBytes: 8 * testGib},
	}}}
	l := LedgerFromSnapshot(snap, 0)
	if _, ok := findDevice(l.Snapshot(), "cuda:0"); ok {
		t.Error("unknown memory was recorded as an empty GPU")
	}
	if d := deviceOf(t, l, "cuda:1"); d.UsableBytes != 0 || d.TotalBytes != 16*testGib {
		t.Fatalf("measured zero must be enforced: %+v", d)
	}
	if d := deviceOf(t, l, "cuda:2"); d.UsableBytes != 8*testGib {
		t.Fatalf("known total missing: %+v", d)
	}
}

func TestLedgerFromSnapshotInconsistentCounters(t *testing.T) {
	snap := hwdetect.Snapshot{
		Memory: hwdetect.MemoryInfo{TotalBytes: 100, AvailableBytes: 250},
		CUDA: hwdetect.CUDAInfo{GPUs: []hwdetect.CUDAGPU{
			{Index: 0, TotalVRAMBytes: 200, FreeVRAMBytes: 900, FreeVRAMKnown: true},
			{Index: 1, FreeVRAMBytes: 100, FreeVRAMKnown: true},
		}},
	}
	l := LedgerFromSnapshot(snap, 5)
	for id, want := range map[DeviceID]uint64{HostRAMDeviceID: 95, "cuda:0": 190, "cuda:1": 95} {
		if d := deviceOf(t, l, id); d.UsableBytes != want || d.UsableBytes > d.TotalBytes {
			t.Errorf("unsafe booking on %+v, want %d", d, want)
		}
	}
}

func TestLedgerFromSnapshotHeadroomClamping(t *testing.T) {
	t.Parallel()
	snap := hwdetect.Snapshot{
		Memory: hwdetect.MemoryInfo{TotalBytes: 16 * testGib, AvailableBytes: 16 * testGib},
		CUDA: hwdetect.CUDAInfo{
			GPUs: []hwdetect.CUDAGPU{{Index: 0, TotalVRAMBytes: 8 * testGib}},
		},
	}
	// Negative headroom clamps to 0: usable == base.
	l0 := LedgerFromSnapshot(snap, -10)
	if got := deviceOf(t, l0, HostRAMDeviceID).UsableBytes; got != 16*testGib {
		t.Errorf("headroom -10: host usable = %d, want %d (no headroom)", got, 16*testGib)
	}
	// 100% headroom clamps to 0 bookable bytes.
	l100 := LedgerFromSnapshot(snap, 150)
	if got := deviceOf(t, l100, HostRAMDeviceID).UsableBytes; got != 0 {
		t.Errorf("headroom 150: host usable = %d, want 0", got)
	}
	if got := deviceOf(t, l100, "cuda:0").UsableBytes; got != 0 {
		t.Errorf("headroom 150: cuda:0 usable = %d, want 0", got)
	}
	// MemAvailable == 0 falls back to MemTotal.
	snapNoAvail := hwdetect.Snapshot{Memory: hwdetect.MemoryInfo{TotalBytes: 32 * testGib}}
	lNoAvail := LedgerFromSnapshot(snapNoAvail, 0)
	if got := deviceOf(t, lNoAvail, HostRAMDeviceID).UsableBytes; got != 32*testGib {
		t.Errorf("MemAvailable=0: host usable = %d, want MemTotal 32 GiB", got)
	}
}

func TestNewResourceLedgerValidation(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		devices []DeviceCapacity
	}{
		{"empty ID", []DeviceCapacity{{Kind: DeviceKindCUDA, Index: 0, TotalBytes: 1}}},
		{"invalid kind", []DeviceCapacity{{ID: "x:0", Kind: "tpu", Index: 0}}},
		{"negative index", []DeviceCapacity{{ID: "cuda:-1", Kind: DeviceKindCUDA, Index: -1}}},
		{"non-canonical RAM ID", []DeviceCapacity{{ID: "ram", Kind: DeviceKindRAM}}},
		{"non-canonical GPU ID", []DeviceCapacity{{ID: "cuda0", Kind: DeviceKindCUDA, Index: 0}}},
		{"duplicate IDs", []DeviceCapacity{
			testGPU(0, 8*testGib),
			testGPU(0, 8*testGib),
		}},
		{"usable exceeds total", []DeviceCapacity{{
			ID: "cuda:0", Kind: DeviceKindCUDA, TotalBytes: 8 * testGib, UsableBytes: 9 * testGib,
		}}},
		{"reserved at construction", []DeviceCapacity{{
			ID: "cuda:0", Kind: DeviceKindCUDA, TotalBytes: 8 * testGib, UsableBytes: 8 * testGib, ReservedBytes: 1,
		}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewResourceLedger(tc.devices); err == nil {
				t.Errorf("NewResourceLedger(%+v) accepted, want rejection", tc.devices)
			}
		})
	}
	// An empty inventory is valid (no bookable devices anywhere).
	if _, err := NewResourceLedger(nil); err != nil {
		t.Errorf("NewResourceLedger(nil): %v", err)
	}
}

func TestTryReserveSingleDevice(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testGPU(0, 24*testGib))

	res, err := l.TryReserve("wk-a", []Allocation{{Device: "cuda:0", Bytes: 10 * testGib}})
	if err != nil {
		t.Fatalf("TryReserve: %v", err)
	}
	if res.ID == "" || res.ResidencyKey != "wk-a" || res.CreatedAt.IsZero() {
		t.Errorf("reservation fields = %+v", res)
	}
	if len(res.Allocations) != 1 || res.Allocations[0].Device != "cuda:0" || res.Allocations[0].Bytes != 10*testGib {
		t.Errorf("reservation allocations = %+v", res.Allocations)
	}
	if got := deviceOf(t, l, "cuda:0").ReservedBytes; got != 10*testGib {
		t.Errorf("ReservedBytes = %d, want %d", got, 10*testGib)
	}
	// The remaining capacity is still bookable.
	if _, err := l.TryReserve("wk-b", []Allocation{{Device: "cuda:0", Bytes: 14 * testGib}}); err != nil {
		t.Fatalf("second TryReserve: %v", err)
	}
	// One byte over the usable capacity is rejected with the typed error.
	_, err = l.TryReserve("wk-c", []Allocation{{Device: "cuda:0", Bytes: 1}})
	if err == nil {
		t.Fatal("over-capacity TryReserve accepted, want InsufficientCapacityError")
	}
	if !errors.Is(err, ErrInsufficientCapacity) {
		t.Errorf("error %v does not wrap ErrInsufficientCapacity", err)
	}
	var ice *InsufficientCapacityError
	if !errors.As(err, &ice) {
		t.Fatalf("error %v is not *InsufficientCapacityError", err)
	}
	if len(ice.Deficits) != 1 || ice.Deficits[0].Device != "cuda:0" ||
		ice.Deficits[0].Needed != 1 || ice.Deficits[0].Free != 0 {
		t.Errorf("deficits = %+v, want one deficit for cuda:0 (needed 1, free 0)", ice.Deficits)
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("InvariantCheck: %v", err)
	}
}

func TestTryReserveAtomicAllOrNothing(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	// A multi-device request that fits books ALL devices atomically.
	if _, err := l.TryReserve("wk-ok", []Allocation{
		{Device: "cuda:0", Bytes: 8 * testGib},
		{Device: "cuda:1", Bytes: 8 * testGib},
		{Device: HostRAMDeviceID, Bytes: 2 * testGib},
	}); err != nil {
		t.Fatalf("TryReserve (fits): %v", err)
	}
	before := l.Snapshot()

	// The same request shape but cuda:1 lacks capacity: the ENTIRE
	// request must be rejected and EVERY device left 100% unchanged —
	// zero partial booking.
	_, err := l.TryReserve("wk-bad", []Allocation{
		{Device: "cuda:0", Bytes: 8 * testGib},
		{Device: "cuda:1", Bytes: 100 * testGib}, // over cuda:1's usable
	})
	if !errors.Is(err, ErrInsufficientCapacity) {
		t.Fatalf("TryReserve (over capacity) = %v, want ErrInsufficientCapacity", err)
	}
	var ice *InsufficientCapacityError
	if !errors.As(err, &ice) || len(ice.Deficits) != 1 || ice.Deficits[0].Device != "cuda:1" {
		t.Errorf("deficits = %+v, want exactly cuda:1", ice)
	}
	after := l.Snapshot()
	for i := range before {
		if before[i] != after[i] {
			t.Errorf("device %s changed on rejected reservation: %+v → %+v (zero partial booking violated)",
				before[i].ID, before[i], after[i])
		}
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("InvariantCheck after rejected reservation: %v", err)
	}
}

func TestTryReserveValidation(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testGPU(0, 8*testGib))

	cases := []struct {
		name string
		reqs []Allocation
	}{
		{"no allocations", nil},
		{"zero bytes", []Allocation{{Device: "cuda:0", Bytes: 0}}},
		{"unknown device", []Allocation{{Device: "cuda:9", Bytes: testMib}}},
		{"duplicate device", []Allocation{{Device: "cuda:0", Bytes: testMib}, {Device: "cuda:0", Bytes: testMib}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := l.TryReserve("wk", tc.reqs); err == nil {
				t.Errorf("TryReserve(%+v) accepted, want rejection", tc.reqs)
			}
			if got := deviceOf(t, l, "cuda:0").ReservedBytes; got != 0 {
				t.Errorf("validation failure still booked %d bytes", got)
			}
		})
	}
}

func TestReleaseIdempotentNeverUnderflows(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testGPU(0, 8*testGib), testHostRAM(16*testGib))

	res, err := l.TryReserve("wk", []Allocation{
		{Device: "cuda:0", Bytes: 4 * testGib},
		{Device: HostRAMDeviceID, Bytes: 2 * testGib},
	})
	if err != nil {
		t.Fatalf("TryReserve: %v", err)
	}
	if !l.Release(res.ID) {
		t.Error("first Release returned false, want true")
	}
	// Idempotent: repeated releases are no-ops and never underflow.
	if l.Release(res.ID) {
		t.Error("second Release returned true, want false (idempotent)")
	}
	if l.Release(res.ID) {
		t.Error("third Release returned true, want false (idempotent)")
	}
	if l.Release("res-does-not-exist") {
		t.Error("Release(unknown ID) returned true, want false")
	}
	if got := deviceOf(t, l, "cuda:0").ReservedBytes; got != 0 {
		t.Errorf("cuda:0 ReservedBytes = %d after release, want 0 (underflow)", got)
	}
	if got := deviceOf(t, l, HostRAMDeviceID).ReservedBytes; got != 0 {
		t.Errorf("host-ram ReservedBytes = %d after release, want 0 (underflow)", got)
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("InvariantCheck: %v", err)
	}
	// Capacity is fully usable again.
	if _, err := l.TryReserve("wk2", []Allocation{{Device: "cuda:0", Bytes: 8 * testGib}}); err != nil {
		t.Errorf("re-reserve after release: %v", err)
	}
}

func TestCanFitWithEviction(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)
	mustReserve := func(key string, allocs ...Allocation) string {
		t.Helper()
		r, err := l.TryReserve(key, allocs)
		if err != nil {
			t.Fatalf("TryReserve(%s): %v", key, err)
		}
		return r.ID
	}
	// LRU order passed to the planner: res-a (oldest, cuda:0), then
	// res-c (host RAM), then res-b (newest, cuda:1). Eviction prefixes
	// are positional: the scheduler evicts in this exact order.
	resA := mustReserve("wk-a", Allocation{Device: "cuda:0", Bytes: 20 * testGib})
	resC := mustReserve("wk-c", Allocation{Device: HostRAMDeviceID, Bytes: 40 * testGib})
	resB := mustReserve("wk-b", Allocation{Device: "cuda:1", Bytes: 10 * testGib})

	before := l.Snapshot()
	lru := []string{resA, resC, resB}

	t.Run("no eviction needed", func(t *testing.T) {
		// cuda:1 has 14 GiB free: an 8 GiB request fits as-is.
		got, ok := l.CanFitWithEviction([]Allocation{{Device: "cuda:1", Bytes: 8 * testGib}}, lru)
		if !ok || len(got) != 0 {
			t.Errorf("CanFitWithEviction = (%v, %v), want (empty, true)", got, ok)
		}
	})

	t.Run("minimal single prefix", func(t *testing.T) {
		// cuda:0 has 4 GiB free; a 10 GiB request needs exactly res-a
		// (the first LRU entry).
		got, ok := l.CanFitWithEviction([]Allocation{{Device: "cuda:0", Bytes: 10 * testGib}}, lru)
		if !ok || len(got) != 1 || got[0] != resA {
			t.Errorf("CanFitWithEviction = (%v, %v), want ([%s], true)", got, ok, resA)
		}
	})

	t.Run("multi-device minimal prefix", func(t *testing.T) {
		// cuda:0 needs res-a; host RAM needs res-c. The minimal LRU
		// prefix is [res-a, res-c] (res-b, last in LRU order, stays).
		got, ok := l.CanFitWithEviction([]Allocation{
			{Device: "cuda:0", Bytes: 10 * testGib},
			{Device: HostRAMDeviceID, Bytes: 30 * testGib},
		}, lru)
		if !ok || len(got) != 2 || got[0] != resA || got[1] != resC {
			t.Errorf("CanFitWithEviction = (%v, %v), want ([%s %s], true)", got, ok, resA, resC)
		}
	})

	t.Run("impossible even with all evictions", func(t *testing.T) {
		// 30 GiB on a 24 GiB device can never fit.
		got, ok := l.CanFitWithEviction([]Allocation{{Device: "cuda:0", Bytes: 30 * testGib}}, lru)
		if ok || got != nil {
			t.Errorf("CanFitWithEviction = (%v, %v), want (nil, false)", got, ok)
		}
	})

	t.Run("unknown evictable IDs are skipped", func(t *testing.T) {
		got, ok := l.CanFitWithEviction([]Allocation{{Device: "cuda:0", Bytes: 10 * testGib}},
			[]string{"res-already-gone", resA})
		if !ok || len(got) != 2 || got[1] != resA {
			t.Errorf("CanFitWithEviction = (%v, %v), want the full prefix ending at %s", got, ok, resA)
		}
	})

	t.Run("duplicate devices aggregate", func(t *testing.T) {
		// 4+4 = 8 GiB aggregated on cuda:0 (4 free): res-a is required.
		got, ok := l.CanFitWithEviction([]Allocation{
			{Device: "cuda:0", Bytes: 4 * testGib},
			{Device: "cuda:0", Bytes: 4 * testGib},
		}, lru)
		if !ok || len(got) != 1 || got[0] != resA {
			t.Errorf("CanFitWithEviction = (%v, %v), want ([%s], true)", got, ok, resA)
		}
	})

	t.Run("invalid requests", func(t *testing.T) {
		if got, ok := l.CanFitWithEviction([]Allocation{{Device: "cuda:9", Bytes: testMib}}, lru); ok || got != nil {
			t.Errorf("unknown device = (%v, %v), want (nil, false)", got, ok)
		}
		if got, ok := l.CanFitWithEviction([]Allocation{{Device: "cuda:0", Bytes: 0}}, lru); ok || got != nil {
			t.Errorf("zero bytes = (%v, %v), want (nil, false)", got, ok)
		}
		// Empty requests trivially fit with zero evictions.
		got, ok := l.CanFitWithEviction(nil, lru)
		if !ok || len(got) != 0 {
			t.Errorf("empty request = (%v, %v), want (empty, true)", got, ok)
		}
	})

	// The simulation NEVER modifies ledger state.
	after := l.Snapshot()
	if len(before) != len(after) {
		t.Fatalf("snapshot length changed: %d → %d", len(before), len(after))
	}
	for i := range before {
		if before[i] != after[i] {
			t.Errorf("device %s mutated by CanFitWithEviction: %+v → %+v", before[i].ID, before[i], after[i])
		}
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("InvariantCheck: %v", err)
	}
}

func TestInvariantCheckDetectsCorruption(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testGPU(0, 8*testGib))
	if _, err := l.TryReserve("wk", []Allocation{{Device: "cuda:0", Bytes: 4 * testGib}}); err != nil {
		t.Fatalf("TryReserve: %v", err)
	}
	if err := l.InvariantCheck(); err != nil {
		t.Fatalf("InvariantCheck on healthy ledger: %v", err)
	}
	// Corrupt a counter directly (same-package test access): the
	// reservation sum no longer matches ReservedBytes.
	l.mu.Lock()
	l.devices[l.byID["cuda:0"]].ReservedBytes += testGib
	l.mu.Unlock()
	if err := l.InvariantCheck(); err == nil {
		t.Error("InvariantCheck accepted a corrupted ReservedBytes counter")
	}
}

func TestLedgerConcurrentReserveRelease(t *testing.T) {
	t.Parallel()
	// 500 concurrent reserve/release operations across 10 goroutines on a
	// multi-device ledger: no double-booking, no underflow, invariants
	// intact (run under -race in CI).
	l := mustNewLedger(t,
		testHostRAM(8*testGib),
		testGPU(0, 4*testGib),
		testGPU(1, 4*testGib),
	)

	const goroutines = 10
	const perGoroutine = 50 // 500 operations total
	var mu sync.Mutex
	held := make([]string, 0, goroutines*perGoroutine)
	rejected := 0

	var wg sync.WaitGroup
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			gpu := DeviceID(fmt.Sprintf("cuda:%d", g%2))
			for i := 0; i < perGoroutine; i++ {
				res, err := l.TryReserve(fmt.Sprintf("wk-%d-%d", g, i), []Allocation{
					{Device: HostRAMDeviceID, Bytes: 512 * testMib},
					{Device: gpu, Bytes: 256 * testMib},
				})
				if err != nil {
					if !errors.Is(err, ErrInsufficientCapacity) {
						t.Errorf("unexpected TryReserve error: %v", err)
						return
					}
					mu.Lock()
					rejected++
					mu.Unlock()
					continue
				}
				mu.Lock()
				held = append(held, res.ID)
				mu.Unlock()
				// Release half of the reservations immediately; the rest
				// are released after the stress phase (double-release
				// included, proving idempotency under concurrency).
				if i%2 == 0 {
					l.Release(res.ID)
					l.Release(res.ID) // idempotent double release
				}
			}
		}(g)
	}
	wg.Wait()

	// Release everything still held (some IDs were already released).
	mu.Lock()
	for _, id := range held {
		l.Release(id)
		l.Release(id) // double release must be a no-op
	}
	mu.Unlock()

	if err := l.InvariantCheck(); err != nil {
		t.Fatalf("InvariantCheck after concurrent stress: %v", err)
	}
	for _, d := range l.Snapshot() {
		if d.ReservedBytes != 0 {
			t.Errorf("device %s: ReservedBytes = %d after full release, want 0 (leaked booking)", d.ID, d.ReservedBytes)
		}
	}
	// Every operation either booked or was rejected with the typed
	// capacity error — never anything else, never a partial booking.
	t.Logf("concurrent stress: %d held, %d rejected", len(held), rejected)
}
