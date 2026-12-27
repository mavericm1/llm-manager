// Per-device resource accounting (workstream 3D, ARCHITECTURE.md §11 Phase 3):
// a thread-safe capacity ledger that tracks every bookable device (host RAM
// and each GPU) so multiple engines can coexist without double-booking
// memory. ARCHITECTURE.md §11 Phase 3 exit: "mixed workloads can coexist,
// drain and recover without double-booking reservations".
//
// Design rules:
//
//   - Every device carries a safety headroom: UsableBytes is always strictly
//     below the raw capacity (default 5%, ARCHITECTURE.md §8: free VRAM is a
//     changing snapshot; preflight is advisory) so the ledger never books
//     100.0% of VRAM/RAM.
//   - Reservations are atomic and all-or-nothing: a multi-device request
//     either books EVERY requested device or leaves the ENTIRE ledger
//     100% unchanged — zero partial booking, zero double-booking.
//   - Release is idempotent and can never underflow ReservedBytes; it is
//     safe from defer/reap paths.
//   - CanFitWithEviction is a pure simulation for the 3E scheduler: it
//     computes the minimal LRU-ordered eviction prefix that would make a
//     request fit, without mutating any ledger state.
//
// Stdlib-only by contract: this file imports only the standard library and
// internal/hwdetect (the frozen 1I snapshot types).
package router

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// DefaultHeadroomPercent is the default safety headroom applied by
// LedgerFromSnapshot: UsableBytes is floored to (100 - headroom)% of the
// observed capacity so the ledger never books 100.0% of VRAM/RAM.
const DefaultHeadroomPercent = 5.0

// DeviceID is the canonical per-device identifier string used across the
// ledger, placements and reservations: "host-ram", "cuda:0", "cuda:1",
// "vulkan:0", ...
type DeviceID string

// HostRAMDeviceID is the canonical device ID for host system RAM.
const HostRAMDeviceID DeviceID = "host-ram"

// GPUDeviceID builds the canonical device ID of a GPU device of the given
// kind and index (e.g. ("cuda", 0) → "cuda:0").
func GPUDeviceID(kind DeviceKind, index int) DeviceID {
	return DeviceID(fmt.Sprintf("%s:%d", kind, index))
}

// DeviceKind classifies a ledger device.
type DeviceKind string

const (
	// DeviceKindRAM is host system RAM.
	DeviceKindRAM DeviceKind = "ram"
	// DeviceKindCUDA is an NVIDIA CUDA device.
	DeviceKindCUDA DeviceKind = "cuda"
	// DeviceKindVulkan is a Vulkan device.
	DeviceKindVulkan DeviceKind = "vulkan"
	DeviceKindSYCL   DeviceKind = "sycl"
	DeviceKindROCm   DeviceKind = "rocm"
	// DeviceKindMetal is an Apple Metal GPU device (macOS).
	DeviceKindMetal DeviceKind = "metal"
)

// deviceKindBit assigns each supported kind a distinct inventory bit.
// Unknown backends match no inventory and fail device validation.
func deviceKindBit(k DeviceKind) uint8 {
	switch k {
	case DeviceKindRAM:
		return 1 << 0
	case DeviceKindCUDA:
		return 1 << 1
	case DeviceKindVulkan:
		return 1 << 2
	case DeviceKindSYCL:
		return 1 << 3
	case DeviceKindROCm:
		return 1 << 4
	case DeviceKindMetal:
		return 1 << 5
	default:
		return 0
	}
}

// DeviceCapacity is one bookable device in the resource ledger.
type DeviceCapacity struct {
	// ID is the canonical device identifier ("host-ram", "cuda:0", ...).
	ID DeviceID `json:"id"`
	// Kind is the device class ("ram", "cuda", "vulkan").
	Kind DeviceKind `json:"kind"`
	// Index is the device index (host RAM is always 0).
	Index int `json:"index"`
	// Name is the human-readable device name (GPU marketing name,
	// "System RAM" for host RAM).
	Name string `json:"name"`
	// TotalBytes is the raw device capacity in exact bytes.
	TotalBytes uint64 `json:"total_bytes"`
	// UsableBytes is the bookable capacity after the safety headroom:
	// the ledger NEVER books more than UsableBytes on this device, so
	// 100.0% of VRAM/RAM is never reserved (ARCHITECTURE.md §8: free
	// capacity is a changing snapshot).
	UsableBytes uint64 `json:"usable_bytes"`
	// ReservedBytes is the sum of all active reservations on this device.
	ReservedBytes uint64 `json:"reserved_bytes"`
}

// FreeBytes returns the currently bookable capacity on the device
// (UsableBytes - ReservedBytes), saturating at 0.
func (d DeviceCapacity) FreeBytes() uint64 {
	if d.ReservedBytes >= d.UsableBytes {
		return 0
	}
	return d.UsableBytes - d.ReservedBytes
}

// Allocation is one per-device byte request inside a reservation.
type Allocation struct {
	// Device is the canonical device the bytes are booked on.
	Device DeviceID `json:"device"`
	// Bytes is the amount booked on Device (must be > 0).
	Bytes uint64 `json:"bytes"`
}

// Reservation is one committed, atomic multi-device booking.
type Reservation struct {
	// ID uniquely identifies the reservation within its ledger.
	ID string `json:"id"`
	// ResidencyKey is the residency key of the workload holding the
	// reservation (observability / 3E scheduler bookkeeping).
	ResidencyKey string `json:"residency_key"`
	// Allocations are the booked per-device allocations.
	Allocations []Allocation `json:"allocations"`
	// CreatedAt is when the reservation was committed.
	CreatedAt time.Time `json:"created_at"`
}

// clone returns a deep copy of the reservation.
func (r *Reservation) clone() *Reservation {
	out := *r
	out.Allocations = append([]Allocation(nil), r.Allocations...)
	return &out
}

// ErrInsufficientCapacity is the sentinel wrapped by
// InsufficientCapacityError: the request does not fit on at least one
// device and NOTHING was booked.
var ErrInsufficientCapacity = errors.New("router: insufficient device capacity")

// DeviceDeficit details one device that could not satisfy its requested
// allocation.
type DeviceDeficit struct {
	// Device is the device that lacks capacity.
	Device DeviceID `json:"device"`
	// Needed is the requested byte count for Device.
	Needed uint64 `json:"needed"`
	// Free is the currently bookable free capacity on Device.
	Free uint64 `json:"free"`
}

// InsufficientCapacityError reports an atomic reservation rejection: the
// request did not fit and the ledger was left COMPLETELY unchanged (zero
// partial booking). Deficits detail every device that lacked capacity.
type InsufficientCapacityError struct {
	// Deficits lists every device that could not satisfy its allocation,
	// in request order.
	Deficits []DeviceDeficit `json:"deficits"`
}

// Error implements the error interface.
func (e *InsufficientCapacityError) Error() string {
	parts := make([]string, 0, len(e.Deficits))
	for _, d := range e.Deficits {
		parts = append(parts, fmt.Sprintf("%s needs %d bytes but only %d free", d.Device, d.Needed, d.Free))
	}
	return fmt.Sprintf("%s: %s", ErrInsufficientCapacity.Error(), strings.Join(parts, "; "))
}

// Unwrap reports the ErrInsufficientCapacity sentinel (errors.Is support).
func (e *InsufficientCapacityError) Unwrap() error { return ErrInsufficientCapacity }

// ResourceLedger is the thread-safe per-device capacity ledger. All
// mutations (TryReserve, Release) are atomic under a single mutex; every
// reservation is all-or-nothing across ALL of its devices.
type ResourceLedger struct {
	mu           sync.Mutex
	devices      []DeviceCapacity        // deterministic insertion order
	byID         map[DeviceID]int        // ID → index into devices
	kinds        uint8                   // immutable device kind mask
	reservations map[string]*Reservation // reservation ID → reservation
	seq          int64                   // reservation ID counter
}

// NewResourceLedger builds a ledger from an explicit device inventory — the
// deterministic constructor for tests and for callers that compute their own
// UsableBytes headroom. It validates the inventory: unique device IDs,
// valid kinds, non-negative indexes, UsableBytes <= TotalBytes and
// ReservedBytes == 0 (reservations always start empty; a nonzero counter
// without backing reservations would break InvariantCheck). The device slice
// is copied: the caller keeps ownership of its input.
func NewResourceLedger(devices []DeviceCapacity) (*ResourceLedger, error) {
	l := &ResourceLedger{
		byID:         map[DeviceID]int{},
		reservations: map[string]*Reservation{},
	}
	for i, d := range devices {
		kind := deviceKindBit(d.Kind)
		switch {
		case d.ID == "":
			return nil, fmt.Errorf("router: ledger device %d has an empty ID", i)
		case kind == 0:
			return nil, fmt.Errorf("router: ledger device %q has invalid kind %q", d.ID, d.Kind)
		case d.Index < 0:
			return nil, fmt.Errorf("router: ledger device %q has negative index %d", d.ID, d.Index)
		}
		if d.Kind == DeviceKindRAM && d.ID != HostRAMDeviceID {
			return nil, fmt.Errorf("router: RAM device %q must use the canonical ID %q", d.ID, HostRAMDeviceID)
		}
		if d.Kind != DeviceKindRAM && d.ID != GPUDeviceID(d.Kind, d.Index) {
			return nil, fmt.Errorf("router: %s device index %d must use the canonical ID %q, got %q",
				d.Kind, d.Index, GPUDeviceID(d.Kind, d.Index), d.ID)
		}
		if _, dup := l.byID[d.ID]; dup {
			return nil, fmt.Errorf("router: duplicate ledger device %q", d.ID)
		}
		if d.UsableBytes > d.TotalBytes {
			return nil, fmt.Errorf("router: ledger device %q: UsableBytes %d exceeds TotalBytes %d", d.ID, d.UsableBytes, d.TotalBytes)
		}
		if d.ReservedBytes != 0 {
			return nil, fmt.Errorf("router: ledger device %q: ReservedBytes %d != 0 at construction (reservations must start empty)", d.ID, d.ReservedBytes)
		}
		l.byID[d.ID] = len(l.devices)
		l.kinds |= kind
		l.devices = append(l.devices, d)
	}
	return l, nil
}

// LedgerFromSnapshot constructs the per-device capacity inventory from a
// hardware snapshot (ARCHITECTURE.md §8):
//
//   - host RAM ("host-ram"): TotalBytes from MemTotal; the booking base is
//     MemAvailable when > 0, else MemTotal;
//   - CUDA GPUs with a measured budget use reported free memory capped
//     at the total, or the total alone when free memory is unknown.
//     Devices with neither counter are untracked.
//   - Vulkan devices are NOT tracked: hwdetect.VulkanDevice carries no
//     memory fields, so their capacity is unknown — honest absence, never
//     fabricated capacity (ARCHITECTURE.md §8).
//
// When only a free or available reading exists, it is a conservative
// lower bound on capacity. Every device's UsableBytes is the booking base floored to
// (100 - headroomPct)% so the ledger never books 100.0% of RAM/VRAM.
// headroomPct is clamped into [0, 100]; callers normally pass
// DefaultHeadroomPercent (5). GPUs are emitted sorted by index for a
// deterministic inventory.
func LedgerFromSnapshot(snap hwdetect.Snapshot, headroomPct float64) *ResourceLedger {
	if math.IsNaN(headroomPct) {
		headroomPct = DefaultHeadroomPercent
	}
	if headroomPct < 0 {
		headroomPct = 0
	}
	if headroomPct > 100 {
		headroomPct = 100
	}
	scale := (100.0 - headroomPct) / 100.0

	devices := make([]DeviceCapacity, 0, 1+len(snap.CUDA.GPUs))
	// Host RAM: MemAvailable when reported, else MemTotal.
	ramBase := snap.Memory.TotalBytes
	if snap.Memory.AvailableBytes > 0 {
		ramBase = snap.Memory.AvailableBytes
		if snap.Memory.TotalBytes > 0 {
			ramBase = min(ramBase, snap.Memory.TotalBytes)
		}
	}
	devices = append(devices, DeviceCapacity{
		ID:          HostRAMDeviceID,
		Kind:        DeviceKindRAM,
		Index:       0,
		Name:        "System RAM",
		TotalBytes:  max(snap.Memory.TotalBytes, ramBase),
		UsableBytes: scaleDown(ramBase, scale),
	})
	// CUDA GPUs, sorted by index for determinism. Duplicate indices (a
	// malformed probe result) are dropped: the ledger requires unique IDs.
	gpus := append([]hwdetect.CUDAGPU(nil), snap.CUDA.GPUs...)
	sort.Slice(gpus, func(i, j int) bool { return gpus[i].Index < gpus[j].Index })
	seenIndex := make(map[int]bool, len(gpus))
	for _, g := range gpus {
		if g.Index < 0 || seenIndex[g.Index] {
			continue
		}
		base, known := g.VRAMBudget()
		if !known {
			continue
		}
		seenIndex[g.Index] = true
		devices = append(devices, DeviceCapacity{
			ID:          GPUDeviceID(DeviceKindCUDA, g.Index),
			Kind:        DeviceKindCUDA,
			Index:       g.Index,
			Name:        g.Name,
			TotalBytes:  max(g.TotalVRAMBytes, base),
			UsableBytes: scaleDown(base, scale),
		})
	}
	// Vulkan devices are intentionally absent: hwdetect reports no Vulkan
	// memory fields (ARCHITECTURE.md §8: never fabricate capacity).

	// The snapshot inventory always satisfies the constructor invariants
	// (usable <= total, reserved == 0), so the error is unreachable.
	l, err := NewResourceLedger(devices)
	if err != nil {
		// Defensive: scaleDown can never exceed the base, and bases never
		// exceed totals here. Surface it rather than return a broken ledger.
		panic(fmt.Sprintf("router: internal ledger construction failed: %v", err))
	}
	return l
}

// scaleDown floors base × scale (scale in [0, 1]) to exact bytes.
func scaleDown(base uint64, scale float64) uint64 {
	if scale <= 0 || base == 0 {
		return 0
	}
	v := math.Floor(float64(base) * scale)
	if v >= float64(base) {
		return base
	}
	return uint64(v)
}

// TryReserve atomically books reqs across all devices under the ledger
// mutex. Validation: reqs must be non-empty, every Bytes must be > 0, every
// Device must be a known ledger device, and no device may appear twice in
// one request.
//
// All-or-nothing: EVERY requested device must satisfy
// ReservedBytes + Bytes <= UsableBytes; if ANY device lacks capacity the
// call returns *InsufficientCapacityError (wrapping ErrInsufficientCapacity,
// detailing every deficit device with needed/free bytes) and leaves ALL
// device reservations 100% UNCHANGED — zero partial booking, zero
// double-booking. When every device fits, all allocations are recorded
// atomically and the *Reservation is returned.
func (l *ResourceLedger) TryReserve(residencyKey string, reqs []Allocation) (*Reservation, error) {
	if len(reqs) == 0 {
		return nil, errors.New("router: reservation requires at least one allocation")
	}
	// Validate first (no state touched): positive bytes, known devices, no
	// duplicate device IDs within one request.
	seen := make(map[DeviceID]bool, len(reqs))
	for i, req := range reqs {
		if req.Bytes == 0 {
			return nil, fmt.Errorf("router: allocation %d on device %q has zero bytes", i, req.Device)
		}
		if _, ok := l.byID[req.Device]; !ok {
			return nil, fmt.Errorf("router: allocation %d references unknown device %q", i, req.Device)
		}
		if seen[req.Device] {
			return nil, fmt.Errorf("router: allocation %d duplicates device %q in one request", i, req.Device)
		}
		seen[req.Device] = true
	}

	l.mu.Lock()
	defer l.mu.Unlock()

	// Atomic capacity check across EVERY requested device before any
	// mutation: collect all deficits first so the caller learns every
	// blocking device, then reject (or commit) as one atomic step.
	var deficits []DeviceDeficit
	for _, req := range reqs {
		d := &l.devices[l.byID[req.Device]]
		if req.Bytes > d.FreeBytes() {
			deficits = append(deficits, DeviceDeficit{Device: req.Device, Needed: req.Bytes, Free: d.FreeBytes()})
		}
	}
	if len(deficits) > 0 {
		return nil, &InsufficientCapacityError{Deficits: deficits}
	}

	// Commit: book every allocation and record the reservation.
	allocs := append([]Allocation(nil), reqs...)
	l.seq++
	res := &Reservation{
		ID:           fmt.Sprintf("res-%d", l.seq),
		ResidencyKey: residencyKey,
		Allocations:  allocs,
		CreatedAt:    time.Now(),
	}
	for _, req := range allocs {
		l.devices[l.byID[req.Device]].ReservedBytes += req.Bytes
	}
	l.reservations[res.ID] = res
	return res.clone(), nil
}

// Release frees a reservation by ID. It is idempotent and safe to call from
// defer/reap paths: releasing an unknown or already-released ID returns
// false and NEVER underflows ReservedBytes (all counters are guarded and
// mutations happen under the ledger mutex).
func (l *ResourceLedger) Release(reservationID string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	res, ok := l.reservations[reservationID]
	if !ok {
		return false
	}
	for _, alloc := range res.Allocations {
		d, known := l.byID[alloc.Device]
		if !known {
			continue // defensive: devices are immutable after construction
		}
		dev := &l.devices[d]
		if alloc.Bytes > dev.ReservedBytes {
			// Defensive clamp: ReservedBytes can never underflow. This is
			// unreachable for well-formed ledgers (InvariantCheck guards it).
			dev.ReservedBytes = 0
		} else {
			dev.ReservedBytes -= alloc.Bytes
		}
	}
	delete(l.reservations, reservationID)
	return true
}

// CanFitWithEviction is the deterministic simulation helper for the 3E
// scheduler: given an ordered list of currently idle evictable reservation
// IDs (LRU order, oldest first), it computes the MINIMAL prefix of evictions
// whose release would make reqs fit cleanly across ALL requested devices —
// without modifying any ledger state.
//
// It returns (neededEvictions, true) with the minimal prefix when some
// prefix suffices, and (nil, false) when the request cannot fit even after
// releasing every evictable reservation (or the request is invalid).
// Evictable IDs that no longer exist in the ledger (already released) are
// skipped. Duplicate device IDs in reqs are aggregated (summed).
func (l *ResourceLedger) CanFitWithEviction(reqs []Allocation, evictableIDs []string) ([]string, bool) {
	if len(reqs) == 0 {
		return nil, true // an empty request trivially fits with zero evictions
	}
	// Aggregate the request per device and validate it.
	demand := make(map[DeviceID]uint64, len(reqs))
	order := make([]DeviceID, 0, len(reqs))
	for _, req := range reqs {
		if req.Bytes == 0 {
			return nil, false
		}
		if _, ok := l.byID[req.Device]; !ok {
			return nil, false
		}
		if _, seen := demand[req.Device]; !seen {
			order = append(order, req.Device)
		}
		demand[req.Device] += req.Bytes
	}

	l.mu.Lock()
	defer l.mu.Unlock()

	// released[k] marks the first k evictable IDs as hypothetically
	// released for the prefix simulation.
	released := make(map[string]bool, len(evictableIDs))
	for k := 0; k <= len(evictableIDs); k++ {
		if fitsWithEvictionsLocked(demand, order, l.devices, l.byID, l.reservations, released) {
			prefix := make([]string, k)
			copy(prefix, evictableIDs[:k])
			return prefix, true
		}
		if k < len(evictableIDs) {
			released[evictableIDs[k]] = true
		}
	}
	return nil, false
}

// fitsWithEvictionsLocked reports whether the aggregated demand fits on
// every requested device after hypothetically releasing every reservation
// marked in released. The caller must hold the ledger mutex.
func fitsWithEvictionsLocked(
	demand map[DeviceID]uint64,
	order []DeviceID,
	devices []DeviceCapacity,
	byID map[DeviceID]int,
	reservations map[string]*Reservation,
	released map[string]bool,
) bool {
	// Effective reserved per device: live counters minus the allocations of
	// every reservation marked released (clamped at 0).
	effective := make(map[DeviceID]uint64, len(devices))
	for _, d := range devices {
		effective[d.ID] = d.ReservedBytes
	}
	for id, res := range reservations {
		if !released[id] {
			continue
		}
		for _, alloc := range res.Allocations {
			if cur, ok := effective[alloc.Device]; ok {
				if alloc.Bytes > cur {
					effective[alloc.Device] = 0
				} else {
					effective[alloc.Device] = cur - alloc.Bytes
				}
			}
		}
	}
	for _, dev := range order {
		idx := byID[dev]
		free := devices[idx].UsableBytes
		if effective[dev] < free {
			free -= effective[dev]
		} else {
			free = 0
		}
		if demand[dev] > free {
			return false
		}
	}
	return true
}

// tracksKind can run under the scheduler lock. Reservations change byte
// counts only, so this lookup never needs the ledger lock.
func (l *ResourceLedger) tracksKind(kind DeviceKind) bool {
	return l.kinds&deviceKindBit(kind) != 0
}

// Snapshot returns a deep copy of the current per-device inventory in
// deterministic insertion order (observability / tests).
func (l *ResourceLedger) Snapshot() []DeviceCapacity {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]DeviceCapacity, len(l.devices))
	copy(out, l.devices)
	return out
}

// InvariantCheck verifies the ledger invariants and returns nil when they
// hold: for EVERY device, the sum of the active reservations' allocations
// equals device.ReservedBytes, and ReservedBytes <= UsableBytes <=
// TotalBytes. It also verifies that no reservation references an unknown
// device. It is the 3G contention-test invariant probe.
func (l *ResourceLedger) InvariantCheck() error {
	l.mu.Lock()
	defer l.mu.Unlock()

	sums := make(map[DeviceID]uint64, len(l.devices))
	for id, res := range l.reservations {
		if len(res.Allocations) == 0 {
			return fmt.Errorf("router: invariant: reservation %q has no allocations", id)
		}
		seen := make(map[DeviceID]bool, len(res.Allocations))
		for _, alloc := range res.Allocations {
			_, known := l.byID[alloc.Device]
			if !known {
				return fmt.Errorf("router: invariant: reservation %q references unknown device %q", id, alloc.Device)
			}
			if alloc.Bytes == 0 {
				return fmt.Errorf("router: invariant: reservation %q has zero-byte allocation on %q", id, alloc.Device)
			}
			if seen[alloc.Device] {
				return fmt.Errorf("router: invariant: reservation %q double-books device %q", id, alloc.Device)
			}
			seen[alloc.Device] = true
			sums[alloc.Device] += alloc.Bytes
		}
	}
	for _, d := range l.devices {
		if d.UsableBytes > d.TotalBytes {
			return fmt.Errorf("router: invariant: device %q: UsableBytes %d exceeds TotalBytes %d", d.ID, d.UsableBytes, d.TotalBytes)
		}
		if sums[d.ID] != d.ReservedBytes {
			return fmt.Errorf("router: invariant: device %q: reservations sum to %d bytes but ReservedBytes is %d", d.ID, sums[d.ID], d.ReservedBytes)
		}
		if d.ReservedBytes > d.UsableBytes {
			return fmt.Errorf("router: invariant: device %q: ReservedBytes %d exceeds UsableBytes %d", d.ID, d.ReservedBytes, d.UsableBytes)
		}
	}
	return nil
}
