// Multi-GPU placement planning and adapter option translation
// (workstream 3F, ARCHITECTURE.md §11 Phase 3): given the 3D resource
// ledger and an advisory memory estimate, PlanPlacement decides WHERE a
// workload runs (single best-fit GPU, proportional tensor split across
// several GPUs, or CPU) and produces Allocations that are directly
// consumable by ResourceLedger.TryReserve. ApplyPlacementToOptions then
// translates a plan into the concrete engine-specific options of every
// registered adapter without mutating the base options.
//
// Placement policy (ARCHITECTURE.md §8: "prefer feasible placement",
// "Explain any proposed partial offload"):
//
//   - PolicySingleFirst (default): fit the whole workload on the single
//     best-fitting GPU (smallest sufficient capacity, tie-break lower
//     index) before ever splitting — packing small models onto one GPU
//     leaves larger GPUs free for bigger models and avoids PCIe
//     split overhead.
//   - PolicyTensorSplit: split across multiple GPUs proportional to
//     available VRAM when no single GPU can hold the workload or when
//     explicitly requested; each extra GPU pays its driver context
//     overhead (ARCHITECTURE.md §8: ~400 MB CUDA, ~256 MB Vulkan).
//   - PolicyCPUOnly: force placement on host RAM.
//
// Plans are advisory snapshots of the ledger at planning time: the 3E
// scheduler re-validates them atomically through TryReserve (which either
// books EVERY device or none). PlanPlacementForCapacity plans against
// total UsableBytes ignoring current reservations, so 3E can see which
// evictions would make a workload fit.
//
// Stdlib-only by contract: standard library plus the frozen internal
// packages (adapters runtime contract, hwdetect snapshot types).
package router

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"sort"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/ikllama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

const (
	// DefaultHostOverheadBytes is the default host RAM allocation booked
	// alongside every GPU workload (host-side buffers, pinned memory,
	// engine overhead): 256 MiB.
	DefaultHostOverheadBytes = 256 << 20 // 256 MiB
	// cudaExtraGPUContextBytes is the per-ADDITIONAL-GPU driver context
	// overhead assumed when a workload is split across multiple CUDA
	// GPUs (ARCHITECTURE.md §8: "driver context (roughly 400 MB for
	// CUDA, highly variable)"; mirrors hwdetect's CUDA estimate).
	cudaExtraGPUContextBytes = 400 << 20 // ~400 MiB
	// vulkanExtraGPUContextBytes is the per-ADDITIONAL-GPU driver context
	// overhead for Vulkan splits (mirrors hwdetect's Vulkan estimate).
	vulkanExtraGPUContextBytes = 256 << 20 // ~256 MiB
)

// PlacementPolicy selects how a workload is spread across devices.
type PlacementPolicy string

const (
	// PolicySingleFirst prefers fitting the whole workload on the single
	// best-fitting GPU before splitting across GPUs (PCIe split overhead
	// is real; pack small models onto one GPU, keep larger GPUs free).
	// This is the default.
	PolicySingleFirst PlacementPolicy = "single-first"
	// PolicyTensorSplit splits across multiple GPUs proportional to
	// available VRAM when no single GPU can hold the workload or when
	// explicitly requested.
	PolicyTensorSplit PlacementPolicy = "tensor-split"
	// PolicyCPUOnly forces placement on host RAM regardless of backend.
	PolicyCPUOnly PlacementPolicy = "cpu-only"
)

// validPlacementPolicy reports whether p is one of the closed set of
// placement policies.
func validPlacementPolicy(p PlacementPolicy) bool {
	switch p {
	case PolicySingleFirst, PolicyTensorSplit, PolicyCPUOnly:
		return true
	default:
		return false
	}
}

// ErrPlacementImpossible marks a workload that no allowed device
// configuration can host: the total bookable capacity is demonstrably
// insufficient (ARCHITECTURE.md §8: "Preflight is advisory except for
// demonstrable impossibility").
var ErrPlacementImpossible = errors.New("router: placement impossible")

// DeviceSplit is one GPU's share of a placement.
type DeviceSplit struct {
	// Device is the canonical device ID ("cuda:0", "vulkan:1", ...).
	Device DeviceID `json:"device"`
	// GPUIndex is the GPU index within its backend kind.
	GPUIndex int `json:"gpu_index"`
	// VRAMBytes is the exact byte count booked on this GPU (the sum over
	// all splits includes the per-extra-GPU driver context overhead).
	VRAMBytes uint64 `json:"vram_bytes"`
	// WeightRatio is the normalized share of the total booked bytes
	// (sums to 1.0 across the split) — the --tensor-split ratio for
	// llama-server-style engines.
	WeightRatio float64 `json:"weight_ratio"`
}

// PlacementPlan is one validated placement decision. Allocations are
// directly consumable by ResourceLedger.TryReserve (GPU shares in
// ascending index order, then the host RAM overhead allocation).
type PlacementPlan struct {
	// Backend is the placement backend: "cpu", "cuda", "sycl", "rocm" or "vulkan".
	Backend string `json:"backend"`
	// Policy is the EFFECTIVE policy applied (a single-first request that
	// had to split reports PolicyTensorSplit; CPU placements report
	// PolicyCPUOnly).
	Policy PlacementPolicy `json:"policy"`
	// HostRAMBytes is the host RAM booked by this plan: the GPU host
	// overhead for GPU placements, the full estimate for CPU placements.
	HostRAMBytes uint64 `json:"host_ram_bytes"`
	// GPUs are the GPU splits ordered by ascending GPUIndex (empty for
	// CPU placements).
	GPUs []DeviceSplit `json:"gpus"`
	// Allocations are the ledger allocations booking the plan.
	Allocations []Allocation `json:"allocations"`
	// LayerCount is the model's total layer count carried over from the
	// request (0 when unknown); the mistralrs multi-GPU layer-split
	// translation requires it.
	LayerCount int `json:"layer_count"`
	// Reason is the human-readable placement explanation (ARCHITECTURE.md
	// §8: every placement decision stays inspectable).
	Reason string `json:"reason"`
}

// PlacementRequest is one placement decision input.
type PlacementRequest struct {
	// ExclusiveGPU reserves one whole device for engines with dynamic KV caches.
	ExclusiveGPU bool `json:"exclusive_gpu,omitempty"`
	// DisableTensorSplit prevents falling back to multi-GPU tensor splitting
	// when a workload does not fit on a single GPU.
	DisableTensorSplit bool `json:"disable_tensor_split,omitempty"`
	// Backend is the requested engine backend: "cpu", "cuda", "sycl", "rocm" or "vulkan".
	Backend string `json:"backend"`
	// Estimate is the advisory memory estimate for the workload
	// (hwdetect.EstimateWorkloadMemory); TotalBytes is what must fit.
	Estimate hwdetect.MemoryEstimate `json:"estimate"`
	// Policy is the placement policy; empty means PolicySingleFirst.
	Policy PlacementPolicy `json:"policy"`
	// AllowedGPUs optionally pins placement to a subset of GPU indices
	// (empty = every GPU of the backend kind in the ledger).
	AllowedGPUs []int `json:"allowed_gpus"`
	// HostOverheadBytes is the host RAM allocation booked alongside GPU
	// workloads; 0 selects DefaultHostOverheadBytes (256 MiB).
	HostOverheadBytes uint64 `json:"host_overhead_bytes"`
	// LayerCount is the model's total layer count from the parsed model
	// metadata (store.GGUFMetadata.LayerCount); required for the
	// mistralrs multi-GPU layer-split translation, may be 0 elsewhere.
	LayerCount int `json:"layer_count"`
}

// PlanPlacement computes the placement of the request against the ledger's
// CURRENT state (per-device capacity = UsableBytes - ReservedBytes). The
// returned plan's Allocations can be handed to TryReserve; the plan is an
// advisory snapshot — a concurrent reservation may invalidate it, which
// TryReserve then rejects atomically (all-or-nothing).
func PlanPlacement(ledger *ResourceLedger, req PlacementRequest) (PlacementPlan, error) {
	return planPlacement(ledger, req, true)
}

// PlanPlacementForCapacity is PlanPlacement against TOTAL UsableBytes,
// ignoring current reservations: it answers "could this workload EVER fit
// here, and how would it split?" so the 3E scheduler can see which
// evictions would make it fit (paired with CanFitWithEviction).
func PlanPlacementForCapacity(ledger *ResourceLedger, req PlacementRequest) (PlacementPlan, error) {
	return planPlacement(ledger, req, false)
}

// planPlacement is the shared implementation. accountReservations selects
// free capacity (UsableBytes - ReservedBytes) versus pure UsableBytes
// capacity per device.
func planPlacement(ledger *ResourceLedger, req PlacementRequest, accountReservations bool) (PlacementPlan, error) {
	if ledger == nil {
		return PlacementPlan{}, errors.New("router: placement requires a resource ledger")
	}
	switch req.Backend {
	case "cpu", "cuda", "vulkan", "sycl", "rocm", "metal":
	default:
		return PlacementPlan{}, fmt.Errorf("router: placement backend %q must be \"cpu\", \"cuda\", \"vulkan\", \"sycl\", \"rocm\" or \"metal\"", req.Backend)
	}
	policy := req.Policy
	if policy == "" {
		policy = PolicySingleFirst
	}
	if !validPlacementPolicy(policy) {
		return PlacementPlan{}, fmt.Errorf("router: placement policy %q must be \"single-first\", \"tensor-split\" or \"cpu-only\"", req.Policy)
	}
	for _, idx := range req.AllowedGPUs {
		if idx < 0 {
			return PlacementPlan{}, fmt.Errorf("router: AllowedGPUs contains negative GPU index %d", idx)
		}
	}
	need := req.Estimate.TotalBytes
	if need == 0 {
		return PlacementPlan{}, errors.New("router: placement requires a positive Estimate.TotalBytes")
	}

	devices := ledger.Snapshot()

	// CPU placement: backend "cpu" or an explicit cpu-only policy.
	if req.Backend == "cpu" || policy == PolicyCPUOnly {
		if req.ExclusiveGPU {
			return PlacementPlan{}, fmt.Errorf("router: %s exclusive GPU workload cannot use cpu-only placement: %w", req.Backend, ErrPlacementImpossible)
		}
		return planCPUPlacement(devices, need, accountReservations)
	}
	// Apple Silicon Metal uses unified system memory (host-ram) when no
	// discrete metal:* ledger devices are registered. Booking against
	// host-ram directly prevents double-counting unified memory alongside
	// CPU workloads.
	if req.Backend == "metal" && !hasDeviceKind(devices, DeviceKindMetal) {
		return planUnifiedMetalPlacement(devices, need, accountReservations)
	}
	return planGPUPlacement(devices, req, policy, need, accountReservations)
}

func hasDeviceKind(devices []DeviceCapacity, kind DeviceKind) bool {
	for _, d := range devices {
		if d.Kind == kind {
			return true
		}
	}
	return false
}

// planUnifiedMetalPlacement books an Apple Silicon Metal workload against
// host-ram (unified memory shared between CPU and GPU).
func planUnifiedMetalPlacement(devices []DeviceCapacity, need uint64, accountReservations bool) (PlacementPlan, error) {
	host, ok := findDevice(devices, HostRAMDeviceID)
	if !ok {
		return PlacementPlan{}, fmt.Errorf("router: metal placement impossible: the ledger has no %q device: %w", HostRAMDeviceID, ErrPlacementImpossible)
	}
	capacity := deviceCapacityFor(host, accountReservations)
	if capacity < need {
		return PlacementPlan{}, fmt.Errorf("router: metal placement impossible: %s needs %d bytes but unified memory offers %d bytes: %w",
			HostRAMDeviceID, need, capacity, ErrPlacementImpossible)
	}
	return PlacementPlan{
		Backend:      "metal",
		Policy:       PolicySingleFirst,
		HostRAMBytes: need,
		Allocations:  []Allocation{{Device: HostRAMDeviceID, Bytes: need}},
		Reason: fmt.Sprintf("unified metal placement: %d bytes booked on %s (%d bytes bookable)",
			need, HostRAMDeviceID, capacity),
	}, nil
}

// planCPUPlacement books the whole estimate on host-ram.
func planCPUPlacement(devices []DeviceCapacity, need uint64, accountReservations bool) (PlacementPlan, error) {
	host, ok := findDevice(devices, HostRAMDeviceID)
	if !ok {
		return PlacementPlan{}, fmt.Errorf("router: cpu placement impossible: the ledger has no %q device: %w", HostRAMDeviceID, ErrPlacementImpossible)
	}
	capacity := deviceCapacityFor(host, accountReservations)
	if capacity < need {
		return PlacementPlan{}, fmt.Errorf("router: cpu placement impossible: %s needs %d bytes but host RAM offers %d bytes: %w",
			HostRAMDeviceID, need, capacity, ErrPlacementImpossible)
	}
	return PlacementPlan{
		Backend:      "cpu",
		Policy:       PolicyCPUOnly,
		HostRAMBytes: need,
		Allocations:  []Allocation{{Device: HostRAMDeviceID, Bytes: need}},
		Reason: fmt.Sprintf("cpu placement: %d bytes booked on %s (%d bytes bookable)",
			need, HostRAMDeviceID, capacity),
	}, nil
}

// planGPUPlacement places a GPU workload on GPU(s).
func planGPUPlacement(devices []DeviceCapacity, req PlacementRequest, policy PlacementPolicy, need uint64, accountReservations bool) (PlacementPlan, error) {
	kind := DeviceKind(req.Backend)

	// Candidate GPUs: matching kind, inside AllowedGPUs when pinned.
	// Indices that name no ledger device contribute no capacity.
	allowed := make(map[int]bool, len(req.AllowedGPUs))
	for _, idx := range req.AllowedGPUs {
		allowed[idx] = true
	}
	var candidates []DeviceCapacity
	for _, d := range devices {
		if d.Kind != kind {
			continue
		}
		if len(allowed) > 0 && !allowed[d.Index] {
			continue
		}
		candidates = append(candidates, d)
	}

	// Host RAM overhead booked alongside every GPU workload (host-side
	// buffers, pinned memory). Skipped only when the ledger tracks no
	// host-ram device at all.
	overhead := req.HostOverheadBytes
	if overhead == 0 {
		overhead = DefaultHostOverheadBytes
	}
	hostOK := false
	if host, ok := findDevice(devices, HostRAMDeviceID); ok {
		hostCapacity := deviceCapacityFor(host, accountReservations)
		if hostCapacity < overhead {
			return PlacementPlan{}, fmt.Errorf("router: %s placement impossible: host overhead needs %d bytes but %s offers %d bytes: %w",
				req.Backend, overhead, HostRAMDeviceID, hostCapacity, ErrPlacementImpossible)
		}
		hostOK = true
	}

	var extraContext uint64 = cudaExtraGPUContextBytes
	if kind != DeviceKindCUDA {
		extraContext = vulkanExtraGPUContextBytes
	}

	// PolicySingleFirst (and exclusive or non-splitting single-GPU workloads
	// under any GPU policy): smallest sufficient capacity wins (packs small
	// models onto one GPU, leaving larger GPUs free for bigger models);
	// tie-break lower GPUIndex.
	if policy == PolicySingleFirst || req.ExclusiveGPU || req.DisableTensorSplit {
		best := -1
		for i := range candidates {
			cap := deviceCapacityFor(candidates[i], accountReservations)
			if cap < need || (req.ExclusiveGPU && cap < candidates[i].UsableBytes) {
				continue
			}
			if best < 0 {
				best = i
				continue
			}
			bestCap := deviceCapacityFor(candidates[best], accountReservations)
			if cap < bestCap || (cap == bestCap && candidates[i].Index < candidates[best].Index) {
				best = i
			}
		}
		if best >= 0 {
			g := candidates[best]
			cap := deviceCapacityFor(g, accountReservations)
			if req.ExclusiveGPU {
				need = g.UsableBytes
			}
			split := DeviceSplit{Device: g.ID, GPUIndex: g.Index, VRAMBytes: need, WeightRatio: 1.0}
			return buildGPUPlan(req, PolicySingleFirst, []DeviceSplit{split}, overhead, hostOK,
				fmt.Sprintf("single-%s placement: %s best fit (%d bytes of %d bytes bookable, %s)",
					req.Backend, g.ID, need, cap, capacityBasis(accountReservations))), nil
		}
	}

	if req.ExclusiveGPU {
		return PlacementPlan{}, fmt.Errorf("router: exclusive placement requires one free GPU with sufficient capacity: %w", ErrPlacementImpossible)
	}
	if req.DisableTensorSplit {
		return PlacementPlan{}, fmt.Errorf("router: %s placement requires a single GPU (tensor splitting disabled): %w", req.Backend, ErrPlacementImpossible)
	}
	// Tensor split (explicit PolicyTensorSplit, or single-first exhausted):
	// greedily select the FEWEST GPUs ordered by largest capacity
	// (tie-break lower index) whose combined capacity covers the need
	// plus one driver context per extra GPU.
	sorted := append([]DeviceCapacity(nil), candidates...)
	sort.SliceStable(sorted, func(i, j int) bool {
		ci, cj := deviceCapacityFor(sorted[i], accountReservations), deviceCapacityFor(sorted[j], accountReservations)
		if ci != cj {
			return ci > cj
		}
		return sorted[i].Index < sorted[j].Index
	})
	var chosen []DeviceCapacity
	var chosenCaps []uint64
	var sumCap uint64
	fits := false
	for _, c := range sorted {
		cap := deviceCapacityFor(c, accountReservations)
		if cap == 0 {
			continue // a zero-capacity GPU can never contribute
		}
		chosen = append(chosen, c)
		chosenCaps = append(chosenCaps, cap)
		sumCap += cap
		k := uint64(len(chosen))
		if sumCap >= need+(k-1)*extraContext {
			fits = true
			break
		}
	}
	if !fits {
		var total uint64
		for _, c := range candidates {
			total += deviceCapacityFor(c, accountReservations)
		}
		return PlacementPlan{}, fmt.Errorf("router: %s placement impossible: workload needs %d bytes (+%d bytes driver context per extra GPU) but allowed %s devices offer %d bytes total: %w",
			req.Backend, need, extraContext, kind, total, ErrPlacementImpossible)
	}

	// Proportional split, ordered by ascending GPUIndex, exact integer
	// arithmetic (big.Int: the products exceed uint64 at realistic sizes).
	order := make([]int, len(chosen))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return chosen[order[i]].Index < chosen[order[j]].Index })
	chosenSorted := make([]DeviceCapacity, len(chosen))
	capsSorted := make([]uint64, len(chosen))
	for i, o := range order {
		chosenSorted[i] = chosen[o]
		capsSorted[i] = chosenCaps[o]
	}
	totalBooked := need + uint64(len(chosen)-1)*extraContext
	splits, err := proportionalSplits(chosenSorted, capsSorted, sumCap, totalBooked)
	if err != nil {
		return PlacementPlan{}, err
	}

	names := make([]string, 0, len(chosenSorted))
	for _, c := range chosenSorted {
		names = append(names, string(c.ID))
	}
	return buildGPUPlan(req, PolicyTensorSplit, splits, overhead, hostOK,
		fmt.Sprintf("tensor-split %s placement across %d GPUs (%s) proportional to %s; %d bytes booked including %d bytes driver context per extra GPU",
			req.Backend, len(chosenSorted), strings.Join(names, ", "), capacityBasis(accountReservations), totalBooked, extraContext)), nil
}

// capacityBasis words the capacity basis for the plan reason.
func capacityBasis(accountReservations bool) string {
	if accountReservations {
		return "free VRAM"
	}
	return "total usable VRAM (reservations ignored)"
}

// buildGPUPlan assembles the plan: GPU splits in ascending index order,
// then the host RAM overhead allocation (when the ledger tracks host-ram).
func buildGPUPlan(req PlacementRequest, policy PlacementPolicy, splits []DeviceSplit, overhead uint64, hostOK bool, reason string) PlacementPlan {
	allocs := make([]Allocation, 0, len(splits)+1)
	for _, s := range splits {
		allocs = append(allocs, Allocation{Device: s.Device, Bytes: s.VRAMBytes})
	}
	hostBytes := uint64(0)
	if hostOK {
		hostBytes = overhead
		allocs = append(allocs, Allocation{Device: HostRAMDeviceID, Bytes: overhead})
	} else {
		reason += fmt.Sprintf("; note: no %s device in the ledger, host overhead not booked", HostRAMDeviceID)
	}
	return PlacementPlan{
		Backend:      req.Backend,
		Policy:       policy,
		HostRAMBytes: hostBytes,
		GPUs:         splits,
		Allocations:  allocs,
		LayerCount:   req.LayerCount,
		Reason:       reason,
	}
}

// proportionalSplits distributes totalBooked across the chosen devices
// (ascending GPUIndex order) proportional to their capacities using the
// exact largest-remainder method: floor shares via big.Int (the products
// exceed uint64 at realistic VRAM sizes), then the residual bytes go to
// the largest fractional remainders (ties → lower index, deterministic).
// Every chosen device is guaranteed at least 1 byte (taken from the
// largest share). The resulting WeightRatios sum to 1.0.
func proportionalSplits(chosen []DeviceCapacity, caps []uint64, sumCap, totalBooked uint64) ([]DeviceSplit, error) {
	if sumCap == 0 {
		return nil, errors.New("router: internal: proportional split over zero capacity")
	}
	if totalBooked < uint64(len(chosen)) {
		return nil, fmt.Errorf("router: cannot split %d bytes across %d GPUs (each GPU needs at least 1 byte)", totalBooked, len(chosen))
	}
	shares := make([]uint64, len(chosen))
	rems := make([]*big.Int, len(chosen))
	bigTotal := new(big.Int).SetUint64(totalBooked)
	bigSum := new(big.Int).SetUint64(sumCap)
	var sum uint64
	for i := range chosen {
		num := new(big.Int).Mul(bigTotal, new(big.Int).SetUint64(caps[i]))
		quot, rem := new(big.Int).QuoRem(num, bigSum, new(big.Int))
		shares[i] = quot.Uint64()
		rems[i] = rem
		sum += shares[i]
	}
	// Largest-remainder distribution of the residual (residual < len).
	for residual := int(totalBooked - sum); residual > 0; residual-- {
		best := 0
		for i := 1; i < len(rems); i++ {
			if rems[i].Cmp(rems[best]) > 0 {
				best = i
			}
		}
		shares[best]++
		rems[best].SetInt64(0) // each GPU receives at most one residual byte
	}
	// Guarantee every GPU at least 1 byte, taking it from the largest share.
	for {
		zero := -1
		for i, s := range shares {
			if s == 0 {
				zero = i
				break
			}
		}
		if zero < 0 {
			break
		}
		largest := -1
		for i, s := range shares {
			if i != zero && s > 1 && (largest < 0 || s > shares[largest]) {
				largest = i
			}
		}
		if largest < 0 {
			return nil, fmt.Errorf("router: cannot split %d bytes across %d GPUs without starving a device", totalBooked, len(chosen))
		}
		shares[zero] = 1
		shares[largest]--
	}
	splits := make([]DeviceSplit, len(chosen))
	for i, c := range chosen {
		splits[i] = DeviceSplit{
			Device:      c.ID,
			GPUIndex:    c.Index,
			VRAMBytes:   shares[i],
			WeightRatio: float64(shares[i]) / float64(totalBooked),
		}
	}
	return splits, nil
}

// findDevice returns the device with the given ID.
func findDevice(devices []DeviceCapacity, id DeviceID) (DeviceCapacity, bool) {
	for _, d := range devices {
		if d.ID == id {
			return d, true
		}
	}
	return DeviceCapacity{}, false
}

// deviceCapacityFor returns the bookable capacity of a device for the
// planning basis: UsableBytes - ReservedBytes when accounting reservations,
// else UsableBytes.
func deviceCapacityFor(d DeviceCapacity, accountReservations bool) uint64 {
	if accountReservations {
		return d.FreeBytes()
	}
	return d.UsableBytes
}

// ApplyPlacementToOptions translates a PlacementPlan into the concrete
// engine options of the named adapter, WITHOUT mutating base: the returned
// RuntimeOptions is a copy whose ExtraArgs slice is freshly allocated.
//
// Translation per registered adapter:
//
//   - llama-server / ik-llama-server:
//   - CPU placement → GPULayers = ptr(0) (no offload).
//   - Single GPU → "--main-gpu <idx>" + "--split-mode none" (always
//     explicit: deterministic on single- and multi-GPU hosts alike).
//   - Multi-GPU → "--split-mode layer" + "--tensor-split <r0,r1,...>"
//     with the WeightRatios formatted deterministically (two decimal
//     places, e.g. "0.50,0.50") in ascending GPUIndex order — the order
//     the engine's visible-device enumeration uses.
//   - mistralrs:
//   - CPU placement → GPULayers = ptr(0) (BuildCmd maps it to --cpu).
//   - Single GPU with an explicit layer count (GPULayers n > 0) →
//     "--device-layers <idx>:<n>" (the verified v0.9.5 "ORD:NUM" map);
//     with GPULayers unset/-1 the engine default device mapping applies
//     (flag omitted). GPULayers is cleared so BuildCmd never emits a
//     conflicting second mapping.
//   - Multi-GPU → one "--device-layers <i0>:<l0>;<i1>:<l1>;..." flag with
//     the layers split proportionally to the plan's VRAMBytes using
//     plan.LayerCount (the verified v0.9.5 "ORD:NUM;..." map). Without a
//     layer count the proportional split is impossible and a clear error
//     is returned. GPULayers is cleared likewise.
//
// Unknown adapter names are rejected: every registered engine adapter must
// have an explicit translation.
func ApplyPlacementToOptions(adapterName string, base adapters.RuntimeOptions, plan PlacementPlan) (adapters.RuntimeOptions, error) {
	out := base
	// Deep-copy ExtraArgs so the caller's base options are never mutated.
	out.ExtraArgs = append([]string(nil), base.ExtraArgs...)

	if external.IsExternalAdapter(adapterName) {
		return applyExternalPlacement(out, plan)
	}

	switch adapterName {
	case llama.AdapterName, ikllama.AdapterName:
		return applyLlamaPlacement(out, plan)
	case mistralrs.AdapterName:
		return applyMistralrsPlacement(out, base, plan)
	case vllm.AdapterName:
		if len(base.ExtraArgs) == 0 && ((plan.Backend == "cpu" && len(plan.GPUs) == 0) || (plan.Backend == "metal" && len(plan.GPUs) <= 1)) {
			return out, nil
		}
		if (plan.Backend != "cuda" && plan.Backend != "sycl" && plan.Backend != "rocm") || len(plan.GPUs) != 1 || len(base.ExtraArgs) > 0 {
			return adapters.RuntimeOptions{}, fmt.Errorf("vllm requires CPU, Metal or one router-selected GPU and no extra arguments")
		}
		out.ExtraArgs = []string{"--device", strconv.Itoa(plan.GPUs[0].GPUIndex)}
		return out, nil
	case seppia.AdapterName:
		return applySeppiaPlacement(out, base, plan)
	case sdcpp.AdapterName:
		return applySdcppPlacement(out, plan)
	default:
		return adapters.RuntimeOptions{}, fmt.Errorf("router: placement translation: unknown adapter %q (known adapters: %q, %q, %q, %q, %q, %q)",
			adapterName, llama.AdapterName, ikllama.AdapterName, mistralrs.AdapterName, seppia.AdapterName, sdcpp.AdapterName, vllm.AdapterName)
	}
}

// formatTensorSplit validates that every GPU split has a finite positive
// WeightRatio and renders a deterministic comma-separated decimal list. Standard
// shares use two decimal places ("0.50,0.50", "0.67,0.33"); tiny positive
// shares that would round to "0.00" preserve full positive decimal precision so
// the emitted tensor_split never contains zero or non-positive entries.
func formatTensorSplit(gpus []DeviceSplit) (string, error) {
	ratios := make([]string, 0, len(gpus))
	for _, s := range gpus {
		if math.IsNaN(s.WeightRatio) || math.IsInf(s.WeightRatio, 0) || s.WeightRatio <= 0 {
			return "", fmt.Errorf("router: placement translation: invalid non-positive weight ratio %v for GPU index %d", s.WeightRatio, s.GPUIndex)
		}
		formatted := strconv.FormatFloat(s.WeightRatio, 'f', 2, 64)
		if formatted == "0.00" {
			formatted = strconv.FormatFloat(s.WeightRatio, 'f', -1, 64)
		}
		ratios = append(ratios, formatted)
	}
	return strings.Join(ratios, ","), nil
}

// applyExternalPlacement translates a placement plan into internal directives
// consumed and stripped by the external adapter's BuildCmd. It never injects
// llama.cpp flags or mutates base options.
func applyExternalPlacement(out adapters.RuntimeOptions, plan PlacementPlan) (adapters.RuntimeOptions, error) {
	if len(plan.GPUs) == 0 {
		return out, nil
	}
	for _, s := range plan.GPUs {
		if s.GPUIndex < 0 {
			return adapters.RuntimeOptions{}, fmt.Errorf("router: placement translation: invalid negative GPU index %d", s.GPUIndex)
		}
	}
	if len(plan.GPUs) == 1 {
		out.ExtraArgs = append(out.ExtraArgs,
			external.PlacementArgMainGPU, strconv.Itoa(plan.GPUs[0].GPUIndex))
		return out, nil
	}
	split, err := formatTensorSplit(plan.GPUs)
	if err != nil {
		return adapters.RuntimeOptions{}, err
	}
	out.ExtraArgs = append(out.ExtraArgs,
		external.PlacementArgMainGPU, strconv.Itoa(plan.GPUs[0].GPUIndex),
		external.PlacementArgTensorSplit, split)
	return out, nil
}

// applySdcppPlacement translates a placement plan for stable-diffusion.cpp's
// sd-server, which runs on one device and does not accept tensor-split flags.
func applySdcppPlacement(out adapters.RuntimeOptions, plan PlacementPlan) (adapters.RuntimeOptions, error) {
	if len(plan.GPUs) > 1 {
		return adapters.RuntimeOptions{}, errors.New("router: placement translation: sd-server does not support multi-GPU tensor splitting")
	}
	return out, nil
}

// applySeppiaPlacement translates a placement plan into seppia serve flags
// (verified against sfumato-ai/seppia v0.8.2 docs/CLI.md: --device N for
// the primary CUDA GPU and --peer-gpus LIST for additional peer GPUs).
func applySeppiaPlacement(out, base adapters.RuntimeOptions, plan PlacementPlan) (adapters.RuntimeOptions, error) {
	if len(plan.GPUs) == 0 {
		return adapters.RuntimeOptions{}, errors.New("router: placement translation: seppia requires a CUDA GPU and does not support CPU-only placement")
	}
	if base.GPULayers != nil && *base.GPULayers == 0 {
		return adapters.RuntimeOptions{}, errors.New("router: placement translation: base options request CPU-only (GPULayers 0) but the plan places the workload on GPUs")
	}
	out.ExtraArgs = append(out.ExtraArgs, "--device", strconv.Itoa(plan.GPUs[0].GPUIndex))
	if len(plan.GPUs) > 1 {
		peers := make([]string, 0, len(plan.GPUs)-1)
		for _, g := range plan.GPUs[1:] {
			peers = append(peers, strconv.Itoa(g.GPUIndex))
		}
		out.ExtraArgs = append(out.ExtraArgs, "--peer-gpus", strings.Join(peers, ","))
	}
	return out, nil
}

// applyLlamaPlacement translates a plan into llama-server / ik-llama-server
// options (verified common flags of both engines).
func applyLlamaPlacement(out adapters.RuntimeOptions, plan PlacementPlan) (adapters.RuntimeOptions, error) {
	if len(plan.GPUs) == 0 {
		// Unified Apple Silicon Metal shares host-ram without a discrete
		// GPU ordinal: preserve the user's GPU offload options rather than
		// forcing CPU-only (GPULayers = 0).
		if plan.Backend == "metal" {
			return out, nil
		}
		// CPU placement: no layer offload.
		zero := 0
		out.GPULayers = &zero
		return out, nil
	}
	if len(plan.GPUs) == 1 {
		// Single GPU: explicit main GPU, no split. Always emitted for
		// determinism (a no-op on single-GPU hosts, mandatory when the
		// host has several GPUs).
		out.ExtraArgs = append(out.ExtraArgs,
			"--main-gpu", strconv.Itoa(plan.GPUs[0].GPUIndex),
			"--split-mode", "none")
		return out, nil
	}
	// Multi-GPU: layer split with deterministic proportional ratios in
	// ascending GPUIndex order (the plan's order).
	split, err := formatTensorSplit(plan.GPUs)
	if err != nil {
		return adapters.RuntimeOptions{}, err
	}
	out.ExtraArgs = append(out.ExtraArgs,
		"--split-mode", "layer",
		"--tensor-split", split)
	return out, nil
}

// applyMistralrsPlacement translates a plan into mistral.rs serve options
// (flag spellings verified against the pinned v0.9.5 build; see
// docs/evidence/engine-qualification.md#mistralrs: "-n, --device-layers"
// takes an "ORD:NUM;..." device layer map).
func applyMistralrsPlacement(out, base adapters.RuntimeOptions, plan PlacementPlan) (adapters.RuntimeOptions, error) {
	if len(plan.GPUs) == 0 {
		// Unified Apple Silicon Metal shares host-ram without a discrete
		// GPU ordinal: preserve GPU execution rather than forcing --cpu.
		if plan.Backend == "metal" {
			return out, nil
		}
		// CPU placement: BuildCmd maps GPULayers 0 to --cpu.
		zero := 0
		out.GPULayers = &zero
		return out, nil
	}
	if base.GPULayers != nil && *base.GPULayers == 0 {
		return adapters.RuntimeOptions{}, errors.New("router: placement translation: base options request CPU-only (GPULayers 0) but the plan places the workload on GPUs")
	}
	if len(plan.GPUs) == 1 {
		// Single GPU: when an explicit layer count is set, pin it to the
		// planned device ordinal; otherwise the engine default device
		// mapping applies (flag omitted, ARCHITECTURE.md §7: the manager
		// owns option semantics — never fabricate a layer count).
		if base.GPULayers != nil && *base.GPULayers > 0 {
			out.ExtraArgs = append(out.ExtraArgs,
				"--device-layers", fmt.Sprintf("%d:%d", plan.GPUs[0].GPUIndex, *base.GPULayers))
			// Clear GPULayers so BuildCmd never emits a conflicting
			// second --device-layers mapping.
			out.GPULayers = nil
		}
		return out, nil
	}
	// Multi-GPU: proportional layer split over the planned GPUs using the
	// model's total layer count (plan.LayerCount, carried from
	// PlacementRequest.LayerCount ← model metadata).
	if plan.LayerCount <= 0 {
		return adapters.RuntimeOptions{}, fmt.Errorf("router: placement translation: mistralrs multi-GPU placement requires the model layer count (populate PlacementRequest.LayerCount from the model metadata); cannot compute a proportional layer split across %d GPUs", len(plan.GPUs))
	}
	layers, err := layerSplit(plan, plan.LayerCount)
	if err != nil {
		return adapters.RuntimeOptions{}, err
	}
	pairs := make([]string, 0, len(plan.GPUs))
	for i, s := range plan.GPUs {
		pairs = append(pairs, fmt.Sprintf("%d:%d", s.GPUIndex, layers[i]))
	}
	// Verified v0.9.5 syntax: one --device-layers flag, "ORD:NUM;..." map.
	out.ExtraArgs = append(out.ExtraArgs, "--device-layers", strings.Join(pairs, ";"))
	out.GPULayers = nil // suppress BuildCmd's own single-device mapping
	return out, nil
}

// layerSplit splits totalLayers across the plan's GPUs proportional to
// their VRAMBytes using the exact largest-remainder method (floor shares
// via big.Int, residual layers to the largest fractional remainders, ties
// → lower index). Every GPU must receive at least one layer; a split that
// would starve a GPU is an error (the placement is unusable).
func layerSplit(plan PlacementPlan, totalLayers int) ([]int, error) {
	var totalVRAM uint64
	for _, s := range plan.GPUs {
		totalVRAM += s.VRAMBytes
	}
	if totalVRAM == 0 {
		return nil, errors.New("router: placement translation: plan has zero total VRAM across its GPUs")
	}
	layers := make([]int, len(plan.GPUs))
	rems := make([]*big.Int, len(plan.GPUs))
	bigTotal := big.NewInt(int64(totalLayers))
	bigVRAM := new(big.Int).SetUint64(totalVRAM)
	var sum int
	for i, s := range plan.GPUs {
		num := new(big.Int).Mul(bigTotal, new(big.Int).SetUint64(s.VRAMBytes))
		quot, rem := new(big.Int).QuoRem(num, bigVRAM, new(big.Int))
		layers[i] = int(quot.Int64())
		rems[i] = rem
		sum += layers[i]
	}
	// Largest-remainder distribution of the residual (residual < len).
	for residual := totalLayers - sum; residual > 0; residual-- {
		best := 0
		for i := 1; i < len(rems); i++ {
			if rems[i].Cmp(rems[best]) > 0 {
				best = i
			}
		}
		layers[best]++
		rems[best].SetInt64(0) // each GPU receives at most one residual layer
	}
	for i, l := range layers {
		if l <= 0 {
			return nil, fmt.Errorf("router: placement translation: layer split leaves GPU index %d with %d layers; choose a placement with a larger share or fewer GPUs", plan.GPUs[i].GPUIndex, l)
		}
	}
	return layers, nil
}
