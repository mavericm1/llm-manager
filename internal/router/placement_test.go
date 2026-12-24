package router

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/ikllama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// est builds a minimal memory estimate carrying TotalBytes.
func est(total uint64) hwdetect.MemoryEstimate {
	return hwdetect.MemoryEstimate{
		WeightsBytes: total,
		TotalBytes:   total,
		Certainty:    hwdetect.CertaintyEstimated,
	}
}

// hasArgPair reports whether args contains flag immediately followed by value.
func hasArgPair(args []string, flag, value string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag && args[i+1] == value {
			return true
		}
	}
	return false
}

func mustPlan(t *testing.T, l *ResourceLedger, req PlacementRequest) PlacementPlan {
	t.Helper()
	plan, err := PlanPlacement(l, req)
	if err != nil {
		t.Fatalf("PlanPlacement(%+v): %v", req, err)
	}
	return plan
}

// TestPlanPlacementTwoRTX3090BestFitPacking covers the 2× 24 GiB RTX 3090
// host: a 10 GiB model picks the single best-fit GPU; a second 10 GiB
// model packs onto the same GPU (smallest sufficient free VRAM wins), and
// a 6 GiB model lands on the still-free GPU 1.
func TestPlanPlacementTwoRTX3090BestFitPacking(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	// First 10 GiB model: both GPUs have 24 GiB free; the tie-break
	// picks the lower index (best-fit packing).
	planA := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(10 * testGib)})
	if planA.Backend != "cuda" || planA.Policy != PolicySingleFirst {
		t.Errorf("plan A = %+v, want cuda/single-first", planA)
	}
	if len(planA.GPUs) != 1 || planA.GPUs[0].Device != "cuda:0" || planA.GPUs[0].GPUIndex != 0 {
		t.Fatalf("plan A GPUs = %+v, want single split on cuda:0", planA.GPUs)
	}
	if planA.GPUs[0].VRAMBytes != 10*testGib || planA.GPUs[0].WeightRatio != 1.0 {
		t.Errorf("plan A split = %+v, want 10 GiB at ratio 1.0", planA.GPUs[0])
	}
	// Allocations are directly consumable by the ledger.
	if _, err := l.TryReserve("wk-a", planA.Allocations); err != nil {
		t.Fatalf("TryReserve(plan A): %v", err)
	}
	if got := deviceOf(t, l, "cuda:0").ReservedBytes; got != 10*testGib {
		t.Errorf("cuda:0 reserved = %d, want %d", got, 10*testGib)
	}
	if planA.HostRAMBytes != DefaultHostOverheadBytes {
		t.Errorf("plan A host RAM = %d, want default overhead %d", planA.HostRAMBytes, DefaultHostOverheadBytes)
	}

	// Second 10 GiB model: cuda:0 has 14 GiB free, cuda:1 has 24 GiB —
	// best fit (smallest sufficient) packs it onto cuda:0, leaving the
	// larger GPU 1 free for bigger models.
	planB := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(10 * testGib)})
	if len(planB.GPUs) != 1 || planB.GPUs[0].Device != "cuda:0" {
		t.Fatalf("plan B GPUs = %+v, want best fit on cuda:0 (14 GiB free < 24 GiB)", planB.GPUs)
	}
	if _, err := l.TryReserve("wk-b", planB.Allocations); err != nil {
		t.Fatalf("TryReserve(plan B): %v", err)
	}
	if got := deviceOf(t, l, "cuda:0").ReservedBytes; got != 20*testGib {
		t.Errorf("cuda:0 reserved = %d, want %d", got, 20*testGib)
	}

	// A 6 GiB model no longer fits cuda:0 (4 GiB free): it lands on the
	// still-free GPU 1.
	planC := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(6 * testGib)})
	if len(planC.GPUs) != 1 || planC.GPUs[0].Device != "cuda:1" {
		t.Fatalf("plan C GPUs = %+v, want cuda:1", planC.GPUs)
	}
	if _, err := l.TryReserve("wk-c", planC.Allocations); err != nil {
		t.Fatalf("TryReserve(plan C): %v", err)
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("InvariantCheck: %v", err)
	}
}

// TestPlanPlacementTensorSplit36GiB covers the automatic split: a 36 GiB
// model on 2× 24 GiB GPUs splits 50/50 across both GPUs with exact
// allocations (including one extra-GPU driver context and the host
// overhead), and translates to a deterministic llama-server tensor-split.
func TestPlanPlacementTensorSplit36GiB(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	plan := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(36 * testGib)})
	if plan.Policy != PolicyTensorSplit {
		t.Errorf("plan policy = %q, want tensor-split (single-first exhausted, auto split)", plan.Policy)
	}
	if len(plan.GPUs) != 2 {
		t.Fatalf("plan GPUs = %+v, want 2 splits", plan.GPUs)
	}
	// totalBooked = 36 GiB + one extra-GPU CUDA driver context (400 MiB).
	totalBooked := 36*testGib + cudaExtraGPUContextBytes
	wantEach := totalBooked / 2 // 2× 24 GiB: exact halves, no residual
	if plan.GPUs[0].Device != "cuda:0" || plan.GPUs[1].Device != "cuda:1" {
		t.Errorf("split devices = [%s %s], want [cuda:0 cuda:1] in ascending index order", plan.GPUs[0].Device, plan.GPUs[1].Device)
	}
	for i, s := range plan.GPUs {
		if s.VRAMBytes != wantEach {
			t.Errorf("split %d VRAMBytes = %d, want %d", i, s.VRAMBytes, wantEach)
		}
		if math.Abs(s.WeightRatio-0.5) > 1e-9 {
			t.Errorf("split %d WeightRatio = %v, want 0.5", i, s.WeightRatio)
		}
	}
	// Allocations: both GPUs + the default 256 MiB host overhead.
	wantAllocs := []Allocation{
		{Device: "cuda:0", Bytes: wantEach},
		{Device: "cuda:1", Bytes: wantEach},
		{Device: HostRAMDeviceID, Bytes: DefaultHostOverheadBytes},
	}
	if len(plan.Allocations) != len(wantAllocs) {
		t.Fatalf("plan allocations = %+v, want %+v", plan.Allocations, wantAllocs)
	}
	for i, a := range wantAllocs {
		if plan.Allocations[i] != a {
			t.Errorf("allocation %d = %+v, want %+v", i, plan.Allocations[i], a)
		}
	}
	// The plan's allocations reserve BOTH GPUs atomically.
	if _, err := l.TryReserve("wk-split", plan.Allocations); err != nil {
		t.Fatalf("TryReserve(split plan): %v", err)
	}
	if got := deviceOf(t, l, "cuda:0").ReservedBytes; got != wantEach {
		t.Errorf("cuda:0 reserved = %d, want %d", got, wantEach)
	}
	if got := deviceOf(t, l, "cuda:1").ReservedBytes; got != wantEach {
		t.Errorf("cuda:1 reserved = %d, want %d", got, wantEach)
	}
	if err := l.InvariantCheck(); err != nil {
		t.Errorf("InvariantCheck: %v", err)
	}

	// llama-server translation: --split-mode layer + deterministic
	// "0.50,0.50" tensor split.
	out, err := ApplyPlacementToOptions(llama.AdapterName, adapters.RuntimeOptions{}, plan)
	if err != nil {
		t.Fatalf("ApplyPlacementToOptions(llama): %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--split-mode", "layer") {
		t.Errorf("llama argv missing --split-mode layer: %v", out.ExtraArgs)
	}
	if !hasArgPair(out.ExtraArgs, "--tensor-split", "0.50,0.50") {
		t.Errorf("llama argv missing --tensor-split 0.50,0.50: %v", out.ExtraArgs)
	}
}

// TestPlanPlacementAsymmetric24Plus12 covers the asymmetric host
// (24 GiB + 12 GiB): a 28 GiB model produces the proportional weights
// (~0.67 / ~0.33), the valid llama-server / ik-llama-server tensor-split
// args AND the mistralrs layer split.
func TestPlanPlacementAsymmetric24Plus12(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 12*testGib),
	)

	plan := mustPlan(t, l, PlacementRequest{
		Backend:    "cuda",
		Estimate:   est(28 * testGib),
		LayerCount: 32,
	})
	if plan.Policy != PolicyTensorSplit || len(plan.GPUs) != 2 {
		t.Fatalf("plan = %+v, want a 2-GPU tensor split", plan)
	}
	// Exact expected split (integer reference arithmetic: 24/36 = 2/3;
	// the direct product would overflow uint64).
	totalBooked := 28*testGib + cudaExtraGPUContextBytes // 30484201472
	wantVRAM0 := totalBooked * 2 / 3
	wantVRAM1 := totalBooked - wantVRAM0
	if plan.GPUs[0].VRAMBytes != wantVRAM0 || plan.GPUs[1].VRAMBytes != wantVRAM1 {
		t.Errorf("splits = [%d %d], want [%d %d]",
			plan.GPUs[0].VRAMBytes, plan.GPUs[1].VRAMBytes, wantVRAM0, wantVRAM1)
	}
	// Proportional weights ~0.67 / ~0.33 summing to 1.0.
	if math.Abs(plan.GPUs[0].WeightRatio-2.0/3.0) > 1e-6 {
		t.Errorf("WeightRatio[0] = %v, want ~0.6667", plan.GPUs[0].WeightRatio)
	}
	if math.Abs(plan.GPUs[1].WeightRatio-1.0/3.0) > 1e-6 {
		t.Errorf("WeightRatio[1] = %v, want ~0.3333", plan.GPUs[1].WeightRatio)
	}
	ratioSum := plan.GPUs[0].WeightRatio + plan.GPUs[1].WeightRatio
	if math.Abs(ratioSum-1.0) > 1e-9 {
		t.Errorf("WeightRatio sum = %v, want 1.0", ratioSum)
	}
	if _, err := l.TryReserve("wk-asym", plan.Allocations); err != nil {
		t.Fatalf("TryReserve(asym plan): %v", err)
	}

	// llama-server: --split-mode layer --tensor-split 0.67,0.33.
	for _, adapterName := range []string{llama.AdapterName, ikllama.AdapterName} {
		out, err := ApplyPlacementToOptions(adapterName, adapters.RuntimeOptions{}, plan)
		if err != nil {
			t.Fatalf("ApplyPlacementToOptions(%s): %v", adapterName, err)
		}
		if !hasArgPair(out.ExtraArgs, "--split-mode", "layer") ||
			!hasArgPair(out.ExtraArgs, "--tensor-split", "0.67,0.33") {
			t.Errorf("%s argv missing layer split args: %v", adapterName, out.ExtraArgs)
		}
	}

	// mistralrs: proportional layer split over 32 layers →
	// floors [21, 10], residual 1 to the largest fractional remainder
	// (GPU 1: 0.67 > 0.33) → [21, 11] → "0:21;1:11".
	out, err := ApplyPlacementToOptions(mistralrs.AdapterName, adapters.RuntimeOptions{}, plan)
	if err != nil {
		t.Fatalf("ApplyPlacementToOptions(mistralrs): %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--device-layers", "0:21;1:11") {
		t.Errorf("mistralrs argv missing --device-layers 0:21;1:11: %v", out.ExtraArgs)
	}
	if out.GPULayers != nil {
		t.Errorf("mistralrs GPULayers = %v, want nil (device mapping fully pinned)", *out.GPULayers)
	}
}

func TestPlanPlacementAllowedGPUs(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	// Pin to GPU 1 only: the 10 GiB model lands on cuda:1.
	plan := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(10 * testGib), AllowedGPUs: []int{1}})
	if len(plan.GPUs) != 1 || plan.GPUs[0].Device != "cuda:1" {
		t.Errorf("pinned plan GPUs = %+v, want cuda:1", plan.GPUs)
	}

	// Pin to GPU 0 only: a 36 GiB model can no longer use GPU 1 →
	// impossible.
	_, err := PlanPlacement(l, PlacementRequest{Backend: "cuda", Estimate: est(36 * testGib), AllowedGPUs: []int{0}})
	if !errors.Is(err, ErrPlacementImpossible) {
		t.Errorf("pinned 36 GiB plan err = %v, want ErrPlacementImpossible", err)
	}

	// Pin to both GPUs: the 36 GiB model splits as usual.
	plan2 := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(36 * testGib), AllowedGPUs: []int{0, 1}})
	if len(plan2.GPUs) != 2 {
		t.Errorf("pinned 36 GiB plan GPUs = %+v, want 2 splits", plan2.GPUs)
	}

	// An allowed index naming no ledger device contributes nothing.
	_, err = PlanPlacement(l, PlacementRequest{Backend: "cuda", Estimate: est(10 * testGib), AllowedGPUs: []int{5}})
	if !errors.Is(err, ErrPlacementImpossible) {
		t.Errorf("unknown allowed GPU err = %v, want ErrPlacementImpossible", err)
	}

	// Negative indices are rejected.
	_, err = PlanPlacement(l, PlacementRequest{Backend: "cuda", Estimate: est(10 * testGib), AllowedGPUs: []int{-1}})
	if err == nil {
		t.Error("negative AllowedGPUs index accepted, want rejection")
	}
}

func TestPlanPlacementCPU(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testHostRAM(64*testGib))

	// Backend "cpu": the whole estimate books on host-ram.
	plan := mustPlan(t, l, PlacementRequest{Backend: "cpu", Estimate: est(8 * testGib)})
	if plan.Backend != "cpu" || plan.Policy != PolicyCPUOnly {
		t.Errorf("cpu plan = %+v, want cpu/cpu-only", plan)
	}
	if len(plan.GPUs) != 0 {
		t.Errorf("cpu plan GPUs = %+v, want none", plan.GPUs)
	}
	if plan.HostRAMBytes != 8*testGib || len(plan.Allocations) != 1 ||
		plan.Allocations[0] != (Allocation{Device: HostRAMDeviceID, Bytes: 8 * testGib}) {
		t.Errorf("cpu plan = %+v, want 8 GiB on host-ram", plan)
	}
	if _, err := l.TryReserve("wk-cpu", plan.Allocations); err != nil {
		t.Fatalf("TryReserve(cpu plan): %v", err)
	}

	// PolicyCPUOnly forces host RAM even for a cuda request.
	plan2 := mustPlan(t, l, PlacementRequest{Backend: "cuda", Policy: PolicyCPUOnly, Estimate: est(4 * testGib)})
	if plan2.Backend != "cpu" || plan2.Policy != PolicyCPUOnly || plan2.HostRAMBytes != 4*testGib {
		t.Errorf("cpu-only policy plan = %+v, want forced cpu placement", plan2)
	}

	// Host RAM too small → impossible.
	_, err := PlanPlacement(l, PlacementRequest{Backend: "cpu", Estimate: est(100 * testGib)})
	if !errors.Is(err, ErrPlacementImpossible) {
		t.Errorf("oversized cpu plan err = %v, want ErrPlacementImpossible", err)
	}
}

func TestPlanPlacementImpossible(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t,
		testHostRAM(64*testGib),
		testGPU(0, 24*testGib),
		testGPU(1, 24*testGib),
	)

	// 100 GiB on 2× 24 GiB GPUs: demonstrably impossible.
	_, err := PlanPlacement(l, PlacementRequest{Backend: "cuda", Estimate: est(100 * testGib)})
	if !errors.Is(err, ErrPlacementImpossible) {
		t.Errorf("100 GiB plan err = %v, want ErrPlacementImpossible", err)
	}

	// A vulkan backend with no vulkan devices in the ledger is honestly
	// impossible (hwdetect tracks no Vulkan memory fields).
	_, err = PlanPlacement(l, PlacementRequest{Backend: "vulkan", Estimate: est(10 * testGib)})
	if !errors.Is(err, ErrPlacementImpossible) {
		t.Errorf("vulkan plan err = %v, want ErrPlacementImpossible", err)
	}
}

func TestPlanPlacementForCapacity(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testHostRAM(64*testGib), testGPU(0, 24*testGib))

	// cuda:0 is fully booked.
	res, err := l.TryReserve("wk-full", []Allocation{{Device: "cuda:0", Bytes: 24 * testGib}})
	if err != nil {
		t.Fatalf("TryReserve: %v", err)
	}

	req := PlacementRequest{Backend: "cuda", Estimate: est(20 * testGib)}
	// Against current state: impossible (0 bytes free).
	if _, err := PlanPlacement(l, req); !errors.Is(err, ErrPlacementImpossible) {
		t.Errorf("PlanPlacement err = %v, want ErrPlacementImpossible", err)
	}
	// Against total capacity: a 20 GiB model would fit on cuda:0 alone —
	// 3E learns that evicting the reservation makes it fit.
	plan, err := PlanPlacementForCapacity(l, req)
	if err != nil {
		t.Fatalf("PlanPlacementForCapacity: %v", err)
	}
	if len(plan.GPUs) != 1 || plan.GPUs[0].Device != "cuda:0" || plan.GPUs[0].VRAMBytes != 20*testGib {
		t.Errorf("capacity plan = %+v, want single cuda:0 split of 20 GiB", plan)
	}
	// The eviction simulation agrees: releasing res makes it fit.
	got, ok := l.CanFitWithEviction([]Allocation{{Device: "cuda:0", Bytes: 20 * testGib}}, []string{res.ID})
	if !ok || len(got) != 1 || got[0] != res.ID {
		t.Errorf("CanFitWithEviction = (%v, %v), want ([%s], true)", got, ok, res.ID)
	}
}

func TestPlanPlacementHostOverheadConfigurable(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testHostRAM(64*testGib), testGPU(0, 24*testGib))

	plan := mustPlan(t, l, PlacementRequest{
		Backend:           "cuda",
		Estimate:          est(10 * testGib),
		HostOverheadBytes: 1 * testGib,
	})
	if plan.HostRAMBytes != 1*testGib {
		t.Errorf("plan host RAM = %d, want 1 GiB", plan.HostRAMBytes)
	}
	found := false
	for _, a := range plan.Allocations {
		if a.Device == HostRAMDeviceID {
			found = true
			if a.Bytes != 1*testGib {
				t.Errorf("host allocation = %+v, want 1 GiB", a)
			}
		}
	}
	if !found {
		t.Errorf("plan allocations lack a host-ram allocation: %+v", plan.Allocations)
	}

	// A ledger without host-ram tracks no overhead: the GPU plan still
	// works and says so.
	gpuOnly := mustNewLedger(t, testGPU(0, 24*testGib))
	plan2 := mustPlan(t, gpuOnly, PlacementRequest{Backend: "cuda", Estimate: est(10 * testGib)})
	if plan2.HostRAMBytes != 0 {
		t.Errorf("gpu-only plan host RAM = %d, want 0", plan2.HostRAMBytes)
	}
	for _, a := range plan2.Allocations {
		if a.Device == HostRAMDeviceID {
			t.Errorf("gpu-only plan booked host-ram: %+v", plan2.Allocations)
		}
	}
	if !strings.Contains(plan2.Reason, "host overhead not booked") {
		t.Errorf("gpu-only plan reason = %q, want the overhead note", plan2.Reason)
	}
}

func TestPlanPlacementValidation(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testGPU(0, 8*testGib))

	if _, err := PlanPlacement(nil, PlacementRequest{Backend: "cpu", Estimate: est(testGib)}); err == nil {
		t.Error("nil ledger accepted, want rejection")
	}
	if _, err := PlanPlacement(l, PlacementRequest{Backend: "tpu", Estimate: est(testGib)}); err == nil {
		t.Error("invalid backend accepted, want rejection")
	}
	if _, err := PlanPlacement(l, PlacementRequest{Backend: "cuda", Policy: "magic", Estimate: est(testGib)}); err == nil {
		t.Error("invalid policy accepted, want rejection")
	}
	if _, err := PlanPlacement(l, PlacementRequest{Backend: "cuda", Estimate: est(0)}); err == nil {
		t.Error("zero estimate accepted, want rejection")
	}
}

func TestApplyPlacementToOptionsLlama(t *testing.T) {
	t.Parallel()
	single := PlacementPlan{
		Backend: "cuda",
		Policy:  PolicySingleFirst,
		GPUs:    []DeviceSplit{{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 10 * testGib, WeightRatio: 1.0}},
	}
	cpu := PlacementPlan{Backend: "cpu", Policy: PolicyCPUOnly}
	multi := PlacementPlan{
		Backend: "cuda",
		Policy:  PolicyTensorSplit,
		GPUs: []DeviceSplit{
			{Device: "cuda:0", GPUIndex: 0, VRAMBytes: 20 * testGib, WeightRatio: 2.0 / 3.0},
			{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 10 * testGib, WeightRatio: 1.0 / 3.0},
		},
	}

	// CPU placement → GPULayers ptr(0), no GPU args.
	out, err := ApplyPlacementToOptions(llama.AdapterName, adapters.RuntimeOptions{}, cpu)
	if err != nil {
		t.Fatalf("llama cpu translation: %v", err)
	}
	if out.GPULayers == nil || *out.GPULayers != 0 {
		t.Errorf("llama cpu GPULayers = %v, want ptr(0)", out.GPULayers)
	}
	if len(out.ExtraArgs) != 0 {
		t.Errorf("llama cpu ExtraArgs = %v, want none", out.ExtraArgs)
	}

	// Single GPU → --main-gpu <idx> --split-mode none.
	out, err = ApplyPlacementToOptions(llama.AdapterName, adapters.RuntimeOptions{}, single)
	if err != nil {
		t.Fatalf("llama single translation: %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--main-gpu", "1") || !hasArgPair(out.ExtraArgs, "--split-mode", "none") {
		t.Errorf("llama single argv = %v, want --main-gpu 1 --split-mode none", out.ExtraArgs)
	}

	// Multi-GPU → --split-mode layer --tensor-split 0.67,0.33.
	out, err = ApplyPlacementToOptions(ikllama.AdapterName, adapters.RuntimeOptions{}, multi)
	if err != nil {
		t.Fatalf("ikllama multi translation: %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--split-mode", "layer") || !hasArgPair(out.ExtraArgs, "--tensor-split", "0.67,0.33") {
		t.Errorf("ikllama multi argv = %v, want --split-mode layer --tensor-split 0.67,0.33", out.ExtraArgs)
	}

	// base options are NEVER mutated: the ExtraArgs slice is a fresh copy.
	base := adapters.RuntimeOptions{ExtraArgs: []string{"--existing"}}
	out, err = ApplyPlacementToOptions(llama.AdapterName, base, single)
	if err != nil {
		t.Fatalf("llama translation with base: %v", err)
	}
	out.ExtraArgs[0] = "--clobbered"
	if base.ExtraArgs[0] != "--existing" {
		t.Errorf("base ExtraArgs mutated: %v", base.ExtraArgs)
	}
	if base.GPULayers != nil {
		t.Error("base GPULayers mutated")
	}

	// Unified Apple Silicon Metal placement books on host-ram without forcing GPULayers=0.
	l := mustNewLedger(t, testHostRAM(64*testGib))
	metalPlan := mustPlan(t, l, PlacementRequest{Backend: "metal", Estimate: est(16 * testGib)})
	if metalPlan.Backend != "metal" || metalPlan.HostRAMBytes != 16*testGib || len(metalPlan.GPUs) != 0 {
		t.Fatalf("metal plan = %+v, want unified host-ram booking", metalPlan)
	}
	allLayers := -1
	metalOut, err := ApplyPlacementToOptions(llama.AdapterName, adapters.RuntimeOptions{GPULayers: &allLayers}, metalPlan)
	if err != nil {
		t.Fatalf("llama metal translation: %v", err)
	}
	if metalOut.GPULayers == nil || *metalOut.GPULayers != -1 {
		t.Errorf("llama metal GPULayers = %v, want -1 preserved", metalOut.GPULayers)
	}

	// sd-server accepts single-device / unified placements and rejects multi-GPU tensor splits.
	if _, err := ApplyPlacementToOptions(sdcpp.AdapterName, adapters.RuntimeOptions{}, single); err != nil {
		t.Errorf("sd-server single placement: %v", err)
	}
	if _, err := ApplyPlacementToOptions(sdcpp.AdapterName, adapters.RuntimeOptions{}, multi); err == nil {
		t.Errorf("sd-server multi-GPU split unexpectedly succeeded")
	}
}

func TestApplyPlacementToOptionsMistralrs(t *testing.T) {
	t.Parallel()
	single0 := PlacementPlan{
		Backend: "cuda",
		GPUs:    []DeviceSplit{{Device: "cuda:0", GPUIndex: 0, VRAMBytes: 10 * testGib, WeightRatio: 1.0}},
	}
	single1 := PlacementPlan{
		Backend: "cuda",
		GPUs:    []DeviceSplit{{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 10 * testGib, WeightRatio: 1.0}},
	}
	cpu := PlacementPlan{Backend: "cpu", Policy: PolicyCPUOnly}
	multi := PlacementPlan{
		Backend:    "cuda",
		LayerCount: 32,
		GPUs: []DeviceSplit{
			{Device: "cuda:0", GPUIndex: 0, VRAMBytes: 15 * testGib, WeightRatio: 0.5},
			{Device: "cuda:1", GPUIndex: 1, VRAMBytes: 15 * testGib, WeightRatio: 0.5},
		},
	}
	multiNoLayers := multi
	multiNoLayers.LayerCount = 0

	// CPU placement → GPULayers ptr(0) (BuildCmd maps it to --cpu).
	out, err := ApplyPlacementToOptions(mistralrs.AdapterName, adapters.RuntimeOptions{}, cpu)
	if err != nil {
		t.Fatalf("mistralrs cpu translation: %v", err)
	}
	if out.GPULayers == nil || *out.GPULayers != 0 {
		t.Errorf("mistralrs cpu GPULayers = %v, want ptr(0)", out.GPULayers)
	}

	// Single GPU with an explicit layer count → --device-layers <idx>:<n>,
	// GPULayers cleared so BuildCmd never emits a conflicting mapping.
	layers := 12
	base := adapters.RuntimeOptions{GPULayers: &layers}
	out, err = ApplyPlacementToOptions(mistralrs.AdapterName, base, single1)
	if err != nil {
		t.Fatalf("mistralrs single translation: %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--device-layers", "1:12") {
		t.Errorf("mistralrs single argv = %v, want --device-layers 1:12", out.ExtraArgs)
	}
	if out.GPULayers != nil {
		t.Error("mistralrs single GPULayers = set, want nil (pinned device map)")
	}
	if base.GPULayers == nil || *base.GPULayers != 12 {
		t.Error("base GPULayers mutated")
	}

	// Single GPU without a layer count → engine default mapping (no flag).
	out, err = ApplyPlacementToOptions(mistralrs.AdapterName, adapters.RuntimeOptions{}, single0)
	if err != nil {
		t.Fatalf("mistralrs single-default translation: %v", err)
	}
	for _, arg := range out.ExtraArgs {
		if strings.Contains(arg, "device-layers") {
			t.Errorf("mistralrs default single emitted %q, want no device flag", arg)
		}
	}

	// CPU-only base options contradicting a GPU plan → clear error.
	zero := 0
	cpuBase := adapters.RuntimeOptions{GPULayers: &zero}
	if _, err := ApplyPlacementToOptions(mistralrs.AdapterName, cpuBase, single0); err == nil {
		t.Error("mistralrs accepted a CPU-only base with a GPU plan, want rejection")
	}

	// Multi-GPU 50/50 over 32 layers → "0:16;1:16".
	out, err = ApplyPlacementToOptions(mistralrs.AdapterName, adapters.RuntimeOptions{}, multi)
	if err != nil {
		t.Fatalf("mistralrs multi translation: %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--device-layers", "0:16;1:16") {
		t.Errorf("mistralrs multi argv = %v, want --device-layers 0:16;1:16", out.ExtraArgs)
	}

	// Multi-GPU without a layer count → clear error.
	if _, err := ApplyPlacementToOptions(mistralrs.AdapterName, adapters.RuntimeOptions{}, multiNoLayers); err == nil {
		t.Error("mistralrs multi-GPU without layer count accepted, want clear rejection")
	}
}

func TestApplyPlacementToOptionsSeppia(t *testing.T) {
	t.Parallel()
	cpu := PlacementPlan{Backend: "cpu"}
	if _, err := ApplyPlacementToOptions(seppia.AdapterName, adapters.RuntimeOptions{}, cpu); err == nil {
		t.Error("seppia accepted CPU-only plan, want rejection")
	}

	single := PlacementPlan{Backend: "cuda", GPUs: []DeviceSplit{{Device: "cuda:1", GPUIndex: 1}}}
	out, err := ApplyPlacementToOptions(seppia.AdapterName, adapters.RuntimeOptions{}, single)
	if err != nil {
		t.Fatalf("seppia single GPU translation: %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--device", "1") {
		t.Errorf("seppia single argv = %v, want --device 1", out.ExtraArgs)
	}

	multi := PlacementPlan{
		Backend: "cuda",
		GPUs: []DeviceSplit{
			{Device: "cuda:0", GPUIndex: 0},
			{Device: "cuda:1", GPUIndex: 1},
			{Device: "cuda:2", GPUIndex: 2},
		},
	}
	out, err = ApplyPlacementToOptions(seppia.AdapterName, adapters.RuntimeOptions{}, multi)
	if err != nil {
		t.Fatalf("seppia multi GPU translation: %v", err)
	}
	if !hasArgPair(out.ExtraArgs, "--device", "0") || !hasArgPair(out.ExtraArgs, "--peer-gpus", "1,2") {
		t.Errorf("seppia multi argv = %v, want --device 0 --peer-gpus 1,2", out.ExtraArgs)
	}
}

func TestApplyPlacementToOptionsUnknownAdapter(t *testing.T) {
	t.Parallel()
	plan := PlacementPlan{Backend: "cuda", GPUs: []DeviceSplit{{Device: "cuda:0", GPUIndex: 0}}}
	if _, err := ApplyPlacementToOptions("vllm-server", adapters.RuntimeOptions{}, plan); err == nil {
		t.Error("unknown adapter accepted, want rejection")
	}
}

func TestVLLMExclusiveGPU(t *testing.T) {
	t.Parallel()
	l := mustNewLedger(t, testGPU(0, 24*testGib), testGPU(1, 24*testGib))
	p := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(testGib)})
	if _, err := l.TryReserve("first", p.Allocations); err != nil {
		t.Fatal(err)
	}
	req := PlacementRequest{Backend: "cuda", Estimate: est(testGib), ExclusiveGPU: true}
	plan := mustPlan(t, l, req)
	if len(plan.GPUs) != 1 || plan.GPUs[0].GPUIndex != 1 || plan.GPUs[0].VRAMBytes != 24*testGib {
		t.Fatal(plan)
	}
	opts, err := ApplyPlacementToOptions("vllm", adapters.RuntimeOptions{}, plan)
	if err != nil || !hasArgPair(opts.ExtraArgs, "--device", "1") {
		t.Fatalf("%+v: %v", opts, err)
	}
	if _, err := l.TryReserve("second", plan.Allocations); err != nil {
		t.Fatal(err)
	}
	if _, err := PlanPlacement(l, req); !errors.Is(err, ErrPlacementImpossible) {
		t.Fatalf("shared GPU: %v", err)
	}
	if _, err := PlanPlacementForCapacity(l, req); err != nil {
		t.Fatal(err)
	}
	// PolicyTensorSplit must still place an ExclusiveGPU workload on one free GPU.
	l2 := mustNewLedger(t, testGPU(0, 24*testGib), testGPU(1, 24*testGib))
	tsPlan := mustPlan(t, l2, PlacementRequest{Backend: "cuda", Policy: PolicyTensorSplit, Estimate: est(testGib), ExclusiveGPU: true})
	if len(tsPlan.GPUs) != 1 || tsPlan.GPUs[0].VRAMBytes != 24*testGib {
		t.Fatalf("tensor-split exclusive GPU plan = %+v", tsPlan)
	}
	// PolicyCPUOnly must reject ExclusiveGPU rather than booking host RAM while running on GPU 0.
	if _, err := PlanPlacement(l2, PlacementRequest{Backend: "cuda", Policy: PolicyCPUOnly, Estimate: est(testGib), ExclusiveGPU: true}); !errors.Is(err, ErrPlacementImpossible) {
		t.Fatalf("cpu-only exclusive GPU: got %v, want ErrPlacementImpossible", err)
	}
}

func TestVLLMPlacementBackends(t *testing.T) {
	t.Parallel()
	for _, backend := range []string{"cpu", "metal"} {
		opts, err := ApplyPlacementToOptions("vllm", adapters.RuntimeOptions{}, PlacementPlan{Backend: backend})
		if err != nil || len(opts.ExtraArgs) != 0 {
			t.Fatalf("%s: %+v %v", backend, opts, err)
		}
	}
	l := mustNewLedger(t, testGPU(0, 24*testGib))
	plan := mustPlan(t, l, PlacementRequest{Backend: "cuda", Estimate: est(testGib)})
	for _, backend := range []string{"rocm", "sycl"} {
		plan.Backend = backend
		opts, err := ApplyPlacementToOptions("vllm", adapters.RuntimeOptions{}, plan)
		if err != nil || !hasArgPair(opts.ExtraArgs, "--device", "0") {
			t.Fatalf("%s: %+v %v", backend, opts, err)
		}
	}
}
