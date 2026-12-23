package resolver

import (
	"fmt"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// feasible is a survivor that passed stage 2 with its verdict.
type feasible struct {
	survivor
	fit       FitClass
	est       hwdetect.MemoryEstimate
	effective adapters.RuntimeOptions
	proposed  *int
}

// evaluateFeasibility runs stage 2 over every survivor. FitImpossible
// candidates are rejected with exact sizes; everything else survives with
// its verdict, effective options and notes.
func evaluateFeasibility(req Request, survivors []survivor) ([]feasible, []Rejection) {
	out := make([]feasible, 0, len(survivors))
	var rejections []Rejection
	for _, s := range survivors {
		f, rej := checkFeasibility(req, s)
		if rej != nil {
			rejections = append(rejections, *rej)
			continue
		}
		out = append(out, f)
	}
	return out, rejections
}

// checkFeasibility computes the advisory estimate for one survivor and
// classifies the fit. It returns a *Rejection (non-nil) exactly for
// demonstrable impossibility.
func checkFeasibility(req Request, s survivor) (feasible, *Rejection) {
	a := s.artifact
	weights := totalMemberBytes(req.Model.Members)
	est := hwdetect.EstimateWorkloadMemory(weights, req.Model.Metadata, req.Options, a.Backend)
	f := feasible{survivor: s, est: est, effective: req.Options}
	f.notes = append(f.notes, fmt.Sprintf("memory estimate: total %s (weights %s, KV cache %s, compute buffers %s, driver context %s; certainty %s)",
		humanBytes(est.TotalBytes), humanBytes(est.WeightsBytes), humanBytes(est.KVCacheBytes),
		humanBytes(est.ComputeBufferBytes), humanBytes(est.DriverContextBytes), est.Certainty))

	switch a.Backend {
	case "cpu":
		return f.cpuFit(req, weights)
	case "cuda":
		return f.cudaFit(req, weights)
	case "vulkan":
		return f.vulkanFit(req, weights)
	case "sycl":
		return f.syclFit(req, weights)
	case "rocm":
		return f.rocmFit(req, weights)
	case "metal":
		return f.metalFit(req, weights)
	default:
		// Stage 1 already rejects unknown backends; this is defensive.
		f.fit = FitUncertain
		f.notes = append(f.notes, fmt.Sprintf("unknown backend %q; fit cannot be classified", a.Backend))
		return f, nil
	}
}

// cpuFit classifies a CPU candidate against host RAM. Demonstrable
// impossibility requires verified memory totals (1I caveat: AvailableBytes
// == 0 when MemAvailable is absent is NOT zero RAM).
func (f *feasible) cpuFit(req Request, weights uint64) (feasible, *Rejection) {
	mem := req.Host.Memory
	verifiedRAM := mem.Confidence == hwdetect.ConfidenceVerified && mem.TotalBytes > 0
	rej := func(format string, args ...any) *Rejection {
		return &Rejection{
			Name: f.artifact.Name, Variant: f.artifact.Variant, Digest: f.artifact.SHA256,
			Stage:  StageFeasibility,
			Reason: fmt.Sprintf(format, args...),
		}
	}
	switch {
	case verifiedRAM && weights > mem.TotalBytes:
		f.fit = FitImpossible
		return *f, rej("model weights %s exceed host memory %s", humanBytes(weights), humanBytes(mem.TotalBytes))
	case estUncertain(f.est) || mem.AvailableBytes == 0:
		f.fit = FitUncertain
		f.notes = append(f.notes, "memory fit uncertain: available memory or estimate dimensions are not fully known (MemAvailable absence is not zero RAM); the estimate is advisory (ARCHITECTURE.md §8)")
	case f.est.TotalBytes <= mem.AvailableBytes:
		f.fit = FitFull
		f.notes = append(f.notes, fmt.Sprintf("estimated %s fits in %s available host memory", humanBytes(f.est.TotalBytes), humanBytes(mem.AvailableBytes)))
	case verifiedRAM && f.est.TotalBytes > mem.TotalBytes:
		f.fit = FitImpossible
		return *f, rej("estimated memory %s (weights %s + KV cache + buffers) exceeds host memory %s", humanBytes(f.est.TotalBytes), humanBytes(weights), humanBytes(mem.TotalBytes))
	default:
		f.fit = FitUncertain
		f.notes = append(f.notes, fmt.Sprintf("tight RAM: estimated %s fits total host memory %s but exceeds the %s currently available snapshot; the estimate is advisory",
			humanBytes(f.est.TotalBytes), humanBytes(mem.TotalBytes), humanBytes(mem.AvailableBytes)))
	}
	return *f, nil
}

// cudaFit classifies a CUDA candidate against the best compatible GPU's
// VRAM budget and host RAM, proposing a proportional partial offload when
// the full estimate does not fit VRAM but the weights fit RAM.
func (f *feasible) cudaFit(req Request, weights uint64) (feasible, *Rejection) {
	rej := func(format string, args ...any) *Rejection {
		return &Rejection{
			Name: f.artifact.Name, Variant: f.artifact.Variant, Digest: f.artifact.SHA256,
			Stage:  StageFeasibility,
			Reason: fmt.Sprintf(format, args...),
		}
	}
	mem := req.Host.Memory
	ramHoldsWeights := mem.TotalBytes == 0 || weights <= mem.TotalBytes

	// Determine the best compatible GPU's VRAM budget (stage 1 already
	// verified at least one matching GPU for non-synthetic candidates).
	var budget uint64
	var budgetKnown bool
	var bestName string
	if !f.synthetic {
		matches, ptxNote, ok := matchCUDAGPUs(f.artifact, req.Host)
		if ok {
			if ptxNote != "" && !containsSubstring(f.notes, ptxNote) {
				// Stage 1 already records the PTX-JIT note on the survivor;
				// only add it when missing (defensive).
				f.notes = append(f.notes, ptxNote)
			}
			for _, m := range matches {
				b := m.gpu.TotalVRAMBytes
				freeKnown := m.gpu.FreeVRAMKnown
				if freeKnown {
					b = m.gpu.FreeVRAMBytes
				}
				// Deterministic best pick: strictly larger budget wins;
				// ties keep the first GPU in snapshot order.
				if !budgetKnown || b > budget {
					budget = b
					budgetKnown = true
					bestName = m.gpu.Name
					if !freeKnown {
						f.notes = append(f.notes, fmt.Sprintf("free VRAM not reported for GPU %q; using total VRAM %s — free VRAM is a changing snapshot (ARCHITECTURE.md §8)", m.gpu.Name, humanBytes(b)))
					}
				}
			}
		}
	}
	if !budgetKnown {
		// No VRAM budget could be established: for synthetic installed
		// candidates the host GPU state was not re-verified in stage 1;
		// otherwise (defensive) no compatible GPU could be determined.
		f.fit = FitUncertain
		if f.synthetic {
			f.notes = append(f.notes, "GPU VRAM budget not re-verified for the installed engine; fit is uncertain")
		} else {
			f.notes = append(f.notes, "no compatible GPU VRAM budget could be determined; fit is uncertain")
		}
		return *f, nil
	}

	// -1 explicitly requests all layers. Preserve that choice just like a
	// positive layer count when the estimate exceeds the current VRAM snapshot.
	explicitLayers := req.Options.GPULayers != nil && *req.Options.GPULayers != 0
	switch {
	case f.est.TotalBytes <= budget:
		f.fit = FitFull
		if req.Options.GPULayers == nil {
			all := -1
			f.effective.GPULayers = &all
			f.notes = append(f.notes, fmt.Sprintf("estimated %s fits in %s VRAM on %q; offloading all layers (gpu_layers=-1)", humanBytes(f.est.TotalBytes), humanBytes(budget), bestName))
		} else {
			f.notes = append(f.notes, fmt.Sprintf("estimated %s fits in %s VRAM on %q with the explicit gpu_layers=%d", humanBytes(f.est.TotalBytes), humanBytes(budget), bestName, *req.Options.GPULayers))
		}
		if estUncertain(f.est) {
			f.notes = append(f.notes, "the estimate itself is uncertain (unknown GGUF dimensions or KV type); the fit verdict is advisory")
		}
	case f.artifact.Adapter == "vllm":
		if weights > budget {
			return *f, rej("vllm needs all weights on one GPU (%s weights, %s available)", humanBytes(weights), humanBytes(budget))
		}
		f.fit = FitUncertain
		f.notes = append(f.notes, "vllm requires full GPU residency and the estimated workload exceeds available VRAM")
	case ramHoldsWeights && req.Options.GPULayers == nil:
		// Partial offload: VRAM cannot hold the full estimate but host RAM
		// can hold the weights, so propose a proportional layer split.
		layers := req.Model.Metadata.LayerCount
		proposed := 0
		if layers > 0 && f.est.TotalBytes > 0 {
			proposed = int(uint64(layers) * budget / f.est.TotalBytes)
			if proposed > layers {
				proposed = layers
			}
		}
		if proposed >= 1 {
			f.fit = FitPartialOffload
			p := proposed
			f.proposed = &p
			f.effective.GPULayers = &p
			f.notes = append(f.notes, fmt.Sprintf("full estimate %s exceeds the %s VRAM budget on %q; host RAM can hold the %s weights, so proposing partial offload of %d/%d layers to the GPU (proportional to the VRAM share of the estimate)",
				humanBytes(f.est.TotalBytes), humanBytes(budget), bestName, humanBytes(weights), p, layers))
		} else {
			f.fit = FitUncertain
			if layers <= 0 {
				f.notes = append(f.notes, "GGUF metadata does not report a layer count; a proportional GPU layer split cannot be proposed")
			} else {
				f.notes = append(f.notes, "VRAM is too small to propose a useful whole-layer offload fraction; the engine would run CPU-only — consider the cpu variant for honest placement")
			}
		}
	case ramHoldsWeights && explicitLayers:
		f.fit = FitUncertain
		f.notes = append(f.notes, fmt.Sprintf("explicit gpu_layers=%d is kept (explicit runtime constraints are respected); its VRAM fit is unverified", *req.Options.GPULayers))
	default:
		f.fit = FitImpossible
		if mem.TotalBytes > 0 {
			return *f, rej("model weights %s exceed both the GPU VRAM budget (%s on %q) and host memory %s", humanBytes(weights), humanBytes(budget), bestName, humanBytes(mem.TotalBytes))
		}
		return *f, rej("model weights %s exceed the GPU VRAM budget (%s on %q) and host memory is unknown", humanBytes(weights), humanBytes(budget), bestName)
	}
	return *f, nil
}

// vulkanFit classifies a Vulkan candidate. vulkaninfo --summary does not
// reliably report free VRAM (ARCHITECTURE.md §8), so the fit is
// FitUncertain with an explicit advisory note; only demonstrable
// impossibility (weights exceed verified host RAM and no VRAM is known)
// rejects — never falsely hard-block.
func (f *feasible) vulkanFit(req Request, weights uint64) (feasible, *Rejection) {
	mem := req.Host.Memory
	if mem.Confidence == hwdetect.ConfidenceVerified && mem.TotalBytes > 0 && weights > mem.TotalBytes {
		f.fit = FitImpossible
		return *f, &Rejection{
			Name: f.artifact.Name, Variant: f.artifact.Variant, Digest: f.artifact.SHA256,
			Stage:  StageFeasibility,
			Reason: fmt.Sprintf("model weights %s exceed host memory %s and no Vulkan device VRAM is reported", humanBytes(weights), humanBytes(mem.TotalBytes)),
		}
	}
	f.fit = FitUncertain
	f.notes = append(f.notes, "vulkaninfo --summary does not reliably report free VRAM; the device-memory fit is advisory only (ARCHITECTURE.md §8) — actual allocation failures are surfaced promptly by the supervisor")
	return *f, nil
}

// syclFit classifies an Intel SYCL candidate. sycl-ls does not report device
// VRAM (unlike nvidia-smi for CUDA), so the fit is FitUncertain with an
// explicit advisory note — mirroring vulkanFit; only demonstrable
// impossibility (weights exceed verified host RAM and no VRAM is known)
// rejects, never falsely hard-block.
func (f *feasible) syclFit(req Request, weights uint64) (feasible, *Rejection) {
	mem := req.Host.Memory
	if mem.Confidence == hwdetect.ConfidenceVerified && mem.TotalBytes > 0 && weights > mem.TotalBytes {
		f.fit = FitImpossible
		return *f, &Rejection{
			Name: f.artifact.Name, Variant: f.artifact.Variant, Digest: f.artifact.SHA256,
			Stage:  StageFeasibility,
			Reason: fmt.Sprintf("model weights %s exceed host memory %s and no SYCL device VRAM is reported", humanBytes(weights), humanBytes(mem.TotalBytes)),
		}
	}
	f.fit = FitUncertain
	f.notes = append(f.notes, "sycl-ls does not report device VRAM; the device-memory fit is advisory only (ARCHITECTURE.md §8) — actual allocation failures are surfaced promptly by the supervisor")
	return *f, nil
}

// rocmFit classifies an AMD ROCm candidate. The hwdetect ROCm probe does not
// report device VRAM, so the fit is FitUncertain with an explicit advisory
// note — mirroring vulkanFit; only demonstrable impossibility (weights
// exceed verified host RAM) rejects, never falsely hard-block.
func (f *feasible) rocmFit(req Request, weights uint64) (feasible, *Rejection) {
	mem := req.Host.Memory
	if mem.Confidence == hwdetect.ConfidenceVerified && mem.TotalBytes > 0 && weights > mem.TotalBytes {
		f.fit = FitImpossible
		return *f, &Rejection{
			Name: f.artifact.Name, Variant: f.artifact.Variant, Digest: f.artifact.SHA256,
			Stage:  StageFeasibility,
			Reason: fmt.Sprintf("model weights %s exceed host memory %s and no ROCm device VRAM is reported", humanBytes(weights), humanBytes(mem.TotalBytes)),
		}
	}
	f.fit = FitUncertain
	f.notes = append(f.notes, "the ROCm probe does not report device VRAM; the device-memory fit is advisory only (ARCHITECTURE.md §8) — actual allocation failures are surfaced promptly by the supervisor")
	return *f, nil
}

// metalFit classifies an Apple Metal candidate against Apple Silicon unified
// system memory. When the estimate fits available unified memory and
// GPULayers is unset, it defaults to full Metal offload (gpu_layers=-1).
func (f *feasible) metalFit(req Request, weights uint64) (feasible, *Rejection) {
	mem := req.Host.Memory
	verifiedRAM := mem.Confidence == hwdetect.ConfidenceVerified && mem.TotalBytes > 0
	rej := func(format string, args ...any) *Rejection {
		return &Rejection{
			Name: f.artifact.Name, Variant: f.artifact.Variant, Digest: f.artifact.SHA256,
			Stage:  StageFeasibility,
			Reason: fmt.Sprintf(format, args...),
		}
	}
	switch {
	case verifiedRAM && weights > mem.TotalBytes:
		f.fit = FitImpossible
		return *f, rej("model weights %s exceed unified host memory %s", humanBytes(weights), humanBytes(mem.TotalBytes))
	case estUncertain(f.est) || mem.AvailableBytes == 0:
		f.fit = FitUncertain
		if req.Options.GPULayers == nil {
			all := -1
			f.effective.GPULayers = &all
		}
		f.notes = append(f.notes, "unified memory fit uncertain: available memory or estimate dimensions are not fully known; the estimate is advisory (ARCHITECTURE.md §8)")
	case f.est.TotalBytes <= mem.AvailableBytes:
		f.fit = FitFull
		if req.Options.GPULayers == nil {
			all := -1
			f.effective.GPULayers = &all
			f.notes = append(f.notes, fmt.Sprintf("estimated %s fits in %s available unified memory; offloading all layers to Metal (gpu_layers=-1)", humanBytes(f.est.TotalBytes), humanBytes(mem.AvailableBytes)))
		} else {
			f.notes = append(f.notes, fmt.Sprintf("estimated %s fits in %s available unified memory with explicit gpu_layers=%d", humanBytes(f.est.TotalBytes), humanBytes(mem.AvailableBytes), *req.Options.GPULayers))
		}
	case verifiedRAM && f.est.TotalBytes > mem.TotalBytes:
		f.fit = FitImpossible
		return *f, rej("estimated memory %s (weights %s + KV cache + buffers) exceeds unified host memory %s", humanBytes(f.est.TotalBytes), humanBytes(weights), humanBytes(mem.TotalBytes))
	default:
		f.fit = FitUncertain
		if req.Options.GPULayers == nil {
			all := -1
			f.effective.GPULayers = &all
		}
		f.notes = append(f.notes, fmt.Sprintf("tight unified memory: estimated %s fits total host memory %s but exceeds the %s currently available snapshot; the estimate is advisory",
			humanBytes(f.est.TotalBytes), humanBytes(mem.TotalBytes), humanBytes(mem.AvailableBytes)))
	}
	return *f, nil
}

// estUncertain reports whether the advisory estimate carries uncertain
// certainty.
func estUncertain(est hwdetect.MemoryEstimate) bool {
	return est.Certainty == hwdetect.CertaintyUncertain
}

// totalMemberBytes sums the total model weight bytes across all members of
// the model set (weights, shards and the mmproj projector all occupy host
// or device memory at load time).
func totalMemberBytes(members []store.FileMember) uint64 {
	var total uint64
	for _, m := range members {
		if m.Size > 0 {
			total += uint64(m.Size)
		}
	}
	return total
}

// humanBytes renders a byte count for explain output: GiB at >= 1 GiB,
// MiB at >= 1 MiB, else bytes.
func humanBytes(b uint64) string {
	const (
		gib = 1024 * 1024 * 1024
		mib = 1024 * 1024
	)
	switch {
	case b >= gib:
		return fmt.Sprintf("%.1f GiB", float64(b)/float64(gib))
	case b >= mib:
		return fmt.Sprintf("%.1f MiB", float64(b)/float64(mib))
	default:
		return fmt.Sprintf("%d B", b)
	}
}
