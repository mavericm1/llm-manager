package resolver

import (
	"fmt"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Resolve runs the full three-stage selection over req and returns the
// deterministic Decision. It is pure: no I/O, no clock, no map-iteration
// dependence. A Decision is returned EVEN on error so callers can still
// print `--explain` diagnostics when nothing fits; the error is a
// *NoFitError wrapping ErrNoCompatibleEngine (or a plain validation error
// for a malformed Request).
func Resolve(req Request) (Decision, error) {
	// Normalize and validate the request.
	channel := req.Channel
	if channel == "" {
		channel = store.ChannelStable
	}
	switch channel {
	case store.ChannelStable, store.ChannelExperimental:
	default:
		return Decision{}, fmt.Errorf("resolver: unknown channel %q", channel)
	}
	req.Backend = NormalizeBackend(req.Backend)
	switch req.Backend {
	case "", "cpu", "cuda", "vulkan", "sycl", "rocm", "metal":
	default:
		return Decision{}, fmt.Errorf("resolver: unknown backend filter %q (want \"\", \"cpu\", \"cuda\", \"vulkan\", \"sycl\", \"rocm\" or \"metal\")", req.Backend)
	}
	if !validOptimizeGoal(req.OptimizeGoal) {
		return Decision{}, fmt.Errorf("resolver: unknown optimize goal %q (want \"\", \"balanced\", \"throughput\", \"latency\" or \"memory\")", req.OptimizeGoal)
	}

	dec := Decision{HardwareEvidence: hardwareEvidence(req.Host)}

	// Stage 1: compatibility & policy filtering.
	pool := buildPool(req)
	survivors, rejections := filterCompatible(req, pool)

	// Stage 2: resource feasibility.
	feasibleList, feasRejections := evaluateFeasibility(req, survivors)
	rejections = append(rejections, feasRejections...)
	sortRejections(rejections)
	dec.Rejections = rejections

	if len(feasibleList) == 0 {
		dec.Remedies = remediesFor(req, rejections)
		err := &NoFitError{Rejections: rejections, Remedies: dec.Remedies}
		return dec, err
	}

	if req.PreferInstalled {
		// Keep the full pool for diagnostics when nothing local can run.
		var installed []feasible
		for _, f := range feasibleList {
			if f.install != nil {
				installed = append(installed, f)
			}
		}
		if len(installed) > 0 {
			feasibleList = installed
		}
	}

	// Stage 3: deterministic preference ranking with the exact 3-tier
	// precedence of ARCHITECTURE.md §8 step 3: matching LOCAL benchmark
	// evidence (tier 1, 2D) always ranks first; when no candidate
	// carries local evidence, matching trusted COMMUNITY benchmark
	// evidence (tier 2, 3H) ranks eligible candidates; otherwise the v1
	// static preference heuristic (tier 3) applies unchanged. Local
	// measurements outrank comparable trusted community results
	// (ARCHITECTURE.md §11 Phase 3 exit criterion), and no evidence tier
	// ever bypasses stage-1/stage-2 invariants, pins or revocations.
	req.LocalBenchmarks = comparableLocalBenchmarks(feasibleList, req)
	sorted, measuredRanked := rankByLocalBenchmark(feasibleList, req)
	if !measuredRanked {
		if communityOrdered, communityRanked := rankByCommunityBenchmark(feasibleList, req); communityRanked {
			sorted = communityOrdered
		} else {
			sorted = rankBest(feasibleList, req)
		}
	}
	best := sorted[0]

	sel := SelectedCandidate{
		Artifact:          best.artifact,
		Installed:         best.install,
		NeedsInstall:      best.install == nil,
		Fit:               best.fit,
		MemoryEstimate:    best.est,
		EffectiveOptions:  best.effective,
		ProposedGPULayers: best.proposed,
		Notes:             joinNotes(best.notes, best.uncertainties),
	}
	if best.install != nil {
		sel.Notes = append(sel.Notes, fmt.Sprintf("engine is already installed locally at %s", best.install.InstallDir))
	} else {
		sel.Notes = append(sel.Notes, "engine must be downloaded, verified and installed before first run")
	}
	dec.Selected = &sel
	if reason, ok := benchmarkRankReason(best, req); ok {
		dec.RankReason = reason
	} else {
		dec.RankReason = rankReason(sorted, req)
	}
	dec.Uncertainties = dedupeStrings(best.uncertainties)
	return dec, nil
}

// remediesFor derives concrete, deduplicated next steps from the request
// and the rejection summary (ARCHITECTURE.md §8: "return concrete
// constraints and remedies rather than an opaque spawn error").
func remediesFor(req Request, rejs []Rejection) []string {
	var out []string
	add := func(s string) {
		if !containsString(out, s) {
			out = append(out, s)
		}
	}
	if len(req.Candidates) == 0 && len(req.Inventory.Installs) == 0 {
		add("no engine candidates are available: refresh the registry index or install an engine first")
		// Actionable prebuilt-first hint (ARCHITECTURE.md §1/§4
		// prebuilt-first policy): a zero-engine host must learn the exact
		// next commands instead of a bare "no compatible engine".
		add("prebuilt-first: run 'llmmgr engine install-prebuilt <recipe.toml>' or 'llmmgr engine update' or pass --engine-bin <path>")
	}
	for _, r := range rejs {
		reason := r.Reason
		switch {
		case strings.Contains(reason, "revoked"):
			add("wait for a new registry snapshot that replaces the revoked digests")
		case strings.Contains(reason, "registry index expired"):
			add("refresh the registry index (accept a fresh signed snapshot) to authorize new installations")
		case strings.Contains(reason, "exceed host memory") || strings.Contains(reason, "exceeds host memory"):
			add("select a smaller model or quantization, or run on a host with more memory")
		case strings.Contains(reason, "exceed both the GPU VRAM budget"):
			add("select a smaller model or quantization, or run on a host with more GPU VRAM or system memory")
		case strings.Contains(reason, "CUDA capability unverified") || strings.Contains(reason, "no verified NVIDIA GPU"):
			add("verify the NVIDIA driver and nvidia-smi (GPU passthrough, driver install), or select a CPU or Vulkan engine")
		case strings.Contains(reason, "NVIDIA driver"):
			add("update the NVIDIA driver to meet the engine's minimum, or select an engine with a lower driver requirement")
		case strings.Contains(reason, "no GPU matches sm_targets"):
			add("select an engine package with broader SM/PTX coverage for this GPU, or update the driver")
		case strings.Contains(reason, "Vulkan capability unverified") || strings.Contains(reason, "no verified Vulkan device"):
			add("verify the Vulkan loader and devices (vulkaninfo), or select a CPU engine")
		case strings.Contains(reason, "Vulkan loader"):
			add("install the Vulkan loader, or select an engine variant with volk-style loader discovery")
		case strings.Contains(reason, "Metal capability unverified") || strings.Contains(reason, "no verified Apple Metal GPU"):
			add("verify Apple Silicon Metal GPU availability (system_profiler SPDisplaysDataType), or select a CPU engine")
		case strings.Contains(reason, "glibc"):
			add("use a fully-static engine variant, or update the host glibc")
		case strings.Contains(reason, "CPU features unverified") || strings.Contains(reason, "CPU missing required features"):
			add("select the cpu-generic variant, which assumes no optional ISA extensions")
		case strings.Contains(reason, "model format"):
			add("select an engine that supports the model format")
		case strings.Contains(reason, "model architecture"):
			add("select an engine that has tested the model architecture, or a different model")
		case strings.Contains(reason, "embeddings requested"):
			add("select an engine with embeddings support, or drop the embeddings requirement")
		case strings.Contains(reason, "variant is pinned"):
			add("remove the variant pin (engine pin) or run the pinned digest explicitly")
		case strings.Contains(reason, "engine family filter") || strings.Contains(reason, "variant filter") || strings.Contains(reason, "backend filter"):
			add("relax the explicit --engine/--variant/--backend selection: a user override never falls back silently")
		case strings.Contains(reason, "explicit CPU-only request"):
			add("drop the explicit gpu_layers=0 CPU-only request, or select a CPU engine")
		case strings.Contains(reason, "GPU offload explicitly requested"):
			add("select a GPU engine, or drop the explicit GPU offload request")
		}
	}
	if len(out) == 0 {
		add("inspect the rejected candidates above; relax explicit --engine/--variant/--backend/--gpu-layers constraints or wait for a new registry snapshot")
	}
	return out
}

// hardwareEvidence renders the deterministic host-snapshot evidence lines
// the decision is made from (ARCHITECTURE.md §8 `--explain`).
func hardwareEvidence(host hwdetect.Snapshot) []string {
	var ev []string

	// CPU.
	features := make([]string, 0, len(host.CPU.Features))
	for f := range host.CPU.Features {
		features = append(features, f)
	}
	sort.Strings(features)
	cpuModel := host.CPU.ModelName
	if cpuModel == "" {
		cpuModel = "(unknown model)"
	}
	ev = append(ev, fmt.Sprintf("cpu: %s, %d logical / %d physical cores, confidence %s, features: %s",
		cpuModel, host.CPU.LogicalCores, host.CPU.PhysicalCores, host.CPU.Confidence, orList(features)))

	// Memory.
	if host.Memory.Confidence == hwdetect.ConfidenceVerified {
		ev = append(ev, fmt.Sprintf("memory: total %s, available %s, free %s (verified)",
			humanBytes(host.Memory.TotalBytes), humanBytes(host.Memory.AvailableBytes), humanBytes(host.Memory.FreeBytes)))
	} else {
		ev = append(ev, fmt.Sprintf("memory: unverified (confidence %s) — total %s, available %s reported but not trusted",
			host.Memory.Confidence, humanBytes(host.Memory.TotalBytes), humanBytes(host.Memory.AvailableBytes)))
	}

	// Glibc.
	if host.Glibc.Version != "" {
		ev = append(ev, fmt.Sprintf("glibc: %s (confidence %s)", host.Glibc.Version, host.Glibc.Confidence))
	} else {
		ev = append(ev, fmt.Sprintf("glibc: unknown (confidence %s)", host.Glibc.Confidence))
	}

	// CUDA.
	switch {
	case host.CUDA.Confidence != hwdetect.ConfidenceVerified:
		ev = append(ev, fmt.Sprintf("cuda: unverified (confidence %s; nvidia-smi missing, failed or timed out) — GPU constraints cannot be confirmed", host.CUDA.Confidence))
	case !host.CUDA.Available || len(host.CUDA.GPUs) == 0:
		ev = append(ev, "cuda: verified, no NVIDIA GPU available")
	default:
		gpus := make([]string, 0, len(host.CUDA.GPUs))
		for _, g := range host.CUDA.GPUs {
			free := "free VRAM not reported"
			if g.FreeVRAMKnown {
				free = fmt.Sprintf("%s free", humanBytes(g.FreeVRAMBytes))
			}
			gpus = append(gpus, fmt.Sprintf("[%d] %q SM %s, %s total VRAM, %s",
				g.Index, g.Name, orUnknownSM(g.SM), humanBytes(g.TotalVRAMBytes), free))
		}
		ev = append(ev, fmt.Sprintf("cuda: verified, driver %s, %d GPU(s): %s",
			orUnknownSM(host.CUDA.DriverVersion), len(host.CUDA.GPUs), strings.Join(gpus, "; ")))
	}

	// Vulkan.
	switch {
	case host.Vulkan.Confidence != hwdetect.ConfidenceVerified:
		ev = append(ev, fmt.Sprintf("vulkan: unverified (confidence %s; vulkaninfo missing, failed or timed out)", host.Vulkan.Confidence))
	case !host.Vulkan.Available || len(host.Vulkan.Devices) == 0:
		ev = append(ev, fmt.Sprintf("vulkan: verified, no Vulkan device available (loader present: %t)", host.Vulkan.LoaderPresent))
	default:
		devices := make([]string, 0, len(host.Vulkan.Devices))
		for _, d := range host.Vulkan.Devices {
			devices = append(devices, fmt.Sprintf("%q (%s, API %s)", d.Name, d.DeviceType, d.APIVersion))
		}
		ev = append(ev, fmt.Sprintf("vulkan: verified, %d device(s): %s (loader present: %t)",
			len(host.Vulkan.Devices), strings.Join(devices, "; "), host.Vulkan.LoaderPresent))
	}

	// SYCL (Intel Arc / Level Zero).
	switch {
	case host.SYCL.Confidence != hwdetect.ConfidenceVerified:
		ev = append(ev, fmt.Sprintf("sycl: unverified (confidence %s; sycl-ls missing, failed or timed out)", host.SYCL.Confidence))
	case !host.SYCL.Available || len(host.SYCL.Devices) == 0:
		ev = append(ev, fmt.Sprintf("sycl: verified, no SYCL (Level Zero) GPU available (loader present: %t)", host.SYCL.LoaderPresent))
	default:
		devices := make([]string, 0, len(host.SYCL.Devices))
		for _, d := range host.SYCL.Devices {
			if d.DriverVersion != "" {
				devices = append(devices, fmt.Sprintf("%q (driver %s)", d.Name, d.DriverVersion))
			} else {
				devices = append(devices, fmt.Sprintf("%q", d.Name))
			}
		}
		ev = append(ev, fmt.Sprintf("sycl: verified, %d device(s): %s (loader present: %t)",
			len(host.SYCL.Devices), strings.Join(devices, "; "), host.SYCL.LoaderPresent))
	}

	// ROCm (AMD HIP).
	switch {
	case host.ROCM.Confidence != hwdetect.ConfidenceVerified:
		ev = append(ev, fmt.Sprintf("rocm: unverified (confidence %s; rocminfo missing, failed or timed out)", host.ROCM.Confidence))
	case !host.ROCM.Available || len(host.ROCM.GPUs) == 0:
		ev = append(ev, fmt.Sprintf("rocm: verified, no ROCm GPU available (kfd: %t, HIP runtime: %t)", host.ROCM.KernelInterfacePresent, host.ROCM.RuntimePresent))
	default:
		gpus := make([]string, 0, len(host.ROCM.GPUs))
		for _, g := range host.ROCM.GPUs {
			if g.MarketingName != "" {
				gpus = append(gpus, fmt.Sprintf("%q (%s)", g.Name, g.MarketingName))
			} else {
				gpus = append(gpus, fmt.Sprintf("%q", g.Name))
			}
		}
		ev = append(ev, fmt.Sprintf("rocm: verified, %d GPU(s): %s (kfd: %t, HIP runtime: %t)",
			len(host.ROCM.GPUs), strings.Join(gpus, "; "), host.ROCM.KernelInterfacePresent, host.ROCM.RuntimePresent))
	}

	// Metal (reported on Darwin or whenever verified Metal hardware is present).
	if host.OS == hwdetect.OSDarwin || host.Metal.Available {
		switch {
		case host.Metal.Confidence != hwdetect.ConfidenceVerified:
			ev = append(ev, fmt.Sprintf("metal: unverified (confidence %s; system_profiler missing, failed or timed out)", host.Metal.Confidence))
		case !host.Metal.Available:
			ev = append(ev, "metal: verified, no Apple Metal GPU available")
		default:
			ev = append(ev, fmt.Sprintf("metal: verified, %q (%d GPU cores, family %s, unified memory: %t)",
				host.Metal.DeviceName, host.Metal.GPUCores, orUnknownSM(host.Metal.Family), host.Metal.UnifiedMemory))
		}
	}

	return ev
}

// orUnknownSM renders an optional version/SM string for evidence lines.
func orUnknownSM(s string) string {
	if s == "" {
		return "(unknown)"
	}
	return s
}

// FormatExplain renders the structured `--explain` report of a Decision
// (ARCHITECTURE.md §8: hardware evidence, candidate rejections,
// uncertainties, selected digest, effective profile and ranking reason).
// The output is deterministic for the same Decision.
func FormatExplain(d Decision) string {
	var b strings.Builder
	b.WriteString("llm-manager engine selection report\n")
	b.WriteString("===================================\n")

	b.WriteString("\nhardware evidence:\n")
	if len(d.HardwareEvidence) == 0 {
		b.WriteString("  (none)\n")
	}
	for _, e := range d.HardwareEvidence {
		fmt.Fprintf(&b, "  - %s\n", e)
	}

	b.WriteString("\nselected engine:\n")
	if d.Selected == nil {
		b.WriteString("  none — no candidate is both compatible and feasible\n")
	} else {
		s := d.Selected
		state := "needs install (registry artifact)"
		if s.Installed != nil {
			state = fmt.Sprintf("installed locally (%s)", s.Installed.InstallDir)
		}
		fmt.Fprintf(&b, "  name:            %s\n", s.Artifact.Name)
		fmt.Fprintf(&b, "  variant:         %s\n", s.Artifact.Variant)
		fmt.Fprintf(&b, "  backend:         %s\n", s.Artifact.Backend)
		fmt.Fprintf(&b, "  linkage:         %s\n", s.Artifact.Linkage)
		fmt.Fprintf(&b, "  digest:          %s\n", s.Artifact.SHA256)
		fmt.Fprintf(&b, "  executable sha:  %s\n", s.Artifact.ExecutableSHA256)
		fmt.Fprintf(&b, "  state:           %s\n", state)
		fmt.Fprintf(&b, "  fit:             %s\n", s.Fit)
		fmt.Fprintf(&b, "  memory estimate: total %s, certainty %s\n", humanBytes(s.MemoryEstimate.TotalBytes), s.MemoryEstimate.Certainty)
		if s.ProposedGPULayers != nil {
			fmt.Fprintf(&b, "  proposed gpu layers: %d\n", *s.ProposedGPULayers)
		}
		if len(s.Notes) > 0 {
			b.WriteString("  notes:\n")
			for _, n := range s.Notes {
				fmt.Fprintf(&b, "    - %s\n", n)
			}
		}
	}

	b.WriteString("\neffective profile:\n")
	if d.Selected == nil {
		b.WriteString("  (none — no engine selected)\n")
	} else {
		writeOptions(&b, d.Selected.EffectiveOptions)
	}

	b.WriteString("\nranking reason:\n")
	if d.RankReason == "" {
		b.WriteString("  (none — no engine selected)\n")
	} else {
		fmt.Fprintf(&b, "  %s\n", d.RankReason)
	}

	b.WriteString("\nuncertainties:\n")
	if len(d.Uncertainties) == 0 {
		b.WriteString("  (none)\n")
	}
	for _, u := range d.Uncertainties {
		fmt.Fprintf(&b, "  - %s\n", u)
	}

	b.WriteString("\nrejected candidates:\n")
	if len(d.Rejections) == 0 {
		b.WriteString("  (none)\n")
	}
	for _, r := range d.Rejections {
		fmt.Fprintf(&b, "  [%s] %s/%s@%s: %s\n", r.Stage, r.Name, r.Variant, shortDigest(r.Digest), r.Reason)
	}

	if len(d.Remedies) > 0 {
		b.WriteString("\nremedies:\n")
		for _, m := range d.Remedies {
			fmt.Fprintf(&b, "  - %s\n", m)
		}
	}

	return b.String()
}

// writeOptions renders the normalized runtime profile deterministically.
func writeOptions(b *strings.Builder, o adapters.RuntimeOptions) {
	fmt.Fprintf(b, "  context_size:    %d\n", o.ContextSize)
	fmt.Fprintf(b, "  threads:         %d\n", o.Threads)
	switch {
	case o.GPULayers == nil:
		b.WriteString("  gpu_layers:      unset (engine default)\n")
	case *o.GPULayers == -1:
		b.WriteString("  gpu_layers:      -1 (all layers)\n")
	case *o.GPULayers == 0:
		b.WriteString("  gpu_layers:      0 (CPU only)\n")
	default:
		fmt.Fprintf(b, "  gpu_layers:      %d\n", *o.GPULayers)
	}
	fmt.Fprintf(b, "  parallel_slots:  %d\n", o.ParallelSlots)
	fmt.Fprintf(b, "  batch_size:      %d\n", o.BatchSize)
	switch {
	case o.FlashAttention == nil:
		b.WriteString("  flash_attention: unset (engine default)\n")
	case !*o.FlashAttention:
		b.WriteString("  flash_attention: off\n")
	default:
		b.WriteString("  flash_attention: on\n")
	}
	fmt.Fprintf(b, "  kv_cache_type_k: %s\n", orDefault(o.KVCacheTypeK))
	fmt.Fprintf(b, "  kv_cache_type_v: %s\n", orDefault(o.KVCacheTypeV))
	fmt.Fprintf(b, "  embeddings:      %t\n", o.Embeddings)
	fmt.Fprintf(b, "  vision:          %t\n", o.Vision)
	if len(o.ExtraArgs) == 0 {
		b.WriteString("  extra_args:      (none)\n")
	} else {
		fmt.Fprintf(b, "  extra_args:      %s\n", strings.Join(o.ExtraArgs, " "))
	}
}

// orDefault renders an empty option string for the explain output.
func orDefault(s string) string {
	if s == "" {
		return "(engine default)"
	}
	return s
}

// NormalizeBackend accepts HIP as a user-facing alias for the ROCm stack.
func NormalizeBackend(backend string) string {
	if backend == "hip" {
		return "rocm"
	}
	return backend
}
