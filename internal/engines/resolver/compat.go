package resolver

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/release"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// candidate is one entry of the selection pool: a trusted registry artifact
// plus its local install record when already installed locally.
type candidate struct {
	artifact store.RegistryArtifact
	// retainedVariant is the versioned registry alias of an installed variant.
	retainedVariant string
	// install is the local install record keyed by artifact digest; nil
	// when the engine is not installed.
	install *store.EngineInstall
	// Only legacy installs without saved compatibility metadata rely on
	// install-time checks. Recheck other offline installs against the host.
	synthetic bool
}

// survivor is a candidate that passed stage 1.
type survivor struct {
	candidate
	notes         []string
	uncertainties []string
}

// buildPool assembles the deterministic selection pool: the request's
// trusted candidates in input order, followed by locally installed engines
// whose digests are no longer listed in the snapshot (sorted by digest for
// determinism).
func buildPool(req Request) []candidate {
	pool := make([]candidate, 0, len(req.Candidates)+len(req.Inventory.Installs))
	listed := make(map[string]bool, len(req.Candidates))
	for _, a := range req.Candidates {
		listed[a.SHA256] = true
		c := candidate{artifact: a}
		if in, ok := req.Inventory.Installs[a.SHA256]; ok {
			install := in
			c.install = &install
			if release.Retained(a, in) {
				// Pins and active pointers belong to the installed name. Use
				// that key for policy and ranking, retaining the signed host
				// constraints and accepting the registry name as a selector.
				c.retainedVariant = a.Variant
				c.artifact.Variant = in.Variant
			}
		}
		pool = append(pool, c)
	}
	var extraDigests []string
	for d := range req.Inventory.Installs {
		if !listed[d] {
			extraDigests = append(extraDigests, d)
		}
	}
	sort.Strings(extraDigests)
	for _, d := range extraDigests {
		in := req.Inventory.Installs[d]
		install := in
		pool = append(pool, candidate{
			artifact:  synthesizedArtifact(in, req.Revoked),
			install:   &install,
			synthetic: in.Compatibility == nil,
		})
	}
	return pool
}

// synthesizedArtifact projects an unlisted install onto a registry artifact.
// Keep unknown features absent unless the exact installed build is reviewed.
func synthesizedArtifact(in store.EngineInstall, revoked map[string]bool) store.RegistryArtifact {
	a := store.RegistryArtifact{
		Name:             in.Name,
		Variant:          in.Variant,
		UpstreamVersion:  in.UpstreamVersion,
		Commit:           in.Commit,
		RecipeRevision:   in.RecipeRevision,
		Adapter:          in.Adapter,
		AdapterVersion:   in.AdapterVersion,
		Executable:       in.Executable,
		ExecutablePath:   in.Executable,
		Backend:          in.Backend,
		Linkage:          in.Linkage,
		SHA256:           in.Digest,
		ExecutableSHA256: in.ExecutableSHA256,
	}
	if c := in.Compatibility; c != nil {
		a.OS, a.Arch, a.CPUFeatures, a.GlibcMin, a.Formats, a.CUDA, a.Vulkan = c.OS, c.Arch, c.CPUFeatures, c.GlibcMin, c.Formats, c.CUDA, c.Vulkan
		a.SYCL, a.ROCM = c.SYCL, c.ROCM
	}
	if release.OfflineEmbeddings(in, revoked) {
		a.Features = []string{"embeddings"}
	}
	return a
}

// filterCompatible runs stage 1 over the pool. Every failure produces one
// structured Rejection (the first failing check per candidate); candidates
// are never silently dropped.
func filterCompatible(req Request, pool []candidate) ([]survivor, []Rejection) {
	var survivors []survivor
	var rejections []Rejection
	for _, c := range pool {
		s, rejs := checkCandidate(req, c)
		if len(rejs) > 0 {
			rejections = append(rejections, rejs...)
			continue
		}
		survivors = append(survivors, s)
	}
	return survivors, rejections
}

// rejection builds one structured rejection for an artifact.
func rejection(a store.RegistryArtifact, stage Stage, reason string) Rejection {
	return Rejection{
		Name:    a.Name,
		Variant: a.Variant,
		Digest:  a.SHA256,
		Stage:   stage,
		Reason:  reason,
	}
}

// checkCandidate applies every stage-1 check to one candidate. It returns
// the survivor plus notes/uncertainties, or exactly one rejection.
func checkCandidate(req Request, c candidate) (survivor, []Rejection) {
	s := survivor{candidate: c}
	a := c.artifact
	fail := func(stage Stage, format string, args ...any) (survivor, []Rejection) {
		return survivor{}, []Rejection{rejection(a, stage, fmt.Sprintf(format, args...))}
	}

	// Trust policy: revocation applies EVEN to pinned and installed
	// digests (ARCHITECTURE.md §6 step 3, registry-schema.md §8 step 7).
	if a.Revoked(req.Revoked) || (c.install != nil && release.InstallRevoked(*c.install, req.Revoked)) {
		return fail(StagePolicy, "digest is revoked; revocations reject pinned and installed engines too")
	}
	if reason := req.InstallInputFailures[a.SHA256]; c.install != nil && reason != "" {
		return fail(StagePolicy, "%s", reason)
	}

	// Explicit user filters (ARCHITECTURE.md §2: an explicit engine
	// restricts selection to that family; a user override never silently
	// falls back to a different engine).
	if req.EngineFamily != "" && req.EngineFamily != EngineFamilyAuto && a.Name != req.EngineFamily {
		return fail(StagePolicy, "engine family filter %q does not match candidate %q", req.EngineFamily, a.Name)
	}
	if req.Variant != "" && a.Variant != req.Variant && c.retainedVariant != req.Variant {
		return fail(StagePolicy, "variant filter %q does not match candidate %q", req.Variant, a.Variant)
	}
	if req.Backend != "" && a.Backend != req.Backend {
		return fail(StagePolicy, "backend filter %q does not match candidate backend %q", req.Backend, a.Backend)
	}

	// Pin policy (ARCHITECTURE.md §6 & §8): a pinned variant only accepts
	// the pinned digest.
	for _, variant := range []string{a.Variant, c.retainedVariant} {
		if variant == "" {
			continue
		}
		if pin := req.Inventory.Pointers[a.Name+"/"+variant].PinnedDigest; pin != "" && pin != a.SHA256 {
			return fail(StagePolicy, "variant is pinned to %s", pin)
		}
	}

	// Expired index (ARCHITECTURE.md §6 step 3): an expired index cannot
	// authorize new installations; previously verified local installs keep
	// running offline subject to known revocations.
	if !req.AuthorizesNewInstalls && c.install == nil {
		return fail(StagePolicy, "registry index expired; only previously verified local installs can run offline")
	}

	if c.synthetic {
		s.notes = append(s.notes, fmt.Sprintf("engine %s/%s is selected from the local install inventory; registry metadata is unavailable (snapshot moved on) and compatibility is inherited from install-time verification, subject to known revocations", a.Name, a.Variant))
	}

	// OS & arch.
	if !c.synthetic {
		if a.OS != req.Host.OS || a.Arch != req.Host.Arch {
			return fail(StageCompatibility, "candidate targets %s/%s but the host is %s/%s", a.OS, a.Arch, req.Host.OS, req.Host.Arch)
		}
	}

	format, arch := req.Model.Format, req.Model.Metadata.Architecture
	failModel := func(reason string) (survivor, []Rejection) {
		r := rejection(a, StageCompatibility, reason)
		r.ModelMismatch = true
		return survivor{}, []Rejection{r}
	}
	// Previous experimental builds recorded private pack formats. Keep the
	// inventory readable, but never route them to a metadata-free install.
	if format == "strata" || format == "basalt" {
		return failModel("Engine-specific model packs are unsupported. Choose a GGUF or safetensors model.")
	}
	if a.Linkage == store.LinkageManagedPython {
		if a.Name != "vllm" || a.Adapter != "vllm" || c.synthetic || (c.install != nil && c.install.Origin != store.OriginPrebuiltUpstream && c.install.Origin != store.OriginRegistry) {
			return fail(StageCompatibility, "no managed Python adapter for %s in this build. Choose a compatible engine from llmmgr engine recipes", a.Name)
		}
		if a.Backend != "cpu" && req.Options.GPULayers != nil && *req.Options.GPULayers != -1 {
			return fail(StageCompatibility, "vllm requires full GPU residency")
		}
		if req.EngineFamily != "vllm" {
			return fail(StagePolicy, "vllm requires explicit engine selection")
		}
	}
	if !c.synthetic {
		caps := adapters.Capabilities{Formats: a.Formats, Architectures: a.SupportedArchitectures}
		if err := caps.CheckModel(a.Name, format, arch); err != nil {
			return failModel(err.Error())
		}
		if arch != "" && a.SupportedArchitectures == nil {
			s.uncertainties = append(s.uncertainties, fmt.Sprintf("%s/%s reports no tested model architectures; compatibility with architecture %q is unverified", a.Name, a.Variant, arch))
		}
	}

	// Required features: embeddings is a hard requirement when requested.
	if req.Options.Embeddings && !containsString(a.Features, "embeddings") {
		return fail(StageCompatibility, "embeddings requested but engine features [%s] do not include \"embeddings\"", orList(a.Features))
	}
	// Vision rule (documented): a vision workload (Options.Vision or an
	// mmproj member) requires the engine to be vision-compatible. When the
	// artifact advertises the "vision" feature it is confirmed; when it
	// does not advertise it, the registry does not forbid vision-capable
	// builds without the feature slug, so the gap is recorded as an
	// explicit uncertainty instead of a silent assumption (ARCHITECTURE.md
	// §6: "Distinguish absent requirements from unknown compatibility").
	if req.Options.Vision || modelHasMMProj(req.Model) {
		if containsString(a.Features, "vision") {
			s.notes = append(s.notes, "vision workload requested; engine advertises the \"vision\" feature")
		} else {
			s.uncertainties = append(s.uncertainties, "vision workload requested but the engine does not advertise the \"vision\" feature; vision support is unverified")
		}
	}

	// CPU ISA features: never assume compatibility when a mandatory ISA
	// constraint is unverified (ARCHITECTURE.md §8).
	if len(a.CPUFeatures) > 0 && !c.synthetic {
		if req.Host.CPU.Confidence == hwdetect.ConfidenceUnknown {
			return fail(StageCompatibility, "CPU features unverified")
		}
		if missing, ok := req.Host.CPU.HasFeatures(a.CPUFeatures); !ok {
			return fail(StageCompatibility, "CPU missing required features: %s", strings.Join(missing, ", "))
		}
	}

	// glibc for driver-dependent AND prebuilt-upstream linkage (ARCHITECTURE
	// .md §5; owner-approved Option 1 amendment): both run against the host
	// glibc runtime, so the host glibc version must be verified and meet the
	// recorded minimum.
	if (a.Linkage == adapters.LinkageDriverDependent || a.Linkage == store.LinkagePrebuiltUpstream || a.Linkage == store.LinkageManagedPython) && a.GlibcMin != "" && !c.synthetic {
		if req.Host.Glibc.Confidence == hwdetect.ConfidenceUnknown {
			return fail(StageCompatibility, "host glibc version unverified")
		}
		cmp, err := hwdetect.CompareVersion(req.Host.Glibc.Version, a.GlibcMin)
		if err != nil {
			return fail(StageCompatibility, "host glibc version %q could not be compared with required %q: %v", req.Host.Glibc.Version, a.GlibcMin, err)
		}
		if cmp < 0 {
			return fail(StageCompatibility, "host glibc %s is older than the required %s", req.Host.Glibc.Version, a.GlibcMin)
		}
	}

	// Backend constraints (option semantics apply to every candidate).
	cpuOnly := req.Options.GPULayers != nil && *req.Options.GPULayers == 0
	gpuForced := req.Options.GPULayers != nil && *req.Options.GPULayers != 0
	switch a.Backend {
	case "cpu":
		if gpuForced {
			return fail(StageCompatibility, "GPU offload explicitly requested (gpu_layers=%d); the CPU backend cannot offload", *req.Options.GPULayers)
		}
	case "cuda":
		if cpuOnly {
			return fail(StageCompatibility, "explicit CPU-only request (gpu_layers=0); GPU backends are excluded")
		}
		if !c.synthetic {
			if note, ok := checkCUDABackend(a, req.Host); !ok {
				return fail(StageCompatibility, "%s", note)
			} else if note != "" {
				s.notes = append(s.notes, note)
			}
		} else {
			s.uncertainties = append(s.uncertainties, "host CUDA state was not re-verified for the installed engine; GPU availability is inherited from install-time verification")
		}
	case "vulkan":
		if cpuOnly {
			return fail(StageCompatibility, "explicit CPU-only request (gpu_layers=0); GPU backends are excluded")
		}
		if !c.synthetic {
			if note, ok := checkVulkanBackend(a, req.Host); !ok {
				return fail(StageCompatibility, "%s", note)
			} else if note != "" {
				s.notes = append(s.notes, note)
			}
		} else {
			s.uncertainties = append(s.uncertainties, "host Vulkan state was not re-verified for the installed engine; device availability is inherited from install-time verification")
		}
	case "sycl":
		if cpuOnly {
			return fail(StageCompatibility, "explicit CPU-only request (gpu_layers=0); GPU backends are excluded")
		}
		if !c.synthetic {
			if note, ok := checkSYCLBackend(a, req.Host); !ok {
				return fail(StageCompatibility, "%s", note)
			} else if note != "" {
				s.notes = append(s.notes, note)
			}
		} else {
			s.uncertainties = append(s.uncertainties, "host SYCL state was not re-verified for the installed engine; device availability is inherited from install-time verification")
		}
	case "rocm":
		if cpuOnly {
			return fail(StageCompatibility, "explicit CPU-only request (gpu_layers=0); GPU backends are excluded")
		}
		if !c.synthetic {
			if note, ok := checkROCmBackend(a, req.Host); !ok {
				return fail(StageCompatibility, "%s", note)
			} else if note != "" {
				s.notes = append(s.notes, note)
			}
		} else {
			s.uncertainties = append(s.uncertainties, "host ROCm state was not re-verified for the installed engine; device availability is inherited from install-time verification")
		}
	case "metal":
		if cpuOnly {
			return fail(StageCompatibility, "explicit CPU-only request (gpu_layers=0); GPU backends are excluded")
		}
		if !c.synthetic {
			if note, ok := checkMetalBackend(req.Host); !ok {
				return fail(StageCompatibility, "%s", note)
			} else if note != "" {
				s.notes = append(s.notes, note)
			}
		} else {
			s.uncertainties = append(s.uncertainties, "host Metal state was not re-verified for the installed engine; GPU availability is inherited from install-time verification")
		}
	default:
		return fail(StageCompatibility, "unknown backend %q", a.Backend)
	}

	if err := req.Host.CheckGPURuntime(a.Name, a.Backend, a.CUDA, a.SYCL, a.ROCM); err != nil {
		return fail(StageCompatibility, "%s", err)
	}
	return s, nil
}

// checkCUDABackend validates one CUDA candidate against the host snapshot.
// It returns a non-empty advisory note (PTX-JIT coverage) and ok=true when
// the candidate is compatible.
func checkCUDABackend(a store.RegistryArtifact, host hwdetect.Snapshot) (note string, ok bool) {
	if host.CUDA.Confidence != hwdetect.ConfidenceVerified {
		return "CUDA capability unverified (nvidia-smi missing, failed or timed out); driver and SM constraints cannot be confirmed", false
	}
	if !host.CUDA.Available || len(host.CUDA.GPUs) == 0 {
		return "no verified NVIDIA GPU available", false
	}
	if a.CUDA == nil {
		return "cuda backend requires a cuda compatibility block in the registry artifact", false
	}
	cmp, err := hwdetect.CompareVersion(host.CUDA.DriverVersion, a.CUDA.MinDriverVersion)
	if err != nil {
		return fmt.Sprintf("NVIDIA driver version comparison failed (host %q vs required %q): %v", host.CUDA.DriverVersion, a.CUDA.MinDriverVersion, err), false
	}
	if cmp < 0 {
		return fmt.Sprintf("NVIDIA driver %s is older than the required %s", host.CUDA.DriverVersion, a.CUDA.MinDriverVersion), false
	}
	_, ptxNote, ok := matchCUDAGPUs(a, host)
	if !ok {
		return fmt.Sprintf("no GPU matches sm_targets [%s] or PTX coverage [%s]", strings.Join(a.CUDA.SMTargets, ", "), orList(a.CUDA.PTXTargets)), false
	}
	return ptxNote, true
}

// checkVulkanBackend validates one Vulkan candidate against the host
// snapshot.
func checkVulkanBackend(a store.RegistryArtifact, host hwdetect.Snapshot) (note string, ok bool) {
	if host.Vulkan.Confidence != hwdetect.ConfidenceVerified {
		if host.Vulkan.ToolMissing {
			return "Vulkan capability unverified (vulkaninfo not found on PATH). Add vulkan-tools to this shell or use the Nix app wrapper.", false
		}
		return "Vulkan capability unverified (vulkaninfo missing, failed or timed out); device availability cannot be confirmed", false
	}
	if !host.Vulkan.Available || len(host.Vulkan.Devices) == 0 {
		return "no verified Vulkan device available", false
	}
	if a.Vulkan == nil {
		return "vulkan backend requires a vulkan compatibility block in the registry artifact", false
	}
	if a.Vulkan.LoaderDiscovery == "linked" && !host.Vulkan.LoaderPresent {
		return "engine links the Vulkan loader but no Vulkan loader library was found on the host", false
	}
	return "", true
}

// checkSYCLBackend validates one Intel SYCL (Level Zero) candidate against
// the host snapshot. Device support is a host-runtime capability: the
// upstream SYCL builds ship JIT-compiled kernels, so any Level Zero GPU the
// host driver enumerates is a candidate device (no build-time architecture
// list to match against).
func checkSYCLBackend(a store.RegistryArtifact, host hwdetect.Snapshot) (note string, ok bool) {
	if host.SYCL.Confidence != hwdetect.ConfidenceVerified {
		return "SYCL capability unverified (sycl-ls missing, failed or timed out); device availability cannot be confirmed", false
	}
	if !host.SYCL.Available || len(host.SYCL.Devices) == 0 {
		return "no verified SYCL (Level Zero) GPU available", false
	}
	if a.SYCL == nil {
		return "sycl backend requires a sycl compatibility block in the registry artifact", false
	}
	if a.SYCL.LoaderDiscovery == "linked" && !host.SYCL.LoaderPresent {
		return "engine links the Level Zero loader but no Level Zero loader library was found on the host", false
	}
	return "", true
}

// checkROCmBackend validates one AMD ROCm (HIP) candidate against the host
// snapshot: verified GPU agents from rocminfo plus the kfd kernel interface
// the ROCm user stack requires.
func checkROCmBackend(a store.RegistryArtifact, host hwdetect.Snapshot) (note string, ok bool) {
	if host.ROCM.Confidence != hwdetect.ConfidenceVerified {
		return "ROCm capability unverified (rocminfo missing, failed or timed out); device availability cannot be confirmed", false
	}
	if !host.ROCM.Available || len(host.ROCM.GPUs) == 0 {
		return "no verified ROCm GPU available", false
	}
	if a.ROCM == nil {
		return "rocm backend requires a rocm compatibility block in the registry artifact", false
	}
	if !host.ROCM.KernelInterfacePresent {
		return "the AMD kfd kernel interface (/dev/kfd) is absent; the ROCm backend cannot run", false
	}
	return "", true
}

// checkMetalBackend validates one Apple Metal candidate against the host
// snapshot.
func checkMetalBackend(host hwdetect.Snapshot) (note string, ok bool) {
	if host.Metal.Confidence != hwdetect.ConfidenceVerified {
		return "Metal capability unverified (system_profiler missing, failed or timed out); GPU availability cannot be confirmed", false
	}
	if !host.Metal.Available {
		return "no verified Apple Metal GPU available", false
	}
	return "", true
}

// cudaMatch is one host GPU compatible with a CUDA artifact.
type cudaMatch struct {
	gpu hwdetect.CUDAGPU
	// ptx reports the GPU is not in sm_targets but is covered by a PTX
	// target (PTX-JIT forward compatibility).
	ptx bool
}

// matchCUDAGPUs returns every host GPU whose SM is in sm_targets, or which
// is covered by PTX forward compatibility (numeric gpuSM >= ptxSM). It also
// returns the deterministic PTX-JIT note for the first PTX-covered GPU.
func matchCUDAGPUs(a store.RegistryArtifact, host hwdetect.Snapshot) ([]cudaMatch, string, bool) {
	if a.CUDA == nil {
		return nil, "", false
	}
	var matches []cudaMatch
	ptxNote := ""
	for _, g := range host.CUDA.GPUs {
		sm, err := strconv.Atoi(g.SM)
		if err != nil || sm <= 0 {
			continue // SM not reported: cannot confirm coverage
		}
		if containsString(a.CUDA.SMTargets, g.SM) {
			matches = append(matches, cudaMatch{gpu: g})
			continue
		}
		for _, ptx := range a.CUDA.PTXTargets {
			ptxSM, err := strconv.Atoi(ptx)
			if err != nil || ptxSM <= 0 {
				continue
			}
			if sm >= ptxSM {
				matches = append(matches, cudaMatch{gpu: g, ptx: true})
				if ptxNote == "" {
					ptxNote = fmt.Sprintf("GPU %q (SM %d) is not in sm_targets [%s] but is covered by PTX target %s (PTX-JIT forward compatibility)", g.Name, sm, strings.Join(a.CUDA.SMTargets, ", "), ptx)
				}
				break
			}
		}
	}
	return matches, ptxNote, len(matches) > 0
}

// modelHasMMProj reports whether the model set carries an mmproj projector
// member (vision workload, ARCHITECTURE.md §3; the store role "mmproj"
// matches adapters.RoleMMProj).
func modelHasMMProj(m store.ModelSet) bool {
	for _, member := range m.Members {
		if member.Role == adapters.RoleMMProj {
			return true
		}
	}
	return false
}

// containsString reports whether list contains s.
func containsString(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

// containsSubstring reports whether any string in list contains sub.
func containsSubstring(list []string, sub string) bool {
	for _, s := range list {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}

// orList renders a list for messages, or "(none)" when empty.
func orList(list []string) string {
	if len(list) == 0 {
		return "(none)"
	}
	return strings.Join(list, ", ")
}
