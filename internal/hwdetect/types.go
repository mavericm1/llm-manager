// Package hwdetect implements the bounded host capability snapshot of
// ARCHITECTURE.md §8 (workstream 1I): CPU topology and ISA features, system
// memory, glibc version, CUDA, Vulkan, SYCL and ROCm capability — each with
// an explicit confidence level — plus the advisory memory / KV-cache
// estimator consumed by the 1J engine-selection resolver.
//
// Core rule (ARCHITECTURE.md §8): missing probe tools mean UNKNOWN
// capability, never fabricated absence and never fabricated support. Every
// probe records what it actually observed, how confident it is, and why.
// Probes run under strict deadlines and their results are cached briefly.
//
// The package is stdlib-only plus the frozen internal/store and
// internal/engines/adapters contracts: zero new dependencies.
package hwdetect

import (
	"strings"
	"time"
)

// Operating system identifiers used in Snapshot.OS.
const (
	OSName   = "linux"
	OSDarwin = "darwin"
)

// Confidence expresses how a snapshot section was established. Producers
// must never report fabricated absence or fabricated support: a missing,
// failing or timed-out probe tool yields ConfidenceUnknown, not evidence
// that the hardware or capability is absent.
type Confidence string

const (
	// ConfidenceVerified means the section was probed directly and the
	// result is positive evidence (e.g. /proc parsed, nvidia-smi exited 0
	// with parsable rows, vulkaninfo enumerated devices).
	ConfidenceVerified Confidence = "verified"
	// ConfidenceInferred means the section was derived from indirect
	// evidence rather than a direct probe.
	ConfidenceInferred Confidence = "inferred"
	// ConfidenceUnknown means the probe tool was missing, timed out or
	// failed, or the input was unparsable: the capability is unknown and
	// must not be treated as absent.
	ConfidenceUnknown Confidence = "unknown"
)

// Snapshot is one bounded, timestamped host capability snapshot.
type Snapshot struct {
	// OS is the operating system name ("linux" in v1).
	OS string `json:"os"`
	// Arch is the normalized architecture: "x86_64" or "aarch64".
	Arch string `json:"arch"`
	// CapturedAt is when the snapshot was captured.
	CapturedAt time.Time `json:"captured_at"`
	// CPU is the processor model, topology and ISA feature set.
	CPU CPUInfo `json:"cpu"`
	// Memory is the system memory overview.
	Memory MemoryInfo `json:"memory"`
	// Glibc is the host glibc version relevant to driver-dependent
	// linkage (ARCHITECTURE.md §5).
	Glibc GlibcInfo `json:"glibc"`
	// CUDA is the NVIDIA GPU / driver capability.
	CUDA CUDAInfo `json:"cuda"`
	// Vulkan is the Vulkan loader / device capability.
	Vulkan VulkanInfo `json:"vulkan"`
	// SYCL is the Intel SYCL / Level Zero GPU capability.
	SYCL SYCLInfo `json:"sycl"`
	// ROCm is the AMD ROCm / HIP GPU capability.
	ROCM ROCmInfo `json:"rocm"`

	// GPULibraries lists the verified host runtime sonames for native backends.
	GPULibraries []string `json:"gpu_libraries,omitempty"`
	// Metal is the Apple Metal GPU capability (macOS).
	Metal MetalInfo `json:"metal"`
}

// clone returns a deep copy so a cached snapshot can be handed to callers
// without aliasing mutable maps and slices.
func (s Snapshot) clone() Snapshot {
	out := s
	out.CPU = s.CPU.clone()
	out.Memory = s.Memory.clone()
	out.Glibc.Notes = cloneStrings(s.Glibc.Notes)
	out.CUDA = s.CUDA.clone()
	out.Vulkan = s.Vulkan.clone()
	out.SYCL = s.SYCL.clone()
	out.ROCM = s.ROCM.clone()
	out.GPULibraries = cloneStrings(s.GPULibraries)
	out.Metal = s.Metal.clone()
	return out
}

// CPUInfo is the processor model, topology and usable ISA feature set.
type CPUInfo struct {
	// ModelName is the CPU model name from /proc/cpuinfo ("model name");
	// empty when the platform does not report one (common on ARM).
	ModelName string `json:"model_name"`
	// LogicalCores is the number of logical processors ("processor"
	// entries in /proc/cpuinfo).
	LogicalCores int `json:"logical_cores"`
	// PhysicalCores is the number of unique (physical id, core id) pairs;
	// it falls back to LogicalCores when the platform reports neither
	// field, with an explicit note.
	PhysicalCores int `json:"physical_cores"`
	// Features is the exact lowercase feature-flag set from the "flags"
	// (x86) or "Features" (ARM) line of /proc/cpuinfo.
	Features map[string]bool `json:"features"`
	// Confidence reports how the CPU section was established.
	Confidence Confidence `json:"confidence"`
	// Notes records parse caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

// HasFeatures reports which of required are absent from Features. The
// returned missing list preserves the order of required; ok is true exactly
// when every required feature is present. A nil or empty Features map never
// claims support (ARCHITECTURE.md §8: avoid assuming compatibility when a
// mandatory ISA constraint is unverified).
func (c CPUInfo) HasFeatures(required []string) (missing []string, ok bool) {
	for _, f := range required {
		if !c.Features[strings.ToLower(strings.TrimSpace(f))] {
			missing = append(missing, f)
		}
	}
	return missing, len(missing) == 0
}

func (c CPUInfo) clone() CPUInfo {
	out := c
	if c.Features != nil {
		out.Features = make(map[string]bool, len(c.Features))
		for k, v := range c.Features {
			out.Features[k] = v
		}
	}
	out.Notes = cloneStrings(c.Notes)
	return out
}

// MemoryInfo is the system memory overview from /proc/meminfo.
type MemoryInfo struct {
	// TotalBytes is MemTotal in exact bytes.
	TotalBytes uint64 `json:"total_bytes"`
	// AvailableBytes is MemAvailable in exact bytes; 0 when the kernel
	// does not report MemAvailable (see Notes — 0 does not mean "no
	// memory available").
	AvailableBytes uint64 `json:"available_bytes"`
	// FreeBytes is MemFree in exact bytes.
	FreeBytes uint64 `json:"free_bytes"`
	// Confidence reports how the memory section was established.
	Confidence Confidence `json:"confidence"`
	// Notes records parse caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

func (m MemoryInfo) clone() MemoryInfo {
	out := m
	out.Notes = cloneStrings(m.Notes)
	return out
}

// GlibcInfo is the host glibc version, relevant to driver-dependent engine
// linkage (ARCHITECTURE.md §5).
type GlibcInfo struct {
	// Version is the glibc version in "major.minor" form (e.g. "2.39"),
	// empty when it could not be determined.
	Version string `json:"version"`
	// Confidence reports how the version was established.
	Confidence Confidence `json:"confidence"`
	// Notes records probe caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

// CUDAGPU is one NVIDIA GPU reported by nvidia-smi.
type CUDAGPU struct {
	// Index is the nvidia-smi GPU index.
	Index int `json:"index"`
	// Name is the marketing name (e.g. "NVIDIA GeForce RTX 3090").
	Name string `json:"name"`
	// ComputeCap is the raw compute capability (e.g. "8.6").
	ComputeCap string `json:"compute_cap"`
	// SM is the normalized SM target without the dot (e.g. "86", "89",
	// "90", "100"); empty when compute capability was not reported.
	SM string `json:"sm"`
	// TotalVRAMBytes is total device memory in exact bytes, or 0 if unreported.
	TotalVRAMBytes uint64 `json:"total_vram_bytes"`
	// FreeVRAMBytes is free device memory in exact bytes; meaningful only
	// when FreeVRAMKnown is true (it is a changing snapshot,
	// ARCHITECTURE.md §8).
	FreeVRAMBytes uint64 `json:"free_vram_bytes"`
	// FreeVRAMKnown reports whether memory.free was actually reported
	// ("[N/A]" leaves it false).
	FreeVRAMKnown bool `json:"free_vram_known"`
	// UUID is the GPU UUID.
	UUID string `json:"uuid"`
}

// VRAMBudget is the observed free memory, bounded by a reported total.
// A measured zero is a real limit. Some unified-memory GPUs report
// neither value, in which case there is no per-device budget to enforce.
func (g CUDAGPU) VRAMBudget() (uint64, bool) {
	if !g.FreeVRAMKnown {
		return g.TotalVRAMBytes, g.TotalVRAMBytes > 0
	}
	if g.TotalVRAMBytes == 0 {
		return g.FreeVRAMBytes, true
	}
	return min(g.FreeVRAMBytes, g.TotalVRAMBytes), true
}

// CUDAInfo is the NVIDIA GPU / driver capability section.
type CUDAInfo struct {
	// Available reports verified CUDA device availability. It is false
	// both for verified absence and for unknown capability — check
	// Confidence to distinguish the two.
	Available bool `json:"available"`
	// Confidence reports how the CUDA section was established.
	Confidence Confidence `json:"confidence"`
	// DriverVersion is the NVIDIA driver version (e.g. "570.124.04"),
	// taken from the first GPU row.
	DriverVersion string `json:"driver_version"`
	// GPUs are the parsed GPU records, bounded in count.
	GPUs []CUDAGPU `json:"gpus"`
	// Notes records probe caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

func (c CUDAInfo) clone() CUDAInfo {
	out := c
	if c.GPUs != nil {
		out.GPUs = make([]CUDAGPU, len(c.GPUs))
		copy(out.GPUs, c.GPUs)
	}
	out.Notes = cloneStrings(c.Notes)
	return out
}

// VulkanDevice is one Vulkan physical device reported by vulkaninfo.
type VulkanDevice struct {
	// Name is the device name (deviceName).
	Name string `json:"name"`
	// DeviceType is the device type (deviceType), e.g. "DISCRETE_GPU" or
	// "INTEGRATED_GPU" (llvmpipe reports a CPU device type).
	DeviceType string `json:"device_type"`
	// APIVersion is the Vulkan API version (apiVersion).
	APIVersion string `json:"api_version"`
	// DriverInfo is the driver information string (driverInfo).
	DriverInfo string `json:"driver_info"`
}

// VulkanProbeFailure classifies errors from a vulkaninfo invocation without
// exposing command output in catalog diagnostics.
type VulkanProbeFailure string

const (
	VulkanProbeTimeout  VulkanProbeFailure = "timeout"
	VulkanProbeCanceled VulkanProbeFailure = "canceled"
	VulkanProbeFailed   VulkanProbeFailure = "failed"
)

// VulkanInfo is the Vulkan loader / device capability section.
type VulkanInfo struct {
	// ToolMissing distinguishes PATH problems from a failed device probe.
	ToolMissing  bool               `json:"tool_missing,omitempty"`
	ProbeFailure VulkanProbeFailure `json:"probe_failure,omitempty"`
	// Available reports verified Vulkan device availability. It is false
	// both for verified absence (vulkaninfo ran cleanly, no devices) and
	// for unknown capability — check Confidence to distinguish.
	Available bool `json:"available"`
	// LoaderPresent reports whether a Vulkan loader library was found at
	// one of the standard paths (including the NixOS driver path), or was
	// proven loaded by a successful vulkaninfo run (which links the loader
	// directly, so its execution cannot happen without it).
	LoaderPresent bool `json:"loader_present"`
	// Confidence reports how the Vulkan section was established.
	Confidence Confidence `json:"confidence"`
	// Devices are the parsed Vulkan devices, bounded in count.
	Devices []VulkanDevice `json:"devices"`
	// Notes records probe caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

// UnverifiedReason describes an inconclusive probe without repeating stderr.
func (v VulkanInfo) UnverifiedReason() string {
	if v.ToolMissing {
		return "vulkaninfo not found on PATH"
	}
	switch v.ProbeFailure {
	case VulkanProbeTimeout:
		return "vulkaninfo --summary timed out"
	case VulkanProbeCanceled:
		return "vulkaninfo --summary was canceled"
	case VulkanProbeFailed:
		return "vulkaninfo --summary failed"
	default:
		return "no vulkaninfo result"
	}
}

func (v VulkanInfo) clone() VulkanInfo {
	out := v
	if v.Devices != nil {
		out.Devices = make([]VulkanDevice, len(v.Devices))
		copy(out.Devices, v.Devices)
	}
	out.Notes = cloneStrings(v.Notes)
	return out
}

// SYCLDevice is one Level Zero GPU device enumerated by sycl-ls.
type SYCLDevice struct {
	// Backend is the sycl-ls backend token: "ext_oneapi_level_zero" in the
	// current output format, "level_zero" in older ones.
	Backend string `json:"backend"`
	// Type is the device type token ("gpu").
	Type string `json:"type"`
	// Index is the device index within its backend.
	Index int `json:"index"`
	// Name is the device name as reported by sycl-ls (e.g. "Intel(R) Arc(TM)
	// Graphics"); trailing version tokens are stripped when parsable.
	Name string `json:"name"`
	// DriverVersion is the trailing driver version token from the "[...]"
	// suffix of the sycl-ls line; empty when the line carries none.
	DriverVersion string `json:"driver_version"`
}

// SYCLInfo is the Intel SYCL / Level Zero GPU capability section.
type SYCLInfo struct {
	// Available reports verified SYCL (Level Zero) device availability. It
	// is false both for verified absence (sycl-ls ran cleanly, no Level Zero
	// GPU devices) and for unknown capability — check Confidence to
	// distinguish.
	Available bool `json:"available"`
	// LoaderPresent reports whether the Level Zero loader stack was found at
	// one of the standard paths, or was proven functional by a clean sycl-ls
	// run that enumerated Level Zero GPU devices (the tool cannot enumerate
	// them without a working loader + driver).
	LoaderPresent bool `json:"loader_present"`
	// Confidence reports how the SYCL section was established.
	Confidence Confidence `json:"confidence"`
	// Devices are the parsed Level Zero GPU devices, bounded in count.
	Devices []SYCLDevice `json:"devices"`
	// Notes records probe caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

func (s SYCLInfo) clone() SYCLInfo {
	out := s
	if s.Devices != nil {
		out.Devices = make([]SYCLDevice, len(s.Devices))
		copy(out.Devices, s.Devices)
	}
	out.Notes = cloneStrings(s.Notes)
	return out
}

// ROCmGPU is one AMD GPU agent reported by rocminfo.
type ROCmGPU struct {
	// Name is the GPU target name (e.g. "gfx1151").
	Name string `json:"name"`
	// MarketingName is the rocminfo marketing name (e.g. "AMD Radeon(TM)
	// 890M"); empty when the agent reports none.
	MarketingName string `json:"marketing_name"`
}

// ROCmInfo is the AMD ROCm / HIP GPU capability section.
type ROCmInfo struct {
	// Available reports verified ROCm GPU availability. It is false both for
	// verified absence (rocminfo ran cleanly, no GPU agents) and for unknown
	// capability — check Confidence to distinguish.
	Available bool `json:"available"`
	// KernelInterfacePresent reports whether /dev/kfd (the AMD kfd kernel
	// driver interface) exists on the host.
	KernelInterfacePresent bool `json:"kernel_interface_present"`
	// RuntimePresent reports whether the HIP runtime library
	// (libamdhip64.so.6 or .7) was found at one of the standard paths.
	RuntimePresent bool `json:"runtime_present"`
	// Confidence reports how the ROCm section was established.
	Confidence Confidence `json:"confidence"`
	// GPUs are the parsed rocminfo GPU agents, bounded in count.
	GPUs []ROCmGPU `json:"gpus"`
	// Notes records probe caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

func (r ROCmInfo) clone() ROCmInfo {
	out := r
	if r.GPUs != nil {
		out.GPUs = make([]ROCmGPU, len(r.GPUs))
		copy(out.GPUs, r.GPUs)
	}
	out.Notes = cloneStrings(r.Notes)
	return out
}

// MetalInfo is the Apple Metal GPU capability section (macOS).
type MetalInfo struct {
	// Available reports verified Metal GPU availability. It is false both
	// for verified absence and for unknown capability — check Confidence
	// to distinguish.
	Available bool `json:"available"`
	// Confidence reports how the Metal section was established.
	Confidence Confidence `json:"confidence"`
	// DeviceName is the Apple GPU device name (e.g. "Apple M4 Pro").
	DeviceName string `json:"device_name"`
	// GPUCores is the reported GPU core count (0 when unknown).
	GPUCores int `json:"gpu_cores,omitempty"`
	// Family is the Metal GPU family identifier (e.g. "spdisplays_metal4").
	Family string `json:"family,omitempty"`
	// UnifiedMemory reports whether the GPU shares unified system memory
	// with the CPU (true on Apple Silicon).
	UnifiedMemory bool `json:"unified_memory"`
	// Notes records probe caveats and fallbacks.
	Notes []string `json:"notes,omitempty"`
}

func (m MetalInfo) clone() MetalInfo {
	out := m
	out.Notes = cloneStrings(m.Notes)
	return out
}

// cloneStrings returns a defensive copy of a string slice; nil stays nil.
func cloneStrings(in []string) []string {
	if in == nil {
		return nil
	}
	out := make([]string, len(in))
	copy(out, in)
	return out
}
