package resolver

import (
	"crypto/sha256"
	"encoding/hex"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// dig returns the deterministic 64-hex SHA-256 of s: synthetic test
// digests are valid content identities without real artifacts.
func dig(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

// testCommit is a full 40-char hex commit for synthetic artifacts.
const testCommit = "0123456789abcdef0123456789abcdef01234567"

// baseArtifact builds a synthetic llama.cpp registry artifact with valid
// defaults for the requested backend; tests mutate specific fields.
func baseArtifact(name, variant, backend string) store.RegistryArtifact {
	a := store.RegistryArtifact{
		Name:                   name,
		Variant:                variant,
		UpstreamVersion:        "b13449",
		Commit:                 testCommit,
		RecipeRevision:         1,
		Mode:                   store.ModeBuild,
		Adapter:                "llama-server",
		AdapterVersion:         1,
		Executable:             "llama-server",
		OS:                     "linux",
		Arch:                   "x86_64",
		Backend:                backend,
		Linkage:                adapters.LinkageFullyStatic,
		Formats:                []string{"gguf"},
		SupportedArchitectures: []string{"llama", "qwen2"},
		Features:               []string{"chat", "completions"},
		ArchiveFormat:          "tar.zst",
		ExecutablePath:         "llama-server",
		SHA256:                 dig(name + "/" + variant),
		Size:                   100 << 20,
		ExecutableSHA256:       dig(name + "/" + variant + "/exe"),
		URLs:                   []string{"https://example.invalid/" + variant + ".tar.zst"},
		Provenance: store.ArtifactProvenance{
			RecipeSHA256: dig("recipe/" + variant),
			SBOMSHA256:   dig("sbom/" + variant),
		},
	}
	switch backend {
	case "cuda":
		a.Linkage = adapters.LinkageDriverDependent
		a.GlibcMin = "2.28"
		a.CUDA = &store.CudaInfo{
			ToolkitVersion:   "12.6",
			MinDriverVersion: "550.54",
			SMTargets:        []string{"75", "80", "86", "89", "90"},
			PTXTargets:       []string{"89"},
		}
	case "vulkan":
		a.Linkage = adapters.LinkageDriverDependent
		a.GlibcMin = "2.35"
		a.Vulkan = &store.VulkanInfo{MinAPIVersion: "1.3.0", LoaderDiscovery: "volk"}
	case "sycl":
		a.Linkage = adapters.LinkagePrebuiltUpstream
		a.GlibcMin = "2.39"
		a.SYCL = &store.SYCLInfo{RuntimeVersion: "2026.2", LoaderDiscovery: "linked"}
	case "rocm":
		a.Linkage = adapters.LinkageDriverDependent
		a.GlibcMin = "2.35"
		a.ROCM = &store.ROCmInfo{RuntimeVersion: "6.4.4"}
	}
	return a
}

// cpuVariantArtifacts returns the cpu-avx2 and cpu-generic candidates.
func cpuVariantArtifacts() (avx2, generic store.RegistryArtifact) {
	avx2 = baseArtifact("llama.cpp", "cpu-avx2", "cpu")
	avx2.CPUFeatures = []string{"avx2", "fma", "f16c", "bmi2"}
	generic = baseArtifact("llama.cpp", "cpu-generic", "cpu")
	return avx2, generic
}

// mustCPU returns the cpu-generic candidate (panics never; it is a pure
// constructor kept terse for single-candidate tests).
func mustCPU() store.RegistryArtifact {
	_, generic := cpuVariantArtifacts()
	return generic
}

// hwdetectCUDAVerified builds a verified CUDA section with exactly one GPU;
// freeVRAM == 0 models "[N/A]" free memory (FreeVRAMKnown false).
func hwdetectCUDAVerified(name, computeCap, sm string, totalVRAM, freeVRAM uint64) hwdetect.CUDAInfo {
	return hwdetect.CUDAInfo{
		Available:     true,
		Confidence:    hwdetect.ConfidenceVerified,
		DriverVersion: "570.124.04",
		GPUs: []hwdetect.CUDAGPU{{
			Index:          0,
			Name:           name,
			ComputeCap:     computeCap,
			SM:             sm,
			TotalVRAMBytes: totalVRAM,
			FreeVRAMBytes:  freeVRAM,
			FreeVRAMKnown:  freeVRAM > 0,
		}},
	}
}

// standardCandidates returns the four canonical llama.cpp candidates:
// cuda12, vulkan, cpu-avx2 and cpu-generic.
func standardCandidates() []store.RegistryArtifact {
	cuda := baseArtifact("llama.cpp", "cuda12", "cuda")
	vk := baseArtifact("llama.cpp", "vulkan", "vulkan")
	avx2, generic := cpuVariantArtifacts()
	return []store.RegistryArtifact{cuda, vk, avx2, generic}
}

// baseSnapshot is a verified AVX2 x86_64 Linux host with 64 GiB RAM and
// glibc 2.39; CUDA and Vulkan probes are UNKNOWN (tools missing).
func baseSnapshot() hwdetect.Snapshot {
	return hwdetect.Snapshot{
		OS:   "linux",
		Arch: "x86_64",
		CPU: hwdetect.CPUInfo{
			ModelName:     "Test CPU",
			LogicalCores:  16,
			PhysicalCores: 8,
			Confidence:    hwdetect.ConfidenceVerified,
			Features: map[string]bool{
				"sse2": true, "sse4_2": true, "avx": true, "avx2": true,
				"fma": true, "f16c": true, "bmi2": true,
			},
		},
		Memory: hwdetect.MemoryInfo{
			TotalBytes:     64 << 30,
			AvailableBytes: 60 << 30,
			FreeBytes:      50 << 30,
			Confidence:     hwdetect.ConfidenceVerified,
		},
		Glibc:  hwdetect.GlibcInfo{Version: "2.39", Confidence: hwdetect.ConfidenceVerified},
		CUDA:   hwdetect.CUDAInfo{Confidence: hwdetect.ConfidenceUnknown},
		Vulkan: hwdetect.VulkanInfo{Confidence: hwdetect.ConfidenceUnknown},
	}
}

// withRTX3090 adds a verified RTX 3090 (SM 8.6, 24 GiB VRAM, 23 GiB free,
// driver 570.124.04) to the snapshot.
func withRTX3090(s hwdetect.Snapshot) hwdetect.Snapshot {
	s.CUDA = hwdetect.CUDAInfo{
		Available:     true,
		Confidence:    hwdetect.ConfidenceVerified,
		DriverVersion: "570.124.04",
		GPUs: []hwdetect.CUDAGPU{{
			Index: 0, Name: "NVIDIA GeForce RTX 3090", ComputeCap: "8.6", SM: "86",
			TotalVRAMBytes: 24 << 30, FreeVRAMBytes: 23 << 30, FreeVRAMKnown: true,
		}},
	}
	return s
}

// withVulkanDevice adds a verified Vulkan discrete GPU to the snapshot.
func withVulkanDevice(s hwdetect.Snapshot) hwdetect.Snapshot {
	s.Vulkan = hwdetect.VulkanInfo{
		Available:     true,
		LoaderPresent: true,
		Confidence:    hwdetect.ConfidenceVerified,
		Devices: []hwdetect.VulkanDevice{{
			Name: "NVIDIA GeForce RTX 3090", DeviceType: "DISCRETE_GPU", APIVersion: "1.3.281",
		}},
	}
	return s
}

// withArcDevice adds a verified Intel Arc SYCL (Level Zero) device to the
// snapshot (the probe ran cleanly, loader present).
func withArcDevice(s hwdetect.Snapshot) hwdetect.Snapshot {
	s.GPULibraries = []string{"libdnnl.so.3", "libtbb.so.12", "libiomp5.so", "libimf.so", "libsvml.so", "libirng.so", "libintlc.so.5", "libsycl.so.9", "libmkl_sycl_blas.so.6", "libmkl_intel_ilp64.so.3", "libmkl_intel_thread.so.3", "libmkl_core.so.3", "libssl.so.3", "libcrypto.so.3"}
	s.SYCL = hwdetect.SYCLInfo{
		Available:     true,
		LoaderPresent: true,
		Confidence:    hwdetect.ConfidenceVerified,
		Devices: []hwdetect.SYCLDevice{{
			Backend: "ext_oneapi_level_zero", Type: "gpu", Index: 0,
			Name: "Intel(R) Arc(TM) Graphics", DriverVersion: "1.3.30931",
		}},
	}
	return s
}

// withStrixHalo adds a verified AMD Strix Halo ROCm GPU (gfx1151) with the
// kfd kernel interface and HIP runtime present.
func withStrixHalo(s hwdetect.Snapshot) hwdetect.Snapshot {
	s.GPULibraries = []string{"libamdhip64.so.6", "libhipblas.so.2"}
	s.ROCM = hwdetect.ROCmInfo{
		Available:              true,
		KernelInterfacePresent: true,
		RuntimePresent:         true,
		Confidence:             hwdetect.ConfidenceVerified,
		GPUs: []hwdetect.ROCmGPU{{
			Name: "gfx1151", MarketingName: "AMD Radeon(TM) 8060S Graphics",
		}},
	}
	return s
}

// sse2Snapshot is a generic baseline x86_64 CPU WITHOUT avx2/fma/f16c/bmi2.
func sse2Snapshot() hwdetect.Snapshot {
	s := baseSnapshot()
	s.CPU.ModelName = "Old Baseline CPU"
	s.CPU.Features = map[string]bool{
		"sse2": true, "sse3": true, "ssse3": true, "sse4_1": true, "sse4_2": true,
	}
	return s
}

// modelSet builds a synthetic GGUF model set with the given weight size and
// complete GGUF metadata (so memory estimates are CertaintyEstimated).
func modelSet(weightsGiB uint64, arch string, layers, kvHeads, headDim int, ctxLen int64) store.ModelSet {
	return store.ModelSet{
		SetDigest: dig("model/" + arch + "/" + strconv.FormatUint(weightsGiB, 10)),
		Format:    "gguf",
		Origin:    store.OriginHub,
		Members: []store.FileMember{{
			Role:         "model",
			RelativePath: "model.gguf",
			Size:         int64(weightsGiB << 30),
			SHA256:       dig("weights"),
		}},
		Metadata: store.GGUFMetadata{
			Architecture:  arch,
			ContextLength: ctxLen,
			LayerCount:    layers,
			KVHeads:       kvHeads,
			HeadDim:       headDim,
			QuantType:     "Q4_K_M",
			FileType:      "1",
		},
	}
}

// smallModel is a 4 GiB, 32-layer GQA model with a 4096 context.
func smallModel() store.ModelSet {
	return modelSet(4, "llama", 32, 8, 128, 4096)
}

// baseRequest assembles a Request with sane defaults: stable channel,
// fresh index authorization, no revocations, empty inventory.
func baseRequest(host hwdetect.Snapshot, model store.ModelSet) Request {
	return Request{
		Channel:               store.ChannelStable,
		Model:                 model,
		Host:                  host,
		AuthorizesNewInstalls: true,
		Revoked:               map[string]bool{},
		Inventory:             store.NewEngineInventoryDoc(),
	}
}

// installRecord projects an artifact onto a local install record.
func installRecord(a store.RegistryArtifact) store.EngineInstall {
	return store.EngineInstall{
		Digest:           a.SHA256,
		ExecutableSHA256: a.ExecutableSHA256,
		Name:             a.Name,
		Variant:          a.Variant,
		Version:          a.UpstreamVersion + "-r" + strconv.Itoa(a.RecipeRevision),
		UpstreamVersion:  a.UpstreamVersion,
		Commit:           a.Commit,
		RecipeRevision:   a.RecipeRevision,
		Adapter:          a.Adapter,
		AdapterVersion:   a.AdapterVersion,
		Executable:       a.Executable,
		InstallDir:       "/state/engines/" + a.Name + "/" + a.Variant + "/" + shortDigest(a.SHA256),
		Origin:           store.OriginRegistry,
		Linkage:          a.Linkage,
		Backend:          a.Backend,
		InstalledAt:      "2026-01-01T00:00:00Z",
	}
}

// findRejection returns the rejection for the given (name, variant), or
// nil when the candidate was not rejected.
func findRejection(rejs []Rejection, name, variant string) *Rejection {
	for i := range rejs {
		if rejs[i].Name == name && rejs[i].Variant == variant {
			return &rejs[i]
		}
	}
	return nil
}

// containsSub reports whether any string in list contains sub.
func containsSub(list []string, sub string) bool {
	for _, s := range list {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}
