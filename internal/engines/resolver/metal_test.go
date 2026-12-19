package resolver

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

func darwinMetalHost(totalBytes, availBytes uint64, metalOK bool) hwdetect.Snapshot {
	snap := hwdetect.Snapshot{
		OS:   hwdetect.OSDarwin,
		Arch: "aarch64",
		CPU: hwdetect.CPUInfo{
			ModelName:     "Apple M4 Pro",
			LogicalCores:  14,
			PhysicalCores: 14,
			Features:      map[string]bool{"neon": true, "asimd": true},
			Confidence:    hwdetect.ConfidenceVerified,
		},
		Memory: hwdetect.MemoryInfo{
			TotalBytes:     totalBytes,
			AvailableBytes: availBytes,
			FreeBytes:      availBytes / 2,
			Confidence:     hwdetect.ConfidenceVerified,
		},
		Glibc:  hwdetect.GlibcInfo{Confidence: hwdetect.ConfidenceUnknown},
		CUDA:   hwdetect.CUDAInfo{Confidence: hwdetect.ConfidenceUnknown},
		Vulkan: hwdetect.VulkanInfo{Confidence: hwdetect.ConfidenceUnknown},
		Metal: hwdetect.MetalInfo{
			Available:     metalOK,
			Confidence:    hwdetect.ConfidenceVerified,
			DeviceName:    "Apple M4 Pro",
			GPUCores:      20,
			Family:        "spdisplays_metal4",
			UnifiedMemory: true,
		},
	}
	return snap
}

func darwinMetalArtifact() store.RegistryArtifact {
	return store.RegistryArtifact{
		Name:             "llama.cpp",
		Variant:          "prebuilt-metal",
		UpstreamVersion:  "b13467",
		Commit:           strings.Repeat("a", 40),
		RecipeRevision:   1,
		Mode:             store.ModePrebuilt,
		Adapter:          "llama-server",
		AdapterVersion:   1,
		Executable:       "llama-server",
		ExecutablePath:   "llama-b13467/llama-server",
		OS:               "darwin",
		Arch:             "aarch64",
		Backend:          "metal",
		Linkage:          store.LinkagePrebuiltUpstream,
		Formats:          []string{"gguf"},
		SHA256:           strings.Repeat("1", 64),
		ExecutableSHA256: strings.Repeat("2", 64),
	}
}

func TestResolve_DarwinMetalSelectionAndFit(t *testing.T) {
	model := store.ModelSet{
		SetDigest: strings.Repeat("b", 64),
		Format:    "gguf",
		Members: []store.FileMember{
			{Role: "model", RelativePath: "qwen.gguf", Size: 4 << 30, SHA256: strings.Repeat("c", 64)},
		},
		Metadata: store.GGUFMetadata{
			Architecture:  "qwen2",
			ContextLength: 4096,
			LayerCount:    32,
			KVHeads:       8,
			HeadDim:       128,
		},
	}

	host := darwinMetalHost(24<<30, 16<<30, true)
	dec, err := Resolve(Request{
		Host:                  host,
		Model:                 model,
		Candidates:            []store.RegistryArtifact{darwinMetalArtifact()},
		AuthorizesNewInstalls: true,
	})
	if err != nil {
		t.Fatalf("Resolve failed: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "prebuilt-metal" {
		t.Fatalf("Selected = %+v, want prebuilt-metal", dec.Selected)
	}
	if dec.Selected.Fit != FitFull {
		t.Errorf("Fit = %q, want %q", dec.Selected.Fit, FitFull)
	}
	if dec.Selected.EffectiveOptions.GPULayers == nil || *dec.Selected.EffectiveOptions.GPULayers != -1 {
		t.Errorf("EffectiveOptions.GPULayers = %v, want -1", dec.Selected.EffectiveOptions.GPULayers)
	}

	// Explicit --gpu-layers 0 excludes Metal.
	zero := 0
	_, err = Resolve(Request{
		Host:                  host,
		Model:                 model,
		Options:               adapters.RuntimeOptions{GPULayers: &zero},
		Candidates:            []store.RegistryArtifact{darwinMetalArtifact()},
		AuthorizesNewInstalls: true,
	})
	if err == nil {
		t.Fatal("expected rejection when gpu_layers=0 on metal-only candidate")
	}

	// Unverified Metal capability rejects Metal candidate.
	unverifiedHost := darwinMetalHost(24<<30, 16<<30, false)
	unverifiedHost.Metal.Confidence = hwdetect.ConfidenceUnknown
	_, err = Resolve(Request{
		Host:                  unverifiedHost,
		Model:                 model,
		Candidates:            []store.RegistryArtifact{darwinMetalArtifact()},
		AuthorizesNewInstalls: true,
	})
	if err == nil {
		t.Fatal("expected rejection when Metal capability is unverified")
	}

	// Weights exceeding unified memory are rejected as impossible.
	smallHost := darwinMetalHost(2<<30, 1<<30, true)
	_, err = Resolve(Request{
		Host:                  smallHost,
		Model:                 model,
		Candidates:            []store.RegistryArtifact{darwinMetalArtifact()},
		AuthorizesNewInstalls: true,
	})
	if err == nil {
		t.Fatal("expected FitImpossible rejection when weights exceed unified memory")
	}
}
