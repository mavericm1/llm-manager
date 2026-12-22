package main

import (
	"testing"

	llmmanager "github.com/mavericm1/llm-manager"
	workloads "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestSelectEmbeddedPrebuiltRecipe_DarwinAppleSiliconMetal(t *testing.T) {
	entries, err := installer.DiscoverRecipes(llmmanager.EmbeddedRecipes, embeddedRecipesRoot)
	if err != nil {
		t.Fatalf("DiscoverRecipes: %v", err)
	}
	host := hwdetect.Snapshot{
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
			TotalBytes:     24 << 30,
			AvailableBytes: 16 << 30,
			Confidence:     hwdetect.ConfidenceVerified,
		},
		Metal: hwdetect.MetalInfo{
			Available:     true,
			Confidence:    hwdetect.ConfidenceVerified,
			DeviceName:    "Apple M4 Pro",
			GPUCores:      20,
			Family:        "spdisplays_metal4",
			UnifiedMemory: true,
		},
	}

	winner, rejections, ok := workloads.SelectEmbeddedPrebuiltRecipe(entries, host, workloadRequest{
		Set: store.ModelSet{Format: "gguf"},
	})
	if !ok {
		t.Fatalf("selectEmbeddedPrebuiltRecipe returned ok=false; rejections=%+v", rejections)
	}
	if winner.Key() != "llama.cpp/prebuilt-metal" {
		t.Errorf("winner = %q, want llama.cpp/prebuilt-metal", winner.Key())
	}
}
