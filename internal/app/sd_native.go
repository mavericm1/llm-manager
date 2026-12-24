package app

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/router"
)

// The reviewed releases have identical routes_sdapi.cpp. See
// docs/evidence/endpoint-verification.md#sdcpp-webui. The same engine can also run video
// workloads, so require positive evidence from the resolved model too.
func sdNativeAPIs(w adapters.Workload) router.NativeAPIs {
	e := w.Engine
	if e.Name != "stable-diffusion.cpp" || e.Adapter != sdcpp.AdapterName || e.AdapterVersion != 1 ||
		e.Origin != adapters.OriginPrebuiltUpstream || e.Linkage != adapters.LinkagePrebuiltUpstream ||
		w.Options.Embeddings || w.Options.Vision || len(w.Options.ExtraArgs) != 0 ||
		w.ModelSet.Format != "safetensors" {
		return 0
	}
	if !reviewedSDBuild(e) {
		return 0
	}
	for _, m := range w.Members {
		if m.Role == adapters.RoleWeightsShard || m.Role == adapters.RoleMMProj {
			return 0
		}
	}
	path, err := w.PrimaryWeightsPath()
	if err != nil || !strings.EqualFold(filepath.Ext(path), ".safetensors") || !sdImageCheckpoint(path) {
		return 0
	}
	return router.Txt2Img | router.Img2Img
}

func reviewedSDBuild(e adapters.EngineRef) bool {
	if e.Backend == "rocm" {
		return e.Version == "master-1288-addada6-r1" && e.Variant == "prebuilt-rocm-master-1288"
	}
	if e.Backend != "cpu" && e.Backend != "metal" && e.Backend != "vulkan" {
		return false
	}
	variant := "prebuilt-" + e.Backend
	switch e.Version {
	case "master-1288-addada6-r1", "master-1300-43c763e-r1":
		return e.Variant == variant
	case "master-1290-a23ce37-r1", "master-1291-6dcded7-r1", "master-1292-3375dd8-r1",
		"master-1293-4d6d662-r1", "master-1294-d47b15f-r1", "master-1295-0ea696d-r1",
		"master-1297-56bf821-r1", "master-1298-20c6e04-r1", "master-1299-3972554-r1":
		return e.Variant == variant+"-"+strings.TrimSuffix(e.Version, "-r1")
	default:
		return false
	}
}

// Check the store-validated safetensors header only at catalog resolution.
// These original-format SD 1/2/XL checkpoints contain the text encoder,
// four-channel U-Net and both VAE directions. Exclude inpaint and pix2pix
// checkpoints, standalone diffusion weights and unrelated text snapshots.
func sdImageCheckpoint(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer func() { _ = f.Close() }()
	var n uint64
	if binary.Read(f, binary.LittleEndian, &n) != nil || n == 0 || n > 4<<20 {
		return false
	}
	var tensors map[string]struct {
		Shape []int `json:"shape"`
	}
	header := make([]byte, n)
	if _, err := io.ReadFull(f, header); err != nil || json.Unmarshal(header, &tensors) != nil {
		return false
	}
	input := tensors["model.diffusion_model.input_blocks.0.0.weight"].Shape
	if len(input) != 4 || input[1] != 4 ||
		len(tensors["first_stage_model.encoder.conv_in.weight"].Shape) != 4 ||
		len(tensors["first_stage_model.decoder.conv_out.weight"].Shape) != 4 {
		return false
	}
	return len(tensors["cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"].Shape) == 2 ||
		len(tensors["cond_stage_model.model.token_embedding.weight"].Shape) == 2 ||
		(len(tensors["conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight"].Shape) == 2 &&
			len(tensors["conditioner.embedders.1.model.token_embedding.weight"].Shape) == 2)
}
