package adapters

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

// workloadFixture is the testdata/runtime fixture envelope.
type workloadFixture struct {
	Schema               int      `json:"schema"`
	Workload             Workload `json:"workload"`
	ExpectedResidencyKey string   `json:"expected_residency_key"`
}

// TestFixtureWorkloadValid pins the frozen contract fixture: the fixture
// workload must validate, its residency key must equal the committed
// expected_residency_key (pinning the canonical key encoding), and the
// weights/mmproj helpers must resolve the split set and projector.
func TestFixtureWorkloadValid(t *testing.T) {
	data, err := os.ReadFile("../../../testdata/runtime/workload-valid.json")
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	var fx workloadFixture
	if err := json.Unmarshal(data, &fx); err != nil {
		t.Fatalf("decode fixture: %v", err)
	}
	if fx.Schema != 1 {
		t.Fatalf("fixture schema = %d, want 1", fx.Schema)
	}
	if fx.ExpectedResidencyKey == "" || strings.Contains(fx.ExpectedResidencyKey, "PENDING") {
		t.Fatal("fixture expected_residency_key is not populated")
	}

	w := fx.Workload
	if err := w.Validate(); err != nil {
		t.Fatalf("fixture workload must validate: %v", err)
	}

	got := w.ResidencyKey()
	if got != fx.ExpectedResidencyKey {
		t.Errorf("ResidencyKey() = %s, want %s (canonical encoding changed?)", got, fx.ExpectedResidencyKey)
	}
	if again := w.ResidencyKey(); again != got {
		t.Errorf("ResidencyKey() not deterministic: %s then %s", got, again)
	}
	if len(got) != 64 {
		t.Errorf("ResidencyKey() length = %d, want 64", len(got))
	}

	primary, err := w.PrimaryWeightsPath()
	if err != nil {
		t.Fatalf("PrimaryWeightsPath: %v", err)
	}
	if !strings.HasSuffix(primary, "Qwen3-8B-Q4_K_M-00001-of-00002.gguf") {
		t.Errorf("PrimaryWeightsPath() = %q, want the 00001-of-00002 first shard", primary)
	}
	mmproj, ok := w.MMProjPath()
	if !ok {
		t.Fatal("MMProjPath() = false, want true for vision fixture")
	}
	if !strings.HasSuffix(mmproj, "mmproj-Qwen3-8B-f16.gguf") {
		t.Errorf("MMProjPath() = %q, want the mmproj projector", mmproj)
	}
	if w.PublicModelID != "qwen3:8b" {
		t.Errorf("PublicModelID = %q, want qwen3:8b", w.PublicModelID)
	}
}
