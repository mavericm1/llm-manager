package app

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestCatalogFailureRetainsLocalModelIdentity(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	svc.Prober.Runner = previewCPURunner{}
	m := items[0]
	set, err := svc.lookupCatalogModel(t.Context(), b.models, m.HFRef)
	if err != nil {
		t.Fatal(err)
	}
	check := func(name string, item store.DownloadableModel) {
		t.Helper()
		e := svc.ResolveCatalogEntry(t.Context(), b.models, item)
		if e.Provisioned || e.Verifying || e.ProvisionError == "" || e.Workload.ModelSet.SetDigest != set.SetDigest {
			t.Errorf("%s: failure %q, got digest %q, want %q", name, e.ProvisionError, e.Workload.ModelSet.SetDigest, set.SetDigest)
		}
	}
	check("missing explicit engine", m)
	m.EnginePolicy = "auto"
	check("no automatic candidate", m)
	m.RuntimeOptions = map[string]any{"context_size": "bad"}
	check("bad saved options", m)
	m.RuntimeOptions = nil
	b.activate(t, "b10")
	ready := svc.ResolveCatalogEntry(t.Context(), b.models, m)
	if !ready.Provisioned {
		t.Fatal(ready.ProvisionError)
	}
	if err := os.Remove(ready.Workload.Members[0].AbsPath); err != nil {
		t.Fatal(err)
	}
	check("missing managed member", m)
	m.HFRef = "local:absent"
	if got := svc.ResolveCatalogEntry(t.Context(), b.models, m); got.Provisioned || got.Workload.ModelSet.SetDigest != "" {
		t.Fatal("a missing inventory entry should not constrain another host's model")
	}
}

// Isolate inventory lookup from hardware probing and engine validation.
func BenchmarkCatalogMissingModels(b *testing.B) {
	paths := config.PathsFromRoot(b.TempDir())
	models := modelstore.NewManager(paths, store.NewManager(paths), nil, nil)
	if _, err := models.Import(b.Context(), "../../testdata/models/stories260K-f32.gguf", modelstore.ImportOptions{Copy: true}); err != nil {
		b.Fatal(err)
	}
	rows := make([]store.DownloadableModel, 64)
	for i := range rows {
		id := fmt.Sprintf("absent-%d", i)
		rows[i] = store.DownloadableModel{ID: id, HFRef: "local:" + id}
	}
	svc := &Service{}
	b.ReportAllocs()
	for b.Loop() {
		svc.ResolveCatalogBatch(b.Context(), models, rows)
	}
}

func TestCatalogInventorySnapshotLifetime(t *testing.T) {
	svc, backend, set := newTestExternalService(t)
	batch := svc.withBatch()
	lookup := func(s *Service) error {
		_, err := s.lookupCatalogModel(t.Context(), backend.models, set.SetDigest)
		return err
	}
	if err := lookup(batch); err != nil {
		t.Fatal(err)
	}
	if _, err := backend.models.Remove(t.Context(), set.SetDigest); err != nil {
		t.Fatal(err)
	}
	if err := lookup(batch); err != nil {
		t.Fatalf("batch lost its snapshot: %v", err)
	}
	for _, fresh := range []*Service{svc, svc.withBatch()} {
		if err := lookup(fresh); !errors.Is(err, modelstore.ErrModelNotFound) {
			t.Fatalf("stale snapshot: %v", err)
		}
	}
}
