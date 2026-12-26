package app

import (
	"errors"
	"fmt"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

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
