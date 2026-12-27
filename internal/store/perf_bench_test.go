package store

import (
	"context"
	"fmt"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
)

func benchModelInventoryDoc(n int) ModelInventoryDoc {
	doc := NewModelInventoryDoc()
	for i := range n {
		members := []FileMember{
			{Role: "model", RelativePath: fmt.Sprintf("model-%03d-00001-of-00002.gguf", i), Size: 4 << 30, SHA256: fmt.Sprintf("%064x", i+1000)},
			{Role: "model", RelativePath: fmt.Sprintf("model-%03d-00002-of-00002.gguf", i), Size: 4 << 30, SHA256: fmt.Sprintf("%064x", i+2000)},
		}
		digest, err := ComputeSetDigest(members)
		if err != nil {
			panic(err)
		}
		doc.Sets[digest] = ModelSet{
			SetDigest: digest,
			Source:    fmt.Sprintf("hf:org/model-%03d:q4_k_m@main", i),
			Org:       "org",
			Repo:      fmt.Sprintf("model-%03d", i),
			Revision:  "0123456789abcdef0123456789abcdef01234567",
			Quant:     "Q4_K_M",
			Format:    "gguf",
			Origin:    OriginHub,
			BaseDir:   fmt.Sprintf("models/org/model-%03d/0123456789abcdef", i),
			Aliases:   []string{fmt.Sprintf("m-%03d", i)},
			Members:   members,
			Metadata: GGUFMetadata{
				Architecture:  "qwen2",
				ContextLength: 32768,
				LayerCount:    48,
			},
			VerifiedOrigin: "hf-metadata",
			CreatedAt:      "2026-01-01T00:00:00Z",
			LastUsedAt:     "2026-01-01T00:00:00Z",
		}
	}
	return doc
}

func BenchmarkCheckSchemaBytes(b *testing.B) {
	doc := benchModelInventoryDoc(50)
	data, err := MarshalCanonical(doc)
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(data)))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if err := CheckSchemaBytes(data); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkStoreReadModelInventory50(b *testing.B) {
	paths := config.PathsFromRoot(b.TempDir())
	mgr := NewManager(paths)
	ctx := context.Background()
	doc := benchModelInventoryDoc(50)
	if err := mgr.ModelInventory().Update(ctx, func(d *ModelInventoryDoc) error {
		*d = doc
		return nil
	}); err != nil {
		b.Fatal(err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		got, err := mgr.ModelInventory().Read(ctx)
		if err != nil || len(got.Sets) != 50 {
			b.Fatalf("read failed: %v", err)
		}
	}
}

func BenchmarkCanonicalOrder(b *testing.B) {
	ids := []StoreID{StoreEngineInventory, StoreModelInventory, StoreKnownRecipes, StoreEngineInventory, StoreDownloadableModels}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		got := CanonicalOrder(ids)
		if len(got) != 4 {
			b.Fatalf("got %d", len(got))
		}
	}
}
