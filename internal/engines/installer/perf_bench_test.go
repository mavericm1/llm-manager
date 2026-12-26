package installer

import (
	"archive/tar"
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/klauspost/compress/zstd"
	llmmanager "github.com/mavericm1/llm-manager"
)

func BenchmarkDiscoverEmbeddedRecipes(b *testing.B) {
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		entries, err := DiscoverRecipes(llmmanager.EmbeddedRecipes, "recipes")
		if err != nil || len(entries) == 0 {
			b.Fatalf("DiscoverRecipes failed: %v (%d)", err, len(entries))
		}
	}
}

func BenchmarkExtractTarZst(b *testing.B) {
	var raw bytes.Buffer
	zw, err := zstd.NewWriter(&raw)
	if err != nil {
		b.Fatal(err)
	}
	tw := tar.NewWriter(zw)
	payload := bytes.Repeat([]byte("ELF-binary-chunk-payload-0123456789abcdef"), 16*1024/41+1)[:16*1024]
	for i := range 32 {
		name := fmt.Sprintf("lib/libpart-%02d.so", i)
		if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0o644, Size: int64(len(payload)), Typeflag: tar.TypeReg}); err != nil {
			b.Fatal(err)
		}
		if _, err := tw.Write(payload); err != nil {
			b.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		b.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		b.Fatal(err)
	}
	archivePath := filepath.Join(b.TempDir(), "engine.tar.zst")
	if err := os.WriteFile(archivePath, raw.Bytes(), 0o644); err != nil {
		b.Fatal(err)
	}
	ctx := context.Background()
	b.SetBytes(int64(len(payload) * 32))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		dest := b.TempDir()
		if err := Extract(ctx, FormatTarZst, archivePath, dest, "", ExtractLimits{}); err != nil {
			b.Fatal(err)
		}
	}
}
