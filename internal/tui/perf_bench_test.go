package tui

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
)

func BenchmarkRenderTable(b *testing.B) {
	headers := []string{"MODEL", "STATUS", "ENGINE", "QUANT", "SIZE", "DETAILS"}
	rows := make([][]string, 60)
	for i := range rows {
		rows[i] = []string{
			fmt.Sprintf("unsloth/Qwen3-32B-Instruct-2507-GGUF-%02d", i),
			badge("ok", "ready"),
			"llama.cpp/prebuilt-cuda12",
			"Q4_K_M",
			"19.4 GiB",
			"ctx=32768 fa=on slots=4 gpu-layers=-1 vision=yes",
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out := renderTable(headers, rows, 12, 25, 110)
		if len(out) == 0 {
			b.Fatal("empty render")
		}
	}
}

func BenchmarkTruncateLine(b *testing.B) {
	line := badge("active", "NVIDIA GeForce RTX 4090 24.0 GiB VRAM") + " · " + strings.Repeat("status-detail-segment ", 10)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		out := truncateLine(line, 80)
		if len(out) == 0 {
			b.Fatal("empty truncate")
		}
	}
}

func BenchmarkBadgeAndPill(b *testing.B) {
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		_ = badge("ok", "ready")
		_ = badge("warn", "loading")
		_ = badge("err", "failed")
		_ = pill("server :8080", "ok")
		_ = pill("2 runs", "active")
	}
}

func BenchmarkReadLogTail(b *testing.B) {
	paths := config.PathsFromRoot(b.TempDir())
	if err := os.MkdirAll(paths.LogsDir(), 0o755); err != nil {
		b.Fatal(err)
	}
	line := "2026-12-26T04:00:00Z INFO llama-server slot 0 id 42 | eval time = 123.45 ms / 100 tokens (1.23 ms per token, 810.0 tokens per second)\n"
	content := strings.Repeat(line, 2000) // ~260 KiB
	if err := os.WriteFile(filepath.Join(paths.LogsDir(), "inst-bench.log"), []byte(content), 0o600); err != nil {
		b.Fatal(err)
	}
	svc, err := NewService(ServiceConfig{Paths: paths})
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(64 * 1024)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		got, err := svc.ReadLog("inst-bench", 64*1024)
		if err != nil || len(got) == 0 {
			b.Fatalf("ReadLog failed: %v", err)
		}
	}
}
