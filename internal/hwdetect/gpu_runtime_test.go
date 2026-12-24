package hwdetect

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestGPURuntimeRequirements(t *testing.T) {
	host := Snapshot{ROCM: ROCmInfo{GPUs: []ROCmGPU{{Name: "gfx1100"}}}, GPULibraries: slices.Concat(amd7, openssl3)}
	rocm := &store.ROCmInfo{RuntimeVersion: "7.2", GFXTargets: []string{"gfx1100"}}
	check := func() error { return host.CheckGPURuntime("prism-llama.cpp", "rocm", nil, nil, rocm) }
	if err := check(); err != nil {
		t.Fatal(err)
	}
	rocm.GFXTargets = []string{"gfx1201"}
	if err := check(); err == nil || !strings.Contains(err.Error(), "gfx1201") {
		t.Fatalf("wrong target: %v", err)
	}
	rocm.GFXTargets = nil
	host.GPULibraries = amd7
	if err := check(); err == nil || !strings.Contains(err.Error(), "libssl.so.3") {
		t.Fatalf("missing Prism OpenSSL: %v", err)
	}
	cuda := &store.CudaInfo{ToolkitVersion: "13.3"}
	host.GPULibraries = slices.Concat(openssl3, prismCUDA("12"))
	if err := host.CheckGPURuntime("prism-llama.cpp", "cuda", cuda, nil, nil); err == nil || !strings.Contains(err.Error(), "libcublas.so.13") {
		t.Fatalf("wrong CUDA major: %v", err)
	}
	if err := host.CheckGPURuntime("llama.cpp", "cuda", cuda, nil, nil); err != nil {
		t.Fatalf("bundled CUDA runtime: %v", err)
	}
	host.GPULibraries = slices.Concat(intelCommon, intel2025)
	if err := host.CheckGPURuntime("prism-llama.cpp", "sycl", nil, &store.SYCLInfo{RuntimeVersion: "2025.3.3"}, nil); err != nil {
		t.Fatal(err)
	}
	if err := host.CheckGPURuntime("llama.cpp", "sycl", nil, &store.SYCLInfo{RuntimeVersion: "2026.2"}, nil); err == nil || !strings.Contains(err.Error(), "libsycl.so.9") {
		t.Fatalf("wrong oneAPI runtime: %v", err)
	}
	// vLLM bundles its own pinned SYCL and ROCm runtime wheels inside site-packages.
	host.GPULibraries = nil
	if err := host.CheckGPURuntime("vllm", "sycl", nil, &store.SYCLInfo{RuntimeVersion: "2026.1.2"}, nil); err != nil {
		t.Fatalf("vllm bundled SYCL rejected: %v", err)
	}
	if err := host.CheckGPURuntime("vllm", "rocm", nil, nil, &store.ROCmInfo{RuntimeVersion: "10.0.0", GFXTargets: []string{"gfx1100"}}); err != nil {
		t.Fatalf("vllm bundled ROCm rejected: %v", err)
	}
	if err := host.CheckGPURuntime("vllm", "rocm", nil, nil, &store.ROCmInfo{RuntimeVersion: "10.0.0", GFXTargets: []string{"gfx942"}}); err == nil || !strings.Contains(err.Error(), "gfx942") {
		t.Fatalf("vllm mismatched ROCm GFXTargets accepted: %v", err)
	}
}

func TestProbeGPULibraries(t *testing.T) {
	runner := fakeRunnerFunc(func(_ context.Context, name string, args ...string) ([]byte, []byte, error) {
		if name != "ldconfig" || !slices.Equal(args, []string{"-p"}) {
			t.Fatalf("unexpected probe %s %v", name, args)
		}
		return []byte("libamdhip64.so.7 (libc6,x86-64) => /opt/rocm/lib/libamdhip64.so.7\nlibrocblas.so.5 (libc6) => /opt/rocm/lib/librocblas.so.5\n"), nil, nil
	})
	stat := fakeStat("/opt/rocm/lib/libamdhip64.so.7", "/opt/rocm/lib/librocblas.so.5", "/usr/lib64/libhipblas.so.3")
	got := probeGPULibraries(t.Context(), runner, stat, Snapshot{ROCM: ROCmInfo{Available: true}})
	if !slices.Equal(got, []string{"libamdhip64.so.7", "libhipblas.so.3"}) {
		t.Fatalf("unexpected libraries %v", got)
	}
}
