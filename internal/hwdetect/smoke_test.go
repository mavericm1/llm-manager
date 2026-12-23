package hwdetect

import (
	"bytes"
	"context"
	"os"
	"runtime"
	"testing"
)

// TestDetectLiveSmoke runs the real Prober against the real host. It must
// pass both inside the hermetic Nix build sandbox (no nvidia-smi, no
// vulkaninfo, minimal /proc) and on a real NixOS/Linux host with or
// without GPUs: no probe result is ever assumed, only invariants.
func TestDetectLiveSmoke(t *testing.T) {
	p := NewProber()
	snap, err := p.Detect(context.Background())
	if err != nil {
		t.Fatalf("Detect: %v", err)
	}
	if snap.OS != runtime.GOOS {
		t.Errorf("OS = %q, want %q", snap.OS, runtime.GOOS)
	}
	if snap.Arch != "x86_64" && snap.Arch != "aarch64" {
		t.Errorf("Arch = %q, want x86_64 or aarch64", snap.Arch)
	}
	if snap.CapturedAt.IsZero() {
		t.Error("CapturedAt is zero")
	}
	for name, c := range map[string]Confidence{
		"cpu":    snap.CPU.Confidence,
		"memory": snap.Memory.Confidence,
		"glibc":  snap.Glibc.Confidence,
		"cuda":   snap.CUDA.Confidence,
		"vulkan": snap.Vulkan.Confidence,
		"sycl":   snap.SYCL.Confidence,
		"rocm":   snap.ROCM.Confidence,
		"metal":  snap.Metal.Confidence,
	} {
		switch c {
		case ConfidenceVerified, ConfidenceInferred, ConfidenceUnknown:
		default:
			t.Errorf("%s confidence %q is not a valid Confidence", name, c)
		}
	}
	// GPUs are never assumed: only invariants when one is reported.
	if snap.CUDA.Available && len(snap.CUDA.GPUs) == 0 {
		t.Error("CUDA available but no GPUs parsed")
	}
	if snap.Vulkan.Available && len(snap.Vulkan.Devices) == 0 {
		t.Error("Vulkan available but no devices parsed")
	}
	if snap.SYCL.Available && len(snap.SYCL.Devices) == 0 {
		t.Error("SYCL available but no devices parsed")
	}
	if snap.ROCM.Available && len(snap.ROCM.GPUs) == 0 {
		t.Error("ROCm available but no GPUs parsed")
	}
	// A second Detect within TTL must be a cache hit (no panic, same
	// CapturedAt).
	again, err := p.Detect(context.Background())
	if err != nil {
		t.Fatalf("Detect (cached): %v", err)
	}
	if !again.CapturedAt.Equal(snap.CapturedAt) {
		t.Errorf("cached CapturedAt changed: %v vs %v", again.CapturedAt, snap.CapturedAt)
	}
}

// TestParseLiveProcFiles parses the real /proc files when they exist. The
// Nix build sandbox has a minimal /proc, so an unreadable or empty file is
// a skip, never a failure.
func TestParseLiveProcFiles(t *testing.T) {
	cpuData, err := os.ReadFile("/proc/cpuinfo")
	if err != nil || len(cpuData) == 0 {
		t.Skip("/proc/cpuinfo not available in this environment")
	}
	cpu := ParseCPUInfo(bytes.NewReader(cpuData))
	if cpu.Confidence != ConfidenceVerified {
		t.Errorf("live cpuinfo confidence = %q, want verified", cpu.Confidence)
	}
	if cpu.LogicalCores < 1 {
		t.Errorf("live logical cores = %d, want >= 1", cpu.LogicalCores)
	}
	if cpu.PhysicalCores < 1 {
		t.Errorf("live physical cores = %d, want >= 1", cpu.PhysicalCores)
	}

	memData, err := os.ReadFile("/proc/meminfo")
	if err != nil || len(memData) == 0 {
		t.Skip("/proc/meminfo not available in this environment")
	}
	mem := ParseMemInfo(bytes.NewReader(memData))
	if mem.Confidence != ConfidenceVerified {
		t.Errorf("live meminfo confidence = %q, want verified", mem.Confidence)
	}
	if mem.TotalBytes == 0 {
		t.Error("live MemTotal parsed as 0")
	}
}

// TestProbeLiveToolsNeverAssumed runs the real probes with the production
// ExecRunner. Whatever the environment (sandbox or GPU host), results must
// be well-formed: verified-with-evidence or unknown-with-notes.
func TestProbeLiveToolsNeverAssumed(t *testing.T) {
	runner := ExecRunner{Timeout: DefaultProbeTimeout}
	ctx := context.Background()

	cuda := ProbeCUDA(ctx, runner)
	switch cuda.Confidence {
	case ConfidenceVerified:
		if !cuda.Available || len(cuda.GPUs) == 0 {
			t.Error("verified CUDA must imply available GPUs")
		}
	case ConfidenceUnknown:
		if len(cuda.Notes) == 0 {
			t.Error("unknown CUDA must carry explanatory notes")
		}
	default:
		t.Errorf("unexpected CUDA confidence %q", cuda.Confidence)
	}

	vk := ProbeVulkan(ctx, runner, nil)
	switch vk.Confidence {
	case ConfidenceVerified:
		if vk.Available && len(vk.Devices) == 0 {
			t.Error("verified Vulkan with devices required when available")
		}
	case ConfidenceUnknown:
		if len(vk.Notes) == 0 {
			t.Error("unknown Vulkan must carry explanatory notes")
		}
	default:
		t.Errorf("unexpected Vulkan confidence %q", vk.Confidence)
	}

	sy := ProbeSYCL(ctx, runner, nil)
	switch sy.Confidence {
	case ConfidenceVerified:
		if sy.Available && len(sy.Devices) == 0 {
			t.Error("verified SYCL with devices required when available")
		}
	case ConfidenceUnknown:
		if len(sy.Notes) == 0 {
			t.Error("unknown SYCL must carry explanatory notes")
		}
	default:
		t.Errorf("unexpected SYCL confidence %q", sy.Confidence)
	}

	roc := ProbeROCm(ctx, runner, nil)
	switch roc.Confidence {
	case ConfidenceVerified:
		if roc.Available && len(roc.GPUs) == 0 {
			t.Error("verified ROCm with GPUs required when available")
		}
	case ConfidenceUnknown:
		if len(roc.Notes) == 0 {
			t.Error("unknown ROCm must carry explanatory notes")
		}
	default:
		t.Errorf("unexpected ROCm confidence %q", roc.Confidence)
	}

	glibc := ProbeGlibc(ctx, runner)
	if glibc.Confidence == ConfidenceVerified && glibc.Version == "" {
		t.Error("verified glibc must carry a version")
	}
}
