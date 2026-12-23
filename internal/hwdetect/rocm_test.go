package hwdetect

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// rocminfoStrixHalo is a realistic "rocminfo" enumeration from an AMD Strix
// Halo host (Ryzen AI Max+ 395, gfx1151 iGPU) with one CPU agent that the
// probe must drop. Structure follows the real tool output.
const rocminfoStrixHalo = `rocminfo version 6.4.4
ROCk module is loaded
=====================
HSA System Attributes
=====================
Runtime Version:         1.17
System Memory Size:      16384 MB

==========
  Agent 1
==========
  Name:                    gfx1151
  Uuid:                    GPU-0123456789abcdef
  Marketing Name:          AMD Radeon(TM) 8060S Graphics
  Vendor Name:             AMD
  Feature:                 KERNEL_DISPATCH
  Profile:                 BASE_PROFILE
  Node:                    1
  Device Type:             GPU
  Cache Info:
    L1:                      32(0x20) KB
  ISA Info:
    ISA 1
      Name: amdgcn-amd-amdhsa--gfx1151

==========
  Agent 2
==========
  Name:                    AMD EPYC
  Uuid:                    CPU-abcdef0123456789
  Vendor Name:             AMD
  Feature:                 KERNEL_DISPATCH
  Node:                    0
  Device Type:             CPU
`

func TestProbeROCmStrixHalo(t *testing.T) {
	runner := newStubRunner(func(name string, args []string) ([]byte, []byte, error) {
		if name == "rocminfo" {
			return []byte(rocminfoStrixHalo), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	stat := fakeStat("/dev/kfd", "/usr/lib/x86_64-linux-gnu/libamdhip64.so.6")
	info := ProbeROCm(context.Background(), runner, stat)
	if !info.Available || info.Confidence != ConfidenceVerified {
		t.Fatalf("available=%v confidence=%q, want true/verified", info.Available, info.Confidence)
	}
	if !info.KernelInterfacePresent {
		t.Error("/dev/kfd must be recorded present")
	}
	if !info.RuntimePresent {
		t.Error("HIP runtime library must be recorded present")
	}
	if len(info.GPUs) != 1 {
		t.Fatalf("GPU count = %d, want 1 (CPU agents must be dropped)", len(info.GPUs))
	}
	gpu := info.GPUs[0]
	if gpu.Name != "gfx1151" {
		t.Errorf("GPU name = %q, want gfx1151", gpu.Name)
	}
	if gpu.MarketingName != "AMD Radeon(TM) 8060S Graphics" {
		t.Errorf("marketing name = %q", gpu.MarketingName)
	}
	// Explicit argv, no shell.
	call := runner.call(0)
	if call.Name != "rocminfo" || len(call.Args) != 0 {
		t.Errorf("argv = %q %q, want rocminfo with no args", call.Name, call.Args)
	}
}

func TestProbeROCmMissingTool(t *testing.T) {
	// kfd + runtime present but rocminfo absent: capability unknown (a
	// missing tool never proves absent hardware); stat facts still recorded.
	runner := newNotFoundRunner()
	stat := fakeStat("/dev/kfd", "/opt/rocm/lib/libamdhip64.so.7")
	info := ProbeROCm(context.Background(), runner, stat)
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.Available {
		t.Error("available must be false when the tool is missing")
	}
	if !info.KernelInterfacePresent || !info.RuntimePresent {
		t.Error("kernel interface + runtime presence must still be recorded")
	}
	if !joinedNotesContain(info.Notes, "not found") {
		t.Errorf("notes must explain missing-tool-unknown, got %v", info.Notes)
	}
}

func TestProbeROCmNoKernelInterface(t *testing.T) {
	// rocminfo exits 0 printing only "ROCk module is NOT loaded" and no
	// agents when the kfd kernel driver is absent (verified 2026-12-19).
	// That is verified absence of ROCm capability, with the reason noted.
	const out = "rocminfo version 6.4.4\nROCk module is NOT loaded\n"
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeROCm(context.Background(), runner, fakeStat("/usr/lib/x86_64-linux-gnu/libamdhip64.so.6"))
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
	if info.Available {
		t.Error("available must be false without the kernel interface")
	}
	if info.KernelInterfacePresent {
		t.Error("kernel interface must be false when /dev/kfd is absent")
	}
	if !info.RuntimePresent {
		t.Error("runtime present must be true (library path exists)")
	}
	if !joinedNotesContain(info.Notes, "/dev/kfd is absent") {
		t.Errorf("notes must record the missing kfd interface, got %v", info.Notes)
	}
}

func TestProbeROCmKfdPresentButNoAgents(t *testing.T) {
	// kfd present, clean run, zero GPU agents: the host simply has no
	// ROCm-capable GPU — verified absence with the "ran cleanly" note.
	const out = "rocminfo version 6.4.4\nROCk module is loaded\n=====================\nHSA System Attributes\n=====================\n"
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeROCm(context.Background(), runner, fakeStat("/dev/kfd"))
	if info.Confidence != ConfidenceVerified || info.Available {
		t.Errorf("confidence=%q available=%v, want verified/false", info.Confidence, info.Available)
	}
	if !info.KernelInterfacePresent {
		t.Error("kernel interface must be present")
	}
	if !joinedNotesContain(info.Notes, "ran cleanly but enumerated no GPU agents") {
		t.Errorf("notes must record the clean-empty enumeration, got %v", info.Notes)
	}
}

func TestProbeROCmDeadline(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	info := ProbeROCm(ctx, blockingRunner{}, fakeStat())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "deadline exceeded") {
		t.Errorf("notes must record the deadline, got %v", info.Notes)
	}
}

func TestProbeROCmErrorExit(t *testing.T) {
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return nil, []byte("Segmentation fault"), errors.New("exit status 139")
	})
	info := ProbeROCm(context.Background(), runner, fakeStat())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "rocminfo failed") {
		t.Errorf("notes must record the failing exit, got %v", info.Notes)
	}
}

func TestParseROCmInfoBoundAndMissingMarketingName(t *testing.T) {
	// The GPU count is bounded at maxGPUsReported; agents without a
	// Marketing Name keep an empty string (never guessed).
	var b strings.Builder
	for i := 0; i < maxGPUsReported+4; i++ {
		fmt.Fprintf(&b, "Agent %d\n  Name: gfx115%d\n  Device Type: GPU\n", i, i%10)
	}
	gpus := parseROCmInfo(b.String())
	if len(gpus) != maxGPUsReported {
		t.Fatalf("GPU count = %d, want the %d bound", len(gpus), maxGPUsReported)
	}
	if gpus[0].MarketingName != "" {
		t.Errorf("marketing name = %q, want empty", gpus[0].MarketingName)
	}
}

func TestParseROCmInfoDropsCPUAndNamelessAgents(t *testing.T) {
	const out = `Agent 1
  Name: AMD EPYC
  Device Type: CPU
Agent 2
  Device Type: GPU
Agent 3
  Name: gfx1103
  Marketing Name: AMD Radeon(TM) 880M Graphics
  Device Type: GPU
`
	gpus := parseROCmInfo(out)
	if len(gpus) != 1 {
		t.Fatalf("GPU count = %d, want 1", len(gpus))
	}
	if gpus[0].Name != "gfx1103" || gpus[0].MarketingName != "AMD Radeon(TM) 880M Graphics" {
		t.Errorf("GPU = %+v", gpus[0])
	}
}
