package hwdetect

import (
	"context"
	"errors"
	"os/exec"
	"strings"
	"testing"
	"time"
)

const rtx3090Row = "0, NVIDIA GeForce RTX 3090, 570.124.04, 8.6, 24576, 20480, GPU-3d3e35e4-1c3a-9c27-30f4-16b67be9c4a2"

func TestProbeCUDASingleRTX3090(t *testing.T) {
	runner := newStubRunner(func(name string, args []string) ([]byte, []byte, error) {
		if name == "nvidia-smi" {
			return []byte(rtx3090Row + "\n"), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	info := ProbeCUDA(context.Background(), runner)
	if !info.Available || info.Confidence != ConfidenceVerified {
		t.Fatalf("available=%v confidence=%q, want true/verified", info.Available, info.Confidence)
	}
	if info.DriverVersion != "570.124.04" {
		t.Errorf("driver version = %q, want 570.124.04", info.DriverVersion)
	}
	if len(info.GPUs) != 1 {
		t.Fatalf("gpu count = %d, want 1", len(info.GPUs))
	}
	gpu := info.GPUs[0]
	if gpu.Index != 0 {
		t.Errorf("index = %d, want 0", gpu.Index)
	}
	if gpu.Name != "NVIDIA GeForce RTX 3090" {
		t.Errorf("name = %q", gpu.Name)
	}
	if gpu.ComputeCap != "8.6" {
		t.Errorf("compute cap = %q, want 8.6", gpu.ComputeCap)
	}
	if gpu.SM != "86" {
		t.Errorf("SM = %q, want 86", gpu.SM)
	}
	if gpu.TotalVRAMBytes != 24576*1024*1024 {
		t.Errorf("total VRAM = %d, want %d (MiB→bytes)", gpu.TotalVRAMBytes, 24576*1024*1024)
	}
	if gpu.FreeVRAMBytes != 20480*1024*1024 || !gpu.FreeVRAMKnown {
		t.Errorf("free VRAM = %d known=%v, want %d known=true", gpu.FreeVRAMBytes, gpu.FreeVRAMKnown, 20480*1024*1024)
	}
	if gpu.UUID != "GPU-3d3e35e4-1c3a-9c27-30f4-16b67be9c4a2" {
		t.Errorf("uuid = %q", gpu.UUID)
	}
	// Explicit argv, never a shell: exact program and arguments.
	call := runner.call(0)
	if call.Name != "nvidia-smi" {
		t.Fatalf("command = %q, want nvidia-smi", call.Name)
	}
	wantArgs := []string{
		"--query-gpu=index,name,driver_version,compute_cap,memory.total,memory.free,uuid",
		"--format=csv,noheader,nounits",
	}
	if len(call.Args) != len(wantArgs) {
		t.Fatalf("args = %q, want %q", call.Args, wantArgs)
	}
	for i := range wantArgs {
		if call.Args[i] != wantArgs[i] {
			t.Errorf("arg %d = %q, want %q", i, call.Args[i], wantArgs[i])
		}
	}
}

func TestProbeCUDAMultiGPU(t *testing.T) {
	const out = "0, NVIDIA GeForce RTX 3090, 570.124.04, 8.6, 24576, 20480, GPU-aaa\n" +
		"1, NVIDIA H100 80GB HBM3, 570.124.04, 9.0, 81559, 80000, GPU-bbb\n" +
		"2, NVIDIA GeForce RTX 4090, 570.124.04, 8.9, 24565, 24000, GPU-ccc\n"
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeCUDA(context.Background(), runner)
	if len(info.GPUs) != 3 {
		t.Fatalf("gpu count = %d, want 3", len(info.GPUs))
	}
	wantSM := []string{"86", "90", "89"}
	for i, want := range wantSM {
		if info.GPUs[i].SM != want {
			t.Errorf("gpu %d SM = %q, want %q", i, info.GPUs[i].SM, want)
		}
	}
	if info.DriverVersion != "570.124.04" {
		t.Errorf("driver version = %q", info.DriverVersion)
	}
	if info.GPUs[1].TotalVRAMBytes != 81559*1024*1024 {
		t.Errorf("H100 total VRAM = %d", info.GPUs[1].TotalVRAMBytes)
	}
}

func TestProbeCUDAFreeVRAMUnknown(t *testing.T) {
	const out = "0, NVIDIA A100-SXM4-40GB, 535.104.05, 8.0, 40960, [N/A], GPU-ddd\n"
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeCUDA(context.Background(), runner)
	if len(info.GPUs) != 1 {
		t.Fatalf("gpu count = %d, want 1", len(info.GPUs))
	}
	gpu := info.GPUs[0]
	if gpu.FreeVRAMKnown {
		t.Error("[N/A] free VRAM must not be reported as known")
	}
	if gpu.FreeVRAMBytes != 0 {
		t.Errorf("free VRAM = %d, want 0 when unknown", gpu.FreeVRAMBytes)
	}
	if gpu.TotalVRAMBytes != 40960*1024*1024 {
		t.Errorf("total VRAM = %d", gpu.TotalVRAMBytes)
	}
	if gpu.SM != "80" {
		t.Errorf("SM = %q, want 80", gpu.SM)
	}
}

func TestProbeCUDAComputeCapNA(t *testing.T) {
	const out = "0, Some Old Card, 470.82.01, [N/A], 8191, 4096, GPU-eee\n"
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeCUDA(context.Background(), runner)
	if len(info.GPUs) != 1 {
		t.Fatalf("gpu count = %d, want 1", len(info.GPUs))
	}
	if info.GPUs[0].SM != "" || info.GPUs[0].ComputeCap != "" {
		t.Errorf("SM/ComputeCap = %q/%q, want empty for [N/A]", info.GPUs[0].SM, info.GPUs[0].ComputeCap)
	}
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want verified (clean probe)", info.Confidence)
	}
}

func TestProbeCUDAMissingTool(t *testing.T) {
	// Nix sandbox: nvidia-smi absent. Unknown capability, never fabricated
	// absence, never fabricated support (ARCHITECTURE.md §8).
	runner := newNotFoundRunner()
	info := ProbeCUDA(context.Background(), runner)
	if info.Available {
		t.Error("available must be false when the tool is missing")
	}
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if len(info.GPUs) != 0 {
		t.Errorf("gpus = %v, want none", info.GPUs)
	}
	if !joinedNotesContain(info.Notes, "not found") || !joinedNotesContain(info.Notes, "unknown") {
		t.Errorf("notes must explain missing-tool-unknown, got %v", info.Notes)
	}
}

func TestProbeCUDAErrorExit(t *testing.T) {
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return nil, []byte("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."), errors.New("exit status 6")
	})
	info := ProbeCUDA(context.Background(), runner)
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q on error exit", info.Confidence, ConfidenceUnknown)
	}
	if info.Available {
		t.Error("available must be false on error exit")
	}
	if !joinedNotesContain(info.Notes, "failed") {
		t.Errorf("notes must record the failure, got %v", info.Notes)
	}
}

func TestProbeCUDADeadline(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	info := ProbeCUDA(ctx, blockingRunner{})
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "deadline") {
		t.Errorf("missing deadline note, got %v", info.Notes)
	}
}

func TestProbeCUDAMalformedRows(t *testing.T) {
	const out = "garbage-not-csv\n" +
		"0, NVIDIA GeForce RTX 3090, 570.124.04, 8.6, 24576, 20480, GPU-fff\n" +
		"short,row\n"
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeCUDA(context.Background(), runner)
	if len(info.GPUs) != 1 {
		t.Fatalf("gpu count = %d, want 1 (malformed rows skipped)", len(info.GPUs))
	}
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want verified", info.Confidence)
	}
	if !joinedNotesContain(info.Notes, "malformed") {
		t.Errorf("notes must mention skipped malformed rows, got %v", info.Notes)
	}
}

func TestProbeCUDAAllRowsMalformed(t *testing.T) {
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		return []byte("total garbage\nmore garbage\n"), nil, nil
	})
	info := ProbeCUDA(context.Background(), runner)
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want unknown when nothing parses", info.Confidence)
	}
	if info.Available {
		t.Error("available must be false when nothing parses")
	}
}

func TestNormalizeSM(t *testing.T) {
	cases := map[string]string{
		"8.6":   "86",
		"8.9":   "89",
		"9.0":   "90",
		"10.0":  "100",
		"12.1":  "121",
		"[N/A]": "",
		"":      "",
		"abc":   "",
		"8..6":  "",
		"8":     "",
		"8.":    "",
	}
	for in, want := range cases {
		if got := normalizeSM(in); got != want {
			t.Errorf("normalizeSM(%q) = %q, want %q", in, got, want)
		}
	}
}

const vulkanSummary = `==========
VULKANINFO
==========

Vulkan Instance Version: 1.3.280


Devices:
GPU0:
	apiVersion         = 1.3.280
	driverName         = NVIDIA
	driverInfo         = 560.35.03
	deviceName         = NVIDIA GeForce RTX 4090
	deviceType         = DISCRETE_GPU
GPU1:
	apiVersion         = 1.3.280
	driverName         = llvmpipe (LLVM 18.1.8, 256 bits)
	driverInfo         = llvmpipe (LLVM 18.1.8, 256 bits)
	deviceName         = llvmpipe (LLVM 18.1.8, 256 bits)
	deviceType         = CPU
`

func TestProbeVulkanDiscreteAndLLVMpipe(t *testing.T) {
	runner := newStubRunner(func(name string, args []string) ([]byte, []byte, error) {
		if name == "vulkaninfo" {
			return []byte(vulkanSummary), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	stat := fakeStat("/run/opengl-driver/lib/libvulkan.so.1") // NixOS loader path
	info := ProbeVulkan(context.Background(), runner, stat)
	if !info.Available || info.Confidence != ConfidenceVerified {
		t.Fatalf("available=%v confidence=%q, want true/verified", info.Available, info.Confidence)
	}
	if !info.LoaderPresent {
		t.Error("loader present must be true for the NixOS path")
	}
	if len(info.Devices) != 2 {
		t.Fatalf("device count = %d, want 2", len(info.Devices))
	}
	d0, d1 := info.Devices[0], info.Devices[1]
	if d0.Name != "NVIDIA GeForce RTX 4090" || d0.DeviceType != "DISCRETE_GPU" {
		t.Errorf("device 0 = %+v", d0)
	}
	if d0.APIVersion != "1.3.280" || d0.DriverInfo != "560.35.03" {
		t.Errorf("device 0 api/driver = %q/%q", d0.APIVersion, d0.DriverInfo)
	}
	if d1.DeviceType != "CPU" || !strings.Contains(d1.Name, "llvmpipe") {
		t.Errorf("device 1 = %+v, want llvmpipe CPU device", d1)
	}
	// Explicit argv.
	call := runner.call(0)
	if call.Name != "vulkaninfo" || len(call.Args) != 1 || call.Args[0] != "--summary" {
		t.Errorf("argv = %q %q, want vulkaninfo --summary", call.Name, call.Args)
	}
}

func TestProbeVulkanMissingTool(t *testing.T) {
	// Loader present but vulkaninfo absent: device capability unknown,
	// loader presence still recorded.
	runner := newNotFoundRunner()
	stat := fakeStat("/usr/lib/x86_64-linux-gnu/libvulkan.so.1")
	info := ProbeVulkan(context.Background(), runner, stat)
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.Available {
		t.Error("available must be false when the tool is missing")
	}
	if !info.LoaderPresent {
		t.Error("loader present must be true (Debian multiarch path)")
	}
	if !joinedNotesContain(info.Notes, "not found") {
		t.Errorf("notes must explain missing-tool-unknown, got %v", info.Notes)
	}
}

func TestProbeVulkanMissingLoaderAndTool(t *testing.T) {
	runner := newNotFoundRunner()
	info := ProbeVulkan(context.Background(), runner, fakeStat())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.LoaderPresent {
		t.Error("loader present must be false when no loader path exists")
	}
}

func TestProbeVulkanLoaderInferredFromSuccessfulRun(t *testing.T) {
	// 2I regression (Intel Arc B390 qualification on mavlap-x7): the NixOS
	// host keeps the Vulkan loader in a /nix/store path outside the static
	// path list (/run/opengl-driver/lib carries only ICD driver libraries),
	// yet vulkaninfo runs cleanly and enumerates the GPU. Its successful
	// execution proves the loader was loaded (direct DT_NEEDED), so
	// LoaderPresent must be true even when every stat path misses.
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		if name == "vulkaninfo" {
			return []byte(vulkanSummary), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	info := ProbeVulkan(context.Background(), runner, fakeStat()) // nothing on the static paths
	if !info.LoaderPresent {
		t.Error("loader present must be inferred true from a successful vulkaninfo run")
	}
	if !info.Available || info.Confidence != ConfidenceVerified {
		t.Errorf("available=%v confidence=%q, want true/verified", info.Available, info.Confidence)
	}
	if len(info.Devices) != 2 {
		t.Fatalf("device count = %d, want 2", len(info.Devices))
	}
}

func TestProbeVulkanLoaderInferredOnEmptyEnumeration(t *testing.T) {
	// Same inference on the verified-absence path: a clean run with zero
	// devices still loaded the loader, so LoaderPresent must be true while
	// device availability stays false.
	const out = "==========\nVULKANINFO\n==========\n\nVulkan Instance Version: 1.3.280\n\n\nDevices:\n"
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeVulkan(context.Background(), runner, fakeStat())
	if !info.LoaderPresent {
		t.Error("loader present must be inferred true even when zero devices enumerate")
	}
	if info.Available {
		t.Error("available must stay false with no devices")
	}
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
}

func TestProbeVulkanDeadline(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	info := ProbeVulkan(ctx, blockingRunner{}, fakeStat())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "deadline") {
		t.Errorf("missing deadline note, got %v", info.Notes)
	}
}

func TestProbeVulkanNoDevices(t *testing.T) {
	// Clean run, zero devices: verified absence (not unknown).
	const out = "==========\nVULKANINFO\n==========\n\nVulkan Instance Version: 1.3.280\n\n\nDevices:\n"
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeVulkan(context.Background(), runner, fakeStat())
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q (clean enumeration with no devices)", info.Confidence, ConfidenceVerified)
	}
	if info.Available {
		t.Error("available must be false with no devices")
	}
	if len(info.Devices) != 0 {
		t.Errorf("devices = %v, want none", info.Devices)
	}
}

func TestProbeVulkanErrorExit(t *testing.T) {
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return nil, []byte("ERROR_UNKNOWN: ..."), errors.New("exit status 1")
	})
	info := ProbeVulkan(context.Background(), runner, fakeStat())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q on error exit", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "failed") {
		t.Errorf("notes must record the failure, got %v", info.Notes)
	}
}

func TestParseVulkanSummaryIgnoresNonDeviceBlocks(t *testing.T) {
	const out = "Devices:\nGPU0:\n\tdeviceName = Only Name No Type\nSomeOtherLine: ignored\nGPU1:\n\tdeviceName = Real Device\n\tdeviceType = INTEGRATED_GPU\n"
	devices := parseVulkanSummary(out)
	if len(devices) != 2 {
		t.Fatalf("device count = %d, want 2", len(devices))
	}
	if devices[0].Name != "Only Name No Type" || devices[0].DeviceType != "" {
		t.Errorf("device 0 = %+v", devices[0])
	}
	if devices[1].Name != "Real Device" || devices[1].DeviceType != "INTEGRATED_GPU" {
		t.Errorf("device 1 = %+v", devices[1])
	}
}

func TestAcceleratorEvidence(t *testing.T) {
	runner := newStubRunner(func(name string, args []string) ([]byte, []byte, error) {
		switch name {
		case "rocminfo":
			return []byte("Name: CPU\n Name: gfx1100\n Name: gfx1100\n Name: amdgcn-amd-amdhsa--gfx1031\n Marketing Name: gfx1200\n"), nil, nil
		case "sycl-ls":
			return []byte("[level_zero:gpu][level_zero:0] Intel(R) Arc(TM) A770 Graphics\n"), nil, nil
		}
		return nil, nil, exec.ErrNotFound
	})
	s := Snapshot{HIP: probeAccelerators(t.Context(), runner, "rocminfo"), SYCL: probeAccelerators(t.Context(), runner, "sycl-ls")}
	if len(s.HIP.Targets) != 1 || len(s.SYCL.Targets) != 1 {
		t.Fatalf("unexpected probes: %+v %+v", s.HIP, s.SYCL)
	}
	copy := s.clone()
	copy.HIP.Targets[0] = "gfx1200"
	copy.SYCL.Targets[0] = "other"
	for backend, target := range map[string]string{"hip": "gfx1100", "sycl": "intel-arc"} {
		if ok, reason := s.CheckAccelerator(backend, []string{target}); !ok {
			t.Error(reason)
		}
		if ok, _ := copy.CheckAccelerator(backend, []string{target}); ok {
			t.Errorf("accepted wrong %s device", backend)
		}
	}
	for _, out := range []string{"[opencl:gpu] Intel Arc", "[level_zero:cpu] Intel Arc", "[level_zero:gpu] Intel graphics architecture", ""} {
		bad := newStubRunner(func(string, []string) ([]byte, []byte, error) { return []byte(out), nil, nil })
		if info := probeAccelerators(t.Context(), bad, "sycl-ls"); info.Confidence == ConfidenceVerified {
			t.Errorf("accepted %q", out)
		}
	}
}
