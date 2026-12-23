package hwdetect

import (
	"context"
	"errors"
	"os/exec"
	"testing"
	"time"
)

// syclLsArcHost is a realistic "sycl-ls" enumeration from an Intel Arc host:
// one Level Zero GPU device plus non-Level-Zero backend lines (OpenCL, CUDA)
// that the SYCL probe must ignore (llama.cpp's SYCL backend runs exclusively
// on [ext_oneapi_level_zero:gpu:N] devices).
const syclLsArcHost = `[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Arc(TM) Graphics 1.3.30931.37 [1.3.30931]
[opencl:gpu:0] Intel(R) OpenCL Graphics, Intel(R) Arc(TM) Graphics OpenCL 3.0 (Build 0)
[cuda:gpu:0] NVIDIA CUDA, NVIDIA GeForce RTX 3090
`

func TestProbeSYCLArcHost(t *testing.T) {
	runner := newStubRunner(func(name string, args []string) ([]byte, []byte, error) {
		if name == "sycl-ls" {
			return []byte(syclLsArcHost), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	stat := fakeStat("/run/opengl-driver/lib/libze_loader.so.1") // NixOS loader path
	info := ProbeSYCL(context.Background(), runner, stat)
	if !info.Available || info.Confidence != ConfidenceVerified {
		t.Fatalf("available=%v confidence=%q, want true/verified", info.Available, info.Confidence)
	}
	if !info.LoaderPresent {
		t.Error("loader present must be true for the NixOS path")
	}
	if len(info.Devices) != 1 {
		t.Fatalf("device count = %d, want 1 (OpenCL/CUDA lines must be ignored)", len(info.Devices))
	}
	d := info.Devices[0]
	if d.Backend != "ext_oneapi_level_zero" || d.Type != "gpu" || d.Index != 0 {
		t.Errorf("device 0 backend/type/index = %q/%q/%d", d.Backend, d.Type, d.Index)
	}
	if d.Name != "Intel(R) Arc(TM) Graphics" {
		t.Errorf("device 0 name = %q, want %q", d.Name, "Intel(R) Arc(TM) Graphics")
	}
	if d.DriverVersion != "1.3.30931" {
		t.Errorf("device 0 driver version = %q, want %q", d.DriverVersion, "1.3.30931")
	}
	// Explicit argv, no shell.
	call := runner.call(0)
	if call.Name != "sycl-ls" || len(call.Args) != 0 {
		t.Errorf("argv = %q %q, want sycl-ls with no args", call.Name, call.Args)
	}
}

func TestProbeSYCLMissingTool(t *testing.T) {
	// Loader present but sycl-ls absent: device capability unknown (a
	// missing tool never proves absent hardware), loader presence still
	// recorded.
	runner := newNotFoundRunner()
	stat := fakeStat("/usr/lib/x86_64-linux-gnu/libze_loader.so.1")
	info := ProbeSYCL(context.Background(), runner, stat)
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

func TestProbeSYCLMissingLoaderAndTool(t *testing.T) {
	runner := newNotFoundRunner()
	info := ProbeSYCL(context.Background(), runner, fakeStat())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.LoaderPresent {
		t.Error("loader present must be false when no loader path exists")
	}
}

func TestProbeSYCLLoaderInferredFromSuccessfulRun(t *testing.T) {
	// The NixOS host may keep libze_loader.so.1 in a /nix/store path
	// outside the static list; a clean sycl-ls run that enumerates Level
	// Zero GPU devices proves the loader + driver stack functional, so
	// LoaderPresent must be true even when every stat path misses.
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		if name == "sycl-ls" {
			return []byte(syclLsArcHost), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	info := ProbeSYCL(context.Background(), runner, fakeStat())
	if !info.LoaderPresent {
		t.Error("loader present must be inferred true from a successful sycl-ls run")
	}
	if !info.Available || info.Confidence != ConfidenceVerified {
		t.Errorf("available=%v confidence=%q, want true/verified", info.Available, info.Confidence)
	}
}

func TestProbeSYCLNoDevicesVerifiedAbsence(t *testing.T) {
	// A clean run that enumerates only non-Level-Zero backends (or nothing
	// at all) is verified absence: ConfidenceVerified, Available false.
	const out = "[opencl:gpu:0] Intel(R) OpenCL Graphics, Intel(R) UHD Graphics OpenCL 3.0 (Build 0)\n"
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeSYCL(context.Background(), runner, fakeStat())
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
	if info.Available {
		t.Error("available must be false with no Level Zero GPU devices")
	}
	if len(info.Devices) != 0 {
		t.Errorf("devices = %+v, want none", info.Devices)
	}
	if !joinedNotesContain(info.Notes, "no Level Zero GPU devices") {
		t.Errorf("notes must record the clean-empty enumeration, got %v", info.Notes)
	}
}

func TestProbeSYCLUnifiedRuntimeFormat(t *testing.T) {
	// oneAPI 2025+ runtimes emit the unified-runtime layout
	// "[level_zero:gpu][level_zero:0] ..." (verbatim sample from llama.cpp
	// docs/backend/SYCL.md). The probe must parse it — missing it would
	// report a false verified absence on current hosts.
	const out = `[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Arc(TM) A770 Graphics 12.55.8 [1.3.29735+27]
[level_zero:gpu][level_zero:1] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) UHD Graphics 730 12.2.0 [1.3.29735+27]
[opencl:cpu][opencl:0] Intel(R) OpenCL, 13th Gen Intel(R) Core(TM) i5-13400 OpenCL 3.0 (Build 0) [2025.20.8.0.06_160000]
[opencl:gpu][opencl:1] Intel(R) OpenCL Graphics, Intel(R) Arc(TM) A770 Graphics OpenCL 3.0 NEO  [24.39.31294]
`
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return []byte(out), nil, nil
	})
	info := ProbeSYCL(context.Background(), runner, fakeStat())
	if !info.Available || info.Confidence != ConfidenceVerified {
		t.Fatalf("available=%v confidence=%q, want true/verified", info.Available, info.Confidence)
	}
	if len(info.Devices) != 2 {
		t.Fatalf("device count = %d, want 2 (OpenCL lines must be ignored)", len(info.Devices))
	}
	d0, d1 := info.Devices[0], info.Devices[1]
	if d0.Backend != "level_zero" || d0.Type != "gpu" || d0.Index != 0 {
		t.Errorf("device 0 backend/type/index = %q/%q/%d", d0.Backend, d0.Type, d0.Index)
	}
	if d0.Name != "Intel(R) Arc(TM) A770 Graphics" || d0.DriverVersion != "1.3.29735+27" {
		t.Errorf("device 0 name/driver = %q/%q", d0.Name, d0.DriverVersion)
	}
	if d1.Name != "Intel(R) UHD Graphics 730" || d1.Index != 1 {
		t.Errorf("device 1 = %+v", d1)
	}
}

func TestProbeSYCLDeadline(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	info := ProbeSYCL(ctx, blockingRunner{}, fakeStat())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.Available {
		t.Error("available must be false on deadline exceeded")
	}
	if !joinedNotesContain(info.Notes, "deadline exceeded") {
		t.Errorf("notes must record the deadline, got %v", info.Notes)
	}
}

func TestProbeSYCLErrorExit(t *testing.T) {
	runner := newStubRunner(func(string, []string) ([]byte, []byte, error) {
		return nil, []byte("ZE result: error loading loader"), errors.New("exit status 1")
	})
	info := ProbeSYCL(context.Background(), runner, fakeStat("/usr/lib64/libze_loader.so.1"))
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "sycl-ls failed") {
		t.Errorf("notes must record the failing exit, got %v", info.Notes)
	}
}

func TestParseSYCLLsIgnoresMalformedAndNonGPULines(t *testing.T) {
	const out = `not a device line
[ext_oneapi_level_zero:cpu:0] some cpu device
[host:host:0] SYCL host platform, SYCL host device 1.2 [1.2]
[broken
[ext_oneapi_level_zero:gpu:x] bad index
[level_zero:cpu][level_zero:0] unified cpu device
[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Arc(TM) Graphics 1.3.30931.37 [1.3.30931]
`
	devices := parseSYCLLs(out)
	if len(devices) != 1 {
		t.Fatalf("device count = %d, want 1", len(devices))
	}
	if devices[0].Index != 0 || devices[0].Name != "Intel(R) Arc(TM) Graphics" {
		t.Errorf("device = %+v", devices[0])
	}
}

func TestParseSYCLDeviceRestUnparsable(t *testing.T) {
	// No trailing bracket group, no comma separator, no numeric tail: the
	// remainder is kept verbatim as the name (versions are never guessed).
	name, drv := parseSYCLDeviceRest("Weird Device Without Versions")
	if name != "Weird Device Without Versions" || drv != "" {
		t.Errorf("name=%q drv=%q, want verbatim/empty", name, drv)
	}
}

func TestIsNumericVersionToken(t *testing.T) {
	for _, s := range []string{"1.3.30931.37", "2.0", "15.0"} {
		if !isNumericVersionToken(s) {
			t.Errorf("isNumericVersionToken(%q) = false, want true", s)
		}
	}
	// "15" has no dot: a plain integer word, not a version token (kept as
	// part of the device name).
	for _, s := range []string{"", "15", "Graphics", "1.3-beta"} {
		if isNumericVersionToken(s) {
			t.Errorf("isNumericVersionToken(%q) = true, want false", s)
		}
	}
}
