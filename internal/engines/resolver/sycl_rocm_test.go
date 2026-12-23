package resolver

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// syclArtifact is the prebuilt-sycl-fp16 candidate (official upstream SYCL
// release, prebuilt-upstream linkage, glibc floor 2.39).
func syclArtifact() store.RegistryArtifact {
	a := baseArtifact("llama.cpp", "prebuilt-sycl-fp16", "sycl")
	a.Mode = store.ModePrebuilt
	a.ExecutablePath = "llama-b13494/llama-server"
	return a
}

// rocmArtifact is the from-source rocm build candidate (driver-dependent,
// glibc floor 2.35).
func rocmArtifact() store.RegistryArtifact {
	a := baseArtifact("llama.cpp", "rocm", "rocm")
	return a
}

// TestResolve_SYCLArcHostSelection verifies a verified Intel Arc host
// selects the SYCL candidate with the advisory (FitUncertain) fit — sycl-ls
// does not report device VRAM, so only demonstrable impossibility rejects.
func TestResolve_SYCLArcHostSelection(t *testing.T) {
	host := withArcDevice(baseSnapshot())
	avx2, generic := cpuVariantArtifacts()
	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{syclArtifact(), avx2, generic}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "prebuilt-sycl-fp16" {
		t.Fatalf("selected = %+v, want prebuilt-sycl-fp16", dec.Selected)
	}
	if dec.Selected.Fit != FitUncertain {
		t.Errorf("selected fit = %q, want %q (advisory: no device VRAM reported)", dec.Selected.Fit, FitUncertain)
	}
	if !containsSub(dec.Selected.Notes, "sycl-ls does not report device VRAM") {
		t.Errorf("selection must carry the VRAM-advisory note, got %v", dec.Selected.Notes)
	}
	if len(dec.Rejections) != 0 {
		t.Errorf("rejections = %+v, want none", dec.Rejections)
	}
	if !containsSub(dec.HardwareEvidence, "Arc") {
		t.Errorf("HardwareEvidence must mention the SYCL device, got %v", dec.HardwareEvidence)
	}
}

// TestResolve_SYCLUnverifiedRejected verifies an unknown SYCL probe rejects
// the SYCL candidate with the unverified-probe reason (never assumed
// absent, never assumed present).
func TestResolve_SYCLUnverifiedRejected(t *testing.T) {
	host := baseSnapshot() // SYCL ConfidenceUnknown
	_, generic := cpuVariantArtifacts()
	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{syclArtifact(), generic}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Fatalf("selected = %+v, want cpu-generic", dec.Selected)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "prebuilt-sycl-fp16")
	if rej == nil {
		t.Fatalf("sycl candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if rej.Stage != StageCompatibility {
		t.Errorf("rejection stage = %q, want %q", rej.Stage, StageCompatibility)
	}
	if !strings.Contains(rej.Reason, "SYCL capability unverified") {
		t.Errorf("rejection reason = %q, want the unverified-probe reason", rej.Reason)
	}
}

// TestResolve_SYCLNoDevicesRejected verifies verified-but-absent SYCL
// (sycl-ls ran cleanly, no Level Zero GPU) rejects the candidate.
func TestResolve_SYCLNoDevicesRejected(t *testing.T) {
	host := baseSnapshot()
	host.SYCL = hwdetect.SYCLInfo{
		Available:     false,
		LoaderPresent: true,
		Confidence:    hwdetect.ConfidenceVerified,
	}
	_, generic := cpuVariantArtifacts()
	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{syclArtifact(), generic}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "prebuilt-sycl-fp16")
	if rej == nil {
		t.Fatalf("sycl candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if !strings.Contains(rej.Reason, "no verified SYCL") {
		t.Errorf("rejection reason = %q, want the no-device reason", rej.Reason)
	}
}

// TestResolve_SYCLLoaderMissingRejected verifies a host with SYCL devices
// but no Level Zero loader library rejects a loader-linked engine.
func TestResolve_SYCLLoaderMissingRejected(t *testing.T) {
	host := withArcDevice(baseSnapshot())
	host.SYCL.LoaderPresent = false
	_, generic := cpuVariantArtifacts()
	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{syclArtifact(), generic}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "prebuilt-sycl-fp16")
	if rej == nil {
		t.Fatalf("sycl candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if !strings.Contains(rej.Reason, "Level Zero loader") {
		t.Errorf("rejection reason = %q, want the loader-missing reason", rej.Reason)
	}
}

// TestResolve_SYCLWeightsExceedHostMemoryRejected verifies the only hard
// SYCL rejection: weights exceeding verified host RAM (FitImpossible). No
// candidate fits a 128 GiB model on a 64 GiB host, so Resolve errors — the
// rejection list still names the SYCL reason.
func TestResolve_SYCLWeightsExceedHostMemoryRejected(t *testing.T) {
	host := withArcDevice(baseSnapshot()) // 64 GiB RAM
	huge := modelSet(128, "llama", 80, 8, 128, 4096)
	_, generic := cpuVariantArtifacts()
	req := baseRequest(host, huge)
	req.Candidates = []store.RegistryArtifact{syclArtifact(), generic}

	dec, err := Resolve(req)
	if err == nil {
		t.Fatal("expected a no-compatible-engine error for a 128 GiB model on a 64 GiB host")
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "prebuilt-sycl-fp16")
	if rej == nil {
		t.Fatalf("sycl candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if rej.Stage != StageFeasibility {
		t.Errorf("rejection stage = %q, want %q", rej.Stage, StageFeasibility)
	}
	if !strings.Contains(rej.Reason, "exceed host memory") {
		t.Errorf("rejection reason = %q, want the host-memory reason", rej.Reason)
	}
	if !strings.Contains(rej.Reason, "no SYCL device VRAM") {
		t.Errorf("rejection reason = %q, want the no-VRAM qualifier", rej.Reason)
	}
}

// TestResolve_ROCMStrixHaloSelection verifies a verified AMD Strix Halo host
// selects the ROCm candidate with the advisory (FitUncertain) fit.
func TestResolve_ROCMStrixHaloSelection(t *testing.T) {
	host := withStrixHalo(baseSnapshot())
	avx2, generic := cpuVariantArtifacts()
	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{rocmArtifact(), avx2, generic}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "rocm" {
		t.Fatalf("selected = %+v, want rocm", dec.Selected)
	}
	if dec.Selected.Fit != FitUncertain {
		t.Errorf("selected fit = %q, want %q (advisory: no device VRAM reported)", dec.Selected.Fit, FitUncertain)
	}
	if !containsSub(dec.Selected.Notes, "device VRAM") {
		t.Errorf("selection must carry the VRAM-advisory note, got %v", dec.Selected.Notes)
	}
	if len(dec.Rejections) != 0 {
		t.Errorf("rejections = %+v, want none", dec.Rejections)
	}
	if !containsSub(dec.HardwareEvidence, "gfx1151") {
		t.Errorf("HardwareEvidence must mention the ROCm GPU, got %v", dec.HardwareEvidence)
	}
}

// TestResolve_ROCMNoKernelInterfaceRejected verifies a host where rocminfo
// enumerates GPUs but /dev/kfd is absent rejects the ROCm candidate (the
// ROCm user stack is inert without the kernel driver).
func TestResolve_ROCMNoKernelInterfaceRejected(t *testing.T) {
	host := withStrixHalo(baseSnapshot())
	host.ROCM.KernelInterfacePresent = false
	_, generic := cpuVariantArtifacts()
	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{rocmArtifact(), generic}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "rocm")
	if rej == nil {
		t.Fatalf("rocm candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if !strings.Contains(rej.Reason, "/dev/kfd") {
		t.Errorf("rejection reason = %q, want the kfd-missing reason", rej.Reason)
	}
}

// TestResolve_ROCMUnverifiedOnNonAMDHost verifies a non-AMD host (ROCm
// probe unknown) rejects the ROCm candidate and keeps the CPU fallback.
func TestResolve_ROCMUnverifiedOnNonAMDHost(t *testing.T) {
	host := baseSnapshot() // ROCm ConfidenceUnknown
	_, generic := cpuVariantArtifacts()
	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{rocmArtifact(), generic}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Fatalf("selected = %+v, want cpu-generic", dec.Selected)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "rocm")
	if rej == nil {
		t.Fatalf("rocm candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if !strings.Contains(rej.Reason, "ROCm capability unverified") {
		t.Errorf("rejection reason = %q, want the unverified-probe reason", rej.Reason)
	}
}

// TestResolve_ROCMWeightsExceedHostMemoryRejected verifies the only hard
// ROCm rejection: weights exceeding verified host RAM (FitImpossible). No
// candidate fits a 128 GiB model on a 64 GiB host, so Resolve errors — the
// rejection list still names the ROCm reason.
func TestResolve_ROCMWeightsExceedHostMemoryRejected(t *testing.T) {
	host := withStrixHalo(baseSnapshot()) // 64 GiB RAM
	huge := modelSet(128, "llama", 80, 8, 128, 4096)
	_, generic := cpuVariantArtifacts()
	req := baseRequest(host, huge)
	req.Candidates = []store.RegistryArtifact{rocmArtifact(), generic}

	dec, err := Resolve(req)
	if err == nil {
		t.Fatal("expected a no-compatible-engine error for a 128 GiB model on a 64 GiB host")
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "rocm")
	if rej == nil {
		t.Fatalf("rocm candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if rej.Stage != StageFeasibility {
		t.Errorf("rejection stage = %q, want %q", rej.Stage, StageFeasibility)
	}
	if !strings.Contains(rej.Reason, "exceed host memory") {
		t.Errorf("rejection reason = %q, want the host-memory reason", rej.Reason)
	}
	if !strings.Contains(rej.Reason, "no ROCm device VRAM") {
		t.Errorf("rejection reason = %q, want the no-VRAM qualifier", rej.Reason)
	}
}

func TestHIPAliasRechecksOfflineRequirements(t *testing.T) {
	a := rocmArtifact()
	a.ROCM.GFXTargets = []string{"gfx1151"}
	in := installRecord(a)
	in.Compatibility = &store.CompatibilitySummary{OS: a.OS, Arch: a.Arch, Linkage: a.Linkage, Backend: a.Backend, Formats: a.Formats, GlibcMin: a.GlibcMin, ROCM: a.ROCM}
	req := baseRequest(withStrixHalo(baseSnapshot()), smallModel())
	req.Backend = "hip"
	req.AuthorizesNewInstalls = false
	req.Inventory.Installs[in.Digest] = in
	dec, err := Resolve(req)
	if err != nil || dec.Selected == nil || dec.Selected.Artifact.Backend != "rocm" {
		t.Fatalf("offline HIP selection: %v %+v", err, dec)
	}
	req.Host.GPULibraries = nil
	if dec, err = Resolve(req); err == nil || len(dec.Rejections) == 0 || !strings.Contains(dec.Rejections[0].Reason, "libamdhip64.so.6") {
		t.Fatalf("missing HIP libraries: %v %+v", err, dec)
	}
}
