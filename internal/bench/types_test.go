package bench

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// sampleSnapshot returns a deterministic hardware snapshot exercising
// every fingerprinted section (CPU, memory, CUDA, Vulkan).
func sampleSnapshot() hwdetect.Snapshot {
	return hwdetect.Snapshot{
		OS:   "linux",
		Arch: "x86_64",
		CPU: hwdetect.CPUInfo{
			ModelName:    "AMD Ryzen 9 5950X 16-Core Processor",
			LogicalCores: 16,
			Features: map[string]bool{
				"avx2":    true,
				"avx512f": true,
				"sse2":    true,
				"fma":     true,
			},
		},
		Memory: hwdetect.MemoryInfo{TotalBytes: 64 << 30},
		CUDA: hwdetect.CUDAInfo{
			Available:     true,
			DriverVersion: "570.124.04",
			GPUs: []hwdetect.CUDAGPU{
				{Name: "NVIDIA GeForce RTX 3090", SM: "86", TotalVRAMBytes: 24 << 30},
				{Name: "NVIDIA GeForce RTX 4090", SM: "89", TotalVRAMBytes: 24 << 30},
			},
		},
		Vulkan: hwdetect.VulkanInfo{
			Available: true,
			Devices: []hwdetect.VulkanDevice{{
				Name:       "NVIDIA GeForce RTX 3090",
				DeviceType: "DISCRETE_GPU",
				APIVersion: "1.3.290",
				DriverInfo: "NVIDIA driver 570.124.04",
			}},
		},
	}
}

// sampleKey returns a deterministic, valid benchmark key.
func sampleKey() BenchmarkKey {
	return BenchmarkKey{
		ModelSetDigest:      strings.Repeat("a", 64),
		EngineDigest:        strings.Repeat("b", 64),
		ExecutableSHA256:    strings.Repeat("c", 64),
		ProfileFingerprint:  strings.Repeat("d", 64),
		HardwareFingerprint: strings.Repeat("e", 64),
		DriverVersion:       "570.124.04",
		PromptTokens:        64,
		GenTokens:           32,
		BatchSize:           2048,
		ProtocolVersion:     ProtocolVersion,
		Method:              MethodServerAPI,
	}
}

func TestHardwareFingerprintDeterministic(t *testing.T) {
	snap := sampleSnapshot()
	fp1 := HardwareFingerprint(snap)
	fp2 := HardwareFingerprint(snap)
	if fp1 != fp2 {
		t.Errorf("HardwareFingerprint not deterministic: %s != %s", fp1, fp2)
	}
	if len(fp1) != 64 {
		t.Errorf("HardwareFingerprint length = %d, want 64", len(fp1))
	}
	if !isHex(fp1) {
		t.Errorf("HardwareFingerprint %q is not lowercase hex", fp1)
	}
}

func TestHardwareFingerprintGPUOrderIndependent(t *testing.T) {
	snap := sampleSnapshot()
	// Reversed GPU order must fingerprint identically (sorted encoding).
	reversed := sampleSnapshot()
	reversed.CUDA.GPUs = []hwdetect.CUDAGPU{
		reversed.CUDA.GPUs[1],
		reversed.CUDA.GPUs[0],
	}
	if HardwareFingerprint(snap) != HardwareFingerprint(reversed) {
		t.Error("GPU list order changes the hardware fingerprint; the encoding must sort GPUs")
	}
}

func TestHardwareFingerprintSensitivity(t *testing.T) {
	base := sampleSnapshot()
	baseFP := HardwareFingerprint(base)

	mutations := []struct {
		name   string
		mutate func(*hwdetect.Snapshot)
	}{
		{"os", func(s *hwdetect.Snapshot) { s.OS = "darwin" }},
		{"arch", func(s *hwdetect.Snapshot) { s.Arch = "aarch64" }},
		{"cpu model", func(s *hwdetect.Snapshot) { s.CPU.ModelName = "Intel Xeon E5-2680" }},
		{"logical cores", func(s *hwdetect.Snapshot) { s.CPU.LogicalCores = 8 }},
		{"feature flags", func(s *hwdetect.Snapshot) { s.CPU.Features["avx512f"] = false }},
		{"extra feature", func(s *hwdetect.Snapshot) { s.CPU.Features["amx_tile"] = true }},
		{"memory total", func(s *hwdetect.Snapshot) { s.Memory.TotalBytes = 32 << 30 }},
		{"driver version", func(s *hwdetect.Snapshot) { s.CUDA.DriverVersion = "550.120" }},
		{"gpu name", func(s *hwdetect.Snapshot) { s.CUDA.GPUs[0].Name = "NVIDIA A100" }},
		{"gpu sm", func(s *hwdetect.Snapshot) { s.CUDA.GPUs[0].SM = "80" }},
		{"gpu vram", func(s *hwdetect.Snapshot) { s.CUDA.GPUs[0].TotalVRAMBytes = 40 << 30 }},
		{"gpu count", func(s *hwdetect.Snapshot) { s.CUDA.GPUs = s.CUDA.GPUs[:1] }},
		{"hip target", func(s *hwdetect.Snapshot) { s.HIP.Targets = []string{"gfx1100"} }},
		{"sycl target", func(s *hwdetect.Snapshot) { s.SYCL.Targets = []string{"intel-arc"} }},
		{"vulkan device", func(s *hwdetect.Snapshot) { s.Vulkan.Devices[0].Name = "llvmpipe" }},
		{"vulkan api", func(s *hwdetect.Snapshot) { s.Vulkan.Devices[0].APIVersion = "1.3.280" }},
	}
	for _, m := range mutations {
		snap := sampleSnapshot()
		m.mutate(&snap)
		if got := HardwareFingerprint(snap); got == baseFP {
			t.Errorf("mutation %q did not change the hardware fingerprint", m.name)
		}
	}

	// Volatile probe state (free memory, availability flags, timestamps)
	// must NOT change the fingerprint: it identifies hardware, not the
	// probing moment.
	volatile := sampleSnapshot()
	volatile.Memory.AvailableBytes = 1 << 30
	volatile.Memory.FreeBytes = 512 << 20
	volatile.CUDA.GPUs[0].FreeVRAMBytes = 1 << 30
	volatile.CUDA.GPUs[0].FreeVRAMKnown = true
	volatile.CUDA.Confidence = hwdetect.ConfidenceUnknown
	volatile.Vulkan.Confidence = hwdetect.ConfidenceUnknown
	if HardwareFingerprint(volatile) != baseFP {
		t.Error("volatile probe state changed the hardware fingerprint; only hardware identity may be fingerprinted")
	}
}

func TestBenchmarkKeyKeyHashDeterministic(t *testing.T) {
	k := sampleKey()
	h1 := k.KeyHash()
	h2 := k.KeyHash()
	if h1 != h2 {
		t.Errorf("KeyHash not deterministic: %s != %s", h1, h2)
	}
	if len(h1) != 64 || !isHex(h1) {
		t.Errorf("KeyHash %q is not a 64-char lowercase hex digest", h1)
	}
}

func TestBenchmarkKeyKeyHashSensitivity(t *testing.T) {
	base := sampleKey()
	baseHash := base.KeyHash()

	mutations := []struct {
		name   string
		mutate func(*BenchmarkKey)
	}{
		{"model set digest", func(k *BenchmarkKey) { k.ModelSetDigest = strings.Repeat("f", 64) }},
		{"engine digest", func(k *BenchmarkKey) { k.EngineDigest = strings.Repeat("f", 64) }},
		{"executable sha", func(k *BenchmarkKey) { k.ExecutableSHA256 = strings.Repeat("f", 64) }},
		{"profile fingerprint", func(k *BenchmarkKey) { k.ProfileFingerprint = strings.Repeat("f", 64) }},
		{"hardware fingerprint", func(k *BenchmarkKey) { k.HardwareFingerprint = strings.Repeat("f", 64) }},
		{"driver version", func(k *BenchmarkKey) { k.DriverVersion = "550.120" }},
		{"prompt tokens", func(k *BenchmarkKey) { k.PromptTokens = 128 }},
		{"gen tokens", func(k *BenchmarkKey) { k.GenTokens = 64 }},
		{"batch size", func(k *BenchmarkKey) { k.BatchSize = 512 }},
		{"protocol version", func(k *BenchmarkKey) { k.ProtocolVersion = 2 }},
		{"method", func(k *BenchmarkKey) { k.Method = MethodLlamaBench }},
	}
	for _, m := range mutations {
		k := sampleKey()
		m.mutate(&k)
		if got := k.KeyHash(); got == baseHash {
			t.Errorf("mutation %q did not change the key hash", m.name)
		}
	}
}

func TestBenchmarkKeyValidate(t *testing.T) {
	if err := sampleKey().validate(); err != nil {
		t.Errorf("sampleKey().validate() = %v, want nil", err)
	}
	emptyDigest := sampleKey()
	emptyDigest.ModelSetDigest = ""
	if err := emptyDigest.validate(); err == nil {
		t.Error("validate() accepted an empty model set digest")
	}
	badMethod := sampleKey()
	badMethod.Method = "carrier-pigeon"
	if err := badMethod.validate(); err == nil {
		t.Error("validate() accepted an unknown method")
	}
	badProtocol := sampleKey()
	badProtocol.ProtocolVersion = 0
	if err := badProtocol.validate(); err == nil {
		t.Error("validate() accepted protocol version 0")
	}
}

func TestMedianMetrics(t *testing.T) {
	// Odd count: middle element.
	odd := []Metrics{
		{GenTokensPerSec: 1, ColdLoadMs: 300, TTFTMs: 9},
		{GenTokensPerSec: 3, ColdLoadMs: 100, TTFTMs: 3},
		{GenTokensPerSec: 2, ColdLoadMs: 200, TTFTMs: 6},
	}
	m := medianMetrics(odd)
	if m.GenTokensPerSec != 2 || m.ColdLoadMs != 200 || m.TTFTMs != 6 {
		t.Errorf("odd-count medians = %+v, want gen=2 cold=200 ttft=6", m)
	}

	// Even count: mean of the two middle elements.
	even := []Metrics{
		{GenTokensPerSec: 1},
		{GenTokensPerSec: 2},
		{GenTokensPerSec: 3},
		{GenTokensPerSec: 10},
	}
	m = medianMetrics(even)
	if m.GenTokensPerSec != 2.5 {
		t.Errorf("even-count median = %v, want 2.5", m.GenTokensPerSec)
	}

	// Empty input yields zero metrics.
	m = medianMetrics(nil)
	if m != (Metrics{}) {
		t.Errorf("medianMetrics(nil) = %+v, want zero metrics", m)
	}

	// Integer and byte fields median correctly.
	samples := []Metrics{
		{PromptTokensActual: 10, GenTokensActual: 100, PeakRSSBytes: 3000},
		{PromptTokensActual: 30, GenTokensActual: 300, PeakRSSBytes: 1000},
		{PromptTokensActual: 20, GenTokensActual: 200, PeakRSSBytes: 2000},
	}
	m = medianMetrics(samples)
	if m.PromptTokensActual != 20 || m.GenTokensActual != 200 || m.PeakRSSBytes != 2000 {
		t.Errorf("integer/byte medians = %+v, want 20/200/2000", m)
	}
}

// isHex reports whether s consists solely of lowercase hex digits.
func isHex(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
