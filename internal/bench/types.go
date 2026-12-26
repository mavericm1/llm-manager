// Package bench implements the phase-2 benchmark harness (workstream 2C,
// ARCHITECTURE.md §8 "Later measurement loop" and §11 Phase 2 task 2C:
// "llama-bench and server measurements → comparable records keyed by
// workload and host").
//
// The package measures real end-to-end user-facing performance two ways:
//
//   - the server API (RunServerBenchmark): a deterministic streaming
//     /v1/chat/completions workload through any adapters.WorkloadLoader
//     (the 1M Supervisor in production, fake.Loader in tests), recording
//     cold load time, time to first token, prefill/generation throughput,
//     end-to-end latency and peak process memory;
//   - the optional llama-bench kernel runner (RunLlamaBench): the upstream
//     microbenchmark, parsed from its JSON output into the same comparable
//     record shape.
//
// Every measurement is keyed by a BenchmarkKey — model set digest, engine
// digest, executable digest, 2A profile fingerprint, host hardware
// fingerprint, driver version, prompt shape, batch size, protocol version
// and method — so results are only ever compared on matching hosts and
// matching workloads (ARCHITECTURE.md §8: "Compare only matching
// workloads"; phase 2 exit: "results can be traced to a workload and
// hardware fingerprint").
//
// Records persist under the XDG cache directory (<CacheDir>/benchmarks/,
// honoring XDG_CACHE_HOME via config.Paths.CacheHome) — never under
// ~/.local/state/llm-manager/, which stays strictly limited to the five
// frozen JSON state files (ARCHITECTURE.md §3). Benchmark records are
// regenerable disposable data: deleting the cache never harms models,
// engines or trust history.
//
// The package is stdlib-only plus the frozen internal contracts
// (adapters, hwdetect, profiles, store, config): zero new dependencies.
package bench

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// ProtocolVersion remains the protocol for llama-bench and signed community
// bundles. Their measurement and interchange contracts have not changed.
const ProtocolVersion = 1

// ServerProtocolVersion identifies local runs that reject in-band SSE errors.
// A v1 run may have produced a first token before failing, so a positive
// TTFT alone cannot establish that the response was valid.
const ServerProtocolVersion = 2

// SchemaVersion is the persisted record document schema version.
const SchemaVersion = 1

// Measurement methods (BenchmarkKey.Method).
const (
	// MethodServerAPI measures through the real server API: cold load,
	// TTFT, prefill/generation throughput and peak RSS of a supervised
	// engine process.
	MethodServerAPI = "server-api"
	// MethodLlamaBench measures upstream llama-bench kernel throughput.
	MethodLlamaBench = "llama-bench"
)

// fingerprintVersion tags the canonical hardware-fingerprint encoding.
// Bumping it changes every fingerprint, so records keyed by the old
// encoding are never compared with new ones.
const fingerprintVersion = "llmmgr-hwfp-v1"

// HardwareFingerprint returns the deterministic canonical 64-hex SHA-256
// identity of the host a measurement ran on: OS, architecture, CPU model
// and core count, the sorted set of enabled CPU feature flags, exact total
// system memory, the NVIDIA driver version plus the sorted (name, SM,
// total VRAM) GPU list, and the sorted Vulkan device list.
//
// Volatile probe state (free memory, availability/confidence flags,
// snapshot timestamps) is deliberately excluded: the fingerprint identifies
// the hardware, not the moment of probing. A driver update changes the
// fingerprint (measurements are only comparable across identical driver
// stacks). Missing probes yield the empty-section encoding — a host whose
// GPU probe failed fingerprints differently from a host with verified
// GPUs, which is the conservative behavior (never compare across unknowns).
func HardwareFingerprint(snap hwdetect.Snapshot) string {
	h := sha256.New()
	writeFPString(h, "ver", fingerprintVersion)
	writeFPString(h, "os", snap.OS)
	writeFPString(h, "arch", snap.Arch)
	writeFPString(h, "cpu", snap.CPU.ModelName)
	writeFPInt(h, "cores", int64(snap.CPU.LogicalCores))

	// Sorted enabled CPU feature flags (order-independent encoding).
	features := make([]string, 0, len(snap.CPU.Features))
	for name, enabled := range snap.CPU.Features {
		if enabled {
			features = append(features, name)
		}
	}
	sort.Strings(features)
	writeFPInt(h, "nfeat", int64(len(features)))
	for _, f := range features {
		writeFPString(h, "feat", f)
	}

	// Exact total system memory (MemTotal); AvailableBytes is excluded
	// because it is a changing snapshot.
	writeFPInt(h, "mem", int64(snap.Memory.TotalBytes))

	// CUDA: driver version plus the sorted (name, SM, total VRAM) GPU
	// identity list. Free VRAM is excluded (changing snapshot).
	writeFPString(h, "drv", snap.CUDA.DriverVersion)
	gpus := make([]hwdetect.CUDAGPU, len(snap.CUDA.GPUs))
	copy(gpus, snap.CUDA.GPUs)
	sort.Slice(gpus, func(i, j int) bool {
		if gpus[i].Name != gpus[j].Name {
			return gpus[i].Name < gpus[j].Name
		}
		if gpus[i].SM != gpus[j].SM {
			return gpus[i].SM < gpus[j].SM
		}
		return gpus[i].TotalVRAMBytes < gpus[j].TotalVRAMBytes
	})
	writeFPInt(h, "ngpu", int64(len(gpus)))
	for _, g := range gpus {
		writeFPString(h, "gpu", g.Name)
		writeFPString(h, "sm", g.SM)
		writeFPInt(h, "vram", int64(g.TotalVRAMBytes))
	}

	// Vulkan: the sorted device identity list.
	devices := make([]hwdetect.VulkanDevice, len(snap.Vulkan.Devices))
	copy(devices, snap.Vulkan.Devices)
	sort.Slice(devices, func(i, j int) bool {
		if devices[i].Name != devices[j].Name {
			return devices[i].Name < devices[j].Name
		}
		if devices[i].DeviceType != devices[j].DeviceType {
			return devices[i].DeviceType < devices[j].DeviceType
		}
		return devices[i].APIVersion < devices[j].APIVersion
	})
	writeFPInt(h, "nvk", int64(len(devices)))
	for _, d := range devices {
		writeFPString(h, "vk", d.Name)
		writeFPString(h, "vktype", d.DeviceType)
		writeFPString(h, "vkapi", d.APIVersion)
		writeFPString(h, "vkdrv", d.DriverInfo)
	}

	// Preserve existing keys on machines without these devices.
	var accelerators []string
	for _, d := range snap.SYCL.Devices {
		accelerators = append(accelerators, "sycl/"+d.Name+"/"+d.DriverVersion)
	}
	for _, g := range snap.ROCM.GPUs {
		accelerators = append(accelerators, "rocm/"+g.Name+"/"+g.MarketingName)
	}
	sort.Strings(accelerators)
	for _, device := range accelerators {
		writeFPString(h, "accelerator", device)
	}

	return hex.EncodeToString(h.Sum(nil))
}

// BenchmarkKey is the comparability key of one benchmark measurement
// (ARCHITECTURE.md §8: "Key results by model set digest, engine digest,
// driver and hardware fingerprint, plus profile, prompt shape, batch and
// benchmark protocol"). Two measurements are comparable only when their
// keys are identical.
type BenchmarkKey struct {
	// ModelSetDigest is the immutable model file set digest (the model
	// identity).
	ModelSetDigest string `json:"model_set_digest"`
	// EngineDigest is the engine package/install digest.
	EngineDigest string `json:"engine_digest"`
	// ExecutableSHA256 is the engine executable binary digest.
	ExecutableSHA256 string `json:"executable_sha256"`
	// ProfileFingerprint is the 2A normalized runtime profile
	// fingerprint (profiles.Fingerprint).
	ProfileFingerprint string `json:"profile_fingerprint"`
	// HardwareFingerprint is the host hardware fingerprint
	// (HardwareFingerprint).
	HardwareFingerprint string `json:"hardware_fingerprint"`
	// DriverVersion is the NVIDIA driver version ("" = no CUDA driver).
	DriverVersion string `json:"driver_version"`
	// PromptTokens is the synthetic prompt size in tokens.
	PromptTokens int `json:"prompt_tokens"`
	// GenTokens is the generation cap per completion.
	GenTokens int `json:"gen_tokens"`
	// BatchSize is the logical batch size (0 = engine default).
	BatchSize int `json:"batch_size"`
	// ProtocolVersion identifies the measurement protocol for this method.
	ProtocolVersion int `json:"protocol_version"`
	// Method is "server-api" or "llama-bench".
	Method string `json:"method"`
}

// KeyHash returns the deterministic canonical 64-hex SHA-256 of the key:
// every string field is length-prefixed and every integer is rendered
// decimal, so distinct keys can never collide and identical keys always
// hash identically across processes.
func (k BenchmarkKey) KeyHash() string {
	h := sha256.New()
	writeFPString(h, "set", k.ModelSetDigest)
	writeFPString(h, "engine", k.EngineDigest)
	writeFPString(h, "exe", k.ExecutableSHA256)
	writeFPString(h, "profile", k.ProfileFingerprint)
	writeFPString(h, "hw", k.HardwareFingerprint)
	writeFPString(h, "driver", k.DriverVersion)
	writeFPInt(h, "prompt", int64(k.PromptTokens))
	writeFPInt(h, "gen", int64(k.GenTokens))
	writeFPInt(h, "batch", int64(k.BatchSize))
	writeFPInt(h, "protocol", int64(k.ProtocolVersion))
	writeFPString(h, "method", k.Method)
	return hex.EncodeToString(h.Sum(nil))
}

// Metrics is one benchmark sample (or, in Record.Metrics, the median
// across samples).
type Metrics struct {
	// ColdLoadMs is the wall-clock duration of the cold engine start
	// (loader.Start until HealthReady); 0 for llama-bench records.
	ColdLoadMs float64 `json:"cold_load_ms"`
	// TTFTMs is the time to first token: request start until the first
	// non-empty SSE content delta; 0 for llama-bench records.
	TTFTMs float64 `json:"ttft_ms"`
	// PrefillTokensPerSec is prompt-processing throughput.
	PrefillTokensPerSec float64 `json:"prefill_tokens_per_sec"`
	// GenTokensPerSec is generation throughput.
	GenTokensPerSec float64 `json:"gen_tokens_per_sec"`
	// EndToEndMs is request start until "data: [DONE]"; 0 for
	// llama-bench records.
	EndToEndMs float64 `json:"end_to_end_ms"`
	// PromptTokensActual is the observed prompt token count (engine
	// timings when reported, else the requested synthetic size).
	PromptTokensActual int `json:"prompt_tokens_actual"`
	// GenTokensActual is the observed generated token count.
	GenTokensActual int `json:"gen_tokens_actual"`
	// PeakRSSBytes is the engine process peak resident set size
	// (/proc/<pid>/status VmHWM); 0 when unavailable.
	PeakRSSBytes uint64 `json:"peak_rss_bytes"`
	// PeakVRAMBytes is the best-effort advisory GPU memory figure
	// sampled via nvidia-smi while a CUDA-backend engine ran; 0 when
	// unavailable or on CPU backends.
	PeakVRAMBytes uint64 `json:"peak_vram_bytes"`
}

// Record is one persisted benchmark measurement: the key, the workload and
// engine identity, the per-run samples and their median metrics.
type Record struct {
	// Schema is the record schema version (1).
	Schema int `json:"schema"`
	// KeyHash is BenchmarkKey.KeyHash of Key.
	KeyHash string `json:"key_hash"`
	// Key is the comparability key.
	Key BenchmarkKey `json:"key"`
	// EngineName is the engine family identifier.
	EngineName string `json:"engine_name"`
	// EngineVariant is the engine variant slug.
	EngineVariant string `json:"engine_variant"`
	// EngineBackend is "cpu", "cuda", "vulkan" or "" (external).
	EngineBackend string `json:"engine_backend"`
	// EngineOrigin is "registry", "local-build" or "external".
	EngineOrigin string `json:"engine_origin"`
	// ModelRef is the user-facing model identity (org/repo[:quant]).
	ModelRef string `json:"model_ref"`
	// ProfileName is the named runtime profile label ("" = ad-hoc).
	ProfileName string `json:"profile_name"`
	// Options is the normalized runtime profile of the measurement.
	Options adapters.RuntimeOptions `json:"options"`
	// Runs is the number of measured iterations.
	Runs int `json:"runs"`
	// Metrics is the median across Samples.
	Metrics Metrics `json:"metrics"`
	// Samples are the individual measured runs (warmup excluded).
	Samples []Metrics `json:"samples"`
	// MeasuredAt is the RFC 3339 UTC timestamp of the measurement.
	MeasuredAt string `json:"measured_at"`
}

// rankable keeps historical measurements visible in bench list without
// reusing them in optimize or automatic engine selection.
func (r Record) rankable() bool {
	switch r.Key.Method {
	case MethodServerAPI:
		return r.Key.ProtocolVersion == ServerProtocolVersion && r.Metrics.TTFTMs > 0
	case MethodLlamaBench:
		return r.Key.ProtocolVersion == ProtocolVersion
	default:
		return false
	}
}

// writeFPString writes one length-prefixed canonical line: <key>=<len>:<raw>\n.
func writeFPString(h interface{ Write([]byte) (int, error) }, key, value string) {
	_, _ = fmt.Fprintf(h, "%s=%d:%s\n", key, len(value), value)
}

// writeFPInt writes one integer canonical line: <key>=<n>\n.
func writeFPInt(h interface{ Write([]byte) (int, error) }, key string, value int64) {
	_, _ = fmt.Fprintf(h, "%s=%d\n", key, value)
}

// medianFloat returns the median of values: the middle element for an odd
// count, the mean of the two middle elements for an even count. The input
// is not modified. An empty slice yields 0.
func medianFloat(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	s := make([]float64, len(values))
	copy(s, values)
	sort.Float64s(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// medianMetrics aggregates samples into the median record metrics: each
// field is medianed independently across the samples. An empty sample set
// yields the zero metrics.
func medianMetrics(samples []Metrics) Metrics {
	if len(samples) == 0 {
		return Metrics{}
	}
	extract := func(f func(Metrics) float64) []float64 {
		out := make([]float64, len(samples))
		for i, s := range samples {
			out[i] = f(s)
		}
		return out
	}
	toInt := func(v float64) int { return int(v) }
	toUint := func(v float64) uint64 { return uint64(v) }
	return Metrics{
		ColdLoadMs:          medianFloat(extract(func(m Metrics) float64 { return m.ColdLoadMs })),
		TTFTMs:              medianFloat(extract(func(m Metrics) float64 { return m.TTFTMs })),
		PrefillTokensPerSec: medianFloat(extract(func(m Metrics) float64 { return m.PrefillTokensPerSec })),
		GenTokensPerSec:     medianFloat(extract(func(m Metrics) float64 { return m.GenTokensPerSec })),
		EndToEndMs:          medianFloat(extract(func(m Metrics) float64 { return m.EndToEndMs })),
		PromptTokensActual:  toInt(medianFloat(extract(func(m Metrics) float64 { return float64(m.PromptTokensActual) }))),
		GenTokensActual:     toInt(medianFloat(extract(func(m Metrics) float64 { return float64(m.GenTokensActual) }))),
		PeakRSSBytes:        toUint(medianFloat(extract(func(m Metrics) float64 { return float64(m.PeakRSSBytes) }))),
		PeakVRAMBytes:       toUint(medianFloat(extract(func(m Metrics) float64 { return float64(m.PeakVRAMBytes) }))),
	}
}

// validate checks the key's shape invariants (used by the record builders
// and the store).
func (k BenchmarkKey) validate() error {
	if k.ModelSetDigest == "" {
		return fmt.Errorf("bench: benchmark key has empty model set digest")
	}
	if k.Method != MethodServerAPI && k.Method != MethodLlamaBench {
		return fmt.Errorf("bench: benchmark key method %q must be %q or %q", k.Method, MethodServerAPI, MethodLlamaBench)
	}
	if k.ProtocolVersion < 1 {
		return fmt.Errorf("bench: benchmark key protocol version %d must be >= 1", k.ProtocolVersion)
	}
	return nil
}

// String renders the key hash prefix for compact CLI output.
func (k BenchmarkKey) String() string {
	return strconv.Quote(k.Method) + "@" + k.KeyHash()[:12]
}
