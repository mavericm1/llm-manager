package hwdetect

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Prober defaults (ARCHITECTURE.md §8: probes are cached briefly because
// they can cost 150–300 ms or more).
const (
	// DefaultCacheTTL is how long a snapshot is reused by Detect.
	DefaultCacheTTL = 10 * time.Second
)

// Prober produces bounded hardware snapshots with short-lived caching and
// safe coalescing of concurrent probes.
//
// All zero fields are valid; NewProber returns the documented defaults:
//
//   - CacheTTL: DefaultCacheTTL (10s). A negative CacheTTL disables cache
//     reads (every Detect re-probes).
//   - ProbeTimeout: DefaultProbeTimeout (1500 ms), except vulkaninfo
//     (DefaultVulkanProbeTimeout, 8s).
//   - Clock: time.Now.
//   - ReadFile: os.ReadFile.
//   - Runner: ExecRunner{Timeout: ProbeTimeout}.
//   - Stat: os.Stat.
//
// Concurrent callers share an in-flight scan and can stop waiting through
// their own contexts. Returned snapshots are deep copies.
type Prober struct {
	// CacheTTL is the cache lifetime of a snapshot (default 10s;
	// negative disables caching).
	CacheTTL time.Duration
	// ProbeTimeout, when positive, overrides all default tool deadlines.
	ProbeTimeout time.Duration
	// Clock supplies the current time (default time.Now); tests inject a
	// fake clock to exercise TTL expiry deterministically.
	Clock func() time.Time
	// ReadFile reads a snapshot input file (default os.ReadFile).
	ReadFile func(path string) ([]byte, error)
	// Runner runs external probe commands (default
	// ExecRunner{Timeout: ProbeTimeout}).
	Runner CommandRunner
	// Stat stats loader-library paths (default os.Stat).
	Stat StatFunc

	mu       sync.Mutex
	cached   *Snapshot
	cachedAt time.Time
	running  *probeRun
}

type probeRun struct {
	done              chan struct{}
	result            *Snapshot // immutable after done closes; nil means a waiter should retry
	retryFailedVulkan bool
}

// NewProber returns a Prober with the documented defaults.
func NewProber() *Prober { return &Prober{} }

// Latest returns the last complete snapshot for display, even after its
// TTL has expired. It never starts a scan. Use Detect for workload decisions.
func (p *Prober) Latest() (Snapshot, bool) {
	p.mu.Lock()
	snap := p.cached
	p.mu.Unlock()
	if snap == nil {
		return Snapshot{}, false
	}
	return snap.clone(), true
}

// InvalidateFailedVulkan lets an operator retry a failed probe immediately.
// Keep successful snapshots, including a verified absence of devices.
func (p *Prober) InvalidateFailedVulkan() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.cached != nil && p.cached.Vulkan.ProbeFailed() {
		p.cached = nil
	}
	if p.running != nil {
		// An older probe may not have reported its failure yet.
		p.running.retryFailedVulkan = true
	}
}

// ProbeFailed reports an inconclusive vulkaninfo invocation. A successful
// enumeration with no devices is a verified result.
func (v VulkanInfo) ProbeFailed() bool {
	return v.ProbeFailure != "" || v.ToolMissing
}

// Detect reuses a complete snapshot while it is within CacheTTL.
func (p *Prober) Detect(ctx context.Context) (Snapshot, error) {
	return p.detect(ctx, false)
}

// DetectFresh bypasses completed results but can join a running scan.
func (p *Prober) DetectFresh(ctx context.Context) (Snapshot, error) {
	return p.detect(ctx, true)
}

func (p *Prober) detect(ctx context.Context, fresh bool) (Snapshot, error) {
	for ctx.Err() == nil {
		p.mu.Lock()
		if run := p.running; run != nil {
			p.mu.Unlock()
			select {
			case <-ctx.Done():
			case <-run.done:
				if ctx.Err() == nil && run.result != nil {
					return run.result.clone(), nil
				}
			}
			continue
		}
		if !fresh && p.cached != nil {
			age := p.now().Sub(p.cachedAt)
			if age >= 0 && age < p.cacheTTL() {
				snap := p.cached
				p.mu.Unlock()
				return snap.clone(), nil
			}
		}
		run := &probeRun{done: make(chan struct{})}
		p.running = run
		p.mu.Unlock()

		if snap := p.runProbe(ctx, run); snap != nil {
			return snap.clone(), nil
		}
	}
	return Snapshot{}, fmt.Errorf("hwdetect: probe cancelled: %w", ctx.Err())
}

// Always release waiters, even if the owner panics. Only a completed
// scan can be published. A live waiter retries a canceled or aborted scan.
func (p *Prober) runProbe(ctx context.Context, run *probeRun) (result *Snapshot) {
	var completedAt time.Time
	defer func() {
		p.mu.Lock()
		if ctx.Err() != nil {
			result = nil
		}
		if result != nil {
			if run.retryFailedVulkan && result.Vulkan.ProbeFailed() {
				p.cached = nil
			} else {
				p.cached = result
				p.cachedAt = completedAt
				run.result = result
			}
		}
		p.running = nil
		close(run.done)
		p.mu.Unlock()
	}()
	snap := p.probe(ctx)
	completedAt = p.now()
	return &snap
}

// probe builds a fresh snapshot, recording file and tool errors as notes.
func (p *Prober) probe(ctx context.Context) Snapshot {
	useDarwin := runtime.GOOS == OSDarwin && p.ReadFile == nil
	osName := OSName
	if useDarwin {
		osName = OSDarwin
	}
	snap := Snapshot{
		OS:         osName,
		Arch:       normalizeArch(runtime.GOARCH),
		CapturedAt: p.now(),
	}
	runner := p.commandRunner()
	if useDarwin {
		var wg sync.WaitGroup
		wg.Add(3)
		go func() { defer wg.Done(); snap.CPU = ProbeDarwinCPU(ctx, runner) }()
		go func() { defer wg.Done(); snap.Memory = ProbeDarwinMemory(ctx, runner) }()
		go func() { defer wg.Done(); snap.Metal = ProbeMetal(ctx, runner) }()
		wg.Wait()
		snap.Glibc = GlibcInfo{Confidence: ConfidenceUnknown, Notes: []string{"glibc not applicable on darwin"}}
		snap.CUDA = CUDAInfo{Confidence: ConfidenceUnknown, Notes: []string{"CUDA not applicable on darwin"}}
		snap.Vulkan = VulkanInfo{Confidence: ConfidenceUnknown, Notes: []string{"Vulkan not probed on darwin"}}
		snap.SYCL = SYCLInfo{Confidence: ConfidenceUnknown, Notes: []string{"SYCL not applicable on darwin"}}
		snap.ROCM = ROCmInfo{Confidence: ConfidenceUnknown, Notes: []string{"ROCm not applicable on darwin"}}
		return snap
	}

	cpuData, err := p.readFile("/proc/cpuinfo")
	snap.CPU = ParseCPUInfo(bytes.NewReader(cpuData))
	if err != nil {
		snap.CPU.Notes = append(snap.CPU.Notes, fmt.Sprintf("read /proc/cpuinfo: %v", err))
	}

	memData, err := p.readFile("/proc/meminfo")
	snap.Memory = ParseMemInfo(bytes.NewReader(memData))
	if err != nil {
		snap.Memory.Notes = append(snap.Memory.Notes, fmt.Sprintf("read /proc/meminfo: %v", err))
	}

	stat := p.stat()
	var wg sync.WaitGroup
	wg.Add(5)
	go func() { defer wg.Done(); snap.Glibc = ProbeGlibc(ctx, runner) }()
	go func() { defer wg.Done(); snap.CUDA = ProbeCUDA(ctx, runner) }()
	go func() { defer wg.Done(); snap.Vulkan = ProbeVulkan(ctx, p.vulkanRunner(), stat) }()
	go func() { defer wg.Done(); snap.SYCL = ProbeSYCL(ctx, runner, stat) }()
	go func() { defer wg.Done(); snap.ROCM = ProbeROCm(ctx, runner, stat) }()
	wg.Wait()
	if snap.Arch == "x86_64" {
		snap.GPULibraries = probeGPULibraries(ctx, runner, stat, snap)
	}
	snap.Metal = MetalInfo{Confidence: ConfidenceUnknown, Notes: []string{"Metal not applicable on linux"}}
	return snap
}

func (p *Prober) now() time.Time {
	if p.Clock != nil {
		return p.Clock()
	}
	return time.Now()
}

func (p *Prober) readFile(path string) ([]byte, error) {
	if p.ReadFile != nil {
		return p.ReadFile(path)
	}
	return os.ReadFile(path)
}

func (p *Prober) stat() StatFunc {
	if p.Stat != nil {
		return p.Stat
	}
	return os.Stat
}

func (p *Prober) commandRunner() CommandRunner {
	if p.Runner != nil {
		return p.Runner
	}
	return ExecRunner{Timeout: p.probeTimeout()}
}

func (p *Prober) vulkanRunner() CommandRunner {
	if p.Runner != nil || p.ProbeTimeout > 0 {
		return p.commandRunner()
	}
	return ExecRunner{Timeout: DefaultVulkanProbeTimeout}
}

func (p *Prober) cacheTTL() time.Duration {
	switch {
	case p.CacheTTL > 0:
		return p.CacheTTL
	case p.CacheTTL < 0:
		return 0 // caching disabled: every Detect re-probes
	default:
		return DefaultCacheTTL
	}
}

func (p *Prober) probeTimeout() time.Duration {
	if p.ProbeTimeout > 0 {
		return p.ProbeTimeout
	}
	return DefaultProbeTimeout
}

// normalizeArch maps Go architecture names onto the normalized snapshot
// vocabulary (ARCHITECTURE.md §8 / store compatibility vocabulary):
// amd64 → "x86_64", arm64 → "aarch64". Other values pass through.
func normalizeArch(goarch string) string {
	switch goarch {
	case "amd64":
		return "x86_64"
	case "arm64":
		return "aarch64"
	default:
		return goarch
	}
}

// CompareVersion compares two dot-separated numeric versions component by
// component (numerically, never lexically: "2.9" < "2.10"). Shorter
// versions are zero-padded on the right, so "2.35" == "2.35.0". It returns
// -1 when have < need, 0 when equal, +1 when have > need. It is the shared
// comparison for glibc minimums ("2.35" vs "2.28") and NVIDIA driver
// minimums ("570.124" vs "550.54"), reused by the 1J selection resolver.
// Empty or non-numeric components are errors: versions are never guessed.
func CompareVersion(have, need string) (int, error) {
	haveParts, err := parseVersionParts(have, "have")
	if err != nil {
		return 0, err
	}
	needParts, err := parseVersionParts(need, "need")
	if err != nil {
		return 0, err
	}
	n := len(haveParts)
	if len(needParts) > n {
		n = len(needParts)
	}
	for i := 0; i < n; i++ {
		var h, nd uint64
		if i < len(haveParts) {
			h = haveParts[i]
		}
		if i < len(needParts) {
			nd = needParts[i]
		}
		if h < nd {
			return -1, nil
		}
		if h > nd {
			return 1, nil
		}
	}
	return 0, nil
}

// parseVersionParts splits a dot-separated version into numeric components.
func parseVersionParts(v, which string) ([]uint64, error) {
	if v == "" {
		return nil, fmt.Errorf("hwdetect: %s version is empty", which)
	}
	parts := strings.Split(v, ".")
	out := make([]uint64, 0, len(parts))
	for _, part := range parts {
		if part == "" {
			return nil, fmt.Errorf("hwdetect: %s version %q has an empty component", which, v)
		}
		n, err := strconv.ParseUint(part, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("hwdetect: %s version %q has non-numeric component %q", which, v, part)
		}
		out = append(out, n)
	}
	return out, nil
}
