package hwdetect

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

func TestCompareVersion(t *testing.T) {
	cases := []struct {
		have, need string
		want       int
	}{
		// glibc-style comparisons.
		{"2.35", "2.28", 1},
		{"2.28", "2.35", -1},
		{"2.35", "2.35", 0},
		// Numeric, never lexical: 2.9 < 2.10.
		{"2.9", "2.10", -1},
		{"2.10", "2.9", 1},
		{"2.100", "2.99", 1},
		// NVIDIA driver-style comparisons.
		{"550.54.15", "570.0", -1},
		{"570.124", "550.54", 1},
		{"570.124.04", "570.124.04", 0},
		// Right-padding makes "570.124" == "570.124.0", so "570.124.04"
		// (= .4) is greater — a driver still satisfies its minimum.
		{"570.124.04", "570.124", 1},
		// Right-zero padding.
		{"2.35", "2.35.0", 0},
		{"1.0", "1", 0},
		{"1", "1.0.0", 0},
	}
	for _, c := range cases {
		got, err := CompareVersion(c.have, c.need)
		if err != nil {
			t.Errorf("CompareVersion(%q, %q): unexpected error %v", c.have, c.need, err)
			continue
		}
		if got != c.want {
			t.Errorf("CompareVersion(%q, %q) = %d, want %d", c.have, c.need, got, c.want)
		}
	}
}

func TestCompareVersionErrors(t *testing.T) {
	cases := [][2]string{
		{"", "1.0"},
		{"1.0", ""},
		{"2.x", "1.0"},
		{"1.0", "1..0"},
		{"abc", "def"},
		{"1.0.0.0.0.0.0.0.0.0.x", "1"},
	}
	for _, c := range cases {
		if _, err := CompareVersion(c[0], c[1]); err == nil {
			t.Errorf("CompareVersion(%q, %q): expected error, got nil", c[0], c[1])
		}
	}
}

// newTestProber builds a Prober with deterministic clock, files and a
// not-found runner (sandbox-like: every external tool missing).
func newTestProber(t *testing.T, clk *fakeClock) (*Prober, *fakeRunner) {
	t.Helper()
	runner := newNotFoundRunner()
	readFile, stat := cannedProcFiles()
	p := &Prober{
		CacheTTL: 5 * time.Second,
		Clock:    clk.Now,
		ReadFile: readFile,
		Runner:   runner,
		Stat:     stat,
	}
	return p, runner
}

func TestProberDetectCachesWithinTTL(t *testing.T) {
	clk := newFakeClock()
	p, runner := newTestProber(t, clk)
	ctx := context.Background()

	snap1, err := p.Detect(ctx)
	if err != nil {
		t.Fatalf("Detect: %v", err)
	}
	callsAfterFirst := runner.callCount()
	if callsAfterFirst == 0 {
		t.Fatal("first Detect must probe")
	}
	if snap1.OS != "linux" {
		t.Errorf("OS = %q, want linux", snap1.OS)
	}
	if snap1.Arch != "x86_64" && snap1.Arch != "aarch64" {
		t.Errorf("Arch = %q, want x86_64 or aarch64", snap1.Arch)
	}
	if snap1.CPU.Confidence != ConfidenceVerified || snap1.Memory.Confidence != ConfidenceVerified {
		t.Errorf("cpu/memory confidence = %q/%q, want verified (canned /proc)", snap1.CPU.Confidence, snap1.Memory.Confidence)
	}
	if snap1.CPU.LogicalCores != 1 {
		t.Errorf("logical cores = %d, want 1 from canned cpuinfo", snap1.CPU.LogicalCores)
	}
	if !snap1.CPU.Features["avx2"] {
		t.Error("canned avx2 feature missing")
	}
	if !snap1.Vulkan.LoaderPresent {
		t.Error("canned NixOS loader path must be detected")
	}

	// Within TTL: served from cache, no new probe calls.
	clk.Advance(2 * time.Second)
	snap2, err := p.Detect(ctx)
	if err != nil {
		t.Fatalf("Detect (cached): %v", err)
	}
	if runner.callCount() != callsAfterFirst {
		t.Errorf("cache hit re-probed: calls %d → %d", callsAfterFirst, runner.callCount())
	}
	if !snap2.CapturedAt.Equal(snap1.CapturedAt) {
		t.Errorf("cached snapshot CapturedAt changed: %v vs %v", snap2.CapturedAt, snap1.CapturedAt)
	}

	// Expired: re-probe with a fresh CapturedAt.
	clk.Advance(4 * time.Second)
	snap3, err := p.Detect(ctx)
	if err != nil {
		t.Fatalf("Detect (expired): %v", err)
	}
	if runner.callCount() <= callsAfterFirst {
		t.Errorf("expired cache did not re-probe: calls still %d", runner.callCount())
	}
	if snap3.CapturedAt.Equal(snap1.CapturedAt) {
		t.Error("re-probed snapshot must carry a new CapturedAt")
	}
}

func TestProberDetectFreshBypassesCache(t *testing.T) {
	clk := newFakeClock()
	p, runner := newTestProber(t, clk)
	ctx := context.Background()

	if _, err := p.Detect(ctx); err != nil {
		t.Fatalf("Detect: %v", err)
	}
	calls := runner.callCount()

	// Still well within TTL, but DetectFresh must re-probe.
	clk.Advance(100 * time.Millisecond)
	snap, err := p.DetectFresh(ctx)
	if err != nil {
		t.Fatalf("DetectFresh: %v", err)
	}
	if runner.callCount() <= calls {
		t.Errorf("DetectFresh did not bypass the cache: calls %d → %d", calls, runner.callCount())
	}
	if snap.CapturedAt.Before(clk.Now()) {
		t.Errorf("DetectFresh CapturedAt %v before clock %v", snap.CapturedAt, clk.Now())
	}
}

func TestProberCacheDisabled(t *testing.T) {
	clk := newFakeClock()
	p, runner := newTestProber(t, clk)
	p.CacheTTL = -1 // disabled
	ctx := context.Background()

	if _, err := p.Detect(ctx); err != nil {
		t.Fatalf("Detect: %v", err)
	}
	calls := runner.callCount()
	if _, err := p.Detect(ctx); err != nil {
		t.Fatalf("Detect: %v", err)
	}
	if runner.callCount() <= calls {
		t.Errorf("disabled cache must re-probe every Detect: calls %d → %d", calls, runner.callCount())
	}
}

func TestCanceledProbeDoesNotPublishPartialHardware(t *testing.T) {
	for _, tc := range []struct {
		name string
		warm bool
	}{{"initial detection", false}, {"forced refresh", true}} {
		t.Run(tc.name, func(t *testing.T) {
			p, missing := newTestProber(t, newFakeClock())
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			probes, interrupt := 0, false
			p.Runner = fakeRunnerFunc(func(runCtx context.Context, name string, args ...string) ([]byte, []byte, error) {
				if name != "vulkaninfo" {
					return missing.Run(runCtx, name, args...)
				}
				probes++
				if interrupt {
					cancel()
					return nil, nil, runCtx.Err()
				}
				return []byte(vulkanSummary), nil, nil
			})
			detect := p.Detect
			if tc.warm {
				if _, err := p.Detect(t.Context()); err != nil {
					t.Fatal(err)
				}
				detect = p.DetectFresh
			}
			interrupt = true
			if _, err := detect(ctx); !errors.Is(err, context.Canceled) {
				t.Errorf("canceled probe returned %v", err)
			}
			interrupt = false
			snap, err := p.Detect(t.Context())
			if err != nil || !snap.Vulkan.Available || probes != 2 {
				t.Fatalf("next detection: Vulkan %+v, calls %d, error %v", snap.Vulkan, probes, err)
			}
		})
	}
}

func TestProberWaitersCanCancelAndInvalidateDuringVulkan(t *testing.T) {
	p, missing := newTestProber(t, newFakeClock())
	started, release := make(chan struct{}), make(chan struct{})
	calls := 0
	p.Runner = fakeRunnerFunc(func(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
		if name != "vulkaninfo" {
			return missing.Run(ctx, name, args...)
		}
		calls++
		if calls == 1 {
			close(started)
			<-release
			return nil, nil, context.DeadlineExceeded
		}
		return []byte(vulkanSummary), nil, nil
	})
	done := make(chan error, 1)
	go func() {
		_, err := p.Detect(t.Context())
		done <- err
	}()
	<-started
	waiters := make(chan error, 3)
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
	defer cancel()
	go func() { _, err := p.Detect(ctx); waiters <- err }()
	go func() { _, err := p.DetectFresh(ctx); waiters <- err }()
	go func() { p.InvalidateFailedVulkan(); waiters <- nil }()
	deadline := time.After(2 * time.Second)
	canceled := 0
	for range 3 {
		select {
		case err := <-waiters:
			if errors.Is(err, context.DeadlineExceeded) {
				canceled++
			}
		case <-deadline:
			close(release)
			t.Fatal("a canceled waiter or invalidation blocked behind vulkaninfo")
		}
	}
	close(release)
	if err := <-done; err != nil || canceled != 2 {
		t.Fatalf("original probe: %v, canceled waiters: %d", err, canceled)
	}
	if snap, err := p.Detect(t.Context()); err != nil || !snap.Vulkan.Available || calls != 2 {
		t.Fatalf("in-flight failure survived invalidation: %v, %+v, calls %d", err, snap.Vulkan, calls)
	}
}

func TestProberConcurrentFreshScansShareOneResult(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, missing := newTestProber(t, newFakeClock())
		release := make(chan struct{})
		calls := 0
		p.Runner = fakeRunnerFunc(func(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
			if name != "vulkaninfo" {
				return missing.Run(ctx, name, args...)
			}
			calls++
			<-release
			return []byte(vulkanSummary), nil, nil
		})
		var wg sync.WaitGroup
		for range 8 {
			wg.Go(func() {
				snap, err := p.DetectFresh(t.Context())
				if err != nil || !snap.Vulkan.Available {
					t.Errorf("fresh result: %v, %+v", err, snap.Vulkan)
					return
				}
				snap.Vulkan.Devices[0].Name = "mutated"
			})
		}
		synctest.Wait()
		close(release)
		wg.Wait()
		snap, err := p.Detect(t.Context())
		if err != nil || snap.Vulkan.Devices[0].Name == "mutated" || calls != 1 {
			t.Fatalf("shared probe: %v, %+v, calls %d", err, snap.Vulkan, calls)
		}
	})
}

func TestProberCanceledOwnerDoesNotCancelWaiter(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, missing := newTestProber(t, newFakeClock())
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		started := make(chan struct{})
		calls := 0
		p.Runner = fakeRunnerFunc(func(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
			if name != "vulkaninfo" {
				return missing.Run(ctx, name, args...)
			}
			calls++
			if calls == 1 {
				close(started)
				<-ctx.Done()
				return nil, nil, ctx.Err()
			}
			return []byte(vulkanSummary), nil, nil
		})
		done := make(chan error, 1)
		go func() { _, err := p.Detect(ctx); done <- err }()
		<-started
		waiter := make(chan Snapshot, 1)
		go func() { snap, _ := p.Detect(t.Context()); waiter <- snap }()
		synctest.Wait()
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatalf("probe owner: %v", err)
		}
		if snap := <-waiter; !snap.Vulkan.Available || calls != 2 {
			t.Fatalf("waiter got partial result: %+v, calls %d", snap.Vulkan, calls)
		}
	})
}

func TestProberPanickedOwnerReleasesWaiter(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p, _ := newTestProber(t, newFakeClock())
		read := p.ReadFile
		started, release := make(chan struct{}), make(chan struct{})
		calls := 0
		p.ReadFile = func(path string) ([]byte, error) {
			if path == "/proc/cpuinfo" {
				calls++
				if calls == 1 {
					close(started)
					<-release
					panic("probe interrupted")
				}
			}
			return read(path)
		}
		recovered := make(chan any, 1)
		go func() {
			defer func() { recovered <- recover() }()
			_, _ = p.DetectFresh(t.Context())
		}()
		<-started
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		waiter := make(chan error, 1)
		go func() { _, err := p.Detect(ctx); waiter <- err }()
		synctest.Wait()
		close(release)
		if got := <-recovered; got != "probe interrupted" {
			t.Fatalf("owner panic = %v", got)
		}
		if err := <-waiter; err != nil || calls != 2 {
			t.Fatalf("waiter did not retry: %v, scans %d", err, calls)
		}
		if snap, ok := p.Latest(); !ok || snap.OS != "linux" {
			t.Fatalf("retry did not publish a complete snapshot: %+v", snap)
		}
	})
}

func TestProberDefaultTTL(t *testing.T) {
	if DefaultCacheTTL != 10*time.Second {
		t.Errorf("DefaultCacheTTL = %v, want 10s", DefaultCacheTTL)
	}
	if DefaultProbeTimeout != 1500*time.Millisecond {
		t.Errorf("DefaultProbeTimeout = %v, want 1500ms", DefaultProbeTimeout)
	}
	p := NewProber()
	if p.cacheTTL() != DefaultCacheTTL {
		t.Errorf("zero-value cacheTTL = %v, want default", p.cacheTTL())
	}
	if p.probeTimeout() != DefaultProbeTimeout {
		t.Errorf("zero-value probeTimeout = %v, want default", p.probeTimeout())
	}
}

func TestVulkanProbeTimeout(t *testing.T) {
	p := NewProber()
	if p.vulkanRunner() != (ExecRunner{Timeout: 8 * time.Second}) || p.commandRunner() != (ExecRunner{Timeout: 1500 * time.Millisecond}) {
		t.Fatalf("unexpected defaults: Vulkan %+v, other tools %+v", p.vulkanRunner(), p.commandRunner())
	}
	p.ProbeTimeout = 90 * time.Millisecond
	if p.vulkanRunner() != (ExecRunner{Timeout: p.ProbeTimeout}) {
		t.Fatalf("explicit probe timeout ignored: %+v", p.vulkanRunner())
	}
	p.Runner = newNotFoundRunner()
	if p.vulkanRunner() != p.Runner {
		t.Fatal("custom runner ignored")
	}
}

func TestProberConcurrentDetectRace(t *testing.T) {
	clk := newFakeClock()
	p, runner := newTestProber(t, clk)
	ctx := context.Background()

	const goroutines = 16
	const iterations = 25
	var wg sync.WaitGroup
	errCh := make(chan error, goroutines*iterations)
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				var (
					snap Snapshot
					err  error
				)
				if (g+i)%7 == 0 {
					snap, err = p.DetectFresh(ctx)
				} else {
					snap, err = p.Detect(ctx)
				}
				if err != nil {
					errCh <- err
					return
				}
				if snap.OS != "linux" {
					errCh <- errors.New("bad OS")
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent Detect: %v", err)
	}
	if runner.callCount() == 0 {
		t.Error("no probes ran at all")
	}
	// Coalescing invariant, measured deterministically: with the fixed
	// clock every Detect within the TTL is a cache hit, so a burst of
	// cached Detect calls must add ZERO runner invocations — regardless of
	// how many commands one probe cycle runs (the count changes as
	// backends are added; the invariant does not). The concurrent phase
	// above exercises the contended path under -race.
	before := runner.callCount()
	for i := 0; i < 32; i++ {
		if _, err := p.Detect(ctx); err != nil {
			t.Fatalf("Detect: %v", err)
		}
	}
	if after := runner.callCount(); after != before {
		t.Errorf("cached Detect burst ran %d extra probes (before=%d after=%d); coalescing broken", after-before, before, after)
	}
}

func TestProberSnapshotIsolation(t *testing.T) {
	clk := newFakeClock()
	p, _ := newTestProber(t, clk)
	ctx := context.Background()
	snap, err := p.Detect(ctx)
	if err != nil {
		t.Fatalf("Detect: %v", err)
	}
	// Mutating the returned snapshot must not corrupt the cache.
	origNotes := len(snap.CUDA.Notes)
	snap.CPU.Features["avx2"] = false
	snap.CPU.ModelName = "tampered"
	snap.CUDA.Notes = append(snap.CUDA.Notes, "tampered")
	again, err := p.Detect(ctx)
	if err != nil {
		t.Fatalf("Detect: %v", err)
	}
	if !again.CPU.Features["avx2"] {
		t.Error("cached snapshot was corrupted through a returned reference")
	}
	if again.CPU.ModelName != "Test CPU Model" {
		t.Errorf("cached model name = %q, want the original", again.CPU.ModelName)
	}
	if len(again.CUDA.Notes) != origNotes {
		t.Errorf("cached CUDA notes corrupted: %v (was %d notes)", again.CUDA.Notes, origNotes)
	}
}

func TestNormalizeArch(t *testing.T) {
	cases := map[string]string{
		"amd64":   "x86_64",
		"arm64":   "aarch64",
		"riscv64": "riscv64",
	}
	for in, want := range cases {
		if got := normalizeArch(in); got != want {
			t.Errorf("normalizeArch(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestProberReadFailureDegradesToUnknown(t *testing.T) {
	clk := newFakeClock()
	p, _ := newTestProber(t, clk)
	p.ReadFile = func(string) ([]byte, error) {
		return nil, errors.New("permission denied")
	}
	snap, err := p.Detect(context.Background())
	if err != nil {
		t.Fatalf("Detect must not fail on unreadable /proc: %v", err)
	}
	if snap.CPU.Confidence != ConfidenceUnknown || snap.Memory.Confidence != ConfidenceUnknown {
		t.Errorf("cpu/memory confidence = %q/%q, want unknown", snap.CPU.Confidence, snap.Memory.Confidence)
	}
	if !joinedNotesContain(snap.CPU.Notes, "permission denied") {
		t.Errorf("cpu notes must record the read failure, got %v", snap.CPU.Notes)
	}
	if !strings.Contains(strings.Join(snap.Memory.Notes, "\n"), "permission denied") {
		t.Errorf("memory notes must record the read failure, got %v", snap.Memory.Notes)
	}
}
