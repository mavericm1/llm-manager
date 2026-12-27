package bench

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file is the workstream 2D gate for the optimizer: comparable
// ranking (all four goals, dedup, strict filtering, deterministic
// tie-breaks) and RunOptimize (cache reuse vs --force, failure isolation)
// against the fake loader.

// dig returns the deterministic 64-hex SHA-256 of s.
func dig(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

// testHardware is a fixed host snapshot for the ranking tests.
func testHardware() hwdetect.Snapshot {
	return hwdetect.Snapshot{OS: "linux", Arch: "x86_64"}
}

// testRecord builds a comparable server-API record with the given
// identity and metrics.
func testRecord(t *testing.T, engineSeed, profileSeed, measuredAt string, m Metrics) Record {
	t.Helper()
	key := BenchmarkKey{
		ModelSetDigest:      dig("model"),
		EngineDigest:        dig(engineSeed),
		ExecutableSHA256:    dig(engineSeed + "/exe"),
		ProfileFingerprint:  dig(profileSeed),
		HardwareFingerprint: HardwareFingerprint(testHardware()),
		PromptTokens:        32,
		GenTokens:           32,
		ProtocolVersion:     ServerProtocolVersion,
		Method:              MethodServerAPI,
	}
	return Record{
		Schema:     SchemaVersion,
		KeyHash:    key.KeyHash(),
		Key:        key,
		EngineName: "llama.cpp",
		Metrics:    m,
		MeasuredAt: measuredAt,
	}
}

// TestParseGoal verifies the goal vocabulary.
func TestParseGoal(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want Goal
	}{
		{"", GoalBalanced},
		{"balanced", GoalBalanced},
		{" throughput ", GoalThroughput},
		{"latency", GoalLatency},
		{"MEMORY", GoalMemory},
	} {
		got, err := ParseGoal(tc.in)
		if err != nil {
			t.Errorf("ParseGoal(%q): %v", tc.in, err)
			continue
		}
		if got != tc.want {
			t.Errorf("ParseGoal(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if _, err := ParseGoal("speed"); err == nil {
		t.Error("ParseGoal(\"speed\") must fail loudly")
	}
}

// TestRankComparableThroughput verifies the throughput goal ranks by
// generation tokens/s with prefill as the secondary key, and that the
// reason cites the measured figures and fingerprints.
func TestRankComparableThroughput(t *testing.T) {
	slow := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 100, PrefillTokensPerSec: 500, TTFTMs: 1, EndToEndMs: 2})
	fast := testRecord(t, "engine-b", "prof-b", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 400, PrefillTokensPerSec: 900, TTFTMs: 5, EndToEndMs: 9})
	ranked := RankComparable([]Record{slow, fast}, CompareFilter{}, GoalThroughput)
	if len(ranked) != 2 {
		t.Fatalf("ranked = %d, want 2", len(ranked))
	}
	if ranked[0].Record.Key.EngineDigest != fast.Key.EngineDigest || ranked[0].Rank != 1 {
		t.Errorf("top = %s (rank %d), want the 400 tok/s engine", ranked[0].Record.Key.EngineDigest[:12], ranked[0].Rank)
	}
	if ranked[1].Rank != 2 {
		t.Errorf("second rank = %d, want 2", ranked[1].Rank)
	}
	for _, want := range []string{"400.0 gen tok/s", "900.0 prefill tok/s", "TTFT 5.0 ms", "hw=", "profile=", "model="} {
		if !strings.Contains(ranked[0].Reason, want) {
			t.Errorf("reason %q lacks %q", ranked[0].Reason, want)
		}
	}
	if ranked[0].Score <= 0 || ranked[0].Score > 1 {
		t.Errorf("top score = %v, want (0,1]", ranked[0].Score)
	}
}

// TestRankComparableLatency verifies the latency goal ranks by the lowest
// TTFT with end-to-end as the secondary key.
func TestRankComparableLatency(t *testing.T) {
	a := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 10, TTFTMs: 50, EndToEndMs: 60})
	b := testRecord(t, "engine-b", "prof-b", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 90, TTFTMs: 2, EndToEndMs: 80})
	c := testRecord(t, "engine-c", "prof-c", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 90, TTFTMs: 2, EndToEndMs: 3})
	ranked := RankComparable([]Record{a, b, c}, CompareFilter{}, GoalLatency)
	if len(ranked) != 3 {
		t.Fatalf("ranked = %d, want 3", len(ranked))
	}
	want := []string{dig("engine-c"), dig("engine-b"), dig("engine-a")}
	for i, w := range want {
		if ranked[i].Record.Key.EngineDigest != w {
			t.Errorf("rank %d = %s, want %s", i+1, ranked[i].Record.Key.EngineDigest[:12], w[:12])
		}
	}
}

// TestRankComparableMemory verifies the memory goal ranks by the lowest
// peak memory among records with positive throughput only, and ranks
// unmeasured memory (0) behind measured records.
func TestRankComparableMemory(t *testing.T) {
	hog := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 100, PeakRSSBytes: 8 << 30, TTFTMs: 1})
	slim := testRecord(t, "engine-b", "prof-b", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 100, PeakRSSBytes: 1 << 30, TTFTMs: 1})
	unmeasured := testRecord(t, "engine-d", "prof-d", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 200, PeakRSSBytes: 0, PeakVRAMBytes: 0, TTFTMs: 0.5})
	stalled := testRecord(t, "engine-c", "prof-c", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 0, PrefillTokensPerSec: 0, PeakRSSBytes: 1, TTFTMs: 1})
	ranked := RankComparable([]Record{unmeasured, hog, slim, stalled}, CompareFilter{}, GoalMemory)
	if len(ranked) != 3 {
		t.Fatalf("ranked = %d, want 3 (the stalled record must be excluded)", len(ranked))
	}
	want := []string{slim.Key.EngineDigest, hog.Key.EngineDigest, unmeasured.Key.EngineDigest}
	for i, w := range want {
		if ranked[i].Record.Key.EngineDigest != w {
			t.Errorf("rank %d = %s, want %s", i+1, ranked[i].Record.Key.EngineDigest[:12], w[:12])
		}
	}
	if !strings.Contains(ranked[0].Reason, "peak RSS 1024.0 MiB") {
		t.Errorf("reason %q must cite the peak RSS in MiB", ranked[0].Reason)
	}
}

// TestRankComparableBalanced verifies the balanced composite prefers a
// record that is both fast and responsive.
func TestRankComparableBalanced(t *testing.T) {
	// fastButSluggish: high throughput, terrible latency and memory.
	fastButSluggish := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 400, PrefillTokensPerSec: 900, TTFTMs: 500, EndToEndMs: 900, PeakRSSBytes: 8 << 30})
	// balancedPick: decent throughput, great latency, low memory.
	balancedPick := testRecord(t, "engine-b", "prof-b", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 200, PrefillTokensPerSec: 500, TTFTMs: 2, EndToEndMs: 5, PeakRSSBytes: 1 << 30})
	ranked := RankComparable([]Record{fastButSluggish, balancedPick}, CompareFilter{}, GoalBalanced)
	if len(ranked) != 2 {
		t.Fatalf("ranked = %d, want 2", len(ranked))
	}
	if ranked[0].Record.Key.EngineDigest != balancedPick.Key.EngineDigest {
		t.Errorf("balanced top = %s, want the balanced pick", ranked[0].Record.Key.EngineDigest[:12])
	}
}

// TestRankComparableDedupLatest verifies dedup by
// (EngineDigest, ProfileFingerprint) keeps the latest MeasuredAt.
func TestRankComparableDedupLatest(t *testing.T) {
	old := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 10, TTFTMs: 1})
	newer := testRecord(t, "engine-a", "prof-a", "2026-06-01T00:00:00Z", Metrics{GenTokensPerSec: 999, TTFTMs: 1})
	other := testRecord(t, "engine-b", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 50, TTFTMs: 1})
	ranked := RankComparable([]Record{old, newer, other}, CompareFilter{}, GoalThroughput)
	if len(ranked) != 2 {
		t.Fatalf("ranked = %d, want 2 (deduped)", len(ranked))
	}
	if ranked[0].Record.Metrics.GenTokensPerSec != 999 {
		t.Errorf("top gen = %v, want the 999 tok/s newer duplicate", ranked[0].Record.Metrics.GenTokensPerSec)
	}
}

// TestRankComparableStrictFiltering verifies records from other hosts,
// other models, other protocol versions and other methods never mix.
func TestRankComparableStrictFiltering(t *testing.T) {
	base := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 10, TTFTMs: 1})
	otherHW := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 9999, TTFTMs: 1})
	otherHW.Key.HardwareFingerprint = dig("other-host")
	otherHW.KeyHash = otherHW.Key.KeyHash()
	otherModel := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 9999, TTFTMs: 1})
	otherModel.Key.ModelSetDigest = dig("other-model")
	otherModel.KeyHash = otherModel.Key.KeyHash()
	oldProtocol := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 9999, TTFTMs: 1})
	oldProtocol.Key.ProtocolVersion = 1
	oldProtocol.KeyHash = oldProtocol.Key.KeyHash()
	kernelOnly := testRecord(t, "engine-b", "prof-b", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 9999, TTFTMs: 0, EndToEndMs: 0})
	kernelOnly.Key.Method = MethodLlamaBench
	kernelOnly.Key.ProtocolVersion = ProtocolVersion
	kernelOnly.KeyHash = kernelOnly.Key.KeyHash()

	// The filter pins the model set and host: foreign records drop out
	// even though their throughput is higher.
	ranked := RankComparable([]Record{base, otherHW, otherModel, oldProtocol},
		CompareFilter{ModelSetDigest: base.Key.ModelSetDigest, HardwareFingerprint: base.Key.HardwareFingerprint},
		GoalThroughput)
	if len(ranked) != 1 || ranked[0].Record.KeyHash != base.KeyHash {
		t.Errorf("filtered ranking = %+v, want only the comparable record", ranked)
	}

	// Server-api records are preferred: llama-bench records never mix.
	ranked = RankComparable([]Record{base, kernelOnly}, CompareFilter{}, GoalThroughput)
	if len(ranked) != 1 || ranked[0].Record.Key.Method != MethodServerAPI {
		t.Errorf("method mixing = %+v, want only the server-api record", ranked)
	}
	// An explicit method filter selects the kernel records instead.
	ranked = RankComparable([]Record{base, kernelOnly}, CompareFilter{Method: MethodLlamaBench}, GoalThroughput)
	if len(ranked) != 1 || ranked[0].Record.Key.Method != MethodLlamaBench {
		t.Errorf("explicit method filter = %+v, want only the llama-bench record", ranked)
	}
}

// TestRankComparableTieBreaks verifies the deterministic tie-breaks:
// EngineDigest asc, then ProfileFingerprint asc.
func TestRankComparableTieBreaks(t *testing.T) {
	m := Metrics{GenTokensPerSec: 100, PrefillTokensPerSec: 100, TTFTMs: 5, EndToEndMs: 10, PeakRSSBytes: 1 << 30}
	eA, eB := dig("engine-a"), dig("engine-b")
	rA1 := testRecord(t, "engine-a", "prof-z", "2026-01-01T00:00:00Z", m)
	rA2 := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", m)
	rB := testRecord(t, "engine-b", "prof-z", "2026-01-01T00:00:00Z", m)

	// Equal throughput: the engine digest orders the two engines and the
	// profile fingerprint orders the same engine's records.
	var want []string
	if eA < eB {
		want = []string{rA2.Key.EngineDigest, rA1.Key.EngineDigest, rB.Key.EngineDigest}
	} else {
		want = []string{rB.Key.EngineDigest, rA2.Key.EngineDigest, rA1.Key.EngineDigest}
	}
	ranked := RankComparable([]Record{rA1, rB, rA2}, CompareFilter{}, GoalThroughput)
	if len(ranked) != 3 {
		t.Fatalf("ranked = %d, want 3", len(ranked))
	}
	for i, w := range want {
		if ranked[i].Record.Key.EngineDigest != w {
			t.Errorf("rank %d engine = %s, want %s", i+1, ranked[i].Record.Key.EngineDigest[:12], w[:12])
		}
	}
	if eA < eB {
		// Same engine: the smaller profile fingerprint ranks first.
		wantProfile := rA1.Key.ProfileFingerprint
		if rA2.Key.ProfileFingerprint < wantProfile {
			wantProfile = rA2.Key.ProfileFingerprint
		}
		if ranked[0].Record.Key.ProfileFingerprint != wantProfile {
			t.Errorf("rank 1 profile = %s, want %s (profile asc)", ranked[0].Record.Key.ProfileFingerprint[:12], wantProfile[:12])
		}
	}

	// The ranking is deterministic across input orders.
	ranked1 := RankComparable([]Record{rA1, rB, rA2}, CompareFilter{}, GoalThroughput)
	ranked2 := RankComparable([]Record{rA2, rB, rA1}, CompareFilter{}, GoalThroughput)
	if len(ranked1) != len(ranked2) {
		t.Fatalf("ranking length differs across input orders")
	}
	for i := range ranked1 {
		if ranked1[i].Record.KeyHash != ranked2[i].Record.KeyHash {
			t.Errorf("rank %d is not deterministic across input orders", i+1)
		}
	}
}

// ---------------------------------------------------------------------------
// RunOptimize.
// ---------------------------------------------------------------------------

// optimizeTestWorkload builds a validated workload template with one
// synthetic weight member.
func optimizeTestWorkload(t *testing.T) adapters.Workload {
	t.Helper()
	setDigest := dig("optimize-model")
	return adapters.Workload{
		ID:       "optimize-test",
		ModelSet: store.ModelSet{SetDigest: setDigest, Org: "test", Repo: "model"},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "model.gguf",
			AbsPath:      "/opt/llm-manager/test/model.gguf",
			Size:         1024,
			SHA256:       dig("weights"),
		}},
		Engine: adapters.EngineRef{
			Digest:         dig("engine-template"),
			ExecutablePath: "/opt/llm-manager/test/llama-server",
			Name:           "llama.cpp",
			Variant:        "cpu-generic",
			Adapter:        "llama-server",
			AdapterVersion: 1,
			Backend:        "cpu",
			Linkage:        adapters.LinkageFullyStatic,
			Origin:         adapters.OriginRegistry,
		},
	}
}

// optimizeTestEngine builds a candidate engine ref.
func optimizeTestEngine(seed string) adapters.EngineRef {
	return adapters.EngineRef{
		Digest:         dig(seed),
		ExecutablePath: "/opt/llm-manager/test/llama-server",
		Name:           "llama.cpp",
		Variant:        seed,
		Adapter:        "llama-server",
		AdapterVersion: 1,
		Backend:        "cpu",
		Linkage:        adapters.LinkageFullyStatic,
		Origin:         adapters.OriginRegistry,
	}
}

// selectiveLoader fails Start for one engine digest and delegates
// everything else to the wrapped loader: one broken candidate must never
// abort the whole optimization.
type selectiveLoader struct {
	adapters.WorkloadLoader
	failDigest string
}

func (l selectiveLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	if w.Engine.Digest == l.failDigest {
		return nil, fmt.Errorf("injected start failure for %s", seedName(w.Engine.Digest))
	}
	return l.WorkloadLoader.Start(ctx, w)
}

// seedName renders a digest prefix for error messages.
func seedName(d string) string {
	if len(d) > 12 {
		return d[:12]
	}
	return d
}

// TestRunOptimizeRankingAndCache drives RunOptimize over the fake loader:
// ranking, cache reuse without --force, re-measurement with --force and
// failure isolation.
func TestRunOptimizeRankingAndCache(t *testing.T) {
	ctx := context.Background()
	inner, err := fake.NewLoader(fake.LoaderConfig{Server: fake.ServerConfig{ModelID: "optimize"}})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = inner.Close() })

	broken := dig("broken-engine")
	loader := selectiveLoader{WorkloadLoader: inner, failDigest: broken}
	st := NewStoreAt(t.TempDir())

	cfg := OptimizeConfig{
		Loader:   loader,
		Store:    st,
		Workload: optimizeTestWorkload(t),
		Goal:     GoalThroughput,
		Hardware: testHardware(),
		Runs:     2,
		Warmup:   0,
		Candidates: []OptimizeCandidate{
			{Label: "slow:default", Engine: optimizeTestEngine("engine-slow"), Options: adapters.RuntimeOptions{ContextSize: 512}},
			{Label: "broken:default", Engine: optimizeTestEngine("broken-engine"), Options: adapters.RuntimeOptions{ContextSize: 512}},
		},
	}
	// The "broken" candidate digest is dig("broken-engine") by
	// construction of optimizeTestEngine.

	report, err := RunOptimize(ctx, cfg)
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	if len(report.Ranked) != 1 {
		t.Fatalf("ranked = %d, want 1 (the broken candidate fails)", len(report.Ranked))
	}
	if len(report.Failures) != 1 || !strings.Contains(report.Failures[0].Reason, "injected start failure") {
		t.Errorf("failures = %+v, want the injected start failure note", report.Failures)
	}
	if report.Failures[0].Label != "broken:default" {
		t.Errorf("failure label = %q, want %q", report.Failures[0].Label, "broken:default")
	}
	if report.Recommended == nil || report.Recommended.Record.Key.EngineDigest != dig("engine-slow") {
		t.Errorf("recommended = %+v, want the measured engine-slow record", report.Recommended)
	}
	if report.Goal != GoalThroughput || report.ModelSetDigest != cfg.Workload.ModelSet.SetDigest ||
		report.HardwareFingerprint != HardwareFingerprint(testHardware()) {
		t.Errorf("report identity = %+v", report)
	}
	if starts := len(inner.Handles()); starts != 1 {
		t.Errorf("loader starts = %d, want 1 (only the valid candidate starts)", starts)
	}
	// The measurement was persisted.
	saved, err := st.List(ctx, QueryFilter{ModelSetDigest: cfg.Workload.ModelSet.SetDigest})
	if err != nil {
		t.Fatalf("list: %v", err)
	}
	if len(saved) != 1 {
		t.Errorf("saved records = %d, want 1", len(saved))
	}

	// Second run without --force: the cached record is reused, no engine
	// starts at all.
	report2, err := RunOptimize(ctx, cfg)
	if err != nil {
		t.Fatalf("RunOptimize (cached): %v", err)
	}
	if len(report2.Ranked) != 1 {
		t.Fatalf("cached ranked = %d, want 1", len(report2.Ranked))
	}
	if starts := len(inner.Handles()); starts != 1 {
		t.Errorf("loader starts after cached run = %d, want 1 (cache reuse must not start engines)", starts)
	}

	// Third run with --force: the candidate is re-measured.
	cfg.Force = true
	if _, err := RunOptimize(ctx, cfg); err != nil {
		t.Fatalf("RunOptimize (force): %v", err)
	}
	if starts := len(inner.Handles()); starts != 2 {
		t.Errorf("loader starts after forced run = %d, want 2 (re-measurement)", starts)
	}
}

// TestRunOptimizeValidation verifies the config gates.
func TestRunOptimizeValidation(t *testing.T) {
	ctx := context.Background()
	st := NewStoreAt(t.TempDir())
	w := optimizeTestWorkload(t)
	loader, err := fake.NewLoader(fake.LoaderConfig{})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })

	if _, err := RunOptimize(ctx, OptimizeConfig{Store: st, Workload: w}); err == nil {
		t.Error("missing loader must fail")
	}
	if _, err := RunOptimize(ctx, OptimizeConfig{Loader: loader, Workload: w}); err == nil {
		t.Error("missing store must fail")
	}
	if _, err := RunOptimize(ctx, OptimizeConfig{Loader: loader, Store: st, Workload: w}); err == nil {
		t.Error("missing candidates must fail")
	}
	if _, err := RunOptimize(ctx, OptimizeConfig{
		Loader: loader, Store: st, Workload: w, Goal: "nonsense",
		Candidates: []OptimizeCandidate{{Label: "x", Engine: optimizeTestEngine("e")}},
	}); err == nil {
		t.Error("unknown goal must fail")
	}
}

// TestRunOptimizeMultipleProfiles verifies candidates with different
// profiles of one engine are ranked independently.
func TestRunOptimizeMultipleProfiles(t *testing.T) {
	ctx := context.Background()
	loader, err := fake.NewLoader(fake.LoaderConfig{Server: fake.ServerConfig{ModelID: "optimize"}})
	if err != nil {
		t.Fatalf("new loader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })
	st := NewStoreAt(t.TempDir())

	report, err := RunOptimize(ctx, OptimizeConfig{
		Loader:   loader,
		Store:    st,
		Workload: optimizeTestWorkload(t),
		Goal:     GoalBalanced,
		Hardware: testHardware(),
		Runs:     1,
		Warmup:   0,
		Candidates: []OptimizeCandidate{
			{Label: "e:small", Engine: optimizeTestEngine("engine-multi"), Options: adapters.RuntimeOptions{ContextSize: 512}},
			{Label: "e:large", Engine: optimizeTestEngine("engine-multi"), Options: adapters.RuntimeOptions{ContextSize: 4096}},
		},
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	if len(report.Ranked) != 2 {
		t.Fatalf("ranked = %d, want 2 (distinct profiles)", len(report.Ranked))
	}
	if report.Recommended == nil || report.Recommended.Rank != 1 {
		t.Errorf("recommended = %+v", report.Recommended)
	}
	if report.Ranked[0].Record.Key.ProfileFingerprint == report.Ranked[1].Record.Key.ProfileFingerprint {
		t.Errorf("both candidates share a profile fingerprint: %+v", report.Ranked)
	}
}

// TestRankComparableEmpty verifies the empty-input behavior.
func TestRankComparableEmpty(t *testing.T) {
	if ranked := RankComparable(nil, CompareFilter{}, GoalBalanced); len(ranked) != 0 {
		t.Errorf("RankComparable(nil) = %+v, want empty", ranked)
	}
	// Only non-comparable records: empty result, never an error.
	other := testRecord(t, "engine-a", "prof-a", "2026-01-01T00:00:00Z", Metrics{GenTokensPerSec: 1, TTFTMs: 1})
	other.Key.HardwareFingerprint = dig("other")
	other.KeyHash = other.Key.KeyHash()
	if ranked := RankComparable([]Record{other}, CompareFilter{HardwareFingerprint: dig("mine")}, GoalBalanced); len(ranked) != 0 {
		t.Errorf("RankComparable(non-comparable) = %+v, want empty", ranked)
	}
}

func TestOptimizeReusesOnlyExactServerKeys(t *testing.T) {
	loader, err := fake.NewLoader(fake.LoaderConfig{Server: fake.ServerConfig{ModelID: "optimize"}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = loader.Close() })
	candidate := OptimizeCandidate{Engine: optimizeTestEngine("cached"), Options: adapters.RuntimeOptions{ContextSize: 512}}
	cfg := OptimizeConfig{Loader: loader, Store: NewStoreAt(t.TempDir()), Workload: optimizeTestWorkload(t), Goal: GoalThroughput, Hardware: testHardware(), Runs: 1, Candidates: []OptimizeCandidate{candidate, candidate}}
	run := func(starts int) {
		t.Helper()
		report, err := RunOptimize(t.Context(), cfg)
		if err != nil || report.Recommended == nil || len(loader.Handles()) != starts {
			t.Fatalf("starts=%d want=%d err=%v failures=%+v", len(loader.Handles()), starts, err, report.Failures)
		}
	}
	run(1)
	run(1)
	cfg.DriverVersion = "different-driver"
	run(2)
	for i := range cfg.Candidates {
		cfg.Candidates[i].Engine.ExecutableSHA256 = dig("new-executable")
	}
	run(3)
	run(3)
	// Older servers could finish a stream without generating any text.
	// An exact key alone must not make that an eligible measurement.
	records, err := cfg.Store.List(t.Context(), QueryFilter{})
	if err != nil || len(records) != 3 {
		t.Fatalf("got %d recorded measurements: %v", len(records), err)
	}
	cfg.Store = NewStoreAt(t.TempDir())
	for _, r := range records {
		r.Metrics.TTFTMs = 0
		if err := cfg.Store.Save(t.Context(), r); err != nil {
			t.Fatal(err)
		}
	}
	run(4)
	run(4)
	// Even a positive TTFT on the old protocol could hide an SSE failure.
	cfg.Store = NewStoreAt(t.TempDir())
	for _, r := range records {
		r.Key.ProtocolVersion = 1
		r.KeyHash = r.Key.KeyHash()
		if err := cfg.Store.Save(t.Context(), r); err != nil {
			t.Fatal(err)
		}
	}
	run(5)
	run(5)
}
