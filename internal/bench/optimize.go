package bench

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/hwdetect"
	"github.com/llm-manager/llm-manager/internal/profiles"
)

// Goal is the optimization objective of an `llmmgr optimize` run
// (workstream 2D, ARCHITECTURE.md §11 Phase 2: "optimize and local
// preference ranking → explainable profile recommendations"). The goal
// selects the deterministic scoring of RankComparable and of the
// resolver's local-benchmark stage-3 preference.
type Goal string

const (
	// GoalBalanced is the default goal: a normalized throughput vs
	// latency vs memory composite.
	GoalBalanced Goal = "balanced"
	// GoalThroughput ranks by generation throughput (GenTokensPerSec
	// primary, PrefillTokensPerSec secondary).
	GoalThroughput Goal = "throughput"
	// GoalLatency ranks by the lowest TTFTMs (primary) and EndToEndMs
	// (secondary).
	GoalLatency Goal = "latency"
	// GoalMemory ranks by the lowest peak memory (PeakVRAMBytes when
	// reported, else PeakRSSBytes) among records with positive
	// throughput.
	GoalMemory Goal = "memory"
)

// ParseGoal parses a goal string ("" defaults to GoalBalanced). Unknown
// goals fail loudly with the closed set of valid values.
func ParseGoal(s string) (Goal, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", string(GoalBalanced):
		return GoalBalanced, nil
	case string(GoalThroughput):
		return GoalThroughput, nil
	case string(GoalLatency):
		return GoalLatency, nil
	case string(GoalMemory):
		return GoalMemory, nil
	default:
		return "", fmt.Errorf("bench: unknown optimize goal %q (want balanced, throughput, latency or memory)", s)
	}
}

// CompareFilter narrows RankComparable to one comparable measurement set.
// Empty fields match everything; the optimizer always fills ModelSetDigest
// and HardwareFingerprint so records from different hosts or models are
// NEVER mixed (ARCHITECTURE.md §8: "Compare only matching workloads").
type CompareFilter struct {
	// ModelSetDigest requires an exact model set digest match when
	// non-empty.
	ModelSetDigest string
	// HardwareFingerprint requires an exact hardware fingerprint match
	// when non-empty.
	HardwareFingerprint string
	// Method pins the measurement method ("server-api" or "llama-bench").
	// When empty, server-api records are preferred when present, so one
	// method is never mixed with another.
	Method string
}

// RankedRecord is one record in a deterministic comparable ranking: its
// 1-based Rank, the underlying measurement, its goal-specific Score
// (higher is better, in [0,1]) and the explicit human-readable Reason
// citing the measured tok/s, TTFT ms, peak RSS MiB and the hardware and
// profile fingerprints the comparison is valid for.
type RankedRecord struct {
	// Rank is the 1-based position in the ranking.
	Rank int `json:"rank"`
	// Record is the underlying benchmark measurement.
	Record Record `json:"record"`
	// Score is the goal-specific normalized quality score: higher is
	// better, in [0,1].
	Score float64 `json:"score"`
	// Reason is the explicit human-readable ranking explanation.
	Reason string `json:"reason"`
}

// RankComparable ranks benchmark records that are strictly comparable:
// identical ModelSetDigest and HardwareFingerprint (when the filter pins
// them), protocol version ProtocolVersion, and one single measurement
// method (server-api preferred when present; records from different hosts,
// models or methods are NEVER mixed). Records are deduplicated by
// (EngineDigest, ProfileFingerprint), keeping the latest MeasuredAt.
//
// Scoring is deterministic per goal:
//
//   - throughput: GenTokensPerSec primary + PrefillTokensPerSec secondary;
//   - latency: lowest TTFTMs primary + EndToEndMs secondary;
//   - memory: lowest PeakVRAMBytes (else PeakRSSBytes) among records with
//     positive throughput;
//   - balanced: normalized throughput (0.5) vs latency (0.3) vs memory
//     (0.2) composite.
//
// Ties always break by EngineDigest asc → ProfileFingerprint asc, so the
// same input always yields byte-identical output. An empty comparable set
// yields an empty slice, never an error.
func RankComparable(records []Record, filter CompareFilter, goal Goal) []RankedRecord {
	// 1. Strict comparability filter.
	kept := make([]Record, 0, len(records))
	for _, rec := range records {
		if rec.Key.ProtocolVersion != ProtocolVersion {
			continue
		}
		if filter.ModelSetDigest != "" && rec.Key.ModelSetDigest != filter.ModelSetDigest {
			continue
		}
		if filter.HardwareFingerprint != "" && rec.Key.HardwareFingerprint != filter.HardwareFingerprint {
			continue
		}
		kept = append(kept, rec)
	}
	// 2. Single-method selection: an explicit filter pins the method;
	// otherwise server-api records win when present (never mix methods).
	method := filter.Method
	if method == "" {
		for _, rec := range kept {
			if rec.Key.Method == MethodServerAPI {
				method = MethodServerAPI
				break
			}
		}
		if method == "" && len(kept) > 0 {
			method = kept[0].Key.Method
		}
	}
	comparable := make([]Record, 0, len(kept))
	for _, rec := range kept {
		if method == "" || rec.Key.Method == method {
			comparable = append(comparable, rec)
		}
	}

	// 3. Deduplicate by (EngineDigest, ProfileFingerprint): the latest
	// MeasuredAt wins (ties broken by key hash for determinism).
	type dedupeKey struct{ engine, profile string }
	latest := make(map[dedupeKey]Record, len(comparable))
	var order []dedupeKey
	for _, rec := range comparable {
		k := dedupeKey{engine: rec.Key.EngineDigest, profile: rec.Key.ProfileFingerprint}
		prev, ok := latest[k]
		if !ok || newerRecord(rec, prev) {
			latest[k] = rec
			if !ok {
				order = append(order, k)
			}
		}
	}
	deduped := make([]Record, 0, len(order))
	for _, k := range order {
		deduped = append(deduped, latest[k])
	}
	if len(deduped) == 0 {
		return nil
	}

	// 4. Goal-specific scoring with stable deterministic tie-breakers.
	ctx := newRankContext(deduped, goal)
	scored := make([]rankedEntry, 0, len(deduped))
	for _, rec := range deduped {
		if goal == GoalMemory && !hasPositiveThroughput(rec) {
			// A memory ranking only compares records with positive
			// throughput: a stalled engine is not "memory efficient".
			continue
		}
		scored = append(scored, rankedEntry{rec: rec, score: ctx.score(rec)})
	}
	if len(scored) == 0 {
		return nil
	}
	sort.SliceStable(scored, func(i, j int) bool {
		return ctx.less(scored[i], scored[j])
	})

	out := make([]RankedRecord, 0, len(scored))
	for i, e := range scored {
		out = append(out, RankedRecord{
			Rank:   i + 1,
			Record: e.rec,
			Score:  e.score,
			Reason: rankReasonFor(e.rec, goal),
		})
	}
	return out
}

// rankedEntry pairs a record with its normalized score during ranking.
type rankedEntry struct {
	rec   Record
	score float64
}

// newerRecord reports whether a is the more recent measurement of two:
// MeasuredAt descending, ties broken by key hash ascending for
// determinism.
func newerRecord(a, b Record) bool {
	ta, okA := parseMeasuredAt(a.MeasuredAt)
	tb, okB := parseMeasuredAt(b.MeasuredAt)
	if okA && okB && !ta.Equal(tb) {
		return ta.After(tb)
	}
	if okA != okB {
		return okA
	}
	return a.KeyHash < b.KeyHash
}

// hasPositiveThroughput reports whether a record actually generated or
// processed tokens (a memory ranking only compares live measurements).
func hasPositiveThroughput(rec Record) bool {
	return rec.Metrics.GenTokensPerSec > 0 || rec.Metrics.PrefillTokensPerSec > 0
}

// peakMemoryBytes returns the record's peak memory figure: PeakVRAMBytes
// when reported (> 0), else PeakRSSBytes; 0 when neither is known.
func peakMemoryBytes(rec Record) uint64 {
	if rec.Metrics.PeakVRAMBytes > 0 {
		return rec.Metrics.PeakVRAMBytes
	}
	return rec.Metrics.PeakRSSBytes
}

// rankContext holds the normalized extremes of one comparable record set
// so every score is deterministic and in [0,1].
type rankContext struct {
	goal    Goal
	maxGen  float64
	maxPre  float64
	minTTFT float64 // smallest positive TTFT
	minE2E  float64 // smallest positive end-to-end
	minPeak uint64  // smallest positive peak memory
}

// newRankContext computes the normalization extremes over records.
func newRankContext(records []Record, goal Goal) rankContext {
	c := rankContext{goal: goal}
	for _, rec := range records {
		m := rec.Metrics
		if m.GenTokensPerSec > c.maxGen {
			c.maxGen = m.GenTokensPerSec
		}
		if m.PrefillTokensPerSec > c.maxPre {
			c.maxPre = m.PrefillTokensPerSec
		}
		if m.TTFTMs > 0 && (c.minTTFT == 0 || m.TTFTMs < c.minTTFT) {
			c.minTTFT = m.TTFTMs
		}
		if m.EndToEndMs > 0 && (c.minE2E == 0 || m.EndToEndMs < c.minE2E) {
			c.minE2E = m.EndToEndMs
		}
		if hasPositiveThroughput(rec) {
			if p := peakMemoryBytes(rec); p > 0 && (c.minPeak == 0 || p < c.minPeak) {
				c.minPeak = p
			}
		}
	}
	return c
}

// score returns the record's normalized [0,1] goal score (higher is
// better). Unknown metrics score 0 rather than winning by default.
func (c rankContext) score(rec Record) float64 {
	m := rec.Metrics
	switch c.goal {
	case GoalThroughput:
		return 0.8*ratio(m.GenTokensPerSec, c.maxGen) + 0.2*ratio(m.PrefillTokensPerSec, c.maxPre)
	case GoalLatency:
		return 0.8*inverseRatio(m.TTFTMs, c.minTTFT) + 0.2*inverseRatio(m.EndToEndMs, c.minE2E)
	case GoalMemory:
		return inverseU64Ratio(peakMemoryBytes(rec), c.minPeak)
	default: // GoalBalanced
		var lat, mem float64
		if hasPositiveThroughput(rec) {
			lat = inverseRatio(m.TTFTMs, c.minTTFT)
			mem = inverseU64Ratio(peakMemoryBytes(rec), c.minPeak)
		}
		return 0.5*ratio(m.GenTokensPerSec, c.maxGen) + 0.3*lat + 0.2*mem
	}
}

// less is the deterministic ranking comparator: the goal-specific primary
// and secondary keys, then the stable tie-breakers EngineDigest asc →
// ProfileFingerprint asc.
func (c rankContext) less(a, b rankedEntry) bool {
	ma, mb := a.rec.Metrics, b.rec.Metrics
	switch c.goal {
	case GoalThroughput:
		if ma.GenTokensPerSec != mb.GenTokensPerSec {
			return ma.GenTokensPerSec > mb.GenTokensPerSec
		}
		if ma.PrefillTokensPerSec != mb.PrefillTokensPerSec {
			return ma.PrefillTokensPerSec > mb.PrefillTokensPerSec
		}
	case GoalLatency:
		if cmpKnownLower(ma.TTFTMs, mb.TTFTMs) != 0 {
			return cmpKnownLower(ma.TTFTMs, mb.TTFTMs) < 0
		}
		if cmpKnownLower(ma.EndToEndMs, mb.EndToEndMs) != 0 {
			return cmpKnownLower(ma.EndToEndMs, mb.EndToEndMs) < 0
		}
	case GoalMemory:
		pa, pb := peakMemoryBytes(a.rec), peakMemoryBytes(b.rec)
		if pa != pb {
			return pa < pb
		}
		if ma.TTFTMs != mb.TTFTMs {
			return cmpKnownLower(ma.TTFTMs, mb.TTFTMs) < 0
		}
	default: // GoalBalanced
		if a.score != b.score {
			return a.score > b.score
		}
		if ma.GenTokensPerSec != mb.GenTokensPerSec {
			return ma.GenTokensPerSec > mb.GenTokensPerSec
		}
	}
	if a.rec.Key.EngineDigest != b.rec.Key.EngineDigest {
		return a.rec.Key.EngineDigest < b.rec.Key.EngineDigest
	}
	return a.rec.Key.ProfileFingerprint < b.rec.Key.ProfileFingerprint
}

// ratio returns v/max in [0,1] (0 when the maximum is unknown).
func ratio(v, max float64) float64 {
	if max <= 0 || v <= 0 {
		return 0
	}
	return v / max
}

// inverseRatio returns min/v in [0,1] for a lower-is-better metric; an
// unknown value (v <= 0) scores 0 rather than winning by default.
func inverseRatio(v, min float64) float64 {
	if min <= 0 || v <= 0 {
		return 0
	}
	return min / v
}

// inverseU64Ratio is inverseRatio for peak memory figures.
func inverseU64Ratio(v, min uint64) float64 {
	if min == 0 || v == 0 {
		return 0
	}
	return float64(min) / float64(v)
}

// cmpKnownLower compares two lower-is-better measurements: a known value
// (v > 0) always beats an unknown one (v <= 0); among known values the
// smaller wins. It returns -1, 0 or 1.
func cmpKnownLower(a, b float64) int {
	switch {
	case a > 0 && b > 0:
		switch {
		case a < b:
			return -1
		case a > b:
			return 1
		default:
			return 0
		}
	case a > 0:
		return -1
	case b > 0:
		return 1
	default:
		return 0
	}
}

// rankReasonFor builds the explicit human-readable ranking explanation of
// one record: the measured tok/s, TTFT ms, end-to-end ms and peak RSS/VRAM
// MiB figures plus the hardware and profile fingerprints the comparison is
// only valid for (ARCHITECTURE.md §8: results are keyed by workload and
// hardware fingerprint).
func rankReasonFor(rec Record, goal Goal) string {
	m := rec.Metrics
	var b strings.Builder
	fmt.Fprintf(&b, "goal %s: %.1f gen tok/s, %.1f prefill tok/s, TTFT %.1f ms, e2e %.1f ms, peak RSS %.1f MiB",
		goal, m.GenTokensPerSec, m.PrefillTokensPerSec, m.TTFTMs, m.EndToEndMs,
		float64(m.PeakRSSBytes)/(1024*1024))
	if m.PeakVRAMBytes > 0 {
		fmt.Fprintf(&b, ", peak VRAM %.1f MiB", float64(m.PeakVRAMBytes)/(1024*1024))
	}
	fmt.Fprintf(&b, "; measured %s; comparable only for hw=%s profile=%s model=%s",
		rec.MeasuredAt, shortHex(rec.Key.HardwareFingerprint),
		shortHex(rec.Key.ProfileFingerprint), shortHex(rec.Key.ModelSetDigest))
	return b.String()
}

// shortHex renders the first 12 hex characters of a fingerprint for
// compact messages; shorter values pass through unchanged.
func shortHex(s string) string {
	if len(s) <= 12 {
		return s
	}
	return s[:12]
}

// ---------------------------------------------------------------------------
// The optimizer (llmmgr optimize).
// ---------------------------------------------------------------------------

// OptimizeCandidate is one engine × runtime-profile combination the
// optimizer measures. Label is the human-readable matrix identity printed
// by the CLI; Engine is the fully identified engine; ProfileName and
// Options are the runtime profile candidate.
type OptimizeCandidate struct {
	// Label identifies the candidate in reports and failure notes.
	Label string
	// Engine is the engine the candidate runs with.
	Engine adapters.EngineRef
	// ProfileName is the named runtime profile label ("" = built-in or
	// ad-hoc candidate); recorded on the measurement for traceability.
	ProfileName string
	// Options is the candidate runtime profile.
	Options adapters.RuntimeOptions
}

// OptimizeConfig configures one RunOptimize evaluation.
type OptimizeConfig struct {
	// Loader starts candidate workloads: the 1M Supervisor in
	// production, fake.Loader in tests. Required.
	Loader adapters.WorkloadLoader
	// Store persists (and serves cached) measurements. Required.
	Store *Store
	// Workload is the workload template: its model set and resolved
	// members are fixed for the whole run; RunOptimize substitutes the
	// engine and options of every candidate.
	Workload adapters.Workload
	// Candidates is the engine × profile matrix to evaluate.
	Candidates []OptimizeCandidate
	// Goal is the optimization objective ("" = GoalBalanced).
	Goal Goal
	// Hardware is the host snapshot the hardware fingerprint is derived
	// from and every measurement is keyed by.
	Hardware hwdetect.Snapshot
	// DriverVersion recorded in the key; when empty the CUDA driver
	// version of Hardware is used.
	DriverVersion string
	// PromptTokens sizes the deterministic synthetic prompt
	// (default DefaultPromptTokens).
	PromptTokens int
	// GenTokens caps each measured completion (default
	// DefaultGenTokens).
	GenTokens int
	// Runs is the number of measured iterations (default
	// DefaultRuns).
	Runs int
	// Warmup is the number of unrecorded warmup completions (default
	// DefaultWarmup).
	Warmup int
	// Force re-measures every candidate instead of reusing cached
	// matching records from Store.
	Force bool
	// StartupTimeout, RequestTimeout and StopTimeout bound the
	// per-candidate server benchmark (ServerConfig defaults apply).
	StartupTimeout time.Duration
	RequestTimeout time.Duration
	StopTimeout    time.Duration
}

// OptimizeFailure is one candidate that could not be measured: the run
// records the concrete reason and keeps evaluating the remaining
// candidates rather than crashing the whole run.
type OptimizeFailure struct {
	// Label identifies the failed candidate.
	Label string `json:"label"`
	// EngineDigest is the candidate engine digest.
	EngineDigest string `json:"engine_digest"`
	// ProfileName is the candidate profile label.
	ProfileName string `json:"profile_name"`
	// Reason is the concrete failure explanation.
	Reason string `json:"reason"`
}

// OptimizeReport is the deterministic outcome of one RunOptimize run: the
// ranked comparable measurements (best first), the recommendation (the
// rank-1 record; nil when nothing could be measured) and the failure
// notes of every candidate that could not be measured.
type OptimizeReport struct {
	// Goal is the optimization objective that was ranked by.
	Goal Goal `json:"goal"`
	// HardwareFingerprint is the host fingerprint every measurement is
	// comparable for.
	HardwareFingerprint string `json:"hardware_fingerprint"`
	// ModelSetDigest is the model set every measurement is comparable
	// for.
	ModelSetDigest string `json:"model_set_digest"`
	// Ranked is the comparable ranking, best first.
	Ranked []RankedRecord `json:"ranked"`
	// Recommended is the rank-1 record; nil when no candidate could be
	// measured.
	Recommended *RankedRecord `json:"recommended,omitempty"`
	// Failures are the per-candidate failure notes (deterministic, in
	// candidate order).
	Failures []OptimizeFailure `json:"failures,omitempty"`
}

// RunOptimize evaluates the candidate matrix of cfg and returns the
// deterministic ranking report. For every candidate it either reuses the
// newest cached matching record from cfg.Store (exact model set digest,
// hardware fingerprint, engine digest, profile fingerprint, prompt shape
// and method; skipped when Force is set) or runs RunServerBenchmark and
// persists the measurement. A candidate that cannot be built, started or
// measured is recorded as an OptimizeFailure note and the run continues —
// one broken engine never aborts the whole optimization.
func RunOptimize(ctx context.Context, cfg OptimizeConfig) (OptimizeReport, error) {
	if cfg.Loader == nil {
		return OptimizeReport{}, errors.New("bench: OptimizeConfig.Loader is required")
	}
	if cfg.Store == nil {
		return OptimizeReport{}, errors.New("bench: OptimizeConfig.Store is required")
	}
	if len(cfg.Candidates) == 0 {
		return OptimizeReport{}, errors.New("bench: OptimizeConfig.Candidates is required")
	}
	if err := cfg.Workload.Validate(); err != nil {
		return OptimizeReport{}, fmt.Errorf("bench: invalid optimize workload template: %w", err)
	}
	goal, err := ParseGoal(string(cfg.Goal))
	if err != nil {
		return OptimizeReport{}, err
	}

	hwFingerprint := HardwareFingerprint(cfg.Hardware)
	report := OptimizeReport{
		Goal:                goal,
		HardwareFingerprint: hwFingerprint,
		ModelSetDigest:      cfg.Workload.ModelSet.SetDigest,
	}
	var records []Record
	for _, cand := range cfg.Candidates {
		if cerr := ctx.Err(); cerr != nil {
			return report, cerr
		}
		rec, hardErr, softErr := evaluateCandidate(ctx, cfg, cand, hwFingerprint)
		if hardErr != nil {
			report.Failures = append(report.Failures, OptimizeFailure{
				Label:        cand.Label,
				EngineDigest: cand.Engine.Digest,
				ProfileName:  cand.ProfileName,
				Reason:       hardErr.Error(),
			})
			continue
		}
		if softErr != nil {
			// The measurement completed but could not be persisted:
			// note it and keep the record in the ranking.
			report.Failures = append(report.Failures, OptimizeFailure{
				Label:        cand.Label,
				EngineDigest: cand.Engine.Digest,
				ProfileName:  cand.ProfileName,
				Reason:       softErr.Error(),
			})
		}
		records = append(records, rec)
	}

	report.Ranked = RankComparable(records, CompareFilter{
		ModelSetDigest:      cfg.Workload.ModelSet.SetDigest,
		HardwareFingerprint: hwFingerprint,
		Method:              MethodServerAPI,
	}, goal)
	if len(report.Ranked) > 0 {
		best := report.Ranked[0]
		report.Recommended = &best
	}
	return report, nil
}

// evaluateCandidate measures or reuses the record of one optimize
// candidate. hardErr (non-nil) means the candidate could not be measured
// and its record must be skipped; softErr means the measurement completed
// but a bookkeeping step (persisting the record) failed — the record still
// joins the ranking in that case.
func evaluateCandidate(ctx context.Context, cfg OptimizeConfig, cand OptimizeCandidate, hwFingerprint string) (rec Record, hardErr, softErr error) {
	opts, nerr := profiles.NormalizeOptions(cand.Options)
	if nerr != nil {
		return Record{}, fmt.Errorf("candidate options: %w", nerr), nil
	}
	w := cfg.Workload
	w.Engine = cand.Engine
	w.Options = opts
	if verr := w.Validate(); verr != nil {
		return Record{}, fmt.Errorf("invalid candidate workload: %w", verr), nil
	}
	profileFingerprint := profiles.Fingerprint(opts)

	// Cache reuse: the newest cached record with the exact comparability
	// identity (model set, host, engine, profile, prompt shape, method).
	if !cfg.Force {
		cached, found, lerr := lookupCachedRecord(ctx, cfg.Store, cfg.Workload.ModelSet.SetDigest,
			hwFingerprint, cand.Engine.Digest, profileFingerprint,
			effectiveTokens(cfg.PromptTokens, DefaultPromptTokens),
			effectiveTokens(cfg.GenTokens, DefaultGenTokens))
		if lerr != nil {
			return Record{}, fmt.Errorf("read benchmark cache: %w", lerr), nil
		}
		if found {
			return cached, nil, nil
		}
	}

	rec, err := RunServerBenchmark(ctx, ServerConfig{
		Loader:         cfg.Loader,
		Workload:       w,
		ProfileName:    cand.ProfileName,
		Hardware:       cfg.Hardware,
		DriverVersion:  cfg.DriverVersion,
		PromptTokens:   cfg.PromptTokens,
		GenTokens:      cfg.GenTokens,
		Runs:           cfg.Runs,
		Warmup:         cfg.Warmup,
		StartupTimeout: cfg.StartupTimeout,
		RequestTimeout: cfg.RequestTimeout,
		StopTimeout:    cfg.StopTimeout,
	})
	if err != nil {
		return Record{}, err, nil
	}
	// Persist the measurement. A bookkeeping failure must not discard a
	// completed measurement: it is reported as a soft failure while the
	// record still joins the ranking.
	if serr := cfg.Store.Save(ctx, rec); serr != nil {
		return rec, nil, fmt.Errorf("save benchmark record: %w", serr)
	}
	return rec, nil, nil
}

// lookupCachedRecord returns the newest cached server-API record with the
// exact comparability identity: model set digest, hardware fingerprint,
// engine digest, profile fingerprint and prompt shape. found is false when
// no record matches.
func lookupCachedRecord(ctx context.Context, st *Store, modelSetDigest, hwFingerprint, engineDigest, profileFingerprint string, promptTokens, genTokens int) (rec Record, found bool, err error) {
	records, err := st.List(ctx, QueryFilter{
		ModelSetDigest:      modelSetDigest,
		HardwareFingerprint: hwFingerprint,
		EngineDigest:        engineDigest,
		ProfileFingerprint:  profileFingerprint,
		Method:              MethodServerAPI,
	})
	if err != nil {
		return Record{}, false, err
	}
	for _, r := range records {
		if r.Key.PromptTokens == promptTokens && r.Key.GenTokens == genTokens {
			return r, true, nil
		}
	}
	return Record{}, false, nil
}

// effectiveTokens applies the benchmark default to a non-positive size,
// mirroring RunServerBenchmark.
func effectiveTokens(v, def int) int {
	if v <= 0 {
		return def
	}
	return v
}
