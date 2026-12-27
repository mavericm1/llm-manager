package resolver

import (
	"cmp"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

// rankBest sorts the feasible candidates by the v1 static preference order
// (ARCHITECTURE.md §8 step 3, §12: a static heuristic, NEVER a speed
// claim) and returns the sorted list:
//
//  1. Backend order: native GPU (3) > vulkan (2) > cpu (1).
//  2. Fit quality: FitFull (3) > FitUncertain (2) > FitPartialOffload (1).
//  3. Within cpu: validated avx2 over generic, then more verified required
//     ISA features.
//  4. Installed active/pinned preference within the same (name, variant)
//     when !AllowUpdate: a working installed active digest is never
//     silently replaced by a newer unpromoted digest.
//  5. Stable deterministic tie-breaks: Name asc → Variant asc →
//     RecipeRevision desc → SHA256 asc.
func rankBest(list []feasible, req Request) []feasible {
	sorted := make([]feasible, len(list))
	copy(sorted, list)
	sort.SliceStable(sorted, func(i, j int) bool {
		return lessFeasible(sorted[i], sorted[j], req)
	})
	return sorted
}

// ---------------------------------------------------------------------------
// Stage 3 benchmark preference ranking (workstreams 2D & 3H).
//
// ARCHITECTURE.md §8 step 3: "rank by matching local benchmarks, then
// trusted comparable measurements, then conservative backend order".
// Stage 3 therefore applies an exact three-tier precedence:
//
//   - Tier 1: matching LOCAL benchmark evidence (Request.LocalBenchmarks)
//     always ranks first — local measurements outrank comparable trusted
//     community results (ARCHITECTURE.md §11 Phase 3 exit criterion);
//   - Tier 2: matching trusted COMMUNITY benchmark evidence
//     (Request.CommunityBenchmarks, verified signed submissions from
//     bench.CommunityStore) ranks eligible candidates only when no
//     candidate carries local evidence;
//   - Tier 3: the conservative v1 static preference heuristic.
//
// Both evidence passes run ONLY over candidates that already survived
// stage 1 (compatibility, revocations, pins, explicit overrides, expired
// index) and stage 2 (hard feasibility) — no benchmark evidence NEVER
// bypasses those hard invariants, and it only reorders eligible
// candidates by their concrete measured evidence.
// ---------------------------------------------------------------------------

// measuredCandidate is a feasible candidate together with its matching
// local benchmark evidence.
type measuredCandidate struct {
	f  feasible
	ev BenchmarkEvidence
}

// matchEvidence reports whether ev is local benchmark evidence for the
// candidate: the exact model set digest, the exact host hardware
// fingerprint (both non-empty), the requested profile fingerprint (when
// set) and the engine identity (archive digest OR executable digest).
func matchEvidence(f feasible, req Request, ev BenchmarkEvidence) bool {
	if req.HostFingerprint == "" || ev.HardwareFingerprint == "" {
		return false
	}
	if ev.ModelSetDigest != req.Model.SetDigest {
		return false
	}
	if ev.HardwareFingerprint != req.HostFingerprint {
		return false
	}
	if req.ProfileFingerprint != "" && ev.ProfileFingerprint != req.ProfileFingerprint {
		return false
	}
	if ev.EngineDigest == f.artifact.SHA256 {
		return true
	}
	return ev.ExecutableSHA256 != "" && ev.ExecutableSHA256 == f.artifact.ExecutableSHA256
}

// A request can omit its profile filter. Even then, compare only measurements
// that used the same profile, method, protocol and workload size.
type localWorkload struct {
	BenchmarkShape
	profile string
}

type localMeasurements struct {
	localWorkload
	engines map[string]bool
	latest  time.Time
	records []BenchmarkEvidence
}

// Prefer end-to-end measurements, then the workload covering the most
// eligible engines. Break ties by recency, then by stable workload fields.
// Throughput must never decide which workloads are comparable.
func (a *localMeasurements) preferredTo(b *localMeasurements) bool {
	const server = "server-api"
	if (a.Method == server) != (b.Method == server) {
		return a.Method == server
	}
	return cmp.Or(
		cmp.Compare(len(b.engines), len(a.engines)),
		b.latest.Compare(a.latest),
		cmp.Compare(a.PromptTokens, b.PromptTokens),
		cmp.Compare(a.GenTokens, b.GenTokens),
		cmp.Compare(a.BatchSize, b.BatchSize),
		cmp.Compare(a.profile, b.profile),
		cmp.Compare(a.DriverVersion, b.DriverVersion),
		cmp.Compare(a.Method, b.Method),
		cmp.Compare(a.ProtocolVersion, b.ProtocolVersion),
	) < 0
}

// Choose one workload after policy and feasibility filtering. Restrict both
// ranking and its explanation without changing the caller's cached records.
func comparableLocalBenchmarks(list []feasible, req Request) []BenchmarkEvidence {
	groups := make(map[localWorkload]*localMeasurements)
	for _, ev := range req.LocalBenchmarks {
		// Ignore revoked builds even if another package shares the executable.
		if req.Revoked[ev.EngineDigest] || req.Revoked[ev.ExecutableSHA256] || req.InstallInputFailures[ev.EngineDigest] != "" {
			continue
		}
		var group *localMeasurements
		for _, f := range list {
			if !matchEvidence(f, req, ev) {
				continue
			}
			key := localWorkload{ev.Shape, ev.ProfileFingerprint}
			group = groups[key]
			if group == nil {
				group = &localMeasurements{localWorkload: key, engines: make(map[string]bool)}
				groups[key] = group
			}
			group.engines[f.artifact.SHA256] = true
		}
		if group != nil {
			group.records = append(group.records, ev)
			if when, ok := parseRFC3339(ev.MeasuredAt); ok && when.After(group.latest) {
				group.latest = when
			}
		}
	}
	var best *localMeasurements
	for _, group := range groups {
		if best == nil || group.preferredTo(best) {
			best = group
		}
	}
	if best == nil {
		return nil
	}
	return best.records
}

// bestEvidence returns the candidate's most relevant matching LOCAL
// evidence (tier 1): the latest MeasuredAt wins (ties: higher generation
// throughput, then earlier input order for determinism). ok is false when
// no local evidence matches.
func bestEvidence(f feasible, req Request) (ev BenchmarkEvidence, ok bool) {
	return bestEvidenceFrom(f, req, req.LocalBenchmarks)
}

// bestCommunityEvidence returns the candidate's most relevant matching
// trusted COMMUNITY evidence (tier 2, workstream 3H): the same matching
// and recency rules as local evidence, applied to the verified signed
// community submissions. ok is false when no community evidence matches.
func bestCommunityEvidence(f feasible, req Request) (ev BenchmarkEvidence, ok bool) {
	return bestEvidenceFrom(f, req, req.CommunityBenchmarks)
}

// bestEvidenceFrom picks the candidate's most relevant matching evidence
// from one evidence list.
func bestEvidenceFrom(f feasible, req Request, list []BenchmarkEvidence) (ev BenchmarkEvidence, ok bool) {
	for _, cand := range list {
		if !matchEvidence(f, req, cand) {
			continue
		}
		if !ok {
			ev = cand
			ok = true
			continue
		}
		if betterEvidence(cand, ev) {
			ev = cand
		}
	}
	return ev, ok
}

// betterEvidence reports whether a is the more relevant of two matching
// evidence records: MeasuredAt descending, then generation throughput
// descending.
func betterEvidence(a, b BenchmarkEvidence) bool {
	ta, okA := parseRFC3339(a.MeasuredAt)
	tb, okB := parseRFC3339(b.MeasuredAt)
	if okA && okB && !ta.Equal(tb) {
		return ta.After(tb)
	}
	if okA != okB {
		return okA
	}
	return a.GenTokensPerSec > b.GenTokensPerSec
}

// parseRFC3339 parses an RFC 3339 timestamp; ok reports success.
func parseRFC3339(s string) (t time.Time, ok bool) {
	t, err := time.Parse(time.RFC3339, strings.TrimSpace(s))
	if err != nil {
		return time.Time{}, false
	}
	return t, true
}

// rankByLocalBenchmark orders the feasible list when at least one eligible
// candidate carries matching local benchmark evidence (2D): measured
// candidates come first, ranked by Request.OptimizeGoal with the stable
// tie-breakers engine digest asc → profile fingerprint asc; the remaining
// candidates follow in the v1 static order. ok is false when no candidate
// has evidence — the caller then falls through to the community pass and
// the static heuristic.
func rankByLocalBenchmark(list []feasible, req Request) (ordered []feasible, ok bool) {
	return rankByEvidence(list, req, bestEvidence)
}

// rankByCommunityBenchmark orders the feasible list when at least one
// eligible candidate carries matching trusted community benchmark
// evidence (3H tier 2), with exactly the same ordering rules as
// rankByLocalBenchmark. It is only consulted when NO candidate carries
// local evidence: local measurements outrank comparable trusted
// community results (ARCHITECTURE.md §11 Phase 3 exit criterion). ok is
// false when no candidate has community evidence — the exact existing
// static heuristic then applies unchanged.
func rankByCommunityBenchmark(list []feasible, req Request) (ordered []feasible, ok bool) {
	return rankByEvidence(list, req, bestCommunityEvidence)
}

// rankByEvidence is the shared measured-first ranking pass: candidates
// whose pick() evidence matches are ranked first by Request.OptimizeGoal,
// the rest follow in the v1 static order.
func rankByEvidence(list []feasible, req Request, pick func(feasible, Request) (BenchmarkEvidence, bool)) (ordered []feasible, ok bool) {
	var measured []measuredCandidate
	var static []feasible
	for _, f := range list {
		if ev, found := pick(f, req); found {
			measured = append(measured, measuredCandidate{f: f, ev: ev})
		} else {
			static = append(static, f)
		}
	}
	if len(measured) == 0 {
		return nil, false
	}
	ctx := newEvidenceRankContext(measured, req.OptimizeGoal)
	sort.SliceStable(measured, func(i, j int) bool {
		return ctx.lessMeasured(measured[i], measured[j])
	})
	out := make([]feasible, 0, len(list))
	for _, m := range measured {
		out = append(out, m.f)
	}
	out = append(out, rankBest(static, req)...)
	return out, true
}

// evidenceRankContext normalizes the measured evidence set so every goal's
// comparison is deterministic and scale-free.
type evidenceRankContext struct {
	goal    string
	maxGen  float64
	minTTFT float64 // smallest positive TTFT
	minRSS  uint64  // smallest positive peak RSS among positive-throughput candidates
}

// newEvidenceRankContext computes the normalization extremes over the
// measured candidate set for the request's optimize goal.
func newEvidenceRankContext(measured []measuredCandidate, goal string) evidenceRankContext {
	c := evidenceRankContext{goal: goal}
	for _, m := range measured {
		if m.ev.GenTokensPerSec > c.maxGen {
			c.maxGen = m.ev.GenTokensPerSec
		}
		if m.ev.TTFTMs > 0 && (c.minTTFT == 0 || m.ev.TTFTMs < c.minTTFT) {
			c.minTTFT = m.ev.TTFTMs
		}
		if evidenceHasThroughput(m) && m.ev.PeakRSSBytes > 0 &&
			(c.minRSS == 0 || m.ev.PeakRSSBytes < c.minRSS) {
			c.minRSS = m.ev.PeakRSSBytes
		}
	}
	return c
}

// lessMeasured is the deterministic measured-candidate comparator for the
// request's optimize goal, ending in the stable tie-breakers engine digest
// asc → profile fingerprint asc.
func (c evidenceRankContext) lessMeasured(a, b measuredCandidate) bool {
	goal := c.goal
	if goal == "" {
		goal = OptimizeGoalBalanced
	}
	switch goal {
	case OptimizeGoalThroughput:
		if a.ev.GenTokensPerSec != b.ev.GenTokensPerSec {
			return a.ev.GenTokensPerSec > b.ev.GenTokensPerSec
		}
		if a.ev.PrefillTokensPerSec != b.ev.PrefillTokensPerSec {
			return a.ev.PrefillTokensPerSec > b.ev.PrefillTokensPerSec
		}
	case OptimizeGoalLatency:
		if cmpEvidenceLatency(a.ev.TTFTMs, b.ev.TTFTMs) != 0 {
			return cmpEvidenceLatency(a.ev.TTFTMs, b.ev.TTFTMs) < 0
		}
		if cmpEvidenceLatency(a.ev.EndToEndMs, b.ev.EndToEndMs) != 0 {
			return cmpEvidenceLatency(a.ev.EndToEndMs, b.ev.EndToEndMs) < 0
		}
	case OptimizeGoalMemory:
		// Only records with positive throughput rank as memory
		// candidates; stalled measurements rank last.
		if liveA, liveB := evidenceHasThroughput(a), evidenceHasThroughput(b); liveA != liveB {
			return liveA
		}
		if cmp := cmpEvidenceMemory(a.ev.PeakRSSBytes, b.ev.PeakRSSBytes); cmp != 0 {
			return cmp < 0
		}
	case OptimizeGoalBalanced:
		sa, sb := c.balancedScore(a), c.balancedScore(b)
		if sa != sb {
			return sa > sb
		}
		if a.ev.GenTokensPerSec != b.ev.GenTokensPerSec {
			return a.ev.GenTokensPerSec > b.ev.GenTokensPerSec
		}
		if a.ev.PrefillTokensPerSec != b.ev.PrefillTokensPerSec {
			return a.ev.PrefillTokensPerSec > b.ev.PrefillTokensPerSec
		}
	}
	// Stable deterministic tie-breakers.
	if a.f.artifact.SHA256 != b.f.artifact.SHA256 {
		return a.f.artifact.SHA256 < b.f.artifact.SHA256
	}
	return a.ev.ProfileFingerprint < b.ev.ProfileFingerprint
}

// evidenceHasThroughput reports whether the evidence actually measured
// token throughput.
func evidenceHasThroughput(m measuredCandidate) bool {
	return m.ev.GenTokensPerSec > 0 || m.ev.PrefillTokensPerSec > 0
}

// balancedScore is the candidate's normalized [0,1] balanced composite:
// throughput 0.5, latency 0.3, memory 0.2 (unknown metrics score 0).
func (c evidenceRankContext) balancedScore(m measuredCandidate) float64 {
	if !evidenceHasThroughput(m) {
		return 0
	}
	var lat, mem float64
	if c.minTTFT > 0 && m.ev.TTFTMs > 0 {
		lat = c.minTTFT / m.ev.TTFTMs
	}
	if c.minRSS > 0 && m.ev.PeakRSSBytes > 0 {
		mem = float64(c.minRSS) / float64(m.ev.PeakRSSBytes)
	}
	var gen float64
	if c.maxGen > 0 && m.ev.GenTokensPerSec > 0 {
		gen = m.ev.GenTokensPerSec / c.maxGen
	}
	return 0.5*gen + 0.3*lat + 0.2*mem
}

// cmpEvidenceLatency compares two lower-is-better latency measurements: a
// known value (> 0) always beats an unknown one (<= 0).
func cmpEvidenceLatency(a, b float64) int {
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

// cmpEvidenceMemory compares two lower-is-better RSS measurements: a known
// value (> 0) always beats an unknown one (0).
func cmpEvidenceMemory(a, b uint64) int {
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

// benchmarkRankReason explains a benchmark-ranked winner with its concrete
// measured evidence, distinguishing the three stage-3 tiers: tier 1 cites
// the matching LOCAL benchmark (2D), tier 2 cites the matching trusted
// COMMUNITY benchmark (3H). ok is false when the winner carries neither,
// in which case the v1 static heuristic explanation applies.
func benchmarkRankReason(top feasible, req Request) (reason string, ok bool) {
	if ev, found := bestEvidence(top, req); found {
		goal := req.OptimizeGoal
		if goal == "" {
			goal = OptimizeGoalBalanced
		}
		shape := ""
		if s := ev.Shape; s.Method != "" {
			shape = fmt.Sprintf(", method=%s, protocol=%d, prompt=%d, gen=%d, batch=%d", s.Method, s.ProtocolVersion, s.PromptTokens, s.GenTokens, s.BatchSize)
		}
		return fmt.Sprintf("ranked by matching local benchmark (goal=%s: %.1f gen tok/s, %.1f prefill tok/s, TTFT %.1f ms, e2e %.1f ms, RSS %.1f MiB, hw=%s, profile=%s%s; measured %s): measured candidates outrank the v1 static preference heuristic (ARCHITECTURE.md §8 step 3); compatibility, feasibility, pins and revocations still apply.",
			goal, ev.GenTokensPerSec, ev.PrefillTokensPerSec, ev.TTFTMs, ev.EndToEndMs,
			float64(ev.PeakRSSBytes)/(1024*1024),
			shortDigest(req.HostFingerprint), shortDigest(ev.ProfileFingerprint), shape, ev.MeasuredAt), true
	}
	if ev, found := bestCommunityEvidence(top, req); found {
		goal := req.OptimizeGoal
		if goal == "" {
			goal = OptimizeGoalBalanced
		}
		source := ev.SourceLabel
		if strings.TrimSpace(source) == "" {
			source = "(unattributed)"
		}
		return fmt.Sprintf("ranked by trusted community benchmark (goal=%s: %.1f gen tok/s, %.1f prefill tok/s, TTFT %.1f ms, e2e %.1f ms, RSS %.1f MiB, hw=%s, profile=%s, source %q; verified %s): signed community measurements are secondary evidence — they rank below matching local measurements and above the v1 static preference heuristic (ARCHITECTURE.md §8 step 3, §11 phase 3); compatibility, feasibility, pins and revocations still apply.",
			goal, ev.GenTokensPerSec, ev.PrefillTokensPerSec, ev.TTFTMs, ev.EndToEndMs,
			float64(ev.PeakRSSBytes)/(1024*1024),
			shortDigest(req.HostFingerprint), shortDigest(ev.ProfileFingerprint), source, ev.MeasuredAt), true
	}
	return "", false
}

// lessFeasible is the deterministic stage-3 comparator.
func lessFeasible(a, b feasible, req Request) bool {
	// 1. Backend order.
	if sa, sb := backendScore(a.artifact.Backend), backendScore(b.artifact.Backend); sa != sb {
		return sa > sb
	}
	// 2. Fit quality.
	if fa, fb := fitScore(a.fit), fitScore(b.fit); fa != fb {
		return fa > fb
	}
	// 3. Within cpu: validated avx2 over generic, then more verified
	//    required ISA features.
	if a.artifact.Backend == "cpu" && b.artifact.Backend == "cpu" {
		if ia, ib := isaScore(a.artifact), isaScore(b.artifact); ia != ib {
			return ia > ib
		}
		if len(a.artifact.CPUFeatures) != len(b.artifact.CPUFeatures) {
			return len(a.artifact.CPUFeatures) > len(b.artifact.CPUFeatures)
		}
	}
	// 4. Installed active/pinned preference within the same (name,
	//    variant) when updates are not authorized.
	if !req.AllowUpdate && a.artifact.Name == b.artifact.Name && a.artifact.Variant == b.artifact.Variant {
		if sa, sb := installedScore(a, req), installedScore(b, req); sa != sb {
			return sa > sb
		}
	}
	// 5. Stable deterministic tie-breaks.
	if a.artifact.Name != b.artifact.Name {
		return a.artifact.Name < b.artifact.Name
	}
	if a.artifact.Variant != b.artifact.Variant {
		return a.artifact.Variant < b.artifact.Variant
	}
	if a.artifact.RecipeRevision != b.artifact.RecipeRevision {
		return a.artifact.RecipeRevision > b.artifact.RecipeRevision
	}
	return a.artifact.SHA256 < b.artifact.SHA256
}

// backendScore maps a backend onto the conservative v1 preference order
// native GPU backends (CUDA / Metal / SYCL / ROCm) → Vulkan → CPU
// (ARCHITECTURE.md §8; the metal/sycl/rocm extensions follow the metal
// precedent of extending the native-GPU tier).
func backendScore(backend string) int {
	switch backend {
	case "cuda", "metal", "sycl", "rocm":
		return 3
	case "vulkan":
		return 2
	case "cpu":
		return 1
	default:
		return 0
	}
}

// fitScore maps a fit verdict onto its preference rank.
func fitScore(fit FitClass) int {
	switch fit {
	case FitFull:
		return 3
	case FitUncertain:
		return 2
	case FitPartialOffload:
		return 1
	default:
		return 0
	}
}

// isaScore ranks CPU candidates by validated required ISA features: a
// validated avx2 build beats a build with other verified features, which
// beats the generic baseline (ARCHITECTURE.md §8: "Prefer validated AVX2
// over generic where supported").
func isaScore(a store.RegistryArtifact) int {
	if containsString(a.CPUFeatures, "avx2") {
		return 3
	}
	if len(a.CPUFeatures) > 0 {
		return 2
	}
	return 1
}

// installedScore ranks locally installed engines within one (name, variant)
// when AllowUpdate is false: the active pointer digest wins, then any
// installed digest, then registry-only candidates.
func installedScore(f feasible, req Request) int {
	if f.install == nil {
		return 0
	}
	if ptr, ok := req.Inventory.Pointers[f.artifact.Name+"/"+f.artifact.Variant]; ok && ptr.ActiveDigest == f.artifact.SHA256 {
		return 2
	}
	return 1
}

// rankReason explains the winner deterministically, always stating that
// the order is the v1 static preference heuristic and never a speed claim
// (ARCHITECTURE.md §12).
func rankReason(sorted []feasible, req Request) string {
	const heuristic = "v1 static preference heuristic (ARCHITECTURE.md §12: a static preference order, never a speed claim): backend cuda/metal/sycl/rocm > vulkan > cpu, then fit full > uncertain > partial-offload, then validated AVX2 over generic, installed/pinned preference when updates are not authorized, then stable tie-breaks (name asc, variant asc, recipe revision desc, digest asc)."
	top := sorted[0]
	id := func(f feasible) string {
		return fmt.Sprintf("%s/%s@%s", f.artifact.Name, f.artifact.Variant, shortDigest(f.artifact.SHA256))
	}
	if len(sorted) == 1 {
		return fmt.Sprintf("%s %s was the only compatible and feasible candidate.", heuristic, id(top))
	}
	second := sorted[1]
	var decisive string
	switch {
	case backendScore(top.artifact.Backend) != backendScore(second.artifact.Backend):
		decisive = fmt.Sprintf("%s outranks %s/%s on backend order (%s scores %d vs %d)",
			id(top), second.artifact.Name, second.artifact.Variant, top.artifact.Backend,
			backendScore(top.artifact.Backend), backendScore(second.artifact.Backend))
	case fitScore(top.fit) != fitScore(second.fit):
		decisive = fmt.Sprintf("%s outranks %s/%s on fit quality (%s vs %s)",
			id(top), second.artifact.Name, second.artifact.Variant, top.fit, second.fit)
	case top.artifact.Backend == "cpu" && top.artifact.Backend == second.artifact.Backend &&
		isaScore(top.artifact) != isaScore(second.artifact):
		decisive = fmt.Sprintf("%s outranks %s/%s on validated CPU ISA features",
			id(top), second.artifact.Name, second.artifact.Variant)
	case !req.AllowUpdate && top.artifact.Name == second.artifact.Name && top.artifact.Variant == second.artifact.Variant &&
		installedScore(top, req) != installedScore(second, req):
		decisive = fmt.Sprintf("%s is preferred over %s because the installed active digest of the same (name, variant) is never silently replaced when AllowUpdate=false",
			id(top), id(second))
	default:
		decisive = fmt.Sprintf("%s and %s tie on every preference key and are ordered by the stable tie-breaks (name, variant, recipe revision, digest)",
			id(top), id(second))
	}
	return fmt.Sprintf("%s Selected %s over %s: %s.", heuristic, id(top), id(second), decisive)
}

// sortRejections orders rejections deterministically for the Decision and
// the explain output: stage order (compatibility, feasibility, policy),
// then name, variant, digest and reason.
func sortRejections(rejs []Rejection) {
	sort.SliceStable(rejs, func(i, j int) bool {
		si, sj := stageOrder(rejs[i].Stage), stageOrder(rejs[j].Stage)
		if si != sj {
			return si < sj
		}
		if rejs[i].Name != rejs[j].Name {
			return rejs[i].Name < rejs[j].Name
		}
		if rejs[i].Variant != rejs[j].Variant {
			return rejs[i].Variant < rejs[j].Variant
		}
		if rejs[i].Digest != rejs[j].Digest {
			return rejs[i].Digest < rejs[j].Digest
		}
		return rejs[i].Reason < rejs[j].Reason
	})
}

// stageOrder maps a stage onto its explain-output group order.
func stageOrder(s Stage) int {
	switch s {
	case StageCompatibility:
		return 0
	case StageFeasibility:
		return 1
	case StagePolicy:
		return 2
	default:
		return 3
	}
}

// dedupeStrings returns the input with duplicates removed, preserving the
// first occurrence order.
func dedupeStrings(in []string) []string {
	var out []string
	seen := make(map[string]bool, len(in))
	for _, s := range in {
		if seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}

// joinNotes concatenates note lists, dropping empties.
func joinNotes(lists ...[]string) []string {
	var out []string
	for _, l := range lists {
		for _, s := range l {
			if strings.TrimSpace(s) != "" {
				out = append(out, s)
			}
		}
	}
	return out
}
