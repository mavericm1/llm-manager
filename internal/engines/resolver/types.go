// Package resolver implements the deterministic three-stage engine
// selection of ARCHITECTURE.md §8 (workstream 1J) and the `--explain`
// report:
//
//  1. Compatibility filtering (compat.go): revocation, explicit user
//     filters, pins, expired-index policy, OS/arch, model format and
//     architecture, required features, CPU ISA features, glibc and backend
//     constraints (CUDA SM/PTX & driver, Vulkan loader).
//  2. Resource feasibility (feasibility.go): the advisory hwdetect memory
//     estimate versus host RAM and the best compatible GPU VRAM. Only
//     demonstrable impossibilities reject; uncertain fits are flagged.
//  3. Preference ranking (ranking.go), the exact three-tier precedence
//     of ARCHITECTURE.md §8 step 3: matching LOCAL benchmark evidence
//     (tier 1) always comes first, then matching trusted COMMUNITY
//     benchmark evidence (tier 2, workstream 3H: signed community
//     submissions from bench.CommunityStore), then the v1 static
//     preference order (tier 3) — backend CUDA → Vulkan → CPU, fit
//     quality, validated AVX2, installed/pinned preference, stable
//     tie-breaks. The static order is a heuristic, never a speed claim
//     (ARCHITECTURE.md §12), and local measurements always outrank
//     comparable trusted community results (ARCHITECTURE.md §11 Phase 3
//     exit criterion).
//
// Resolve is pure and deterministic: the same Request always yields the
// same Decision, and a Decision (with rejections and remedies) is returned
// even when no engine fits, so `--explain` can always report concrete
// constraints instead of an opaque spawn error (ARCHITECTURE.md §8).
//
// The package is stdlib-only plus the frozen internal contracts
// (internal/store, internal/engines/adapters, internal/hwdetect): zero new
// dependencies.
package resolver

import (
	"errors"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// EngineFamilyAuto is the explicit auto-selection marker for
// Request.EngineFamily. An explicit family name (e.g. "llama.cpp")
// restricts selection strictly to that family — a user override never
// silently falls back to a different engine (ARCHITECTURE.md §2).
const EngineFamilyAuto = "auto"

// Optimize goals for stage-3 local-benchmark preference ranking
// (Request.OptimizeGoal, workstream 2D). "" defaults to balanced.
const (
	// OptimizeGoalBalanced is the default: a throughput vs latency vs
	// memory composite of the measured evidence.
	OptimizeGoalBalanced = "balanced"
	// OptimizeGoalThroughput ranks measured candidates by generation
	// throughput (prefill secondary).
	OptimizeGoalThroughput = "throughput"
	// OptimizeGoalLatency ranks measured candidates by the lowest TTFT
	// (end-to-end secondary).
	OptimizeGoalLatency = "latency"
	// OptimizeGoalMemory ranks measured candidates by the lowest peak
	// RSS among candidates with positive throughput.
	OptimizeGoalMemory = "memory"
)

// validOptimizeGoal reports whether goal is a valid Request.OptimizeGoal.
func validOptimizeGoal(goal string) bool {
	switch goal {
	case "", OptimizeGoalBalanced, OptimizeGoalThroughput, OptimizeGoalLatency, OptimizeGoalMemory:
		return true
	default:
		return false
	}
}

// FitClass is the resource-feasibility verdict of one candidate (stage 2).
type FitClass string

const (
	// FitFull means the advisory estimate fits the relevant memory budget.
	FitFull FitClass = "full"
	// FitUncertain means the fit cannot be established (missing probe data,
	// advisory-only VRAM reporting, uncertain estimate) and is flagged
	// instead of rejected (ARCHITECTURE.md §8: preflight is advisory except
	// for demonstrable impossibility).
	FitUncertain FitClass = "uncertain"
	// FitPartialOffload means the full estimate does not fit VRAM but the
	// weights fit host RAM, so a proportional partial GPU offload is
	// proposed with an explicit explanation.
	FitPartialOffload FitClass = "partial-offload"
	// FitImpossible means demonstrable impossibility (weights exceed every
	// relevant memory budget); the candidate is rejected with exact sizes.
	FitImpossible FitClass = "impossible"
)

// Stage labels the phase that rejected a candidate.
type Stage string

const (
	// StageCompatibility is stage 1: host/model compatibility filtering.
	StageCompatibility Stage = "compatibility"
	// StageFeasibility is stage 2: resource feasibility.
	StageFeasibility Stage = "feasibility"
	// StagePolicy is stage 1: trust and update policy (revocations, pins,
	// expired index) and explicit user filters.
	StagePolicy Stage = "policy"
)

// Request is one engine-selection input. It is fully self-contained: the
// caller (1L/1N) supplies the trusted candidate list (index.CandidateView),
// the host snapshot, the model set and the local engine inventory; the
// resolver performs no I/O.
type Request struct {
	// EngineFamily restricts selection to one engine family. "" or
	// "auto" selects among all candidates; any other value (e.g.
	// "llama.cpp") restricts strictly to that family — selection NEVER
	// silently falls back to another family (ARCHITECTURE.md §2).
	EngineFamily string
	// Variant is an optional explicit variant filter (e.g. "cpu-avx2").
	Variant string
	// Backend is an optional explicit backend filter: "cpu", "cuda" or
	// "vulkan". "" means no filter.
	Backend string
	// Channel is the registry channel the candidates came from; "" defaults
	// to store.ChannelStable. It is reported in the explain output.
	Channel string
	// Model is the model file set the workload runs.
	Model store.ModelSet
	// Options is the normalized runtime profile requested by the user.
	Options adapters.RuntimeOptions
	// Host is the bounded hardware capability snapshot (1I). Every section
	// must be branched on Confidence: unknown is not absence.
	Host hwdetect.Snapshot
	// Candidates are the trusted registry artifacts (index.CandidateView
	// already applied revocation filtering for the snapshot; the resolver
	// re-checks Revoked defensively because pinned/installed digests must
	// be filtered even when the view moved on).
	Candidates []store.RegistryArtifact
	// AuthorizesNewInstalls comes from index.CandidateView: false exactly
	// when the registry index is expired (ARCHITECTURE.md §6 step 3: an
	// expired index cannot authorize new installations, but previously
	// verified local engines remain usable offline).
	AuthorizesNewInstalls bool
	// Revoked maps 64-hex digests (archive sha256 OR executable sha256) to
	// revoked. Revocation applies EVEN to pinned and installed digests.
	// A nil map means no revocations.
	Revoked map[string]bool
	// InstallInputFailures reports known revocations or unverifiable input
	// records from the local package directory, keyed by install digest.
	InstallInputFailures map[string]string
	// Inventory is the local engineInventory.json document (installs,
	// pointers/pins, leases).
	Inventory store.EngineInventoryDoc
	// AllowUpdate permits silently swapping away from an installed active
	// digest of the same (name, variant). false by default: an index
	// refresh never silently replaces a working engine (ARCHITECTURE.md
	// §6).
	AllowUpdate bool
	// PreferInstalled ranks only feasible local builds when any exist.
	// Otherwise keep the registry selection for installation guidance.
	PreferInstalled bool
	// HostFingerprint is the 2C hardware fingerprint of the host the
	// local benchmark evidence was measured on. Stage 3 matches evidence
	// ONLY when ev.HardwareFingerprint == HostFingerprint (and both are
	// non-empty): measurements from another host never rank candidates
	// (ARCHITECTURE.md §8: "Compare only matching workloads"). ""
	// disables local-benchmark ranking entirely.
	HostFingerprint string
	// ProfileFingerprint is the 2A fingerprint of the requested runtime
	// profile. When non-empty, stage 3 only matches evidence measured
	// under the same profile fingerprint; "" accepts any profile.
	ProfileFingerprint string
	// OptimizeGoal is the ranking objective for measured candidates:
	// "", "balanced" (default), "throughput", "latency" or "memory".
	// Unknown goals fail validation.
	OptimizeGoal string
	// LocalBenchmarks are the cached 2C benchmark measurements (2D
	// stage-3 input). Evidence ranks ONLY eligible candidates that
	// survived stage 1 compatibility, stage 2 feasibility, revocation,
	// pin and explicit-override policy — a local benchmark never
	// bypasses those hard invariants (ARCHITECTURE.md §8 step 3).
	LocalBenchmarks []BenchmarkEvidence
	// CommunityBenchmarks are verified trusted community benchmark
	// submissions (workstream 3H, from bench.CommunityStore):
	// ARCHITECTURE.md §8 step 3 "then trusted comparable measurements"
	// and §11 Phase 3 "Local measurements outrank comparable trusted
	// community results". Community evidence is SECONDARY: it ranks
	// eligible candidates only when NO candidate carries matching local
	// benchmark evidence, and it never bypasses stage-1 compatibility,
	// stage-2 feasibility, pins, revocations or explicit overrides.
	CommunityBenchmarks []BenchmarkEvidence
}

// BenchmarkShape records the local measurement settings that must match
// across engines in addition to the model, hardware and runtime profile.
type BenchmarkShape struct {
	Method          string
	ProtocolVersion int
	PromptTokens    int
	GenTokens       int
	BatchSize       int
	DriverVersion   string
}

// BenchmarkEvidence is one benchmark measurement the resolver may use for
// stage-3 preference ranking (workstream 2D for local records, 3H for
// verified community submissions). It is the resolver-side projection of a
// bench.Record or a bench.CommunitySubmission: identity fields match the
// 2C comparability key, metric fields the median measurements.
type BenchmarkEvidence struct {
	// Shape applies to local records only. Signed community submissions
	// keep their separate comparability contract.
	Shape BenchmarkShape
	// EngineDigest is the measured engine package/install digest
	// (matched against the candidate artifact SHA256).
	EngineDigest string
	// ExecutableSHA256 is the measured engine executable digest
	// (alternative match against the candidate executable SHA256).
	ExecutableSHA256 string
	// ModelSetDigest is the measured model set digest; evidence only
	// ranks candidates for the identical model set.
	ModelSetDigest string
	// HardwareFingerprint is the measuring host's 2C hardware
	// fingerprint; evidence only ranks on the identical host.
	HardwareFingerprint string
	// ProfileFingerprint is the 2A profile fingerprint the measurement
	// ran under.
	ProfileFingerprint string
	// GenTokensPerSec is the measured generation throughput.
	GenTokensPerSec float64
	// PrefillTokensPerSec is the measured prompt throughput.
	PrefillTokensPerSec float64
	// TTFTMs is the measured time to first token.
	TTFTMs float64
	// EndToEndMs is the measured end-to-end completion latency.
	EndToEndMs float64
	// PeakRSSBytes is the measured engine process peak RSS.
	PeakRSSBytes uint64
	// MeasuredAt is the RFC 3339 UTC measurement timestamp.
	MeasuredAt string
	// SourceLabel is the provenance label of a trusted community
	// submission (3H); empty for local measurements.
	SourceLabel string
}

// Rejection is one structured, explainable candidate failure. Every
// candidate that does not survive is rejected with a Rejection — candidates
// are never silently dropped.
type Rejection struct {
	// Name is the engine family identifier.
	Name string
	// Variant is the variant slug.
	Variant string
	// Digest is the candidate archive/asset SHA-256.
	Digest string
	// Stage is the phase that rejected the candidate.
	Stage Stage
	// ModelMismatch identifies a known format or architecture mismatch.
	ModelMismatch bool
	// Reason is the concrete, human-readable failure reason.
	Reason string
}

// SelectedCandidate is the winning selection: the artifact, its local
// install state, the feasibility verdict and the effective runtime profile.
type SelectedCandidate struct {
	// Artifact is the selected registry artifact. For a locally installed
	// engine whose digest is no longer listed in the snapshot, this is
	// synthesized from the install record (fields the record does not
	// carry are empty).
	Artifact store.RegistryArtifact
	// Installed is the local install record when the engine is already
	// installed locally; nil otherwise.
	Installed *store.EngineInstall
	// NeedsInstall is true when the engine must be downloaded and
	// installed before first run.
	NeedsInstall bool
	// Fit is the stage-2 feasibility verdict.
	Fit FitClass
	// MemoryEstimate is the advisory memory estimate (1I) for this
	// candidate with the effective options.
	MemoryEstimate hwdetect.MemoryEstimate
	// EffectiveOptions is the normalized runtime profile after resolver
	// decisions (e.g. gpu_layers=-1 for a full CUDA fit, or the proposed
	// partial-offload layer count).
	EffectiveOptions adapters.RuntimeOptions
	// ProposedGPULayers is the proposed partial-offload layer count when
	// Fit is FitPartialOffload; nil otherwise.
	ProposedGPULayers *int
	// Notes records every candidate-level note: fit explanations, PTX-JIT
	// coverage, install state and uncertainties.
	Notes []string
}

// Decision is the full, deterministic resolver outcome. Resolve returns a
// Decision EVEN on error so callers can still print `--explain`
// diagnostics when nothing fits (ARCHITECTURE.md §8).
type Decision struct {
	// Selected is the winning candidate; nil when nothing fit.
	Selected *SelectedCandidate
	// RankReason explains why the winner was chosen, stating the v1 static
	// preference heuristic explicitly.
	RankReason string
	// HardwareEvidence are the deterministic host-snapshot evidence lines
	// the decision was made from.
	HardwareEvidence []string
	// Uncertainties are the unresolved compatibility/feasibility caveats of
	// the selected candidate (empty when nothing was selected).
	Uncertainties []string
	// Rejections are all rejected candidates, sorted deterministically by
	// stage order, then name, variant, digest and reason.
	Rejections []Rejection
	// Remedies are concrete next steps when nothing fit.
	Remedies []string
}

// ErrNoCompatibleEngine is the sentinel error returned (wrapped in a
// *NoFitError) when no candidate is both compatible and feasible.
var ErrNoCompatibleEngine = errors.New("resolver: no compatible engine")

// NoFitError wraps ErrNoCompatibleEngine with the concrete rejection
// summary and remedies, so callers can both errors.Is-compare and print
// actionable diagnostics (ARCHITECTURE.md §8: "return concrete constraints
// and remedies rather than an opaque spawn error").
type NoFitError struct {
	// Rejections is the deterministic rejection summary of all candidates.
	Rejections []Rejection
	// Remedies are the concrete next steps.
	Remedies []string
}

// Error implements error. The remedies are ALWAYS appended when present —
// even when NO candidate was rejected at all (the empty-pool case: zero
// registry candidates and zero local installs produce no rejections), so a
// zero-engine host still prints actionable next steps instead of the bare
// sentinel message.
func (e *NoFitError) Error() string {
	var b strings.Builder
	b.WriteString("resolver: no compatible engine")
	if len(e.Rejections) > 0 {
		b.WriteString(": ")
		const maxShown = 8
		for i, r := range e.Rejections {
			if i >= maxShown {
				fmt.Fprintf(&b, "; and %d more rejected candidate(s)", len(e.Rejections)-maxShown)
				break
			}
			if i > 0 {
				b.WriteString("; ")
			}
			fmt.Fprintf(&b, "[%s] %s/%s@%s: %s", r.Stage, r.Name, r.Variant, shortDigest(r.Digest), r.Reason)
		}
	}
	if len(e.Remedies) > 0 {
		b.WriteString(" | remedies: ")
		for i, m := range e.Remedies {
			if i > 0 {
				b.WriteString(" | ")
			}
			b.WriteString(m)
		}
	}
	return b.String()
}

// Unwrap makes errors.Is(err, ErrNoCompatibleEngine) true.
func (e *NoFitError) Unwrap() error { return ErrNoCompatibleEngine }

// shortDigest renders the first 12 hex characters of a digest for compact
// messages; shorter values pass through unchanged.
func shortDigest(d string) string {
	if len(d) <= 12 {
		return d
	}
	return d[:12]
}
