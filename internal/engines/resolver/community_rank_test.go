package resolver

import (
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/store"
)

// This file is the workstream 3H gate for the tier-2 trusted community
// benchmark ranking: community evidence is SECONDARY evidence between
// local measurements and the static heuristic. Local measurements always
// outrank comparable trusted community results (ARCHITECTURE.md §11
// Phase 3 exit criterion), non-matching evidence is ignored, and
// community evidence NEVER bypasses pins, revocations, compatibility or
// feasibility.

// communityEvidenceFor builds trusted community benchmark evidence for an
// artifact on the test host (evidenceFor plus the provenance label).
func communityEvidenceFor(a store.RegistryArtifact, gen float64, verifiedAt, source string) BenchmarkEvidence {
	ev := evidenceFor(a, gen, verifiedAt)
	ev.SourceLabel = source
	return ev
}

// TestCommunityNeverOutranksLocalBenchmark is the Phase 3 exit proof:
// candidate A carries a matching LOCAL benchmark (500 tok/s) while
// candidate B carries a trusted COMMUNITY benchmark claiming 9000 tok/s —
// candidate A STILL wins (tier 1 > tier 2) and the explain report cites
// the matching local benchmark, never the community claim
// (ARCHITECTURE.md §11: "Local measurements outrank comparable trusted
// community results").
func TestCommunityNeverOutranksLocalBenchmark(t *testing.T) {
	model := smallModel()
	avx2, generic := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), model)
	req.Candidates = []store.RegistryArtifact{avx2, generic}
	req.HostFingerprint = dig("host-a")
	req.OptimizeGoal = "throughput"
	// The LOCAL measurement belongs to the candidate the static order
	// would NOT pick (generic), proving the tier-1 pass — not the static
	// order — selects the winner.
	req.LocalBenchmarks = []BenchmarkEvidence{
		withIdentity(evidenceFor(generic, 500, "2026-01-01T00:00:00Z"), model, req.HostFingerprint),
	}
	req.CommunityBenchmarks = []BenchmarkEvidence{
		withIdentity(communityEvidenceFor(avx2, 9000, "2026-01-03T00:00:00Z", "community@example.invalid"), model, req.HostFingerprint),
	}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Fatalf("selected = %+v, want the locally measured cpu-generic candidate (local outranks community)", dec.Selected)
	}
	if !strings.Contains(dec.RankReason, "ranked by matching local benchmark") {
		t.Errorf("RankReason = %q, want the matching local benchmark citation", dec.RankReason)
	}
	if strings.Contains(dec.RankReason, "trusted community benchmark") {
		t.Errorf("RankReason = %q, must not cite the community benchmark when a local one matches", dec.RankReason)
	}
	if strings.Contains(dec.RankReason, "9000.0 gen tok/s") {
		t.Errorf("RankReason = %q, must never cite the faster community claim over a local measurement", dec.RankReason)
	}
	report := FormatExplain(dec)
	if !strings.Contains(report, "matching local benchmark") {
		t.Errorf("explain report lacks the local benchmark citation:\n%s", report)
	}
}

// TestCommunityRanksOverStaticFallback verifies tier 2: with NO local
// benchmarks, a candidate with matching trusted community evidence wins
// over an unmeasured candidate (and over the static order), and
// FormatExplain cites the trusted community benchmark.
func TestCommunityRanksOverStaticFallback(t *testing.T) {
	model := smallModel()
	avx2, generic := cpuVariantArtifacts()

	t.Run("community-measured beats unmeasured", func(t *testing.T) {
		req := baseRequest(baseSnapshot(), model)
		req.Candidates = []store.RegistryArtifact{avx2, generic}
		req.HostFingerprint = dig("host-a")
		req.OptimizeGoal = "throughput"
		// The static order prefers cpu-avx2; the community measurement
		// says the unpreferred cpu-generic is faster.
		req.CommunityBenchmarks = []BenchmarkEvidence{
			withIdentity(communityEvidenceFor(generic, 500, "2026-01-02T00:00:00Z", "community@example.invalid/report-1"), model, req.HostFingerprint),
		}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: %v", err)
		}
		if dec.Selected.Artifact.Variant != "cpu-generic" {
			t.Errorf("selected = %s, want the community-measured cpu-generic", dec.Selected.Artifact.Variant)
		}
		for _, want := range []string{
			"ranked by trusted community benchmark",
			"500.0 gen tok/s",
			"community@example.invalid/report-1",
			"hw=" + shortDigest(req.HostFingerprint),
		} {
			if !strings.Contains(dec.RankReason, want) {
				t.Errorf("RankReason lacks %q:\n%s", want, dec.RankReason)
			}
		}
		report := FormatExplain(dec)
		if !strings.Contains(report, "trusted community benchmark") {
			t.Errorf("explain report lacks the community citation:\n%s", report)
		}
	})

	t.Run("faster community-measured candidate wins", func(t *testing.T) {
		req := baseRequest(baseSnapshot(), model)
		req.Candidates = []store.RegistryArtifact{avx2, generic}
		req.HostFingerprint = dig("host-a")
		req.OptimizeGoal = "throughput"
		req.CommunityBenchmarks = []BenchmarkEvidence{
			withIdentity(communityEvidenceFor(avx2, 100, "2026-01-01T00:00:00Z", "src-a"), model, req.HostFingerprint),
			withIdentity(communityEvidenceFor(generic, 500, "2026-01-01T00:00:00Z", "src-b"), model, req.HostFingerprint),
		}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: %v", err)
		}
		if dec.Selected.Artifact.Variant != "cpu-generic" {
			t.Errorf("selected = %s, want the faster community-measured cpu-generic", dec.Selected.Artifact.Variant)
		}
		if !strings.Contains(dec.RankReason, "trusted community benchmark") {
			t.Errorf("RankReason = %q, want the community citation", dec.RankReason)
		}
	})
}

// TestCommunityMismatchedEvidenceIgnored verifies community evidence from
// another host, another model set or another profile is IGNORED: the
// exact v1 static heuristic and explanation apply unchanged.
func TestCommunityMismatchedEvidenceIgnored(t *testing.T) {
	model := smallModel()
	avx2, generic := cpuVariantArtifacts()

	cases := map[string]func(req *Request){
		"hardware fingerprint mismatch": func(req *Request) {
			req.HostFingerprint = dig("host-a")
			req.CommunityBenchmarks = []BenchmarkEvidence{
				withIdentity(communityEvidenceFor(generic, 500, "2026-01-01T00:00:00Z", "src"), model, dig("host-b")),
				withIdentity(communityEvidenceFor(avx2, 100, "2026-01-01T00:00:00Z", "src"), model, dig("host-c")),
			}
		},
		"model set digest mismatch": func(req *Request) {
			req.HostFingerprint = dig("host-a")
			other := smallModel()
			other.SetDigest = dig("other-model")
			req.CommunityBenchmarks = []BenchmarkEvidence{
				withIdentity(communityEvidenceFor(generic, 500, "2026-01-01T00:00:00Z", "src"), other, req.HostFingerprint),
				withIdentity(communityEvidenceFor(avx2, 100, "2026-01-01T00:00:00Z", "src"), other, req.HostFingerprint),
			}
		},
		"profile fingerprint mismatch": func(req *Request) {
			req.HostFingerprint = dig("host-a")
			req.ProfileFingerprint = dig("requested-profile")
			req.CommunityBenchmarks = []BenchmarkEvidence{
				withIdentity(communityEvidenceFor(generic, 500, "2026-01-01T00:00:00Z", "src"), model, req.HostFingerprint),
				withIdentity(communityEvidenceFor(avx2, 100, "2026-01-01T00:00:00Z", "src"), model, req.HostFingerprint),
			}
			// Evidence carries ProfileFingerprint "PROF" — nothing
			// matches the requested profile fingerprint.
		},
	}
	for name, setup := range cases {
		t.Run(name, func(t *testing.T) {
			req := baseRequest(baseSnapshot(), model)
			req.Candidates = []store.RegistryArtifact{avx2, generic}
			setup(&req)
			dec, err := Resolve(req)
			if err != nil {
				t.Fatalf("Resolve: %v", err)
			}
			// The static heuristic picks cpu-avx2 over cpu-generic.
			if dec.Selected.Artifact.Variant != "cpu-avx2" {
				t.Errorf("selected = %s, want the static cpu-avx2 pick", dec.Selected.Artifact.Variant)
			}
			if !strings.Contains(dec.RankReason, "static preference heuristic") {
				t.Errorf("RankReason = %q, want the static heuristic explanation", dec.RankReason)
			}
			if strings.Contains(dec.RankReason, "trusted community benchmark") {
				t.Errorf("RankReason = %q, must not cite non-matching community evidence", dec.RankReason)
			}
		})
	}
}

// TestCommunityNeverBypassesRevocation verifies a revoked digest is NEVER
// selected by community evidence: the revoked candidate is rejected in
// stage 1, so its (fastest) community claim can never rank.
func TestCommunityNeverBypassesRevocation(t *testing.T) {
	model := smallModel()
	avx2, generic := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), model)
	req.Candidates = []store.RegistryArtifact{avx2, generic}
	req.Revoked = map[string]bool{avx2.SHA256: true}
	req.HostFingerprint = dig("host-a")
	req.OptimizeGoal = "throughput"
	req.CommunityBenchmarks = []BenchmarkEvidence{
		// The fastest community claim belongs to the REVOKED digest.
		withIdentity(communityEvidenceFor(avx2, 5000, "2026-01-03T00:00:00Z", "src"), model, req.HostFingerprint),
	}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected.Artifact.SHA256 == avx2.SHA256 {
		t.Error("the revoked digest was selected despite revocation")
	}
	if dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Errorf("selected = %s, want the non-revoked cpu-generic", dec.Selected.Artifact.Variant)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "cpu-avx2")
	if rej == nil || !strings.Contains(rej.Reason, "revoked") {
		t.Errorf("rejection = %+v, want the revocation", rej)
	}
	// With no matching community evidence left, the static heuristic
	// explains and the revoked claim is never cited.
	if !strings.Contains(dec.RankReason, "static preference heuristic") {
		t.Errorf("RankReason = %q, want the static heuristic", dec.RankReason)
	}
	if strings.Contains(dec.RankReason, "5000.0 gen tok/s") {
		t.Errorf("RankReason = %q, must never cite the revoked community claim", dec.RankReason)
	}
}

// TestCommunityNeverBypassesInstalledPin verifies an installed pin is
// NEVER bypassed by faster community evidence: the unpinned digest is
// rejected in stage 1, so its claim can never rank; the pinned candidate's
// own (slower) community evidence is cited.
func TestCommunityNeverBypassesInstalledPin(t *testing.T) {
	model := smallModel()
	pinned, _ := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), model)

	// A second cpu-avx2 artifact (unpinned) plus the pinned installed
	// digest.
	unpinned := pinned
	unpinned.SHA256 = dig("avx2-unpinned")
	unpinned.ExecutableSHA256 = dig("avx2-unpinned/exe")

	inst := installRecord(pinned)
	req.Inventory.Installs[pinned.SHA256] = inst
	req.Inventory.Pointers["llama.cpp/cpu-avx2"] = store.EnginePointer{
		ActiveDigest:        pinned.SHA256,
		LastKnownGoodDigest: pinned.SHA256,
		PinnedDigest:        pinned.SHA256,
	}
	req.Candidates = []store.RegistryArtifact{pinned, unpinned}
	req.HostFingerprint = dig("host-a")
	req.OptimizeGoal = "throughput"
	req.CommunityBenchmarks = []BenchmarkEvidence{
		// The fastest community claim belongs to the UNPINNED digest.
		withIdentity(communityEvidenceFor(unpinned, 5000, "2026-01-03T00:00:00Z", "src"), model, req.HostFingerprint),
		withIdentity(communityEvidenceFor(pinned, 100, "2026-01-01T00:00:00Z", "src"), model, req.HostFingerprint),
	}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected.Artifact.SHA256 != pinned.SHA256 {
		t.Errorf("selected = %s, want the pinned digest %s", shortDigest(dec.Selected.Artifact.SHA256), shortDigest(pinned.SHA256))
	}
	if rej := findRejection(dec.Rejections, "llama.cpp", "cpu-avx2"); rej == nil || !strings.Contains(rej.Reason, "pinned") {
		t.Errorf("the unpinned digest must be rejected by the pin policy; rejections: %+v", dec.Rejections)
	}
	// The pinned candidate's own (slower) community evidence is cited,
	// never the unpinned one.
	if !strings.Contains(dec.RankReason, "100.0 gen tok/s") {
		t.Errorf("RankReason = %q, want the pinned candidate's community evidence", dec.RankReason)
	}
	if strings.Contains(dec.RankReason, "5000.0 gen tok/s") {
		t.Errorf("RankReason = %q, must never cite the unpinned community claim", dec.RankReason)
	}
}
