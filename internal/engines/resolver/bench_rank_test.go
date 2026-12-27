package resolver

import (
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

// This file is the workstream 2D gate for the stage-3 local benchmark
// preference ranking: matching evidence overrides the static heuristic
// (and FormatExplain cites the concrete measurement), mismatched
// evidence is ignored, and the hard invariants — installed pins,
// revocations, compatibility and feasibility — are NEVER bypassed by a
// faster local measurement (ARCHITECTURE.md §8).

// evidenceFor builds benchmark evidence for an artifact on the test host.
func evidenceFor(a store.RegistryArtifact, gen float64, measuredAt string) BenchmarkEvidence {
	return BenchmarkEvidence{
		EngineDigest:        a.SHA256,
		ExecutableSHA256:    a.ExecutableSHA256,
		ModelSetDigest:      "MODEL", // replaced by the caller's model digest
		HardwareFingerprint: "HW",    // replaced by the caller's host fingerprint
		ProfileFingerprint:  "PROF",
		GenTokensPerSec:     gen,
		PrefillTokensPerSec: gen * 2,
		TTFTMs:              1.5,
		EndToEndMs:          12.0,
		PeakRSSBytes:        2 << 30,
		MeasuredAt:          measuredAt,
	}
}

// TestBenchmarkRanksMeasuredCandidateOverStatic verifies that a measured
// candidate overrides the v1 static preference (the static order would
// pick cpu-avx2; the measurement says cpu-generic is faster) and that the
// explain report cites the concrete measurement.
func TestBenchmarkRanksMeasuredCandidateOverStatic(t *testing.T) {
	host := baseSnapshot()
	model := smallModel()
	req := baseRequest(host, model)
	avx2, generic := cpuVariantArtifacts()
	req.Candidates = []store.RegistryArtifact{avx2, generic}
	req.HostFingerprint = dig("host-a")
	req.OptimizeGoal = "throughput"
	req.LocalBenchmarks = []BenchmarkEvidence{
		withIdentity(evidenceFor(avx2, 100, "2026-01-01T00:00:00Z"), model, req.HostFingerprint),
		withIdentity(evidenceFor(generic, 500, "2026-01-02T00:00:00Z"), model, req.HostFingerprint),
	}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Fatalf("selected = %+v, want the measured cpu-generic candidate", dec.Selected)
	}
	for _, want := range []string{
		"ranked by matching local benchmark",
		"goal=throughput",
		"500.0 gen tok/s",
		"TTFT 1.5 ms",
		"hw=" + shortDigest(req.HostFingerprint),
		"profile=" + shortDigest("PROF"),
	} {
		if !strings.Contains(dec.RankReason, want) {
			t.Errorf("RankReason lacks %q:\n%s", want, dec.RankReason)
		}
	}
	// FormatExplain surfaces the cited measurement under the ranking
	// reason section.
	report := FormatExplain(dec)
	if !strings.Contains(report, "ranking reason:") || !strings.Contains(report, "500.0 gen tok/s") {
		t.Errorf("explain report lacks the measured evidence:\n%s", report)
	}
}

func TestBenchmarkRanksOneLocalWorkload(t *testing.T) {
	avx2, generic := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), smallModel())
	req.Candidates = []store.RegistryArtifact{avx2, generic}
	req.HostFingerprint, req.OptimizeGoal = dig("host"), OptimizeGoalThroughput
	const older, newer = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"
	server := BenchmarkShape{Method: "server-api", ProtocolVersion: 2, PromptTokens: 64, GenTokens: 32}
	kernel := BenchmarkShape{Method: "llama-bench", ProtocolVersion: 1, PromptTokens: 64, GenTokens: 32}
	sample := func(a store.RegistryArtifact, shape BenchmarkShape, speed float64, date string) BenchmarkEvidence {
		ev := withIdentity(evidenceFor(a, speed, date), req.Model, req.HostFingerprint)
		ev.Shape = shape
		return ev
	}
	winner := sample(generic, server, 200, older)
	check := func(t *testing.T, r Request, records ...BenchmarkEvidence) {
		t.Helper()
		for range 2 {
			r.LocalBenchmarks = records
			dec, err := Resolve(r)
			if err != nil {
				t.Fatal(err)
			}
			if dec.Selected.Artifact.SHA256 != generic.SHA256 || !strings.Contains(dec.RankReason, "200.0 gen tok/s") {
				t.Fatalf("want the generic engine and its comparable sample, got %s: %s", dec.Selected.Artifact.Variant, dec.RankReason)
			}
			if !strings.Contains(dec.RankReason, "prompt=64, gen=32") {
				t.Errorf("missing measured prompt and generation sizes: %s", dec.RankReason)
			}
			slices.Reverse(records)
		}
	}
	t.Run("server beats newer kernel measurements", func(t *testing.T) {
		check(t, req, winner, sample(avx2, kernel, 9000, newer), sample(generic, kernel, 8000, newer))
	})
	t.Run("ineligible server does not hide kernel results", func(t *testing.T) {
		r := req
		r.PreferInstalled = true
		r.Inventory = store.NewEngineInventoryDoc()
		r.Inventory.Installs[generic.SHA256] = installRecord(generic)
		check(t, r, sample(generic, kernel, 200, older), sample(avx2, server, 9000, newer))
	})
	t.Run("revoked package with the same executable", func(t *testing.T) {
		r := req
		stale := sample(avx2, server, 9000, newer)
		stale.EngineDigest = dig("revoked-release")
		r.Revoked = map[string]bool{stale.EngineDigest: true}
		check(t, r, sample(generic, kernel, 200, older), stale)
	})
	t.Run("latest measurement within the chosen workload", func(t *testing.T) {
		check(t, req, winner, sample(avx2, server, 9000, older), sample(avx2, server, 100, newer))
	})
	t.Run("other profile cannot extend coverage", func(t *testing.T) {
		other := sample(avx2, server, 9000, older)
		other.ProfileFingerprint = "other"
		check(t, req, sample(generic, server, 200, newer), other)
	})
	t.Run("coverage counts eligible engines once", func(t *testing.T) {
		long := server
		long.PromptTokens = 2048
		check(t, req, winner, sample(avx2, server, 100, older),
			sample(avx2, long, 9000, newer), sample(avx2, long, 9001, newer))
	})
	t.Run("newer shape wins equal coverage", func(t *testing.T) {
		short := server
		short.GenTokens = 4
		check(t, req, sample(generic, server, 200, newer), sample(avx2, short, 9000, older))
	})
	t.Run("equal coverage and time use stable shape order", func(t *testing.T) {
		long := server
		long.GenTokens = 128
		check(t, req, winner, sample(avx2, long, 9000, older))
	})
}

// TestBenchmarkBalancedAndLatencyGoals verifies that the balanced (including
// empty default), throughput, latency and memory goals each differentiate the
// ranking on the same measured candidate set and invert the v1 static winner.
func TestBenchmarkBalancedAndLatencyGoals(t *testing.T) {
	model := smallModel()
	host := withVulkanDevice(withRTX3090(baseSnapshot()))
	cands := standardCandidates()
	cuda, vk, avx2, generic := cands[0], cands[1], cands[2], cands[3]
	slim := baseArtifact("llama.cpp", "cpu-slim", "cpu")
	allCands := []store.RegistryArtifact{cuda, vk, avx2, generic, slim}

	// Sanity check: without benchmarks, the v1 static heuristic picks cuda12.
	staticReq := baseRequest(host, model)
	staticReq.Candidates = allCands
	staticDec, err := Resolve(staticReq)
	if err != nil {
		t.Fatalf("Resolve(static): %v", err)
	}
	if staticDec.Selected.Artifact.Variant != "cuda12" {
		t.Fatalf("static selected = %s, want cuda12", staticDec.Selected.Artifact.Variant)
	}

	hostFP := dig("host-a")
	ev := func(a store.RegistryArtifact, gen, ttft float64, rss uint64) BenchmarkEvidence {
		b := withIdentity(evidenceFor(a, gen, "2026-01-01T00:00:00Z"), model, hostFP)
		b.TTFTMs = ttft
		b.PeakRSSBytes = rss
		return b
	}
	// Shared measurements where the static winner (cuda12) loses every goal,
	// and each goal selects a distinct winner:
	//   - throughput -> vulkan (400 tok/s)
	//   - latency    -> cpu-avx2 (TTFT 1.0 ms)
	//   - balanced   -> cpu-generic (0.5*(300/400) + 0.3*(1/2) + 0.2*(1/2) = 0.625)
	//   - memory     -> cpu-slim (1 GiB peak RSS with positive throughput)
	benchmarks := []BenchmarkEvidence{
		ev(cuda, 100, 100, 8<<30),
		ev(vk, 400, 500, 8<<30),
		ev(avx2, 50, 1, 8<<30),
		ev(generic, 300, 2, 2<<30),
		ev(slim, 40, 500, 1<<30),
	}

	cases := []struct {
		name        string
		goal        string
		wantVariant string
		wantReason  string
	}{
		{name: "default balanced", goal: "", wantVariant: "cpu-generic", wantReason: "goal=balanced"},
		{name: "balanced", goal: "balanced", wantVariant: "cpu-generic", wantReason: "goal=balanced"},
		{name: "throughput", goal: "throughput", wantVariant: "vulkan", wantReason: "goal=throughput"},
		{name: "latency", goal: "latency", wantVariant: "cpu-avx2", wantReason: "goal=latency"},
		{name: "memory", goal: "memory", wantVariant: "cpu-slim", wantReason: "goal=memory"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := baseRequest(host, model)
			req.Candidates = allCands
			req.HostFingerprint = hostFP
			req.OptimizeGoal = tc.goal
			req.LocalBenchmarks = benchmarks
			dec, err := Resolve(req)
			if err != nil {
				t.Fatalf("Resolve(%s): %v", tc.name, err)
			}
			if dec.Selected.Artifact.Variant != tc.wantVariant {
				t.Errorf("%s selected = %s, want %s (reason: %s)", tc.name, dec.Selected.Artifact.Variant, tc.wantVariant, dec.RankReason)
			}
			if !strings.Contains(dec.RankReason, tc.wantReason) {
				t.Errorf("%s RankReason = %q, want %q", tc.name, dec.RankReason, tc.wantReason)
			}
		})
	}

	t.Run("memory ignores unmeasured zero RSS winner", func(t *testing.T) {
		req := baseRequest(host, model)
		req.Candidates = allCands
		req.HostFingerprint = hostFP
		req.OptimizeGoal = OptimizeGoalMemory
		req.LocalBenchmarks = []BenchmarkEvidence{
			ev(cuda, 400, 10, 0),
			ev(slim, 40, 500, 1<<30),
		}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve(memory unmeasured): %v", err)
		}
		if dec.Selected.Artifact.Variant != "cpu-slim" {
			t.Errorf("selected = %s, want cpu-slim over unmeasured PeakRSSBytes=0 (reason: %s)", dec.Selected.Artifact.Variant, dec.RankReason)
		}
	})
}

// withIdentity stamps the model set and host fingerprints onto evidence.
func withIdentity(ev BenchmarkEvidence, model store.ModelSet, hostFP string) BenchmarkEvidence {
	ev.ModelSetDigest = model.SetDigest
	ev.HardwareFingerprint = hostFP
	return ev
}

// TestBenchmarkMismatchedEvidenceIgnored verifies evidence from another
// host, another model set or another profile is IGNORED: the exact v1
// static heuristic and explanation apply unchanged.
func TestBenchmarkMismatchedEvidenceIgnored(t *testing.T) {
	model := smallModel()
	avx2, generic := cpuVariantArtifacts()

	cases := map[string]func(req *Request, avx2, generic store.RegistryArtifact){
		"hardware fingerprint mismatch": func(req *Request, avx2, generic store.RegistryArtifact) {
			req.HostFingerprint = dig("host-a")
			req.LocalBenchmarks = []BenchmarkEvidence{
				withIdentity(evidenceFor(generic, 500, "2026-01-01T00:00:00Z"), model, dig("host-b")),
				withIdentity(evidenceFor(avx2, 100, "2026-01-01T00:00:00Z"), model, dig("host-a")),
			}
			// Only the avx2 evidence matches the host, but the generic
			// evidence must NOT drag the ranking: with a single match
			// the measured candidate is avx2 anyway — make BOTH
			// mismatched instead to prove the static fallback.
			req.LocalBenchmarks[1] = withIdentity(evidenceFor(avx2, 100, "2026-01-01T00:00:00Z"), model, dig("host-c"))
		},
		"model set digest mismatch": func(req *Request, avx2, generic store.RegistryArtifact) {
			req.HostFingerprint = dig("host-a")
			other := smallModel()
			other.SetDigest = dig("other-model")
			req.LocalBenchmarks = []BenchmarkEvidence{
				withIdentity(evidenceFor(generic, 500, "2026-01-01T00:00:00Z"), other, req.HostFingerprint),
				withIdentity(evidenceFor(avx2, 100, "2026-01-01T00:00:00Z"), other, req.HostFingerprint),
			}
		},
		"profile fingerprint mismatch": func(req *Request, avx2, generic store.RegistryArtifact) {
			req.HostFingerprint = dig("host-a")
			req.ProfileFingerprint = dig("requested-profile")
			req.LocalBenchmarks = []BenchmarkEvidence{
				withIdentity(evidenceFor(generic, 500, "2026-01-01T00:00:00Z"), model, req.HostFingerprint),
				withIdentity(evidenceFor(avx2, 100, "2026-01-01T00:00:00Z"), model, req.HostFingerprint),
			}
			// Evidence carries ProfileFingerprint "PROF" — nothing
			// matches the requested profile fingerprint.
		},
	}
	for name, setup := range cases {
		t.Run(name, func(t *testing.T) {
			req := baseRequest(baseSnapshot(), model)
			req.Candidates = []store.RegistryArtifact{avx2, generic}
			setup(&req, avx2, generic)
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
			if strings.Contains(dec.RankReason, "local benchmark") {
				t.Errorf("RankReason = %q, must not cite local benchmarks", dec.RankReason)
			}
		})
	}
}

// TestBenchmarkNeverBypassesInstalledPin verifies an installed pin is
// NEVER bypassed by a faster unpinned local benchmark: the unpinned
// digest is rejected in stage 1, so its evidence can never rank.
func TestBenchmarkNeverBypassesInstalledPin(t *testing.T) {
	model := smallModel()
	pinned, _ := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), model)

	// A second cpu-avx2 artifact (unpinned, newer recipe revision) plus
	// the pinned installed digest.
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
	req.LocalBenchmarks = []BenchmarkEvidence{
		// The fastest measurement belongs to the UNPINNED digest.
		withIdentity(evidenceFor(unpinned, 5000, "2026-01-03T00:00:00Z"), model, req.HostFingerprint),
		withIdentity(evidenceFor(pinned, 100, "2026-01-01T00:00:00Z"), model, req.HostFingerprint),
	}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected.Artifact.SHA256 != pinned.SHA256 {
		t.Errorf("selected = %s, want the pinned digest %s", dec.Selected.Artifact.SHA256[:12], pinned.SHA256[:12])
	}
	if rej := findRejection(dec.Rejections, "llama.cpp", "cpu-avx2"); rej == nil || !strings.Contains(rej.Reason, "pinned") {
		t.Errorf("the unpinned digest must be rejected by the pin policy; rejections: %+v", dec.Rejections)
	}
	// The pinned candidate's own (slower) evidence is cited, never the
	// unpinned one.
	if !strings.Contains(dec.RankReason, "100.0 gen tok/s") {
		t.Errorf("RankReason = %q, want the pinned candidate's measured evidence", dec.RankReason)
	}
	if strings.Contains(dec.RankReason, "5000.0 gen tok/s") {
		t.Errorf("RankReason = %q, must never cite the unpinned benchmark", dec.RankReason)
	}
}

// TestBenchmarkNeverSelectsRevoked verifies a revoked digest is NEVER
// selected even with the fastest local benchmark.
func TestBenchmarkNeverSelectsRevoked(t *testing.T) {
	model := smallModel()
	avx2, generic := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), model)
	req.Candidates = []store.RegistryArtifact{avx2, generic}
	req.Revoked = map[string]bool{avx2.SHA256: true}
	req.HostFingerprint = dig("host-a")
	req.OptimizeGoal = "throughput"
	req.LocalBenchmarks = []BenchmarkEvidence{
		// The fastest measurement belongs to the REVOKED digest.
		withIdentity(evidenceFor(avx2, 5000, "2026-01-03T00:00:00Z"), model, req.HostFingerprint),
	}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected.Artifact.SHA256 == avx2.SHA256 {
		t.Errorf("the revoked digest was selected despite revocation")
	}
	if dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Errorf("selected = %s, want the non-revoked cpu-generic", dec.Selected.Artifact.Variant)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "cpu-avx2")
	if rej == nil || !strings.Contains(rej.Reason, "revoked") {
		t.Errorf("rejection = %+v, want the revocation", rej)
	}
	// With no matching evidence left, the static heuristic explains.
	if !strings.Contains(dec.RankReason, "static preference heuristic") {
		t.Errorf("RankReason = %q, want the static heuristic", dec.RankReason)
	}
}

// TestBenchmarkMatchesExecutableSHA verifies evidence also matches by the
// executable digest (an engine measured through its binary identity).
func TestBenchmarkMatchesExecutableSHA(t *testing.T) {
	model := smallModel()
	avx2, generic := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), model)
	req.Candidates = []store.RegistryArtifact{avx2, generic}
	req.HostFingerprint = dig("host-a")
	req.OptimizeGoal = "throughput"
	ev := withIdentity(evidenceFor(generic, 500, "2026-01-01T00:00:00Z"), model, req.HostFingerprint)
	ev.EngineDigest = "" // match exclusively by executable digest
	req.LocalBenchmarks = []BenchmarkEvidence{ev}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Errorf("selected = %s, want the executable-digest-matched cpu-generic", dec.Selected.Artifact.Variant)
	}
	if !strings.Contains(dec.RankReason, "local benchmark") {
		t.Errorf("RankReason = %q, want the local benchmark citation", dec.RankReason)
	}
}

// TestBenchmarkUnknownGoalRejected verifies an unknown OptimizeGoal fails
// validation loudly.
func TestBenchmarkUnknownGoalRejected(t *testing.T) {
	req := baseRequest(baseSnapshot(), smallModel())
	req.OptimizeGoal = "fastest"
	if _, err := Resolve(req); err == nil {
		t.Error("Resolve must reject an unknown optimize goal")
	}
}
