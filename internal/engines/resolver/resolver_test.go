package resolver

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Scenario 1: RTX 3090 host (SM 8.6, 24 GiB VRAM, AVX2 CPU, glibc 2.39)
// picks cuda12 (FitFull) over vulkan, cpu-avx2 and cpu-generic.
func TestScenarioRTX3090PicksCUDA(t *testing.T) {
	host := withRTX3090(withVulkanDevice(baseSnapshot()))
	req := baseRequest(host, smallModel())
	req.Candidates = standardCandidates()

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil {
		t.Fatalf("Resolve: no selection; rejections: %+v", dec.Rejections)
	}
	if got := dec.Selected.Artifact.Variant; got != "cuda12" {
		t.Errorf("selected variant = %q, want cuda12", got)
	}
	if dec.Selected.Fit != FitFull {
		t.Errorf("selected fit = %q, want %q", dec.Selected.Fit, FitFull)
	}
	if !dec.Selected.NeedsInstall {
		t.Errorf("NeedsInstall = false, want true for a fresh registry selection (engine not installed)")
	}
	if dec.Selected.Installed != nil {
		t.Errorf("Installed = %+v, want nil", dec.Selected.Installed)
	}
	if dec.Selected.EffectiveOptions.GPULayers == nil || *dec.Selected.EffectiveOptions.GPULayers != -1 {
		t.Errorf("EffectiveOptions.GPULayers = %v, want pointer to -1 (all layers)", dec.Selected.EffectiveOptions.GPULayers)
	}
	if len(dec.Rejections) != 0 {
		t.Errorf("Rejections = %+v, want none", dec.Rejections)
	}
	if !strings.Contains(dec.RankReason, "static preference heuristic") {
		t.Errorf("RankReason must state the v1 static heuristic, got %q", dec.RankReason)
	}
	if !strings.Contains(dec.RankReason, "backend order") && !strings.Contains(dec.RankReason, "cuda") {
		t.Errorf("RankReason should explain the backend decision, got %q", dec.RankReason)
	}
	if len(dec.HardwareEvidence) == 0 {
		t.Errorf("HardwareEvidence is empty")
	}
	if !containsSub(dec.HardwareEvidence, "RTX 3090") {
		t.Errorf("HardwareEvidence must mention the GPU, got %v", dec.HardwareEvidence)
	}
	// The vulkan candidate survived but ranks below cuda with an advisory fit.
	report := FormatExplain(dec)
	if !strings.Contains(report, "vulkan") {
		t.Errorf("explain report should still surface the vulkan candidate context, got:\n%s", report)
	}
}

// Scenario 2: AVX2 CPU-only host (CUDA/Vulkan ConfidenceUnknown) rejects
// GPU candidates with unverified-probe reasons and picks cpu-avx2 over
// cpu-generic.
func TestScenarioCPUOnlyHostPicksAVX2(t *testing.T) {
	req := baseRequest(baseSnapshot(), smallModel())
	req.Candidates = standardCandidates()

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-avx2" {
		t.Fatalf("selected = %+v, want cpu-avx2", dec.Selected)
	}
	if dec.Selected.Fit != FitFull {
		t.Errorf("selected fit = %q, want %q", dec.Selected.Fit, FitFull)
	}
	rejCUDA := findRejection(dec.Rejections, "llama.cpp", "cuda12")
	if rejCUDA == nil {
		t.Fatalf("cuda12 was not rejected; rejections: %+v", dec.Rejections)
	}
	if rejCUDA.Stage != StageCompatibility {
		t.Errorf("cuda12 rejection stage = %q, want %q", rejCUDA.Stage, StageCompatibility)
	}
	if !strings.Contains(rejCUDA.Reason, "CUDA capability unverified") {
		t.Errorf("cuda12 rejection reason = %q, want unverified-probe reason", rejCUDA.Reason)
	}
	rejVK := findRejection(dec.Rejections, "llama.cpp", "vulkan")
	if rejVK == nil {
		t.Fatalf("vulkan was not rejected; rejections: %+v", dec.Rejections)
	}
	if !strings.Contains(rejVK.Reason, "Vulkan capability unverified") {
		t.Errorf("vulkan rejection reason = %q, want unverified-probe reason", rejVK.Reason)
	}
}

// Scenario 3: generic SSE2 CPU host (no avx2) rejects cpu-avx2 naming the
// exact missing flags and picks cpu-generic.
func TestScenarioSSE2HostPicksGeneric(t *testing.T) {
	req := baseRequest(sse2Snapshot(), smallModel())
	req.Candidates = standardCandidates()

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-generic" {
		t.Fatalf("selected = %+v, want cpu-generic", dec.Selected)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "cpu-avx2")
	if rej == nil {
		t.Fatalf("cpu-avx2 was not rejected; rejections: %+v", dec.Rejections)
	}
	for _, flag := range []string{"avx2", "fma", "f16c", "bmi2"} {
		if !strings.Contains(rej.Reason, flag) {
			t.Errorf("rejection reason %q must name missing flag %q", rej.Reason, flag)
		}
	}
}

// Scenario 4: unverified or old glibc (2.27 vs 2.35) rejects
// driver-dependent CUDA/Vulkan candidates and selects a fully-static CPU
// engine. An unverified glibc probe rejects with its own reason.
func TestScenarioOldGlibcRejectsDriverDependent(t *testing.T) {
	host := withRTX3090(baseSnapshot())
	host.Glibc.Version = "2.27" // verified, but old
	candidates := standardCandidates()
	for i := range candidates {
		if candidates[i].GlibcMin != "" {
			candidates[i].GlibcMin = "2.35"
		}
	}

	req := baseRequest(host, smallModel())
	req.Candidates = candidates
	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Linkage != "fully-static" {
		t.Fatalf("selected = %+v, want a fully-static CPU engine", dec.Selected)
	}
	if dec.Selected.Artifact.Variant != "cpu-avx2" {
		t.Errorf("selected variant = %q, want cpu-avx2 (host has AVX2)", dec.Selected.Artifact.Variant)
	}
	for _, variant := range []string{"cuda12", "vulkan"} {
		rej := findRejection(dec.Rejections, "llama.cpp", variant)
		if rej == nil {
			t.Fatalf("%s was not rejected; rejections: %+v", variant, dec.Rejections)
		}
		if !strings.Contains(rej.Reason, "glibc") || !strings.Contains(rej.Reason, "2.27") || !strings.Contains(rej.Reason, "2.35") {
			t.Errorf("%s rejection reason = %q, want glibc 2.27 < 2.35", variant, rej.Reason)
		}
	}

	// Unverified glibc probe: driver-dependent candidates reject with the
	// explicit unverified reason.
	host2 := withRTX3090(baseSnapshot())
	host2.Glibc.Version = ""
	host2.Glibc.Confidence = hwdetect.ConfidenceUnknown
	req2 := baseRequest(host2, smallModel())
	req2.Candidates = candidates
	dec2, err := Resolve(req2)
	if err != nil {
		t.Fatalf("Resolve (unknown glibc): unexpected error: %v", err)
	}
	rej := findRejection(dec2.Rejections, "llama.cpp", "cuda12")
	if rej == nil {
		t.Fatalf("cuda12 was not rejected; rejections: %+v", dec2.Rejections)
	}
	if !strings.Contains(rej.Reason, "host glibc version unverified") {
		t.Errorf("rejection reason = %q, want %q", rej.Reason, "host glibc version unverified")
	}
}

// Scenario 5: explicit --engine, --variant and --backend overrides are
// respected strictly; a non-matching explicit engine returns
// ErrNoCompatibleEngine and NEVER falls back to another family.
func TestScenarioExplicitOverridesStrict(t *testing.T) {
	host := withRTX3090(baseSnapshot())

	t.Run("family+variant+backend respected", func(t *testing.T) {
		req := baseRequest(host, smallModel())
		req.Candidates = standardCandidates()
		req.EngineFamily = "llama.cpp"
		req.Variant = "cpu-generic"
		req.Backend = "cpu"
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-generic" {
			t.Fatalf("selected = %+v, want cpu-generic despite cuda12 being available", dec.Selected)
		}
	})

	t.Run("non-matching family never falls back", func(t *testing.T) {
		req := baseRequest(host, smallModel())
		req.Candidates = standardCandidates()
		req.EngineFamily = "ik_llama.cpp"
		dec, err := Resolve(req)
		if !errors.Is(err, ErrNoCompatibleEngine) {
			t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
		}
		if dec.Selected != nil {
			t.Errorf("Selected = %+v, want nil (no silent fallback!)", dec.Selected)
		}
		if len(dec.Rejections) != len(standardCandidates()) {
			t.Errorf("Rejections = %+v, want one per candidate", dec.Rejections)
		}
		for _, r := range dec.Rejections {
			if r.Stage != StagePolicy || !strings.Contains(r.Reason, "engine family filter") {
				t.Errorf("rejection = %+v, want policy family-filter rejection", r)
			}
		}
		var noFit *NoFitError
		if !errors.As(err, &noFit) {
			t.Fatalf("error %v is not *NoFitError", err)
		}
		if len(noFit.Remedies) == 0 {
			t.Errorf("NoFitError carries no remedies")
		}
	})

	t.Run("explicit backend cuda on CPU-only host fails", func(t *testing.T) {
		req := baseRequest(baseSnapshot(), smallModel())
		req.Candidates = standardCandidates()
		req.Backend = "cuda"
		dec, err := Resolve(req)
		if !errors.Is(err, ErrNoCompatibleEngine) {
			t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
		}
		if dec.Selected != nil {
			t.Errorf("Selected = %+v, want nil", dec.Selected)
		}
		rej := findRejection(dec.Rejections, "llama.cpp", "cuda12")
		if rej == nil || !strings.Contains(rej.Reason, "CUDA capability unverified") {
			t.Errorf("cuda12 rejection = %+v, want unverified reason", rej)
		}
	})
}

// Scenario 6: pin & no-silent-replace policy.
func TestScenarioPinAndNoSilentReplace(t *testing.T) {
	host := baseSnapshot()
	_, oldCPU := cpuVariantArtifacts()
	oldCPU.SHA256 = dig("pin/old")
	_, newCPU := cpuVariantArtifacts()
	newCPU.SHA256 = dig("pin/new")
	newCPU.RecipeRevision = 2

	t.Run("pinned digest beats newer digest", func(t *testing.T) {
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{newCPU, oldCPU}
		req.Inventory.Pointers["llama.cpp/cpu-generic"] = store.EnginePointer{PinnedDigest: oldCPU.SHA256}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.SHA256 != oldCPU.SHA256 {
			t.Fatalf("selected = %+v, want the pinned digest", dec.Selected)
		}
		rej := findRejection(dec.Rejections, "llama.cpp", "cpu-generic")
		if rej == nil || !strings.Contains(rej.Reason, "variant is pinned to "+oldCPU.SHA256) {
			t.Errorf("newer-digest rejection = %+v, want pin reason", rej)
		}
	})

	t.Run("installed active digest beats unpromoted newer digest", func(t *testing.T) {
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{newCPU, oldCPU}
		oldInstall := installRecord(oldCPU)
		req.Inventory.Installs[oldCPU.SHA256] = oldInstall
		req.Inventory.Pointers["llama.cpp/cpu-generic"] = store.EnginePointer{ActiveDigest: oldCPU.SHA256}
		req.AllowUpdate = false
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.SHA256 != oldCPU.SHA256 {
			t.Fatalf("selected = %+v, want the installed active digest (no silent replace)", dec.Selected)
		}
		if dec.Selected.Installed == nil {
			t.Errorf("Installed = nil, want the install record")
		}
		if dec.Selected.NeedsInstall {
			t.Errorf("NeedsInstall = true for an installed engine")
		}
		if !strings.Contains(dec.RankReason, "AllowUpdate=false") {
			t.Errorf("RankReason should explain the installed preference, got %q", dec.RankReason)
		}
	})

	t.Run("AllowUpdate permits the newer recipe revision", func(t *testing.T) {
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{newCPU, oldCPU}
		oldInstall := installRecord(oldCPU)
		req.Inventory.Installs[oldCPU.SHA256] = oldInstall
		req.Inventory.Pointers["llama.cpp/cpu-generic"] = store.EnginePointer{ActiveDigest: oldCPU.SHA256}
		req.AllowUpdate = true
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.SHA256 != newCPU.SHA256 {
			t.Fatalf("selected = %+v, want the newer recipe revision with AllowUpdate=true", dec.Selected)
		}
	})

	t.Run("revoked pinned digest is STILL rejected", func(t *testing.T) {
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{oldCPU}
		req.Inventory.Pointers["llama.cpp/cpu-generic"] = store.EnginePointer{PinnedDigest: oldCPU.SHA256}
		req.Inventory.Installs[oldCPU.SHA256] = installRecord(oldCPU)
		req.Revoked[oldCPU.SHA256] = true
		dec, err := Resolve(req)
		if !errors.Is(err, ErrNoCompatibleEngine) {
			t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
		}
		if dec.Selected != nil {
			t.Errorf("Selected = %+v, want nil", dec.Selected)
		}
		if len(dec.Rejections) != 1 {
			t.Fatalf("Rejections = %+v, want exactly one", dec.Rejections)
		}
		if dec.Rejections[0].Stage != StagePolicy || !strings.Contains(dec.Rejections[0].Reason, "revoked") {
			t.Errorf("rejection = %+v, want policy revocation", dec.Rejections[0])
		}
	})
}

// Scenario 7: expired index offline mode (AuthorizesNewInstalls=false)
// rejects non-installed registry candidates and selects a verified
// installed local engine. Installed engines missing from the snapshot are
// synthesized from the install inventory.
func TestScenarioExpiredIndexOffline(t *testing.T) {
	avx2, generic := cpuVariantArtifacts()

	t.Run("only installed candidates run offline", func(t *testing.T) {
		req := baseRequest(baseSnapshot(), smallModel())
		req.Candidates = []store.RegistryArtifact{generic, avx2}
		req.AuthorizesNewInstalls = false
		avx2Install := installRecord(avx2)
		req.Inventory.Installs[avx2.SHA256] = avx2Install
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.SHA256 != avx2.SHA256 {
			t.Fatalf("selected = %+v, want the installed cpu-avx2", dec.Selected)
		}
		if dec.Selected.Installed == nil || dec.Selected.NeedsInstall {
			t.Errorf("selected install state = installed %+v, needsInstall %t", dec.Selected.Installed, dec.Selected.NeedsInstall)
		}
		rej := findRejection(dec.Rejections, "llama.cpp", "cpu-generic")
		if rej == nil || rej.Stage != StagePolicy ||
			!strings.Contains(rej.Reason, "registry index expired; only previously verified local installs can run offline") {
			t.Errorf("cpu-generic rejection = %+v, want the expired-index policy reason", rej)
		}
	})

	t.Run("installed engine missing from snapshot is still selectable", func(t *testing.T) {
		legacy := baseArtifact("llama.cpp", "cpu-legacy", "cpu")
		req := baseRequest(baseSnapshot(), smallModel())
		req.Candidates = nil // snapshot moved on: nothing listed
		req.Inventory.Installs[legacy.SHA256] = installRecord(legacy)
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-legacy" {
			t.Fatalf("selected = %+v, want the synthesized cpu-legacy install", dec.Selected)
		}
		if dec.Selected.NeedsInstall || dec.Selected.Installed == nil {
			t.Errorf("synthesized candidate must be marked installed, got needsInstall=%t", dec.Selected.NeedsInstall)
		}
		if !containsSub(dec.Selected.Notes, "local install inventory") {
			t.Errorf("selected notes must record the install-inventory source, got %v", dec.Selected.Notes)
		}
	})
}

// Scenario 8: memory feasibility.
func TestScenarioMemoryFeasibility(t *testing.T) {
	t.Run("80 GiB model on 16 GiB RAM host is impossible with remedies", func(t *testing.T) {
		host := baseSnapshot()
		host.Memory.TotalBytes = 16 << 30
		host.Memory.AvailableBytes = 14 << 30
		huge := modelSet(80, "llama", 80, 8, 128, 4096)
		req := baseRequest(host, huge)
		req.Candidates = []store.RegistryArtifact{mustCPU()}
		dec, err := Resolve(req)
		if !errors.Is(err, ErrNoCompatibleEngine) {
			t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
		}
		if dec.Selected != nil {
			t.Fatalf("Selected = %+v, want nil", dec.Selected)
		}
		if len(dec.Rejections) != 1 || dec.Rejections[0].Stage != StageFeasibility {
			t.Fatalf("Rejections = %+v, want one feasibility rejection", dec.Rejections)
		}
		reason := dec.Rejections[0].Reason
		if !strings.Contains(reason, "80.0 GiB") || !strings.Contains(reason, "16.0 GiB") {
			t.Errorf("rejection reason must carry exact sizes, got %q", reason)
		}
		if len(dec.Remedies) == 0 || !containsSub(dec.Remedies, "smaller model") {
			t.Errorf("Remedies = %v, want concrete smaller-model advice", dec.Remedies)
		}
		var noFit *NoFitError
		if !errors.As(err, &noFit) || len(noFit.Remedies) == 0 {
			t.Errorf("NoFitError must carry remedies, got %v", err)
		}
	})

	t.Run("30 GiB model on RTX 3090 proposes partial offload", func(t *testing.T) {
		host := withRTX3090(baseSnapshot()) // 24 GiB VRAM (23 free), 64 GiB RAM
		big := modelSet(30, "llama", 80, 8, 128, 4096)
		req := baseRequest(host, big)
		req.Candidates = []store.RegistryArtifact{baseArtifact("llama.cpp", "cuda12", "cuda")}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil {
			t.Fatalf("Selected = nil; rejections: %+v", dec.Rejections)
		}
		if dec.Selected.Fit != FitPartialOffload {
			t.Fatalf("fit = %q, want %q (notes: %v)", dec.Selected.Fit, FitPartialOffload, dec.Selected.Notes)
		}
		// est.Total = 30 GiB + 1.25 GiB KV + 256 MiB + 400 MiB ≈ 31.89 GiB;
		// budget = 23 GiB free VRAM; proposed = floor(80 * 23/31.89) = 57.
		if dec.Selected.ProposedGPULayers == nil {
			t.Fatalf("ProposedGPULayers = nil, want a concrete proposal")
		}
		got := *dec.Selected.ProposedGPULayers
		if got != 57 {
			t.Errorf("ProposedGPULayers = %d, want 57", got)
		}
		if dec.Selected.EffectiveOptions.GPULayers == nil || *dec.Selected.EffectiveOptions.GPULayers != got {
			t.Errorf("EffectiveOptions.GPULayers = %v, want the proposed %d", dec.Selected.EffectiveOptions.GPULayers, got)
		}
		if !containsSub(dec.Selected.Notes, "partial offload") {
			t.Errorf("notes must explain the partial offload, got %v", dec.Selected.Notes)
		}
	})
}

// Scenario 9: SupportedArchitectures == nil (UNKNOWN) is accepted with an
// uncertainty note; a tested list rejects a foreign architecture.
func TestScenarioArchitectureKnowledge(t *testing.T) {
	t.Run("nil architectures accepted with uncertainty", func(t *testing.T) {
		unknown := mustCPU()
		unknown.SupportedArchitectures = nil
		req := baseRequest(baseSnapshot(), smallModel())
		req.Candidates = []store.RegistryArtifact{unknown}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil {
			t.Fatalf("Selected = nil; UNKNOWN architectures must never reject")
		}
		if !containsSub(dec.Uncertainties, "unverified") {
			t.Errorf("Uncertainties = %v, want the unknown-architecture note", dec.Uncertainties)
		}
		if !containsSub(dec.Selected.Notes, "no tested model architectures") {
			t.Errorf("Selected notes = %v, want the architecture uncertainty", dec.Selected.Notes)
		}
	})

	t.Run("tested list rejects foreign architecture", func(t *testing.T) {
		tested := mustCPU()
		tested.SupportedArchitectures = []string{"qwen2"}
		req := baseRequest(baseSnapshot(), smallModel()) // arch "llama"
		req.Candidates = []store.RegistryArtifact{tested}
		dec, err := Resolve(req)
		if !errors.Is(err, ErrNoCompatibleEngine) {
			t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
		}
		if len(dec.Rejections) != 1 || !strings.Contains(dec.Rejections[0].Reason, "llama") {
			t.Errorf("Rejections = %+v, want the architecture rejection naming \"llama\"", dec.Rejections)
		}
	})
}

// Scenario 10: determinism — shuffling the candidate slice produces a
// byte-identical Decision and FormatExplain output.
func TestScenarioDeterminism(t *testing.T) {
	host := withRTX3090(withVulkanDevice(baseSnapshot()))
	req := baseRequest(host, smallModel())
	req.Candidates = standardCandidates()

	dec1, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: unexpected error: %v", err)
	}
	shuffled := make([]store.RegistryArtifact, 0, len(req.Candidates))
	for i := len(req.Candidates) - 1; i >= 0; i-- {
		shuffled = append(shuffled, req.Candidates[i])
	}
	req.Candidates = shuffled
	dec2, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve (shuffled): unexpected error: %v", err)
	}
	if !reflect.DeepEqual(dec1, dec2) {
		t.Errorf("Decision differs under candidate shuffle:\n dec1 = %+v\n dec2 = %+v", dec1, dec2)
	}
	out1, out2 := FormatExplain(dec1), FormatExplain(dec2)
	if out1 != out2 {
		t.Errorf("FormatExplain differs under candidate shuffle:\n---\n%s\n---\n%s", out1, out2)
	}
	if !strings.Contains(out1, "selected engine:") || !strings.Contains(out1, "hardware evidence:") {
		t.Errorf("explain output missing required sections:\n%s", out1)
	}
}

// Scenario 11: CUDA PTX forward-compatibility fallback: an SM 90 GPU with
// only PTX 89 coverage is accepted with a PTX-JIT note; PTX 91 coverage is
// not.
func TestScenarioPTXForwardCompatibility(t *testing.T) {
	host := baseSnapshot()
	host.CUDA = hwdetectCUDAVerified("NVIDIA GeForce RTX 5090", "9.0", "90", 32<<30, 30<<30)

	t.Run("SM 90 covered by PTX 89", func(t *testing.T) {
		cuda := baseArtifact("llama.cpp", "cuda12", "cuda")
		cuda.CUDA.SMTargets = []string{"75", "80", "86", "89"}
		cuda.CUDA.PTXTargets = []string{"89"}
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{cuda}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil {
			t.Fatalf("Selected = nil; PTX coverage must accept the GPU; rejections: %+v", dec.Rejections)
		}
		if !containsSub(dec.Selected.Notes, "PTX-JIT") {
			t.Errorf("Selected notes = %v, want the PTX-JIT note", dec.Selected.Notes)
		}
	})

	t.Run("SM 90 not covered by PTX 91", func(t *testing.T) {
		cuda := baseArtifact("llama.cpp", "cuda12", "cuda")
		cuda.CUDA.SMTargets = []string{"75", "80", "86", "89"}
		cuda.CUDA.PTXTargets = []string{"91"}
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{cuda}
		dec, err := Resolve(req)
		if !errors.Is(err, ErrNoCompatibleEngine) {
			t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
		}
		if len(dec.Rejections) != 1 || !strings.Contains(dec.Rejections[0].Reason, "no GPU matches sm_targets") {
			t.Errorf("Rejections = %+v, want the SM/PTX rejection", dec.Rejections)
		}
	})
}

// Additional coverage: explicit GPU-layer option semantics.
func TestExplicitGPULayersSemantics(t *testing.T) {
	host := withRTX3090(baseSnapshot())

	t.Run("gpu_layers=0 excludes GPU backends", func(t *testing.T) {
		zero := 0
		req := baseRequest(host, smallModel())
		req.Candidates = standardCandidates()
		req.Options.GPULayers = &zero
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.Backend != "cpu" {
			t.Fatalf("selected = %+v, want a CPU engine", dec.Selected)
		}
		for _, variant := range []string{"cuda12", "vulkan"} {
			rej := findRejection(dec.Rejections, "llama.cpp", variant)
			if rej == nil || !strings.Contains(rej.Reason, "explicit CPU-only request") {
				t.Errorf("%s rejection = %+v, want CPU-only reason", variant, rej)
			}
		}
	})

	t.Run("gpu_layers=4 excludes CPU backends and is kept", func(t *testing.T) {
		four := 4
		req := baseRequest(host, smallModel())
		req.Candidates = standardCandidates()
		req.Options.GPULayers = &four
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.Backend != "cuda" {
			t.Fatalf("selected = %+v, want the cuda engine", dec.Selected)
		}
		if dec.Selected.EffectiveOptions.GPULayers == nil || *dec.Selected.EffectiveOptions.GPULayers != 4 {
			t.Errorf("EffectiveOptions.GPULayers = %v, want the explicit 4", dec.Selected.EffectiveOptions.GPULayers)
		}
		for _, variant := range []string{"cpu-avx2", "cpu-generic"} {
			rej := findRejection(dec.Rejections, "llama.cpp", variant)
			if rej == nil || !strings.Contains(rej.Reason, "GPU offload explicitly requested") {
				t.Errorf("%s rejection = %+v, want GPU-offload reason", variant, rej)
			}
		}
	})
}

// Additional coverage: embeddings and vision feature rules.
func TestFeatureRequirements(t *testing.T) {
	t.Run("embeddings required when requested", func(t *testing.T) {
		plain := mustCPU()
		emb := mustCPU()
		emb.Variant = "cpu-embed"
		emb.SHA256 = dig("cpu-embed")
		emb.Features = append(emb.Features, "embeddings")
		req := baseRequest(baseSnapshot(), smallModel())
		req.Candidates = []store.RegistryArtifact{plain, emb}
		req.Options.Embeddings = true
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil || dec.Selected.Artifact.Variant != "cpu-embed" {
			t.Fatalf("selected = %+v, want the embeddings-capable engine", dec.Selected)
		}
		rej := findRejection(dec.Rejections, "llama.cpp", "cpu-generic")
		if rej == nil || !strings.Contains(rej.Reason, "embeddings") {
			t.Errorf("plain rejection = %+v, want embeddings reason", rej)
		}
	})

	t.Run("mmproj member without vision feature is an uncertainty, not a rejection", func(t *testing.T) {
		model := smallModel()
		model.Members = append(model.Members, store.FileMember{
			Role: "mmproj", RelativePath: "mmproj.gguf", Size: 500 << 20, SHA256: dig("mmproj"),
		})
		req := baseRequest(baseSnapshot(), model)
		req.Candidates = []store.RegistryArtifact{mustCPU()}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil {
			t.Fatalf("Selected = nil; vision uncertainty must not reject")
		}
		if !containsSub(dec.Uncertainties, "vision support is unverified") {
			t.Errorf("Uncertainties = %v, want the vision uncertainty", dec.Uncertainties)
		}
	})
}

// Additional coverage: Vulkan advisory fit and CUDA unknown free VRAM.
func TestGPUFitAdvisories(t *testing.T) {
	t.Run("cuda distinguishes unreported VRAM from a full GPU", func(t *testing.T) {
		host := baseSnapshot()
		host.CUDA = hwdetectCUDAVerified("Unified GPU", "8.6", "86", 0, 0)
		check := func(wantUnknown bool) {
			t.Helper()
			req := baseRequest(host, smallModel())
			req.Candidates = []store.RegistryArtifact{baseArtifact("llama.cpp", "cuda12", "cuda")}
			dec, err := Resolve(req)
			if err != nil || dec.Selected == nil {
				t.Fatalf("resolve: %v, %+v", err, dec)
			}
			if dec.Selected.Fit == FitFull || containsSub(dec.Selected.Notes, "no compatible GPU VRAM budget") != wantUnknown {
				t.Fatalf("unknown=%t, fit %s, notes %v", wantUnknown, dec.Selected.Fit, dec.Selected.Notes)
			}
		}
		check(true)
		host.CUDA.GPUs[0].FreeVRAMKnown = true
		host.CUDA.GPUs[0].TotalVRAMBytes = 1 << 30
		check(false)
		host.CUDA.GPUs[0].FreeVRAMBytes = 24 << 30
		check(false)
	})

	t.Run("vulkan fit is uncertain with advisory note", func(t *testing.T) {
		host := withVulkanDevice(baseSnapshot())
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{baseArtifact("llama.cpp", "vulkan", "vulkan")}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil {
			t.Fatalf("Selected = nil")
		}
		if dec.Selected.Fit != FitUncertain {
			t.Errorf("fit = %q, want %q", dec.Selected.Fit, FitUncertain)
		}
		if !containsSub(dec.Selected.Notes, "does not reliably report free VRAM") {
			t.Errorf("notes = %v, want the vulkaninfo advisory", dec.Selected.Notes)
		}
	})

	t.Run("cuda uses total VRAM with uncertainty note when free is unknown", func(t *testing.T) {
		host := baseSnapshot()
		host.CUDA = hwdetectCUDAVerified("NVIDIA GeForce RTX 3090", "8.6", "86", 24<<30, 0)
		req := baseRequest(host, smallModel())
		req.Candidates = []store.RegistryArtifact{baseArtifact("llama.cpp", "cuda12", "cuda")}
		dec, err := Resolve(req)
		if err != nil {
			t.Fatalf("Resolve: unexpected error: %v", err)
		}
		if dec.Selected == nil {
			t.Fatalf("Selected = nil; rejections: %+v", dec.Rejections)
		}
		if dec.Selected.Fit != FitFull {
			t.Errorf("fit = %q, want %q (24 GiB total VRAM holds the 4 GiB model)", dec.Selected.Fit, FitFull)
		}
		if !containsSub(dec.Selected.Notes, "free VRAM not reported") {
			t.Errorf("notes = %v, want the free-VRAM uncertainty note", dec.Selected.Notes)
		}
	})
}

// Additional coverage: request validation and error surfaces.
func TestRequestValidation(t *testing.T) {
	req := baseRequest(baseSnapshot(), smallModel())
	req.Backend = "opengl"
	if _, err := Resolve(req); err == nil {
		t.Errorf("Resolve accepted unknown backend filter %q", req.Backend)
	}
	req.Backend = ""
	req.Channel = "nightly"
	if _, err := Resolve(req); err == nil {
		t.Errorf("Resolve accepted unknown channel %q", req.Channel)
	}
}

func TestNoFitErrorString(t *testing.T) {
	req := baseRequest(baseSnapshot(), smallModel())
	req.Candidates = nil
	_, err := Resolve(req)
	if !errors.Is(err, ErrNoCompatibleEngine) {
		t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
	}
	msg := err.Error()
	if !strings.Contains(msg, "resolver: no compatible engine") {
		t.Errorf("error message = %q, want the sentinel prefix", msg)
	}
	// Empty pool must still yield an actionable remedy.
	dec, _ := Resolve(req)
	if len(dec.Remedies) == 0 || !containsSub(dec.Remedies, "no engine candidates") {
		t.Errorf("Remedies = %v, want the no-candidates remedy", dec.Remedies)
	}
	report := FormatExplain(dec)
	if !strings.Contains(report, "none — no candidate") {
		t.Errorf("explain report for no-fit must say none selected:\n%s", report)
	}
	if !strings.Contains(report, "remedies:") {
		t.Errorf("explain report must include remedies:\n%s", report)
	}
}

// TestZeroCandidateRemedyIsPrebuiltFirst verifies the zero-candidate
// Resolve path (no registry candidates, no local installs) carries the
// actionable prebuilt-first hint in both Decision.Remedies and the
// NoFitError message.
func TestZeroCandidateRemedyIsPrebuiltFirst(t *testing.T) {
	req := baseRequest(baseSnapshot(), smallModel())
	req.Candidates = nil
	dec, err := Resolve(req)
	if !errors.Is(err, ErrNoCompatibleEngine) {
		t.Fatalf("error = %v, want ErrNoCompatibleEngine", err)
	}
	if len(dec.Rejections) != 0 {
		t.Errorf("Rejections = %+v, want none for an empty pool", dec.Rejections)
	}
	if !containsSub(dec.Remedies, "llmmgr engine install-prebuilt <recipe.toml>") {
		t.Errorf("Remedies = %v, want the prebuilt install-prebuilt hint", dec.Remedies)
	}
	if !containsSub(dec.Remedies, "llmmgr engine update") {
		t.Errorf("Remedies = %v, want the engine update hint", dec.Remedies)
	}
	if !containsSub(dec.Remedies, "--engine-bin <path>") {
		t.Errorf("Remedies = %v, want the --engine-bin hint", dec.Remedies)
	}
	var noFit *NoFitError
	if !errors.As(err, &noFit) {
		t.Fatalf("error %v is not *NoFitError", err)
	}
	if !strings.Contains(noFit.Error(), "remedies:") {
		t.Errorf("NoFitError.Error() = %q, want the remedies section", noFit.Error())
	}
}

func TestExplicitAllLayersOverBudgetIsAdvisory(t *testing.T) {
	req := baseRequest(withRTX3090(baseSnapshot()), modelSet(30, "llama", 80, 8, 128, 4096))
	req.Candidates = []store.RegistryArtifact{baseArtifact("llama.cpp", "cuda12", "cuda")}
	all := -1
	req.Options.GPULayers = &all
	dec, err := Resolve(req)
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected == nil || dec.Selected.Fit != FitUncertain || dec.Selected.EffectiveOptions.GPULayers == nil || *dec.Selected.EffectiveOptions.GPULayers != -1 {
		t.Fatalf("expected advisory fit with all layers preserved: %+v", dec.Selected)
	}
}

func TestRetiredPacksCannotBeSelectedOffline(t *testing.T) {
	req := baseRequest(baseSnapshot(), smallModel())
	req.AuthorizesNewInstalls = false
	old := installRecord(baseArtifact("strata", "prebuilt-cuda12", "cuda"))
	old.Linkage = store.LinkageManagedPython
	req.Inventory.Installs[old.Digest] = old
	if _, err := Resolve(req); err == nil {
		t.Fatal("selected retired engine")
	}
	native := installRecord(baseArtifact("llama.cpp", "cpu", "cpu"))
	req.Inventory.Installs[native.Digest] = native
	if dec, err := Resolve(req); err != nil || dec.Selected.Artifact.Name != native.Name {
		t.Fatalf("expected compatible native engine, got %+v, %v", dec.Selected, err)
	}
	for _, format := range []string{"basalt", "strata"} {
		req.Model.Format = format
		if _, err := Resolve(req); err == nil {
			t.Errorf("routed %s to an engine without format metadata", format)
		}
	}
}

func TestOfflineLocalBuildChecksSavedPlatform(t *testing.T) {
	req := baseRequest(baseSnapshot(), smallModel())
	req.AuthorizesNewInstalls = false
	req.Host.OS, req.Host.Arch = "darwin", "aarch64"
	a := mustCPU()
	in := installRecord(a)
	in.Origin = store.OriginLocalBuild
	in.Compatibility = &store.CompatibilitySummary{
		OS: a.OS, Arch: a.Arch, Backend: a.Backend, Linkage: a.Linkage, Formats: a.Formats,
	}
	req.Inventory.Installs[in.Digest] = in

	dec, err := Resolve(req)
	if err == nil || len(dec.Rejections) != 1 || !strings.Contains(dec.Rejections[0].Reason, "linux/x86_64 but the host is darwin/aarch64") {
		t.Fatalf("expected a platform mismatch, got %+v, %v", dec, err)
	}

	in.Compatibility.OS, in.Compatibility.Arch = req.Host.OS, req.Host.Arch
	if dec, err := Resolve(req); err != nil || dec.Selected == nil || dec.Selected.Artifact.SHA256 != in.Digest {
		t.Fatalf("matching local build: %+v, %v", dec, err)
	}
}

func TestVLLMRequiresExplicitSelection(t *testing.T) {
	req := baseRequest(withRTX3090(baseSnapshot()), smallModel())
	req.Model.Format = "safetensors"
	a := baseArtifact("vllm", "prebuilt-cuda13", "cuda")
	in := installRecord(a)
	in.Adapter = "vllm"
	in.Origin = store.OriginPrebuiltUpstream
	in.Linkage = store.LinkageManagedPython
	in.Compatibility = &store.CompatibilitySummary{OS: a.OS, Arch: a.Arch, Linkage: in.Linkage, Backend: a.Backend, CUDA: a.CUDA, Formats: []string{"safetensors"}}
	req.Inventory.Installs[in.Digest] = in
	if _, err := Resolve(req); err == nil {
		t.Fatal("automatic selection included vllm")
	}
	req.EngineFamily = "vllm"
	if dec, err := Resolve(req); err != nil {
		t.Fatalf("%v: %+v", err, dec.Rejections)
	}
	delete(req.Inventory.Installs, in.Digest)
	a.Mode, a.Linkage, a.Adapter, a.Formats = store.ModePrebuilt, store.LinkageManagedPython, "vllm", []string{"safetensors"}
	req.Candidates = []store.RegistryArtifact{a}
	if dec, err := Resolve(req); err != nil {
		t.Fatalf("fresh signed version: %v: %+v", err, dec.Rejections)
	}
	in.Origin = store.OriginRegistry
	req.Inventory.Installs[in.Digest] = in
	if dec, err := Resolve(req); err != nil {
		t.Fatalf("installed signed version: %v: %+v", err, dec.Rejections)
	}
	req.Model.Format = "gguf"
	if _, err := Resolve(req); err == nil {
		t.Fatal("selected vllm for GGUF")
	}
}

func TestPreferInstalledKeepsInstallGuidance(t *testing.T) {
	avx, generic := cpuVariantArtifacts()
	req := baseRequest(baseSnapshot(), smallModel())
	req.Candidates = []store.RegistryArtifact{avx, generic}
	check := func(want store.RegistryArtifact, needsInstall bool) {
		t.Helper()
		dec, err := Resolve(req)
		if err != nil || dec.Selected == nil || dec.Selected.Artifact.SHA256 != want.SHA256 || dec.Selected.NeedsInstall != needsInstall {
			t.Fatalf("want %s needsInstall=%t, got %+v, err=%v", want.Variant, needsInstall, dec.Selected, err)
		}
	}
	req.PreferInstalled = true
	check(avx, true)
	req.Inventory.Installs[generic.SHA256] = installRecord(generic)
	check(generic, false)
	req.PreferInstalled = false
	check(avx, true)
	req.PreferInstalled = true
	req.Candidates[1].Formats = []string{"safetensors"}
	check(avx, true)
}

func TestVulkanMissingToolDiagnostic(t *testing.T) {
	host := baseSnapshot()
	host.Vulkan = hwdetect.VulkanInfo{ToolMissing: true, Confidence: hwdetect.ConfidenceUnknown}
	note, ok := checkVulkanBackend(store.RegistryArtifact{}, host)
	if ok || !strings.Contains(note, "vulkaninfo") || !strings.Contains(note, "PATH") || !strings.Contains(note, "vulkan-tools") {
		t.Fatalf("missing tool: %q, ok=%t", note, ok)
	}
	host.Vulkan.ToolMissing = false
	note, ok = checkVulkanBackend(store.RegistryArtifact{}, host)
	if ok || strings.Contains(note, "not found on PATH") {
		t.Fatalf("failed probe: %q, ok=%t", note, ok)
	}
}

func TestVulkanProbeFailureDiagnostics(t *testing.T) {
	for failure, want := range map[hwdetect.VulkanProbeFailure]string{
		hwdetect.VulkanProbeTimeout:  "vulkaninfo --summary timed out",
		hwdetect.VulkanProbeCanceled: "vulkaninfo --summary was canceled",
		hwdetect.VulkanProbeFailed:   "vulkaninfo --summary failed",
		"":                           "no vulkaninfo result",
	} {
		host := baseSnapshot()
		host.Vulkan = hwdetect.VulkanInfo{
			Confidence:   hwdetect.ConfidenceUnknown,
			ProbeFailure: failure,
			Notes:        []string{"private command stderr"},
		}
		note, ok := checkVulkanBackend(store.RegistryArtifact{}, host)
		if ok || !strings.Contains(note, want) || strings.Contains(note, "private") {
			t.Errorf("%q: got %q, ok=%t", failure, note, ok)
		}
	}
}
