package resolver

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment: the glibc constraint applies to
// prebuilt-upstream linkage exactly as it does to driver-dependent
// artifacts (both run against the host glibc runtime).
// ---------------------------------------------------------------------------

// prebuiltUpstreamVulkan returns a prebuilt-upstream vulkan candidate
// (linkage "prebuilt-upstream", glibc_min 2.35, mode prebuilt).
func prebuiltUpstreamVulkan() store.RegistryArtifact {
	a := baseArtifact("llama.cpp", "prebuilt-upstream-llama-vulkan", "vulkan")
	a.Mode = store.ModePrebuilt
	a.Linkage = store.LinkagePrebuiltUpstream
	a.GlibcMin = "2.35"
	return a
}

// TestScenarioOldGlibcRejectsPrebuiltUpstream: a host with glibc 2.27
// rejects the prebuilt-upstream candidate with the glibc reason and falls
// back to the fully-static CPU engine.
func TestScenarioOldGlibcRejectsPrebuiltUpstream(t *testing.T) {
	host := withVulkanDevice(baseSnapshot())
	host.Glibc.Version = "2.27" // verified, but older than 2.35

	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{prebuiltUpstreamVulkan(), mustCPU()}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Linkage != "fully-static" {
		t.Fatalf("selected = %+v, want the fully-static CPU engine", dec.Selected)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "prebuilt-upstream-llama-vulkan")
	if rej == nil {
		t.Fatalf("prebuilt-upstream candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if !strings.Contains(rej.Reason, "glibc") || !strings.Contains(rej.Reason, "2.27") || !strings.Contains(rej.Reason, "2.35") {
		t.Errorf("rejection reason = %q, want glibc 2.27 < 2.35", rej.Reason)
	}
}

// TestScenarioNewGlibcAcceptsPrebuiltUpstream: a host with glibc 2.39
// (>= 2.35) keeps the prebuilt-upstream candidate and — as the only GPU
// candidate — selects it over the CPU fallback (backend ranking is
// unchanged: vulkan beats cpu).
func TestScenarioNewGlibcAcceptsPrebuiltUpstream(t *testing.T) {
	host := withVulkanDevice(baseSnapshot()) // glibc 2.39, verified

	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{prebuiltUpstreamVulkan(), mustCPU()}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if dec.Selected == nil || dec.Selected.Artifact.Linkage != "prebuilt-upstream" {
		t.Fatalf("selected = %+v, want the prebuilt-upstream candidate", dec.Selected)
	}
}

// TestScenarioUnverifiedGlibcRejectsPrebuiltUpstream: an unverified glibc
// probe rejects the prebuilt-upstream candidate (never assume
// compatibility).
func TestScenarioUnverifiedGlibcRejectsPrebuiltUpstream(t *testing.T) {
	host := withVulkanDevice(baseSnapshot())
	host.Glibc.Version = ""
	host.Glibc.Confidence = hwdetect.ConfidenceUnknown

	req := baseRequest(host, smallModel())
	req.Candidates = []store.RegistryArtifact{prebuiltUpstreamVulkan(), mustCPU()}

	dec, err := Resolve(req)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	rej := findRejection(dec.Rejections, "llama.cpp", "prebuilt-upstream-llama-vulkan")
	if rej == nil {
		t.Fatalf("prebuilt-upstream candidate was not rejected; rejections: %+v", dec.Rejections)
	}
	if !strings.Contains(rej.Reason, "glibc") {
		t.Errorf("rejection reason = %q, want the unverified-glibc reason", rej.Reason)
	}
}

// Rotation moves the previous short-name archive to a versioned key while
// the local install and its active/pinned pointers still use the short key.
func TestRetainedPrebuiltResolution(t *testing.T) {
	for _, tc := range []struct{ name, variant, version, newer, backend string }{
		{"prism-llama.cpp", "prebuilt-cpu", "prism-b12368-cefef7c", "prism-b12389-d9963a7", "cpu"},
		{"seppia", "prebuilt-cuda12", "v0.8.2", "v0.8.3", "cuda"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			old := baseArtifact(tc.name, tc.variant, tc.backend)
			old.Mode = store.ModePrebuilt
			old.Linkage = store.LinkagePrebuiltUpstream
			old.GlibcMin = "2.35"
			old.UpstreamVersion = tc.version
			retained := old
			retained.Variant += "-" + old.UpstreamVersion
			next := old
			next.SHA256 = dig("next")
			next.ExecutableSHA256 = dig("next-executable")
			next.UpstreamVersion = tc.newer
			next.Commit = strings.Repeat("a", 40)
			req := baseRequest(withRTX3090(baseSnapshot()), smallModel())
			req.EngineFamily = old.Name
			req.Inventory.Installs[old.SHA256] = installRecord(old)
			key := old.Name + "/" + old.Variant
			req.Candidates = []store.RegistryArtifact{next, retained}
			for _, pin := range []string{old.SHA256, ""} {
				req.Inventory.Pointers[key] = store.EnginePointer{ActiveDigest: old.SHA256, PinnedDigest: pin}
				for _, variant := range []string{old.Variant, "", retained.Variant} {
					req.Variant = variant
					dec, err := Resolve(req)
					if err != nil {
						t.Fatalf("variant %q, pin %q: %v", variant, pin, err)
					}
					s := dec.Selected
					if s == nil || s.NeedsInstall || s.Installed == nil || s.Installed.Variant != old.Variant || s.Artifact.SHA256 != old.SHA256 {
						t.Fatalf("variant %q, pin %q: lost existing install: %+v", variant, pin, s)
					}
				}
			}
			if req.Candidates[1].Variant != retained.Variant {
				t.Fatal("resolver mutated the signed candidate")
			}

			req.Inventory.Pointers[key] = store.EnginePointer{PinnedDigest: next.SHA256}
			if _, err := Resolve(req); err == nil {
				t.Error("versioned name bypassed the local pin")
			}
			req.Inventory.Pointers[key] = store.EnginePointer{PinnedDigest: old.SHA256}
			req.Variant = old.Variant
			req.Candidates[1].Variant = old.Variant + "-aarch64-" + old.UpstreamVersion
			if _, err := Resolve(req); err == nil {
				t.Error("matched a different hardware variant")
			}
			req.Candidates[1] = retained
			req.Revoked[old.ExecutableSHA256] = true
			if _, err := Resolve(req); err == nil {
				t.Error("accepted a revoked executable")
			}
			delete(req.Revoked, old.ExecutableSHA256)
			req.Candidates[1].Arch = "aarch64"
			if _, err := Resolve(req); err == nil {
				t.Error("ignored signed host compatibility for retained digest")
			}
		})
	}
}
