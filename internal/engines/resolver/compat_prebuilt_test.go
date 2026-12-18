package resolver

import (
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/hwdetect"
	"github.com/llm-manager/llm-manager/internal/store"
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
