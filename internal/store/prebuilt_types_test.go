package store

import (
	"encoding/json"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment: prebuilt-upstream linkage, companions,
// the prebuilt-upstream origin and EngineInstall.ExecutablePath.
// ---------------------------------------------------------------------------

// prebuiltCompat returns a valid compatibility summary with the given
// linkage for the compatibility-vocabulary tests.
func prebuiltCompat(linkage string) CompatibilitySummary {
	c := CompatibilitySummary{
		OS:      "linux",
		Arch:    "x86_64",
		Backend: "cpu",
		Linkage: linkage,
		Formats: []string{"gguf"},
	}
	if linkage == LinkageDriverDependent || linkage == LinkagePrebuiltUpstream {
		c.GlibcMin = "2.35"
	}
	return c
}

func TestCompatibilitySummaryValidatePrebuiltUpstream(t *testing.T) {
	// prebuilt-upstream is valid for cpu, cuda and vulkan backends when
	// glibc_min is set (it runs against the host glibc runtime).
	cpu := prebuiltCompat(LinkagePrebuiltUpstream)
	if err := cpu.Validate(); err != nil {
		t.Errorf("prebuilt-upstream cpu: %v", err)
	}
	cuda := prebuiltCompat(LinkagePrebuiltUpstream)
	cuda.Backend = "cuda"
	cuda.CUDA = &CudaInfo{ToolkitVersion: "12.8.1", MinDriverVersion: "525.60.13", SMTargets: []string{"86"}}
	if err := cuda.Validate(); err != nil {
		t.Errorf("prebuilt-upstream cuda: %v", err)
	}
	vk := prebuiltCompat(LinkagePrebuiltUpstream)
	vk.Backend = "vulkan"
	vk.Vulkan = &VulkanInfo{MinAPIVersion: "1.2.0", LoaderDiscovery: "linked"}
	if err := vk.Validate(); err != nil {
		t.Errorf("prebuilt-upstream vulkan: %v", err)
	}

	// prebuilt-upstream WITHOUT glibc_min is rejected.
	noGlibc := prebuiltCompat(LinkagePrebuiltUpstream)
	noGlibc.GlibcMin = ""
	err := noGlibc.Validate()
	if err == nil || !strings.Contains(err.Error(), "glibc_min") {
		t.Errorf("prebuilt-upstream without glibc_min: err = %v, want glibc_min requirement", err)
	}

	// fully-static keeps rejecting glibc_min; external stays rejected.
	static := prebuiltCompat(LinkageFullyStatic)
	static.GlibcMin = "2.35"
	if err := static.Validate(); err == nil || !strings.Contains(err.Error(), "glibc_min") {
		t.Errorf("fully-static with glibc_min: err = %v, want rejection", err)
	}
	external := prebuiltCompat(LinkageExternal)
	if err := external.Validate(); err == nil {
		t.Errorf("external linkage: err = nil, want rejection")
	}
}

func TestEngineInventoryValidatePrebuiltUpstreamOrigin(t *testing.T) {
	doc := NewEngineInventoryDoc()
	doc.Installs["a"] = EngineInstall{Digest: "a", Origin: OriginPrebuiltUpstream}
	if err := doc.Validate(); err != nil {
		t.Errorf("prebuilt-upstream origin: %v", err)
	}
	doc.Installs["b"] = EngineInstall{Digest: "b", Origin: "vendor-drop"}
	err := doc.Validate()
	if err == nil || !strings.Contains(err.Error(), "prebuilt-upstream") {
		t.Errorf("unknown origin: err = %v, want the origin allowlist message", err)
	}
}

func TestEngineInstallRelativeExecutablePath(t *testing.T) {
	// Explicit relative path: returned in OS-native form.
	in := EngineInstall{Digest: "d", Executable: "llama-server", ExecutablePath: "llama-b13449/bin/llama-server"}
	got, err := in.RelativeExecutablePath()
	if err != nil || got != "llama-b13449/bin/llama-server" {
		t.Errorf("RelativeExecutablePath() = %q, %v", got, err)
	}
	// Empty ExecutablePath falls back to the historical flat layout.
	flat := EngineInstall{Digest: "d", Executable: "llama-server"}
	got, err = flat.RelativeExecutablePath()
	if err != nil || got != "llama-server" {
		t.Errorf("flat fallback = %q, %v", got, err)
	}
	// Neither field: rejected.
	if _, err := (EngineInstall{Digest: "d"}).RelativeExecutablePath(); err == nil {
		t.Errorf("empty record: err = nil, want rejection")
	}
	// Unsafe shapes are rejected (the record is never trusted blindly).
	for _, bad := range []EngineInstall{
		{Digest: "d", ExecutablePath: "/etc/passwd"},
		{Digest: "d", ExecutablePath: "../escape"},
		{Digest: "d", ExecutablePath: "a/../../escape"},
		{Digest: "d", ExecutablePath: "a//b"},
		{Digest: "d", ExecutablePath: `a\b`},
		{Digest: "d", ExecutablePath: "a\x00b"},
		{Digest: "d", ExecutablePath: "./a"},
	} {
		if _, err := bad.RelativeExecutablePath(); err == nil {
			t.Errorf("ExecutablePath %q: err = nil, want rejection", bad.ExecutablePath)
		}
	}
}

func TestRegistryArtifactCompanionsJSONRoundTrip(t *testing.T) {
	// Companions and the optional sbom omit cleanly when absent, and
	// survive a round trip when present (registry-schema.md §4.4/§5).
	a := RegistryArtifact{Name: "llama.cpp"}
	data, err := json.Marshal(a)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if strings.Contains(string(data), "companions") || strings.Contains(string(data), "sbom_sha256") {
		t.Errorf("absent companions/sbom must be omitted: %s", data)
	}
	a.Companions = []CompanionArchive{{
		URLs:          []string{"https://example.invalid/cudart.tar.gz"},
		SHA256:        strings.Repeat("ab", 32),
		Size:          42,
		ArchiveFormat: "tar.gz",
	}}
	a.Provenance.SBOMSHA256 = strings.Repeat("cd", 32)
	data, err = json.Marshal(a)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var back RegistryArtifact
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatalf("round trip: %v", err)
	}
	if len(back.Companions) != 1 || back.Companions[0].ArchiveFormat != "tar.gz" || back.Companions[0].Size != 42 {
		t.Errorf("companions round trip = %+v", back.Companions)
	}
	if back.Provenance.SBOMSHA256 != strings.Repeat("cd", 32) {
		t.Errorf("sbom round trip = %q", back.Provenance.SBOMSHA256)
	}
}
