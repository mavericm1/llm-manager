package store

import (
	"strings"
	"testing"
)

// TestDownloadableModelsValidateRefs exercises the additive schema-v1
// hf_ref relaxation (store-layout.md §3.2): "hf:", "local:" and
// "sha256:<64-hex>" refs pass Validate(); bare, empty, malformed and
// traversal/whitespace-laden refs are rejected.
func TestDownloadableModelsValidateRefs(t *testing.T) {
	const hex64 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	valid := []string{
		// Canonical Hub refs: existing behavior, unchanged.
		"hf:Qwen/Qwen3-8B-GGUF",
		"hf:org/repo:q4_k_m@main",
		"hf:org/repo@695e5736d0c39db2b0672b6d5a4f5718c05c6f42",
		// Locally imported model sets (reserved local namespace).
		"local:stories260k-f32",
		"local:stories260k-f32@sha256-0dd3e5a95c01",
		"local:my-model:Q4_K_M",
		"local:my-model:f32@sha256-deadbeefcafe",
		// Exact set-digest refs.
		"sha256:" + hex64,
		"sha256:" + strings.Repeat("ab", 32),
	}
	for _, ref := range valid {
		t.Run("valid/"+ref, func(t *testing.T) {
			d := NewDownloadableModelsDoc()
			d.Models["entry"] = DownloadableModel{ID: "entry", HFRef: ref}
			if err := d.Validate(); err != nil {
				t.Errorf("Validate() with hf_ref %q rejected: %v", ref, err)
			}
		})
	}

	invalid := []string{
		"",                                   // empty
		"org/repo",                           // bare unprefixed
		"Qwen/Qwen3-8B-GGUF",                 // bare unprefixed Hub form
		"sha256:xyz",                         // malformed digest
		"sha256:" + strings.Repeat("a", 63),  // too short
		"sha256:" + strings.Repeat("a", 65),  // too long
		"sha256:" + strings.Repeat("AB", 32), // uppercase hex
		"sha256:",                            // empty digest
		"local:",                             // empty repo
		"local:a/b",                          // repo with a separator
		"local:../etc",                       // traversal
		"local:repo with space",              // whitespace
		"local:repo:q@rev:extra",             // stray ":" after the revision
		"local:repo@",                        // empty revision
		"local:repo:",                        // empty quant
		"local:repo:q@",                      // hmm: empty revision after quant
		"hforef-without-colon",               // prefix without colon
	}
	for _, ref := range invalid {
		t.Run("invalid/"+ref, func(t *testing.T) {
			d := NewDownloadableModelsDoc()
			d.Models["entry"] = DownloadableModel{ID: "entry", HFRef: ref}
			if err := d.Validate(); err == nil {
				t.Errorf("Validate() accepted invalid hf_ref %q", ref)
			}
		})
	}
}

// TestDownloadableModelsLocalRefRoundTrip proves a catalog document mixing
// all three ref forms round-trips through the real store write path
// (Update validates before publishing).
func TestDownloadableModelsLocalRefRoundTrip(t *testing.T) {
	m, _ := testManager(t)
	err := m.DownloadableModels().Update(t.Context(), func(d *DownloadableModelsDoc) error {
		d.Models["hub-entry"] = DownloadableModel{ID: "hub-entry", HFRef: "hf:Qwen/Qwen3-8B-GGUF", Quant: "q4_k_m"}
		d.Models["local-entry"] = DownloadableModel{ID: "local-entry", HFRef: "local:stories260k-f32@sha256-0dd3e5a95c01", Quant: "f32"}
		d.Models["digest-entry"] = DownloadableModel{ID: "digest-entry", HFRef: "sha256:" + strings.Repeat("c", 64)}
		return nil
	})
	if err != nil {
		t.Fatalf("Update with mixed refs: %v", err)
	}
	doc, err := m.DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("Read: %v", err)
	}
	if len(doc.Models) != 3 {
		t.Fatalf("models = %d, want 3", len(doc.Models))
	}
	// A malformed ref is rejected loudly on write.
	err = m.DownloadableModels().Update(t.Context(), func(d *DownloadableModelsDoc) error {
		d.Models["bad"] = DownloadableModel{ID: "bad", HFRef: "sha256:not-a-digest"}
		return nil
	})
	if err == nil {
		t.Fatal("Update accepted a malformed sha256: ref")
	}
}

func TestManagedPythonPlatformRestrictions(t *testing.T) {
	hip := CompatibilitySummary{OS: "linux", Arch: "x86_64", GlibcMin: "2.34", Backend: "hip", Linkage: LinkageManagedPython, Formats: []string{"strata"}, GPUTargets: []string{"gfx1100"}}
	if err := hip.Validate(); err != nil {
		t.Fatal(err)
	}
	for _, change := range []func(*CompatibilitySummary){
		func(c *CompatibilitySummary) { c.GPUTargets = nil },
		func(c *CompatibilitySummary) { c.GPUTargets = []string{"gfx"} },
		func(c *CompatibilitySummary) { c.Backend = "sycl" },
		func(c *CompatibilitySummary) { c.Arch = "aarch64" },
		func(c *CompatibilitySummary) { c.Formats = []string{"basalt"} },
		func(c *CompatibilitySummary) { c.Linkage = LinkagePrebuiltUpstream },
	} {
		c := hip
		change(&c)
		if c.Validate() == nil {
			t.Errorf("accepted invalid recipe %+v", c)
		}
	}
	mac := CompatibilitySummary{OS: "darwin", Arch: "aarch64", Backend: "metal", Linkage: LinkageManagedPython, Formats: []string{"strata"}}
	if err := mac.Validate(); err != nil {
		t.Fatal(err)
	}
	mac.Formats = []string{"basalt"}
	if mac.Validate() == nil {
		t.Error("accepted Basalt on macOS")
	}
}
