package resolver

import (
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestOfflineEmbeddingEvidence(t *testing.T) {
	a, _ := cpuVariantArtifacts()
	a.Commit = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"
	a.ExecutableSHA256 = "b938a4ab845481794a22bbef17f2133d282f1b6cd878a304defb73beab246837"
	a.SupportedArchitectures = nil
	in := installRecord(a)
	in.Origin = store.OriginLocalBuild
	in.Compatibility = &store.CompatibilitySummary{
		OS: a.OS, Arch: a.Arch, Backend: a.Backend, Linkage: a.Linkage, CPUFeatures: a.CPUFeatures, Formats: a.Formats,
	}
	verified := baseRequest(baseSnapshot(), smallModel())
	verified.Options.Embeddings = true
	verified.AuthorizesNewInstalls = false
	verified.EngineFamily, verified.Variant = a.Name, a.Variant

	check := func(install store.EngineInstall, candidates []store.RegistryArtifact, revoked string, want bool) {
		t.Helper()
		req := verified
		req.Candidates = candidates
		req.Inventory = store.NewEngineInventoryDoc()
		req.Inventory.Installs[install.Digest] = install
		req.Inventory.Pointers[install.Name+"/"+install.Variant] = store.EnginePointer{ActiveDigest: install.Digest, PinnedDigest: install.Digest}
		if revoked != "" {
			req.Revoked = map[string]bool{revoked: true}
		}
		d, err := Resolve(req)
		if want {
			if err != nil || d.Selected == nil || d.Selected.NeedsInstall || !slices.Contains(d.Selected.Artifact.Features, "embeddings") {
				t.Fatalf("expected verified installed engine, got %v, %+v", err, d.Rejections)
			}
			return
		}
		if err == nil || d.Selected != nil || len(d.Rejections) == 0 {
			t.Fatalf("unexpected selection: %+v", d)
		}
		reason := "embeddings"
		if revoked != "" {
			reason = "revoked"
		}
		if !strings.Contains(d.Rejections[0].Reason, reason) {
			t.Fatalf("expected %q, got %+v", reason, d.Rejections)
		}
	}
	check(in, nil, "", true)
	check(in, nil, in.ExecutableSHA256, false)
	check(in, nil, in.Digest, false)
	unknown := in
	unknown.ExecutableSHA256 = dig("unknown executable")
	check(unknown, nil, "", false)
	legacy := in
	legacy.Compatibility = nil
	check(legacy, nil, "", false)
	different := in
	different.Commit = testCommit
	check(different, nil, "", false)
	// A listed digest always follows the signed features, even when
	// expired. Only an existing install may run with a stale index.
	in.Origin = store.OriginRegistry
	check(in, []store.RegistryArtifact{a}, "", false)
	a.Features = append(a.Features, "embeddings")
	check(in, []store.RegistryArtifact{a}, "", true)
	check(in, nil, "", true)
	verified.Candidates = []store.RegistryArtifact{a}
	if d, err := Resolve(verified); err == nil || d.Selected != nil {
		t.Fatal("an expired listing authorized a new install")
	}
}
