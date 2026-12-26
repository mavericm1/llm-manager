package release

import (
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestNewer(t *testing.T) {
	for _, tc := range []struct {
		current, next string
		revision      int
		want          bool
	}{
		{"b9999", "b10000", 1, true},
		{"v0.9.4", "v0.10.0", 1, true},
		{"v0.10.0", "v0.9.4", 99, false},
		{"master-1301-dcff555", "master-1301-ffffff0", 2, false},
		{"master-1301-dcff555", "master-1302-9e162c7", 1, true},
		{"prism-b12389-d9963a7", "b12390", 1, false},
		{"tqp-v0.3.0", "tqp-v0.3.0", 2, true},
		{"b9999", "b9999", 1, false},
		{"unknown", "b9999", 1, false},
		{"b9999", "b18446744073709551616", 1, false},
	} {
		a := store.RegistryArtifact{UpstreamVersion: tc.next, RecipeRevision: tc.revision}
		if got := Newer(&a, tc.current, 1); got != tc.want {
			t.Errorf("%s -> %s revision %d: newer=%v", tc.current, tc.next, tc.revision, got)
		}
	}
}

func TestRetainedKeepsHardwareAndSourceIdentity(t *testing.T) {
	for _, tc := range []struct{ name, variant, tag, suffix string }{
		{"prism-llama.cpp", "prebuilt-cuda124", "prism-b12389-d9963a7", "b12389"},
		{"stable-diffusion.cpp", "prebuilt-rocm", "master-1288-123abcd", "master-1288"},
		{"llama.cpp", "prebuilt-cuda12-sm80", "b13709", "b13709"},
	} {
		in := store.EngineInstall{Name: tc.name, Variant: tc.variant, UpstreamVersion: tc.tag, Origin: store.OriginRegistry, Digest: "archive", Commit: "commit", Backend: "gpu"}
		a := store.RegistryArtifact{Name: in.Name, Variant: in.Variant + "-" + tc.suffix, UpstreamVersion: in.UpstreamVersion, Mode: store.ModePrebuilt, SHA256: in.Digest, Commit: in.Commit, Backend: in.Backend}
		if !Retained(a, in) {
			t.Errorf("%s: matching archive lost", tc.name)
		}
		for _, change := range []func(*store.RegistryArtifact){
			func(a *store.RegistryArtifact) { a.Variant = in.Variant },
			func(a *store.RegistryArtifact) { a.Variant = "prebuilt-other-" + tc.suffix },
			func(a *store.RegistryArtifact) { a.Commit = "different" },
			func(a *store.RegistryArtifact) { a.SHA256 = "different" },
			func(a *store.RegistryArtifact) { a.Backend = "cpu" },
			func(a *store.RegistryArtifact) { a.Mode = "build" },
		} {
			other := a
			change(&other)
			if Retained(other, in) {
				t.Errorf("%s: mismatched archive retained: %+v", tc.name, other)
			}
		}
	}
}
