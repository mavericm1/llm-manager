package release

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestEmbeddingBuildsMatchOnlyReviewedInstallations(t *testing.T) {
	if len(embeddingBuilds) == 0 {
		t.Fatal("no reviewed builds")
	}
	for _, pin := range embeddingBuilds {
		t.Run(pin.Variant+"-"+pin.UpstreamVersion, func(t *testing.T) {
			in := store.EngineInstall{
				Name: "llama.cpp", Adapter: "llama-server", AdapterVersion: 1, Executable: "llama-server", Backend: "cpu",
				Compatibility: &store.CompatibilitySummary{OS: "linux", Arch: "x86_64", Backend: "cpu", Linkage: pin.Linkage, Formats: []string{"gguf"}},
				Origin:        store.OriginRegistry, Digest: strings.Repeat("a", 64), Variant: pin.Variant, UpstreamVersion: pin.UpstreamVersion,
				Commit: pin.Commit, RecipeRevision: pin.RecipeRevision, Linkage: pin.Linkage, ExecutableSHA256: pin.ExecutableSHA256,
			}
			if pin.ArchiveSHA256 != "" {
				in.Digest = pin.ArchiveSHA256
			}
			if !OfflineEmbeddings(in, nil) {
				t.Fatal("reviewed build missing after index rotation")
			}
			for name, mutate := range map[string]func(*store.EngineInstall){
				"variant":    func(i *store.EngineInstall) { i.Variant += "-other" },
				"engine":     func(i *store.EngineInstall) { i.Name = "fork" },
				"version":    func(i *store.EngineInstall) { i.UpstreamVersion = "b99999" },
				"revision":   func(i *store.EngineInstall) { i.RecipeRevision++ },
				"adapter":    func(i *store.EngineInstall) { i.AdapterVersion++ },
				"backend":    func(i *store.EngineInstall) { i.Backend = "cuda" },
				"executable": func(i *store.EngineInstall) { i.ExecutableSHA256 = strings.Repeat("b", 64) },
				"origin":     func(i *store.EngineInstall) { i.Origin = "external" },
				"legacy":     func(i *store.EngineInstall) { i.Compatibility = nil },
			} {
				other := in
				mutate(&other)
				if OfflineEmbeddings(other, nil) {
					t.Errorf("unreviewed %s was allowed", name)
				}
			}
			if pin.Linkage != store.LinkagePrebuiltUpstream {
				return
			}
			in.Variant += "-" + pin.UpstreamVersion
			if !OfflineEmbeddings(in, nil) {
				t.Fatal("lost signed archive after variant retention")
			}
			in.Origin = store.OriginPrebuiltUpstream
			if OfflineEmbeddings(in, nil) {
				t.Fatal("direct install accepted a registry digest")
			}
			in.Variant = pin.Variant
			in.Digest = pin.RecipeInstallSHA256
			for _, digest := range append([]string{pin.ExecutableSHA256}, pin.NixOSExecutables...) {
				direct := in
				direct.ExecutableSHA256 = digest
				if !OfflineEmbeddings(direct, nil) {
					t.Fatalf("reviewed direct install %s not recognized", digest)
				}
				for _, revoked := range []string{digest, pin.ArchiveSHA256, pin.ExecutableSHA256} {
					if OfflineEmbeddings(direct, map[string]bool{revoked: true}) {
						t.Fatalf("build %s accepted revoked input %s", digest, revoked)
					}
				}
				direct.Digest = strings.Repeat("c", 64)
				if OfflineEmbeddings(direct, nil) {
					t.Fatalf("executable %s accepted in a different package", digest)
				}
			}
		})
	}
}
