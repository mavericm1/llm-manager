package release

import (
	_ "embed"
	"encoding/json"
	"slices"

	"github.com/mavericm1/llm-manager/internal/store"
)

// The release tools read the same reviewed pins. See docs/embeddings.md.
//
//go:embed llama_embeddings.json
var embeddingEvidence []byte

type embeddingBuild struct {
	Variant             string   `json:"variant"`
	UpstreamVersion     string   `json:"upstream_version"`
	Commit              string   `json:"commit"`
	RecipeRevision      int      `json:"recipe_revision"`
	Linkage             string   `json:"linkage"`
	ExecutableSHA256    string   `json:"executable_sha256"`
	ArchiveSHA256       string   `json:"archive_sha256"`
	RecipeInstallSHA256 string   `json:"recipe_install_sha256"`
	NixOSExecutables    []string `json:"nixos_executable_sha256s"`
}

var embeddingBuilds = func() []embeddingBuild {
	var builds []embeddingBuild
	if err := json.Unmarshal(embeddingEvidence, &builds); err != nil {
		panic(err) // invalid embedded release data
	}
	return builds
}()

func (pin embeddingBuild) matchesPackage(in store.EngineInstall) bool {
	return in.Digest != "" && (in.Origin == store.OriginRegistry && in.Digest == pin.ArchiveSHA256 ||
		in.Origin == store.OriginPrebuiltUpstream && in.Digest == pin.RecipeInstallSHA256)
}

// InstallRevoked checks the inventory digests and the original inputs of
// reviewed prebuilt packages. Direct recipes have a distinct install digest,
// and a NixOS loader patch replaces the recorded executable hash. Revocation
// follows package identity even if a profile does not request embeddings.
func InstallRevoked(in store.EngineInstall, revoked map[string]bool) bool {
	if in.Revoked(revoked) {
		return true
	}
	for _, pin := range embeddingBuilds {
		if pin.matchesPackage(in) && (revoked[pin.ArchiveSHA256] || revoked[pin.ExecutableSHA256]) {
			return true
		}
	}
	return false
}

// OfflineEmbeddings is only for installed digests absent from the channel.
// A listed artifact always uses its signed feature list. Legacy records
// without host requirements cannot establish that a tested target matches.
func OfflineEmbeddings(in store.EngineInstall, revoked map[string]bool) bool {
	c := in.Compatibility
	if c == nil || c.OS != "linux" || c.Arch != "x86_64" || !slices.Contains(c.Formats, "gguf") ||
		c.Backend != in.Backend || c.Linkage != in.Linkage || in.Digest == "" || InstallRevoked(in, revoked) ||
		in.Name != "llama.cpp" || in.Adapter != "llama-server" || in.AdapterVersion != 1 ||
		in.Executable != "llama-server" || in.Backend != "cpu" || in.ExecutableSHA256 == "" {
		return false
	}
	for _, pin := range embeddingBuilds {
		if in.UpstreamVersion != pin.UpstreamVersion || in.Commit != pin.Commit || in.RecipeRevision != pin.RecipeRevision ||
			in.Linkage != pin.Linkage || Series(in.Name, in.Variant, in.UpstreamVersion) != in.Name+"/"+pin.Variant {
			continue
		}
		if in.Linkage == store.LinkageFullyStatic {
			return (in.Origin == store.OriginLocalBuild || in.Origin == store.OriginRegistry) && in.ExecutableSHA256 == pin.ExecutableSHA256
		}
		// Dynamic packages also depend on the bundled libraries. Direct
		// recipe installs use a digest over the archive AND recipe. NixOS
		// patches the loader and host-specific library paths. Each resulting
		// executable must have passed the embedding checks for this package.
		if in.Linkage != store.LinkagePrebuiltUpstream {
			continue
		}
		if in.ExecutableSHA256 != pin.ExecutableSHA256 && !slices.Contains(pin.NixOSExecutables, in.ExecutableSHA256) {
			continue
		}
		return pin.matchesPackage(in)
	}
	return false
}
