package installer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/engines/release"
	"github.com/mavericm1/llm-manager/internal/store"
)

// RegistryCompanionsName is package provenance, stored beside the installed
// binaries so a later index rotation cannot erase their companion identities.
const RegistryCompanionsName = "registry-companions.json"

type registryCompanions struct {
	Schema           int      `json:"schema"`
	ArchiveSHA256    string   `json:"archive_sha256"`
	ExecutableSHA256 string   `json:"executable_sha256"`
	CompanionSHA256  []string `json:"companion_sha256"`
}

func writeRegistryCompanions(staged string, a store.RegistryArtifact, executable string) error {
	path := filepath.Join(staged, RegistryCompanionsName)
	if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("installer: reserved package path %s is unavailable", path)
	}
	rec := registryCompanions{
		Schema: 1, ArchiveSHA256: a.SHA256, ExecutableSHA256: executable,
		CompanionSHA256: make([]string, 0, len(a.Companions)),
	}
	for _, c := range a.Companions {
		rec.CompanionSHA256 = append(rec.CompanionSHA256, c.SHA256)
	}
	if err := store.WriteJSONAtomic(path, rec); err != nil {
		return fmt.Errorf("installer: record registry companions: %w", err)
	}
	return nil
}

// ProvenanceFiles names the package records used by revocation checks.
// Empty names mean the corresponding inputs are covered by the inventory
// or do not apply. A missing optional record can appear between scans.
func ProvenanceFiles(in store.EngineInstall) (inputs, loader string) {
	if in.Linkage == store.LinkageManagedPython {
		return "", ""
	}
	switch in.Origin {
	case store.OriginPrebuiltUpstream:
		return PrebuiltRecipeProvenanceName, NixOSCompatFileName
	case store.OriginRegistry:
		if in.Linkage == store.LinkagePrebuiltUpstream {
			return RegistryCompanionsName, NixOSCompatFileName
		}
		return RegistryCompanionsName, ""
	default:
		return "", ""
	}
}

// CheckInstalledInputs includes the upstream identities retained in an
// immutable package. Consult them only when there are known revocations.
// The inventory alone identifies the installed binary, but a recipe has
// a derived install digest and a loader patch changes the binary digest.
func CheckInstalledInputs(ctx context.Context, in store.EngineInstall, set index.Revocations) error {
	revoked := set.Digests
	if err := ctx.Err(); err != nil || len(revoked) == 0 {
		return err
	}
	if release.InstallRevoked(in, revoked) {
		return fmt.Errorf("%w: %s or one of its inputs", ErrArtifactRevoked, in.Digest)
	}
	inputs, loader := ProvenanceFiles(in)
	patchRequired := false
	var companions []string
	switch inputs {
	case PrebuiltRecipeProvenanceName:
		prov, err := ReadPrebuiltRecipeProvenance(in.InstallDir)
		if err != nil {
			return err
		}
		if prov.Schema != 1 || prov.Digest != in.Digest || prov.ExecutableSHA256 != in.ExecutableSHA256 ||
			!isHex64(prov.ArchiveSHA256) || !isHex64(prov.RecipeSHA256) ||
			PrebuiltRecipeDigest(prov.ArchiveSHA256, prov.RecipeSHA256) != in.Digest {
			return fmt.Errorf("installer: prebuilt provenance does not match install %s", in.Digest)
		}
		if revoked[prov.ArchiveSHA256] {
			return fmt.Errorf("%w: archive %s", ErrArtifactRevoked, prov.ArchiveSHA256)
		}
		companions = prov.CompanionSHA256
		patchRequired = prov.NixOSPatched
	case RegistryCompanionsName:
		var rec registryCompanions
		err := readProvenance(in.InstallDir, inputs, &rec)
		switch {
		case errors.Is(err, os.ErrNotExist):
			// Older registry packages rely on retained signed listings.
			if set.RegistryPackages[in.Digest] {
				return fmt.Errorf("%w: registry package %s contains a revoked input", ErrArtifactRevoked, in.Digest)
			}
		case err != nil:
			return err
		case rec.Schema != 1 || rec.ArchiveSHA256 != in.Digest || rec.ExecutableSHA256 != in.ExecutableSHA256 || rec.CompanionSHA256 == nil:
			return fmt.Errorf("installer: registry companion provenance does not match install %s", in.Digest)
		default:
			companions = rec.CompanionSHA256
		}
	default:
		return nil
	}
	for _, digest := range companions {
		if !isHex64(digest) {
			return fmt.Errorf("installer: invalid companion digest for %s", in.Digest)
		}
		if revoked[digest] {
			return fmt.Errorf("%w: companion %s", ErrArtifactRevoked, digest)
		}
	}
	// Registry installs also retain the unpatched digest when the NixOS
	// compatibility step ran. Unpatched packages have no such record.
	if loader == "" {
		return nil
	}
	rec, err := ReadNixOSCompatRecord(in.InstallDir)
	if errors.Is(err, os.ErrNotExist) && !patchRequired {
		return nil
	}
	if err != nil {
		return err
	}
	if rec.Schema != 1 || rec.PatchedExecutableSHA256 != in.ExecutableSHA256 || !isHex64(rec.OriginalExecutableSHA256) {
		return fmt.Errorf("installer: NixOS provenance does not match install %s", in.Digest)
	}
	if revoked[rec.OriginalExecutableSHA256] {
		return fmt.Errorf("%w: original executable %s", ErrArtifactRevoked, rec.OriginalExecutableSHA256)
	}
	return nil
}

// Catalog scans can encounter old or incomplete installations. Only read
// small, regular package records and never follow a link outside the root.
func readProvenance(dir, name string, out any) error {
	const limit = 1 << 20
	path := filepath.Join(dir, name)
	fi, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !fi.Mode().IsRegular() || fi.Size() > limit {
		return fmt.Errorf("installer: invalid provenance file %s", path)
	}
	f, err := os.OpenInRoot(dir, name)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return err
	}
	if len(data) > limit {
		return fmt.Errorf("installer: oversized provenance file %s", path)
	}
	if err := json.Unmarshal(data, out); err != nil {
		return fmt.Errorf("installer: parse %s: %w", path, err)
	}
	return nil
}
