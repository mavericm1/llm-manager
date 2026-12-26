package installer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/mavericm1/llm-manager/internal/engines/release"
	"github.com/mavericm1/llm-manager/internal/store"
)

// CheckInstalledInputs includes the upstream identities retained in an
// immutable package. Consult them only when there are known revocations.
// The inventory alone identifies the installed binary, but a recipe has
// a derived install digest and a loader patch changes the binary digest.
func CheckInstalledInputs(ctx context.Context, in store.EngineInstall, revoked map[string]bool) error {
	if err := ctx.Err(); err != nil || len(revoked) == 0 {
		return err
	}
	if release.InstallRevoked(in, revoked) {
		return fmt.Errorf("%w: %s or one of its inputs", ErrArtifactRevoked, in.Digest)
	}
	if in.Linkage == store.LinkageManagedPython {
		// The inventory already carries the bootstrap and interpreter inputs.
		return nil
	}
	patchRequired := false
	if in.Origin == store.OriginPrebuiltUpstream {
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
		for _, digest := range prov.CompanionSHA256 {
			if !isHex64(digest) {
				return fmt.Errorf("installer: invalid companion digest for %s", in.Digest)
			}
			if revoked[digest] {
				return fmt.Errorf("%w: companion %s", ErrArtifactRevoked, digest)
			}
		}
		patchRequired = prov.NixOSPatched
	} else if in.Origin != store.OriginRegistry || in.Linkage != store.LinkagePrebuiltUpstream {
		return nil
	}
	// Registry installs also retain the unpatched digest when the NixOS
	// compatibility step ran. Unpatched packages have no such record.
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
