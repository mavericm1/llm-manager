package installer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file implements the direct prebuilt-recipe install path (owner-
// approved Option 1 amendment, ARCHITECTURE.md §1/§4/§5/§6):
// "llmmgr engine install-prebuilt <recipe.toml>" consumes a Recipe Schema
// v1 mode = "prebuilt" recipe directly — the pinned official upstream
// release asset is downloaded (or supplied locally), verified against the
// pinned SHA-256, safely extracted (in-root relative symlinks honored for
// linkage "prebuilt-upstream"), optionally NixOS-patched, and committed as
// an immutable install with Origin "prebuilt-upstream".
//
// The install digest is DOMAIN-SEPARATED (PrebuiltRecipeDigest) exactly
// like the local-build digest: it can never collide with a signed registry
// archive digest, and the revocation gate additionally checks the raw
// pinned archive digest so a revoked upstream asset is refused here too.

// PrebuiltRecipeOptions controls one InstallFromPrebuiltRecipe call.
type PrebuiltRecipeOptions struct {
	// Activate promotes the new install to the family's active pointer
	// after installation. The FIRST install for a (name, variant) family
	// activates automatically when no active pointer exists yet; later
	// installs stage alongside the active engine unless Activate is true
	// — the exact same pin/activation rules as registry Install and local
	// builds (ARCHITECTURE.md §6).
	Activate bool
	// Force overrides a pin on a different digest during activation.
	Force bool
	// LocalAssetPath is a locally available copy of the pinned upstream
	// asset (the CLI --asset flag). It must be a regular file hashing to
	// the recipe's pinned [prebuilt].sha256; when set, no network I/O
	// happens for the main asset (offline installs).
	LocalAssetPath string
	// LocalCompanionPaths[i] is the local copy of companions[i] (the CLI
	// --companion flag, repeatable in recipe order). Entries are matched
	// by position; companions without a local path are downloaded. The
	// slice must not be longer than the companion list.
	LocalCompanionPaths []string
	// SkipNixOSPatch disables the NixOS interpreter/RUNPATH compatibility
	// patch for linkage "prebuilt-upstream" (the CLI --no-nixos-patch
	// flag). The patch is otherwise applied automatically on NixOS hosts
	// running the stub-ld.
	SkipNixOSPatch bool
	// OnProgress, when non-nil, receives the throttled progress events of
	// the pinned upstream asset download AND of every companion archive
	// download that is not supplied locally (forwarded into
	// download.Request.OnProgress). The zero value (nil) is a clean
	// no-op: an install without a progress sink behaves exactly as before
	// (100% backward compatible).
	OnProgress func(download.ProgressEvent)
}

// PrebuiltRecipeProvenanceName is the additional provenance file inside
// every prebuilt-recipe install directory (the analogue of the local
// build's local-build.json): it preserves the exact recipe identity, the
// upstream asset pins and the license record inside the immutable install.
const PrebuiltRecipeProvenanceName = "prebuilt-recipe.json"

// PrebuiltRecipeProvenance is the provenance record carried by every
// prebuilt-recipe install.
type PrebuiltRecipeProvenance struct {
	Schema           int      `json:"schema"`
	Name             string   `json:"name"`
	Variant          string   `json:"variant"`
	Version          string   `json:"version"`
	Digest           string   `json:"digest"`
	RecipeSHA256     string   `json:"recipe_sha256"`
	SourceRepo       string   `json:"source_repo"`
	SourceCommit     string   `json:"source_commit"`
	UpstreamVersion  string   `json:"upstream_version"`
	ArchiveSHA256    string   `json:"archive_sha256"`
	ArchiveFormat    string   `json:"archive_format"`
	ExecutablePath   string   `json:"executable_path"`
	ExecutableSHA256 string   `json:"executable_sha256"`
	UpstreamLicense  string   `json:"upstream_license,omitempty"`
	CompanionSHA256  []string `json:"companion_sha256,omitempty"`
	NixOSPatched     bool     `json:"nixos_patched"`
	RecordedAt       string   `json:"recorded_at"`
}

// ReadPrebuiltRecipeProvenance reads the prebuilt-recipe provenance record
// from an install directory.
func ReadPrebuiltRecipeProvenance(installDir string) (PrebuiltRecipeProvenance, error) {
	var prov PrebuiltRecipeProvenance
	data, err := os.ReadFile(filepath.Join(installDir, PrebuiltRecipeProvenanceName))
	if err != nil {
		return prov, fmt.Errorf("installer: read prebuilt-recipe provenance %s: %w", installDir, err)
	}
	if err := json.Unmarshal(data, &prov); err != nil {
		return prov, fmt.Errorf("installer: parse prebuilt-recipe provenance %s: %w", installDir, err)
	}
	return prov, nil
}

// PrebuiltRecipeSHA256 returns the deterministic recipe identity digest:
// the 64-hex SHA-256 over the canonical encoding
// "prebuilt-recipe-sha\x00" + source TOML bytes + "\x00" + variant TOML
// bytes. It identifies the EXACT recipe files consumed by this install
// (the registry contract's canonical merged-JSON digest is a 0A
// packaging concern; this domain-separated digest is the local identity
// recorded in knownRecipes.json and prebuilt-recipe.json).
func PrebuiltRecipeSHA256(sourceTOML, variantTOML []byte) string {
	h := sha256.New()
	_, _ = h.Write([]byte("prebuilt-recipe-sha\x00"))
	_, _ = h.Write(sourceTOML)
	_, _ = h.Write([]byte{0})
	_, _ = h.Write(variantTOML)
	return hex.EncodeToString(h.Sum(nil))
}

// PrebuiltRecipeDigest returns the deterministic immutable install digest
// for a prebuilt-recipe install: the 64-hex SHA-256 over the canonical
// encoding "prebuilt-recipe\x00" + archiveSHA256 + "\x00" + recipeSHA256.
// The "prebuilt-recipe" domain prefix makes recipe digests strictly
// distinct from signed registry archive digests AND local-build digests
// even for byte-identical content.
func PrebuiltRecipeDigest(archiveSHA256, recipeSHA256 string) string {
	h := sha256.New()
	_, _ = h.Write([]byte("prebuilt-recipe\x00"))
	_, _ = h.Write([]byte(archiveSHA256))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(recipeSHA256))
	return hex.EncodeToString(h.Sum(nil))
}

// ---------------------------------------------------------------------------
// InstallFromPrebuiltRecipe.
// ---------------------------------------------------------------------------

// InstallFromPrebuiltRecipe installs one Recipe Schema v1 mode =
// "prebuilt" recipe directly (owner-approved Option 1 amendment):
//
//  1. parse + strictly validate the sibling source.toml and the variant
//     TOML (unknown keys rejected; every §5 field rule enforced),
//  2. compute the deterministic recipe identity digest and the
//     domain-separated install digest,
//  3. refuse known-revoked digests (the install digest, the raw pinned
//     archive digest AND the executable/companion digests),
//  4. serialize per-family installs under the installation flock,
//  5. fast-fail on a pin blocking activation and reuse an already-
//     installed, on-disk-verified build idempotently,
//  6. resolve the asset: the local --asset file (hash-verified against
//     the pinned SHA-256) or a verified 1D download; companions likewise
//     (--companion local files or verified downloads),
//  7. stage + safely extract (in-root relative symlinks allowed for
//     linkage "prebuilt-upstream"), verify the executable against the
//     pinned executable_sha256 when present (otherwise record the
//     computed digest), extract companions beside the executable,
//  8. apply the NixOS interpreter/RUNPATH compatibility patch on stub-ld
//     hosts (NO-OP elsewhere or with SkipNixOSPatch),
//  9. atomically promote into engines/<name>/<variant>/<version>/<sha>/
//     and commit knownRecipes.json → engineInventory.json in the
//     canonical lock order with Origin "prebuilt-upstream".
func (in *Installer) InstallFromPrebuiltRecipe(ctx context.Context, variantTOMLPath string, opts PrebuiltRecipeOptions) (store.EngineInstall, error) {
	recipe, err := parsePrebuiltRecipe(variantTOMLPath)
	if err != nil {
		return store.EngineInstall{}, err
	}
	artifact := recipe.artifact
	if artifact.Linkage == store.LinkageManagedPython {
		if err := checkVLLMRecipe(ctx, recipe, opts.SkipNixOSPatch); err != nil {
			return store.EngineInstall{}, err
		}
	}
	if len(opts.LocalCompanionPaths) > len(recipe.companions) {
		return store.EngineInstall{}, fmt.Errorf("installer: %d companion file(s) given but the recipe declares %d companion(s)", len(opts.LocalCompanionPaths), len(recipe.companions))
	}

	// Step 6 (resolve) runs BEFORE the identity gates below only to learn
	// the verified asset size; the digest pins come from the recipe, so
	// the revocation gate can run on the pinned digests directly.
	digest := PrebuiltRecipeDigest(artifact.SHA256, recipe.recipeSHA256)

	// Step 3: revocation gate — the domain-separated install digest, the
	// RAW pinned archive digest (a revoked upstream asset must be refused
	// here exactly as in the registry path), the pinned executable digest
	// and every companion digest.
	revokedDigests := []string{digest, artifact.SHA256}
	if _, lockDigest, ok := vllmLockDigest(artifact.Variant, recipe.recipeSHA256); ok {
		revokedDigests = append(revokedDigests, lockDigest)
	}
	if artifact.ExecutableSHA256 != "" {
		revokedDigests = append(revokedDigests, artifact.ExecutableSHA256)
	}
	for _, comp := range recipe.companions {
		revokedDigests = append(revokedDigests, comp.SHA256)
	}
	if err := in.checkNotRevoked(ctx, revokedDigests...); err != nil {
		return store.EngineInstall{}, err
	}

	// Step 4: per-engine installation flock (same lock as every other
	// install path). Store locks are never held across the download.
	release, err := acquireInstallLock(ctx, in.Paths.LocksDir(), artifact.Name, artifact.Variant)
	if err != nil {
		return store.EngineInstall{}, err
	}
	defer release()

	// Step 5: pin fast-fail + idempotent reuse.
	if opts.Activate && !opts.Force {
		doc, rerr := in.Stores.EngineInventory().Read(ctx)
		if rerr != nil {
			return store.EngineInstall{}, fmt.Errorf("installer: read engineInventory: %w", rerr)
		}
		if ptr, ok := doc.Pointers[artifact.Name+"/"+artifact.Variant]; ok &&
			ptr.PinnedDigest != "" && ptr.PinnedDigest != digest && ptr.ActiveDigest != "" {
			return store.EngineInstall{}, fmt.Errorf("%w: %s/%s is pinned to %s", ErrPinnedConflict, artifact.Name, artifact.Variant, ptr.PinnedDigest)
		}
	}
	if existing, done, ierr := in.prebuiltIdempotent(ctx, digest, opts); ierr != nil || done {
		return existing, ierr
	}

	// Step 6: resolve + verify the main asset (local file or download).
	asset, aerr := in.resolvePrebuiltAsset(ctx, artifact, opts)
	if aerr != nil {
		return store.EngineInstall{}, aerr
	}
	defer asset.cleanup()
	artifact.Size = asset.size

	// Companions: local files (hash-verified) or verified downloads.
	companionPaths := make([]string, len(recipe.companions))
	companions := recipe.companions
	for i := range companions {
		if i < len(opts.LocalCompanionPaths) && strings.TrimSpace(opts.LocalCompanionPaths[i]) != "" {
			p, err := verifyLocalCompanion(opts.LocalCompanionPaths[i], companions[i].SHA256, i)
			if err != nil {
				return store.EngineInstall{}, err
			}
			companionPaths[i] = p
			companions[i].Size = fileSizeOrZero(p)
			continue
		}
		p, size, err := in.downloadPrebuiltCompanion(ctx, artifact, i, companions[i], opts.OnProgress)
		if err != nil {
			return store.EngineInstall{}, err
		}
		companionPaths[i] = p
		companions[i].Size = size
		defer func(path string) { _ = os.Remove(path) }(p)
	}
	artifact.Companions = companions

	// The resolved artifact must now satisfy the full install-path
	// validation (size, digests, formats, companion rules).
	if err := validateArtifactFields(artifact); err != nil {
		return store.EngineInstall{}, err
	}

	// Steps 7–9: stage, verify, patch, promote, commit.
	now := time.Now().UTC()
	if in.Now != nil {
		now = in.Now().UTC()
	}
	staged, execSHA, _, serr := in.stagePrebuilt(ctx, artifact, recipe, asset.path, companionPaths, now, opts.SkipNixOSPatch)
	if serr != nil {
		return store.EngineInstall{}, serr
	}

	version := VersionString(artifact)
	installDir, err := in.Paths.EngineInstallDir(artifact.Name, artifact.Variant, version, digest)
	if err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: resolve install dir: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(installDir), 0o755); err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: create parent of %s: %w", installDir, err)
	}
	promoted := false
	if _, statErr := os.Stat(installDir); statErr == nil {
		if artifact.Linkage == store.LinkageManagedPython {
			// A verified inventory match already returned above. Never
			// adopt an untracked environment at the expected location.
			_ = os.RemoveAll(staged)
			return store.EngineInstall{}, fmt.Errorf("installer: untracked managed runtime at %s", installDir)
		}
		// A concurrent/prior run already published this exact digest:
		// drop the staging copy and reuse the published install.
		_ = os.RemoveAll(staged)
	} else if err := os.Rename(staged, installDir); err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: promote staged prebuilt install to %s: %w", installDir, err)
	} else {
		promoted = true
	}

	record, err := in.commitPrebuiltRecipe(ctx, recipe, artifact, digest, version, installDir, execSHA, now, opts)
	if err != nil {
		if promoted {
			_ = os.RemoveAll(installDir)
		}
		return store.EngineInstall{}, err
	}
	return record, nil
}

// prebuiltIdempotent returns the existing record when this exact digest
// is already installed and verified on disk, optionally applying the
// activation rules. It reports done=true when the caller can return
// immediately.
func (in *Installer) prebuiltIdempotent(ctx context.Context, digest string, opts PrebuiltRecipeOptions) (store.EngineInstall, bool, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: read engineInventory: %w", err)
	}
	existing, ok := doc.Installs[digest]
	if !ok {
		return store.EngineInstall{}, false, nil
	}
	if err := verifyInstalledExecutable(existing); err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: existing prebuilt install %s failed verification: %w", digest, err)
	}
	if !opts.Activate {
		return existing, true, nil
	}
	if err := in.activateDigest(ctx, existing.Name, existing.Variant, digest, InstallOptions{Force: opts.Force}); err != nil {
		return store.EngineInstall{}, false, err
	}
	return existing, true, nil
}

// resolvedAsset is one resolved (downloaded or locally supplied) main
// asset with its cleanup function.
type resolvedAsset struct {
	path    string
	size    int64
	cleanup func()
}

// resolvePrebuiltAsset resolves the pinned upstream asset: the local
// --asset file (verified to hash to the pinned SHA-256) or a verified
// 1D download with mirror fallback.
func (in *Installer) resolvePrebuiltAsset(ctx context.Context, artifact store.RegistryArtifact, opts PrebuiltRecipeOptions) (resolvedAsset, error) {
	if strings.TrimSpace(opts.LocalAssetPath) != "" {
		p := opts.LocalAssetPath
		fi, err := os.Lstat(p)
		if err != nil {
			return resolvedAsset{}, fmt.Errorf("installer: local asset %s: %w", p, err)
		}
		if !fi.Mode().IsRegular() {
			return resolvedAsset{}, fmt.Errorf("installer: local asset %s is not a regular file", p)
		}
		got, err := hashFileSHA256(p)
		if err != nil {
			return resolvedAsset{}, fmt.Errorf("installer: hash local asset %s: %w", p, err)
		}
		if got != artifact.SHA256 {
			return resolvedAsset{}, fmt.Errorf("%w: local asset %s: recipe pins %s, file hashes to %s", ErrExecutableDigestMismatch, p, artifact.SHA256, got)
		}
		return resolvedAsset{path: p, size: fi.Size(), cleanup: func() {}}, nil
	}
	if in.Downloads == nil {
		return resolvedAsset{}, errors.New("installer: no asset source: pass --asset <local-file> or configure the download client")
	}
	destDir := in.Paths.DownloadsCacheDir()
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return resolvedAsset{}, fmt.Errorf("installer: create downloads cache dir: %w", err)
	}
	ext := ".bin"
	if artifact.ArchiveFormat != FormatRaw {
		ext = "." + artifact.ArchiveFormat
	}
	dest := filepath.Join(destDir, fmt.Sprintf("engine-prebuilt-%s%s", artifact.SHA256, ext))
	res, err := in.Downloads.Download(ctx, download.Request{
		URLs:           artifact.URLs,
		DestPath:       dest,
		BookkeepingDir: destDir,
		ExpectedSHA256: artifact.SHA256,
		RequireSHA256:  true,
		OnProgress:     opts.OnProgress,
	})
	if err != nil {
		return resolvedAsset{}, fmt.Errorf("installer: download prebuilt asset %s/%s %s: %w", artifact.Name, artifact.Variant, artifact.SHA256, err)
	}
	return resolvedAsset{path: res.DestPath, size: res.Size, cleanup: func() { _ = os.Remove(res.DestPath) }}, nil
}

// downloadPrebuiltCompanion verifies one companion archive through the
// 1D client (full SHA-256 verification; the recipe contract pins no
// companion size) into the downloads cache. onProgress (may be nil) is
// forwarded into the download request.
func (in *Installer) downloadPrebuiltCompanion(ctx context.Context, artifact store.RegistryArtifact, index int, comp store.CompanionArchive, onProgress func(download.ProgressEvent)) (string, int64, error) {
	if in.Downloads == nil {
		return "", 0, fmt.Errorf("installer: companion %d of %s/%s has no local file and no download client is configured", index, artifact.Name, artifact.Variant)
	}
	destDir := in.Paths.DownloadsCacheDir()
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return "", 0, fmt.Errorf("installer: create downloads cache dir: %w", err)
	}
	dest := filepath.Join(destDir, fmt.Sprintf("engine-prebuilt-companion-%s-%d.%s", artifact.SHA256, index, comp.ArchiveFormat))
	res, err := in.Downloads.Download(ctx, download.Request{
		URLs:           comp.URLs,
		DestPath:       dest,
		BookkeepingDir: destDir,
		ExpectedSHA256: comp.SHA256,
		RequireSHA256:  true,
		OnProgress:     onProgress,
	})
	if err != nil {
		return "", 0, fmt.Errorf("installer: download companion %d of %s/%s %s: %w", index, artifact.Name, artifact.Variant, comp.SHA256, err)
	}
	return res.DestPath, res.Size, nil
}

// verifyLocalCompanion checks that a locally supplied companion file is a
// regular file hashing to the pinned SHA-256.
func verifyLocalCompanion(path, wantSHA256 string, index int) (string, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		return "", fmt.Errorf("installer: companion file %d (%s): %w", index, path, err)
	}
	if !fi.Mode().IsRegular() {
		return "", fmt.Errorf("installer: companion file %d (%s) is not a regular file", index, path)
	}
	got, err := hashFileSHA256(path)
	if err != nil {
		return "", fmt.Errorf("installer: hash companion file %d (%s): %w", index, path, err)
	}
	if got != wantSHA256 {
		return "", fmt.Errorf("%w: companion file %d (%s): recipe pins %s, file hashes to %s", ErrExecutableDigestMismatch, index, path, wantSHA256, got)
	}
	return path, nil
}

// fileSizeOrZero returns the size of path or 0 when it cannot be stat'd
// (the digest is the trust anchor; the size is bookkeeping only).
func fileSizeOrZero(path string) int64 {
	fi, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return fi.Size()
}

// stagePrebuilt extracts the verified asset and its companions into a
// fresh staging directory under engines/, verifies the executable against
// the pinned executable_sha256 (when present), applies the NixOS
// compatibility patch and writes the provenance records. It returns the
// staging directory, the final executable digest (post-patch when
// patched) and whether the NixOS patch was applied. On ANY error the
// staging directory is removed.
func (in *Installer) stagePrebuilt(ctx context.Context, artifact store.RegistryArtifact, recipe *parsedPrebuiltRecipe, archivePath string, companionPaths []string, now time.Time, skipNixOSPatch bool) (string, string, bool, error) {
	limits := in.extractionLimits(artifact)
	enginesDir := in.Paths.EnginesDir()
	if err := os.MkdirAll(enginesDir, 0o755); err != nil {
		return "", "", false, fmt.Errorf("installer: create engines dir: %w", err)
	}
	staged, err := os.MkdirTemp(enginesDir, ".staging-")
	if err != nil {
		return "", "", false, fmt.Errorf("installer: create staging dir: %w", err)
	}
	fail := func(err error) (string, string, bool, error) {
		_ = os.RemoveAll(staged)
		return "", "", false, err
	}
	extractRoot := staged
	if artifact.Linkage == store.LinkageManagedPython {
		uvDir, uerr := os.MkdirTemp(staged, ".uv-bootstrap-")
		if uerr != nil {
			return fail(fmt.Errorf("installer: create uv staging dir: %w", uerr))
		}
		defer func() { _ = os.RemoveAll(uvDir) }()
		extractRoot = uvDir
	}
	if err := Extract(ctx, artifact.ArchiveFormat, archivePath, extractRoot, artifact.ExecutablePath, limits); err != nil {
		return fail(fmt.Errorf("installer: extract %s: %w", artifact.SHA256, err))
	}
	execPath := filepath.Join(extractRoot, filepath.FromSlash(artifact.ExecutablePath))
	if err := os.Chmod(execPath, 0o755); err != nil {
		return fail(fmt.Errorf("installer: chmod %s: %w", execPath, err))
	}
	got, err := hashFileSHA256(execPath)
	if err != nil {
		return fail(fmt.Errorf("installer: hash extracted executable: %w", err))
	}
	execSHA := got
	if artifact.ExecutableSHA256 != "" && got != artifact.ExecutableSHA256 {
		return fail(fmt.Errorf("%w: %s/%s: recipe pins %s, extracted executable hashes to %s", ErrExecutableDigestMismatch, artifact.Name, artifact.Variant, artifact.ExecutableSHA256, got))
	}
	// A managed recipe extracts a static uv bootstrap. Patch the private
	// interpreter and its CUDA tools instead of the bootstrap itself.
	var applied bool
	if artifact.Linkage == store.LinkageManagedPython {
		execSHA, applied, err = prepareVLLM(ctx, staged, execPath, companionPaths, artifact.Backend, vllmLock(artifact.Variant, recipe.recipeSHA256), skipNixOSPatch, now)
		if err != nil {
			return fail(err)
		}
		artifact.ExecutablePath = vllmInterpreter(staged, artifact.Backend)
	} else {
		// Companions land beside the executable so $ORIGIN-relative loading
		// finds them (the NixOS patch puts $ORIGIN first in the RUNPATH).
		for i, companionPath := range companionPaths {
			if err := in.extractCompanion(ctx, staged, execPath, i, artifact.Companions[i], companionPath, limits); err != nil {
				return fail(err)
			}
		}
		var rec NixOSCompatRecord
		rec, applied, err = applyNixOSCompat(ctx, staged, execPath, artifact.Linkage, artifact.Backend, skipNixOSPatch, now)
		if err != nil {
			return fail(err)
		}
		if applied {
			if err := writeNixOSCompatRecord(staged, rec); err != nil {
				return fail(err)
			}
			execSHA = rec.PatchedExecutableSHA256
		}
	}
	// The provenance record preserves the recipe identity, the upstream
	// pins and the license record inside the immutable install.
	companionSHAs := make([]string, 0, len(artifact.Companions))
	for _, comp := range artifact.Companions {
		companionSHAs = append(companionSHAs, comp.SHA256)
	}
	prov := PrebuiltRecipeProvenance{
		Schema:           1,
		Name:             artifact.Name,
		Variant:          artifact.Variant,
		Version:          VersionString(artifact),
		Digest:           PrebuiltRecipeDigest(artifact.SHA256, recipe.recipeSHA256),
		RecipeSHA256:     recipe.recipeSHA256,
		SourceRepo:       recipe.sourceRepo,
		SourceCommit:     artifact.Commit,
		UpstreamVersion:  artifact.UpstreamVersion,
		ArchiveSHA256:    artifact.SHA256,
		ArchiveFormat:    artifact.ArchiveFormat,
		ExecutablePath:   filepath.ToSlash(artifact.ExecutablePath),
		ExecutableSHA256: execSHA,
		UpstreamLicense:  recipe.upstreamLicense,
		CompanionSHA256:  companionSHAs,
		NixOSPatched:     applied,
		RecordedAt:       now.Format(time.RFC3339),
	}
	if err := writeJSONFile(filepath.Join(staged, PrebuiltRecipeProvenanceName), prov); err != nil {
		return fail(err)
	}
	return staged, execSHA, applied, nil
}

// writeJSONFile writes v as indented JSON with a trailing newline to
// path.
func writeJSONFile(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("installer: marshal %s: %w", path, err)
	}
	data = append(data, '\n')
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("installer: write %s: %w", path, err)
	}
	return nil
}

// commitPrebuiltRecipe commits the prebuilt-recipe install to the two
// state stores in the canonical lock order (knownRecipes →
// engineInventory, ARCHITECTURE.md §3) and applies the exact pin /
// activation rules shared by every install path.
func (in *Installer) commitPrebuiltRecipe(ctx context.Context, recipe *parsedPrebuiltRecipe, artifact store.RegistryArtifact, digest, version, installDir, execSHA string, now time.Time, opts PrebuiltRecipeOptions) (store.EngineInstall, error) {
	// 1. knownRecipes upsert (canonical order: knownRecipes first).
	err := in.Stores.KnownRecipes().Update(ctx, func(doc *store.KnownRecipesDoc) error {
		if doc.Recipes == nil {
			doc.Recipes = map[string]store.KnownRecipe{}
		}
		doc.Recipes[artifact.Name+"/"+artifact.Variant] = store.KnownRecipe{
			Name:            artifact.Name,
			Variant:         artifact.Variant,
			Mode:            store.ModePrebuilt,
			Revision:        artifact.RecipeRevision,
			UpstreamVersion: artifact.UpstreamVersion,
			Commit:          artifact.Commit,
			RecipeSHA256:    recipe.recipeSHA256,
			Compatibility:   artifactCompatibility(artifact),
			UpdatedAt:       now.Format(time.RFC3339),
		}
		return nil
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: commit knownRecipes: %w", err)
	}

	// 2. engineInventory: immutable install record + pointer rules.
	compat := artifactCompatibility(artifact)
	var runtimeSHA string
	if artifact.Linkage == store.LinkageManagedPython {
		artifact.ExecutablePath = vllmInterpreter(installDir, artifact.Backend)
		runtimeSHA, err = vllmRuntimeDigest(installDir, artifact.Backend)
		if err != nil {
			return store.EngineInstall{}, err
		}
	}
	record := store.EngineInstall{
		Compatibility:       &compat,
		PythonRuntimeSHA256: runtimeSHA,
		Digest:              digest,
		ExecutableSHA256:    execSHA,
		Name:                artifact.Name,
		Variant:             artifact.Variant,
		Version:             version,
		UpstreamVersion:     artifact.UpstreamVersion,
		Commit:              artifact.Commit,
		RecipeRevision:      artifact.RecipeRevision,
		Adapter:             artifact.Adapter,
		AdapterVersion:      artifact.AdapterVersion,
		Executable:          filepath.Base(artifact.ExecutablePath),
		ExecutablePath:      filepath.ToSlash(artifact.ExecutablePath),
		InstallDir:          installDir,
		Origin:              store.OriginPrebuiltUpstream,
		Linkage:             artifact.Linkage,
		Backend:             artifact.Backend,
		InstalledAt:         now.Format(time.RFC3339),
	}
	if artifact.Linkage == store.LinkageManagedPython {
		record.PythonInputSHA256 = []string{artifact.ExecutableSHA256}
		for _, comp := range artifact.Companions {
			record.PythonInputSHA256 = append(record.PythonInputSHA256, comp.SHA256)
		}
		_, lockDigest, _ := vllmLockDigest(artifact.Variant, recipe.recipeSHA256)
		record.PythonInputSHA256 = append(record.PythonInputSHA256, artifact.SHA256, lockDigest)
	}
	err = in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		if doc.Installs == nil {
			doc.Installs = map[string]store.EngineInstall{}
		}
		doc.Installs[digest] = record
		key := artifact.Name + "/" + artifact.Variant
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		ptr := doc.Pointers[key]
		if ptr.ActiveDigest == "" {
			// First install for this family: it becomes active.
			ptr.ActiveDigest = digest
		} else if opts.Activate {
			if ptr.PinnedDigest != "" && ptr.PinnedDigest != digest && !opts.Force {
				return fmt.Errorf("%w: %s is pinned to %s", ErrPinnedConflict, key, ptr.PinnedDigest)
			}
			if ptr.ActiveDigest != digest {
				ptr.LastKnownGoodDigest = ptr.ActiveDigest
			}
			ptr.ActiveDigest = digest
		}
		doc.Pointers[key] = ptr
		return nil
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: commit engineInventory: %w", err)
	}
	return record, nil
}
