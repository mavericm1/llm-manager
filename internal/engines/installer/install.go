package installer

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/engines/release"
	"github.com/mavericm1/llm-manager/internal/store"
)

var (
	// ErrArtifactRevoked marks an operation on an install whose archive
	// sha256 OR executable_sha256 appears in the persisted known
	// revocations (ARCHITECTURE.md §6 step 3: revoked digests are filtered
	// before selection, installation, rollback and launch — including
	// pinned installs).
	ErrArtifactRevoked = errors.New("installer: artifact digest is revoked")
	// ErrIndexExpired marks a new installation refused because the
	// persisted registry index is expired or absent: an expired index
	// cannot authorize new installations (ARCHITECTURE.md §6 step 3,
	// registry-schema.md §8 step 5).
	ErrIndexExpired = errors.New("installer: registry index is expired or missing; it cannot authorize new installations")
	// ErrExecutableDigestMismatch marks an extracted engine executable
	// whose SHA-256 does not match the signed artifact's
	// executable_sha256 (tampered or corrupt archive contents).
	ErrExecutableDigestMismatch = errors.New("installer: executable digest mismatch")
	// ErrNotInstalled marks a lifecycle operation on a digest that has no
	// entry in engineInventory.json.
	ErrNotInstalled = errors.New("installer: engine digest is not installed")
	// ErrPinnedConflict marks an activation attempt on a (name, variant)
	// family pinned to a DIFFERENT digest: a pin blocks unforced
	// activation (ARCHITECTURE.md §6: pins are explicit user intent).
	ErrPinnedConflict = errors.New("installer: engine family is pinned to a different digest")
)

// Installer performs verified, immutable engine installations and the
// engine lifecycle (workstream 1H).
//
// It wires together the 1A store manager (engineInventory.json), the 1G
// index client (revocations + candidate authorization) and the 1D download
// client (mirror-fallback verified transfers). All network I/O happens
// WITHOUT holding any file lock; engineInventory.json is only touched by
// short read-modify-write transactions (ARCHITECTURE.md §3).
type Installer struct {
	// Paths is the resolved XDG layout.
	Paths config.Paths
	// Stores is the 1A store manager.
	Stores *store.Manager
	// Index is the 1G signed registry index client.
	Index *index.Client
	// Downloads is the 1D verified transfer client.
	Downloads *download.Client
	// Limits bounds archive expansion during extraction.
	Limits ExtractLimits
	// Now overrides the install timestamp (defaults to time.Now().UTC).
	Now func() time.Time
}

// InstallOptions controls one Install call.
type InstallOptions struct {
	// Channel is the registry channel to authorize against (default
	// "stable"; "experimental" requires explicit opt-in).
	Channel string
	// Activate promotes the new install to the family's active pointer
	// after installation. The FIRST install for a (name, variant) family
	// activates automatically when no active pointer exists yet; later
	// installs stage alongside the active engine unless Activate is true —
	// an index refresh never silently replaces a working engine
	// (ARCHITECTURE.md §6).
	Activate bool
	// SkipFreshnessCheck bypasses the expiry authorization check. It must
	// stay false in production: an expired index cannot authorize new
	// registry installations (ARCHITECTURE.md §6 step 3).
	SkipFreshnessCheck bool
	// Force overrides a pin on a different digest during activation.
	Force bool
	// MovePin moves an existing pin with a forced update so the resolver
	// follows the newly activated release. Ordinary installs leave pins alone.
	MovePin bool
	// SkipNixOSPatch disables the NixOS interpreter/DT_RPATH compatibility
	// patch for prebuilt-upstream artifacts (mirrors
	// PrebuiltRecipeOptions.SkipNixOSPatch). The default false applies the
	// patch on NixOS stub-ld hosts; it is a documented NO-OP everywhere
	// else and for every other linkage.
	SkipNixOSPatch bool
	// OnProgress, when non-nil, receives the throttled progress events of
	// the artifact archive download AND of every companion archive
	// download (forwarded into download.Request.OnProgress). The zero
	// value (nil) is a clean no-op: an install without a progress sink
	// behaves exactly as before (100% backward compatible).
	OnProgress func(download.ProgressEvent)
}

// channelOrDefault returns opts.Channel or the stable default.
func (o InstallOptions) channelOrDefault() string {
	if o.Channel == "" {
		return store.ChannelStable
	}
	return o.Channel
}

// VersionString is the immutable install version identifier:
// "<upstream_version>-r<recipe_revision>" (ARCHITECTURE.md §6 step 5:
// engines/<name>/<variant>/<version>/<sha>/).
func VersionString(artifact store.RegistryArtifact) string {
	return fmt.Sprintf("%s-r%d", artifact.UpstreamVersion, artifact.RecipeRevision)
}

// Install downloads, verifies and immutably installs one signed registry
// artifact (ARCHITECTURE.md §6 steps 3–5):
//
//  1. refuse revoked archive or executable digests,
//  2. refuse when the persisted index is expired (unless explicitly
//     skipped),
//  3. serialize per-family installs under an installation flock,
//  4. download the archive with mirror fallback and full SHA-256
//     verification,
//  5. run the shared local install path (installVerifiedArchive): safe
//     extraction, executable digest verification, atomic promotion and
//     the engineInventory.json commit.
//
// The offline ImportBundle (workstream 2F) skips steps 1–4 (the bundle
// carries its own verified snapshot and archives) and calls the very same
// installVerifiedArchive path.
func (in *Installer) Install(ctx context.Context, artifact store.RegistryArtifact, opts InstallOptions) (store.EngineInstall, error) {
	if err := validateArtifact(artifact); err != nil {
		return store.EngineInstall{}, err
	}
	// Step 1: revocation gate — BOTH the archive and the executable
	// digest (registry-schema.md §8 step 7).
	digests := []string{artifact.SHA256, artifact.ExecutableSHA256}
	for _, c := range artifact.Companions {
		digests = append(digests, c.SHA256)
	}
	if err := in.checkNotRevoked(ctx, digests...); err != nil {
		return store.EngineInstall{}, err
	}
	// Step 2: expiry authorization gate.
	managed := artifact.Linkage == store.LinkageManagedPython
	if !opts.SkipFreshnessCheck || managed {
		view, err := in.Index.Candidates(ctx, opts.channelOrDefault())
		if err != nil {
			return store.EngineInstall{}, fmt.Errorf("installer: read candidate view: %w", err)
		}
		if !view.AuthorizesNewInstalls {
			return store.EngineInstall{}, fmt.Errorf("%w (channel %q, snapshot %d, expires %q)", ErrIndexExpired, opts.channelOrDefault(), view.LastSnapshot, view.Expires)
		}
		if managed {
			found := false
			for _, a := range view.Artifacts {
				if reflect.DeepEqual(a, artifact) {
					found = true
					break
				}
			}
			if !found {
				return store.EngineInstall{}, fmt.Errorf("installer: managed runtime is absent from the signed channel")
			}
			if err := checkVLLMHost(ctx, artifact, opts.SkipNixOSPatch); err != nil {
				return store.EngineInstall{}, err
			}
		}
	}

	// Step 3: per-engine installation flock — keyed by
	// sha256("<name>/<variant>"). The engineInventory.json store locks are
	// NOT held here and are NEVER held across the download or extraction
	// below (ARCHITECTURE.md §3).
	release, err := acquireInstallLock(ctx, in.Paths.LocksDir(), artifact.Name, artifact.Variant)
	if err != nil {
		return store.EngineInstall{}, err
	}
	defer release()

	// An already-installed, on-disk-verified artifact returns
	// idempotently BEFORE any network I/O (0 HTTP calls on re-install).
	if rec, done, err := in.preInstallGate(ctx, artifact, opts); err != nil || done {
		return rec, err
	}

	// Step 4: verified download with mirror fallback (download.Client
	// verifies size + SHA-256 over the ENTIRE file before promoting).
	// Prebuilt artifacts may carry companion archives (owner-approved
	// Option 1 amendment): each is verified through the identical client
	// BEFORE anything is staged.
	archivePath, err := in.downloadArchive(ctx, artifact, opts.OnProgress)
	if err != nil {
		return store.EngineInstall{}, err
	}
	defer func() { _ = os.Remove(archivePath) }()
	companionPaths, err := in.downloadCompanions(ctx, artifact, opts.OnProgress)
	if err != nil {
		return store.EngineInstall{}, err
	}
	defer func() {
		for _, p := range companionPaths {
			_ = os.Remove(p)
		}
	}()

	return in.installVerifiedArchiveWithCompanions(ctx, artifact, archivePath, companionPaths, opts)
}

// downloadCompanions verifies every companion archive of a prebuilt
// artifact through the 1D client (mirror fallback, full SHA-256 + size
// verification over the ENTIRE file) into the downloads cache and returns
// the local paths in artifact order. An artifact without companions
// yields no paths and performs no I/O. onProgress (may be nil) is
// forwarded into every companion download request.
func (in *Installer) downloadCompanions(ctx context.Context, artifact store.RegistryArtifact, onProgress func(download.ProgressEvent)) ([]string, error) {
	if len(artifact.Companions) == 0 {
		return nil, nil
	}
	paths := make([]string, 0, len(artifact.Companions))
	for i, comp := range artifact.Companions {
		p, err := in.downloadCompanion(ctx, artifact, i, comp, onProgress)
		if err != nil {
			return nil, err
		}
		paths = append(paths, p)
	}
	return paths, nil
}

func (in *Installer) downloadVerifiedAsset(ctx context.Context, urls []string, filename, expectedSHA256 string, expectedSize int64, onProgress func(download.ProgressEvent)) (download.Result, error) {
	destDir := in.Paths.DownloadsCacheDir()
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return download.Result{}, fmt.Errorf("installer: create downloads cache dir: %w", err)
	}
	return in.Downloads.Download(ctx, download.Request{
		URLs:           urls,
		DestPath:       filepath.Join(destDir, filename),
		BookkeepingDir: destDir,
		ExpectedSHA256: expectedSHA256,
		ExpectedSize:   expectedSize,
		RequireSHA256:  true,
		OnProgress:     onProgress,
	})
}

func archiveExt(format string) string {
	if format == FormatRaw {
		return ".bin"
	}
	return "." + format
}

func (in *Installer) downloadCompanion(ctx context.Context, artifact store.RegistryArtifact, index int, comp store.CompanionArchive, onProgress func(download.ProgressEvent)) (string, error) {
	name := fmt.Sprintf("engine-companion-%s-%d.%s", artifact.SHA256, index, comp.ArchiveFormat)
	res, err := in.downloadVerifiedAsset(ctx, comp.URLs, name, comp.SHA256, comp.Size, onProgress)
	if err != nil {
		return "", fmt.Errorf("installer: download companion %d of %s/%s %s: %w", index, artifact.Name, artifact.Variant, artifact.SHA256, err)
	}
	return res.DestPath, nil
}

func (in *Installer) checkPinConflict(ctx context.Context, name, variant, digest string, activate, force bool) error {
	if !activate || force {
		return nil
	}
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return fmt.Errorf("installer: read engineInventory: %w", err)
	}
	if ptr, ok := doc.Pointers[name+"/"+variant]; ok &&
		ptr.PinnedDigest != "" && ptr.PinnedDigest != digest && ptr.ActiveDigest != "" {
		return fmt.Errorf("%w: %s/%s is pinned to %s", ErrPinnedConflict, name, variant, ptr.PinnedDigest)
	}
	return nil
}

func (in *Installer) promoteStagedDir(staged, name, variant, version, digest, linkage string) (string, bool, error) {
	installDir, err := in.Paths.EngineInstallDir(name, variant, version, digest)
	if err != nil {
		_ = os.RemoveAll(staged)
		return "", false, fmt.Errorf("installer: resolve install dir: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(installDir), 0o755); err != nil {
		_ = os.RemoveAll(staged)
		return "", false, fmt.Errorf("installer: create parent of %s: %w", installDir, err)
	}
	if _, statErr := os.Stat(installDir); statErr == nil {
		if linkage == store.LinkageManagedPython {
			_ = os.RemoveAll(staged)
			return "", false, fmt.Errorf("installer: untracked managed runtime at %s", installDir)
		}
		_ = os.RemoveAll(staged)
		return installDir, false, nil
	}
	if err := os.Rename(staged, installDir); err != nil {
		_ = os.RemoveAll(staged)
		return "", false, fmt.Errorf("installer: promote staged install to %s: %w", installDir, err)
	}
	return installDir, true, nil
}

func (in *Installer) reuseInstalledDigest(ctx context.Context, digest string, activate, force bool) (store.EngineInstall, bool, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: read engineInventory: %w", err)
	}
	existing, ok := doc.Installs[digest]
	if !ok {
		return store.EngineInstall{}, false, nil
	}
	if err := in.verifyExisting(ctx, existing); err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: existing install %s failed verification: %w", digest, err)
	}
	if !activate {
		return existing, true, nil
	}
	if err := in.activateDigest(ctx, existing.Name, existing.Variant, digest, InstallOptions{Force: force}); err != nil {
		return store.EngineInstall{}, false, err
	}
	return existing, true, nil
}

func applyInstallRecord(doc *store.EngineInventoryDoc, key, digest string, record store.EngineInstall, activate, force, movePin bool) error {
	if doc.Installs == nil {
		doc.Installs = map[string]store.EngineInstall{}
	}
	doc.Installs[digest] = record
	if doc.Pointers == nil {
		doc.Pointers = map[string]store.EnginePointer{}
	}
	ptr := doc.Pointers[key]
	if ptr.ActiveDigest == "" {
		ptr.ActiveDigest = digest
	} else if activate {
		if ptr.PinnedDigest != "" && ptr.PinnedDigest != digest && !force {
			return fmt.Errorf("%w: %s is pinned to %s", ErrPinnedConflict, key, ptr.PinnedDigest)
		}
		if ptr.ActiveDigest != digest {
			ptr.LastKnownGoodDigest = ptr.ActiveDigest
		}
		ptr.ActiveDigest = digest
	}
	if activate && force && movePin && ptr.PinnedDigest != "" {
		ptr.PinnedDigest = digest
	}
	doc.Pointers[key] = ptr
	return nil
}

func verifyLocalRegularFile(path, wantSHA256, label string) (int64, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		return 0, fmt.Errorf("installer: %s: %w", label, err)
	}
	if !fi.Mode().IsRegular() {
		return 0, fmt.Errorf("installer: %s is not a regular file", label)
	}
	got, err := hashFileSHA256(path)
	if err != nil {
		return 0, fmt.Errorf("installer: hash %s: %w", label, err)
	}
	if got != wantSHA256 {
		return 0, fmt.Errorf("%w: %s: recipe pins %s, file hashes to %s", ErrExecutableDigestMismatch, label, wantSHA256, got)
	}
	return fi.Size(), nil
}

// preInstallGate runs the pin fast-fail and the idempotent-reuse check.
func (in *Installer) preInstallGate(ctx context.Context, artifact store.RegistryArtifact, opts InstallOptions) (store.EngineInstall, bool, error) {
	if err := in.checkPinConflict(ctx, artifact.Name, artifact.Variant, artifact.SHA256, opts.Activate, opts.Force); err != nil {
		return store.EngineInstall{}, false, err
	}
	existing, err := in.idempotentHit(ctx, artifact, opts)
	if err != nil {
		return store.EngineInstall{}, false, err
	}
	if existing != nil {
		return *existing, true, nil
	}
	return store.EngineInstall{}, false, nil
}

// installVerifiedArchive installs one locally available, verified archive
// file through the exact shared promotion path (ARCHITECTURE.md §6 steps
// 4–5 / trust sequence):
//
//  1. fast-fail on a pin blocking activation (the authoritative check
//     re-runs inside the engineInventory transaction),
//  2. return the existing record idempotently when the artifact is already
//     installed and verified on disk,
//  3. extract safely into a sibling staging directory under engines/ (same
//     filesystem for atomic promotion),
//  4. chmod 0755 the executable and verify its SHA-256 against the signed
//     artifact,
//  5. atomically rename the staging directory into
//     engines/<name>/<variant>/<version>/<sha>/,
//  6. commit the immutable install to engineInventory.json BEFORE changing
//     any pointer (ARCHITECTURE.md §6 step 5).
//
// The caller holds the per-family installation flock (acquireInstallLock);
// no network I/O happens here. This is the single install path shared by
// the online Install (after its download) and the offline ImportBundle
// (workstream 2F, zero network I/O).
func (in *Installer) installVerifiedArchive(ctx context.Context, artifact store.RegistryArtifact, archivePath string, opts InstallOptions) (store.EngineInstall, error) {
	return in.installVerifiedArchiveWithCompanions(ctx, artifact, archivePath, nil, opts)
}

// installVerifiedArchiveWithCompanions is the shared promotion path with
// the locally available companion archives of a prebuilt artifact already
// downloaded and verified (companionPaths[i] corresponds to
// artifact.Companions[i]). An artifact that declares companions REQUIRES
// every companion file: the offline ImportBundle path (which carries only
// the main archives) fails loudly instead of silently installing an
// incomplete engine.
func (in *Installer) installVerifiedArchiveWithCompanions(ctx context.Context, artifact store.RegistryArtifact, archivePath string, companionPaths []string, opts InstallOptions) (store.EngineInstall, error) {
	if err := validateArtifact(artifact); err != nil {
		return store.EngineInstall{}, err
	}
	if len(artifact.Companions) != len(companionPaths) {
		return store.EngineInstall{}, fmt.Errorf("installer: artifact %s/%s declares %d companion archive(s) but %d were provided", artifact.Name, artifact.Variant, len(artifact.Companions), len(companionPaths))
	}

	// Pin fast-fail + idempotent reuse (shared with the online Install).
	if rec, done, err := in.preInstallGate(ctx, artifact, opts); err != nil || done {
		return rec, err
	}

	// Bounded safe extraction into a sibling staging directory under
	// engines/ (same filesystem guarantees the atomic rename), then
	// executable verification, then the NixOS compatibility patch for
	// prebuilt-upstream artifacts.
	staged, execSHA, err := in.stageAndVerify(ctx, artifact, archivePath, companionPaths, opts)
	if err != nil {
		return store.EngineInstall{}, err
	}

	installDir, promoted, err := in.promoteStagedDir(staged, artifact.Name, artifact.Variant, VersionString(artifact), artifact.SHA256, artifact.Linkage)
	if err != nil {
		return store.EngineInstall{}, err
	}

	record, err := in.commitInstall(ctx, artifact, installDir, execSHA, opts)
	if err != nil {
		if promoted {
			_ = os.RemoveAll(installDir)
		}
		return store.EngineInstall{}, err
	}
	return record, nil
}

// idempotentHit checks whether the artifact is already installed and
// verified on disk. It returns the existing record (optionally promoted)
// or nil when a fresh installation is required.
func (in *Installer) idempotentHit(ctx context.Context, artifact store.RegistryArtifact, opts InstallOptions) (*store.EngineInstall, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("installer: read engineInventory: %w", err)
	}
	existing, ok := doc.Installs[artifact.SHA256]
	if !ok {
		return nil, nil
	}
	// The install is already recorded: verify the on-disk executable
	// still matches the signed digest before reusing it.
	if err := in.verifyExisting(ctx, existing); err != nil {
		return nil, fmt.Errorf("installer: existing install %s failed verification: %w", artifact.SHA256, err)
	}
	if !opts.Activate {
		return &existing, nil
	}
	// A retained archive still belongs to the original local family.
	// Activating the registry alias would bypass its pin and leave a
	// second pointer that does not match the immutable install record.
	if release.Retained(artifact, existing) {
		artifact.Variant = existing.Variant
	}
	if err := in.activateDigest(ctx, artifact.Name, artifact.Variant, artifact.SHA256, opts); err != nil {
		return nil, err
	}
	return &existing, nil
}

// downloadArchive verifies the artifact archive from artifact.URLs (mirror
// fallback handled by the 1D client) into the downloads cache. onProgress
// (may be nil) is forwarded into the download request.
func (in *Installer) downloadArchive(ctx context.Context, artifact store.RegistryArtifact, onProgress func(download.ProgressEvent)) (string, error) {
	name := fmt.Sprintf("engine-%s%s", artifact.SHA256, archiveExt(artifact.ArchiveFormat))
	res, err := in.downloadVerifiedAsset(ctx, artifact.URLs, name, artifact.SHA256, artifact.Size, onProgress)
	if err != nil {
		return "", fmt.Errorf("installer: download %s/%s %s: %w", artifact.Name, artifact.Variant, artifact.SHA256, err)
	}
	return res.DestPath, nil
}

// stageAndVerify extracts the archive into a fresh staging directory under
// engines/ (same filesystem as the final install dir), verifies the
// executable digest, then extracts every companion archive into the
// executable's directory (so $ORIGIN-relative loading finds the companion
// runtime libraries beside the binary). Prebuilt-upstream artifacts allow
// in-root relative symlinks (owner-approved Option 1 amendment: official
// upstream release archives contain them) and additionally receive the
// NixOS interpreter/DT_RPATH compatibility patch on NixOS hosts (see
// applyNixOSCompat; NO-OP on every other host or linkage). It returns the
// staging directory and the executable digest to RECORD: the post-patch
// digest when the NixOS patch was applied (the on-disk truth), the signed
// artifact digest otherwise. On ANY error the staging directory is removed.
func (in *Installer) stageAndVerify(ctx context.Context, artifact store.RegistryArtifact, archivePath string, companionPaths []string, opts InstallOptions) (string, string, error) {
	limits := in.extractionLimits(artifact)
	enginesDir := in.Paths.EnginesDir()
	if err := os.MkdirAll(enginesDir, 0o755); err != nil {
		return "", "", fmt.Errorf("installer: create engines dir: %w", err)
	}
	staged, err := os.MkdirTemp(enginesDir, ".staging-")
	if err != nil {
		return "", "", fmt.Errorf("installer: create staging dir: %w", err)
	}
	format := artifact.ArchiveFormat
	extractRoot := staged
	var lock []byte
	if artifact.Linkage == store.LinkageManagedPython {
		lock, err = verifiedVLLMLock(artifact, archivePath)
		if err != nil {
			_ = os.RemoveAll(staged)
			return "", "", err
		}
		uvDir, uerr := os.MkdirTemp(staged, ".uv-bootstrap-")
		if uerr != nil {
			_ = os.RemoveAll(staged)
			return "", "", fmt.Errorf("installer: create uv staging dir: %w", uerr)
		}
		defer func() { _ = os.RemoveAll(uvDir) }()
		extractRoot = uvDir
		format, archivePath = artifact.Companions[0].ArchiveFormat, companionPaths[0]
	}
	if err := Extract(ctx, format, archivePath, extractRoot, artifact.ExecutablePath, limits); err != nil {
		_ = os.RemoveAll(staged)
		return "", "", fmt.Errorf("installer: extract %s: %w", artifact.SHA256, err)
	}
	execPath, err := ensureRegularExecutable(extractRoot, artifact.ExecutablePath)
	if err != nil {
		_ = os.RemoveAll(staged)
		return "", "", err
	}
	got, err := hashFileSHA256(execPath)
	if err != nil {
		_ = os.RemoveAll(staged)
		return "", "", fmt.Errorf("installer: hash extracted executable: %w", err)
	}
	if got != artifact.ExecutableSHA256 {
		_ = os.RemoveAll(staged)
		return "", "", fmt.Errorf("%w: %s/%s: expected %s, got %s", ErrExecutableDigestMismatch, artifact.Name, artifact.Variant, artifact.ExecutableSHA256, got)
	}
	if artifact.Linkage == store.LinkageManagedPython {
		digest, _, err := prepareVLLM(ctx, staged, execPath, companionPaths[1:], artifact.Backend, lock, opts.SkipNixOSPatch, in.nowUTC())
		if err != nil {
			_ = os.RemoveAll(staged)
			return "", "", err
		}
		return staged, digest, nil
	}
	// Companion archives (prebuilt-only) are extracted into the
	// executable's directory: upstream splits e.g. the CUDA runtime into a
	// separate cudart-*.tar.gz whose libraries must sit beside the binary
	// for $ORIGIN-relative loading.
	for i, companionPath := range companionPaths {
		if err := in.extractCompanion(ctx, staged, execPath, i, artifact.Companions[i], companionPath, limits); err != nil {
			_ = os.RemoveAll(staged)
			return "", "", err
		}
	}
	// NixOS interpreter/DT_RPATH compatibility patch (applied ONLY for
	// prebuilt-upstream linkage on a stub-ld host; documented NO-OP
	// everywhere else or with opts.SkipNixOSPatch).
	execSHA := artifact.ExecutableSHA256
	compatRec, applied, err := applyNixOSCompat(ctx, staged, execPath, artifact.Linkage, artifact.Backend, opts.SkipNixOSPatch, in.nowUTC())
	if err != nil {
		_ = os.RemoveAll(staged)
		return "", "", err
	}
	if applied {
		if err := writeNixOSCompatRecord(staged, compatRec); err != nil {
			_ = os.RemoveAll(staged)
			return "", "", err
		}
		execSHA = compatRec.PatchedExecutableSHA256
	}
	// An explicit empty list distinguishes a new standalone install from
	// an older package of the same archive with unknown companion inputs.
	if err := writeRegistryCompanions(staged, artifact, execSHA); err != nil {
		_ = os.RemoveAll(staged)
		return "", "", err
	}
	return staged, execSHA, nil
}

// nowUTC returns the installer's clock reading in UTC (the injected Now
// clock when present, else the system clock).
func (in *Installer) nowUTC() time.Time {
	if in.Now != nil {
		return in.Now().UTC()
	}
	return time.Now().UTC()
}

// extractionLimits returns the extraction bounds for one artifact:
// prebuilt-upstream artifacts additionally allow in-root relative
// symlinks (owner-approved Option 1 amendment — official upstream release
// archives legitimately contain them); every other linkage keeps the
// strict regular-files-only rule.
func (in *Installer) extractionLimits(artifact store.RegistryArtifact) ExtractLimits {
	limits := in.Limits
	if artifact.Linkage == store.LinkagePrebuiltUpstream {
		limits.AllowInRootSymlinks = true
		// Seppia v0.8.6 CUDA expands to 2,150,767,492 bytes with bundled
		// cuBLAS. Allow growth without raising the archive or per-file cap.
		if artifact.Name == "seppia" && artifact.Backend == "cuda" &&
			artifact.Size <= DefaultMaxTotalBytes && limits.MaxTotalBytes <= 0 {
			limits.MaxTotalBytes = 3 << 30
		}
	}
	return limits
}

// extractCompanion extracts one verified companion archive into the
// executable's directory inside the staging tree. The archive is first
// extracted into a private temporary directory under staged and its
// top-level entries are then moved into place, so a companion can NEVER
// overwrite an existing file of the main archive (a collision is a hard
// error). On ANY error the staging directory is the caller's to remove.
func (in *Installer) extractCompanion(ctx context.Context, staged, execPath string, index int, comp store.CompanionArchive, companionPath string, limits ExtractLimits) error {
	destDir := filepath.Dir(execPath)
	tmp, err := os.MkdirTemp(staged, ".companion-")
	if err != nil {
		return fmt.Errorf("installer: create companion staging dir: %w", err)
	}
	// Companions are always real archives (never "raw").
	if err := Extract(ctx, comp.ArchiveFormat, companionPath, tmp, "", limits); err != nil {
		return fmt.Errorf("installer: extract companion %d (%s): %w", index, comp.SHA256, err)
	}
	entries, err := os.ReadDir(tmp)
	if err != nil {
		return fmt.Errorf("installer: read companion staging dir: %w", err)
	}
	// Owner-approved Option 1 amendment (2026-12-18): upstream companion
	// archives may wrap their payload in a SINGLE top-level directory
	// (llama.cpp's cudart asset ships one wrapper dir holding
	// libcudart/libcublas/libcublasLt). $ORIGIN-relative loading only
	// resolves files beside the executable, so a lone wrapper directory
	// is flattened here (same rule the build driver applies when it
	// stages the main package tree); a flat multi-entry companion keeps
	// its exact layout.
	base := tmp
	if len(entries) == 1 && entries[0].IsDir() {
		wrapper := filepath.Join(tmp, entries[0].Name())
		inner, rerr := os.ReadDir(wrapper)
		if rerr != nil {
			return fmt.Errorf("installer: read companion %d wrapper dir: %w", index, rerr)
		}
		entries = inner
		base = wrapper
		if limits.AllowInRootSymlinks {
			if verr := verifyExtractedSymlinks(base); verr != nil {
				return fmt.Errorf("installer: companion %d (%s) after flattening: %w", index, comp.SHA256, verr)
			}
		}
	}
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return fmt.Errorf("installer: create companion destination %s: %w", destDir, err)
	}
	for _, entry := range entries {
		dst := filepath.Join(destDir, entry.Name())
		if _, serr := os.Lstat(dst); serr == nil {
			return fmt.Errorf("%w: companion %d entry %q collides with an existing install file", ErrUnsafeEntry, index, entry.Name())
		}
		if err := os.Rename(filepath.Join(base, entry.Name()), dst); err != nil {
			return fmt.Errorf("installer: move companion %d entry %q: %w", index, entry.Name(), err)
		}
	}
	_ = os.RemoveAll(tmp)
	if limits.AllowInRootSymlinks {
		if verr := verifyExtractedSymlinks(staged); verr != nil {
			return fmt.Errorf("installer: companion %d (%s) symlink verification: %w", index, comp.SHA256, verr)
		}
	}
	return nil
}

// commitInstall records the immutable install in engineInventory.json and
// applies the pointer rules: the first install for a family activates
// automatically; later installs only activate with opts.Activate (and are
// blocked by a pin on a different digest unless Force). execSHA is the
// executable digest to RECORD: the signed artifact digest, or the
// post-patch digest when stageAndVerify applied the NixOS compatibility
// patch (the on-disk truth that verification re-checks).
func (in *Installer) commitInstall(ctx context.Context, artifact store.RegistryArtifact, installDir, execSHA string, opts InstallOptions) (store.EngineInstall, error) {
	now := in.nowUTC()
	compat := artifactCompatibility(artifact)
	var runtimeSHA string
	if artifact.Linkage == store.LinkageManagedPython {
		artifact.ExecutablePath = vllmInterpreter(installDir, artifact.Backend)
		digest, err := vllmRuntimeDigest(installDir, artifact.Backend)
		if err != nil {
			return store.EngineInstall{}, err
		}
		runtimeSHA = digest
	}
	record := store.EngineInstall{
		Compatibility: &compat, PythonRuntimeSHA256: runtimeSHA,
		Digest:           artifact.SHA256,
		ExecutableSHA256: execSHA,
		Name:             artifact.Name,
		Variant:          artifact.Variant,
		Version:          VersionString(artifact),
		UpstreamVersion:  artifact.UpstreamVersion,
		Commit:           artifact.Commit,
		RecipeRevision:   artifact.RecipeRevision,
		Adapter:          artifact.Adapter,
		AdapterVersion:   artifact.AdapterVersion,
		Executable:       filepath.Base(artifact.ExecutablePath),
		// ExecutablePath preserves the archive-relative executable path
		// (upstream release archives nest the binary in a subdirectory;
		// flat/raw layouts simply repeat the executable name).
		ExecutablePath: filepath.ToSlash(artifact.ExecutablePath),
		InstallDir:     installDir,
		Origin:         store.OriginRegistry,
		Linkage:        artifact.Linkage,
		Backend:        artifact.Backend,
		InstalledAt:    now.Format(time.RFC3339),
	}
	if artifact.Linkage == store.LinkageManagedPython {
		record.PythonInputSHA256 = []string{artifact.ExecutableSHA256}
		for _, comp := range artifact.Companions {
			record.PythonInputSHA256 = append(record.PythonInputSHA256, comp.SHA256)
		}

	}
	err := in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		return applyInstallRecord(doc, artifact.Name+"/"+artifact.Variant, artifact.SHA256, record, opts.Activate, opts.Force, opts.MovePin)
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: commit engineInventory: %w", err)
	}
	return record, nil
}

// activateDigest applies the pointer promotion rules for an already
// installed digest (used by the idempotent re-install path and by
// Promote). It never touches install records.
func (in *Installer) activateDigest(ctx context.Context, name, variant, digest string, opts InstallOptions) error {
	err := in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		key := name + "/" + variant
		ptr := doc.Pointers[key]
		if ptr.ActiveDigest == "" {
			ptr.ActiveDigest = digest
		} else if ptr.ActiveDigest != digest {
			if ptr.PinnedDigest != "" && ptr.PinnedDigest != digest && !opts.Force {
				return fmt.Errorf("%w: %s is pinned to %s", ErrPinnedConflict, key, ptr.PinnedDigest)
			}
			ptr.LastKnownGoodDigest = ptr.ActiveDigest
			ptr.ActiveDigest = digest
		}
		if opts.Force && opts.MovePin && ptr.PinnedDigest != "" {
			ptr.PinnedDigest = digest
		}
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		doc.Pointers[key] = ptr
		return nil
	})
	if err != nil {
		return fmt.Errorf("installer: activate %s: %w", digest, err)
	}
	return nil
}

// checkNotRevoked refuses when any digest is revoked (ARCHITECTURE.md
// §6 step 3; registry-schema.md §8 step 7), reading engineList.json once.
func (in *Installer) checkNotRevoked(ctx context.Context, digests ...string) error {
	hasAny := false
	for _, d := range digests {
		if d != "" {
			hasAny = true
			break
		}
	}
	if !hasAny {
		return nil
	}
	revokedSet, err := in.Index.RevokedDigests(ctx)
	if err != nil {
		return fmt.Errorf("installer: revocation check: %w", err)
	}
	for _, d := range digests {
		if d != "" && revokedSet[d] {
			return fmt.Errorf("%w: %s", ErrArtifactRevoked, d)
		}
	}
	return nil
}

// Managed Python requires a dedicated adapter that verifies and supervises
// the private runtime. Only the pinned direct vLLM recipe qualifies.
var errNoPythonAdapter = errors.New("installer: no managed Python adapter is available for this recipe")

// RuntimeFiles returns the paths checked by the installer, without reading
// their contents. Resolve them again before reusing file identities. A moved
// parent directory can change containment without changing a single child.
func RuntimeFiles(install store.EngineInstall) ([]string, error) {
	if install.Linkage == store.LinkageManagedPython {
		return vllmRuntimeFiles(install.InstallDir, install.Backend)
	}
	path, err := installedExecutablePath(install)
	if err != nil {
		return nil, err
	}
	return []string{path}, nil
}

func installedExecutablePath(install store.EngineInstall) (string, error) {
	rel, err := install.RelativeExecutablePath()
	if err != nil {
		return "", err
	}
	path, err := withinRoot(install.InstallDir, filepath.Join(install.InstallDir, rel))
	if err != nil {
		return "", fmt.Errorf("%w: executable path of %s: %w", ErrNotInstalled, install.Digest, err)
	}
	return path, nil
}

// verifyInstalledExecutable verifies that the on-disk executable of an
// installed engine exists and hashes to the recorded executable_sha256.
// The executable path is resolved through the install record's
// RelativeExecutablePath and verified to stay within the install
// directory (the stored record is never trusted blindly).
func verifyInstalledExecutable(install store.EngineInstall) error {
	if install.Linkage == store.LinkageManagedPython {
		if install.Name != "vllm" || install.Adapter != "vllm" || install.ExecutablePath != vllmInterpreter(install.InstallDir, install.Backend) {
			return errNoPythonAdapter
		}
		got, err := vllmRuntimeDigest(install.InstallDir, install.Backend)
		if err != nil {
			return err
		}
		if got != install.PythonRuntimeSHA256 {
			return fmt.Errorf("%w: vllm runtime", ErrExecutableDigestMismatch)
		}
	}
	execPath, err := installedExecutablePath(install)
	if err != nil {
		return err
	}
	fi, err := os.Stat(execPath)
	if err != nil {
		return fmt.Errorf("%w: executable %s: %w", ErrNotInstalled, execPath, err)
	}
	if fi.IsDir() {
		return fmt.Errorf("installer: executable path %s is a directory", execPath)
	}
	got, err := hashFileSHA256(execPath)
	if err != nil {
		return fmt.Errorf("installer: hash %s: %w", execPath, err)
	}
	if got != install.ExecutableSHA256 {
		return fmt.Errorf("%w: %s: recorded %s, on-disk %s", ErrExecutableDigestMismatch, execPath, install.ExecutableSHA256, got)
	}
	return nil
}

// isLoopbackHTTPURL reports whether raw is plaintext HTTP to a loopback
// host (127.0.0.1, ::1, localhost): the documented test/offline exception
// in the companion URL check. The download client remains the authoritative
// scheme gate at transfer time.
func isLoopbackHTTPURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "http" {
		return false
	}
	host := u.Hostname()
	return host == "127.0.0.1" || host == "::1" || host == "localhost" || strings.HasSuffix(host, ".localhost")
}

// validateArtifact rejects artifacts with missing identity or verification
// fields before anything is fetched.
func validateArtifact(artifact store.RegistryArtifact) error {
	if err := artifact.ValidateManagedPython(); err != nil {
		return err
	}
	return validateArtifactFields(artifact)
}

func validateArtifactFields(artifact store.RegistryArtifact) error {
	if artifact.Name == "" || artifact.Variant == "" {
		return errors.New("installer: artifact is missing name or variant")
	}
	if !isHex64(artifact.SHA256) {
		return errors.New("installer: artifact sha256 must be 64-char lowercase hex")
	}
	// executable_sha256: REQUIRED by the signed registry schema, but
	// OPTIONAL in the direct prebuilt-recipe contract (recipe-schema.md
	// §5.5). Empty here means "not pinned": stageAndVerify (registry path)
	// then fails loudly on the empty expectation, and the recipe path
	// verifies the computed digest instead.
	if artifact.ExecutableSHA256 != "" && !isHex64(artifact.ExecutableSHA256) {
		return errors.New("installer: artifact executable_sha256 must be 64-char lowercase hex when present")
	}
	if artifact.ExecutablePath == "" {
		return errors.New("installer: artifact executable_path is empty")
	}
	if len(artifact.URLs) == 0 {
		return errors.New("installer: artifact has no URLs")
	}
	if artifact.Size <= 0 {
		return errors.New("installer: artifact size must be >= 1")
	}
	switch artifact.ArchiveFormat {
	case FormatTar, FormatTarZst, FormatTarGz, FormatZip, FormatRaw, "python-lock":
	default:
		return fmt.Errorf("installer: unsupported archive format %q", artifact.ArchiveFormat)
	}
	if artifact.ArchiveFormat == FormatRaw && artifact.ExecutablePath != artifact.Executable {
		return errors.New("installer: raw artifact executable_path must equal executable")
	}
	// Companions (prebuilt-only, owner-approved Option 1 amendment): every
	// companion must carry a verified digest, a positive size, real
	// https mirror URLs and a real archive format. The signed index
	// already enforces the full registry contract; this is the install-
	// path defense in depth.
	for i, comp := range artifact.Companions {
		if artifact.Mode != store.ModePrebuilt {
			return fmt.Errorf("installer: artifact %s/%s: companions are only valid for mode \"prebuilt\"", artifact.Name, artifact.Variant)
		}
		if len(comp.URLs) == 0 {
			return fmt.Errorf("installer: artifact %s/%s companion %d has no URLs", artifact.Name, artifact.Variant, i)
		}
		for _, u := range comp.URLs {
			// HTTPS is the registry contract; loopback HTTP is the
			// documented test/offline exception (the download client
			// still enforces AllowInsecureLoopback at transfer time, so
			// production transfers never downgrade).
			if !strings.HasPrefix(u, "https://") && !isLoopbackHTTPURL(u) {
				return fmt.Errorf("installer: artifact %s/%s companion %d: non-https URL %q", artifact.Name, artifact.Variant, i, u)
			}
		}
		if !isHex64(comp.SHA256) {
			return fmt.Errorf("installer: artifact %s/%s companion %d: sha256 must be 64-char lowercase hex", artifact.Name, artifact.Variant, i)
		}
		if comp.Size < 1 {
			return fmt.Errorf("installer: artifact %s/%s companion %d: size must be >= 1", artifact.Name, artifact.Variant, i)
		}
		switch comp.ArchiveFormat {
		case FormatTar, FormatTarZst, FormatTarGz, FormatZip:
		default:
			return fmt.Errorf("installer: artifact %s/%s companion %d: unsupported archive format %q (a companion is never raw)", artifact.Name, artifact.Variant, i, comp.ArchiveFormat)
		}
	}
	return nil
}

// Keep the exact requirements of an installed artifact even after the
// registry no longer lists that digest.
func artifactCompatibility(a store.RegistryArtifact) store.CompatibilitySummary {
	return store.CompatibilitySummary{
		OS:          a.OS,
		Arch:        a.Arch,
		Backend:     a.Backend,
		Linkage:     a.Linkage,
		CPUFeatures: a.CPUFeatures,
		Formats:     a.Formats,
		GlibcMin:    a.GlibcMin,
		CUDA:        a.CUDA,
		Vulkan:      a.Vulkan,
		SYCL:        a.SYCL,
		ROCM:        a.ROCM,
	}
}
