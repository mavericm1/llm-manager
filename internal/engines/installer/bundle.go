// Offline signed engine bundles (workstream 2F; ARCHITECTURE.md §6:
// "Offline bundles carry the signed snapshot, signatures, exact archives
// and provenance. Import uses the same expiry, rollback, revocation and
// integrity checks as online installation").
//
// A bundle is a deterministic .tar.zst archive containing exactly:
//
//	bundle.json               the bundle manifest ("schema": 1)
//	snapshot.json             the EXACT raw signed channel snapshot bytes
//	snapshot.json.minisig     the detached Minisign signature over them
//	archives/<sha256>.<ext>   the exact verified engine archive files
//
// Export verifies the snapshot + detached signature with the identical
// index trust rules (signature, schema, expiry, monotonicity/equivocation,
// revocations — registry-schema.md §8) BEFORE writing anything, and
// verifies every included archive's exact size and SHA-256 against the
// signed snapshot. Import requires ZERO network I/O: it re-verifies the
// bundled snapshot through index.Client.VerifyAndCommit (the same trust
// path as online updates) and installs each selected archive through the
// exact same safe-extract + executable-digest + atomic-promote +
// inventory-commit path as the online Install.
package installer

import (
	"archive/tar"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/klauspost/compress/zstd"

	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Bundle document constants (frozen bundle layout, schema 1).
const (
	// BundleSchemaVersion is the literal "schema" value of bundle.json.
	BundleSchemaVersion = 1
	// BundleManifestFile is the manifest entry name inside a bundle.
	BundleManifestFile = "bundle.json"
	// BundleSnapshotFile is the snapshot entry name inside a bundle.
	BundleSnapshotFile = "snapshot.json"
	// BundleSignatureFile is the detached signature entry name.
	BundleSignatureFile = "snapshot.json.minisig"
	// BundleArchivesDir is the directory holding the engine archives.
	BundleArchivesDir = "archives"
)

var (
	// ErrBundleInvalid marks a bundle whose manifest or layout violates
	// the bundle contract: bad schema version, unknown fields, unsafe or
	// duplicate archive paths, malformed entries.
	ErrBundleInvalid = errors.New("installer: invalid engine bundle")
	// ErrArchiveDigestMismatch marks a bundled archive whose on-disk size
	// or SHA-256 does not match the signed snapshot's artifact record
	// (tampered or corrupt bundle contents).
	ErrArchiveDigestMismatch = errors.New("installer: bundle archive digest mismatch")
)

// BundleCompanion is one companion archive entry carried alongside a
// prebuilt-upstream engine archive (e.g. llama.cpp's cudart-*.tar.gz).
type BundleCompanion struct {
	// Digest is the companion archive SHA-256 (signed snapshot value).
	Digest string `json:"digest"`
	// Filename is the safe relative bundle path "archives/<digest>.<ext>".
	Filename string `json:"filename"`
	// Size is the exact companion archive size in bytes (signed snapshot value).
	Size int64 `json:"size"`
}

// BundleArchive is one engine archive entry of a bundle manifest.
type BundleArchive struct {
	// Digest is the artifact archive SHA-256 (the install digest).
	Digest string `json:"digest"`
	// Filename is the safe relative bundle path
	// "archives/<digest>.<ext>".
	Filename string `json:"filename"`
	// Size is the exact archive size in bytes (signed snapshot value).
	Size int64 `json:"size"`
	// Name is the engine family (signed snapshot value).
	Name string `json:"name"`
	// Variant is the variant slug (signed snapshot value).
	Variant string `json:"variant"`
	// Companions lists any companion archives required by a prebuilt-upstream
	// artifact (empty/omitted for artifacts without companions).
	Companions []BundleCompanion `json:"companions,omitempty"`
}

// BundleManifest is the bundle.json document of an offline bundle.
type BundleManifest struct {
	Schema        int             `json:"schema"`
	Channel       string          `json:"channel"`
	ExportedAt    string          `json:"exported_at"` // RFC 3339 UTC
	SnapshotFile  string          `json:"snapshot_file"`
	SignatureFile string          `json:"signature_file"`
	Archives      []BundleArchive `json:"archives"`
}

// ExportOptions controls one ExportBundle call.
type ExportOptions struct {
	// Channel is the registry channel to export from (default "stable").
	Channel string
	// OutputPath is the bundle file to write (required).
	OutputPath string
	// SnapshotPath / SignaturePath optionally pin the snapshot and its
	// detached signature. When omitted they default to the verified
	// cached snapshot under <IndexesCacheDir>/<channel>/ (written by the
	// index client on every accepted refresh).
	SnapshotPath  string
	SignaturePath string
	// ArchivePaths are optional local verified archive files. For each
	// selected artifact the first file whose SHA-256 matches is used;
	// when no local file matches, the archive is fetched through the
	// configured download.Client (verified size + SHA-256). With no
	// download client configured the export fails with an actionable
	// error instead of shipping unverified bytes.
	ArchivePaths []string
	// EngineFilter / VariantFilter / DigestFilter restrict the exported
	// artifacts (exact matches on name, variant and archive sha256).
	EngineFilter  string
	VariantFilter string
	DigestFilter  string
}

// ExportResult reports a successful bundle export.
type ExportResult struct {
	// OutputPath is the bundle file that was written.
	OutputPath string
	// Channel is the exported channel.
	Channel string
	// Snapshot is the verified snapshot number.
	Snapshot int
	// Digests are the sorted archive digests included in the bundle.
	Digests []string
	// Size is the bundle file size in bytes.
	Size int64
}

// ImportBundleOptions controls one ImportBundle call.
type ImportBundleOptions struct {
	// Activate promotes each installed engine to its family's active
	// pointer (the first install for a family activates automatically;
	// later installs stage alongside the active engine unless Activate).
	Activate bool
	// Force overrides a pin on a different digest during activation.
	Force bool
	// EngineFilter / VariantFilter / DigestFilter restrict WHICH bundled
	// archives are installed. Every bundled entry is validated first,
	// regardless of the filters.
	EngineFilter  string
	VariantFilter string
	DigestFilter  string
}

// ImportBundleResult reports a successful bundle import.
type ImportBundleResult struct {
	// Channel is the bundle's verified channel.
	Channel string
	// Snapshot is the verified snapshot number.
	Snapshot int
	// SHA256 is the digest of the exact raw snapshot bytes.
	SHA256 string
	// Installed are the installed engine records (sorted by name,
	// variant, digest).
	Installed []store.EngineInstall
}

// ---------------------------------------------------------------------------
// Export.
// ---------------------------------------------------------------------------

// ExportBundle writes a signed offline bundle for the selected channel
// artifacts. It refuses to export an unsigned, tampered or expired
// snapshot: the snapshot bytes and their detached Minisign signature are
// verified with the identical index trust rules as online updates
// (index.VerifySnapshot: signature, strict schema, channel, expiry,
// monotonicity/equivocation, revocation union) BEFORE anything is written.
// Revoked digests are filtered out, every included archive's exact size
// and SHA-256 is verified against the signed snapshot, and the bundle is
// written atomically (sibling temp file → fsync → rename → directory
// fsync) with a deterministic, sorted .tar.zst layout.
func (in *Installer) ExportBundle(ctx context.Context, opts ExportOptions) (ExportResult, error) {
	channel := opts.Channel
	if channel == "" {
		channel = store.ChannelStable
	}
	if strings.TrimSpace(opts.OutputPath) == "" {
		return ExportResult{}, errors.New("installer: export requires an output path")
	}
	if in.Index == nil || len(in.Index.TrustedKeys) == 0 {
		return ExportResult{}, errors.New("installer: export requires trusted public keys to verify the snapshot before exporting")
	}

	// Resolve the snapshot + signature inputs (defaults: the verified
	// cached snapshot for the channel).
	snapPath, sigPath, err := in.resolveBundleSnapshotPaths(channel, opts)
	if err != nil {
		return ExportResult{}, err
	}
	rawSnap, err := readBoundedFile(snapPath, index.MaxSnapshotBytes)
	if err != nil {
		return ExportResult{}, err
	}
	rawSig, err := readBoundedFile(sigPath, index.MaxSignatureBytes)
	if err != nil {
		return ExportResult{}, err
	}

	// Verify with the identical trust rules (NO commit: export never
	// mutates registry state).
	prior, err := in.channelPrior(ctx, channel)
	if err != nil {
		return ExportResult{}, err
	}
	now := time.Now().UTC()
	verified, err := index.VerifySnapshot(in.Index.TrustedKeys, rawSnap, rawSig, index.VerifyOptions{
		Channel: channel,
		Prior:   prior,
		Now:     now,
	})
	if err != nil {
		return ExportResult{}, fmt.Errorf("installer: refuse to export an unverified snapshot: %w", err)
	}

	// Select the artifacts to export (revoked digests are already
	// filtered out of verified.ActiveArtifacts by the trust sequence).
	var selected []store.RegistryArtifact
	for _, a := range verified.ActiveArtifacts {
		if opts.EngineFilter != "" && a.Name != opts.EngineFilter {
			continue
		}
		if opts.VariantFilter != "" && a.Variant != opts.VariantFilter {
			continue
		}
		if opts.DigestFilter != "" && a.SHA256 != opts.DigestFilter {
			continue
		}
		if a.Linkage == store.LinkageManagedPython {
			if opts.EngineFilter != "" || opts.VariantFilter != "" || opts.DigestFilter != "" {
				return ExportResult{}, fmt.Errorf("installer: offline bundles cannot include managed Python wheels")
			}
			continue
		}
		selected = append(selected, a)
	}
	sort.Slice(selected, func(i, j int) bool {
		a, b := selected[i], selected[j]
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		if a.Variant != b.Variant {
			return a.Variant < b.Variant
		}
		return a.SHA256 < b.SHA256
	})
	if len(selected) == 0 {
		return ExportResult{}, fmt.Errorf("installer: no verified snapshot artifact matches the export filters (channel %q, snapshot %d)", channel, verified.Snapshot)
	}

	// Collect the exact archive bytes and verify size + SHA-256 against
	// the signed snapshot before bundling.
	files := []bundleFile{
		{name: BundleManifestFile}, // filled after the manifest is built
		{name: BundleSnapshotFile, data: rawSnap},
		{name: BundleSignatureFile, data: rawSig},
	}
	manifest := BundleManifest{
		Schema:        BundleSchemaVersion,
		Channel:       channel,
		ExportedAt:    now.Format(time.RFC3339),
		SnapshotFile:  BundleSnapshotFile,
		SignatureFile: BundleSignatureFile,
		Archives:      []BundleArchive{},
	}
	digests := make([]string, 0, len(selected))
	seenBundlePath := map[string]bool{}
	for _, a := range selected {
		archivePath, err := in.locateExportArchive(ctx, a, opts.ArchivePaths)
		if err != nil {
			return ExportResult{}, err
		}
		if err := verifyBundleArchiveFile(archivePath, a); err != nil {
			return ExportResult{}, err
		}
		filename := bundleArchiveFilename(a)
		entry := BundleArchive{
			Digest:   a.SHA256,
			Filename: filename,
			Size:     a.Size,
			Name:     a.Name,
			Variant:  a.Variant,
		}
		if !seenBundlePath[filename] {
			seenBundlePath[filename] = true
			files = append(files, bundleFile{name: filename, srcPath: archivePath, size: a.Size})
		}
		for i, comp := range a.Companions {
			compPath, cerr := in.locateExportCompanion(ctx, a, i, comp, opts.ArchivePaths)
			if cerr != nil {
				return ExportResult{}, cerr
			}
			if cerr := verifyBundleCompanionFile(compPath, comp); cerr != nil {
				return ExportResult{}, cerr
			}
			compFile := bundleCompanionFilename(comp)
			entry.Companions = append(entry.Companions, BundleCompanion{
				Digest:   comp.SHA256,
				Filename: compFile,
				Size:     comp.Size,
			})
			if !seenBundlePath[compFile] {
				seenBundlePath[compFile] = true
				files = append(files, bundleFile{name: compFile, srcPath: compPath, size: comp.Size})
			}
		}
		manifest.Archives = append(manifest.Archives, entry)
		digests = append(digests, a.SHA256)
	}

	manifestRaw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return ExportResult{}, fmt.Errorf("installer: encode bundle manifest: %w", err)
	}
	manifestRaw = append(manifestRaw, '\n')
	for i := range files {
		if files[i].name == BundleManifestFile {
			files[i].data = manifestRaw
		}
	}

	if err := writeBundleFile(opts.OutputPath, files); err != nil {
		return ExportResult{}, err
	}
	fi, err := os.Stat(opts.OutputPath)
	if err != nil {
		return ExportResult{}, fmt.Errorf("installer: stat exported bundle: %w", err)
	}
	return ExportResult{
		OutputPath: opts.OutputPath,
		Channel:    channel,
		Snapshot:   verified.Snapshot,
		Digests:    digests,
		Size:       fi.Size(),
	}, nil
}

// resolveBundleSnapshotPaths resolves the snapshot and signature input
// paths for an export: explicit options win, the rest defaults to the
// verified cached snapshot under <IndexesCacheDir>/<channel>/.
func (in *Installer) resolveBundleSnapshotPaths(channel string, opts ExportOptions) (string, string, error) {
	snapPath, sigPath := opts.SnapshotPath, opts.SignaturePath
	if snapPath == "" || sigPath == "" {
		dir := filepath.Join(in.Paths.IndexesCacheDir(), channel)
		if snapPath == "" {
			snapPath = filepath.Join(dir, BundleSnapshotFile)
		}
		if sigPath == "" {
			sigPath = filepath.Join(dir, BundleSignatureFile)
		}
	}
	if _, err := os.Stat(snapPath); err != nil {
		return "", "", fmt.Errorf("installer: snapshot %s: %w (no verified snapshot cached for channel %q? run 'llmmgr engine update' first or pass an explicit snapshot path)", snapPath, err, channel)
	}
	if _, err := os.Stat(sigPath); err != nil {
		return "", "", fmt.Errorf("installer: signature %s: %w (pass an explicit --sig path or refresh the channel index first)", sigPath, err)
	}
	return snapPath, sigPath, nil
}

// locateExportArchive finds the exact archive file for one artifact: the
// first entry of archivePaths whose SHA-256 matches, else (when a download
// client is configured) a verified registry download. Without either it
// fails with an actionable error — an export never ships unverified bytes.
func (in *Installer) locateExportArchive(ctx context.Context, artifact store.RegistryArtifact, archivePaths []string) (string, error) {
	for _, p := range archivePaths {
		fi, err := os.Stat(p)
		if err != nil || fi.IsDir() {
			continue
		}
		got, err := hashFileSHA256(p)
		if err != nil {
			return "", fmt.Errorf("installer: hash candidate archive %s: %w", p, err)
		}
		if got == artifact.SHA256 {
			return p, nil
		}
	}
	if in.Downloads == nil {
		return "", fmt.Errorf("installer: no local archive matches %s/%s (%s...): pass an explicit archive path or configure a registry so the archive can be fetched and verified",
			artifact.Name, artifact.Variant, shortDigestForExport(artifact.SHA256))
	}
	// The export bundle path has no progress sink: nil is the clean
	// no-op (InstallOptions.OnProgress semantics).
	return in.downloadArchive(ctx, artifact, nil)
}

// verifyBundleArchiveFile verifies that the file at path has the exact
// size and SHA-256 the signed snapshot records for the artifact.
func verifyBundleArchiveFile(path string, artifact store.RegistryArtifact) error {
	fi, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("installer: stat archive %s: %w", path, err)
	}
	if fi.Size() != artifact.Size {
		return fmt.Errorf("%w: %s: signed snapshot records %d bytes, file is %d bytes", ErrArchiveDigestMismatch, path, artifact.Size, fi.Size())
	}
	got, err := hashFileSHA256(path)
	if err != nil {
		return fmt.Errorf("installer: hash archive %s: %w", path, err)
	}
	if got != artifact.SHA256 {
		return fmt.Errorf("%w: %s: signed snapshot records %s, file hashes to %s", ErrArchiveDigestMismatch, path, artifact.SHA256, got)
	}
	return nil
}

// locateExportCompanion finds or fetches one companion archive matching comp.
func (in *Installer) locateExportCompanion(ctx context.Context, artifact store.RegistryArtifact, index int, comp store.CompanionArchive, archivePaths []string) (string, error) {
	for _, p := range archivePaths {
		fi, err := os.Stat(p)
		if err != nil || fi.IsDir() {
			continue
		}
		got, err := hashFileSHA256(p)
		if err != nil {
			return "", fmt.Errorf("installer: hash candidate companion %s: %w", p, err)
		}
		if got == comp.SHA256 {
			return p, nil
		}
	}
	if in.Downloads == nil {
		return "", fmt.Errorf("installer: no local companion archive matches %s/%s companion %d (%s...): pass its path via --archive or configure a download client",
			artifact.Name, artifact.Variant, index, shortDigestForExport(comp.SHA256))
	}
	return in.downloadCompanion(ctx, artifact, index, comp, nil)
}

// verifyBundleCompanionFile verifies size and SHA-256 of one companion file.
func verifyBundleCompanionFile(path string, comp store.CompanionArchive) error {
	fi, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("installer: stat companion %s: %w", path, err)
	}
	if fi.Size() != comp.Size {
		return fmt.Errorf("%w: %s: signed snapshot records %d bytes, companion file is %d bytes", ErrArchiveDigestMismatch, path, comp.Size, fi.Size())
	}
	got, err := hashFileSHA256(path)
	if err != nil {
		return fmt.Errorf("installer: hash companion %s: %w", path, err)
	}
	if got != comp.SHA256 {
		return fmt.Errorf("%w: %s: signed snapshot records %s, companion hashes to %s", ErrArchiveDigestMismatch, path, comp.SHA256, got)
	}
	return nil
}

// bundleCompanionFilename is the deterministic bundle entry name of one
// companion archive: "archives/<sha256>.<ext>".
func bundleCompanionFilename(comp store.CompanionArchive) string {
	return BundleArchivesDir + "/" + comp.SHA256 + "." + comp.ArchiveFormat
}

// bundleArchiveFilename is the deterministic bundle entry name of one
// artifact archive: "archives/<sha256>.<ext>".
func bundleArchiveFilename(artifact store.RegistryArtifact) string {
	ext := ".bin"
	if artifact.ArchiveFormat != FormatRaw {
		ext = "." + artifact.ArchiveFormat
	}
	return BundleArchivesDir + "/" + artifact.SHA256 + ext
}

// shortDigestForExport renders the first 12 hex characters of a digest for
// actionable error messages.
func shortDigestForExport(digest string) string {
	if len(digest) > 12 {
		return digest[:12]
	}
	return digest
}

// channelPrior returns the persisted ChannelState for channel (the
// registry-schema.md §9 history fields) or nil when the channel has no
// history yet. It mirrors index.Client.channelState without exposing it.
func (in *Installer) channelPrior(ctx context.Context, channel string) (*store.ChannelState, error) {
	doc, err := in.Stores.EngineList().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("installer: read engineList: %w", err)
	}
	ch, ok := doc.Channels[channel]
	if !ok {
		return nil, nil
	}
	if ch.LastSnapshot == 0 && ch.LastSHA256 == "" && len(ch.KnownRevokedSHA256) == 0 &&
		ch.PublishedAt == "" && ch.Expires == "" && ch.SnapshotVerifiedAt == "" && len(ch.Artifacts) == 0 {
		return nil, nil // empty placeholder: no history yet
	}
	return &ch, nil
}

// ---------------------------------------------------------------------------
// Import.
// ---------------------------------------------------------------------------

// ImportBundle installs the engines of a signed offline bundle with ZERO
// network I/O (it works even when the Installer's download client is nil).
//
// The sequence enforces the identical trust rules as online installation
// (ARCHITECTURE.md §6):
//
//  1. the bundle .tar.zst is safely extracted into a temp staging
//     directory with the bounded safe extractor (traversal, absolute
//     paths, symlinks, hardlinks, devices and decompression bombs are
//     rejected; the staging directory is removed on every exit path),
//  2. bundle.json is strictly parsed (literal "schema": 1, valid channel,
//     safe relative paths, no duplicate digests),
//  3. the exact raw snapshot + signature bytes are verified through the
//     index client — the same Minisign signature, schema, expiry,
//     monotonic rollback, equivocation and revocation-union checks as
//     online updates,
//  4. EVERY bundled archive entry is validated BEFORE anything is
//     installed: it must be listed (and not revoked) in the verified
//     snapshot, and its exact size and SHA-256 must match the signed
//     snapshot,
//  5. each selected archive is installed through the exact same
//     safe-extract + executable-digest + atomic-promote +
//     engineInventory-commit path as the online Install.
//
// The verified channel state is committed to engineList.json only after
// every install succeeded, so any rejection leaves engineList.json and
// engineInventory.json untouched.
func (in *Installer) ImportBundle(ctx context.Context, bundlePath string, opts ImportBundleOptions) (ImportBundleResult, error) {
	if strings.TrimSpace(bundlePath) == "" {
		return ImportBundleResult{}, errors.New("installer: import requires a bundle path")
	}
	if in.Index == nil {
		return ImportBundleResult{}, errors.New("installer: import requires an index client to verify the bundled snapshot")
	}

	// Step 1: bounded safe extraction into a fresh staging directory.
	staging, err := os.MkdirTemp("", "llmmgr-bundle-")
	if err != nil {
		return ImportBundleResult{}, fmt.Errorf("installer: create bundle staging dir: %w", err)
	}
	defer func() { _ = os.RemoveAll(staging) }()
	if err := Extract(ctx, FormatTarZst, bundlePath, staging, "", in.Limits); err != nil {
		return ImportBundleResult{}, fmt.Errorf("installer: extract bundle %s: %w", bundlePath, err)
	}

	// Step 2: strict bundle.json parse.
	manifestRaw, err := readBoundedFile(filepath.Join(staging, BundleManifestFile), index.MaxSnapshotBytes)
	if err != nil {
		return ImportBundleResult{}, err
	}
	manifest, err := parseBundleManifest(manifestRaw)
	if err != nil {
		return ImportBundleResult{}, err
	}

	// Step 3: verify the exact raw snapshot + signature bytes with the
	// identical online trust rules (pure verification first — the
	// engineList.json commit only runs after every install succeeded, so
	// a rejection never touches persisted state).
	rawSnap, err := readBoundedFile(filepath.Join(staging, manifest.SnapshotFile), index.MaxSnapshotBytes)
	if err != nil {
		return ImportBundleResult{}, err
	}
	rawSig, err := readBoundedFile(filepath.Join(staging, manifest.SignatureFile), index.MaxSignatureBytes)
	if err != nil {
		return ImportBundleResult{}, err
	}
	prior, err := in.channelPrior(ctx, manifest.Channel)
	if err != nil {
		return ImportBundleResult{}, err
	}
	now := time.Now().UTC()
	verified, err := index.VerifySnapshot(in.Index.TrustedKeys, rawSnap, rawSig, index.VerifyOptions{
		Channel: manifest.Channel,
		Prior:   prior,
		Now:     now,
	})
	if err != nil {
		return ImportBundleResult{}, fmt.Errorf("installer: bundled snapshot rejected: %w", err)
	}

	// Step 4: validate EVERY bundled archive entry before installing any.
	active := make(map[string]store.RegistryArtifact, len(verified.ActiveArtifacts))
	for _, a := range verified.ActiveArtifacts {
		active[a.SHA256] = a
	}
	revoked := make(map[string]store.RegistryArtifact, len(verified.RevokedArtifacts))
	for _, a := range verified.RevokedArtifacts {
		revoked[a.SHA256] = a
	}
	type bundleEntry struct {
		archive        BundleArchive
		artifact       store.RegistryArtifact
		companionPaths []string
	}
	var entries []bundleEntry
	seen := map[string]bool{}
	for _, arch := range manifest.Archives {
		if !isHex64(arch.Digest) {
			return ImportBundleResult{}, fmt.Errorf("%w: archive entry digest %q is not a 64-character lowercase hex SHA-256", ErrBundleInvalid, arch.Digest)
		}
		if seen[arch.Digest] {
			return ImportBundleResult{}, fmt.Errorf("%w: duplicate archive digest %q in bundle manifest", ErrBundleInvalid, arch.Digest)
		}
		seen[arch.Digest] = true
		if err := validateBundleArchiveFilename(arch); err != nil {
			return ImportBundleResult{}, err
		}
		archivePath := filepath.Join(staging, filepath.FromSlash(arch.Filename))
		// Listed in the verified snapshot and NOT revoked (the snapshot's
		// own revoked_sha256 plus persisted known revocations).
		if ra, ok := revoked[arch.Digest]; ok {
			return ImportBundleResult{}, fmt.Errorf("%w: %s/%s archive %s (or its executable %s) is revoked", ErrArtifactRevoked, ra.Name, ra.Variant, ra.SHA256, ra.ExecutableSHA256)
		}
		artifact, ok := active[arch.Digest]
		if !ok {
			return ImportBundleResult{}, fmt.Errorf("%w: archive %s (%s/%s) is not listed in the verified %s snapshot %d", ErrBundleInvalid, arch.Digest, arch.Name, arch.Variant, manifest.Channel, verified.Snapshot)
		}
		if artifact.Linkage == store.LinkageManagedPython {
			return ImportBundleResult{}, fmt.Errorf("%w: missing managed Python wheel payload", ErrBundleInvalid)
		}
		if err := in.checkNotRevoked(ctx, artifact.SHA256, artifact.ExecutableSHA256); err != nil {
			return ImportBundleResult{}, err
		}
		// Exact size + SHA-256 against the signed snapshot, BEFORE any
		// extraction or installation.
		if err := verifyBundleArchiveFile(archivePath, artifact); err != nil {
			return ImportBundleResult{}, err
		}
		var compPaths []string
		if len(artifact.Companions) > 0 || len(arch.Companions) > 0 {
			if len(arch.Companions) != len(artifact.Companions) {
				return ImportBundleResult{}, fmt.Errorf("%w: %s/%s declares %d companion(s) in snapshot but bundle lists %d", ErrBundleInvalid, artifact.Name, artifact.Variant, len(artifact.Companions), len(arch.Companions))
			}
			compPaths = make([]string, len(arch.Companions))
			for ci, bc := range arch.Companions {
				sc := artifact.Companions[ci]
				if bc.Digest != sc.SHA256 {
					return ImportBundleResult{}, fmt.Errorf("%w: %s/%s companion %d digest %q does not match signed snapshot %q", ErrBundleInvalid, artifact.Name, artifact.Variant, ci, bc.Digest, sc.SHA256)
				}
				if err := validateBundleFilename(bc.Filename, bc.Digest); err != nil {
					return ImportBundleResult{}, err
				}
				if err := in.checkNotRevoked(ctx, sc.SHA256); err != nil {
					return ImportBundleResult{}, err
				}
				cp := filepath.Join(staging, filepath.FromSlash(bc.Filename))
				if err := verifyBundleCompanionFile(cp, sc); err != nil {
					return ImportBundleResult{}, err
				}
				compPaths[ci] = cp
			}
		}
		entries = append(entries, bundleEntry{archive: arch, artifact: artifact, companionPaths: compPaths})
	}
	// Defense in depth: no unlisted file may hide under archives/.
	if err := checkNoUnlistedBundleArchives(staging, manifest); err != nil {
		return ImportBundleResult{}, err
	}

	// Select which validated entries to install (filters; validation
	// above covered EVERY entry regardless).
	var selected []bundleEntry
	for _, e := range entries {
		if opts.EngineFilter != "" && e.artifact.Name != opts.EngineFilter {
			continue
		}
		if opts.VariantFilter != "" && e.artifact.Variant != opts.VariantFilter {
			continue
		}
		if opts.DigestFilter != "" && e.artifact.SHA256 != opts.DigestFilter {
			continue
		}
		selected = append(selected, e)
	}
	sort.Slice(selected, func(i, j int) bool {
		a, b := selected[i].artifact, selected[j].artifact
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		if a.Variant != b.Variant {
			return a.Variant < b.Variant
		}
		return a.SHA256 < b.SHA256
	})

	// Step 5: install each selected archive through the exact shared
	// install path (same per-family lock, pin rules, safe extraction,
	// executable digest check, atomic promotion and inventory commit as
	// the online Install).
	installOpts := InstallOptions{
		Channel:  manifest.Channel,
		Activate: opts.Activate,
		Force:    opts.Force,
	}
	result := ImportBundleResult{
		Channel:   manifest.Channel,
		Snapshot:  verified.Snapshot,
		SHA256:    verified.SHA256,
		Installed: []store.EngineInstall{},
	}
	for _, e := range selected {
		release, err := acquireInstallLock(ctx, in.Paths.LocksDir(), e.artifact.Name, e.artifact.Variant)
		if err != nil {
			return ImportBundleResult{}, err
		}
		rec, err := in.installVerifiedArchiveWithCompanions(ctx, e.artifact, filepath.Join(staging, filepath.FromSlash(e.archive.Filename)), e.companionPaths, installOpts)
		release()
		if err != nil {
			return ImportBundleResult{}, err
		}
		result.Installed = append(result.Installed, rec)
	}

	// Commit the verified channel state atomically (the identical
	// VerifyAndCommit path as online updates: same signature, schema,
	// expiry, monotonicity/equivocation and revocation-union checks,
	// same engineList.json transaction). Only reached when every install
	// succeeded.
	if _, err := in.Index.VerifyAndCommit(ctx, manifest.Channel, rawSnap, rawSig); err != nil {
		return ImportBundleResult{}, fmt.Errorf("installer: commit bundle channel state: %w", err)
	}
	return result, nil
}

// parseBundleManifest strictly decodes a bundle.json document: unknown
// fields are rejected, "schema" must be the literal integer 1, the
// channel must be valid, the snapshot/signature file names must be the
// frozen bundle constants and every archive entry must carry a valid
// digest, size and safe bundle path.
func parseBundleManifest(raw []byte) (BundleManifest, error) {
	var manifest BundleManifest
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&manifest); err != nil {
		return BundleManifest{}, fmt.Errorf("%w: invalid bundle manifest: %v", ErrBundleInvalid, err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return BundleManifest{}, fmt.Errorf("%w: trailing data after the bundle manifest", ErrBundleInvalid)
	}
	if manifest.Schema != BundleSchemaVersion {
		return BundleManifest{}, fmt.Errorf("%w: bundle 'schema' must be the integer %d, got %d", ErrBundleInvalid, BundleSchemaVersion, manifest.Schema)
	}
	switch manifest.Channel {
	case store.ChannelStable, store.ChannelExperimental:
	default:
		return BundleManifest{}, fmt.Errorf("%w: bundle 'channel' must be %q or %q, got %q", ErrBundleInvalid, store.ChannelStable, store.ChannelExperimental, manifest.Channel)
	}
	if manifest.SnapshotFile != BundleSnapshotFile {
		return BundleManifest{}, fmt.Errorf("%w: bundle 'snapshot_file' must be %q, got %q", ErrBundleInvalid, BundleSnapshotFile, manifest.SnapshotFile)
	}
	if manifest.SignatureFile != BundleSignatureFile {
		return BundleManifest{}, fmt.Errorf("%w: bundle 'signature_file' must be %q, got %q", ErrBundleInvalid, BundleSignatureFile, manifest.SignatureFile)
	}
	if manifest.Archives == nil {
		return BundleManifest{}, fmt.Errorf("%w: bundle manifest is missing the required 'archives' array", ErrBundleInvalid)
	}
	for i, arch := range manifest.Archives {
		if arch.Name == "" || arch.Variant == "" {
			return BundleManifest{}, fmt.Errorf("%w: archives[%d] is missing name or variant", ErrBundleInvalid, i)
		}
		if arch.Size < 1 {
			return BundleManifest{}, fmt.Errorf("%w: archives[%d] size must be >= 1, got %d", ErrBundleInvalid, i, arch.Size)
		}
	}
	return manifest, nil
}

// validateBundleArchiveFilename enforces that a manifest archive entry
// names a safe regular-file path directly under archives/ whose base name
// carries the entry digest.
func validateBundleArchiveFilename(arch BundleArchive) error {
	return validateBundleFilename(arch.Filename, arch.Digest)
}

func validateBundleFilename(filename, digest string) error {
	rel, err := validateEntryPath(filename)
	if err != nil {
		return fmt.Errorf("%w: archive entry path: %w", ErrBundleInvalid, err)
	}
	slash := filepath.ToSlash(rel)
	if !strings.HasPrefix(slash, BundleArchivesDir+"/") {
		return fmt.Errorf("%w: archive entry %q must live under %q/", ErrBundleInvalid, filename, BundleArchivesDir)
	}
	base := path.Base(slash)
	if !strings.HasPrefix(base, digest+".") {
		return fmt.Errorf("%w: archive entry %q must be named %q.<ext> for digest %s", ErrBundleInvalid, filename, digest, digest)
	}
	return nil
}

// checkNoUnlistedBundleArchives rejects any regular file under staging's
// archives/ directory that the manifest does not list (a hostile bundle
// must not smuggle unlisted payloads).
func checkNoUnlistedBundleArchives(staging string, manifest BundleManifest) error {
	allowed := make(map[string]bool, len(manifest.Archives))
	for _, arch := range manifest.Archives {
		allowed[filepath.ToSlash(filepath.Clean(arch.Filename))] = true
		for _, comp := range arch.Companions {
			allowed[filepath.ToSlash(filepath.Clean(comp.Filename))] = true
		}
	}
	dir := filepath.Join(staging, BundleArchivesDir)
	return filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			if os.IsNotExist(err) {
				return nil // no archives directory: nothing to check
			}
			return err
		}
		if d.IsDir() || !d.Type().IsRegular() {
			return nil
		}
		rel, rerr := filepath.Rel(staging, p)
		if rerr != nil {
			return fmt.Errorf("installer: resolve bundle archive path %s: %w", p, rerr)
		}
		if !allowed[filepath.ToSlash(rel)] {
			return fmt.Errorf("%w: unlisted archive file %q in the bundle", ErrBundleInvalid, filepath.ToSlash(rel))
		}
		return nil
	})
}

// ---------------------------------------------------------------------------
// Bundle file I/O (deterministic .tar.zst, atomic publication).
// ---------------------------------------------------------------------------

// bundleFile is one regular-file entry of a bundle archive: either small
// in-memory metadata (data) or a large on-disk archive streamed directly
// from srcPath (O(1) RAM regardless of archive size).
type bundleFile struct {
	name    string
	data    []byte
	srcPath string
	size    int64
}

// writeBundleFile writes the bundle atomically: a deterministic (sorted
// entry order, zeroed tar headers, fixed zstd settings) .tar.zst is
// written to a sibling temp file, fsynced, renamed over destPath and the
// directory is fsynced (AGENTGUIDE.md §3 atomic-write protocol).
func writeBundleFile(destPath string, files []bundleFile) error {
	sorted := make([]bundleFile, len(files))
	copy(sorted, files)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].name < sorted[j].name })

	dir := filepath.Dir(destPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("installer: create bundle directory %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, ".llmmgr-bundle-*.tar.zst")
	if err != nil {
		return fmt.Errorf("installer: create bundle temp file: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if err := writeBundleStream(tmp, sorted); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("installer: fsync bundle temp file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("installer: close bundle temp file: %w", err)
	}
	if err := os.Rename(tmpName, destPath); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("installer: publish bundle %s: %w", destPath, err)
	}
	// fsync the directory so the rename itself is durable.
	if df, err := os.Open(dir); err == nil {
		_ = df.Sync()
		_ = df.Close()
	}
	return nil
}

// writeBundleStream writes the sorted entries into w as a tar.zst. Tar
// headers carry no timestamps or ownership (deterministic bytes for the
// same inputs); only regular files are written.
func writeBundleStream(w io.Writer, files []bundleFile) error {
	zw, err := zstd.NewWriter(w)
	if err != nil {
		return fmt.Errorf("installer: zstd writer: %w", err)
	}
	tw := tar.NewWriter(zw)
	copyBuf := make([]byte, 256*1024)
	for _, f := range files {
		size := int64(len(f.data))
		if f.srcPath != "" {
			size = f.size
		}
		hdr := &tar.Header{
			Name:     f.name,
			Mode:     0o644,
			Typeflag: tar.TypeReg,
			Size:     size,
		}
		if err := tw.WriteHeader(hdr); err != nil {
			return fmt.Errorf("installer: write bundle header %s: %w", f.name, err)
		}
		if f.srcPath != "" {
			sf, err := os.Open(f.srcPath)
			if err != nil {
				return fmt.Errorf("installer: open bundle source %s: %w", f.srcPath, err)
			}
			n, cerr := io.CopyBuffer(tw, io.LimitReader(sf, size), copyBuf)
			_ = sf.Close()
			if cerr != nil {
				return fmt.Errorf("installer: stream bundle entry %s: %w", f.name, cerr)
			}
			if n != size {
				return fmt.Errorf("installer: bundle source %s size changed during export (wrote %d of %d bytes)", f.srcPath, n, size)
			}
		} else if _, err := tw.Write(f.data); err != nil {
			return fmt.Errorf("installer: write bundle entry %s: %w", f.name, err)
		}
	}
	if err := tw.Close(); err != nil {
		return fmt.Errorf("installer: close bundle tar: %w", err)
	}
	if err := zw.Close(); err != nil {
		return fmt.Errorf("installer: close bundle zstd: %w", err)
	}
	return nil
}

// readBoundedFile reads path fully, refusing anything larger than limit
// bytes (the registry size bounds; registry-schema.md §7/§8 step 1).
func readBoundedFile(path string, limit int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("installer: open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	fi, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("installer: stat %s: %w", path, err)
	}
	if fi.IsDir() {
		return nil, fmt.Errorf("installer: %s is a directory", path)
	}
	if fi.Size() > limit {
		return nil, fmt.Errorf("%w: %s is %d bytes, exceeds the %d-byte bound", index.ErrSizeExceeded, path, fi.Size(), limit)
	}
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, fmt.Errorf("installer: read %s: %w", path, err)
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("%w: %s exceeds the %d-byte bound", index.ErrSizeExceeded, path, limit)
	}
	return data, nil
}
