package installer

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Bundle test fixtures: ephemeral Ed25519 signing, schema-valid snapshots,
// deterministic bundle construction.
// ---------------------------------------------------------------------------

// bundleTestKey is an ephemeral Ed25519 keypair for in-test Minisign
// signing (no private key ships with the repository fixtures).
type bundleTestKey struct {
	priv ed25519.PrivateKey
	pub  index.PublicKey
}

func newBundleTestKey(t *testing.T) bundleTestKey {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate test keypair: %v", err)
	}
	var keyID [8]byte
	if _, err := rand.Read(keyID[:]); err != nil {
		t.Fatalf("generate test key id: %v", err)
	}
	return bundleTestKey{priv: priv, pub: index.PublicKey{KeyID: keyID, Key: pub}}
}

// sign builds a detached legacy "Ed" Minisign signature file over message
// (direct Ed25519; the pure-Go verifier accepts both "ED" and "Ed").
func (k bundleTestKey) sign(t *testing.T, message []byte, trustedComment string) []byte {
	t.Helper()
	sig := ed25519.Sign(k.priv, message)
	block := make([]byte, 0, 74)
	block = append(block, 'E', 'd')
	block = append(block, k.pub.KeyID[:]...)
	block = append(block, sig...)
	globalPayload := make([]byte, 0, 64+len(trustedComment))
	globalPayload = append(globalPayload, sig...)
	globalPayload = append(globalPayload, trustedComment...)
	global := ed25519.Sign(k.priv, globalPayload)
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "untrusted comment: bundle test signature\n")
	buf.WriteString(base64.StdEncoding.EncodeToString(block))
	buf.WriteByte('\n')
	fmt.Fprintf(&buf, "trusted comment: %s\n", trustedComment)
	buf.WriteString(base64.StdEncoding.EncodeToString(global))
	buf.WriteByte('\n')
	return buf.Bytes()
}

// bundleSnapshotDoc is the strict snapshot envelope for in-test signing.
type bundleSnapshotDoc struct {
	Schema        int                      `json:"schema"`
	Channel       string                   `json:"channel"`
	Snapshot      int                      `json:"snapshot"`
	PublishedAt   string                   `json:"published_at"`
	Expires       string                   `json:"expires"`
	RevokedSHA256 []string                 `json:"revoked_sha256"`
	Artifacts     []store.RegistryArtifact `json:"artifacts"`
}

const bundleTimeLayout = "2006-01-02T15:04:05Z"

// buildSignedSnapshot marshals a schema-valid channel snapshot and signs
// the exact raw bytes with the test key.
func buildSignedSnapshot(t *testing.T, key bundleTestKey, channel string, snapshotNum int, publishedAt, expires time.Time, revoked []string, artifacts ...store.RegistryArtifact) ([]byte, []byte) {
	t.Helper()
	docs := make([]store.RegistryArtifact, 0, len(artifacts))
	for _, a := range artifacts {
		if a.CPUFeatures == nil {
			a.CPUFeatures = []string{} // required non-null array
		}
		docs = append(docs, a)
	}
	if revoked == nil {
		revoked = []string{}
	}
	doc := bundleSnapshotDoc{
		Schema:        1,
		Channel:       channel,
		Snapshot:      snapshotNum,
		PublishedAt:   publishedAt.UTC().Format(bundleTimeLayout),
		Expires:       expires.UTC().Format(bundleTimeLayout),
		RevokedSHA256: revoked,
		Artifacts:     docs,
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal snapshot: %v", err)
	}
	return raw, key.sign(t, raw, "llm-manager test snapshot")
}

// newBundleArtifact builds a distinct llama.cpp/cpu-generic artifact over a
// real tar.zst engine archive containing the given executable bytes.
func newBundleArtifact(t *testing.T, version string, revision int, executable []byte) (store.RegistryArtifact, []byte) {
	t.Helper()
	archive := buildTarZst(t, []tarEntry{
		{name: "llama-server", body: executable, mode: 0o755},
		{name: "LICENSE", body: []byte("MIT"), mode: 0o644},
	})
	a := makeArtifact(archive, sha256Hex(executable),
		[]string{"https://registry.example.invalid/engine-" + version + ".tar.zst"},
		version, revision, FormatTarZst, "llama-server")
	a.CPUFeatures = []string{}
	return a, archive
}

// bundleInstaller builds an Installer over an isolated root. Downloads is
// nil unless withDownloads is true (the air-gapped import path must work
// with a nil download client).
func bundleInstaller(t *testing.T, key bundleTestKey, withDownloads bool) (*Installer, config.Paths) {
	t.Helper()
	paths := config.PathsFromRoot(t.TempDir())
	stores := store.NewManager(paths)
	idx := &index.Client{Paths: paths, Stores: stores, TrustedKeys: []index.PublicKey{key.pub}}
	inst := &Installer{Paths: paths, Stores: stores, Index: idx}
	if withDownloads {
		inst.Downloads = &download.Client{AllowInsecureLoopback: true, MaxRetries: -1, BaseBackoff: time.Millisecond, MaxBackoff: 2 * time.Millisecond}
	}
	return inst, paths
}

// bundleManifestFor builds the manifest for the given artifacts.
func bundleManifestFor(channel string, artifacts ...store.RegistryArtifact) BundleManifest {
	m := BundleManifest{
		Schema:        BundleSchemaVersion,
		Channel:       channel,
		ExportedAt:    time.Now().UTC().Format(time.RFC3339),
		SnapshotFile:  BundleSnapshotFile,
		SignatureFile: BundleSignatureFile,
		Archives:      []BundleArchive{},
	}
	for _, a := range artifacts {
		m.Archives = append(m.Archives, BundleArchive{
			Digest:   a.SHA256,
			Filename: bundleArchiveFilename(a),
			Size:     a.Size,
			Name:     a.Name,
			Variant:  a.Variant,
		})
	}
	return m
}

// buildBundleFile writes a bundle .tar.zst from the manifest, snapshot,
// signature and archive entries (sorted regular-file entries).
func buildBundleFile(t *testing.T, path string, manifest BundleManifest, snapRaw, sigRaw []byte, archives map[string][]byte) {
	t.Helper()
	files := map[string][]byte{
		BundleManifestFile:  mustMarshalIndent(t, manifest),
		BundleSnapshotFile:  snapRaw,
		BundleSignatureFile: sigRaw,
	}
	for name, data := range archives {
		files[name] = data
	}
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	sort.Strings(names)
	writeRawBundle(t, path, names, files)
}

// writeRawBundle writes a tar.zst with the given regular-file entries in
// the given order (used to build hostile bundles too).
func writeRawBundle(t *testing.T, path string, names []string, files map[string][]byte) {
	t.Helper()
	var buf bytes.Buffer
	zw, err := zstd.NewWriter(&buf)
	if err != nil {
		t.Fatalf("zstd NewWriter: %v", err)
	}
	tw := tar.NewWriter(zw)
	for _, name := range names {
		body := files[name]
		hdr := &tar.Header{Name: name, Mode: 0o644, Typeflag: tar.TypeReg, Size: int64(len(body))}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatalf("tar WriteHeader: %v", err)
		}
		if _, err := tw.Write(body); err != nil {
			t.Fatalf("tar Write: %v", err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("tar Close: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zstd Close: %v", err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write bundle: %v", err)
	}
}

func mustMarshalIndent(t *testing.T, v any) []byte {
	t.Helper()
	raw, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	return append(raw, '\n')
}

// captureState returns a canonical snapshot of engineList.json +
// engineInventory.json, used to prove a rejected import mutates nothing.
func captureState(t *testing.T, inst *Installer) string {
	t.Helper()
	ctx := context.Background()
	list, err := inst.Stores.EngineList().Read(ctx)
	if err != nil {
		t.Fatalf("read engineList: %v", err)
	}
	inv, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	a, _ := json.Marshal(list)
	b, _ := json.Marshal(inv)
	return string(a) + "|" + string(b)
}

// importRejects runs ImportBundle against a cold installer, asserts the
// rejection error and that BOTH persisted state files are untouched.
func importRejects(t *testing.T, key bundleTestKey, bundlePath string, wantErr error) {
	t.Helper()
	importRejectsContaining(t, key, bundlePath, wantErr, "")
}

func importRejectsContaining(t *testing.T, key bundleTestKey, bundlePath string, wantErr error, wantSubstr string) {
	t.Helper()
	inst, _ := bundleInstaller(t, key, false)
	before := captureState(t, inst)
	_, err := inst.ImportBundle(context.Background(), bundlePath, ImportBundleOptions{Activate: true})
	if err == nil {
		t.Fatal("expected the import to be rejected")
	}
	if wantErr != nil && !errors.Is(err, wantErr) {
		t.Fatalf("expected error %v, got %v", wantErr, err)
	}
	if wantSubstr != "" && !strings.Contains(err.Error(), wantSubstr) {
		t.Fatalf("expected error containing %q, got %v", wantSubstr, err)
	}
	if after := captureState(t, inst); after != before {
		t.Fatalf("a rejected import must leave engineList.json and engineInventory.json untouched\nbefore: %s\nafter:  %s", before, after)
	}
	if left := stagingDirsLeft(t, inst.Paths); len(left) > 0 {
		t.Fatalf("staging dirs left after rejection: %v", left)
	}
}

// ---------------------------------------------------------------------------
// End-to-end air-gapped export → import round trip.
// ---------------------------------------------------------------------------

func TestBundleExportImportRoundTripAirGapped(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, []byte("#!/bin/sh\n# fake llama-server bundle round trip\nexit 0\n"))
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1,
		now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	// Exporter: isolated root, NO download client (the archive is local).
	expInst, expPaths := bundleInstaller(t, key, false)
	snapPath := writeArchive(t, snapRaw, BundleSnapshotFile)
	sigPath := writeArchive(t, sigRaw, BundleSignatureFile)
	archivePath := writeArchive(t, archive, "engine.tar.zst")
	bundlePath := filepath.Join(t.TempDir(), "bundle.tar.zst")

	res, err := expInst.ExportBundle(ctx, ExportOptions{
		OutputPath:    bundlePath,
		SnapshotPath:  snapPath,
		SignaturePath: sigPath,
		ArchivePaths:  []string{archivePath},
	})
	if err != nil {
		t.Fatalf("ExportBundle: %v", err)
	}
	if res.Channel != store.ChannelStable || res.Snapshot != 1 {
		t.Fatalf("export result = %+v", res)
	}
	if len(res.Digests) != 1 || res.Digests[0] != artifact.SHA256 {
		t.Fatalf("export digests = %v, want [%s]", res.Digests, artifact.SHA256)
	}
	if res.Size <= 0 {
		t.Fatalf("export size = %d", res.Size)
	}

	// Bundle contents: exactly the manifest, snapshot, signature and the
	// digest-named archive entry.
	staging := t.TempDir()
	if err := Extract(ctx, FormatTarZst, bundlePath, staging, "", ExtractLimits{}); err != nil {
		t.Fatalf("extract exported bundle: %v", err)
	}
	gotSnap, err := os.ReadFile(filepath.Join(staging, BundleSnapshotFile))
	if err != nil || !bytes.Equal(gotSnap, snapRaw) {
		t.Fatalf("bundled snapshot bytes differ from the signed snapshot: %v", err)
	}
	gotSig, err := os.ReadFile(filepath.Join(staging, BundleSignatureFile))
	if err != nil || !bytes.Equal(gotSig, sigRaw) {
		t.Fatalf("bundled signature bytes differ: %v", err)
	}
	gotArchive, err := os.ReadFile(filepath.Join(staging, bundleArchiveFilename(artifact)))
	if err != nil || !bytes.Equal(gotArchive, archive) {
		t.Fatalf("bundled archive bytes differ: %v", err)
	}
	manifestRaw, err := os.ReadFile(filepath.Join(staging, BundleManifestFile))
	if err != nil {
		t.Fatal(err)
	}
	manifest, err := parseBundleManifest(manifestRaw)
	if err != nil {
		t.Fatalf("parse bundled manifest: %v", err)
	}
	if manifest.Schema != 1 || manifest.Channel != store.ChannelStable ||
		manifest.SnapshotFile != BundleSnapshotFile || manifest.SignatureFile != BundleSignatureFile {
		t.Fatalf("unexpected manifest: %+v", manifest)
	}
	if len(manifest.Archives) != 1 || manifest.Archives[0].Digest != artifact.SHA256 ||
		manifest.Archives[0].Size != artifact.Size || manifest.Archives[0].Name != artifact.Name ||
		manifest.Archives[0].Variant != artifact.Variant {
		t.Fatalf("unexpected manifest archives: %+v", manifest.Archives)
	}

	// Default cache-path resolution: seed the verified cache under
	// <IndexesCacheDir>/<channel>/ and export without explicit paths.
	cacheDir := filepath.Join(expPaths.IndexesCacheDir(), store.ChannelStable)
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cacheDir, BundleSnapshotFile), snapRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cacheDir, BundleSignatureFile), sigRaw, 0o644); err != nil {
		t.Fatal(err)
	}
	bundlePath2 := filepath.Join(t.TempDir(), "bundle-cached.tar.zst")
	if _, err := expInst.ExportBundle(ctx, ExportOptions{
		OutputPath:   bundlePath2,
		ArchivePaths: []string{archivePath},
	}); err != nil {
		t.Fatalf("ExportBundle from cache defaults: %v", err)
	}

	// Importer: COLD root, download.Client == nil (air-gapped).
	impInst, impPaths := bundleInstaller(t, key, false)
	if impInst.Downloads != nil {
		t.Fatal("test bug: importer must have no download client")
	}
	impRes, err := impInst.ImportBundle(ctx, bundlePath, ImportBundleOptions{Activate: true})
	if err != nil {
		t.Fatalf("ImportBundle: %v", err)
	}
	if impRes.Channel != store.ChannelStable || impRes.Snapshot != 1 || len(impRes.Installed) != 1 {
		t.Fatalf("import result = %+v", impRes)
	}
	if impRes.Installed[0].Digest != artifact.SHA256 {
		t.Fatalf("installed digest = %s, want %s", impRes.Installed[0].Digest, artifact.SHA256)
	}

	// engineInventory.json: immutable install record, first install active.
	doc, err := impInst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	stored, ok := doc.Installs[artifact.SHA256]
	if !ok {
		t.Fatal("install record missing from engineInventory")
	}
	if stored.Version != "b13449-r1" || stored.Origin != store.OriginRegistry ||
		stored.ExecutableSHA256 != artifact.ExecutableSHA256 {
		t.Fatalf("unexpected install record: %+v", stored)
	}
	wantDir, err := impPaths.EngineInstallDir("llama.cpp", "cpu-generic", "b13449-r1", artifact.SHA256)
	if err != nil {
		t.Fatal(err)
	}
	if stored.InstallDir != wantDir {
		t.Fatalf("install dir = %q, want %q", stored.InstallDir, wantDir)
	}
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != artifact.SHA256 {
		t.Fatalf("first import must activate: pointer = %+v", ptr)
	}

	// The immutable path holds the verified executable.
	gotExec, err := os.ReadFile(filepath.Join(wantDir, "llama-server"))
	if err != nil || !bytesEqual(gotExec, []byte("#!/bin/sh\n# fake llama-server bundle round trip\nexit 0\n")) {
		t.Fatalf("installed executable content: %q, %v", gotExec, err)
	}
	fi, err := os.Stat(filepath.Join(wantDir, "llama-server"))
	if err != nil || fi.Mode().Perm() != 0o755 {
		t.Fatalf("installed executable mode = %v, %v", fi, err)
	}
	if _, err := os.Stat(filepath.Join(wantDir, "LICENSE")); err != nil {
		t.Fatalf("bundled LICENSE missing: %v", err)
	}

	// engineList.json: the verified channel state was committed.
	listDoc, err := impInst.Stores.EngineList().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	ch, ok := listDoc.Channels[store.ChannelStable]
	if !ok || ch.LastSnapshot != 1 {
		t.Fatalf("channel state not committed: %+v", listDoc.Channels)
	}

	// ResolveExecutable returns a valid spawn-ready ref.
	ref, err := impInst.ResolveExecutable(ctx, artifact.SHA256)
	if err != nil {
		t.Fatalf("ResolveExecutable: %v", err)
	}
	if ref.Digest != artifact.SHA256 || ref.ExecutableSHA256 != artifact.ExecutableSHA256 ||
		ref.ExecutablePath != filepath.Join(wantDir, "llama-server") ||
		ref.Name != "llama.cpp" || ref.Variant != "cpu-generic" || ref.Adapter != "llama-server" {
		t.Fatalf("unexpected engine ref: %+v", ref)
	}

	// Idempotent re-import: same bytes accepted, still one install.
	impRes2, err := impInst.ImportBundle(ctx, bundlePath, ImportBundleOptions{Activate: true})
	if err != nil {
		t.Fatalf("re-import: %v", err)
	}
	if len(impRes2.Installed) != 1 {
		t.Fatalf("re-import installed = %+v", impRes2.Installed)
	}
	doc, _ = impInst.Stores.EngineInventory().Read(ctx)
	if len(doc.Installs) != 1 {
		t.Fatalf("re-import duplicated installs: %+v", doc.Installs)
	}
	if left := stagingDirsLeft(t, impPaths); len(left) > 0 {
		t.Fatalf("staging dirs left: %v", left)
	}
}

// TestBundleImportPointerRules imports two snapshot generations: the
// second install stages alongside the active engine unless activated, and
// activation shifts the previous active digest to last-known-good.
func TestBundleImportPointerRules(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	now := time.Now().UTC()
	expires := now.Add(24 * time.Hour)
	a1, archive1 := newBundleArtifact(t, "b13449", 1, []byte("#!/bin/sh\n# v1\nexit 0\n"))
	a2, archive2 := newBundleArtifact(t, "b13450", 2, []byte("#!/bin/sh\n# v2\nexit 0\n"))
	snap1, sig1 := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), expires, nil, a1)
	snap2, sig2 := buildSignedSnapshot(t, key, store.ChannelStable, 2, now.Add(-time.Hour), expires, nil, a1, a2)

	inst, paths := bundleInstaller(t, key, false)

	// Bundle 1: install v1 (auto-activates).
	b1 := filepath.Join(t.TempDir(), "b1.tar.zst")
	buildBundleFile(t, b1, bundleManifestFor(store.ChannelStable, a1), snap1, sig1,
		map[string][]byte{bundleArchiveFilename(a1): archive1})
	if _, err := inst.ImportBundle(ctx, b1, ImportBundleOptions{}); err != nil {
		t.Fatalf("import bundle 1: %v", err)
	}

	// Bundle 2 (no --activate): v2 stages alongside; v1 stays active.
	b2 := filepath.Join(t.TempDir(), "b2.tar.zst")
	buildBundleFile(t, b2, bundleManifestFor(store.ChannelStable, a1, a2), snap2, sig2, map[string][]byte{
		bundleArchiveFilename(a1): archive1,
		bundleArchiveFilename(a2): archive2,
	})
	if _, err := inst.ImportBundle(ctx, b2, ImportBundleOptions{DigestFilter: a2.SHA256}); err != nil {
		t.Fatalf("import bundle 2 (staged): %v", err)
	}
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != a1.SHA256 {
		t.Fatalf("staged import must not activate: %+v", ptr)
	}

	// Activate v2 explicitly: v1 shifts to last-known-good.
	if _, err := inst.ImportBundle(ctx, b2, ImportBundleOptions{Activate: true, DigestFilter: a2.SHA256}); err != nil {
		t.Fatalf("import bundle 2 (activated): %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	ptr = doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != a2.SHA256 || ptr.LastKnownGoodDigest != a1.SHA256 {
		t.Fatalf("activation pointer rules violated: %+v", ptr)
	}
	// Both installs live under their immutable paths.
	for _, a := range []store.RegistryArtifact{a1, a2} {
		dir, err := paths.EngineInstallDir(a.Name, a.Variant, VersionString(a), a.SHA256)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(filepath.Join(dir, "llama-server")); err != nil {
			t.Fatalf("installed executable missing for %s: %v", a.SHA256, err)
		}
	}
}

// ---------------------------------------------------------------------------
// Export rejection gates.
// ---------------------------------------------------------------------------

func TestBundleExportRefusesTamperedSnapshot(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	// Tamper with the snapshot AFTER signing.
	tampered := append([]byte{}, snapRaw...)
	for i := range tampered {
		if tampered[i] == '"' {
			tampered[i] = '\''
			break
		}
	}
	if bytes.Equal(tampered, snapRaw) {
		t.Fatal("test bug: tampering did not change the snapshot")
	}

	inst, _ := bundleInstaller(t, key, false)
	snapPath := writeArchive(t, tampered, BundleSnapshotFile)
	sigPath := writeArchive(t, sigRaw, BundleSignatureFile)
	archivePath := writeArchive(t, archive, "engine.tar.zst")
	out := filepath.Join(t.TempDir(), "bundle.tar.zst")
	_, err := inst.ExportBundle(ctx, ExportOptions{
		OutputPath: out, SnapshotPath: snapPath, SignaturePath: sigPath,
		ArchivePaths: []string{archivePath},
	})
	if !errors.Is(err, index.ErrSignatureInvalid) {
		t.Fatalf("expected ErrSignatureInvalid, got %v", err)
	}
	if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a refused export must not write the bundle file")
	}
}

func TestBundleExportRefusesExpiredSnapshot(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1,
		now.Add(-48*time.Hour), now.Add(-time.Hour), nil, artifact)

	inst, _ := bundleInstaller(t, key, false)
	snapPath := writeArchive(t, snapRaw, BundleSnapshotFile)
	sigPath := writeArchive(t, sigRaw, BundleSignatureFile)
	archivePath := writeArchive(t, archive, "engine.tar.zst")
	_, err := inst.ExportBundle(ctx, ExportOptions{
		OutputPath:   filepath.Join(t.TempDir(), "bundle.tar.zst"),
		SnapshotPath: snapPath, SignaturePath: sigPath,
		ArchivePaths: []string{archivePath},
	})
	if !errors.Is(err, index.ErrSnapshotExpired) {
		t.Fatalf("expected ErrSnapshotExpired, got %v", err)
	}
}

func TestBundleExportRequiresArchiveOrDownloads(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	artifact, _ := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	inst, _ := bundleInstaller(t, key, false) // Downloads == nil
	snapPath := writeArchive(t, snapRaw, BundleSnapshotFile)
	sigPath := writeArchive(t, sigRaw, BundleSignatureFile)
	_, err := inst.ExportBundle(ctx, ExportOptions{
		OutputPath:    filepath.Join(t.TempDir(), "bundle.tar.zst"),
		SnapshotPath:  snapPath,
		SignaturePath: sigPath,
	})
	if err == nil {
		t.Fatal("expected an actionable error without archives or a download client")
	}
	if !strings.Contains(err.Error(), "archive") {
		t.Fatalf("error must be actionable about archives: %v", err)
	}
}

func TestBundleExportRefusesUnmatchedFilters(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	inst, _ := bundleInstaller(t, key, false)
	snapPath := writeArchive(t, snapRaw, BundleSnapshotFile)
	sigPath := writeArchive(t, sigRaw, BundleSignatureFile)
	archivePath := writeArchive(t, archive, "engine.tar.zst")
	_, err := inst.ExportBundle(ctx, ExportOptions{
		OutputPath:    filepath.Join(t.TempDir(), "bundle.tar.zst"),
		SnapshotPath:  snapPath,
		SignaturePath: sigPath,
		ArchivePaths:  []string{archivePath},
		EngineFilter:  "ik_llama.cpp",
	})
	if err == nil {
		t.Fatal("expected an error for filters matching no artifact")
	}
}

// ---------------------------------------------------------------------------
// Import rejection matrix. Every case must leave engineList.json and
// engineInventory.json untouched.
// ---------------------------------------------------------------------------

func TestBundleImportRejectsTamperedSnapshot(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	tampered := append([]byte{}, snapRaw...)
	for i := range tampered {
		if tampered[i] == '"' {
			tampered[i] = '\''
			break
		}
	}
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, bundleManifestFor(store.ChannelStable, artifact), tampered, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, bundle, index.ErrSignatureInvalid)
}

func TestBundleImportRejectsUnsignedSnapshot(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, _ := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, bundleManifestFor(store.ChannelStable, artifact), snapRaw, []byte("not a signature\n"),
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, bundle, index.ErrSignatureInvalid)
}

func TestBundleImportRejectsExpiredSnapshot(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1,
		now.Add(-48*time.Hour), now.Add(-time.Hour), nil, artifact)

	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, bundleManifestFor(store.ChannelStable, artifact), snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, bundle, index.ErrSnapshotExpired)
}

func TestBundleImportRejectsRollback(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	now := time.Now().UTC()
	expires := now.Add(24 * time.Hour)
	a1, archive1 := newBundleArtifact(t, "b13449", 1, []byte("#!/bin/sh\n# v1\nexit 0\n"))
	a2, archive2 := newBundleArtifact(t, "b13450", 1, []byte("#!/bin/sh\n# v2\nexit 0\n"))
	snap1, sig1 := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-2*time.Hour), expires, nil, a1)
	snap2, sig2 := buildSignedSnapshot(t, key, store.ChannelStable, 2, now.Add(-time.Hour), expires, nil, a2)

	inst, _ := bundleInstaller(t, key, false)
	// Accept snapshot 2 first.
	b2 := filepath.Join(t.TempDir(), "b2.tar.zst")
	buildBundleFile(t, b2, bundleManifestFor(store.ChannelStable, a2), snap2, sig2,
		map[string][]byte{bundleArchiveFilename(a2): archive2})
	if _, err := inst.ImportBundle(ctx, b2, ImportBundleOptions{Activate: true}); err != nil {
		t.Fatalf("import snapshot 2: %v", err)
	}
	// Now the snapshot-1 bundle is a rollback.
	b1 := filepath.Join(t.TempDir(), "b1.tar.zst")
	buildBundleFile(t, b1, bundleManifestFor(store.ChannelStable, a1), snap1, sig1,
		map[string][]byte{bundleArchiveFilename(a1): archive1})
	before := captureState(t, inst)
	_, err := inst.ImportBundle(ctx, b1, ImportBundleOptions{Activate: true})
	if !errors.Is(err, index.ErrRollback) {
		t.Fatalf("expected ErrRollback, got %v", err)
	}
	if after := captureState(t, inst); after != before {
		t.Fatal("a rejected rollback import must leave the persisted state untouched")
	}
}

func TestBundleImportRejectsEquivocation(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	now := time.Now().UTC()
	expires := now.Add(24 * time.Hour)
	a1, archive1 := newBundleArtifact(t, "b13449", 1, []byte("#!/bin/sh\n# v1\nexit 0\n"))
	// Same snapshot NUMBER, different bytes (a different published_at),
	// freshly signed: classic equivocation.
	snapA, sigA := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-2*time.Hour), expires, nil, a1)
	snapB, sigB := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), expires, nil, a1)
	if bytes.Equal(snapA, snapB) {
		t.Fatal("test bug: equivocation snapshots must differ")
	}

	inst, _ := bundleInstaller(t, key, false)
	bA := filepath.Join(t.TempDir(), "a.tar.zst")
	buildBundleFile(t, bA, bundleManifestFor(store.ChannelStable, a1), snapA, sigA,
		map[string][]byte{bundleArchiveFilename(a1): archive1})
	if _, err := inst.ImportBundle(ctx, bA, ImportBundleOptions{Activate: true}); err != nil {
		t.Fatalf("import snapshot A: %v", err)
	}
	bB := filepath.Join(t.TempDir(), "b.tar.zst")
	buildBundleFile(t, bB, bundleManifestFor(store.ChannelStable, a1), snapB, sigB,
		map[string][]byte{bundleArchiveFilename(a1): archive1})
	before := captureState(t, inst)
	_, err := inst.ImportBundle(ctx, bB, ImportBundleOptions{Activate: true})
	if !errors.Is(err, index.ErrEquivocation) {
		t.Fatalf("expected ErrEquivocation, got %v", err)
	}
	if after := captureState(t, inst); after != before {
		t.Fatal("a rejected equivocation import must leave the persisted state untouched")
	}
}

func TestBundleImportRejectsTamperedArchive(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	// The archive BYTES are tampered; the manifest still claims the signed
	// size/digest.
	tampered := append([]byte{}, archive...)
	tampered[len(tampered)/2] ^= 0xff
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, bundleManifestFor(store.ChannelStable, artifact), snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): tampered})
	importRejects(t, key, bundle, ErrArchiveDigestMismatch)
}

func TestBundleImportRejectsRevokedArchiveDigest(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	// The snapshot itself revokes the artifact archive digest.
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1,
		now.Add(-time.Hour), now.Add(24*time.Hour), []string{artifact.SHA256}, artifact)

	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, bundleManifestFor(store.ChannelStable, artifact), snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, bundle, ErrArtifactRevoked)
}

func TestBundleImportRejectsRevokedExecutableDigest(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1,
		now.Add(-time.Hour), now.Add(24*time.Hour), []string{artifact.ExecutableSHA256}, artifact)

	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, bundleManifestFor(store.ChannelStable, artifact), snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, bundle, ErrArtifactRevoked)
}

func TestBundleImportRejectsPersistedRevocation(t *testing.T) {
	ctx := context.Background()
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	// The snapshot does NOT revoke anything, but the persisted channel
	// history already knows the executable digest as revoked (revocations
	// are preserved across refresh failures and keep applying).
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	inst, _ := bundleInstaller(t, key, false)
	err := inst.Stores.EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		doc.Channels[store.ChannelStable] = store.ChannelState{
			KnownRevokedSHA256: []string{artifact.ExecutableSHA256},
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, bundleManifestFor(store.ChannelStable, artifact), snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	before := captureState(t, inst)
	_, err = inst.ImportBundle(ctx, bundle, ImportBundleOptions{Activate: true})
	if !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("expected ErrArtifactRevoked, got %v", err)
	}
	if after := captureState(t, inst); after != before {
		t.Fatal("a rejected import must leave the persisted state untouched")
	}
}

func TestBundleImportRejectsUnlistedArchive(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	// A manifest entry whose digest is NOT in the signed snapshot.
	other := strings.Repeat("e", 64)
	manifest := bundleManifestFor(store.ChannelStable, artifact)
	manifest.Archives = append(manifest.Archives, BundleArchive{
		Digest:   other,
		Filename: BundleArchivesDir + "/" + other + ".tar.zst",
		Size:     int64(len(archive)),
		Name:     "llama.cpp",
		Variant:  "cpu-generic",
	})
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, manifest, snapRaw, sigRaw, map[string][]byte{
		bundleArchiveFilename(artifact):              archive,
		BundleArchivesDir + "/" + other + ".tar.zst": archive,
	})
	importRejects(t, key, bundle, ErrBundleInvalid)
}

func TestBundleImportRejectsPathTraversal(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	manifestRaw := mustMarshalIndent(t, bundleManifestFor(store.ChannelStable, artifact))
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	writeRawBundle(t, bundle,
		[]string{BundleManifestFile, BundleSnapshotFile, BundleSignatureFile, bundleArchiveFilename(artifact), "../escape"},
		map[string][]byte{
			BundleManifestFile:              manifestRaw,
			BundleSnapshotFile:              snapRaw,
			BundleSignatureFile:             sigRaw,
			bundleArchiveFilename(artifact): archive,
			"../escape":                     []byte("evil"),
		})
	importRejects(t, key, bundle, ErrUnsafeEntry)
}

func TestBundleImportRejectsSymlinkEntry(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	manifestRaw := mustMarshalIndent(t, bundleManifestFor(store.ChannelStable, artifact))
	// A symlink entry hidden in the bundle tar.
	var buf bytes.Buffer
	zw, err := zstd.NewWriter(&buf)
	if err != nil {
		t.Fatal(err)
	}
	tw := tar.NewWriter(zw)
	entries := []tarEntry{
		{name: BundleManifestFile, body: manifestRaw, mode: 0o644},
		{name: BundleSnapshotFile, body: snapRaw, mode: 0o644},
		{name: BundleSignatureFile, body: sigRaw, mode: 0o644},
		{name: bundleArchiveFilename(artifact), body: archive, mode: 0o644},
		{name: "archives/link", typeflag: tar.TypeSymlink, linkname: "/etc/passwd", mode: 0o777},
	}
	for _, e := range entries {
		hdr := &tar.Header{Name: e.name, Mode: e.mode, Typeflag: e.typeflag, Linkname: e.linkname}
		if e.typeflag == 0 {
			hdr.Typeflag = tar.TypeReg
			hdr.Size = int64(len(e.body))
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if len(e.body) > 0 {
			if _, err := tw.Write(e.body); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	if err := os.WriteFile(bundle, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	importRejects(t, key, bundle, ErrUnsafeEntry)
}

func TestBundleImportRejectsUnlistedArchiveFile(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	// A regular file under archives/ that the manifest does not list.
	smuggled := strings.Repeat("f", 64)
	manifest := bundleManifestFor(store.ChannelStable, artifact)
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, manifest, snapRaw, sigRaw, map[string][]byte{
		bundleArchiveFilename(artifact):                 archive,
		BundleArchivesDir + "/" + smuggled + ".tar.zst": archive,
	})
	importRejects(t, key, bundle, ErrBundleInvalid)
}

func TestBundleImportRejectsBadManifests(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)

	// (a) schema != 1.
	badSchema := bundleManifestFor(store.ChannelStable, artifact)
	badSchema.Schema = 2
	b1 := filepath.Join(t.TempDir(), "schema.tar.zst")
	buildBundleFile(t, b1, badSchema, snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, b1, ErrBundleInvalid)

	// (b) invalid channel.
	badChannel := bundleManifestFor(store.ChannelStable, artifact)
	badChannel.Channel = "nightly"
	b2 := filepath.Join(t.TempDir(), "channel.tar.zst")
	buildBundleFile(t, b2, badChannel, snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, b2, ErrBundleInvalid)

	// (c) duplicate archive digests.
	dup := bundleManifestFor(store.ChannelStable, artifact)
	dup.Archives = append(dup.Archives, BundleArchive{
		Digest:   artifact.SHA256,
		Filename: BundleArchivesDir + "/" + artifact.SHA256 + ".bin",
		Size:     artifact.Size,
		Name:     artifact.Name,
		Variant:  artifact.Variant,
	})
	b3 := filepath.Join(t.TempDir(), "dup.tar.zst")
	buildBundleFile(t, b3, dup, snapRaw, sigRaw, map[string][]byte{
		bundleArchiveFilename(artifact):                    archive,
		BundleArchivesDir + "/" + artifact.SHA256 + ".bin": archive,
	})
	importRejects(t, key, b3, ErrBundleInvalid)

	// (d) unknown manifest field.
	unknown := filepath.Join(t.TempDir(), "unknown.tar.zst")
	var manifestObj map[string]any
	if err := json.Unmarshal(mustMarshalIndent(t, bundleManifestFor(store.ChannelStable, artifact)), &manifestObj); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	manifestObj["extra"] = true
	manifestRaw := mustMarshalIndent(t, manifestObj)
	if !json.Valid(manifestRaw) {
		t.Fatalf("manifestRaw must be valid JSON: %s", manifestRaw)
	}
	writeRawBundle(t, unknown,
		[]string{BundleManifestFile, BundleSnapshotFile, BundleSignatureFile, bundleArchiveFilename(artifact)},
		map[string][]byte{
			BundleManifestFile:              manifestRaw,
			BundleSnapshotFile:              snapRaw,
			BundleSignatureFile:             sigRaw,
			bundleArchiveFilename(artifact): archive,
		})
	importRejectsContaining(t, key, unknown, ErrBundleInvalid, `unknown field "extra"`)
}

// TestBundleImportRejectsChannelMismatch verifies a bundle whose manifest
// channel disagrees with the snapshot's channel is rejected.
func TestBundleImportRejectsChannelMismatch(t *testing.T) {
	key := newBundleTestKey(t)
	artifact, archive := newBundleArtifact(t, "b13449", 1, fakeExecutable)
	now := time.Now().UTC()
	// Snapshot is on "stable"; the manifest claims "experimental".
	snapRaw, sigRaw := buildSignedSnapshot(t, key, store.ChannelStable, 1, now.Add(-time.Hour), now.Add(24*time.Hour), nil, artifact)
	manifest := bundleManifestFor(store.ChannelExperimental, artifact)
	bundle := filepath.Join(t.TempDir(), "bundle.tar.zst")
	buildBundleFile(t, bundle, manifest, snapRaw, sigRaw,
		map[string][]byte{bundleArchiveFilename(artifact): archive})
	importRejects(t, key, bundle, index.ErrChannelMismatch)
}
