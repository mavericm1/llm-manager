package main

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/index"
	"github.com/llm-manager/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Bundle CLI test fixtures: ephemeral Ed25519 Minisign signing and
// schema-valid snapshots (mirroring the installer bundle tests).
// ---------------------------------------------------------------------------

// cliBundleKey is an ephemeral Ed25519 keypair for in-test signing.
type cliBundleKey struct {
	priv ed25519.PrivateKey
	pub  index.PublicKey
}

func newCLIBundleKey(t *testing.T) cliBundleKey {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate test keypair: %v", err)
	}
	var keyID [8]byte
	if _, err := rand.Read(keyID[:]); err != nil {
		t.Fatalf("generate test key id: %v", err)
	}
	return cliBundleKey{priv: priv, pub: index.PublicKey{KeyID: keyID, Key: pub}}
}

// publicKeyFile writes the standard 2-line Minisign Ed25519 public key file.
func (k cliBundleKey) publicKeyFile(t *testing.T) string {
	t.Helper()
	payload := make([]byte, 0, 42)
	payload = append(payload, 'E', 'd')
	payload = append(payload, k.pub.KeyID[:]...)
	payload = append(payload, k.pub.Key...)
	content := "untrusted comment: llm-manager bundle CLI test key\n" +
		base64.StdEncoding.EncodeToString(payload) + "\n"
	path := filepath.Join(t.TempDir(), "test-signing.pub")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write public key file: %v", err)
	}
	return path
}

// sign builds a detached legacy "Ed" Minisign signature over message.
func (k cliBundleKey) sign(t *testing.T, message []byte, trustedComment string) []byte {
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
	var buf []byte
	buf = append(buf, "untrusted comment: bundle CLI test signature\n"...)
	buf = append(buf, base64.StdEncoding.EncodeToString(block)...)
	buf = append(buf, '\n')
	buf = append(buf, fmt.Sprintf("trusted comment: %s\n", trustedComment)...)
	buf = append(buf, base64.StdEncoding.EncodeToString(global)...)
	buf = append(buf, '\n')
	return buf
}

// cliSnapshotDoc is the strict snapshot envelope for in-test signing.
type cliSnapshotDoc struct {
	Schema        int                      `json:"schema"`
	Channel       string                   `json:"channel"`
	Snapshot      int                      `json:"snapshot"`
	PublishedAt   string                   `json:"published_at"`
	Expires       string                   `json:"expires"`
	RevokedSHA256 []string                 `json:"revoked_sha256"`
	Artifacts     []store.RegistryArtifact `json:"artifacts"`
}

// signCLISnapshot marshals a schema-valid stable snapshot and signs it.
func signCLISnapshot(t *testing.T, key cliBundleKey, snapshotNum int, publishedAt, expires time.Time, artifacts ...store.RegistryArtifact) ([]byte, []byte) {
	t.Helper()
	docs := make([]store.RegistryArtifact, 0, len(artifacts))
	for _, a := range artifacts {
		if a.CPUFeatures == nil {
			a.CPUFeatures = []string{}
		}
		docs = append(docs, a)
	}
	doc := cliSnapshotDoc{
		Schema:        1,
		Channel:       store.ChannelStable,
		Snapshot:      snapshotNum,
		PublishedAt:   publishedAt.UTC().Format("2006-01-02T15:04:05Z"),
		Expires:       expires.UTC().Format("2006-01-02T15:04:05Z"),
		RevokedSHA256: []string{},
		Artifacts:     docs,
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal snapshot: %v", err)
	}
	return raw, key.sign(t, raw, "llm-manager CLI test snapshot")
}

// ---------------------------------------------------------------------------
// CLI round trip: engine export → cold target dir → engine import →
// engine list confirms the installed active engine.
// ---------------------------------------------------------------------------

func TestEngineExportImportCLI(t *testing.T) {
	ctx := context.Background()
	key := newCLIBundleKey(t)
	pubFile := key.publicKeyFile(t)
	executable := []byte("#!/bin/sh\n# fake llama-server CLI bundle test\nexit 0\n")
	archive := buildTarZstTest(t, map[string][]byte{"llama-server": executable})
	artifact := makeTestArtifact(archive, sha256Bytes(executable),
		[]string{"https://registry.example.invalid/engine.tar.zst"})
	now := time.Now().UTC()
	snapRaw, sigRaw := signCLISnapshot(t, key, 1, now.Add(-time.Hour), now.Add(24*time.Hour), artifact)

	// Exporter app: accept the signed snapshot (this also caches the
	// verified bytes under <IndexesCacheDir>/<channel>/), then export with
	// the local archive.
	appA := newTestApp(t)
	appA.Pubkeys = []string{pubFile}
	idx, err := appA.IndexClient()
	if err != nil {
		t.Fatalf("index client: %v", err)
	}
	if _, err := idx.VerifyAndCommit(ctx, store.ChannelStable, snapRaw, sigRaw); err != nil {
		t.Fatalf("verify+commit snapshot: %v", err)
	}

	bundlePath := filepath.Join(t.TempDir(), "bundle.tar.zst")
	archivePath := filepath.Join(t.TempDir(), "engine.tar.zst")
	if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
		t.Fatal(err)
	}

	appA.Stdout = &safeBuffer{}
	code := dispatchCLI(appA, "engine", "export",
		"--output", bundlePath, "--archive", archivePath, "--pubkey", pubFile, "--json")
	if code != 0 {
		t.Fatalf("engine export = %d, want 0; stderr: %s", code, appA.Stderr.(*safeBuffer).String())
	}
	var exportRow engineExportJSON
	if err := json.Unmarshal([]byte(appA.Stdout.(*safeBuffer).String()), &exportRow); err != nil {
		t.Fatalf("parse export JSON: %v (output: %s)", err, appA.Stdout.(*safeBuffer).String())
	}
	if exportRow.Channel != store.ChannelStable || exportRow.Snapshot != 1 {
		t.Fatalf("unexpected export row: %+v", exportRow)
	}
	if len(exportRow.Digests) != 1 || exportRow.Digests[0] != artifact.SHA256 {
		t.Fatalf("unexpected export digests: %+v", exportRow.Digests)
	}
	if fi, err := os.Stat(bundlePath); err != nil || fi.Size() == 0 {
		t.Fatalf("bundle file missing or empty: %v", err)
	}

	// Importer app: a COLD XDG target directory. The bundle's URLs point
	// at an unreachable host — a successful import proves zero network I/O
	// was needed.
	appB := newTestApp(t)
	appB.Stdout = &safeBuffer{}
	code = dispatchCLI(appB, "engine", "import", bundlePath, "--activate", "--pubkey", pubFile, "--json")
	if code != 0 {
		t.Fatalf("engine import = %d, want 0; stderr: %s", code, appB.Stderr.(*safeBuffer).String())
	}
	var importRow engineImportJSON
	if err := json.Unmarshal([]byte(appB.Stdout.(*safeBuffer).String()), &importRow); err != nil {
		t.Fatalf("parse import JSON: %v (output: %s)", err, appB.Stdout.(*safeBuffer).String())
	}
	if importRow.Channel != store.ChannelStable || importRow.Snapshot != 1 || len(importRow.Installed) != 1 {
		t.Fatalf("unexpected import row: %+v", importRow)
	}
	if importRow.Installed[0].Digest != artifact.SHA256 || importRow.Installed[0].Name != "llama.cpp" {
		t.Fatalf("unexpected installed row: %+v", importRow.Installed[0])
	}

	// engine list --json confirms the installed ACTIVE engine.
	appB.Stdout = &safeBuffer{}
	code = dispatchCLI(appB, "engine", "list", "--json")
	if code != 0 {
		t.Fatalf("engine list = %d, want 0; stderr: %s", code, appB.Stderr.(*safeBuffer).String())
	}
	var rows []engineListJSON
	if err := json.Unmarshal([]byte(appB.Stdout.(*safeBuffer).String()), &rows); err != nil {
		t.Fatalf("parse engine list JSON: %v (output: %s)", err, appB.Stdout.(*safeBuffer).String())
	}
	if len(rows) != 1 {
		t.Fatalf("engine list rows = %d, want 1", len(rows))
	}
	row := rows[0]
	if !row.Active || row.Name != "llama.cpp" || row.Variant != "cpu-generic" ||
		row.Digest != artifact.SHA256 || row.Version != "b13449-r1" || row.Revoked {
		t.Fatalf("unexpected engine list row: %+v", row)
	}

	// The immutable install path holds the verified executable.
	doc, err := appB.Stores().EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	install, ok := doc.Installs[artifact.SHA256]
	if !ok {
		t.Fatal("install record missing")
	}
	execPath := filepath.Join(install.InstallDir, "llama-server")
	got, err := os.ReadFile(execPath)
	if err != nil || string(got) != string(executable) {
		t.Fatalf("installed executable: %q, %v", got, err)
	}
}

// TestEngineExportRequiresOutput verifies the --output requirement.
func TestEngineExportRequiresOutput(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "engine", "export")
	if code == 0 {
		t.Fatal("engine export without --output = 0, want non-zero")
	}
}

// TestEngineImportRejectsCorruptedBundle verifies a corrupted bundle file
// is rejected loudly and leaves the inventory untouched.
func TestEngineImportRejectsCorruptedBundle(t *testing.T) {
	key := newCLIBundleKey(t)
	pubFile := key.publicKeyFile(t)
	executable := []byte("#!/bin/sh\n# fake\nexit 0\n")
	archive := buildTarZstTest(t, map[string][]byte{"llama-server": executable})
	artifact := makeTestArtifact(archive, sha256Bytes(executable),
		[]string{"https://registry.example.invalid/engine.tar.zst"})
	now := time.Now().UTC()
	snapRaw, sigRaw := signCLISnapshot(t, key, 1, now.Add(-time.Hour), now.Add(24*time.Hour), artifact)

	appA := newTestApp(t)
	appA.Pubkeys = []string{pubFile}
	idx, err := appA.IndexClient()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := idx.VerifyAndCommit(context.Background(), store.ChannelStable, snapRaw, sigRaw); err != nil {
		t.Fatal(err)
	}
	bundlePath := filepath.Join(t.TempDir(), "bundle.tar.zst")
	archivePath := filepath.Join(t.TempDir(), "engine.tar.zst")
	if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
		t.Fatal(err)
	}
	appA.Stdout = &safeBuffer{}
	if code := dispatchCLI(appA, "engine", "export", "--output", bundlePath, "--archive", archivePath); code != 0 {
		t.Fatalf("engine export = %d; stderr: %s", code, appA.Stderr.(*safeBuffer).String())
	}

	// Corrupt the middle of the bundle: zstd/tar decoding must fail.
	data, err := os.ReadFile(bundlePath)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)/2] ^= 0xff
	if err := os.WriteFile(bundlePath, data, 0o644); err != nil {
		t.Fatal(err)
	}

	appB := newTestApp(t)
	appB.Stdout = &safeBuffer{}
	code := dispatchCLI(appB, "engine", "import", bundlePath, "--pubkey", pubFile)
	if code == 0 {
		t.Fatal("engine import of a corrupted bundle = 0, want non-zero")
	}
	doc, err := appB.Stores().EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(doc.Installs) != 0 || len(doc.Pointers) != 0 {
		t.Fatalf("a rejected import must leave engineInventory untouched: %+v", doc)
	}
}
