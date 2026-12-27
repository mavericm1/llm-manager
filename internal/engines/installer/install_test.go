package installer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Shared test harness.
// ---------------------------------------------------------------------------

const (
	testCommit     = "0123456789abcdef0123456789abcdef01234567"
	testDigestHex  = "ab"
	testRecipeHex  = "cd"
	testSbomHex    = "ef"
)

// fakeExecutable is the executable content inside the test archives.
var fakeExecutable = []byte("#!/bin/sh\n# fake llama-server for 1H tests\nexit 0\n")

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// testInstaller builds an Installer over an isolated root layout.
func testInstaller(t *testing.T) (*Installer, config.Paths) {
	t.Helper()
	paths := config.PathsFromRoot(t.TempDir())
	stores := store.NewManager(paths)
	inst := &Installer{
		Paths:     paths,
		Stores:    stores,
		Index:     &index.Client{Paths: paths, Stores: stores},
		Downloads: &download.Client{AllowInsecureLoopback: true, MaxRetries: -1, BaseBackoff: time.Millisecond, MaxBackoff: 2 * time.Millisecond},
	}
	return inst, paths
}

// archiveServer serves archive bytes at two URLs; the primary can be made
// to fail so the mirror-fallback path is exercised.
type archiveServer struct {
	mu       sync.Mutex
	hits     int
	primary  int // HTTP status for the primary URL (200 or 500)
	body     []byte
	server   *httptest.Server
	primaryU string
	mirrorU  string
}

func newArchiveServer(t *testing.T, body []byte, primaryStatus int) *archiveServer {
	t.Helper()
	s := &archiveServer{primary: primaryStatus, body: body}
	mux := http.NewServeMux()
	handle := func(status int) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			s.mu.Lock()
			s.hits++
			s.mu.Unlock()
			if status != http.StatusOK {
				http.Error(w, "boom", status)
				return
			}
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write(body)
		}
	}
	mux.HandleFunc("/primary", handle(primaryStatus))
	mux.HandleFunc("/mirror", handle(http.StatusOK))
	s.server = httptest.NewServer(mux)
	t.Cleanup(s.server.Close)
	s.primaryU = s.server.URL + "/primary"
	s.mirrorU = s.server.URL + "/mirror"
	return s
}

func (s *archiveServer) hitCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.hits
}

func (s *archiveServer) resetHits() {
	s.mu.Lock()
	s.hits = 0
	s.mu.Unlock()
}

// makeArtifact builds a registry artifact for the given archive bytes and
// executable digest.
func makeArtifact(archiveBytes []byte, executableDigest string, urls []string, version string, revision int, format string, executablePath string) store.RegistryArtifact {
	return store.RegistryArtifact{
		Name:              "llama.cpp",
		Variant:           "cpu-generic",
		UpstreamVersion:   version,
		Commit:            testCommit,
		RecipeRevision:    revision,
		Mode:              store.ModePrebuilt,
		Adapter:           "llama-server",
		AdapterVersion:    1,
		Executable:        filepath.Base(executablePath),
		OS:                "linux",
		Arch:              "x86_64",
		Backend:           "cpu",
		Linkage:           "fully-static",
		Formats:           []string{"gguf"},
		Features:          []string{"chat"},
		ArchiveFormat:     format,
		ExecutablePath:    executablePath,
		SHA256:            sha256Hex(archiveBytes),
		Size:              int64(len(archiveBytes)),
		ExecutableSHA256:  executableDigest,
		URLs:              urls,
		Provenance: store.ArtifactProvenance{
			RecipeSHA256: strings.Repeat(testRecipeHex, 32),
			SBOMSHA256:   strings.Repeat(testSbomHex, 32),
		},
	}
}

// seedStableChannel persists a non-expired stable channel state listing
// the given artifacts.
func seedStableChannel(ctx context.Context, t *testing.T, stores *store.Manager, revoked []string, artifacts ...store.RegistryArtifact) {
	t.Helper()
	err := stores.EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		doc.Channels[store.ChannelStable] = store.ChannelState{
			LastSnapshot:       1,
			LastSHA256:         strings.Repeat(testDigestHex, 32),
			KnownRevokedSHA256: revoked,
			PublishedAt:        time.Now().UTC().Add(-time.Hour).Format(time.RFC3339),
			Expires:            time.Now().UTC().Add(24 * time.Hour).Format(time.RFC3339),
			SnapshotVerifiedAt: time.Now().UTC().Format(time.RFC3339),
			Artifacts:          artifacts,
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineList: %v", err)
	}
}

// stagingDirsLeft returns any leftover .staging-* directories under
// engines/ (must be zero after any Install outcome).
func stagingDirsLeft(t *testing.T, paths config.Paths) []string {
	t.Helper()
	entries, err := os.ReadDir(paths.EnginesDir())
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		t.Fatalf("read engines dir: %v", err)
	}
	var out []string
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".staging-") {
			out = append(out, e.Name())
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// Full Install integration over httptest (mirror fallback).
// ---------------------------------------------------------------------------

func TestInstallTarZstIntegrationWithMirrorFallback(t *testing.T) {
	ctx := context.Background()
	archive := buildTarZst(t, []tarEntry{
		{name: "llama-server", body: fakeExecutable, mode: 0o755},
		{name: "LICENSE", body: []byte("MIT"), mode: 0o644},
	})
	srv := newArchiveServer(t, archive, http.StatusInternalServerError)
	artifact := makeArtifact(archive, sha256Hex(fakeExecutable), []string{srv.primaryU, srv.mirrorU}, "b13449", 1, FormatTarZst, "llama-server")

	inst, paths := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)

	rec, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable})
	if err != nil {
		t.Fatalf("Install: %v", err)
	}
	// The primary failed once; the mirror served the bytes.
	if srv.hitCount() < 2 {
		t.Fatalf("expected mirror fallback (hits=%d)", srv.hitCount())
	}
	// Immutable directory layout: engines/<name>/<variant>/<version>/<sha>/.
	wantDir, err := paths.EngineInstallDir("llama.cpp", "cpu-generic", "b13449-r1", artifact.SHA256)
	if err != nil {
		t.Fatal(err)
	}
	if rec.InstallDir != wantDir {
		t.Fatalf("install dir = %q, want %q", rec.InstallDir, wantDir)
	}
	execPath := filepath.Join(wantDir, "llama-server")
	got, err := os.ReadFile(execPath)
	if err != nil || !bytesEqual(got, fakeExecutable) {
		t.Fatalf("executable content: %q, %v", got, err)
	}
	fi, err := os.Stat(execPath)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o755 {
		t.Fatalf("executable mode = %o, want 755", fi.Mode().Perm())
	}
	if _, err := os.Stat(filepath.Join(wantDir, "LICENSE")); err != nil {
		t.Fatalf("LICENSE missing: %v", err)
	}
	// engineInventory.json: install record + first install activates.
	doc, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	stored, ok := doc.Installs[artifact.SHA256]
	if !ok {
		t.Fatal("install record missing from engineInventory")
	}
	if stored.ExecutableSHA256 != artifact.ExecutableSHA256 || stored.Version != "b13449-r1" || stored.Origin != store.OriginRegistry {
		t.Fatalf("unexpected install record: %+v", stored)
	}
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != artifact.SHA256 {
		t.Fatalf("first install must activate: pointer = %+v", ptr)
	}
	// No staging leftovers, no downloaded archive left behind.
	if left := stagingDirsLeft(t, paths); len(left) > 0 {
		t.Fatalf("staging dirs left: %v", left)
	}
	matches, _ := filepath.Glob(filepath.Join(paths.DownloadsCacheDir(), "engine-*"))
	if len(matches) > 0 {
		t.Fatalf("downloaded archive left behind: %v", matches)
	}

	// Idempotent second Install: 0 HTTP calls, same record.
	srv.resetHits()
	rec2, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable})
	if err != nil {
		t.Fatalf("second Install: %v", err)
	}
	if srv.hitCount() != 0 {
		t.Fatalf("idempotent install made %d HTTP calls", srv.hitCount())
	}
	if rec2.Digest != rec.Digest || rec2.InstallDir != rec.InstallDir {
		t.Fatalf("second install returned a different record: %+v vs %+v", rec2, rec)
	}
}

func TestInstallRawFormat(t *testing.T) {
	ctx := context.Background()
	srv := newArchiveServer(t, fakeExecutable, http.StatusOK)
	artifact := makeArtifact(fakeExecutable, sha256Hex(fakeExecutable), []string{srv.mirrorU}, "b13450", 2, FormatRaw, "llama-server")

	inst, paths := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)

	rec, err := inst.Install(ctx, artifact, InstallOptions{})
	if err != nil {
		t.Fatalf("Install raw: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(rec.InstallDir, "llama-server"))
	if err != nil || !bytesEqual(got, fakeExecutable) {
		t.Fatalf("raw executable: %q, %v", got, err)
	}
	if left := stagingDirsLeft(t, paths); len(left) > 0 {
		t.Fatalf("staging dirs left: %v", left)
	}
}

func TestInstallZipFormat(t *testing.T) {
	ctx := context.Background()
	archive := buildZip(t, map[string]string{"llama-server": string(fakeExecutable)})
	srv := newArchiveServer(t, archive, http.StatusOK)
	artifact := makeArtifact(archive, sha256Hex(fakeExecutable), []string{srv.mirrorU}, "b13451", 1, FormatZip, "llama-server")

	inst, _ := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)
	if _, err := inst.Install(ctx, artifact, InstallOptions{}); err != nil {
		t.Fatalf("Install zip: %v", err)
	}
}

// ---------------------------------------------------------------------------
// Trust & integrity gates.
// ---------------------------------------------------------------------------

func TestInstallRefusesRevokedArchiveDigest(t *testing.T) {
	ctx := context.Background()
	archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: fakeExecutable, mode: 0o755}})
	srv := newArchiveServer(t, archive, http.StatusOK)
	artifact := makeArtifact(archive, sha256Hex(fakeExecutable), []string{srv.mirrorU}, "b13449", 1, FormatTarZst, "llama-server")

	inst, _ := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, []string{artifact.SHA256}, artifact)

	_, err := inst.Install(ctx, artifact, InstallOptions{})
	if !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("expected ErrArtifactRevoked, got %v", err)
	}
	if srv.hitCount() != 0 {
		t.Fatalf("revoked install must not download (hits=%d)", srv.hitCount())
	}
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	if len(doc.Installs) != 0 {
		t.Fatalf("inventory must stay clean: %+v", doc.Installs)
	}
}

func TestInstallRefusesRevokedExecutableDigest(t *testing.T) {
	ctx := context.Background()
	archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: fakeExecutable, mode: 0o755}})
	srv := newArchiveServer(t, archive, http.StatusOK)
	artifact := makeArtifact(archive, sha256Hex(fakeExecutable), []string{srv.mirrorU}, "b13449", 1, FormatTarZst, "llama-server")

	inst, _ := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, []string{artifact.ExecutableSHA256}, artifact)

	_, err := inst.Install(ctx, artifact, InstallOptions{})
	if !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("expected ErrArtifactRevoked, got %v", err)
	}
}

func TestInstallRefusesExpiredIndex(t *testing.T) {
	ctx := context.Background()
	archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: fakeExecutable, mode: 0o755}})
	srv := newArchiveServer(t, archive, http.StatusOK)
	artifact := makeArtifact(archive, sha256Hex(fakeExecutable), []string{srv.mirrorU}, "b13449", 1, FormatTarZst, "llama-server")

	inst, _ := testInstaller(t)
	// Persist an EXPIRED channel state.
	err := inst.Stores.EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		doc.Channels[store.ChannelStable] = store.ChannelState{
			LastSnapshot: 1,
			LastSHA256:   strings.Repeat(testDigestHex, 32),
			Expires:      time.Now().UTC().Add(-time.Hour).Format(time.RFC3339),
			Artifacts:    []store.RegistryArtifact{artifact},
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = inst.Install(ctx, artifact, InstallOptions{})
	if !errors.Is(err, ErrIndexExpired) {
		t.Fatalf("expected ErrIndexExpired, got %v", err)
	}
	if srv.hitCount() != 0 {
		t.Fatalf("expired index must not download (hits=%d)", srv.hitCount())
	}
	// SkipFreshnessCheck bypasses the gate (explicit operator override).
	if _, err := inst.Install(ctx, artifact, InstallOptions{SkipFreshnessCheck: true}); err != nil {
		t.Fatalf("Install with SkipFreshnessCheck: %v", err)
	}
}

func TestInstallRefusesMissingIndex(t *testing.T) {
	ctx := context.Background()
	archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: fakeExecutable, mode: 0o755}})
	artifact := makeArtifact(archive, sha256Hex(fakeExecutable), []string{"http://127.0.0.1:1/a.tar.zst"}, "b13449", 1, FormatTarZst, "llama-server")
	inst, _ := testInstaller(t) // no channel state at all → stale view
	_, err := inst.Install(ctx, artifact, InstallOptions{})
	if !errors.Is(err, ErrIndexExpired) {
		t.Fatalf("expected ErrIndexExpired for missing index, got %v", err)
	}
}

func TestInstallTamperedExecutableRefused(t *testing.T) {
	ctx := context.Background()
	// The archive is valid and its own SHA-256 matches the artifact, but
	// the executable inside does NOT hash to artifact.ExecutableSHA256.
	archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: []byte("TAMPERED"), mode: 0o755}})
	srv := newArchiveServer(t, archive, http.StatusOK)
	artifact := makeArtifact(archive, sha256Hex(fakeExecutable), []string{srv.mirrorU}, "b13449", 1, FormatTarZst, "llama-server")

	inst, paths := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)

	_, err := inst.Install(ctx, artifact, InstallOptions{})
	if !errors.Is(err, ErrExecutableDigestMismatch) {
		t.Fatalf("expected ErrExecutableDigestMismatch, got %v", err)
	}
	// Staging dir cleaned, inventory clean, install dir never published.
	if left := stagingDirsLeft(t, paths); len(left) > 0 {
		t.Fatalf("staging dirs left after tamper: %v", left)
	}
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	if len(doc.Installs) != 0 || len(doc.Pointers) != 0 {
		t.Fatalf("inventory must stay clean after tamper: %+v %+v", doc.Installs, doc.Pointers)
	}
	entries, _ := os.ReadDir(paths.EnginesDir())
	for _, e := range entries {
		t.Fatalf("engines dir must hold no published install: %s", e.Name())
	}
}

func TestInstallValidationRejectsBadArtifacts(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	bad := makeArtifact([]byte("x"), strings.Repeat(testDigestHex, 32), []string{"http://127.0.0.1:1/a"}, "v", 1, FormatTarZst, "llama-server")
	bad.SHA256 = "NOT-A-DIGEST"
	if _, err := inst.Install(ctx, bad, InstallOptions{SkipFreshnessCheck: true}); err == nil {
		t.Fatal("expected validation error for malformed digest")
	}
}

func bytesEqual(a, b []byte) bool {
	return string(a) == string(b)
}

func TestSeppiaCUDAExtractionLimits(t *testing.T) {
	// v0.8.6 cu128 bundles bin/seppia, cuBLAS Lt, cuDART and two notices.
	const expanded = 1_398_242_992 + 751_775_824 + 728_800 + 6_590 + 13_286
	artifact := store.RegistryArtifact{Name: "seppia", Backend: "cuda", Linkage: store.LinkagePrebuiltUpstream, Size: 1_249_774_423}
	var in Installer
	limits := in.extractionLimits(artifact).withDefaults()
	if limits.MaxTotalBytes < expanded || limits.MaxTotalBytes > 3<<30 {
		t.Fatalf("Seppia v0.8.6 expands to %d bytes, got total limit %d", expanded, limits.MaxTotalBytes)
	}
	if limits.MaxFileBytes != DefaultMaxFileBytes || limits.MaxEntries != DefaultMaxEntries {
		t.Fatalf("unexpected per-entry limits: %+v", limits)
	}
	other := artifact
	other.Name = "llama.cpp"
	if got := in.extractionLimits(other).withDefaults().MaxTotalBytes; got != DefaultMaxTotalBytes {
		t.Fatalf("unrelated archive got total limit %d", got)
	}
	oversized := artifact
	oversized.Size = DefaultMaxTotalBytes + 1
	if got := in.extractionLimits(oversized).withDefaults().MaxTotalBytes; got >= oversized.Size {
		t.Fatalf("oversized compressed archive allowed by limit %d", got)
	}
	in.Limits.MaxTotalBytes = 1 << 30
	if got := in.extractionLimits(artifact).MaxTotalBytes; got != in.Limits.MaxTotalBytes {
		t.Fatalf("explicit total limit overridden with %d", got)
	}
}
