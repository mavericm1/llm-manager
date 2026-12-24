package main

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

var (
	sharedCLIProbersMu sync.Mutex
	sharedCLIProbers   = map[string]*hwdetect.Prober{}
)

func testCLIProber() *hwdetect.Prober {
	path := os.Getenv("PATH")
	sharedCLIProbersMu.Lock()
	defer sharedCLIProbersMu.Unlock()
	p, ok := sharedCLIProbers[path]
	if !ok {
		p = &hwdetect.Prober{CacheTTL: time.Hour}
		sharedCLIProbers[path] = p
	}
	return p
}

// ---------------------------------------------------------------------------
// Test App wiring.
// ---------------------------------------------------------------------------

// safeBuffer is a goroutine-safe bytes.Buffer for capturing CLI output that
// a command writes from another goroutine while the test reads it.
type safeBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *safeBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *safeBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// newTestApp builds an App isolated under a temp root with loopback HTTP
// permitted (for the local fixture servers) and captured output. The
// config/aliases load from the empty temp root yields the defaults.
func newTestApp(t *testing.T) *App {
	t.Helper()
	root := t.TempDir()
	app := &App{
		Paths:                 config.PathsFromRoot(root),
		Stdout:                &safeBuffer{},
		Stderr:                &safeBuffer{},
		Stdin:                 strings.NewReader(""),
		Version:               "test",
		Commit:                "test",
		Date:                  "test",
		AllowInsecureLoopback: true,
		DisableEmbeddedKeys:   true,
		prober:                testCLIProber(),
	}
	if err := app.loadConfig(); err != nil {
		t.Fatalf("load config: %v", err)
	}
	return app
}

// ---------------------------------------------------------------------------
// Registry snapshot fixtures.
// ---------------------------------------------------------------------------

const testCommit40 = "0123456789abcdef0123456789abcdef01234567"

// testHostOSArch returns the running test host's OS and normalized
// architecture ("aarch64" on arm64, else "x86_64"), so synthetic registry
// and recipe fixtures match the LIVE host probe on every CI runner
// (linux/x86_64 and darwin/arm64 alike).
func testHostOSArch() (string, string) {
	arch := "x86_64"
	if runtime.GOARCH == "arm64" {
		arch = "aarch64"
	}
	return runtime.GOOS, arch
}

// makeTestArtifact builds a schema-valid llama.cpp cpu-generic artifact for
// the given archive bytes and executable digest, targeting the CURRENT test
// host (the resolver rejects artifacts whose os/arch differ from the host
// probe). urls must be https (the frozen registry schema requires it);
// tests that need a local archive seed the store directly instead
// (seedEngineChannel).
func makeTestArtifact(archiveBytes []byte, executableDigest string, urls []string) store.RegistryArtifact {
	hostOS, hostArch := testHostOSArch()
	return store.RegistryArtifact{
		Name:             "llama.cpp",
		Variant:          "cpu-generic",
		UpstreamVersion:  "b13449",
		Commit:           testCommit40,
		RecipeRevision:   1,
		Mode:             store.ModeBuild,
		Adapter:          "llama-server",
		AdapterVersion:   1,
		Executable:       "llama-server",
		OS:               hostOS,
		Arch:             hostArch,
		Backend:          "cpu",
		Linkage:          "fully-static",
		CPUFeatures:      []string{},
		Formats:          []string{"gguf"},
		Features:         []string{"chat", "completions"},
		ArchiveFormat:    "tar.zst",
		ExecutablePath:   "llama-server",
		SHA256:           sha256Bytes(archiveBytes),
		Size:             int64(len(archiveBytes)),
		ExecutableSHA256: executableDigest,
		URLs:             urls,
		Provenance: store.ArtifactProvenance{
			RecipeSHA256:    strings.Repeat("a", 64),
			FlakeLockSHA256: strings.Repeat("b", 64),
			SBOMSHA256:      strings.Repeat("c", 64),
		},
	}
}

// serveRegistry serves a signed snapshot over an httptest registry at
// /<channel>/snapshot.json(.minisig) plus arbitrary extra file routes.
func serveRegistry(t *testing.T, channel string, rawIndex, rawSig []byte, extra map[string][]byte) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/"+channel+"/snapshot.json", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(rawIndex)
	})
	mux.HandleFunc("/"+channel+"/snapshot.json.minisig", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(rawSig)
	})
	for path, body := range extra {
		body := body
		mux.HandleFunc(path, func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write(body)
		})
	}
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

// ---------------------------------------------------------------------------
// Archive builder (tar.zst) for the local engine-install fixtures.
// ---------------------------------------------------------------------------

func buildTarZstTest(t *testing.T, entries map[string][]byte) []byte {
	t.Helper()
	var tarBuf bytes.Buffer
	tw := tar.NewWriter(&tarBuf)
	for name, body := range entries {
		hdr := &tar.Header{
			Name:     name,
			Mode:     0o755,
			Typeflag: tar.TypeReg,
			Size:     int64(len(body)),
		}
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
	var zBuf bytes.Buffer
	zw, err := zstd.NewWriter(&zBuf)
	if err != nil {
		t.Fatalf("zstd NewWriter: %v", err)
	}
	if _, err := zw.Write(tarBuf.Bytes()); err != nil {
		t.Fatalf("zstd Write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zstd Close: %v", err)
	}
	return zBuf.Bytes()
}

// serveArchives serves several paths over one httptest server.
func serveArchives(t *testing.T, bodies map[string][]byte) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	for path, body := range bodies {
		body := body
		mux.HandleFunc(path, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write(body)
		})
	}
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

// ---------------------------------------------------------------------------
// Store seeding.
// ---------------------------------------------------------------------------

// seedEngineChannel persists a non-expired stable channel listing the given
// artifacts directly (bypassing the registry schema, exactly as the
// installer's own tests do) so engine install can fetch a local archive.
func seedEngineChannel(t *testing.T, app *App, artifacts ...store.RegistryArtifact) {
	t.Helper()
	err := app.Stores().EngineList().Update(context.Background(), func(doc *store.EngineListDoc) error {
		doc.Channels[store.ChannelStable] = store.ChannelState{
			LastSnapshot:       1,
			LastSHA256:         strings.Repeat("d", 64),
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

// seedHubModelSet publishes a hub-origin model set whose members point at a
// copy of ggufSrc under <data>/models/<org>/<repo>/<rev>, so a catalog entry
// referencing hf:<org>/<repo> resolves locally without any download.
func seedHubModelSet(t *testing.T, app *App, org, repo, rev, quant, ggufSrc string) store.ModelSet {
	t.Helper()
	data, err := os.ReadFile(ggufSrc)
	if err != nil {
		t.Fatalf("read model fixture: %v", err)
	}
	baseRel := filepath.Join("models", org, repo, rev)
	baseAbs := filepath.Join(app.Paths.DataHome(), baseRel)
	if err := os.MkdirAll(baseAbs, 0o755); err != nil {
		t.Fatalf("mkdir model base: %v", err)
	}
	basename := filepath.Base(ggufSrc)
	if err := os.WriteFile(filepath.Join(baseAbs, basename), data, 0o644); err != nil {
		t.Fatalf("write model copy: %v", err)
	}
	members := []store.FileMember{{
		Role:         "model",
		RelativePath: basename,
		Size:         int64(len(data)),
		SHA256:       sha256Bytes(data),
	}}
	setDigest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("compute set digest: %v", err)
	}
	set := store.ModelSet{
		SetDigest: setDigest,
		Source:    "hf:" + org + "/" + repo,
		Org:       org,
		Repo:      repo,
		Revision:  rev,
		Quant:     quant,
		Format:    "gguf",
		Origin:    store.OriginHub,
		BaseDir:   baseRel,
		Members:   members,
		Metadata: store.GGUFMetadata{
			Architecture:  "llama",
			QuantType:     "F32",
			ContextLength: 512,
		},
		CreatedAt: time.Now().UTC().Format(time.RFC3339),
	}
	err = app.Stores().ModelInventory().Update(context.Background(), func(doc *store.ModelInventoryDoc) error {
		doc.Sets[set.SetDigest] = set
		return nil
	})
	if err != nil {
		t.Fatalf("seed modelInventory: %v", err)
	}
	return set
}

// seedEngineInstall records an already-installed engine for the real binary
// at binPath: it creates the immutable install directory, copies the binary
// in, and writes the engineInventory install record. ResolveExecutable then
// verifies the on-disk digest, so serve can select it as an installed
// (synthetic) candidate without any registry.
func seedEngineInstall(t *testing.T, app *App, binPath string) store.EngineInstall {
	t.Helper()
	execDigest := sha256File(t, binPath)
	digest := sha256Bytes([]byte("test-engine-install-digest"))
	installDir, err := app.Paths.EngineInstallDir("llama.cpp", "cpu-generic", "b13449-r1", digest)
	if err != nil {
		t.Fatalf("engine install dir: %v", err)
	}
	if err := os.MkdirAll(installDir, 0o755); err != nil {
		t.Fatalf("mkdir install dir: %v", err)
	}
	data, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatalf("read engine binary: %v", err)
	}
	if err := os.WriteFile(filepath.Join(installDir, "llama-server"), data, 0o755); err != nil {
		t.Fatalf("write engine binary: %v", err)
	}
	install := store.EngineInstall{
		Digest:           digest,
		ExecutableSHA256: execDigest,
		Name:             "llama.cpp",
		Variant:          "cpu-generic",
		Version:          "b13449-r1",
		UpstreamVersion:  "b13449",
		Commit:           testCommit40,
		RecipeRevision:   1,
		Adapter:          "llama-server",
		AdapterVersion:   1,
		Executable:       "llama-server",
		InstallDir:       installDir,
		Origin:           "registry",
		Linkage:          "fully-static",
		Backend:          "cpu",
		InstalledAt:      time.Now().UTC().Format(time.RFC3339),
	}
	err = app.Stores().EngineInventory().Update(context.Background(), func(doc *store.EngineInventoryDoc) error {
		doc.Installs[digest] = install
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		doc.Pointers["llama.cpp/cpu-generic"] = store.EnginePointer{
			ActiveDigest:        digest,
			LastKnownGoodDigest: digest,
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineInventory: %v", err)
	}
	return install
}

// ---------------------------------------------------------------------------
// Real llama-server discovery (gitignored build output; absent in the Nix
// check sandbox, where the real tests skip cleanly).
// ---------------------------------------------------------------------------

func findRealLlamaServerTest() string {
	candidates := []string{
		"../../build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server",
		"../../build/out/llama.cpp/cpu-generic/b13449-r1/llama-server",
	}
	for _, rel := range candidates {
		abs, err := filepath.Abs(rel)
		if err != nil {
			continue
		}
		st, err := os.Stat(abs)
		if err != nil || st.IsDir() || st.Mode()&0o111 == 0 {
			continue
		}
		return abs
	}
	return ""
}

func realModelFixture(t *testing.T) string {
	t.Helper()
	p, err := filepath.Abs("../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatalf("resolve model fixture: %v", err)
	}
	if _, err := os.Stat(p); err != nil {
		t.Fatalf("model fixture missing (testdata is tracked in git): %v", err)
	}
	return p
}

// ---------------------------------------------------------------------------
// Hashing helpers.
// ---------------------------------------------------------------------------

func sha256Bytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func sha256File(t *testing.T, path string) string {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		t.Fatalf("hash %s: %v", path, err)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// dispatchCLI runs the CLI dispatcher with variadic arguments, for tests
// that drive a subcommand directly.
func dispatchCLI(app *App, args ...string) int {
	return dispatch(app, args)
}

// mustModelManager builds the model manager or fails the test.
func mustModelManager(t *testing.T, app *App) *modelstore.Manager {
	t.Helper()
	m, err := app.ModelManager()
	if err != nil {
		t.Fatalf("model manager: %v", err)
	}
	return m
}
