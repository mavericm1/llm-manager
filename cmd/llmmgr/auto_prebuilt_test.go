package main

import (
	"bytes"
	"context"
	"encoding/pem"
	"fmt"
	workloads "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/tui"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	// The module-root package carries the embedded recipe catalog
	// (//go:embed recipes/*/*.toml): the selector tests drive the REAL
	// embedded catalog against synthetic host snapshots.
	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file is the cold-start auto-install gate: when `llmmgr run` resolves
// a workload on a host with NO installed engine and NO signed-registry
// candidates, the manager selects the best mode = "prebuilt" recipe from
// the embedded catalog, verifies and installs it through the exact verified
// InstallFromPrebuiltRecipeFS path, and resolves the resulting executable —
// ONE command, ZERO checkout, ZERO registry (ARCHITECTURE.md §1/§4
// prebuilt-first policy).
//
// The six tests prove every cold-start invariant:
//
//  1. TestColdStartAutoInstallOneCommand — the one-command journey: a cold
//     store (empty engineInventory & engineList, zero pubkeys) downloads the
//     pinned asset over HTTPS (httptest TLS + SSL_CERT_FILE), verifies the
//     SHA-256, installs & activates it, returns a spawn-ready
//     adapters.EngineRef{Origin: "prebuilt-upstream"} — and the SECOND
//     ResolveWorkload makes ZERO further HTTP requests (the installed engine
//     is selected from the local inventory).
//  2. TestServeNeverAutoInstallsOnColdStart — serve's AllowAcquire=false
//     safety: the same cold store makes ZERO HTTP requests and fails cleanly
//     without installing anything (the router NEVER downloads).
//  3. TestSafetensorsFormatSelectsMistralRS — the model format restricts
//     selection: a safetensors model skips the GGUF-only llama.cpp recipe and
//     picks mistral.rs (which carries safetensors).
//  4. TestExplicitEngineFilterStrictNoSilentFallback — an explicit --engine
//     restricts STRICTLY: llamAmpere is picked on a synthetic SM86 host and
//     cleanly rejected on SM89 WITHOUT silently falling back to llama.cpp
//     (whose prebuilt-cuda12 DOES cover SM 89).
//  5. TestRevocationAndPinProtectionBlockAutoInstall — a stage-"policy"
//     rejection containing "revoked" or "pinned" blocks the auto-install, so
//     revocations and pins are NEVER bypassed.
//  6. TestGPULayersBackendConstraint — --gpu-layers 0 picks the CPU recipe
//     even on a CUDA host, and a non-zero --gpu-layers requires a GPU
//     (cuda/vulkan) backend.

// ---------------------------------------------------------------------------
// Fixtures: HTTPS asset server + synthetic recipe catalog.
// ---------------------------------------------------------------------------

// autoInstallTLS starts an httptest TLS server serving the given routes
// (path → asset bytes), counts every request per path, and trusts the
// server certificate for THIS test via SSL_CERT_FILE.
//
// The recipe URLs must be https:// (recipe validation requires it), so the
// fixture is a TLS server. The default http.Client (download.Client with a
// nil HTTPClient → http.DefaultTransport) loads the system root pool
// honoring SSL_CERT_FILE (crypto/x509 loads it once per process, lazily on
// the first server-verification handshake). Every httptest.NewTLSServer
// presents the SAME self-signed testcert (SAN IP 127.0.0.1), and this test
// file sorts first alphabetically, so the pool is first loaded here with the
// trusted test certificate. The proxy environment variables are cleared so
// the transfer dials the loopback server directly.
func autoInstallTLS(t *testing.T, routes map[string][]byte) (*httptest.Server, func(path string) int) {
	t.Helper()
	var mu sync.Mutex
	counts := map[string]int{}
	mux := http.NewServeMux()
	for p, body := range routes {
		p, body := p, body
		mux.HandleFunc(p, func(w http.ResponseWriter, _ *http.Request) {
			mu.Lock()
			counts[p]++
			mu.Unlock()
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write(body)
		})
	}
	srv := httptest.NewTLSServer(mux)
	t.Cleanup(srv.Close)

	for _, key := range []string{"HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"} {
		t.Setenv(key, "")
	}
	certPath := filepath.Join(t.TempDir(), "test-ca.pem")
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: srv.Certificate().Raw})
	if err := os.WriteFile(certPath, certPEM, 0o600); err != nil {
		t.Fatalf("write test CA: %v", err)
	}
	t.Setenv("SSL_CERT_FILE", certPath)

	return srv, func(path string) int {
		mu.Lock()
		defer mu.Unlock()
		return counts[path]
	}
}

// autoInstallRecipe describes one synthetic mode = "prebuilt" recipe for the
// cold-start catalog fixtures. Every fixture uses linkage = "fully-static"
// (no glibc floor): applyNixOSCompat is a NO-OP for fully-static linkage on
// EVERY host, so the fixtures stay hermetic (the nix dev shell has stub-ld +
// patchelf/readelf, and readelf would fail on a non-ELF fake executable).
type autoInstallRecipe struct {
	// Dir is the catalog directory name under recipes/ (the engine NAME
	// comes from source.toml, not the directory).
	Dir string
	// Name is the engine family name (source.toml).
	Name string
	// Variant is the variant slug (the TOML file stem).
	Variant string
	// Backend is "cpu", "cuda" or "vulkan".
	Backend string
	// Formats is the compatibility format list.
	Formats []string
	// URL is the https asset URL.
	URL string
	// Archive is the tar.zst asset bytes.
	Archive []byte
	// ExecBytes is the executable file content (pinned by digest).
	ExecBytes []byte
	// ExecPath is the executable path inside the archive.
	ExecPath string
	// Adapter is the [package] adapter name.
	Adapter string
	// Upstream is the pinned upstream version.
	Upstream string
}

// autoInstallSourceTOML renders the shared source.toml of one catalog
// family (schema v1: https repo, full 40-hex commit, upstream version).
func autoInstallSourceTOML(r autoInstallRecipe) string {
	return fmt.Sprintf(`schema = 1
name = %q

[source]
repo = "https://github.com/example/%s.git"
commit = %q
upstream_version = %q
submodules = []
dep = []
`, r.Name, r.Dir, testCommit40, r.Upstream)
}

// autoInstallVariantTOML renders one mode = "prebuilt" variant TOML: the
// pinned https asset, the fully-static linkage (no glibc floor) and the
// SPDX upstream license. The compatibility os/arch target the CURRENT test
// host (testHostOSArch): the cold-start tests resolve against the LIVE host
// probe, so the fixture recipe must fit linux/x86_64 AND darwin/arm64
// runners alike (fully-static linkage carries no glibc floor on either).
func autoInstallVariantTOML(r autoInstallRecipe) string {
	hostOS, hostArch := testHostOSArch()
	formats := make([]string, len(r.Formats))
	for i, f := range r.Formats {
		formats[i] = fmt.Sprintf("%q", f)
	}
	return fmt.Sprintf(`revision = 1
variant = %q
mode = "prebuilt"
patches = []

[prebuilt]
urls = [%q]
sha256 = %q
archive_format = "tar.zst"
executable_path = %q
executable_sha256 = %q

[compatibility]
os = %q
arch = %q
backend = %q
cpu_features = []
linkage = "fully-static"
formats = [%s]

[package]
executable = %q
adapter = %q
adapter_version = 1
upstream_license = "MIT"
`, r.Variant, r.URL, sha256Bytes(r.Archive), r.ExecPath, sha256Bytes(r.ExecBytes),
		hostOS, hostArch, r.Backend, strings.Join(formats, ", "), filepath.Base(r.ExecPath), r.Adapter)
}

// writeAutoInstallCatalog materializes the synthetic recipe catalog under
// <root>/recipes/<dir>/{source.toml,<variant>.toml} and returns the root
// (usable as App.RecipesFS via os.DirFS with App.RecipesRoot = "recipes").
func writeAutoInstallCatalog(t *testing.T, recipes ...autoInstallRecipe) string {
	t.Helper()
	root := t.TempDir()
	writtenSource := map[string]bool{}
	for _, r := range recipes {
		if !strings.HasPrefix(r.URL, "https://") {
			t.Fatalf("test recipe %s/%s: the asset URL must be https (recipe validation requires it), got %q", r.Name, r.Variant, r.URL)
		}
		famDir := filepath.Join(root, "recipes", r.Dir)
		if err := os.MkdirAll(famDir, 0o755); err != nil {
			t.Fatalf("mkdir catalog family dir: %v", err)
		}
		if !writtenSource[r.Dir] {
			sourcePath := filepath.Join(famDir, "source.toml")
			if err := os.WriteFile(sourcePath, []byte(autoInstallSourceTOML(r)), 0o644); err != nil {
				t.Fatalf("write %s: %v", sourcePath, err)
			}
			writtenSource[r.Dir] = true
		}
		variantPath := filepath.Join(famDir, r.Variant+".toml")
		if err := os.WriteFile(variantPath, []byte(autoInstallVariantTOML(r)), 0o644); err != nil {
			t.Fatalf("write %s: %v", variantPath, err)
		}
	}
	return root
}

// newAutoInstallApp builds a test App wired to the synthetic catalog at
// catalogRoot (RecipesFS + RecipesRoot). Production leaves both at their
// zero values (the embedded catalog); tests inject the synthetic FS.
func newAutoInstallApp(t *testing.T, catalogRoot string) *App {
	t.Helper()
	app := newTestApp(t)
	app.RecipesFS = os.DirFS(catalogRoot)
	app.RecipesRoot = "recipes"
	return app
}

// seedSafetensorsModelSet publishes a safetensors-format model set whose
// member points at a synthetic file under <data>/models/<org>/<repo>/<rev>,
// so a catalog entry referencing it resolves locally without any download.
// (seedHubModelSet is gguf-only.)
func seedSafetensorsModelSet(t *testing.T, app *App, org, repo, rev string) store.ModelSet {
	t.Helper()
	data := []byte("synthetic safetensors model fixture for the cold-start tests\n")
	baseRel := filepath.Join("models", org, repo, rev)
	baseAbs := filepath.Join(app.Paths.DataHome(), baseRel)
	if err := os.MkdirAll(baseAbs, 0o755); err != nil {
		t.Fatalf("mkdir model base: %v", err)
	}
	basename := "model.safetensors"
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
		Quant:     "F32",
		Format:    "safetensors",
		Origin:    store.OriginHub,
		BaseDir:   baseRel,
		Members:   members,
		Metadata:  store.GGUFMetadata{Architecture: "llama", QuantType: "F32", ContextLength: 512},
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

// seedRevokedDigests persists a stable channel listing the given known
// revocations with ZERO artifacts (the registry itself stays cold; only the
// revocation list matters).
func seedRevokedDigests(t *testing.T, app *App, digests ...string) {
	t.Helper()
	err := app.Stores().EngineList().Update(context.Background(), func(doc *store.EngineListDoc) error {
		doc.Channels[store.ChannelStable] = store.ChannelState{
			LastSnapshot:       1,
			LastSHA256:         strings.Repeat("d", 64),
			KnownRevokedSHA256: digests,
			PublishedAt:        time.Now().UTC().Add(-time.Hour).Format(time.RFC3339),
			Expires:            time.Now().UTC().Add(24 * time.Hour).Format(time.RFC3339),
			SnapshotVerifiedAt: time.Now().UTC().Format(time.RFC3339),
			Artifacts:          []store.RegistryArtifact{},
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineList revocations: %v", err)
	}
}

// ---------------------------------------------------------------------------
// Test 1: the one-command cold-start journey.
// ---------------------------------------------------------------------------

func TestColdStartAutoInstallOneCommand(t *testing.T) {
	executable := []byte("#!/bin/sh\n# synthetic prebuilt engine (cold-start fixture)\nexit 0\n")
	archive := buildTarZstTest(t, map[string][]byte{"llama-server": executable})

	srv, requests := autoInstallTLS(t, map[string][]byte{"/llama-prebuilt-cpu.tar.zst": archive})
	catalogRoot := writeAutoInstallCatalog(t, autoInstallRecipe{
		Dir:       "llama-cpu",
		Name:      "llama.cpp",
		Variant:   "prebuilt-cpu",
		Backend:   "cpu",
		Formats:   []string{"gguf"},
		URL:       srv.URL + "/llama-prebuilt-cpu.tar.zst",
		Archive:   archive,
		ExecBytes: executable,
		ExecPath:  "llama-server",
		Adapter:   "llama-server",
		Upstream:  "b13465",
	})

	app := newAutoInstallApp(t, catalogRoot)
	set := seedHubModelSet(t, app, "acme", "tiny-gguf", "rev1", "F32", realModelFixture(t))
	ctx := context.Background()

	// First cold-start resolution: no engine, no registry → the embedded
	// catalog recipe is downloaded over HTTPS, SHA-256-verified, installed
	// and activated; the workload is spawn-ready.
	w, err := app.ResolveWorkload(ctx, workloadRequest{
		Set:          set,
		AllowAcquire: true,
		Explain:      true,
	})
	if err != nil {
		t.Fatalf("cold-start ResolveWorkload: %v\nstdout:\n%s\nstderr:\n%s", err,
			app.Stdout.(*safeBuffer).String(), app.Stderr.(*safeBuffer).String())
	}
	if got := requests("/llama-prebuilt-cpu.tar.zst"); got == 0 {
		t.Fatal("the cold start must download the pinned prebuilt asset over HTTPS")
	}
	if w.Engine.Origin != adapters.OriginPrebuiltUpstream {
		t.Errorf("engine origin = %q, want %q", w.Engine.Origin, adapters.OriginPrebuiltUpstream)
	}
	if w.Engine.Name != "llama.cpp" || w.Engine.Variant != "prebuilt-cpu" {
		t.Errorf("engine = %s/%s, want llama.cpp/prebuilt-cpu", w.Engine.Name, w.Engine.Variant)
	}
	if w.Engine.Backend != "cpu" {
		t.Errorf("engine backend = %q, want cpu", w.Engine.Backend)
	}
	if w.Engine.Adapter != "llama-server" || w.Engine.AdapterVersion != 1 {
		t.Errorf("engine adapter = %q/%d, want llama-server/1", w.Engine.Adapter, w.Engine.AdapterVersion)
	}
	if w.Engine.Version != "b13465-r1" {
		t.Errorf("engine version = %q, want b13465-r1", w.Engine.Version)
	}

	// engineInventory.json records the prebuilt-upstream install and the
	// active pointer.
	inv, err := app.Stores().EngineInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	if len(inv.Installs) != 1 {
		t.Fatalf("engineInventory holds %d installs, want 1", len(inv.Installs))
	}
	rec := inv.Installs[w.Engine.Digest]
	if rec.Origin != store.OriginPrebuiltUpstream {
		t.Errorf("install record origin = %q, want %q", rec.Origin, store.OriginPrebuiltUpstream)
	}
	if rec.Name != "llama.cpp" || rec.Variant != "prebuilt-cpu" {
		t.Errorf("install record = %s/%s, want llama.cpp/prebuilt-cpu", rec.Name, rec.Variant)
	}
	if ptr := inv.Pointers["llama.cpp/prebuilt-cpu"]; ptr.ActiveDigest != rec.Digest {
		t.Errorf("active pointer = %+v, want digest %s", ptr, rec.Digest)
	}

	// The installed executable carries the exact pinned bytes.
	got, err := os.ReadFile(w.Engine.ExecutablePath)
	if err != nil {
		t.Fatalf("read installed executable: %v", err)
	}
	if !bytes.Equal(got, executable) {
		t.Error("installed executable content differs from the pinned archive entry")
	}

	// The run log cites the auto-install and the explain report cites the
	// selected <name>/<variant> <version>.
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "auto-installing verified prebuilt engine llama.cpp/prebuilt-cpu") {
		t.Errorf("stdout must cite the auto-install, got:\n%s", out)
	}
	if !strings.Contains(out, "embedded prebuilt auto-install:") ||
		!strings.Contains(out, "selected: llama.cpp/prebuilt-cpu b13465-r1") {
		t.Errorf("explain report must cite the selected recipe, got:\n%s", out)
	}

	// Second resolution: the installed engine is selected from the local
	// inventory — ZERO further HTTP requests.
	before := requests("/llama-prebuilt-cpu.tar.zst")
	w2, err := app.ResolveWorkload(ctx, workloadRequest{Set: set, AllowAcquire: true})
	if err != nil {
		t.Fatalf("second ResolveWorkload: %v", err)
	}
	if w2.Engine.Digest != w.Engine.Digest {
		t.Errorf("second resolution digest = %s, want %s", w2.Engine.Digest, w.Engine.Digest)
	}
	if w2.Engine.Origin != adapters.OriginPrebuiltUpstream {
		t.Errorf("second resolution origin = %q, want %q", w2.Engine.Origin, adapters.OriginPrebuiltUpstream)
	}
	if after := requests("/llama-prebuilt-cpu.tar.zst"); after != before {
		t.Errorf("second ResolveWorkload made %d extra HTTP requests, want 0", after-before)
	}
}

// ---------------------------------------------------------------------------
// Test 2: serve NEVER auto-installs (AllowAcquire=false).
// ---------------------------------------------------------------------------

func TestServeNeverAutoInstallsOnColdStart(t *testing.T) {
	executable := []byte("#!/bin/sh\n# synthetic prebuilt engine (serve-safety fixture)\nexit 0\n")
	archive := buildTarZstTest(t, map[string][]byte{"llama-server": executable})

	srv, requests := autoInstallTLS(t, map[string][]byte{"/llama-prebuilt-cpu.tar.zst": archive})
	catalogRoot := writeAutoInstallCatalog(t, autoInstallRecipe{
		Dir:       "llama-cpu",
		Name:      "llama.cpp",
		Variant:   "prebuilt-cpu",
		Backend:   "cpu",
		Formats:   []string{"gguf"},
		URL:       srv.URL + "/llama-prebuilt-cpu.tar.zst",
		Archive:   archive,
		ExecBytes: executable,
		ExecPath:  "llama-server",
		Adapter:   "llama-server",
		Upstream:  "b13465",
	})

	app := newAutoInstallApp(t, catalogRoot)
	set := seedHubModelSet(t, app, "acme", "tiny-gguf", "rev1", "F32", realModelFixture(t))

	// serve's workload request carries AllowAcquire=false: the router must
	// NEVER download — it fails cleanly without installing anything.
	_, err := app.ResolveWorkload(context.Background(), workloadRequest{
		Set:          set,
		AllowAcquire: false,
	})
	if err == nil {
		t.Fatal("serve on a cold store must fail cleanly, got no error")
	}
	if !strings.Contains(err.Error(), "no compatible engine") {
		t.Errorf("serve failure must be the resolver no-fit error, got: %v", err)
	}
	if got := requests("/llama-prebuilt-cpu.tar.zst"); got != 0 {
		t.Errorf("serve made %d HTTP requests, want 0 (serve never downloads)", got)
	}
	inv, err := app.Stores().EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	if len(inv.Installs) != 0 {
		t.Errorf("serve installed %d engines, want 0", len(inv.Installs))
	}
}

// ---------------------------------------------------------------------------
// Test 3: the model format restricts selection (safetensors → mistral.rs).
// ---------------------------------------------------------------------------

func TestSafetensorsFormatSelectsMistralRS(t *testing.T) {
	mistralExecutable := []byte("#!/bin/sh\n# synthetic mistral.rs prebuilt\nexit 0\n")
	mistralArchive := buildTarZstTest(t, map[string][]byte{"mistralrs": mistralExecutable})
	llamaExecutable := []byte("#!/bin/sh\n# synthetic llama.cpp prebuilt (GGUF-only)\nexit 0\n")
	llamaArchive := buildTarZstTest(t, map[string][]byte{"llama-server": llamaExecutable})

	srv, requests := autoInstallTLS(t, map[string][]byte{
		"/mistralrs-prebuilt-cpu.tar.zst": mistralArchive,
		"/llama-prebuilt-cpu.tar.zst":     llamaArchive,
	})
	catalogRoot := writeAutoInstallCatalog(t,
		autoInstallRecipe{
			Dir: "llama-cpu", Name: "llama.cpp", Variant: "prebuilt-cpu",
			Backend: "cpu", Formats: []string{"gguf"},
			URL: srv.URL + "/llama-prebuilt-cpu.tar.zst", Archive: llamaArchive,
			ExecBytes: llamaExecutable, ExecPath: "llama-server", Adapter: "llama-server", Upstream: "b13465",
		},
		autoInstallRecipe{
			Dir: "mistral-cpu", Name: "mistral.rs", Variant: "prebuilt-cpu",
			Backend: "cpu", Formats: []string{"safetensors", "gguf"},
			URL: srv.URL + "/mistralrs-prebuilt-cpu.tar.zst", Archive: mistralArchive,
			ExecBytes: mistralExecutable, ExecPath: "mistralrs", Adapter: "mistralrs", Upstream: "v0.9.5",
		},
	)

	app := newAutoInstallApp(t, catalogRoot)
	set := seedSafetensorsModelSet(t, app, "acme", "tiny-safetensors", "rev1")

	w, err := app.ResolveWorkload(context.Background(), workloadRequest{Set: set, AllowAcquire: true})
	if err != nil {
		t.Fatalf("safetensors cold-start ResolveWorkload: %v\nstdout:\n%s", err, app.Stdout.(*safeBuffer).String())
	}
	// The GGUF-only llama.cpp recipe is skipped; mistral.rs (which carries
	// safetensors) is selected and installed.
	if w.Engine.Name != "mistral.rs" || w.Engine.Variant != "prebuilt-cpu" {
		t.Errorf("engine = %s/%s, want mistral.rs/prebuilt-cpu", w.Engine.Name, w.Engine.Variant)
	}
	if w.Engine.Adapter != "mistralrs" || w.Engine.AdapterVersion != 1 {
		t.Errorf("engine adapter = %q/%d, want mistralrs/1", w.Engine.Adapter, w.Engine.AdapterVersion)
	}
	if w.Engine.Origin != adapters.OriginPrebuiltUpstream {
		t.Errorf("engine origin = %q, want %q", w.Engine.Origin, adapters.OriginPrebuiltUpstream)
	}
	if w.Engine.Version != "v0.9.5-r1" {
		t.Errorf("engine version = %q, want v0.9.5-r1", w.Engine.Version)
	}
	if requests("/mistralrs-prebuilt-cpu.tar.zst") == 0 {
		t.Error("the mistral.rs asset must be downloaded")
	}
	if got := requests("/llama-prebuilt-cpu.tar.zst"); got != 0 {
		t.Errorf("the GGUF-only llama.cpp recipe made %d downloads for a safetensors model, want 0", got)
	}
}

// ---------------------------------------------------------------------------
// Selector tests against the REAL embedded catalog + synthetic hosts.
// ---------------------------------------------------------------------------

// embeddedCatalogEntries discovers the REAL embedded recipe catalog (the
// same catalog the production binary auto-installs from).
func embeddedCatalogEntries(t *testing.T) []installer.RecipeEntry {
	t.Helper()
	entries, err := installer.DiscoverRecipes(llmmanager.EmbeddedRecipes, embeddedRecipesRoot)
	if err != nil {
		t.Fatalf("discover embedded recipe catalog: %v", err)
	}
	if len(entries) == 0 {
		t.Fatal("embedded recipe catalog is empty")
	}
	return entries
}

// syntheticHost builds a bounded host snapshot for the selector tests:
// linux/x86_64, verified CPU features, glibc 2.39 and — when sm is
// non-empty — a verified CUDA device with the given SM target and a driver
// above every recipe floor. An empty sm yields a CPU-only host (no CUDA, no
// Vulkan).
func syntheticHost(sm string) hwdetect.Snapshot {
	host := hwdetect.Snapshot{
		OS:   "linux",
		Arch: "x86_64",
		CPU: hwdetect.CPUInfo{
			ModelName:     "Synthetic test CPU",
			LogicalCores:  16,
			PhysicalCores: 8,
			Features:      map[string]bool{"sse2": true, "avx2": true, "fma": true, "f16c": true, "bmi2": true},
			Confidence:    hwdetect.ConfidenceVerified,
		},
		Glibc: hwdetect.GlibcInfo{Version: "2.39", Confidence: hwdetect.ConfidenceVerified},
	}
	if sm != "" {
		host.CUDA = hwdetect.CUDAInfo{
			Available:     true,
			Confidence:    hwdetect.ConfidenceVerified,
			DriverVersion: "570.124.04",
			GPUs: []hwdetect.CUDAGPU{{
				Index:          0,
				Name:           "Synthetic NVIDIA GPU",
				ComputeCap:     sm[:1] + "." + sm[1:],
				SM:             sm,
				TotalVRAMBytes: 24 << 30,
				FreeVRAMBytes:  20 << 30,
				FreeVRAMKnown:  true,
			}},
		}
	}
	return host
}

// ---------------------------------------------------------------------------
// Test 4: an explicit --engine restricts STRICTLY (no silent fallback).
// ---------------------------------------------------------------------------

func TestExplicitEngineFilterStrictNoSilentFallback(t *testing.T) {
	entries := embeddedCatalogEntries(t)
	gguf := store.ModelSet{Format: "gguf"}

	// SM86 host + explicit --engine llamAmpere: the SM86-only llamAmpere
	// prebuilt recipe fits (verified CUDA, driver above its floor).
	sm86 := syntheticHost("86")
	winner, _, ok := workloads.SelectEmbeddedPrebuiltRecipe(entries, sm86, workloadRequest{
		EngineFamily: "llamAmpere",
		Set:          gguf,
	})
	if !ok {
		t.Fatal("SM86 host with --engine llamAmpere must select the llamAmpere recipe")
	}
	if winner.Key() != "llamAmpere/prebuilt-cuda12-sm86" {
		t.Errorf("winner = %s, want llamAmpere/prebuilt-cuda12-sm86", winner.Key())
	}

	// SM89 host + explicit --engine llamAmpere: the SM86-only recipe cannot
	// cover SM 89 (it ships no PTX forward-compatibility), and the explicit
	// family filter rejects every other recipe STRICTLY. llama.cpp/prebuilt-
	// cuda12 DOES cover SM 89, but it must NEVER be a silent fallback.
	sm89 := syntheticHost("89")
	_, rejections, ok := workloads.SelectEmbeddedPrebuiltRecipe(entries, sm89, workloadRequest{
		EngineFamily: "llamAmpere",
		Set:          gguf,
	})
	if ok {
		t.Fatal("SM89 host with --engine llamAmpere must reject cleanly (no silent fallback)")
	}
	var sawSM86Rejection, sawLlamaFilter bool
	for _, r := range rejections {
		if r.Key == "llamAmpere/prebuilt-cuda12-sm86" && strings.Contains(r.Reason, "sm_targets") {
			sawSM86Rejection = true
		}
		if r.Key == "llama.cpp/prebuilt-cuda12" && strings.Contains(r.Reason, "engine family filter") {
			sawLlamaFilter = true
		}
	}
	if !sawSM86Rejection {
		t.Errorf("the SM86-only recipe must be rejected for SM 89 with an sm_targets reason; rejections: %+v", rejections)
	}
	if !sawLlamaFilter {
		t.Errorf("llama.cpp/prebuilt-cuda12 must be rejected by the explicit family filter (never a silent fallback); rejections: %+v", rejections)
	}
}

// ---------------------------------------------------------------------------
// Test 5: revocations and pins are NEVER bypassed by the auto-install.
// ---------------------------------------------------------------------------

func TestRevocationAndPinProtectionBlockAutoInstall(t *testing.T) {
	executable := []byte("#!/bin/sh\n# synthetic prebuilt engine (policy fixture)\nexit 0\n")
	archive := buildTarZstTest(t, map[string][]byte{"llama-server": executable})

	srv, requests := autoInstallTLS(t, map[string][]byte{"/llama-prebuilt-cpu.tar.zst": archive})
	catalogRoot := writeAutoInstallCatalog(t, autoInstallRecipe{
		Dir:       "llama-cpu",
		Name:      "llama.cpp",
		Variant:   "prebuilt-cpu",
		Backend:   "cpu",
		Formats:   []string{"gguf"},
		URL:       srv.URL + "/llama-prebuilt-cpu.tar.zst",
		Archive:   archive,
		ExecBytes: executable,
		ExecPath:  "llama-server",
		Adapter:   "llama-server",
		Upstream:  "b13465",
	})

	// writeFakeEngineBinary writes the synthetic engine binary to a temp
	// file for seedEngineInstall (which hashes but NEVER executes it).
	writeFakeEngineBinary := func(t *testing.T) string {
		t.Helper()
		bin := filepath.Join(t.TempDir(), "llama-server")
		if err := os.WriteFile(bin, executable, 0o755); err != nil {
			t.Fatalf("write fake engine binary: %v", err)
		}
		return bin
	}

	t.Run("revoked digest blocks auto-install", func(t *testing.T) {
		app := newAutoInstallApp(t, catalogRoot)
		install := seedEngineInstall(t, app, writeFakeEngineBinary(t))
		// The installed digest is now revoked: the resolver rejects it with
		// a stage-"policy" revocation and the auto-install must NOT work
		// around the revocation by installing something else.
		seedRevokedDigests(t, app, install.Digest)

		set := seedHubModelSet(t, app, "acme", "tiny-gguf", "rev1", "F32", realModelFixture(t))
		_, err := app.ResolveWorkload(context.Background(), workloadRequest{Set: set, AllowAcquire: true})
		if err == nil {
			t.Fatal("a revoked installed engine must not resolve")
		}
		if !strings.Contains(err.Error(), "revoked") {
			t.Errorf("error must cite the revocation, got: %v", err)
		}
		if got := requests("/llama-prebuilt-cpu.tar.zst"); got != 0 {
			t.Errorf("revocation must block the auto-install download, got %d HTTP requests", got)
		}
		inv, err := app.Stores().EngineInventory().Read(context.Background())
		if err != nil {
			t.Fatalf("read engineInventory: %v", err)
		}
		if len(inv.Installs) != 1 {
			t.Errorf("engineInventory holds %d installs, want 1 (only the seeded one)", len(inv.Installs))
		}
	})

	t.Run("pinned variant blocks auto-install", func(t *testing.T) {
		app := newAutoInstallApp(t, catalogRoot)
		install := seedEngineInstall(t, app, writeFakeEngineBinary(t))
		// Pin the variant to a DIFFERENT digest: the resolver rejects the
		// installed candidate ("variant is pinned to ...") and the
		// auto-install must NOT work around the pin.
		pinned := sha256Bytes([]byte("pinned-different-digest"))
		if pinned == install.Digest {
			t.Fatal("test bug: the pinned digest must differ from the installed digest")
		}
		err := app.Stores().EngineInventory().Update(context.Background(), func(doc *store.EngineInventoryDoc) error {
			ptr := doc.Pointers["llama.cpp/cpu-generic"]
			ptr.PinnedDigest = pinned
			doc.Pointers["llama.cpp/cpu-generic"] = ptr
			return nil
		})
		if err != nil {
			t.Fatalf("pin variant: %v", err)
		}

		set := seedHubModelSet(t, app, "acme", "tiny-gguf", "rev1", "F32", realModelFixture(t))
		_, err = app.ResolveWorkload(context.Background(), workloadRequest{Set: set, AllowAcquire: true})
		if err == nil {
			t.Fatal("a pinned variant must not resolve to a different engine")
		}
		if !strings.Contains(err.Error(), "pinned") {
			t.Errorf("error must cite the pin, got: %v", err)
		}
		if got := requests("/llama-prebuilt-cpu.tar.zst"); got != 0 {
			t.Errorf("pin must block the auto-install download, got %d HTTP requests", got)
		}
	})
}

// ---------------------------------------------------------------------------
// Test 6: the --gpu-layers backend constraint.
// ---------------------------------------------------------------------------

func TestGPULayersBackendConstraint(t *testing.T) {
	entries := embeddedCatalogEntries(t)
	gguf := store.ModelSet{Format: "gguf"}
	cudaHost := syntheticHost("86")
	cpuHost := syntheticHost("")

	zero, eight := 0, 8

	// (a) CUDA host + --gpu-layers 0: the CPU-only selection wins even
	// though cuda recipes fit the host.
	winner, _, ok := workloads.SelectEmbeddedPrebuiltRecipe(entries, cudaHost, workloadRequest{
		Set:     gguf,
		Options: adapters.RuntimeOptions{GPULayers: &zero},
	})
	if !ok || winner.Key() != "llama.cpp/prebuilt-cpu" {
		t.Errorf("--gpu-layers 0 on a CUDA host: winner = %s (ok=%v), want llama.cpp/prebuilt-cpu", winner.Key(), ok)
	}

	// (b) CUDA host + --gpu-layers 8: a GPU backend is required; cuda
	// outranks cpu and llama.cpp is preferred on auto.
	winner, _, ok = workloads.SelectEmbeddedPrebuiltRecipe(entries, cudaHost, workloadRequest{
		Set:     gguf,
		Options: adapters.RuntimeOptions{GPULayers: &eight},
	})
	if !ok || winner.Key() != "llama.cpp/prebuilt-cuda12" {
		t.Errorf("--gpu-layers 8 on a CUDA host: winner = %s (ok=%v), want llama.cpp/prebuilt-cuda12", winner.Key(), ok)
	}

	// (c) CPU-only host + --gpu-layers 8: cuda/vulkan recipes fail host
	// compatibility and CPU recipes fail the gpu-layers rule — nothing fits
	// and every rejection carries a concrete reason.
	_, rejections, ok := workloads.SelectEmbeddedPrebuiltRecipe(entries, cpuHost, workloadRequest{
		Set:     gguf,
		Options: adapters.RuntimeOptions{GPULayers: &eight},
	})
	if ok {
		t.Fatal("--gpu-layers 8 on a CPU-only host must reject cleanly")
	}
	var sawGPULayersReason, sawCUDAReason bool
	for _, r := range rejections {
		if r.Key == "llama.cpp/prebuilt-cpu" && strings.Contains(r.Reason, "requires a GPU backend") {
			sawGPULayersReason = true
		}
		if r.Key == "llama.cpp/prebuilt-cuda12" && strings.Contains(r.Reason, "CUDA") {
			sawCUDAReason = true
		}
	}
	if !sawGPULayersReason {
		t.Errorf("the CPU recipe must be rejected by the --gpu-layers rule; rejections: %+v", rejections)
	}
	if !sawCUDAReason {
		t.Errorf("the cuda recipe must be rejected by host compatibility; rejections: %+v", rejections)
	}
}

func TestCLIAndTUIExplainSameColdStart(t *testing.T) {
	a := newTestApp(t)
	a.DisableEmbeddedAutoInstall = false
	s, err := tui.NewService(tui.ServiceConfig{Paths: a.Paths})
	if err != nil {
		t.Fatal(err)
	}
	req := workloadRequest{EngineFamily: "unsupported-family", Set: store.ModelSet{Format: "gguf"}, AllowAcquire: true}
	cli, err := a.workloads().ExplainWorkload(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	preview, err := s.ExplainWorkload(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	for _, report := range []string{cli, preview} {
		if !strings.Contains(report, "rejected recipes:") || !strings.Contains(report, "unsupported-family") {
			t.Fatalf("missing recipe rejection: %s", report)
		}
	}
	_, first, _ := strings.Cut(cli, "rejected recipes:")
	_, second, _ := strings.Cut(preview, "rejected recipes:")
	if first != second {
		t.Fatal("CLI and TUI recipe selection reports differ")
	}
}
