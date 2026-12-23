package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Embedded recipe catalog CLI: `llmmgr engine recipes` and the short-name
// `llmmgr engine install-prebuilt <name>/<variant>`.
// ---------------------------------------------------------------------------

func embeddedRecipeCount(t *testing.T) int {
	t.Helper()
	files, err := fs.Glob(llmmanager.EmbeddedRecipes, "recipes/*/*.toml")
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, file := range files {
		if filepath.Base(file) != "source.toml" {
			count++
		}
	}
	return count
}

// TestEngineRecipesJSONEmbedded runs `engine recipes --json` from an
// ARBITRARY temp working directory — proving the embedded catalog works
// with ZERO repository checkout — and verifies knownRecipes.json is
// populated with all shipped recipes.
func TestEngineRecipesJSONEmbedded(t *testing.T) {
	app := newTestApp(t)
	t.Chdir(t.TempDir())

	code := dispatchCLI(app, "engine", "recipes", "--json")
	if code != 0 {
		t.Fatalf("engine recipes --json = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var rows []engineRecipeJSON
	stdout := app.Stdout.(*safeBuffer).String()
	if err := json.Unmarshal([]byte(stdout), &rows); err != nil {
		t.Fatalf("parse JSON output %q: %v", stdout, err)
	}
	if want := embeddedRecipeCount(t); len(rows) != want {
		t.Fatalf("listed %d recipes, want %d", len(rows), want)
	}
	prebuilt, build := 0, 0
	seen := map[string]bool{}
	for _, r := range rows {
		key := r.Name + "/" + r.Variant
		if seen[key] {
			t.Fatalf("duplicate recipe key %q", key)
		}
		seen[key] = true
		switch r.Mode {
		case store.ModePrebuilt:
			prebuilt++
		case store.ModeBuild:
			build++
		default:
			t.Fatalf("recipe %q has mode %q", key, r.Mode)
		}
		if r.Version == "" || r.Backend == "" || r.Linkage == "" || len(r.RecipeSHA256) != 64 {
			t.Errorf("recipe %q incomplete row: %+v", key, r)
		}
		// The host verdict is always one of yes / no: <reason>.
		if !r.HostCompatible && r.CompatReason == "" {
			t.Errorf("recipe %q is incompatible without a reason", key)
		}
	}
	if prebuilt != len(rows)-10 || build != 10 {
		t.Errorf("prebuilt/build = %d/%d, want %d/10", prebuilt, build, len(rows)-10)
	}
	if !seen["llama.cpp/prebuilt-cpu"] || !seen["llama.cpp/prebuilt-metal"] || !seen["llamAmpere/prebuilt-cuda12-sm86"] || !seen["mistral.rs/prebuilt-cpu"] || !seen["seppia/prebuilt-cuda12"] {
		t.Errorf("real shipped recipes missing from the catalog: %v", seen)
	}

	// knownRecipes.json is populated and inspectable (schema 1).
	doc, err := app.Stores().KnownRecipes().Read(context.Background())
	if err != nil {
		t.Fatalf("read knownRecipes: %v", err)
	}
	if doc.Schema != 1 || len(doc.Recipes) != len(rows) {
		t.Fatalf("knownRecipes = schema %d, %d recipes; want schema 1, %d recipes", doc.Schema, len(doc.Recipes), len(rows))
	}
	if _, ok := doc.Recipes["llama.cpp/prebuilt-cpu"]; !ok {
		t.Error("knownRecipes missing llama.cpp/prebuilt-cpu")
	}
	if _, err := os.Stat(app.Paths.KnownRecipesPath()); err != nil {
		t.Errorf("knownRecipes.json not written to disk: %v", err)
	}
}

// TestEngineRecipesTable verifies the clean human table output.
func TestEngineRecipesTable(t *testing.T) {
	app := newTestApp(t)
	t.Chdir(t.TempDir())
	code := dispatchCLI(app, "engine", "recipes")
	if code != 0 {
		t.Fatalf("engine recipes = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{"RECIPE", "MODE", "BACKEND", "LINKAGE", "VERSION", "HOST COMPAT", "llama.cpp/prebuilt-cpu", "llama.cpp/prebuilt-metal", "seppia/prebuilt-cuda12", fmt.Sprintf("synced %d recipe(s) into knownRecipes.json", embeddedRecipeCount(t))} {
		if !strings.Contains(out, want) {
			t.Errorf("table output missing %q:\n%s", want, out)
		}
	}
}

// TestEngineRecipesModeFilter verifies --mode prebuilt / --mode build and
// the loud rejection of an invalid mode.
func TestEngineRecipesModeFilter(t *testing.T) {
	app := newTestApp(t)
	t.Chdir(t.TempDir())

	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "engine", "recipes", "--mode", "prebuilt", "--json", "--no-sync"); code != 0 {
		t.Fatalf("--mode prebuilt = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var prebuilt []engineRecipeJSON
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &prebuilt); err != nil {
		t.Fatal(err)
	}
	if want := embeddedRecipeCount(t) - 10; len(prebuilt) != want {
		t.Errorf("--mode prebuilt listed %d recipes, want %d", len(prebuilt), want)
	}

	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "engine", "recipes", "--mode", "build", "--json", "--no-sync"); code != 0 {
		t.Fatalf("--mode build = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var build []engineRecipeJSON
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &build); err != nil {
		t.Fatal(err)
	}
	if len(build) != 10 {
		t.Errorf("--mode build listed %d recipes, want 10", len(build))
	}

	if code := dispatchCLI(app, "engine", "recipes", "--mode", "sideways"); code == 0 {
		t.Fatal("--mode sideways = 0, want non-zero")
	}
}

// TestEngineRecipesNoSync verifies --no-sync leaves knownRecipes.json
// untouched.
func TestEngineRecipesNoSync(t *testing.T) {
	app := newTestApp(t)
	t.Chdir(t.TempDir())
	code := dispatchCLI(app, "engine", "recipes", "--no-sync")
	if code != 0 {
		t.Fatalf("engine recipes --no-sync = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if _, err := os.Stat(app.Paths.KnownRecipesPath()); err == nil {
		t.Error("knownRecipes.json was written despite --no-sync")
	}
	if !strings.Contains(app.Stdout.(*safeBuffer).String(), "knownRecipes.json not synced") {
		t.Errorf("output must report the skipped sync:\n%s", app.Stdout.(*safeBuffer).String())
	}
}

// ---------------------------------------------------------------------------
// Short-name install-prebuilt.
// ---------------------------------------------------------------------------

// catalogCLICommit is the pinned commit of the synthetic CLI fixtures.
const catalogCLICommit = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"

// writeSyntheticCatalog writes a minimal recipe catalog directory:
//
//	<llama.cpp/source.toml + prebuilt-cpu.toml>  (mode = "prebuilt")
//	<ik_llama.cpp/source.toml + cpu-avx2.toml>   (mode = "build")
//
// and returns the catalog root plus the pinned asset path (a tar.gz whose
// sha256 the prebuilt recipe pins).
func writeSyntheticCatalog(t *testing.T) (catalogDir, assetPath string) {
	t.Helper()
	catalogDir = t.TempDir()

	execBody := []byte("#!/bin/sh\n# fake upstream llama-server (catalog CLI e2e)\nexit 0\n")
	var tarBuf bytes.Buffer
	tw := tar.NewWriter(&tarBuf)
	hdr := &tar.Header{Name: "llama-server", Mode: 0o755, Typeflag: tar.TypeReg, Size: int64(len(execBody))}
	if err := tw.WriteHeader(hdr); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(execBody); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	var gzBuf bytes.Buffer
	zw := gzip.NewWriter(&gzBuf)
	if _, err := zw.Write(tarBuf.Bytes()); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	assetPath = filepath.Join(t.TempDir(), "llama-b13465-bin-ubuntu-x64.tar.gz")
	if err := os.WriteFile(assetPath, gzBuf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	archiveSHA := sha256Bytes(gzBuf.Bytes())
	execSHA := sha256Bytes(execBody)

	writeFamily := func(dir, name string, files map[string]string) {
		full := filepath.Join(catalogDir, dir)
		if err := os.MkdirAll(full, 0o755); err != nil {
			t.Fatal(err)
		}
		source := "schema = 1\nname = \"" + name + "\"\n\n[source]\nrepo = \"https://github.com/ggml-org/llama.cpp.git\"\ncommit = \"" + catalogCLICommit + "\"\nupstream_version = \"b13465\"\nsubmodules = []\ndep = []\n"
		if err := os.WriteFile(filepath.Join(full, "source.toml"), []byte(source), 0o644); err != nil {
			t.Fatal(err)
		}
		for fname, body := range files {
			if err := os.WriteFile(filepath.Join(full, fname), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}

	prebuiltTOML := "revision = 1\nvariant = \"prebuilt-cpu\"\nmode = \"prebuilt\"\n\n" +
		"[prebuilt]\nurls = [\"https://example.invalid/llama.tar.gz\"]\nsha256 = \"" + archiveSHA + "\"\narchive_format = \"tar.gz\"\nexecutable_path = \"llama-server\"\nexecutable_sha256 = \"" + execSHA + "\"\n\n" +
		"[compatibility]\nos = \"linux\"\narch = \"x86_64\"\nbackend = \"cpu\"\ncpu_features = []\nlinkage = \"prebuilt-upstream\"\nglibc_min = \"2.35\"\nformats = [\"gguf\"]\n\n" +
		"[package]\nexecutable = \"llama-server\"\nadapter = \"llama-server\"\nadapter_version = 1\nlicense_files = [\"LICENSE\"]\n"
	writeFamily("llama.cpp", "llama.cpp", map[string]string{"prebuilt-cpu.toml": prebuiltTOML})

	buildTOML := "revision = 1\nvariant = \"cpu-avx2\"\nmode = \"build\"\n\n" +
		"[build]\ndriver = \"cmake\"\ntoolchain = \"nix:pkgsStatic\"\nargs = []\ntargets = [\"llama-server\"]\n\n" +
		"[compatibility]\nos = \"linux\"\narch = \"x86_64\"\nbackend = \"cpu\"\ncpu_features = [\"avx2\"]\nlinkage = \"fully-static\"\nformats = [\"gguf\"]\n\n" +
		"[package]\nexecutable = \"llama-server\"\nadapter = \"llama-server\"\nadapter_version = 1\nlicense_files = [\"LICENSE\"]\n"
	writeFamily("ik_llama.cpp", "ik_llama.cpp", map[string]string{"cpu-avx2.toml": buildTOML})

	return catalogDir, assetPath
}

// TestEngineInstallPrebuiltShortName installs a prebuilt recipe by
// <name>/<variant> short name (NO .toml path!) through --recipes-dir and
// verifies the install record, the activation and the knownRecipes sync.
func TestEngineInstallPrebuiltShortName(t *testing.T) {
	app := newTestApp(t)
	t.Chdir(t.TempDir())
	catalogDir, assetPath := writeSyntheticCatalog(t)

	code := dispatchCLI(app, "engine", "install-prebuilt", "llama.cpp/prebuilt-cpu",
		"--recipes-dir", catalogDir, "--asset", assetPath, "--activate", "--no-nixos-patch", "--json")
	if code != 0 {
		t.Fatalf("install-prebuilt short name = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var row engineInstallPrebuiltJSON
	stdout := app.Stdout.(*safeBuffer).String()
	if err := json.Unmarshal([]byte(stdout), &row); err != nil {
		t.Fatalf("parse JSON output %q: %v", stdout, err)
	}
	if row.Name != "llama.cpp" || row.Variant != "prebuilt-cpu" || row.Origin != store.OriginPrebuiltUpstream ||
		row.Version != "b13465-r1" || !row.Activated {
		t.Errorf("JSON row = %+v", row)
	}

	doc, err := app.Stores().EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	stored, ok := doc.Installs[row.Digest]
	if !ok || stored.Origin != store.OriginPrebuiltUpstream {
		t.Fatalf("install record missing: %+v", doc.Installs)
	}
	if ptr := doc.Pointers["llama.cpp/prebuilt-cpu"]; ptr.ActiveDigest != row.Digest {
		t.Errorf("short-name install must activate: %+v", ptr)
	}

	// The catalog sync populated knownRecipes.json.
	kn, err := app.Stores().KnownRecipes().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if kr, ok := kn.Recipes["llama.cpp/prebuilt-cpu"]; !ok || kr.Mode != store.ModePrebuilt {
		t.Errorf("knownRecipes missing the synced prebuilt recipe: %+v", kn.Recipes)
	}
}

// TestEngineInstallPrebuiltShortNameRejectsBuild verifies a mode = "build"
// short name is refused with a clear actionable error — both from a
// --recipes-dir catalog and from the EMBEDDED catalog (ik_llama.cpp is a
// real shipped build-only family).
func TestEngineInstallPrebuiltShortNameRejectsBuild(t *testing.T) {
	// Synthetic catalog: the build recipe is right next to the prebuilt one.
	app := newTestApp(t)
	t.Chdir(t.TempDir())
	catalogDir, _ := writeSyntheticCatalog(t)
	code := dispatchCLI(app, "engine", "install-prebuilt", "ik_llama.cpp/cpu-avx2", "--recipes-dir", catalogDir)
	if code == 0 {
		t.Fatal("build-mode short name = 0, want non-zero")
	}
	stderr := app.Stderr.(*safeBuffer).String()
	if !strings.Contains(stderr, "llmmgr engine build") {
		t.Errorf("error must point at 'llmmgr engine build': %s", stderr)
	}

	// Embedded catalog: the real ik_llama.cpp/cpu-avx2 (build mode) is
	// refused the same way — no asset, no network needed.
	app2 := newTestApp(t)
	code = dispatchCLI(app2, "engine", "install-prebuilt", "ik_llama.cpp/cpu-avx2")
	if code == 0 {
		t.Fatal("embedded build-mode short name = 0, want non-zero")
	}
	stderr = app2.Stderr.(*safeBuffer).String()
	if !strings.Contains(stderr, "llmmgr engine build") {
		t.Errorf("embedded error must point at 'llmmgr engine build': %s", stderr)
	}
}

// TestEngineInstallPrebuiltShortNameUnknown verifies an unknown short name
// fails with ErrRecipeNotFound listing the available prebuilt recipes, and
// a missing --recipes-dir directory is reported loudly.
func TestEngineInstallPrebuiltShortNameUnknown(t *testing.T) {
	app := newTestApp(t)
	t.Chdir(t.TempDir())
	catalogDir, _ := writeSyntheticCatalog(t)

	code := dispatchCLI(app, "engine", "install-prebuilt", "nope/nope", "--recipes-dir", catalogDir)
	if code == 0 {
		t.Fatal("unknown short name = 0, want non-zero")
	}
	stderr := app.Stderr.(*safeBuffer).String()
	if !strings.Contains(stderr, "llama.cpp/prebuilt-cpu") {
		t.Errorf("error must list the available prebuilt recipes: %s", stderr)
	}

	if code := dispatchCLI(app, "engine", "install-prebuilt", "llama.cpp/prebuilt-cpu", "--recipes-dir", "/nonexistent/recipes"); code == 0 {
		t.Fatal("missing --recipes-dir = 0, want non-zero")
	}
}

// TestEngineInstallPrebuiltShortNameEmbeddedDigest verifies the EMBEDDED
// catalog resolves the real llama.cpp/prebuilt-cpu short name and the
// verified install path refuses a tampered asset (the pinned digest is
// enforced exactly as on the file-path form).
func TestEngineInstallPrebuiltShortNameEmbeddedDigest(t *testing.T) {
	app := newTestApp(t)
	t.Chdir(t.TempDir())
	tampered := filepath.Join(t.TempDir(), "tampered.tar.gz")
	if err := os.WriteFile(tampered, []byte("not the pinned asset"), 0o644); err != nil {
		t.Fatal(err)
	}
	code := dispatchCLI(app, "engine", "install-prebuilt", "llama.cpp/prebuilt-cpu", "--asset", tampered)
	if code == 0 {
		t.Fatal("tampered asset install = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "digest mismatch") {
		t.Fatalf("expected a digest-mismatch error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}
