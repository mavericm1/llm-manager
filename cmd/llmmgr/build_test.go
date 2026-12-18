package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/engines/installer"
	"github.com/llm-manager/llm-manager/internal/engines/supervisor"
	"github.com/llm-manager/llm-manager/internal/store"
)

// This file is the workstream 2B CLI gate:
//
//   - `llmmgr engine build --staged-dir` (Mode A) ingests an already-staged
//     0C build directory through the strict local-build installer,
//   - `llmmgr engine build <recipe.toml>` (Mode B) drives
//     scripts/build-engine.sh with explicit argv (never a shell) and
//     ingests the staged package it produced,
//   - `llmmgr engine list` surfaces the local-build ORIGIN,
//   - TestLocalBuildRunsThroughSupervisor proves a REAL staged build
//     (build/out/..., gitignored; skipped inside the Nix check sandbox)
//     serves a real completion through the production supervisor.

// ---------------------------------------------------------------------------
// Synthetic staged fixtures (recipe-schema.md §10).
// ---------------------------------------------------------------------------

// writeStagedFixture writes a schema-valid synthetic staged output directory
// and returns its path. The digests are computed over executable so the
// package passes the installer's strict validation.
func writeStagedFixture(t *testing.T, dir string, executable []byte) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, "licenses"), 0o755); err != nil {
		t.Fatalf("mkdir staged licenses: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "llama-server"), executable, 0o755); err != nil {
		t.Fatalf("write staged executable: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "licenses", "LICENSE"), []byte("MIT License\n"), 0o644); err != nil {
		t.Fatalf("write LICENSE: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "licenses", "LICENSE-jsonhpp"), []byte("CC0-1.0\n"), 0o644); err != nil {
		t.Fatalf("write LICENSE-jsonhpp: %v", err)
	}
	execDigest := sha256Bytes(executable)
	manifest := map[string]any{
		"schema":            1,
		"name":              "llama.cpp",
		"variant":           "cpu-generic",
		"upstream_version":  "b13449",
		"commit":            testCommit40,
		"recipe_revision":   1,
		"mode":              "build",
		"adapter":           "llama-server",
		"adapter_version":   1,
		"executable":        "llama-server",
		"os":                "linux",
		"arch":              "x86_64",
		"backend":           "cpu",
		"linkage":           "fully-static",
		"cpu_features":      []string{},
		"formats":           []string{"gguf"},
		"executable_sha256": execDigest,
		"executable_size":   len(executable),
		"license_files":     []string{"LICENSE", "licenses/LICENSE-jsonhpp"},
	}
	meta := map[string]any{
		"schema":           1,
		"name":             "llama.cpp",
		"variant":          "cpu-generic",
		"recipe_revision":  1,
		"mode":             "build",
		"recipe_sha256":    strings.Repeat("a", 64),
		"upstream_version": "b13449",
		"commit":           testCommit40,
		"driver":           "cmake",
		"toolchain":        "nix:pkgsStatic",
		"image":            nil,
		"args":             []string{"-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF"},
		"targets":          []string{"llama-server"},
		"environment": map[string]any{
			"flake_lock_digest": strings.Repeat("b", 64),
			"compiler":          "stub-compiler",
			"cmake_version":     "stub",
			"cuda_version":      nil,
			"container_digest":  nil,
			"source_date_epoch": 0,
		},
		"outputs": []any{map[string]any{
			"path":   "llama-server",
			"sha256": execDigest,
			"size":   len(executable),
		}},
		"prebuilt": nil,
	}
	writeJSONFile(t, filepath.Join(dir, "manifest.unsigned.json"), manifest)
	writeJSONFile(t, filepath.Join(dir, "meta.json"), meta)
	return dir
}

func writeJSONFile(t *testing.T, path string, v any) {
	t.Helper()
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatalf("marshal %s: %v", path, err)
	}
	if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// ---------------------------------------------------------------------------
// Mode A: --staged-dir ingestion through the CLI.
// ---------------------------------------------------------------------------

func TestEngineBuildStagedDir(t *testing.T) {
	app := newTestApp(t)
	staged := writeStagedFixture(t, filepath.Join(t.TempDir(), "staged"), []byte("#!/bin/sh\n# local build\nexit 0\n"))

	code := dispatchCLI(app, "engine", "build", "--staged-dir", staged, "--json")
	if code != 0 {
		t.Fatalf("engine build --staged-dir = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	var result engineBuildJSON
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &result); err != nil {
		t.Fatalf("parse build JSON: %v\noutput: %s", err, app.Stdout.(*safeBuffer).String())
	}
	if result.Name != "llama.cpp" || result.Variant != "cpu-generic" || result.Version != "b13449-r1" {
		t.Errorf("unexpected identity: %+v", result)
	}
	if result.Origin != store.OriginLocalBuild {
		t.Errorf("origin = %q, want %q", result.Origin, store.OriginLocalBuild)
	}
	if !result.Activated {
		t.Error("first local build must activate; activated = false")
	}
	if result.LocallyOptimized {
		t.Error("portable build reported locally_optimized = true")
	}

	// Both JSON stores are committed.
	ctx := context.Background()
	kdoc, err := app.Stores().KnownRecipes().Read(ctx)
	if err != nil {
		t.Fatalf("read knownRecipes: %v", err)
	}
	if _, ok := kdoc.Recipes["llama.cpp/cpu-generic"]; !ok {
		t.Errorf("knownRecipes missing the recipe upsert: %+v", kdoc.Recipes)
	}
	idoc, err := app.Stores().EngineInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	in, ok := idoc.Installs[result.Digest]
	if !ok {
		t.Fatalf("engineInventory missing install %s", result.Digest)
	}
	if in.Origin != store.OriginLocalBuild {
		t.Errorf("stored origin = %q, want %q", in.Origin, store.OriginLocalBuild)
	}

	// engine list --json surfaces the origin; the table shows ORIGIN too.
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "engine", "list", "--json")
	if code != 0 {
		t.Fatalf("engine list --json = %d", code)
	}
	var rows []engineListJSON
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &rows); err != nil {
		t.Fatalf("parse list JSON: %v", err)
	}
	if len(rows) != 1 || rows[0].Origin != store.OriginLocalBuild || !rows[0].Active {
		t.Fatalf("engine list --json rows = %+v", rows)
	}

	stdout := &safeBuffer{}
	app.Stdout = stdout
	if code := dispatchCLI(app, "engine", "list"); code != 0 {
		t.Fatalf("engine list = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := stdout.String()
	if !strings.Contains(out, "ORIGIN") || !strings.Contains(out, store.OriginLocalBuild) {
		t.Errorf("engine list table missing ORIGIN column or local-build origin:\n%s", out)
	}
}

func TestEngineBuildStagedDirRejectsBadPackage(t *testing.T) {
	app := newTestApp(t)
	staged := writeStagedFixture(t, filepath.Join(t.TempDir(), "staged"), []byte("#!/bin/sh\nexit 0\n"))
	// Tamper with the executable so the digest re-hash fails.
	p := filepath.Join(staged, "llama-server")
	data, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, append(data, []byte("tampered")...), 0o755); err != nil {
		t.Fatal(err)
	}

	code := dispatchCLI(app, "engine", "build", "--staged-dir", staged)
	if code == 0 {
		t.Fatal("engine build accepted a tampered staged package")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "digest") {
		t.Errorf("stderr does not mention the digest mismatch: %s", app.Stderr.(*safeBuffer).String())
	}
	// The stores stay untouched.
	if _, err := os.Stat(app.Paths.KnownRecipesPath()); err == nil {
		t.Error("knownRecipes.json was written for a rejected build")
	}
	if _, err := os.Stat(app.Paths.EngineInventoryPath()); err == nil {
		t.Error("engineInventory.json was written for a rejected build")
	}
}

// ---------------------------------------------------------------------------
// Mode B: driving scripts/build-engine.sh with explicit argv.
// ---------------------------------------------------------------------------

func TestEngineBuildRunsBuildScript(t *testing.T) {
	app := newTestApp(t)
	root := t.TempDir()

	// A prepared staged package the stub script "builds" by copying.
	template := writeStagedFixture(t, filepath.Join(root, "template"), []byte("#!/bin/sh\n# stub-built engine\nexit 0\n"))

	// The recipe, source dir and prebuilt file the CLI must forward.
	recipePath := filepath.Join(root, "recipe.toml")
	if err := os.WriteFile(recipePath, []byte("[package]\nname = \"llama.cpp\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sourceDir := filepath.Join(root, "src")
	if err := os.MkdirAll(sourceDir, 0o755); err != nil {
		t.Fatal(err)
	}
	prebuilt := filepath.Join(root, "prebuilt.bin")
	if err := os.WriteFile(prebuilt, []byte("prebuilt"), 0o644); err != nil {
		t.Fatal(err)
	}

	// The stub build entrypoint: records its exact argv, then copies the
	// prepared staged package into <out-dir>/llama.cpp/cpu-generic/b13449-r1/.
	argvFile := filepath.Join(root, "argv.txt")
	outFile := filepath.Join(root, "outdir.txt")
	scriptsDir := filepath.Join(root, "scripts")
	if err := os.MkdirAll(scriptsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	stub := fmt.Sprintf(`#!/bin/sh
set -eu
: > %q
for a in "$@"; do printf '%%s\n' "$a" >> %q; done
out=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--out-dir" ]; then out="$a"; fi
  prev="$a"
done
printf '%%s' "$out" > %q
mkdir -p "$out/llama.cpp/cpu-generic/b13449-r1"
cp -R %q/. "$out/llama.cpp/cpu-generic/b13449-r1/"
echo "stub build complete"
`, argvFile, argvFile, outFile, template)
	scriptPath := filepath.Join(scriptsDir, "build-engine.sh")
	if err := os.WriteFile(scriptPath, []byte(stub), 0o755); err != nil {
		t.Fatal(err)
	}

	code := dispatchCLI(app, "engine", "build",
		"--repo-root", root,
		"--source-dir", sourceDir,
		"--prebuilt-file", prebuilt,
		recipePath, "--json")
	if code != 0 {
		t.Fatalf("engine build = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// The stub received exactly the explicit argv — never through a shell.
	argvRaw, err := os.ReadFile(argvFile)
	if err != nil {
		t.Fatalf("stub did not record argv: %v", err)
	}
	recipeAbs, _ := filepath.Abs(recipePath)
	sourceAbs, _ := filepath.Abs(sourceDir)
	prebuiltAbs, _ := filepath.Abs(prebuilt)
	wantArgs := []string{recipeAbs, "--out-dir"}
	// The temp out-dir is created by the CLI; capture it from the stub.
	outDir := strings.TrimSpace(string(mustReadFile(t, outFile)))
	wantArgs = append(wantArgs, outDir, "--source-dir", sourceAbs, "--prebuilt-file", prebuiltAbs)
	gotArgs := splitLines(string(argvRaw))
	if strings.Join(gotArgs, "\x00") != strings.Join(wantArgs, "\x00") {
		t.Errorf("stub argv =\n%v\nwant\n%v", gotArgs, wantArgs)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "stub build complete") {
		t.Errorf("build output was not streamed to the user: %s", app.Stderr.(*safeBuffer).String())
	}

	// The temp output directory is removed after ingestion.
	if _, err := os.Stat(outDir); !os.IsNotExist(err) {
		t.Errorf("temp build output dir %s survived: %v", outDir, err)
	}

	// The staged package was ingested as a local build.
	var result engineBuildJSON
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &result); err != nil {
		t.Fatalf("parse build JSON: %v\noutput: %s", err, app.Stdout.(*safeBuffer).String())
	}
	if result.Origin != store.OriginLocalBuild || result.Version != "b13449-r1" {
		t.Fatalf("unexpected build result: %+v", result)
	}
	idoc, err := app.Stores().EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := idoc.Installs[result.Digest]; !ok {
		t.Fatalf("engineInventory missing the ingested install")
	}
	if idoc.Pointers["llama.cpp/cpu-generic"].ActiveDigest != result.Digest {
		t.Errorf("first build did not activate: %+v", idoc.Pointers)
	}
}

func TestEngineBuildArgValidation(t *testing.T) {
	// A real recipe file so the "missing script" case reaches the script
	// check (the recipe is validated first).
	root := t.TempDir()
	recipePath := filepath.Join(root, "recipe.toml")
	if err := os.WriteFile(recipePath, []byte("[package]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name string
		args []string
		want int
	}{
		{"no args", []string{"engine", "build"}, 2},
		{"staged dir with recipe", []string{"engine", "build", "--staged-dir", "x", "recipe.toml"}, 2},
		{"staged dir with repo root", []string{"engine", "build", "--staged-dir", "x", "--repo-root", "y"}, 2},
		{"two recipes", []string{"engine", "build", "a.toml", "b.toml"}, 2},
		// A missing build entrypoint is a runtime environment error (1),
		// consistent with every other fail() path.
		{"missing script", []string{"engine", "build", "--repo-root", filepath.Join(root, "nonexistent"), recipePath}, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			app := newTestApp(t)
			if code := dispatchCLI(app, tc.args...); code != tc.want {
				t.Fatalf("dispatch(%v) = %d, want %d; stderr: %s", tc.args, code, tc.want, app.Stderr.(*safeBuffer).String())
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Real-supervisor proof: a REAL staged build runs through the production
// supervisor and serves a real completion.
// ---------------------------------------------------------------------------

// TestLocalBuildRunsThroughSupervisor ingests the real Phase-0 staged build
// (build/out/llama.cpp/*/b13449-r1 — gitignored; absent inside the Nix check
// sandbox, where the test skips cleanly) via InstallLocalBuild, then drives
// the installed executable through supervisor.Supervisor + the llama adapter:
// Start → real /v1/chat/completions 200 → Stop → zero leaked leases.
func TestLocalBuildRunsThroughSupervisor(t *testing.T) {
	stagedDir := findRealStagedBuild(t)
	modelPath := realModelFixture(t)

	app := newTestApp(t)
	ctx := context.Background()

	// Ingest the real staged build through the strict local-build installer.
	inst, err := app.Installer()
	if err != nil {
		t.Fatalf("installer: %v", err)
	}
	install, err := inst.InstallLocalBuild(ctx, stagedDir, installer.LocalBuildOptions{})
	if err != nil {
		t.Fatalf("InstallLocalBuild of the real staged build: %v", err)
	}
	if install.Origin != store.OriginLocalBuild {
		t.Fatalf("origin = %q, want %q", install.Origin, store.OriginLocalBuild)
	}
	t.Logf("ingested real local build %s %s %s (digest %.12s)",
		install.Name, install.Variant, install.Version, install.Digest)

	// ResolveExecutable must hand back a spawn-ready local-build reference.
	ref, err := inst.ResolveExecutable(ctx, install.Digest)
	if err != nil {
		t.Fatalf("ResolveExecutable: %v", err)
	}
	if ref.Origin != adapters.OriginLocalBuild {
		t.Fatalf("engine ref origin = %q, want %q", ref.Origin, adapters.OriginLocalBuild)
	}

	// The production supervisor with the real-binary startup budget (model
	// load on slow machines; same budget as the supervisor real gate).
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:              app.Paths,
		Store:              app.Stores(),
		Registry:           app.AdapterRegistry(),
		StartupTimeout:     180 * time.Second,
		HealthPollInterval: 250 * time.Millisecond,
		ShutdownGrace:      15 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}

	modelDigest := sha256File(t, modelPath)
	st, err := os.Stat(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	const publicID = "local-build-proof"
	w := adapters.Workload{
		ID: "local-build-proof",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   filepath.Dir(modelPath),
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: filepath.Base(modelPath),
			AbsPath:      modelPath,
			Size:         st.Size(),
			SHA256:       modelDigest,
		}},
		Engine:        ref, // the local-build install: spawn-ready reference
		Options:       adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
		PublicModelID: publicID,
	}
	if err := w.Validate(); err != nil {
		t.Fatalf("workload invalid: %v", err)
	}

	h, err := sup.Start(ctx, w)
	if err != nil {
		t.Fatalf("supervised Start of local-build engine: %v", err)
	}
	t.Cleanup(func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		_ = h.Stop(stopCtx)
	})
	t.Logf("local-build llama-server supervised as instance %s, pid %d, endpoint %s",
		h.ID(), h.PID(), h.Endpoint())

	// Real /v1/chat/completions through the supervised endpoint.
	client := &http.Client{Timeout: 120 * time.Second}
	payload := fmt.Sprintf(
		`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":false}`,
		publicID)
	resp, err := client.Post(h.Endpoint()+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		t.Fatalf("read completion: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat completion = %d, want 200: %s", resp.StatusCode, tailString(string(body), 500))
	}
	var chat struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &chat); err != nil {
		t.Fatalf("parse completion: %v\nbody: %s", err, tailString(string(body), 500))
	}
	if len(chat.Choices) == 0 {
		t.Fatalf("completion returned no choices: %s", tailString(string(body), 500))
	}

	// Clean shutdown, then zero leaked leases in engineInventory.json.
	stopCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := h.Stop(stopCtx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	doc, err := app.Stores().EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	for _, l := range doc.Leases {
		t.Errorf("lease leaked after Stop: %+v", l)
	}
}

// findRealStagedBuild locates the real Phase-0 staged build directory
// (containing manifest.unsigned.json + the executable). It skips the test
// when build/out/ is absent (the Nix check sandbox).
func findRealStagedBuild(t *testing.T) string {
	t.Helper()
	candidates := []string{
		"../../build/out/llama.cpp/cpu-avx2/b13449-r1",
		"../../build/out/llama.cpp/cpu-generic/b13449-r1",
	}
	for _, rel := range candidates {
		abs, err := filepath.Abs(rel)
		if err != nil {
			continue
		}
		manifest := filepath.Join(abs, "manifest.unsigned.json")
		if _, err := os.Stat(manifest); err != nil {
			continue
		}
		if _, err := os.Stat(filepath.Join(abs, "llama-server")); err != nil {
			continue
		}
		return abs
	}
	t.Skip("real staged build not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	return ""
}

func mustReadFile(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return data
}

func splitLines(s string) []string {
	s = strings.TrimSuffix(s, "\n")
	if s == "" {
		return nil
	}
	return strings.Split(s, "\n")
}
