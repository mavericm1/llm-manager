package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	workloads "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file is the local-first polish gate:
//
//   - TestLocalOnlyNoRegistryWorkflow proves the local-only journey
//     (engine build --staged-dir → import → ResolveWorkload) completes
//     instantaneously with ZERO trusted keys and ZERO registry URLs — the
//     unreachable default registry must never be contacted (no DNS stall),
//   - TestServeMultiEngineAdapterAndRouterExposed proves serve's catalog
//     resolution attaches the REAL per-engine adapter (ik-llama-server,
//     never a hardcoded llama-server), omits 'catalog add --no-router'
//     entries from the router HTTP API, and never doubles a quant/rev
//     suffix already carried by the catalog hf_ref,
//   - TestCatalogModelRef unit-tests the canonical-ref construction
//     (Bug C: no double ":quant" / "@rev").

// ---------------------------------------------------------------------------
// Local-only workflow: no registry, no keys, no network.
// ---------------------------------------------------------------------------

// TestLocalOnlyNoRegistryWorkflow drives the complete local-only journey on
// a cold isolated XDG root with ZERO --pubkey and ZERO --registry-url
// (the configured default registry.llm-manager.example is unreachable and
// must never be contacted): ingest a local engine build via
// 'llmmgr engine build --staged-dir ... --activate', import the local GGUF
// with an alias, then ResolveWorkload must select the local build
// instantaneously (no doomed registry refresh / DNS stall).
func TestLocalOnlyNoRegistryWorkflow(t *testing.T) {
	app := newTestApp(t)

	// Isolated cold root: no trusted keys, no registry override — the
	// default registry URL stays in effect and must never be dialed.
	if len(app.Pubkeys) != 0 {
		t.Fatalf("test must start with zero --pubkey keys, got %d", len(app.Pubkeys))
	}
	if app.RegistryURL != "" {
		t.Fatalf("test must start with zero --registry-url overrides, got %q", app.RegistryURL)
	}
	if url := app.ResolvedRegistryURL(); url != config.DefaultRegistryURL {
		t.Fatalf("expected the default registry URL %q, got %q", config.DefaultRegistryURL, url)
	}

	// 1. Ingest a local engine build (no registry involved).
	staged := writeStagedFixture(t, filepath.Join(t.TempDir(), "staged"), []byte("#!/bin/sh\n# local build\nexit 0\n"))
	if code := dispatchCLI(app, "engine", "build", "--staged-dir", staged, "--activate"); code != 0 {
		t.Fatalf("engine build --staged-dir = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// 2. Import the local GGUF under an alias.
	if code := dispatchCLI(app, "import", realModelFixture(t), "--copy", "--alias", "tiny"); code != 0 {
		t.Fatalf("import = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// 3. ResolveWorkload resolves instantaneously from the local
	// inventory: with zero trusted keys and (before the build) zero
	// installs, no registry refresh may be attempted, so the unreachable
	// default registry cannot stall the resolution on DNS.
	ctx := context.Background()
	set, err := mustModelManager(t, app).Lookup(ctx, "tiny")
	if err != nil {
		t.Fatalf("lookup alias tiny: %v", err)
	}
	// This CPU-only fixture measures registry stalls. Isolate optional
	// host GPU utilities (vulkaninfo alone can take over a second).
	t.Setenv("PATH", t.TempDir())
	start := time.Now()
	w, err := app.ResolveWorkload(ctx, workloadRequest{
		Set:          set,
		AllowAcquire: true,
	})
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("ResolveWorkload on a local-only store: %v", err)
	}
	// On macOS, hardware probing spawns `system_profiler SPDisplaysDataType -json`
	// (~250–500ms on a loaded CI VM), whereas an accidental DNS/HTTP dial to the
	// unreachable default registry stalls for seconds. Keep 200ms on Linux and
	// allow up to 2s on Darwin.
	maxElapsed := 200 * time.Millisecond
	if runtime.GOOS == "darwin" {
		maxElapsed = 2 * time.Second
	}
	if elapsed >= maxElapsed {
		t.Errorf("ResolveWorkload took %s (want < %s: local-only resolution must not touch the registry)", elapsed, maxElapsed)
	}
	if w.Engine.Origin != adapters.OriginLocalBuild {
		t.Errorf("engine origin = %q, want %q", w.Engine.Origin, adapters.OriginLocalBuild)
	}
	if w.Engine.Adapter != "llama-server" || w.Engine.AdapterVersion != 1 {
		t.Errorf("engine adapter = %q/%d, want llama-server/1", w.Engine.Adapter, w.Engine.AdapterVersion)
	}
	if w.Engine.Name != "llama.cpp" {
		t.Errorf("engine name = %q, want llama.cpp", w.Engine.Name)
	}
}

// ---------------------------------------------------------------------------
// Serve catalog: dynamic adapter lookup + RouterExposed filter.
// ---------------------------------------------------------------------------

// writeStagedFixtureWith writes a schema-valid synthetic staged output
// directory (recipe-schema.md §10) for an arbitrary engine identity — the
// same strict layout writeStagedFixture produces, parameterized by engine
// name, variant, executable file name and adapter.
func writeStagedFixtureWith(t *testing.T, dir string, executable []byte, name, variant, executableName, adapter string) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, "licenses"), 0o755); err != nil {
		t.Fatalf("mkdir staged licenses: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, executableName), executable, 0o755); err != nil {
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
		"name":              name,
		"variant":           variant,
		"upstream_version":  "b13449",
		"commit":            testCommit40,
		"recipe_revision":   1,
		"mode":              "build",
		"adapter":           adapter,
		"adapter_version":   1,
		"executable":        executableName,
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
		"name":             name,
		"variant":          variant,
		"recipe_revision":  1,
		"mode":             "build",
		"recipe_sha256":    strings.Repeat("a", 64),
		"upstream_version": "b13449",
		"commit":           testCommit40,
		"driver":           "cmake",
		"toolchain":        "nix:pkgsStatic",
		"image":            nil,
		"args":             []string{"-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF"},
		"targets":          []string{executableName},
		"environment": map[string]any{
			"flake_lock_digest": strings.Repeat("b", 64),
			"compiler":          "stub-compiler",
			"cmake_version":     "stub",
			"cuda_version":      nil,
			"container_digest":  nil,
			"source_date_epoch": 0,
		},
		"outputs": []any{map[string]any{
			"path":   executableName,
			"sha256": execDigest,
			"size":   len(executable),
		}},
		"prebuilt": nil,
	}
	writeJSONFile(t, filepath.Join(dir, "manifest.unsigned.json"), manifest)
	writeJSONFile(t, filepath.Join(dir, "meta.json"), meta)
	return dir
}

// TestServeMultiEngineAdapterAndRouterExposed verifies the serve catalog
// fixes end to end:
//
//   - Bug A: buildServeCatalog attaches the REAL adapter the resolved
//     engine declares — an ik_llama.cpp local build gets the
//     ik-llama-server adapter (and its capabilities), never the hardcoded
//     llama-server one,
//   - Bug B: a 'catalog add --no-router' entry (RouterExposed false) is
//     omitted from the served catalog and from GET /v1/models,
//   - Bug C: an hf_ref that already carries ":f32" with Quant "f32" does
//     not produce a double ":f32:f32" (the entry still provisions).
func TestServeMultiEngineAdapterAndRouterExposed(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	// One local ik_llama.cpp build (adapter "ik-llama-server") ingested
	// through the strict local-build installer — the ONLY installed
	// engine, so every catalog entry resolves to it.
	staged := writeStagedFixtureWith(t,
		filepath.Join(t.TempDir(), "staged-ik"),
		[]byte("#!/bin/sh\n# local ik_llama.cpp build\nexit 0\n"),
		"ik_llama.cpp", "cpu-avx2", "ik-llama-server", "ik-llama-server")
	if code := dispatchCLI(app, "engine", "build", "--staged-dir", staged, "--activate"); code != 0 {
		t.Fatalf("engine build --staged-dir (ik) = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// The model set the catalog entries point at.
	seedHubModelSet(t, app, "testorg", "stories", testCommit40, "f32", realModelFixture(t))

	// Entry 1: router-exposed; hf_ref already carries the ":f32" quant
	// suffix while Quant is "f32" — the ref must NOT double to ":f32:f32".
	if code := dispatchCLI(app, "catalog", "add", "--quant", "f32", "ik-stories", "hf:testorg/stories:f32"); code != 0 {
		t.Fatalf("catalog add ik-stories = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	// Entry 2: --no-router — fully provisioned but NEVER exposed on the
	// router HTTP API.
	if code := dispatchCLI(app, "catalog", "add", "--no-router", "--quant", "f32", "hidden-stories", "hf:testorg/stories"); code != 0 {
		t.Fatalf("catalog add hidden-stories = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// buildServeCatalog: exactly one exposed entry, provisioned through
	// the REAL ik-llama-server adapter with its capabilities.
	ctx := context.Background()
	entries, provisioned, err := app.buildServeCatalog(ctx)
	if err != nil {
		t.Fatalf("buildServeCatalog: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("buildServeCatalog returned %d entries, want 1 (the --no-router entry must be omitted): %+v", len(entries), entries)
	}
	e := entries[0]
	if e.PublicID != "ik-stories" {
		t.Fatalf("exposed entry = %q, want ik-stories", e.PublicID)
	}
	if !e.Provisioned {
		t.Fatalf("ik-stories not provisioned (hf_ref quant doubling?): %s", e.ProvisionError)
	}
	if provisioned != 1 {
		t.Errorf("provisioned count = %d, want 1", provisioned)
	}
	if e.Workload.Engine.Adapter != "ik-llama-server" {
		t.Errorf("workload engine adapter = %q, want ik-llama-server", e.Workload.Engine.Adapter)
	}
	if e.Adapter == nil {
		t.Fatal("catalog entry has no adapter")
	}
	if e.Adapter.Name() != "ik-llama-server" {
		t.Fatalf("attached adapter = %q, want ik-llama-server (not the hardcoded llama-server)", e.Adapter.Name())
	}
	// The ik-llama-server adapter's capability set (vision + embeddings +
	// flash attention + KV-cache quant) differs from a stub: assert the
	// real adapter's signature capabilities.
	if !e.Capabilities.SupportsVision || !e.Capabilities.SupportsEmbeddings ||
		!e.Capabilities.SupportsFlashAttention || !e.Capabilities.SupportsKVCacheQuant {
		t.Errorf("ik-llama-server capabilities missing fork features: %+v", e.Capabilities)
	}

	// The router HTTP API: /v1/models lists the exposed entry and omits
	// the --no-router entry entirely.
	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")
	resp, err := http.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d, want 200: %s", resp.StatusCode, body)
	}
	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &models); err != nil {
		t.Fatalf("parse /v1/models: %v\nbody: %s", err, body)
	}
	exposed, hidden := false, false
	for _, m := range models.Data {
		switch m.ID {
		case "ik-stories":
			exposed = true
		case "hidden-stories":
			hidden = true
		}
	}
	if !exposed {
		t.Errorf("ik-stories missing from /v1/models: %s", body)
	}
	if hidden {
		t.Errorf("--no-router entry hidden-stories must NOT be exposed on /v1/models: %s", body)
	}
}

// ---------------------------------------------------------------------------
// Local-imported models in the router catalog (local: / sha256: refs).
// ---------------------------------------------------------------------------

// TestServeLocalImportedCatalog proves the fully local journey:
//
//   - 'llmmgr import stories260K-f32.gguf --copy --alias local-tiny' then
//     'llmmgr catalog add my-local-api local-tiny' records the set's
//     canonical "local:" ref in downloadableModels.json,
//   - explicit "local:<repo>@<rev>" and "sha256:<64-hex>" refs register
//     too,
//   - buildServeCatalog provisions ALL entries with ZERO Hugging Face
//     refs and ZERO network (the unreachable default registry is never
//     contacted), and serve lists every entry on /v1/models.
func TestServeLocalImportedCatalog(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	// Ingest a local engine build (no registry involved).
	staged := writeStagedFixture(t, filepath.Join(t.TempDir(), "staged"), []byte("#!/bin/sh\n# local build\nexit 0\n"))
	if code := dispatchCLI(app, "engine", "build", "--staged-dir", staged, "--activate"); code != 0 {
		t.Fatalf("engine build --staged-dir = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// Import the real GGUF under an alias.
	if code := dispatchCLI(app, "import", realModelFixture(t), "--copy", "--alias", "local-tiny"); code != 0 {
		t.Fatalf("import = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	set, err := mustModelManager(t, app).Lookup(context.Background(), "local-tiny")
	if err != nil {
		t.Fatalf("lookup imported alias: %v", err)
	}

	// Register via the alias, an explicit local: ref and a sha256: ref.
	if code := dispatchCLI(app, "catalog", "add", "my-local-api", "local-tiny"); code != 0 {
		t.Fatalf("catalog add (alias) = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if code := dispatchCLI(app, "catalog", "add", "explicit-local-api", "local:"+set.Repo+"@"+set.Revision); code != 0 {
		t.Fatalf("catalog add (local ref) = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if code := dispatchCLI(app, "catalog", "add", "digest-api", "sha256:"+set.SetDigest); code != 0 {
		t.Fatalf("catalog add (digest ref) = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// downloadableModels.json stores the canonical local: ref.
	doc, err := app.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	m := doc.Models["my-local-api"]
	if !strings.HasPrefix(m.HFRef, "local:") {
		t.Fatalf("my-local-api hf_ref = %q, want a canonical local: ref", m.HFRef)
	}
	if m.HFRef != set.Source {
		t.Errorf("my-local-api hf_ref = %q, want the set source %q", m.HFRef, set.Source)
	}

	// buildServeCatalog provisions every entry — no HF refs anywhere.
	entries, provisioned, err := app.buildServeCatalog(context.Background())
	if err != nil {
		t.Fatalf("buildServeCatalog: %v", err)
	}
	if len(entries) != 3 || provisioned != 3 {
		t.Fatalf("buildServeCatalog = %d entries / %d provisioned, want 3/3", len(entries), provisioned)
	}
	for _, e := range entries {
		if !e.Provisioned {
			t.Errorf("entry %s not provisioned: %s", e.PublicID, e.ProvisionError)
		}
	}

	// serve lists every entry on /v1/models.
	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")
	resp, err := http.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d, want 200: %s", resp.StatusCode, body)
	}
	for _, id := range []string{"my-local-api", "explicit-local-api", "digest-api"} {
		if !strings.Contains(string(body), id) {
			t.Errorf("/v1/models missing %s: %s", id, body)
		}
	}
}

// ---------------------------------------------------------------------------
// Bug C: canonical ref construction.
// ---------------------------------------------------------------------------

// TestCatalogModelRef verifies the catalog hf_ref → modelstore query
// construction: a quant/revision suffix already present in the hf_ref is
// never doubled, and a missing one is appended in canonical order.
func TestCatalogModelRef(t *testing.T) {
	cases := []struct {
		name string
		m    store.DownloadableModel
		want string
	}{
		{"bare ref gains quant and revision",
			store.DownloadableModel{HFRef: "hf:org/repo", Quant: "f32", Revision: "main"},
			"hf:org/repo:f32@main"},
		{"existing quant is not doubled",
			store.DownloadableModel{HFRef: "hf:org/repo:f32", Quant: "f32"},
			"hf:org/repo:f32"},
		{"existing quant plus new revision",
			store.DownloadableModel{HFRef: "hf:org/repo:q4_k_m", Quant: "q4_k_m", Revision: "abc123"},
			"hf:org/repo:q4_k_m@abc123"},
		{"existing revision is not overwritten",
			store.DownloadableModel{HFRef: "hf:org/repo@rev1", Revision: "rev2"},
			"hf:org/repo@rev1"},
		{"quant inserted before an existing revision",
			store.DownloadableModel{HFRef: "hf:org/repo@rev1", Quant: "f32", Revision: "rev2"},
			"hf:org/repo:f32@rev1"},
		{"fully pinned ref passes through",
			store.DownloadableModel{HFRef: "hf:org/repo:f32@abc", Quant: "f32", Revision: "xyz"},
			"hf:org/repo:f32@abc"},
		{"no quant or revision",
			store.DownloadableModel{HFRef: "hf:org/repo"},
			"hf:org/repo"},
		{"local ref gains quant and revision",
			store.DownloadableModel{HFRef: "local:tiny", Quant: "f32", Revision: "sha256-abc"},
			"local:tiny:f32@sha256-abc"},
		{"local ref quant is not doubled",
			store.DownloadableModel{HFRef: "local:tiny:f32", Quant: "f32"},
			"local:tiny:f32"},
		{"local ref revision is not overwritten",
			store.DownloadableModel{HFRef: "local:tiny@sha256-aaa", Revision: "sha256-bbb"},
			"local:tiny@sha256-aaa"},
		{"local quant inserted before an existing revision",
			store.DownloadableModel{HFRef: "local:tiny@sha256-aaa", Quant: "q8_0"},
			"local:tiny:q8_0@sha256-aaa"},
		{"sha256 digest ref passes through verbatim",
			store.DownloadableModel{HFRef: "sha256:" + strings.Repeat("ab", 32), Quant: "f32", Revision: "main"},
			"sha256:" + strings.Repeat("ab", 32)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := workloads.CatalogModelRef(tc.m); got != tc.want {
				t.Errorf("workloads.CatalogModelRef(%+v) = %q, want %q", tc.m, got, tc.want)
			}
		})
	}
}
