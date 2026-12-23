package installer

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Embedded recipe catalog: DiscoverRecipes over the REAL embedded FS,
// LookupRecipe, SyncKnownRecipes, EvaluateRecipeCompatibility and
// InstallFromPrebuiltRecipeFS.
// ---------------------------------------------------------------------------

// embeddedCatalog discovers the REAL shipped catalog from the embedded FS.
func embeddedCatalog(t *testing.T) []RecipeEntry {
	t.Helper()
	entries, err := DiscoverRecipes(llmmanager.EmbeddedRecipes, "recipes")
	if err != nil {
		t.Fatalf("DiscoverRecipes(embedded): %v", err)
	}
	return entries
}

func countMode(entries []RecipeEntry, mode string) int {
	n := 0
	for _, e := range entries {
		if e.Mode == mode {
			n++
		}
	}
	return n
}

// TestDiscoverRecipesEmbeddedCatalog verifies the embedded FS carries all
// shipped recipes with zero duplicate
// (name, variant) keys, clean parsing and deterministic ordering.
func TestDiscoverRecipesEmbeddedCatalog(t *testing.T) {
	entries := embeddedCatalog(t)
	files, err := fs.Glob(llmmanager.EmbeddedRecipes, "recipes/*/prebuilt-*.toml")
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != len(files)+6 {
		t.Fatalf("discovered %d recipes, want %d", len(entries), len(files)+6)
	}
	if got := countMode(entries, store.ModePrebuilt); got != len(files) {
		t.Errorf("prebuilt recipes = %d, want %d", got, len(files))
	}
	if got := countMode(entries, store.ModeBuild); got != 6 {
		t.Errorf("build recipes = %d, want 6", got)
	}

	// Zero duplicate (name, variant) keys across directories.
	seen := map[string]string{}
	for _, e := range entries {
		key := e.Key()
		if prev, ok := seen[key]; ok {
			t.Errorf("duplicate recipe key %q in %s and %s", key, prev, e.VariantPath)
		}
		seen[key] = e.VariantPath
	}

	// Deterministic order: prebuilt first, then Name, then Variant.
	for i := 1; i < len(entries); i++ {
		a, b := entries[i-1], entries[i]
		rankA, rankB := modeSortRank(a.Mode), modeSortRank(b.Mode)
		if rankA > rankB {
			t.Fatalf("entries %d/%d out of order: %s (%s) before %s (%s)", i-1, i, a.Key(), a.Mode, b.Key(), b.Mode)
		}
		if rankA == rankB {
			if a.Name > b.Name || (a.Name == b.Name && a.Variant > b.Variant) {
				t.Fatalf("entries %d/%d out of order: %s before %s", i-1, i, a.Key(), b.Key())
			}
		}
	}

	// Spot-check the real shipped identities.
	byKey := map[string]RecipeEntry{}
	for _, e := range entries {
		byKey[e.Key()] = e
	}
	cpu := byKey["llama.cpp/prebuilt-cpu"]
	if cpu.Mode != store.ModePrebuilt || cpu.UpstreamVersion == "" || cpu.Revision != 1 {
		t.Errorf("llama.cpp/prebuilt-cpu identity = %+v", cpu)
	}
	if len(cpu.Commit) != 40 {
		t.Errorf("llama.cpp/prebuilt-cpu commit = %q", cpu.Commit)
	}
	if cpu.Adapter != "llama-server" || cpu.AdapterVersion != 1 {
		t.Errorf("llama.cpp/prebuilt-cpu adapter = %q/%d", cpu.Adapter, cpu.AdapterVersion)
	}
	if cpu.Compatibility.Backend != "cpu" || cpu.Compatibility.Linkage != store.LinkagePrebuiltUpstream || cpu.Compatibility.GlibcMin != "2.35" {
		t.Errorf("llama.cpp/prebuilt-cpu compatibility = %+v", cpu.Compatibility)
	}
	if cpu.SourcePath != "recipes/llama.cpp-prebuilt/source.toml" || cpu.VariantPath != "recipes/llama.cpp-prebuilt/prebuilt-cpu.toml" {
		t.Errorf("llama.cpp/prebuilt-cpu paths = %q / %q", cpu.SourcePath, cpu.VariantPath)
	}
	if len(cpu.RecipeSHA256) != 64 {
		t.Errorf("llama.cpp/prebuilt-cpu recipe sha = %q", cpu.RecipeSHA256)
	}

	amp := byKey["llamAmpere/prebuilt-cuda12-sm86"]
	if amp.Mode != store.ModePrebuilt || amp.UpstreamVersion == "" {
		t.Errorf("llamAmpere identity = %+v", amp)
	}
	if len(amp.Commit) != 40 {
		t.Errorf("llamAmpere commit = %q", amp.Commit)
	}
	if amp.Compatibility.CUDA == nil || len(amp.Compatibility.CUDA.SMTargets) != 1 || amp.Compatibility.CUDA.SMTargets[0] != "86" {
		t.Errorf("llamAmpere cuda block = %+v", amp.Compatibility.CUDA)
	}
	if len(amp.Compatibility.CUDA.PTXTargets) != 0 {
		t.Errorf("llamAmpere must ship no PTX targets: %+v", amp.Compatibility.CUDA.PTXTargets)
	}
	if amp.UpstreamLicense != "MIT" {
		t.Errorf("llamAmpere upstream license = %q", amp.UpstreamLicense)
	}

	mistral := byKey["mistral.rs/prebuilt-cuda128-sm86"]
	if mistral.Mode != store.ModePrebuilt || mistral.Compatibility.Backend != "cuda" {
		t.Errorf("mistral.rs/prebuilt-cuda128-sm86 = %+v", mistral)
	}

	avx2 := byKey["llama.cpp/cpu-avx2"]
	if avx2.Mode != store.ModeBuild || avx2.Compatibility.Linkage != store.LinkageFullyStatic {
		t.Errorf("llama.cpp/cpu-avx2 = %+v", avx2)
	}
	if !strings.Contains(strings.Join(avx2.Compatibility.CPUFeatures, ","), "avx2") {
		t.Errorf("llama.cpp/cpu-avx2 cpu_features = %+v", avx2.Compatibility.CPUFeatures)
	}

	ik := byKey["ik_llama.cpp/cpu-avx2"]
	if ik.Mode != store.ModeBuild || ik.Adapter != "ik-llama-server" {
		t.Errorf("ik_llama.cpp/cpu-avx2 = %+v", ik)
	}

	// Tier-1 additions (2026-12-19): ARM64 + CUDA 13.5 llama.cpp variants,
	// the mistral.rs Metal/CPU-ARM64/SM-fan-out family and the new
	// prism-llama.cpp and llama-cpp-turboquant families. (The planned
	// ik_llama.cpp/cuda12 build recipe is HELD: the frozen Recipe Schema v1
	// cannot express a container-built static CUDA binary — fully-static
	// requires the nix:pkgsStatic toolchain and forbids image, while
	// driver-dependent requires the container image AND a standard
	// PT_INTERP that a static ELF does not have.)
	arm := byKey["llama.cpp/prebuilt-cpu-aarch64"]
	if arm.Compatibility.Arch != "aarch64" || arm.Compatibility.GlibcMin != "2.38" || arm.Compatibility.Backend != "cpu" {
		t.Errorf("llama.cpp/prebuilt-cpu-aarch64 compatibility = %+v", arm.Compatibility)
	}
	if arm.UpstreamVersion != cpu.UpstreamVersion || arm.Commit != cpu.Commit {
		t.Errorf("llama.cpp/prebuilt-cpu-aarch64 identity = %+v", arm)
	}

	c13 := byKey["llama.cpp/prebuilt-cuda13"]
	if c13.Compatibility.CUDA == nil || c13.Compatibility.CUDA.ToolkitVersion != "13.5.0" || c13.Compatibility.CUDA.MinDriverVersion != "580.65.06" {
		t.Errorf("llama.cpp/prebuilt-cuda13 cuda block = %+v", c13.Compatibility.CUDA)
	}
	if c13.Compatibility.GlibcMin != "2.38" {
		t.Errorf("llama.cpp/prebuilt-cuda13 glibc_min = %q, want 2.38", c13.Compatibility.GlibcMin)
	}
	c13sm := map[string]bool{}
	for _, sm := range c13.Compatibility.CUDA.SMTargets {
		c13sm[sm] = true
	}
	for _, want := range []string{"86", "89", "103", "120a", "121a"} {
		if !c13sm[want] {
			t.Errorf("llama.cpp/prebuilt-cuda13 sm_targets missing %q: %+v", want, c13.Compatibility.CUDA.SMTargets)
		}
	}
	c13ptx := map[string]bool{}
	for _, ptx := range c13.Compatibility.CUDA.PTXTargets {
		c13ptx[ptx] = true
	}
	for _, want := range []string{"75", "80", "90"} {
		if !c13ptx[want] {
			t.Errorf("llama.cpp/prebuilt-cuda13 ptx_targets missing %q: %+v", want, c13.Compatibility.CUDA.PTXTargets)
		}
	}

	mistralMetal := byKey["mistral.rs/prebuilt-metal"]
	if mistralMetal.Compatibility.OS != "darwin" || mistralMetal.Compatibility.Backend != "metal" || mistralMetal.UpstreamLicense != "MIT" {
		t.Errorf("mistral.rs/prebuilt-metal = %+v", mistralMetal)
	}
	mistralSM80 := byKey["mistral.rs/prebuilt-cuda128-sm80"]
	if len(mistralSM80.Compatibility.CUDA.SMTargets) != 1 || mistralSM80.Compatibility.CUDA.SMTargets[0] != "80" {
		t.Errorf("mistral.rs/prebuilt-cuda128-sm80 sm_targets = %+v", mistralSM80.Compatibility.CUDA.SMTargets)
	}
	// Every mistral.rs CUDA asset ships SASS-only cubins in .nv_fatbin
	// (zero fatbin PTX records), so none has a full-binary JIT path.
	if len(mistralSM80.Compatibility.CUDA.PTXTargets) != 0 {
		t.Errorf("mistral.rs/prebuilt-cuda128-sm80 must ship no PTX targets: %+v", mistralSM80.Compatibility.CUDA.PTXTargets)
	}
	mistralSM89 := byKey["mistral.rs/prebuilt-cuda128-sm89"]
	if len(mistralSM89.Compatibility.CUDA.SMTargets) != 1 || mistralSM89.Compatibility.CUDA.SMTargets[0] != "89" || len(mistralSM89.Compatibility.CUDA.PTXTargets) != 0 {
		t.Errorf("mistral.rs/prebuilt-cuda128-sm89 cuda block = %+v", mistralSM89.Compatibility.CUDA)
	}
	mistralSM90 := byKey["mistral.rs/prebuilt-cuda128-sm90"]
	if len(mistralSM90.Compatibility.CUDA.SMTargets) != 1 || mistralSM90.Compatibility.CUDA.SMTargets[0] != "90" {
		t.Errorf("mistral.rs/prebuilt-cuda128-sm90 sm_targets = %+v", mistralSM90.Compatibility.CUDA.SMTargets)
	}
	// sm_90a PTX is architecture-specific: NO JIT forward-compat path.
	if len(mistralSM90.Compatibility.CUDA.PTXTargets) != 0 {
		t.Errorf("mistral.rs/prebuilt-cuda128-sm90 must ship no PTX targets: %+v", mistralSM90.Compatibility.CUDA.PTXTargets)
	}
	mistralSM121 := byKey["mistral.rs/prebuilt-cuda129-sm121-aarch64"]
	if mistralSM121.Compatibility.Arch != "aarch64" || mistralSM121.Compatibility.CUDA == nil || mistralSM121.Compatibility.CUDA.ToolkitVersion != "12.9" {
		t.Errorf("mistral.rs/prebuilt-cuda129-sm121-aarch64 = %+v", mistralSM121)
	}

	prism := byKey["prism-llama.cpp/prebuilt-cpu"]
	if prism.Name != "prism-llama.cpp" || prism.UpstreamVersion == "" || len(prism.Commit) != 40 {
		t.Errorf("prism-llama.cpp/prebuilt-cpu identity = %+v", prism)
	}
	if prism.Adapter != "llama-server" || prism.AdapterVersion != 1 {
		t.Errorf("prism-llama.cpp adapter = %q/%d", prism.Adapter, prism.AdapterVersion)
	}

	tqp := byKey["llama-cpp-turboquant/prebuilt-vulkan"]
	if tqp.UpstreamVersion == "" || len(tqp.Commit) != 40 {
		t.Errorf("llama-cpp-turboquant/prebuilt-vulkan identity = %+v", tqp)
	}
	if tqp.Compatibility.Vulkan == nil || tqp.Compatibility.Vulkan.MinAPIVersion != "1.2.0" || tqp.Compatibility.Vulkan.LoaderDiscovery != "linked" {
		t.Errorf("llama-cpp-turboquant/prebuilt-vulkan vulkan block = %+v", tqp.Compatibility.Vulkan)
	}

	// The from-source llama.cpp family (name "llama.cpp", build mode) and
	// the prebuilt family (same name, prebuilt variants) coexist without
	// key collisions.
	if _, ok := byKey["llama.cpp/prebuilt-cuda12"]; !ok {
		t.Error("llama.cpp/prebuilt-cuda12 missing")
	}
	if _, ok := byKey["llama.cpp/cuda12"]; !ok {
		t.Error("llama.cpp/cuda12 missing")
	}
	if _, ok := byKey["mistral.rs/cpu-generic"]; !ok {
		t.Error("mistral.rs/cpu-generic missing")
	}
}

// TestDiscoverRecipesRejectsDuplicates verifies a duplicate
// (name, variant) key across two directories is rejected loudly.
func TestDiscoverRecipesRejectsDuplicates(t *testing.T) {
	dir := t.TempDir()
	source := "schema = 1\nname = \"llama.cpp\"\n\n[source]\nrepo = \"https://github.com/ggml-org/llama.cpp.git\"\ncommit = \"" + prebuiltTestCommit + "\"\nupstream_version = \"b13449\"\nsubmodules = []\ndep = []\n"
	variant := "revision = 1\nvariant = \"prebuilt-cpu\"\nmode = \"prebuilt\"\n\n[prebuilt]\nurls = [\"https://example.invalid/a.tar.gz\"]\nsha256 = \"" + strings.Repeat("a", 64) + "\"\narchive_format = \"tar.gz\"\nexecutable_path = \"llama-server\"\n\n[compatibility]\nos = \"linux\"\narch = \"x86_64\"\nbackend = \"cpu\"\ncpu_features = []\nlinkage = \"prebuilt-upstream\"\nglibc_min = \"2.35\"\nformats = [\"gguf\"]\n\n[package]\nexecutable = \"llama-server\"\nadapter = \"llama-server\"\nadapter_version = 1\nlicense_files = [\"LICENSE\"]\n"
	for _, family := range []string{"llama.cpp-prebuilt", "other-family"} {
		famDir := filepath.Join(dir, family)
		if err := os.MkdirAll(famDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(famDir, "source.toml"), []byte(source), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(famDir, "prebuilt-cpu.toml"), []byte(variant), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := DiscoverRecipes(os.DirFS(dir), "."); err == nil {
		t.Fatal("duplicate (name, variant) across directories = nil error, want failure")
	} else if !strings.Contains(err.Error(), "duplicate recipe") {
		t.Fatalf("error = %v, want a duplicate-recipe error", err)
	}
}

// TestDiscoverRecipesSkipsSchemaAndSource verifies the schema/ directory
// and the sibling source.toml files never become catalog entries.
func TestDiscoverRecipesSkipsSchemaAndSource(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "schema", "v1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "schema", "v1", "stray.toml"), []byte("schema = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	entries := writeCatalogFixture(t, dir)
	if len(entries) != 1 {
		t.Fatalf("discovered %d entries, want exactly 1 (schema/ and source.toml skipped)", len(entries))
	}
}

// writeCatalogFixture writes one minimal prebuilt recipe family and
// discovers it.
func writeCatalogFixture(t *testing.T, dir string) []RecipeEntry {
	t.Helper()
	famDir := filepath.Join(dir, "llama.cpp-prebuilt")
	if err := os.MkdirAll(famDir, 0o755); err != nil {
		t.Fatal(err)
	}
	source := "schema = 1\nname = \"llama.cpp\"\n\n[source]\nrepo = \"https://github.com/ggml-org/llama.cpp.git\"\ncommit = \"" + prebuiltTestCommit + "\"\nupstream_version = \"b13465\"\nsubmodules = []\ndep = []\n"
	variant := "revision = 1\nvariant = \"prebuilt-cpu\"\nmode = \"prebuilt\"\n\n[prebuilt]\nurls = [\"https://example.invalid/a.tar.gz\"]\nsha256 = \"" + strings.Repeat("a", 64) + "\"\narchive_format = \"tar.gz\"\nexecutable_path = \"llama-server\"\n\n[compatibility]\nos = \"linux\"\narch = \"x86_64\"\nbackend = \"cpu\"\ncpu_features = []\nlinkage = \"prebuilt-upstream\"\nglibc_min = \"2.35\"\nformats = [\"gguf\"]\n\n[package]\nexecutable = \"llama-server\"\nadapter = \"llama-server\"\nadapter_version = 1\nlicense_files = [\"LICENSE\"]\n"
	if err := os.WriteFile(filepath.Join(famDir, "source.toml"), []byte(source), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(famDir, "prebuilt-cpu.toml"), []byte(variant), 0o644); err != nil {
		t.Fatal(err)
	}
	entries, err := DiscoverRecipes(os.DirFS(dir), ".")
	if err != nil {
		t.Fatalf("DiscoverRecipes: %v", err)
	}
	return entries
}

// TestLookupRecipe verifies exact <name>/<variant> resolution and the
// ErrRecipeNotFound surface listing available prebuilt recipes.
func TestLookupRecipe(t *testing.T) {
	entries := embeddedCatalog(t)

	e, err := LookupRecipe(entries, "llama.cpp/prebuilt-cpu")
	if err != nil {
		t.Fatalf("LookupRecipe(llama.cpp/prebuilt-cpu): %v", err)
	}
	if e.Name != "llama.cpp" || e.Variant != "prebuilt-cpu" {
		t.Errorf("lookup = %+v", e)
	}
	if _, err := LookupRecipe(entries, "llamAmpere/prebuilt-cuda12-sm86"); err != nil {
		t.Fatalf("LookupRecipe(llamAmpere/prebuilt-cuda12-sm86): %v", err)
	}
	if _, err := LookupRecipe(entries, "mistral.rs/prebuilt-cpu"); err != nil {
		t.Fatalf("LookupRecipe(mistral.rs/prebuilt-cpu): %v", err)
	}

	_, err = LookupRecipe(entries, "nope/nope")
	if !errors.Is(err, ErrRecipeNotFound) {
		t.Fatalf("unknown selector = %v, want ErrRecipeNotFound", err)
	}
	if !strings.Contains(err.Error(), "llama.cpp/prebuilt-cpu") {
		t.Errorf("ErrRecipeNotFound message must list available prebuilt recipes: %v", err)
	}
	// A build-mode recipe resolves too (the CLI rejects it afterwards).
	if _, err := LookupRecipe(entries, "ik_llama.cpp/cpu-avx2"); err != nil {
		t.Fatalf("LookupRecipe(ik_llama.cpp/cpu-avx2): %v", err)
	}
	// Malformed selectors are usage errors.
	if _, err := LookupRecipe(entries, "llama.cpp"); err == nil {
		t.Error("selector without a variant = nil error, want failure")
	}
	if _, err := LookupRecipe(entries, "a/b/c"); err == nil {
		t.Error("selector with two slashes = nil error, want failure")
	}
}

// TestSyncKnownRecipes verifies the catalog sync writes a valid schema-1
// knownRecipes.json readable through the store manager.
func TestSyncKnownRecipes(t *testing.T) {
	ctx := context.Background()
	entries := embeddedCatalog(t)
	paths := config.PathsFromRoot(t.TempDir())
	stores := store.NewManager(paths)

	n, err := SyncKnownRecipes(ctx, stores, entries)
	if err != nil {
		t.Fatalf("SyncKnownRecipes: %v", err)
	}
	if n != len(entries) {
		t.Fatalf("synced %d recipes, want %d", n, len(entries))
	}
	doc, err := stores.KnownRecipes().Read(ctx)
	if err != nil {
		t.Fatalf("read knownRecipes: %v", err)
	}
	if doc.Schema != 1 {
		t.Errorf("schema = %d, want 1", doc.Schema)
	}
	if len(doc.Recipes) != len(entries) {
		t.Fatalf("knownRecipes holds %d recipes, want %d", len(doc.Recipes), len(entries))
	}
	for key, kr := range doc.Recipes {
		if key != kr.Name+"/"+kr.Variant {
			t.Errorf("key %q does not match %s/%s", key, kr.Name, kr.Variant)
		}
		if kr.Mode != store.ModeBuild && kr.Mode != store.ModePrebuilt {
			t.Errorf("recipe %q has mode %q", key, kr.Mode)
		}
		if kr.Revision < 1 || kr.RecipeSHA256 == "" || kr.UpdatedAt == "" {
			t.Errorf("recipe %q incomplete: %+v", key, kr)
		}
	}
	cpu, ok := doc.Recipes["llama.cpp/prebuilt-cpu"]
	if !ok {
		t.Fatal("knownRecipes missing llama.cpp/prebuilt-cpu")
	}
	if cpu.Compatibility.GlibcMin != "2.35" || cpu.Compatibility.Backend != "cpu" {
		t.Errorf("knownRecipe compatibility = %+v", cpu.Compatibility)
	}
}

// ---------------------------------------------------------------------------
// EvaluateRecipeCompatibility on synthetic hosts.
// ---------------------------------------------------------------------------

// syntheticHost builds a deterministic host snapshot.
func syntheticHost() hwdetect.Snapshot {
	return hwdetect.Snapshot{
		OS:   "linux",
		Arch: "x86_64",
		CPU: hwdetect.CPUInfo{
			Confidence: hwdetect.ConfidenceVerified,
			Features:   map[string]bool{"sse2": true},
		},
		Glibc: hwdetect.GlibcInfo{
			Version:    "2.39",
			Confidence: hwdetect.ConfidenceVerified,
		},
		CUDA: hwdetect.CUDAInfo{Confidence: hwdetect.ConfidenceUnknown},
		Vulkan: hwdetect.VulkanInfo{
			Confidence: hwdetect.ConfidenceUnknown,
		},
	}
}

// withCUDA turns the snapshot into a verified CUDA host with the given
// driver and GPUs.
func withCUDA(host hwdetect.Snapshot, driver string, gpus ...hwdetect.CUDAGPU) hwdetect.Snapshot {
	host.CUDA = hwdetect.CUDAInfo{
		Available:     true,
		Confidence:    hwdetect.ConfidenceVerified,
		DriverVersion: driver,
		GPUs:          gpus,
	}
	return host
}

func rtx3090() hwdetect.CUDAGPU {
	return hwdetect.CUDAGPU{Name: "NVIDIA GeForce RTX 3090", SM: "86", ComputeCap: "8.6"}
}

func rtx4090() hwdetect.CUDAGPU {
	return hwdetect.CUDAGPU{Name: "NVIDIA GeForce RTX 4090", SM: "89", ComputeCap: "8.9"}
}

func lookupEmbedded(t *testing.T, selector string) RecipeEntry {
	t.Helper()
	e, err := LookupRecipe(embeddedCatalog(t), selector)
	if err != nil {
		t.Fatalf("LookupRecipe(%s): %v", selector, err)
	}
	return e
}

func TestEvaluateRecipeCompatibilityAmpere(t *testing.T) {
	entry := lookupEmbedded(t, "llamAmpere/prebuilt-cuda12-sm86")

	// RTX 3090 (SM 86) + driver 570 + glibc 2.39: compatible.
	ampereHost := withCUDA(syntheticHost(), "570.124.04", rtx3090())
	if ok, reason := EvaluateRecipeCompatibility(entry, ampereHost); !ok {
		t.Errorf("RTX 3090 host must match llamAmpere/prebuilt-cuda12-sm86: %s", reason)
	}

	// Non-Ampere SM 89 (RTX 4090): rejected — llamAmpere ships EXCLUSIVELY
	// sm_86 SASS with zero PTX coverage.
	nonAmpere := withCUDA(syntheticHost(), "570.124.04", rtx4090())
	if ok, reason := EvaluateRecipeCompatibility(entry, nonAmpere); ok {
		t.Error("SM 89 host must NOT match llamAmpere (sm_86-only SASS, no PTX)")
	} else if !strings.Contains(reason, "sm_targets") || !strings.Contains(reason, "no PTX") {
		t.Errorf("rejection reason must cite sm_targets and the missing PTX coverage: %s", reason)
	}

	// Ampere GPU but an old driver: rejected on the driver floor.
	oldDriver := withCUDA(syntheticHost(), "535.129.03", rtx3090())
	if ok, reason := EvaluateRecipeCompatibility(entry, oldDriver); ok {
		t.Error("driver 535 must be rejected against the 550.54.14 floor")
	} else if !strings.Contains(reason, "driver") {
		t.Errorf("rejection reason must cite the NVIDIA driver: %s", reason)
	}

	// No GPU at all: rejected.
	noGPU := withCUDA(syntheticHost(), "")
	if ok, reason := EvaluateRecipeCompatibility(entry, noGPU); ok {
		t.Error("CUDA host without GPUs must be rejected")
	} else if !strings.Contains(reason, "NVIDIA GPU") {
		t.Errorf("rejection reason must cite the missing NVIDIA GPU: %s", reason)
	}

	// CUDA capability unverified (nvidia-smi missing): rejected.
	unverified := syntheticHost()
	if ok, reason := EvaluateRecipeCompatibility(entry, unverified); ok {
		t.Error("unverified CUDA capability must be rejected")
	} else if !strings.Contains(reason, "unverified") {
		t.Errorf("rejection reason must cite the unverified CUDA capability: %s", reason)
	}
}

func TestEvaluateRecipeCompatibilityCPUOnly(t *testing.T) {
	cpuOnly := syntheticHost() // no CUDA, no Vulkan, glibc 2.39

	// llama.cpp/prebuilt-cpu fits a CPU-only host.
	cpu := lookupEmbedded(t, "llama.cpp/prebuilt-cpu")
	if ok, reason := EvaluateRecipeCompatibility(cpu, cpuOnly); !ok {
		t.Errorf("CPU-only host must match llama.cpp/prebuilt-cpu: %s", reason)
	}
	mistral := lookupEmbedded(t, "mistral.rs/prebuilt-cpu")
	if ok, reason := EvaluateRecipeCompatibility(mistral, cpuOnly); !ok {
		t.Errorf("CPU-only host must match mistral.rs/prebuilt-cpu: %s", reason)
	}

	// CUDA and Vulkan recipes are rejected on the CPU-only host.
	cuda := lookupEmbedded(t, "llama.cpp/prebuilt-cuda12")
	if ok, reason := EvaluateRecipeCompatibility(cuda, cpuOnly); ok {
		t.Error("CPU-only host must reject the cuda recipe")
	} else if !strings.Contains(reason, "CUDA") {
		t.Errorf("rejection reason must cite CUDA: %s", reason)
	}
	vulkan := lookupEmbedded(t, "llama.cpp/prebuilt-vulkan")
	if ok, reason := EvaluateRecipeCompatibility(vulkan, cpuOnly); ok {
		t.Error("CPU-only host must reject the vulkan recipe")
	} else if !strings.Contains(reason, "Vulkan") {
		t.Errorf("rejection reason must cite Vulkan: %s", reason)
	}

	// The fully static from-source CPU builds need no glibc floor.
	generic := lookupEmbedded(t, "llama.cpp/cpu-generic")
	if ok, reason := EvaluateRecipeCompatibility(generic, cpuOnly); !ok {
		t.Errorf("CPU-only host must match llama.cpp/cpu-generic: %s", reason)
	}
}

func TestEvaluateRecipeCompatibilityAVX2(t *testing.T) {
	// Host WITHOUT AVX2 (but with fma/f16c/bmi2): cpu-avx2 rejected,
	// cpu-generic fine.
	host := syntheticHost()
	host.CPU.Features = map[string]bool{"sse2": true, "fma": true, "f16c": true, "bmi2": true}

	avx2 := lookupEmbedded(t, "llama.cpp/cpu-avx2")
	if ok, reason := EvaluateRecipeCompatibility(avx2, host); ok {
		t.Error("host without AVX2 must reject llama.cpp/cpu-avx2")
	} else if !strings.Contains(reason, "avx2") {
		t.Errorf("rejection reason must cite the missing avx2 feature: %s", reason)
	}
	generic := lookupEmbedded(t, "llama.cpp/cpu-generic")
	if ok, reason := EvaluateRecipeCompatibility(generic, host); !ok {
		t.Errorf("host without AVX2 must still match cpu-generic: %s", reason)
	}

	// Host WITH AVX2: cpu-avx2 fits.
	host.CPU.Features["avx2"] = true
	if ok, reason := EvaluateRecipeCompatibility(avx2, host); !ok {
		t.Errorf("AVX2 host must match llama.cpp/cpu-avx2: %s", reason)
	}

	// Unverified CPU features: a feature-gated recipe is never assumed.
	unverified := syntheticHost()
	unverified.CPU.Confidence = hwdetect.ConfidenceUnknown
	if ok, reason := EvaluateRecipeCompatibility(avx2, unverified); ok {
		t.Error("unverified CPU features must reject cpu-avx2")
	} else if !strings.Contains(reason, "unverified") {
		t.Errorf("rejection reason must cite the unverified CPU features: %s", reason)
	}
}

func TestEvaluateRecipeCompatibilityGlibc(t *testing.T) {
	// Host with an old glibc: the prebuilt-upstream floor rejects.
	host := syntheticHost()
	host.Glibc.Version = "2.31"
	cpu := lookupEmbedded(t, "llama.cpp/prebuilt-cpu")
	if ok, reason := EvaluateRecipeCompatibility(cpu, host); ok {
		t.Error("glibc 2.31 host must reject the 2.35-floor prebuilt recipe")
	} else if !strings.Contains(reason, "glibc") {
		t.Errorf("rejection reason must cite glibc: %s", reason)
	}

	// Unverified glibc: the floor cannot be confirmed.
	unknown := syntheticHost()
	unknown.Glibc = hwdetect.GlibcInfo{Confidence: hwdetect.ConfidenceUnknown}
	if ok, reason := EvaluateRecipeCompatibility(cpu, unknown); ok {
		t.Error("unverified glibc must reject the prebuilt recipe")
	} else if !strings.Contains(reason, "unverified") {
		t.Errorf("rejection reason must cite the unverified glibc: %s", reason)
	}

	// The fully static build has no glibc floor at all.
	generic := lookupEmbedded(t, "llama.cpp/cpu-generic")
	if ok, reason := EvaluateRecipeCompatibility(generic, unknown); !ok {
		t.Errorf("fully-static recipe must not require a glibc floor: %s", reason)
	}
}

// TestEvaluateRecipeCompatibilityCudaGlibcFloor verifies the truthful
// glibc floor of the CUDA prebuilt families: llama.cpp/prebuilt-cuda12
// bundles Ubuntu-24.04-built .so libraries requiring GLIBC_2.38, so its
// glibc_min is 2.38 — an Ubuntu 22.04 host (glibc 2.35, e.g. an RTX 3090
// SM 86 box) must be REJECTED, while llamAmpere/prebuilt-cuda12-sm86
// (glibc_min 2.35) must still be ACCEPTED there. An Ubuntu 24.04 host
// (glibc 2.39) must accept BOTH.
func TestEvaluateRecipeCompatibilityCudaGlibcFloor(t *testing.T) {
	cuda := lookupEmbedded(t, "llama.cpp/prebuilt-cuda12")
	amp := lookupEmbedded(t, "llamAmpere/prebuilt-cuda12-sm86")

	// The recipe metadata must carry the truthful floor and its bumped
	// revision (recipe-schema.md §12: compatibility metadata changes
	// require a revision bump). The b13494 upstream bump reset the
	// revision to 1 (update-prebuilt-recipe: a new upstream_version
	// restarts the revision).
	if cuda.Compatibility.GlibcMin != "2.38" {
		t.Errorf("llama.cpp/prebuilt-cuda12 glibc_min = %q, want 2.38", cuda.Compatibility.GlibcMin)
	}
	if cuda.Revision != 1 {
		t.Errorf("llama.cpp/prebuilt-cuda12 revision = %d, want 1", cuda.Revision)
	}
	if amp.Compatibility.GlibcMin != "2.35" {
		t.Errorf("llamAmpere/prebuilt-cuda12-sm86 glibc_min = %q, want 2.35", amp.Compatibility.GlibcMin)
	}

	// Synthetic Ubuntu 22.04 host: RTX 3090 (SM 86), driver 570, glibc 2.35.
	host2204 := withCUDA(syntheticHost(), "570.124.04", rtx3090())
	host2204.Glibc.Version = "2.35"

	if ok, reason := EvaluateRecipeCompatibility(cuda, host2204); ok {
		t.Error("glibc 2.35 (Ubuntu 22.04) host must reject llama.cpp/prebuilt-cuda12 (bundled .so need GLIBC_2.38)")
	} else if !strings.Contains(reason, "glibc") || !strings.Contains(reason, "2.38") {
		t.Errorf("rejection reason must cite the glibc 2.38 floor: %s", reason)
	}

	if ok, reason := EvaluateRecipeCompatibility(amp, host2204); !ok {
		t.Errorf("glibc 2.35 (Ubuntu 22.04) host must accept llamAmpere/prebuilt-cuda12-sm86: %s", reason)
	}

	// Synthetic Ubuntu 24.04 host: same GPU/driver, glibc 2.39 — both fit.
	host2404 := withCUDA(syntheticHost(), "570.124.04", rtx3090()) // syntheticHost glibc = 2.39
	if host2404.Glibc.Version != "2.39" {
		t.Fatalf("test host glibc = %q, want 2.39", host2404.Glibc.Version)
	}
	if ok, reason := EvaluateRecipeCompatibility(cuda, host2404); !ok {
		t.Errorf("glibc 2.39 (Ubuntu 24.04) host must accept llama.cpp/prebuilt-cuda12: %s", reason)
	}
	if ok, reason := EvaluateRecipeCompatibility(amp, host2404); !ok {
		t.Errorf("glibc 2.39 (Ubuntu 24.04) host must accept llamAmpere/prebuilt-cuda12-sm86: %s", reason)
	}
}

// TestEvaluateRecipeCompatibilityTier1Additions verifies the truthful
// host-matching of the Tier-1 additions: the ARM64 llama.cpp variants
// (arch + glibc 2.38 floor), the CUDA 13.5 variants (driver floor
// 580.65.06 + the ggml-cuda default SM/PTX set) and the mistral.rs
// SM fan-out (exact-SM assets WITHOUT a JIT path).
func TestEvaluateRecipeCompatibilityTier1Additions(t *testing.T) {
	// --- ARM64 llama.cpp CPU: fits an aarch64 CPU-only host with glibc
	// 2.38; rejected on x86_64 (arch) and on an old-glibc aarch64 host.
	arm := lookupEmbedded(t, "llama.cpp/prebuilt-cpu-aarch64")
	armHost := syntheticHost()
	armHost.Arch = "aarch64"
	armHost.Glibc.Version = "2.38"
	if ok, reason := EvaluateRecipeCompatibility(arm, armHost); !ok {
		t.Errorf("aarch64 + glibc 2.38 CPU-only host must match llama.cpp/prebuilt-cpu-aarch64: %s", reason)
	}
	x86 := syntheticHost() // x86_64, glibc 2.39
	if ok, reason := EvaluateRecipeCompatibility(arm, x86); ok {
		t.Error("x86_64 host must reject the aarch64 recipe")
	} else if !strings.Contains(reason, "arch") {
		t.Errorf("rejection reason must cite the arch mismatch: %s", reason)
	}
	oldArm := armHost
	oldArm.Glibc.Version = "2.35"
	if ok, reason := EvaluateRecipeCompatibility(arm, oldArm); ok {
		t.Error("glibc 2.35 aarch64 host must reject the 2.38-floor arm64 recipe")
	} else if !strings.Contains(reason, "glibc") {
		t.Errorf("rejection reason must cite glibc: %s", reason)
	}

	// --- CUDA 13.5 x64: SM 86 host + driver 580.65.06 + glibc 2.39 fits;
	// driver 570 is rejected on the 13.x family floor.
	c13 := lookupEmbedded(t, "llama.cpp/prebuilt-cuda13")
	c13Host := withCUDA(syntheticHost(), "580.65.06", rtx3090())
	if ok, reason := EvaluateRecipeCompatibility(c13, c13Host); !ok {
		t.Errorf("SM 86 + driver 580.65.06 + glibc 2.39 host must match llama.cpp/prebuilt-cuda13: %s", reason)
	}
	c13Old := withCUDA(syntheticHost(), "570.124.04", rtx3090())
	if ok, reason := EvaluateRecipeCompatibility(c13, c13Old); ok {
		t.Error("driver 570 must be rejected against the CUDA 13.x floor 580.65.06")
	} else if !strings.Contains(reason, "driver") {
		t.Errorf("rejection reason must cite the NVIDIA driver: %s", reason)
	}
	// SM 121 (DGX Spark / GB10) is covered by the exact-SM entry.
	spark := hwdetect.CUDAGPU{Name: "NVIDIA GB10", SM: "121", ComputeCap: "12.1"}
	c13Spark := withCUDA(syntheticHost(), "580.65.06", spark)
	if ok, reason := EvaluateRecipeCompatibility(c13, c13Spark); !ok {
		t.Errorf("SM 121 host must match llama.cpp/prebuilt-cuda13: %s", reason)
	}

	// --- mistral.rs SM fan-out: the sm90 asset is sm_90a-SASS + sm_90a
	// PTX (architecture-specific): an SM 90 host fits, an SM 86 host is
	// rejected (exact-SM miss + no suffix-less PTX forward path).
	sm90 := lookupEmbedded(t, "mistral.rs/prebuilt-cuda128-sm90")
	hopper := hwdetect.CUDAGPU{Name: "NVIDIA H100", SM: "90", ComputeCap: "9.0"}
	sm90Host := withCUDA(syntheticHost(), "570.124.04", hopper)
	if ok, reason := EvaluateRecipeCompatibility(sm90, sm90Host); !ok {
		t.Errorf("SM 90 host must match mistral.rs/prebuilt-cuda128-sm90: %s", reason)
	}
	sm86Host := withCUDA(syntheticHost(), "570.124.04", rtx3090())
	if ok, reason := EvaluateRecipeCompatibility(sm90, sm86Host); ok {
		t.Error("SM 86 host must NOT match the sm_90a-only mistral.rs asset")
	} else if !strings.Contains(reason, "sm_targets") || !strings.Contains(reason, "no PTX") {
		t.Errorf("rejection reason must cite sm_targets and the missing PTX coverage: %s", reason)
	}

	// --- mistral.rs sm80: .nv_fatbin carries SM 80 cubins only (zero
	// fatbin PTX), so an SM 80 host matches while SM 86 / SM 90 hosts are
	// rejected (preventing sm80 from hijacking RTX 30/40/50/Hopper hosts).
	sm80 := lookupEmbedded(t, "mistral.rs/prebuilt-cuda128-sm80")
	ampereA100 := hwdetect.CUDAGPU{Name: "NVIDIA A100", SM: "80", ComputeCap: "8.0"}
	if ok, reason := EvaluateRecipeCompatibility(sm80, withCUDA(syntheticHost(), "570.124.04", ampereA100)); !ok {
		t.Errorf("SM 80 host must match mistral.rs/prebuilt-cuda128-sm80: %s", reason)
	}
	if ok, _ := EvaluateRecipeCompatibility(sm80, sm86Host); ok {
		t.Error("SM 86 host must NOT match mistral.rs/prebuilt-cuda128-sm80 (no .nv_fatbin PTX)")
	}
	if ok, _ := EvaluateRecipeCompatibility(sm80, sm90Host); ok {
		t.Error("SM 90 host must NOT match mistral.rs/prebuilt-cuda128-sm80 (no .nv_fatbin PTX)")
	}
}

// ---------------------------------------------------------------------------
// InstallFromPrebuiltRecipeFS.
// ---------------------------------------------------------------------------

// TestInstallFromPrebuiltRecipeFS installs a synthetic prebuilt recipe
// discovered from an FS catalog: the two recipe TOML files are
// materialized into a private temp dir and the exact verified install
// path runs.
func TestInstallFromPrebuiltRecipeFS(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	famDir := filepath.Join(root, "llama.cpp")
	if err := os.MkdirAll(famDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Asset: a tar.gz with the fake executable.
	asset := buildTarGz(t, []tarEntry{
		{name: "llama-b13465/", mode: 0o755},
		{name: "llama-b13465/llama-server", body: fakeExecutable, mode: 0o755},
	})
	assetPath := filepath.Join(root, "asset.tar.gz")
	if err := os.WriteFile(assetPath, asset, 0o644); err != nil {
		t.Fatal(err)
	}

	sourceTOML := "schema = 1\nname = \"llama.cpp\"\n\n[source]\nrepo = \"https://github.com/ggml-org/llama.cpp.git\"\ncommit = \"" + prebuiltTestCommit + "\"\nupstream_version = \"b13465\"\nsubmodules = []\ndep = []\n"
	variantTOML := "revision = 1\nvariant = \"prebuilt-cpu\"\nmode = \"prebuilt\"\n\n" +
		"[prebuilt]\nurls = [\"https://example.invalid/llama.tar.gz\"]\nsha256 = \"" + sha256Hex(asset) + "\"\narchive_format = \"tar.gz\"\nexecutable_path = \"llama-b13465/llama-server\"\nexecutable_sha256 = \"" + sha256Hex(fakeExecutable) + "\"\n\n" +
		"[compatibility]\nos = \"linux\"\narch = \"x86_64\"\nbackend = \"cpu\"\ncpu_features = []\nlinkage = \"prebuilt-upstream\"\nglibc_min = \"2.35\"\nformats = [\"gguf\"]\n\n" +
		"[package]\nexecutable = \"llama-server\"\nadapter = \"llama-server\"\nadapter_version = 1\nlicense_files = [\"llama-b13465/LICENSE\"]\n"
	if err := os.WriteFile(filepath.Join(famDir, "source.toml"), []byte(sourceTOML), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(famDir, "prebuilt-cpu.toml"), []byte(variantTOML), 0o644); err != nil {
		t.Fatal(err)
	}

	fsys := os.DirFS(root)
	entries, err := DiscoverRecipes(fsys, ".")
	if err != nil {
		t.Fatalf("DiscoverRecipes: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("discovered %d entries, want 1", len(entries))
	}
	entry := entries[0]
	if entry.Name != "llama.cpp" || entry.Variant != "prebuilt-cpu" {
		t.Fatalf("entry = %+v", entry)
	}
	// The recipe identity digest is over the EXACT FS bytes.
	sourceBytes, _ := os.ReadFile(filepath.Join(famDir, "source.toml"))
	variantBytes, _ := os.ReadFile(filepath.Join(famDir, "prebuilt-cpu.toml"))
	if entry.RecipeSHA256 != PrebuiltRecipeSHA256(sourceBytes, variantBytes) {
		t.Errorf("RecipeSHA256 = %q, want %q", entry.RecipeSHA256, PrebuiltRecipeSHA256(sourceBytes, variantBytes))
	}

	inst, paths := testInstaller(t)
	rec, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, entry, PrebuiltRecipeOptions{
		LocalAssetPath: assetPath,
		SkipNixOSPatch: true,
	})
	if err != nil {
		t.Fatalf("InstallFromPrebuiltRecipeFS: %v", err)
	}
	if rec.Origin != store.OriginPrebuiltUpstream || rec.Name != "llama.cpp" || rec.Variant != "prebuilt-cpu" {
		t.Errorf("install record = %+v", rec)
	}
	if rec.Version != "b13465-r1" {
		t.Errorf("version = %q, want b13465-r1", rec.Version)
	}
	if rec.Digest != PrebuiltRecipeDigest(sha256Hex(asset), entry.RecipeSHA256) {
		t.Errorf("digest = %q, want the domain-separated recipe digest", rec.Digest)
	}
	wantDir, err := paths.EngineInstallDir("llama.cpp", "prebuilt-cpu", "b13465-r1", rec.Digest)
	if err != nil {
		t.Fatal(err)
	}
	if rec.InstallDir != wantDir {
		t.Errorf("install dir = %q, want %q", rec.InstallDir, wantDir)
	}
	got, err := os.ReadFile(filepath.Join(rec.InstallDir, "llama-b13465", "llama-server"))
	if err != nil || !bytesEqual(got, fakeExecutable) {
		t.Fatalf("executable content: %q, %v", got, err)
	}

	// knownRecipes carries the synced identity.
	kn, err := inst.Stores.KnownRecipes().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	kr, ok := kn.Recipes["llama.cpp/prebuilt-cpu"]
	if !ok || kr.RecipeSHA256 != entry.RecipeSHA256 || kr.Mode != store.ModePrebuilt {
		t.Errorf("knownRecipes entry = %+v (ok=%v)", kr, ok)
	}

	// Idempotent re-install through the FS path returns the same record.
	again, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, entry, PrebuiltRecipeOptions{
		LocalAssetPath: assetPath,
		SkipNixOSPatch: true,
	})
	if err != nil {
		t.Fatalf("idempotent re-install: %v", err)
	}
	if again.Digest != rec.Digest {
		t.Errorf("re-install digest = %q, want %q", again.Digest, rec.Digest)
	}

	// A mode = "build" entry is refused with the actionable pointer.
	buildEntry := entry
	buildEntry.Mode = store.ModeBuild
	if _, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, buildEntry, PrebuiltRecipeOptions{}); err == nil {
		t.Fatal("build-mode entry = nil error, want failure")
	} else if !strings.Contains(err.Error(), "llmmgr engine build") {
		t.Errorf("error must point at 'llmmgr engine build': %v", err)
	}

	// Unsafe entry paths are refused (defense in depth).
	unsafe := entry
	unsafe.SourcePath = "../escape/source.toml"
	if _, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, unsafe, PrebuiltRecipeOptions{}); err == nil {
		t.Fatal("unsafe source path = nil error, want failure")
	}
}

func TestManagedPythonPrerequisites(t *testing.T) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" {
		t.Skip("Linux x86_64 packages")
	}
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	inst, _ := testInstaller(t)
	for _, tc := range []struct{ selector, want string }{
		{"basalt/prebuilt-cuda13", "requires uv"},
		{"strata/prebuilt-cuda12", "missing-asset"},
	} {
		entry := lookupEmbedded(t, tc.selector)
		_, err := inst.InstallFromPrebuiltRecipeFS(t.Context(), llmmanager.EmbeddedRecipes, entry, PrebuiltRecipeOptions{LocalAssetPath: filepath.Join(dir, "missing-asset")})
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: expected %q before download, got %v", tc.selector, tc.want, err)
		}
	}
	for _, version := range []string{"exit 1", "echo uv 0.9.0"} {
		if err := os.WriteFile(filepath.Join(dir, "uv"), []byte("#!/bin/sh\n"+version+"\n"), 0755); err != nil {
			t.Fatal(err)
		}
		entry := lookupEmbedded(t, "basalt/prebuilt-cuda13")
		_, err := inst.InstallFromPrebuiltRecipeFS(t.Context(), llmmanager.EmbeddedRecipes, entry, PrebuiltRecipeOptions{LocalAssetPath: filepath.Join(dir, "missing-asset")})
		if err == nil || strings.Contains(err.Error(), "requires uv") != (version == "exit 1") {
			t.Fatalf("%s: %v", version, err)
		}
	}
}

func TestManagedPythonEntryPointVerification(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"strata", "python/bin/python3.12", "serve/server.py"} {
		file := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(file), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, []byte(name), 0755); err != nil {
			t.Fatal(err)
		}
	}
	exe := filepath.Join(root, "strata")
	digest, err := pythonRuntimeDigest("strata", "cuda", exe)
	if err != nil {
		t.Fatal(err)
	}
	worker, err := hashFileSHA256(exe)
	if err != nil {
		t.Fatal(err)
	}
	in := store.EngineInstall{InstallDir: root, Executable: "strata", Adapter: "strata", ExecutableSHA256: worker, Linkage: store.LinkageManagedPython, PythonRuntimeSHA256: digest}
	if err := verifyInstalledExecutable(in); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "serve/server.py"), []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := verifyInstalledExecutable(in); !errors.Is(err, ErrExecutableDigestMismatch) {
		t.Fatalf("modified server: %v", err)
	}
}

func TestStrataRecipes(t *testing.T) {
	for variant, target := range map[string]string{
		"cuda12": "", "cuda13": "", "hip-halo": "gfx1151", "hip-rx6000": "gfx1031", "hip-rx7900": "gfx1100", "hip-rx9070": "gfx1201", "sycl": "intel-arc", "metal": "",
	} {
		t.Run(variant, func(t *testing.T) {
			entry := lookupEmbedded(t, "strata/prebuilt-"+variant)
			host := syntheticHost()
			if ok, _ := EvaluateRecipeCompatibility(entry, host); ok {
				t.Fatal("selected with no GPU evidence")
			}
			info := hwdetect.AcceleratorInfo{Confidence: hwdetect.ConfidenceVerified, Targets: []string{target}}
			switch entry.Compatibility.Backend {
			case "cuda":
				host = withCUDA(host, "590.10", rtx3090())
			case "hip":
				host.HIP = info
			case "sycl":
				host.SYCL = info
			case "metal":
				host.OS, host.Arch = "darwin", "aarch64"
				host.Metal = hwdetect.MetalInfo{Confidence: hwdetect.ConfidenceVerified, Available: true}
			}
			if ok, reason := EvaluateRecipeCompatibility(entry, host); !ok {
				t.Error(reason)
			}
			if target != "" {
				info.Targets[0] = "gfx9999"
				if ok, _ := EvaluateRecipeCompatibility(entry, host); ok {
					t.Error("accepted unrelated GPU")
				}
			}
		})
	}
}

func TestStrataMetalControlLayout(t *testing.T) {
	inst, _ := testInstaller(t)
	recipe, err := parsePrebuiltRecipe("../../../recipes/strata/prebuilt-metal.toml")
	if err != nil {
		t.Fatal(err)
	}
	a := recipe.artifact
	a.Companions = recipe.companions
	a.ExecutableSHA256 = ""
	worker := writeArchive(t, buildTarGz(t, []tarEntry{{name: "strata", body: []byte("worker")}, {name: "metal/kernel", body: []byte("worker")}}), "worker.tar.gz")
	control := writeArchive(t, buildTarGz(t, []tarEntry{{name: "python/bin/python3.12", body: []byte("python")}, {name: "serve/server.py", body: []byte("server")}, {name: "metal/kernel", body: []byte("control")}}), "control.tar.gz")
	dir, _, _, err := inst.stagePrebuilt(t.Context(), a, recipe, worker, []string{control}, time.Now(), true)
	if err != nil {
		t.Fatal(err)
	}
	for path, want := range map[string]string{"metal/kernel": "worker", "control/metal/kernel": "control"} {
		got, err := os.ReadFile(filepath.Join(dir, path))
		if err != nil || string(got) != want {
			t.Errorf("%s: %q, %v", path, got, err)
		}
	}
	if _, err := pythonRuntimeDigest("strata", "metal", filepath.Join(dir, "strata")); err != nil {
		t.Fatal(err)
	}
}
