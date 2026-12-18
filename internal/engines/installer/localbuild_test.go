package installer

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Synthetic 0C staged build fixtures (recipe-schema.md §10).
// ---------------------------------------------------------------------------

// writeStagedBuild writes a schema-valid synthetic staged output directory:
//
//	<dir>/llama-server, licenses/{LICENSE,LICENSE-jsonhpp},
//	meta.json, manifest.unsigned.json
//
// with the manifest/meta digests computed over the executable bytes.
func writeStagedBuild(t *testing.T, dir string, executable []byte) {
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
	manifest := map[string]any{
		"schema":            1,
		"name":              "llama.cpp",
		"variant":           "cpu-generic",
		"upstream_version":  "b13449",
		"commit":            testCommit,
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
		"executable_sha256": sha256Hex(executable),
		"executable_size":   len(executable),
		"license_files":     []string{"LICENSE", "licenses/LICENSE-jsonhpp"},
	}
	meta := map[string]any{
		"schema":           1,
		"name":             "llama.cpp",
		"variant":          "cpu-generic",
		"recipe_revision":  1,
		"mode":             "build",
		"recipe_sha256":    strings.Repeat(testRecipeHex, 32),
		"upstream_version": "b13449",
		"commit":           testCommit,
		"submodules":       []any{},
		"dep":              []any{},
		"patches":          []any{},
		"driver":           "cmake",
		"toolchain":        "nix:pkgsStatic",
		"image":            nil,
		"args":             []string{"-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF"},
		"targets":          []string{"llama-server"},
		"environment": map[string]any{
			"flake_lock_digest": strings.Repeat(testDigestHex, 32),
			"compiler":          "stub-compiler",
			"cmake_version":     "stub",
			"cuda_version":      nil,
			"container_digest":  nil,
			"source_date_epoch": 0,
		},
		"outputs": []any{map[string]any{
			"path":   "llama-server",
			"sha256": sha256Hex(executable),
			"size":   len(executable),
		}},
		"prebuilt": nil,
	}
	writeStagedJSON(t, filepath.Join(dir, "manifest.unsigned.json"), manifest)
	writeStagedJSON(t, filepath.Join(dir, "meta.json"), meta)
}

// writeStagedJSON writes v as indented JSON to path.
func writeStagedJSON(t *testing.T, path string, v any) {
	t.Helper()
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatalf("marshal %s: %v", path, err)
	}
	if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// patchStagedJSON applies mutate to the JSON document at path (used by the
// rejection fixtures to corrupt one field at a time).
func patchStagedJSON(t *testing.T, path string, mutate func(doc map[string]any)) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var doc map[string]any
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("unmarshal %s: %v", path, err)
	}
	mutate(doc)
	writeStagedJSON(t, path, doc)
}

func patchManifest(t *testing.T, dir string, mutate func(doc map[string]any)) {
	t.Helper()
	patchStagedJSON(t, filepath.Join(dir, "manifest.unsigned.json"), mutate)
}

func patchMeta(t *testing.T, dir string, mutate func(doc map[string]any)) {
	t.Helper()
	patchStagedJSON(t, filepath.Join(dir, "meta.json"), mutate)
}

// assertStoresUntouched verifies that neither knownRecipes.json nor
// engineInventory.json was written and no staging directory survives.
func assertStoresUntouched(t *testing.T, paths interface {
	KnownRecipesPath() string
	EngineInventoryPath() string
	EnginesDir() string
}, label string) {
	t.Helper()
	for _, p := range []string{paths.KnownRecipesPath(), paths.EngineInventoryPath()} {
		if _, err := os.Stat(p); err == nil {
			t.Fatalf("%s: %s was written but the install was rejected", label, filepath.Base(p))
		} else if !os.IsNotExist(err) {
			t.Fatalf("%s: stat %s: %v", label, p, err)
		}
	}
	entries, err := os.ReadDir(paths.EnginesDir())
	if err != nil {
		if os.IsNotExist(err) {
			return // engines/ never created: nothing staged
		}
		t.Fatalf("%s: read engines dir: %v", label, err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".staging-") {
			t.Fatalf("%s: staging leftover %s", label, e.Name())
		}
	}
}

// ---------------------------------------------------------------------------
// Happy path.
// ---------------------------------------------------------------------------

func TestInstallLocalBuildHappyPath(t *testing.T) {
	ctx := context.Background()
	inst, paths := testInstaller(t)
	staged := filepath.Join(t.TempDir(), "staged")
	writeStagedBuild(t, staged, fakeExecutable)

	install, err := inst.InstallLocalBuild(ctx, staged, LocalBuildOptions{Activate: true})
	if err != nil {
		t.Fatalf("InstallLocalBuild: %v", err)
	}

	// Identity, origin and compatibility projection.
	if install.Origin != store.OriginLocalBuild {
		t.Errorf("origin = %q, want %q", install.Origin, store.OriginLocalBuild)
	}
	if !isHex64(install.Digest) {
		t.Errorf("digest %q is not 64-char lowercase hex", install.Digest)
	}
	if install.Name != "llama.cpp" || install.Variant != "cpu-generic" || install.Version != "b13449-r1" {
		t.Errorf("unexpected identity: %s %s %s", install.Name, install.Variant, install.Version)
	}
	if install.Adapter != "llama-server" || install.AdapterVersion != 1 {
		t.Errorf("unexpected adapter: %s v%d", install.Adapter, install.AdapterVersion)
	}
	if install.Backend != "cpu" || install.Linkage != "fully-static" {
		t.Errorf("unexpected backend/linkage: %s/%s", install.Backend, install.Linkage)
	}
	if install.Executable != "llama-server" || install.ExecutableSHA256 != sha256Hex(fakeExecutable) {
		t.Errorf("unexpected executable record: %s %s", install.Executable, install.ExecutableSHA256)
	}

	// The local digest is the deterministic domain-separated digest over
	// the executable digest and the exact meta.json bytes.
	metaData, err := os.ReadFile(filepath.Join(staged, "meta.json"))
	if err != nil {
		t.Fatalf("read meta: %v", err)
	}
	wantDigest := LocalBuildDigest(sha256Hex(fakeExecutable), sha256Hex(metaData))
	if install.Digest != wantDigest {
		t.Errorf("digest = %s, want %s", install.Digest, wantDigest)
	}

	// Immutable install layout: engines/<name>/<variant>/<version>/<digest>/.
	wantDir, err := paths.EngineInstallDir("llama.cpp", "cpu-generic", "b13449-r1", install.Digest)
	if err != nil {
		t.Fatal(err)
	}
	if install.InstallDir != wantDir {
		t.Fatalf("install dir = %q, want %q", install.InstallDir, wantDir)
	}
	for _, name := range []string{
		"llama-server", "meta.json", "manifest.unsigned.json",
		filepath.Join("licenses", "LICENSE"), filepath.Join("licenses", "LICENSE-jsonhpp"),
		LocalBuildProvenanceName,
	} {
		if _, err := os.Stat(filepath.Join(wantDir, name)); err != nil {
			t.Fatalf("installed %s missing: %v", name, err)
		}
	}
	fi, err := os.Stat(filepath.Join(wantDir, "llama-server"))
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o755 {
		t.Errorf("installed executable mode = %o, want 755", fi.Mode().Perm())
	}

	// knownRecipes.json: the recipe projection is upserted under
	// "<name>/<variant>" with the exact recipe_sha256 and compatibility.
	kdoc, err := inst.Stores.KnownRecipes().Read(ctx)
	if err != nil {
		t.Fatalf("read knownRecipes: %v", err)
	}
	rec, ok := kdoc.Recipes["llama.cpp/cpu-generic"]
	if !ok {
		t.Fatalf("knownRecipes has no llama.cpp/cpu-generic entry: %+v", kdoc.Recipes)
	}
	if rec.RecipeSHA256 != strings.Repeat(testRecipeHex, 32) {
		t.Errorf("recipe_sha256 = %q, want %q", rec.RecipeSHA256, strings.Repeat(testRecipeHex, 32))
	}
	if rec.Mode != store.ModeBuild || rec.Revision != 1 || rec.UpstreamVersion != "b13449" || rec.Commit != testCommit {
		t.Errorf("unexpected recipe record: %+v", rec)
	}
	c := rec.Compatibility
	if c.OS != "linux" || c.Arch != "x86_64" || c.Backend != "cpu" || c.Linkage != "fully-static" {
		t.Errorf("unexpected compatibility: %+v", c)
	}
	if len(c.Formats) != 1 || c.Formats[0] != "gguf" {
		t.Errorf("compatibility formats = %v, want [gguf]", c.Formats)
	}
	if rec.UpdatedAt == "" {
		t.Error("recipe updated_at is empty")
	}

	// engineInventory.json: immutable install record + first install
	// activates automatically.
	idoc, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	stored, ok := idoc.Installs[install.Digest]
	if !ok {
		t.Fatalf("install record missing from engineInventory (keys: %v)", len(idoc.Installs))
	}
	if stored.Origin != store.OriginLocalBuild {
		t.Errorf("stored origin = %q, want %q", stored.Origin, store.OriginLocalBuild)
	}
	ptr := idoc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != install.Digest {
		t.Errorf("first local build must activate: pointer = %+v", ptr)
	}

	// ResolveExecutable returns a spawn-ready local-build engine reference.
	ref, err := inst.ResolveExecutable(ctx, install.Digest)
	if err != nil {
		t.Fatalf("ResolveExecutable: %v", err)
	}
	if ref.Origin != adapters.OriginLocalBuild {
		t.Errorf("engine ref origin = %q, want %q", ref.Origin, adapters.OriginLocalBuild)
	}
	if ref.Digest != install.Digest || ref.ExecutableSHA256 != install.ExecutableSHA256 {
		t.Errorf("engine ref digest mismatch: %+v", ref)
	}
	if ref.ExecutablePath != filepath.Join(wantDir, "llama-server") {
		t.Errorf("engine ref executable path = %q", ref.ExecutablePath)
	}
	if ref.Adapter != "llama-server" || ref.AdapterVersion != 1 || ref.Backend != "cpu" || ref.Linkage != "fully-static" {
		t.Errorf("unexpected engine ref: %+v", ref)
	}

	// No staging leftovers.
	if left := stagingDirsLeft(t, paths); len(left) > 0 {
		t.Fatalf("staging dirs left: %v", left)
	}
}

// ---------------------------------------------------------------------------
// Pointer / pin / activation rules (identical to registry Install).
// ---------------------------------------------------------------------------

func TestInstallLocalBuildPointerRules(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	root := t.TempDir()

	stagedA := filepath.Join(root, "a")
	writeStagedBuild(t, stagedA, []byte("local-exec-A\n"))
	stagedB := filepath.Join(root, "b")
	writeStagedBuild(t, stagedB, []byte("local-exec-B\n"))
	stagedC := filepath.Join(root, "c")
	writeStagedBuild(t, stagedC, []byte("local-exec-C\n"))

	// First install activates automatically (no Activate needed).
	a, err := inst.InstallLocalBuild(ctx, stagedA, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("install A: %v", err)
	}
	// A later install stages alongside the active engine.
	b, err := inst.InstallLocalBuild(ctx, stagedB, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("install B: %v", err)
	}
	doc, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != a.Digest {
		t.Errorf("later install must not activate silently: pointer = %+v", ptr)
	}
	if ptr.LastKnownGoodDigest != "" {
		t.Errorf("last-known-good must stay unset: %+v", ptr)
	}

	// Explicit activation swaps active and last-known-good.
	if _, err := inst.InstallLocalBuild(ctx, stagedB, LocalBuildOptions{Activate: true}); err != nil {
		t.Fatalf("activate B: %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	ptr = doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != b.Digest || ptr.LastKnownGoodDigest != a.Digest {
		t.Errorf("activation rules violated: %+v", ptr)
	}

	// A pin on B blocks unforced activation of C.
	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", b.Digest); err != nil {
		t.Fatalf("pin: %v", err)
	}
	if _, err := inst.InstallLocalBuild(ctx, stagedC, LocalBuildOptions{Activate: true}); !errors.Is(err, ErrPinnedConflict) {
		t.Fatalf("pinned activation = %v, want ErrPinnedConflict", err)
	}
	// Force overrides the pin.
	c, err := inst.InstallLocalBuild(ctx, stagedC, LocalBuildOptions{Activate: true, Force: true})
	if err != nil {
		t.Fatalf("forced activation: %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	ptr = doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != c.Digest || ptr.LastKnownGoodDigest != b.Digest {
		t.Errorf("forced activation rules violated: %+v", ptr)
	}
}

// ---------------------------------------------------------------------------
// Rejections: both JSON stores stay untouched, zero staging leftovers.
// ---------------------------------------------------------------------------

func TestInstallLocalBuildRejections(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(t *testing.T, dir string)
		wantErr error // optional sentinel the error must wrap
	}{
		{
			name: "tampered executable",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				p := filepath.Join(dir, "llama-server")
				data, err := os.ReadFile(p)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(p, append(data, []byte("tampered")...), 0o755); err != nil {
					t.Fatal(err)
				}
			},
			wantErr: ErrExecutableDigestMismatch,
		},
		{
			name: "executable size mismatch",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) {
					doc["executable_size"] = doc["executable_size"].(float64) + 1
				})
			},
			wantErr: ErrExecutableDigestMismatch,
		},
		{
			name: "missing meta.json",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				if err := os.Remove(filepath.Join(dir, "meta.json")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "missing manifest.unsigned.json",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				if err := os.Remove(filepath.Join(dir, "manifest.unsigned.json")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "missing license file",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				if err := os.Remove(filepath.Join(dir, "licenses", "LICENSE")); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "executable path traversal",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) { doc["executable"] = "../evil" })
			},
		},
		{
			name: "executable absolute path",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) { doc["executable"] = "/etc/passwd" })
			},
		},
		{
			name: "executable NUL byte",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) { doc["executable"] = "llama\x00server" })
			},
		},
		{
			name: "license path traversal",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) {
					doc["license_files"] = []any{"../LICENSE"}
				})
			},
		},
		{
			name: "license absolute path",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) {
					doc["license_files"] = []any{"/etc/passwd"}
				})
			},
		},
		{
			name: "duplicate license basenames",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) {
					doc["license_files"] = []any{"LICENSE", "sub/LICENSE"}
				})
			},
		},
		{
			name: "unsupported manifest schema",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) { doc["schema"] = 2 })
			},
		},
		{
			name: "unsupported meta schema",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchMeta(t, dir, func(doc map[string]any) { doc["schema"] = 2 })
			},
		},
		{
			name: "manifest unknown field",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) { doc["surprise"] = true })
			},
		},
		{
			name: "meta identity mismatch",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchMeta(t, dir, func(doc map[string]any) { doc["variant"] = "cpu-avx2" })
			},
		},
		{
			name: "meta output digest mismatch",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchMeta(t, dir, func(doc map[string]any) {
					out := doc["outputs"].([]any)[0].(map[string]any)
					out["sha256"] = strings.Repeat("f", 64)
				})
			},
			wantErr: ErrExecutableDigestMismatch,
		},
		{
			name: "invalid backend",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) { doc["backend"] = "gpu" })
			},
		},
		{
			name: "glibc_min on fully-static linkage",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchManifest(t, dir, func(doc map[string]any) { doc["glibc_min"] = "2.35" })
			},
		},
		{
			name: "missing environment for build mode",
			mutate: func(t *testing.T, dir string) {
				t.Helper()
				patchMeta(t, dir, func(doc map[string]any) { doc["environment"] = nil })
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			inst, paths := testInstaller(t)
			staged := filepath.Join(t.TempDir(), "staged")
			writeStagedBuild(t, staged, fakeExecutable)
			tc.mutate(t, staged)

			_, err := inst.InstallLocalBuild(ctx, staged, LocalBuildOptions{Activate: true})
			if err == nil {
				t.Fatalf("InstallLocalBuild succeeded, want rejection")
			}
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Fatalf("error = %v, want wrapping %v", err, tc.wantErr)
			}
			assertStoresUntouched(t, paths, tc.name)
		})
	}
}

// ---------------------------------------------------------------------------
// Idempotency and tamper detection at resolve time.
// ---------------------------------------------------------------------------

func TestInstallLocalBuildIdempotentAndTamper(t *testing.T) {
	ctx := context.Background()
	inst, paths := testInstaller(t)
	staged := filepath.Join(t.TempDir(), "staged")
	writeStagedBuild(t, staged, fakeExecutable)

	first, err := inst.InstallLocalBuild(ctx, staged, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("first install: %v", err)
	}
	second, err := inst.InstallLocalBuild(ctx, staged, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("second install: %v", err)
	}
	if first.Digest != second.Digest || first.InstallDir != second.InstallDir {
		t.Fatalf("re-ingest of the same staged dir returned a different record: %+v vs %+v", first, second)
	}

	// Tampering with the installed executable is caught at resolve time.
	execPath := filepath.Join(first.InstallDir, "llama-server")
	if err := os.WriteFile(execPath, []byte("tampered\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := inst.ResolveExecutable(ctx, first.Digest); !errors.Is(err, ErrExecutableDigestMismatch) {
		t.Fatalf("ResolveExecutable after tamper = %v, want ErrExecutableDigestMismatch", err)
	}
	_ = paths
}

// ---------------------------------------------------------------------------
// Digest determinism and domain separation from registry digests.
// ---------------------------------------------------------------------------

func TestLocalBuildDigestDeterminism(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	root := t.TempDir()

	s1 := filepath.Join(root, "s1")
	writeStagedBuild(t, s1, fakeExecutable)
	s2 := filepath.Join(root, "s2")
	writeStagedBuild(t, s2, fakeExecutable)

	a, err := inst.InstallLocalBuild(ctx, s1, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("install s1: %v", err)
	}
	b, err := inst.InstallLocalBuild(ctx, s2, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("install s2: %v", err)
	}
	if a.Digest != b.Digest {
		t.Fatalf("identical staged content produced different digests: %s vs %s", a.Digest, b.Digest)
	}
	// Domain separation: the local digest is never the bare executable
	// digest (nor any registry-style archive digest of the same content).
	if a.Digest == sha256Hex(fakeExecutable) {
		t.Fatal("local digest collides with the bare executable digest")
	}
	if !isHex64(a.Digest) {
		t.Fatalf("local digest %q is not 64-char lowercase hex", a.Digest)
	}
}

// ---------------------------------------------------------------------------
// Locally-optimized distinction (native tuning recorded).
// ---------------------------------------------------------------------------

func TestInstallLocalBuildLocallyOptimized(t *testing.T) {
	cases := []struct {
		name      string
		args      []string
		opts      LocalBuildOptions
		wantLocal bool
	}{
		{name: "portable default", args: []string{"-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF"}, wantLocal: false},
		{name: "march native", args: []string{"-DCMAKE_C_FLAGS=-march=native"}, wantLocal: true},
		{name: "ggml native on", args: []string{"-DGGML_NATIVE=ON"}, wantLocal: true},
		{name: "ggml native true", args: []string{"-DGGML_NATIVE=TRUE"}, wantLocal: true},
		{name: "ggml native off stays portable", args: []string{"-DGGML_NATIVE=OFF"}, wantLocal: false},
		{name: "caller override", args: []string{"-DBUILD_SHARED_LIBS=OFF"}, opts: LocalBuildOptions{LocallyOptimized: true}, wantLocal: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			inst, _ := testInstaller(t)
			staged := filepath.Join(t.TempDir(), "staged")
			writeStagedBuild(t, staged, fakeExecutable)
			patchMeta(t, staged, func(doc map[string]any) {
				args := make([]any, 0, len(tc.args))
				for _, a := range tc.args {
					args = append(args, a)
				}
				doc["args"] = args
			})
			opts := tc.opts
			install, err := inst.InstallLocalBuild(ctx, staged, opts)
			if err != nil {
				t.Fatalf("InstallLocalBuild: %v", err)
			}
			prov, err := ReadLocalBuildProvenance(install.InstallDir)
			if err != nil {
				t.Fatalf("ReadLocalBuildProvenance: %v", err)
			}
			if prov.LocallyOptimized != tc.wantLocal {
				t.Errorf("locally_optimized = %t, want %t", prov.LocallyOptimized, tc.wantLocal)
			}
			if prov.Digest != install.Digest || prov.Name != install.Name || prov.Version != install.Version {
				t.Errorf("provenance identity mismatch: %+v", prov)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Lifecycle interoperability: local builds support Promote, Pin/Unpin,
// Rollback and Prune cleanly alongside registry installs.
// ---------------------------------------------------------------------------

func TestLocalBuildLifecycleInterop(t *testing.T) {
	ctx := context.Background()
	inst, paths := testInstaller(t)
	root := t.TempDir()

	// 1. Local build L1: the first install activates automatically.
	stagedL1 := filepath.Join(root, "l1")
	writeStagedBuild(t, stagedL1, []byte("local-exec-1\n"))
	l1, err := inst.InstallLocalBuild(ctx, stagedL1, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("install L1: %v", err)
	}

	// 2. A registry install R1 stages alongside (no silent replacement).
	registryExec := []byte("#!/bin/sh\n# registry llama-server\nexit 0\n")
	archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: registryExec, mode: 0o755}})
	srv := newArchiveServer(t, archive, http.StatusOK)
	artifact := makeArtifact(archive, sha256Hex(registryExec), []string{srv.mirrorU}, "b13450", 1, FormatTarZst, "llama-server")
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)
	if _, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable}); err != nil {
		t.Fatalf("registry install: %v", err)
	}
	doc, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Pointers["llama.cpp/cpu-generic"].ActiveDigest != l1.Digest {
		t.Fatalf("registry install must not silently replace the active local build: %+v", doc.Pointers)
	}

	// 3. Explicitly activating R1 shifts L1 to last-known-good.
	if _, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable, Activate: true}); err != nil {
		t.Fatalf("activate R1: %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != artifact.SHA256 || ptr.LastKnownGoodDigest != l1.Digest {
		t.Fatalf("activation across origins violated: %+v", ptr)
	}

	// 4. Rollback restores the local build L1.
	rolledBack, err := inst.Rollback(ctx, "llama.cpp", "cpu-generic")
	if err != nil {
		t.Fatalf("rollback: %v", err)
	}
	if rolledBack != l1.Digest {
		t.Fatalf("rollback = %s, want %s", rolledBack, l1.Digest)
	}

	// 5. Promote works across origins: R1 becomes active, L1 the LKG.
	if err := inst.Promote(ctx, artifact.SHA256); err != nil {
		t.Fatalf("promote R1: %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	ptr = doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != artifact.SHA256 || ptr.LastKnownGoodDigest != l1.Digest {
		t.Fatalf("promote across origins violated: %+v", ptr)
	}

	// 6. Pin/Unpin work on the local build and block cross-origin promotion.
	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", l1.Digest); err != nil {
		t.Fatalf("pin local build: %v", err)
	}
	if err := inst.Promote(ctx, artifact.SHA256); !errors.Is(err, ErrPinnedConflict) {
		t.Fatalf("promote while pinned = %v, want ErrPinnedConflict", err)
	}
	if err := inst.Unpin(ctx, "llama.cpp", "cpu-generic"); err != nil {
		t.Fatalf("unpin: %v", err)
	}

	// 7. An unreferenced local build is pruned; referenced installs of BOTH
	// origins are protected.
	stagedL2 := filepath.Join(root, "l2")
	writeStagedBuild(t, stagedL2, []byte("local-exec-2\n"))
	l2, err := inst.InstallLocalBuild(ctx, stagedL2, LocalBuildOptions{})
	if err != nil {
		t.Fatalf("install L2: %v", err)
	}
	result, err := inst.Prune(ctx)
	if err != nil {
		t.Fatalf("prune: %v", err)
	}
	if len(result.Removed) != 1 || result.Removed[0] != l2.Digest {
		t.Fatalf("prune removed %v, want only %s", result.Removed, l2.Digest)
	}
	if _, err := os.Stat(l2.InstallDir); !os.IsNotExist(err) {
		t.Errorf("pruned install dir %s still exists: %v", l2.InstallDir, err)
	}
	for _, keep := range []store.EngineInstall{l1, mustInstall(t, inst, artifact.SHA256)} {
		if _, err := os.Stat(keep.InstallDir); err != nil {
			t.Errorf("protected install dir %s missing: %v", keep.InstallDir, err)
		}
	}

	// 8. List surfaces both origins.
	views, err := inst.List(ctx)
	if err != nil {
		t.Fatalf("list: %v", err)
	}
	origins := map[string]bool{}
	for _, v := range views {
		origins[v.Install.Origin] = true
	}
	if !origins[store.OriginRegistry] || !origins[store.OriginLocalBuild] {
		t.Fatalf("list origins = %v, want both registry and local-build", origins)
	}
	_ = paths
}

// mustInstall returns the install record for digest or fails the test.
func mustInstall(t *testing.T, inst *Installer, digest string) store.EngineInstall {
	t.Helper()
	doc, err := inst.Stores.EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	in, ok := doc.Installs[digest]
	if !ok {
		t.Fatalf("install %s missing from engineInventory", digest)
	}
	return in
}
