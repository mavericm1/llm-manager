package installer

import (
	"archive/tar"
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/release"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment: the direct prebuilt-recipe install
// path (llmmgr engine install-prebuilt). Every test installs OFFLINE from
// a locally supplied --asset file, so no network I/O happens.
// ---------------------------------------------------------------------------

const prebuiltTestCommit = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"

// Exercise the guide against the reviewed recipe bytes even when the
// working tree's rolling prebuilt-cpu variant points at a newer release.
func TestEmbeddingsGuideUsesReviewedRecipe(t *testing.T) {
	root := filepath.Join("..", "..", "..")
	data, err := os.ReadFile(filepath.Join(root, "docs", "embeddings.md"))
	if err != nil {
		t.Fatal(err)
	}
	guide := string(data)
	pin := regexp.MustCompile(`(?m)^\s*pin=([0-9a-f]{40})$`).FindStringSubmatch(guide)
	if pin == nil || !strings.Contains(guide, "/tree/"+pin[1]+"/recipes/llama.cpp-prebuilt") {
		t.Fatal("embeddings guide must link to the same commit used by its install instructions")
	}
	const recipeDir = "recipes/llama.cpp-prebuilt/"
	files := []string{"source.toml", "prebuilt-cpu.toml"}
	for _, file := range files {
		if !strings.Contains(guide, `git show "$pin:`+recipeDir+file+`" > "$recipe_dir/`+file+`"`) {
			t.Fatalf("guide no longer extracts %s from the reviewed commit", file)
		}
	}
	if !strings.Contains(guide, `llmmgr engine install-prebuilt "$recipe_dir/prebuilt-cpu.toml" --activate`) {
		t.Fatal("guide does not install the extracted variant")
	}
	if _, err := os.Stat(filepath.Join(root, ".git")); errors.Is(err, os.ErrNotExist) {
		t.Skip("source archive has no Git history")
	}
	dir := t.TempDir()
	for _, file := range files {
		path := recipeDir + file
		raw, err := exec.CommandContext(t.Context(), "git", "-C", root, "show", pin[1]+":"+path).Output()
		if err != nil {
			shallow, _ := exec.CommandContext(t.Context(), "git", "-C", root, "rev-parse", "--is-shallow-repository").Output()
			if strings.TrimSpace(string(shallow)) == "true" {
				t.Skip("shallow checkout lacks the reviewed recipe")
			}
			t.Fatalf("read %s at %s: %v", path, pin[1], err)
		}
		if err := os.WriteFile(filepath.Join(dir, file), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	recipe, err := parsePrebuiltRecipe(filepath.Join(dir, "prebuilt-cpu.toml"))
	if err != nil {
		t.Fatal(err)
	}
	a := recipe.artifact
	digest := PrebuiltRecipeDigest(a.SHA256, recipe.recipeSHA256)
	inst, _ := testInstaller(t)
	record, err := inst.commitPrebuiltRecipe(t.Context(), recipe, a, digest, VersionString(a), t.TempDir(), a.ExecutableSHA256, time.Now(), PrebuiltRecipeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !release.OfflineEmbeddings(record, nil) {
		t.Fatalf("guide produces unreviewed %s installation %s", a.UpstreamVersion, digest)
	}
}

// prebuiltFixture is one written recipe directory plus its asset files.
type prebuiltFixture struct {
	dir            string
	variantPath    string
	assetPath      string
	archiveSHA     string
	companionPath  string
	companionSHA   string
	sourceBytes    []byte
	variantBytes   []byte
	executableSHA  string
	executablePath string
}

// recipeSHA256 is the recipe identity digest of the fixture.
func (f *prebuiltFixture) recipeSHA256() string {
	return PrebuiltRecipeSHA256(f.sourceBytes, f.variantBytes)
}

// installDigest is the domain-separated install digest of the fixture.
func (f *prebuiltFixture) installDigest() string {
	return PrebuiltRecipeDigest(f.archiveSHA, f.recipeSHA256())
}

// prebuiltFixtureOpts tunes one fixture.
type prebuiltFixtureOpts struct {
	variant        string // default "prebuilt-upstream-llama-vulkan"
	name           string // default "llama.cpp"
	linkage        string // default "prebuilt-upstream"
	backend        string // default "vulkan"
	format         string // default "tar.gz"
	executablePath string // default "llama-b13449/bin/llama-server"
	noExecPin      bool   // omit [prebuilt].executable_sha256 (default: pin)
	companion      bool   // declare one [[prebuilt.companions]] entry
	companionBytes []byte // override the companion archive contents (pin follows)
	symlinks       bool   // include an in-root symlink in the main archive
	mutateVariant  func(string) string
	noSource       bool
	rawAsset       bool // asset is a single raw executable file
}

// newPrebuiltFixture writes source.toml + <variant>.toml and the asset
// (and companion) files into a temp directory.
func newPrebuiltFixture(t *testing.T, opts prebuiltFixtureOpts) *prebuiltFixture {
	t.Helper()
	if opts.variant == "" {
		opts.variant = "prebuilt-upstream-llama-vulkan"
	}
	if opts.name == "" {
		opts.name = "llama.cpp"
	}
	if opts.linkage == "" {
		opts.linkage = store.LinkagePrebuiltUpstream
	}
	if opts.backend == "" {
		opts.backend = "vulkan"
	}
	if opts.format == "" {
		opts.format = FormatTarGz
	}
	if opts.executablePath == "" {
		opts.executablePath = "llama-b13449/bin/llama-server"
	}

	dir := t.TempDir()

	// Main asset: a tar.gz with the fake executable, a runtime library and
	// (optionally) an in-root relative symlink.
	var asset []byte
	var assetName string
	if opts.rawAsset {
		asset = fakeExecutable
		assetName = "asset.bin"
	} else {
		entries := []tarEntry{
			{name: "llama-b13449/", mode: 0o755},
			{name: "llama-b13449/bin/", mode: 0o755},
			{name: "llama-b13449/bin/llama-server", body: fakeExecutable, mode: 0o755},
			{name: "llama-b13449/bin/README", body: []byte("upstream release notes"), mode: 0o644},
			{name: "llama-b13449/lib/", mode: 0o755},
			{name: "llama-b13449/lib/libggml.so.0", body: []byte("ELF-ish ggml"), mode: 0o644},
		}
		if opts.symlinks {
			entries = append(entries, tarEntry{
				name: "llama-b13449/lib/libggml.so", typeflag: tar.TypeSymlink, linkname: "libggml.so.0",
			})
		}
		asset = buildTarGz(t, entries)
		assetName = "asset.tar.gz"
	}
	assetPath := filepath.Join(dir, assetName)
	if err := os.WriteFile(assetPath, asset, 0o644); err != nil {
		t.Fatalf("write asset: %v", err)
	}
	archiveSHA := sha256Hex(asset)

	// Companion asset (when declared).
	var companionPath, companionSHA string
	if opts.companion {
		compArchive := opts.companionBytes
		if compArchive == nil {
			compArchive = buildTarGz(t, []tarEntry{
				{name: "libcudart.so.12", body: []byte("ELF-ish cudart"), mode: 0o644},
			})
		}
		companionPath = filepath.Join(dir, "cudart.tar.gz")
		if err := os.WriteFile(companionPath, compArchive, 0o644); err != nil {
			t.Fatalf("write companion: %v", err)
		}
		companionSHA = sha256Hex(compArchive)
	}

	// source.toml
	sourceTOML := "schema = 1\nname = \"" + opts.name + "\"\n\n[source]\nrepo = \"https://github.com/ggml-org/llama.cpp.git\"\ncommit = \"" + prebuiltTestCommit + "\"\nupstream_version = \"b13449\"\nsubmodules = []\ndep = []\n"
	if !opts.noSource {
		if err := os.WriteFile(filepath.Join(dir, "source.toml"), []byte(sourceTOML), 0o644); err != nil {
			t.Fatalf("write source.toml: %v", err)
		}
	}

	// <variant>.toml
	glibc := ""
	if opts.linkage == store.LinkagePrebuiltUpstream || opts.linkage == "driver-dependent" || opts.linkage == store.LinkageManagedPython {
		glibc = "\nglibc_min = \"2.35\""
	}
	compatTable := "os = \"linux\"\narch = \"x86_64\"\nbackend = \"" + opts.backend + "\"\ncpu_features = []\nlinkage = \"" + opts.linkage + "\"\nformats = [\"gguf\"]" + glibc + "\n"
	backendTable := ""
	switch opts.backend {
	case "rocm":
		backendTable = `
[compatibility.rocm]
runtime_version = "7.2"
gfx_targets = ["gfx1100"]
`
	case "sycl":
		backendTable = `
[compatibility.sycl]
runtime_version = "2025.3.3"
loader_discovery = "linked"
`
	case "vulkan":
		backendTable = "\n[compatibility.vulkan]\nmin_api_version = \"1.2.0\"\nloader_discovery = \"linked\"\n"
	case "cuda":
		backendTable = "\n[compatibility.cuda]\ntoolkit_version = \"12.4\"\nmin_driver_version = \"525.60.13\"\nsm_targets = [\"86\"]\nptx_targets = []\n"
	}
	execPinLine := ""
	if !opts.noExecPin {
		execPinLine = "\nexecutable_sha256 = \"" + sha256Hex(fakeExecutable) + "\""
	}
	companionTOML := ""
	if opts.companion {
		companionTOML = "\n[[prebuilt.companions]]\nurls = [\"https://example.invalid/cudart.tar.gz\"]\nsha256 = \"" + companionSHA + "\"\narchive_format = \"tar.gz\"\n"
	}
	licenseTOML := "license_files = [\"LICENSE\"]"
	if opts.backend == "vulkan" {
		// The upstream vulkan bundle carries no LICENSE entry.
		licenseTOML = "license_files = []\nupstream_license = \"https://github.com/ggml-org/llama.cpp/blob/b13449/LICENSE\""
	}
	variantTOML := "revision = 1\nvariant = \"" + opts.variant + "\"\nmode = \"prebuilt\"\n\n" +
		"[prebuilt]\nurls = [\"https://example.invalid/llama.tar.gz\"]\nsha256 = \"" + archiveSHA + "\"\narchive_format = \"" + opts.format + "\"\nexecutable_path = \"" + opts.executablePath + "\"" + execPinLine + "\n" +
		companionTOML +
		"\n[compatibility]\n" + compatTable + backendTable + "\n[package]\nexecutable = \"llama-server\"\nadapter = \"llama-server\"\nadapter_version = 1\n" + licenseTOML + "\n"
	if opts.mutateVariant != nil {
		variantTOML = opts.mutateVariant(variantTOML)
	}
	variantPath := filepath.Join(dir, opts.variant+".toml")
	if err := os.WriteFile(variantPath, []byte(variantTOML), 0o644); err != nil {
		t.Fatalf("write variant: %v", err)
	}

	sourceBytes, _ := os.ReadFile(filepath.Join(dir, "source.toml"))
	variantBytes, _ := os.ReadFile(variantPath)
	return &prebuiltFixture{
		dir:            dir,
		variantPath:    variantPath,
		assetPath:      assetPath,
		archiveSHA:     archiveSHA,
		companionPath:  companionPath,
		companionSHA:   companionSHA,
		sourceBytes:    sourceBytes,
		variantBytes:   variantBytes,
		executableSHA:  sha256Hex(fakeExecutable),
		executablePath: opts.executablePath,
	}
}

// installOpts returns the standard offline install options for the
// fixture (NixOS patch skipped: the fake executable is not an ELF).
func (f *prebuiltFixture) installOpts() PrebuiltRecipeOptions {
	opts := PrebuiltRecipeOptions{LocalAssetPath: f.assetPath, SkipNixOSPatch: true}
	if f.companionPath != "" {
		opts.LocalCompanionPaths = []string{f.companionPath}
	}
	return opts
}

func TestInstallFromPrebuiltRecipeHappyPath(t *testing.T) {
	ctx := context.Background()
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{symlinks: true})
	inst, paths := testInstaller(t)

	rec, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err != nil {
		t.Fatalf("InstallFromPrebuiltRecipe: %v", err)
	}
	if rec.Origin != store.OriginPrebuiltUpstream {
		t.Errorf("origin = %q, want prebuilt-upstream", rec.Origin)
	}
	if rec.Linkage != store.LinkagePrebuiltUpstream || rec.Backend != "vulkan" {
		t.Errorf("linkage/backend = %q/%q", rec.Linkage, rec.Backend)
	}
	if rec.Version != "b13449-r1" {
		t.Errorf("version = %q, want b13449-r1", rec.Version)
	}
	if rec.ExecutablePath != "llama-b13449/bin/llama-server" || rec.Executable != "llama-server" {
		t.Errorf("executable path = %q (%q)", rec.ExecutablePath, rec.Executable)
	}
	if rec.ExecutableSHA256 != f.executableSHA {
		t.Errorf("executable sha = %q, want %q", rec.ExecutableSHA256, f.executableSHA)
	}
	if rec.Digest != f.installDigest() {
		t.Errorf("digest = %q, want %q", rec.Digest, f.installDigest())
	}

	// Immutable directory layout + extracted contents.
	wantDir, err := paths.EngineInstallDir("llama.cpp", "prebuilt-upstream-llama-vulkan", "b13449-r1", f.installDigest())
	if err != nil {
		t.Fatal(err)
	}
	if rec.InstallDir != wantDir {
		t.Errorf("install dir = %q, want %q", rec.InstallDir, wantDir)
	}
	got, err := os.ReadFile(filepath.Join(rec.InstallDir, "llama-b13449", "bin", "llama-server"))
	if err != nil || !bytesEqual(got, fakeExecutable) {
		t.Fatalf("executable content: %q, %v", got, err)
	}
	fi, err := os.Stat(filepath.Join(rec.InstallDir, "llama-b13449", "bin", "llama-server"))
	if err != nil || fi.Mode().Perm() != 0o755 {
		t.Fatalf("executable mode: %v", err)
	}
	// The in-root relative symlink survived extraction and resolves.
	target, err := os.Readlink(filepath.Join(rec.InstallDir, "llama-b13449", "lib", "libggml.so"))
	if err != nil || target != "libggml.so.0" {
		t.Fatalf("symlink = %q, %v", target, err)
	}
	if _, err := os.Stat(filepath.Join(rec.InstallDir, "llama-b13449", "lib", "libggml.so")); err != nil {
		t.Fatalf("symlink target does not resolve: %v", err)
	}

	// Provenance record inside the immutable install.
	prov, err := ReadPrebuiltRecipeProvenance(rec.InstallDir)
	if err != nil {
		t.Fatalf("ReadPrebuiltRecipeProvenance: %v", err)
	}
	if prov.ArchiveSHA256 != f.archiveSHA || prov.RecipeSHA256 != f.recipeSHA256() || prov.Digest != rec.Digest {
		t.Errorf("provenance = %+v", prov)
	}
	if prov.UpstreamLicense == "" || prov.ExecutableSHA256 != f.executableSHA || prov.NixOSPatched {
		t.Errorf("provenance fields: %+v", prov)
	}
	if prov.SourceCommit != prebuiltTestCommit || prov.UpstreamVersion != "b13449" {
		t.Errorf("provenance source identity: %+v", prov)
	}

	// knownRecipes: the recipe identity is the domain digest over the
	// EXACT TOML bytes.
	kn, err := inst.Stores.KnownRecipes().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	kr, ok := kn.Recipes["llama.cpp/prebuilt-upstream-llama-vulkan"]
	if !ok {
		t.Fatalf("knownRecipes missing entry: %+v", kn.Recipes)
	}
	if kr.RecipeSHA256 != f.recipeSHA256() || kr.Mode != store.ModePrebuilt || kr.Revision != 1 {
		t.Errorf("knownRecipe = %+v", kr)
	}

	// engineInventory: first install of the family activates.
	doc, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	stored, ok := doc.Installs[rec.Digest]
	if !ok || stored.Origin != store.OriginPrebuiltUpstream {
		t.Fatalf("install record missing: %+v", doc.Installs)
	}
	if ptr := doc.Pointers["llama.cpp/prebuilt-upstream-llama-vulkan"]; ptr.ActiveDigest != rec.Digest {
		t.Fatalf("first install must activate: %+v", ptr)
	}
	if left := stagingDirsLeft(t, paths); len(left) > 0 {
		t.Fatalf("staging dirs left: %v", left)
	}

	// Idempotent re-install: same recipe + asset returns the same record.
	again, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err != nil {
		t.Fatalf("idempotent re-install: %v", err)
	}
	if again.Digest != rec.Digest || again.InstallDir != rec.InstallDir {
		t.Errorf("idempotent re-install = %+v, want %+v", again, rec)
	}

	// A SECOND recipe revision (different bytes → different digest) stages
	// alongside WITHOUT activating; explicit activation moves the pointer.
	f2 := newPrebuiltFixture(t, prebuiltFixtureOpts{mutateVariant: func(s string) string {
		return strings.Replace(s, "revision = 1", "revision = 2", 1)
	}})
	second, err := inst.InstallFromPrebuiltRecipe(ctx, f2.variantPath, f2.installOpts())
	if err != nil {
		t.Fatalf("second install: %v", err)
	}
	if second.Digest == rec.Digest {
		t.Fatal("recipe revision change must produce a different digest")
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	if ptr := doc.Pointers["llama.cpp/prebuilt-upstream-llama-vulkan"]; ptr.ActiveDigest != rec.Digest {
		t.Errorf("staged install must not activate: %+v", ptr)
	}
	activated, err := inst.InstallFromPrebuiltRecipe(ctx, f2.variantPath, PrebuiltRecipeOptions{
		LocalAssetPath: f2.assetPath, SkipNixOSPatch: true, Activate: true,
	})
	if err != nil {
		t.Fatalf("activation install: %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	ptr := doc.Pointers["llama.cpp/prebuilt-upstream-llama-vulkan"]
	if ptr.ActiveDigest != activated.Digest || ptr.LastKnownGoodDigest != rec.Digest {
		t.Errorf("after activation: %+v", ptr)
	}

	// A pin on a different digest blocks activation unless forced.
	err = inst.Stores.EngineInventory().Update(ctx, func(d *store.EngineInventoryDoc) error {
		p := d.Pointers["llama.cpp/prebuilt-upstream-llama-vulkan"]
		p.PinnedDigest = rec.Digest
		d.Pointers["llama.cpp/prebuilt-upstream-llama-vulkan"] = p
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	f3 := newPrebuiltFixture(t, prebuiltFixtureOpts{mutateVariant: func(s string) string {
		return strings.Replace(s, "revision = 1", "revision = 3", 1)
	}})
	if _, err := inst.InstallFromPrebuiltRecipe(ctx, f3.variantPath, PrebuiltRecipeOptions{
		LocalAssetPath: f3.assetPath, SkipNixOSPatch: true, Activate: true,
	}); !errors.Is(err, ErrPinnedConflict) {
		t.Errorf("pinned activation = %v, want ErrPinnedConflict", err)
	}
	forced, err := inst.InstallFromPrebuiltRecipe(ctx, f3.variantPath, PrebuiltRecipeOptions{
		LocalAssetPath: f3.assetPath, SkipNixOSPatch: true, Activate: true, Force: true,
	})
	if err != nil {
		t.Fatalf("forced activation: %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	if ptr := doc.Pointers["llama.cpp/prebuilt-upstream-llama-vulkan"]; ptr.ActiveDigest != forced.Digest {
		t.Errorf("forced activation did not move the pointer: %+v", ptr)
	}
}

func TestInstallFromPrebuiltRecipeCompanion(t *testing.T) {
	ctx := context.Background()
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{companion: true})
	inst, _ := testInstaller(t)

	rec, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err != nil {
		t.Fatalf("InstallFromPrebuiltRecipe: %v", err)
	}
	// The companion library lands BESIDE the executable.
	compPath := filepath.Join(rec.InstallDir, "llama-b13449", "bin", "libcudart.so.12")
	if _, err := os.Stat(compPath); err != nil {
		t.Fatalf("companion library missing: %v", err)
	}
	prov, err := ReadPrebuiltRecipeProvenance(rec.InstallDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(prov.CompanionSHA256) != 1 || prov.CompanionSHA256[0] != f.companionSHA {
		t.Errorf("provenance companion digests = %+v", prov.CompanionSHA256)
	}

	// A companion file that does not hash to the pin is rejected. A
	// fresh recipe revision keeps the install digest distinct so the
	// idempotent-reuse path does not short-circuit the check.
	bad := filepath.Join(t.TempDir(), "bad.tar.gz")
	if err := os.WriteFile(bad, []byte("wrong bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	f2 := newPrebuiltFixture(t, prebuiltFixtureOpts{companion: true, mutateVariant: func(s string) string {
		return strings.Replace(s, "revision = 1", "revision = 2", 1)
	}})
	if _, err := inst.InstallFromPrebuiltRecipe(context.Background(), f2.variantPath, PrebuiltRecipeOptions{
		LocalAssetPath: f2.assetPath, SkipNixOSPatch: true, LocalCompanionPaths: []string{bad},
	}); !errors.Is(err, ErrExecutableDigestMismatch) {
		t.Errorf("bad companion = %v, want ErrExecutableDigestMismatch", err)
	}

	// More companion files than the recipe declares is rejected.
	if _, err := inst.InstallFromPrebuiltRecipe(ctx, f2.variantPath, PrebuiltRecipeOptions{
		LocalAssetPath: f2.assetPath, SkipNixOSPatch: true, LocalCompanionPaths: []string{f2.companionPath, f2.companionPath},
	}); err == nil {
		t.Error("extra companion file: err = nil, want rejection")
	}
}

func TestInstallFromPrebuiltRecipeCompanionCollision(t *testing.T) {
	ctx := context.Background()
	// A companion whose top-level entry collides with a main-archive file
	// is a hard error (never a silent overwrite). The colliding archive
	// IS the pinned companion (the pin follows the override bytes), so
	// verification passes and the collision is what fires.
	collide := buildTarGz(t, []tarEntry{
		{name: "README", body: []byte("clobber attempt"), mode: 0o644},
	})
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{companion: true, companionBytes: collide})
	inst, paths := testInstaller(t)
	_, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err == nil || !strings.Contains(err.Error(), "collides") {
		t.Fatalf("collision = %v, want the companion-collision rejection", err)
	}
	if left := stagingDirsLeft(t, paths); len(left) > 0 {
		t.Fatalf("staging dirs left after failure: %v", left)
	}
}

func TestInstallFromPrebuiltRecipeRaw(t *testing.T) {
	ctx := context.Background()
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{
		format:         FormatRaw,
		rawAsset:       true,
		symlinks:       false,
		executablePath: "llama-server",
		linkage:        store.LinkageFullyStatic,
		backend:        "cpu",
	})
	inst, _ := testInstaller(t)
	rec, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err != nil {
		t.Fatalf("InstallFromPrebuiltRecipe (raw): %v", err)
	}
	got, err := os.ReadFile(filepath.Join(rec.InstallDir, "llama-server"))
	if err != nil || !bytesEqual(got, fakeExecutable) {
		t.Fatalf("raw executable content: %q, %v", got, err)
	}
	if rec.ExecutablePath != "llama-server" {
		t.Errorf("executable path = %q", rec.ExecutablePath)
	}
}

func TestInstallFromPrebuiltRecipeWithoutExecPin(t *testing.T) {
	ctx := context.Background()
	// executable_sha256 is OPTIONAL in the recipe contract: without a pin
	// the install records the computed digest of the extracted executable.
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{noExecPin: true})
	inst, _ := testInstaller(t)
	rec, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err != nil {
		t.Fatalf("InstallFromPrebuiltRecipe (no pin): %v", err)
	}
	if rec.ExecutableSHA256 != f.executableSHA {
		t.Errorf("executable sha = %q, want the computed %q", rec.ExecutableSHA256, f.executableSHA)
	}
	// ResolveExecutable re-verifies the recorded digest and returns the
	// spawn-ready reference (the nested executable path is preserved).
	ref, err := inst.ResolveExecutable(ctx, rec.Digest)
	if err != nil {
		t.Fatalf("ResolveExecutable: %v", err)
	}
	if ref.ExecutablePath != filepath.Join(rec.InstallDir, "llama-b13449", "bin", "llama-server") {
		t.Errorf("ResolveExecutable path = %q", ref.ExecutablePath)
	}
	if ref.Origin != store.OriginPrebuiltUpstream || ref.ExecutableSHA256 != f.executableSHA {
		t.Errorf("ResolveExecutable ref = %+v", ref)
	}
}

func TestInstallFromPrebuiltRecipeSymlinksNeedPrebuiltUpstream(t *testing.T) {
	ctx := context.Background()
	// A fully-static recipe with an archive containing a symlink is
	// rejected: in-root symlinks are ONLY honored for prebuilt-upstream.
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{
		linkage:  store.LinkageFullyStatic,
		backend:  "cpu",
		symlinks: true,
	})
	inst, _ := testInstaller(t)
	_, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err == nil || !strings.Contains(err.Error(), "unsafe archive entry") {
		t.Fatalf("fully-static symlink = %v, want the unsafe-entry rejection", err)
	}
}

func TestInstallFromPrebuiltRecipeAssetDigestMismatch(t *testing.T) {
	ctx := context.Background()
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{})
	// Tamper with the asset AFTER the recipe pinned it.
	if err := os.WriteFile(f.assetPath, []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	inst, _ := testInstaller(t)
	if _, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts()); !errors.Is(err, ErrExecutableDigestMismatch) {
		t.Errorf("tampered asset = %v, want ErrExecutableDigestMismatch", err)
	}
}

func TestInstallFromPrebuiltRecipeExecutablePinMismatch(t *testing.T) {
	ctx := context.Background()
	// The recipe pins an executable_sha256 that does not match the
	// extracted executable: hard rejection.
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{mutateVariant: func(s string) string {
		return strings.Replace(s, sha256Hex(fakeExecutable), strings.Repeat("ab", 32), 1)
	}})
	inst, _ := testInstaller(t)
	if _, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts()); !errors.Is(err, ErrExecutableDigestMismatch) {
		t.Errorf("wrong exec pin = %v, want ErrExecutableDigestMismatch", err)
	}
}

func TestInstallFromPrebuiltRecipeNoAssetSource(t *testing.T) {
	ctx := context.Background()
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{})
	inst, _ := testInstaller(t)
	inst.Downloads = nil
	if _, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, PrebuiltRecipeOptions{SkipNixOSPatch: true}); err == nil ||
		!strings.Contains(err.Error(), "no asset source") {
		t.Errorf("no asset source = %v, want the explicit error", err)
	}
}

func TestInstallFromPrebuiltRecipeRevoked(t *testing.T) {
	ctx := context.Background()
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{companion: true})
	inst, _ := testInstaller(t)

	// A revoked UPSTREAM ARCHIVE digest blocks the recipe install even
	// though the install digest is domain-separated.
	seedStableChannel(ctx, t, inst.Stores, []string{f.archiveSHA})
	if _, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts()); !errors.Is(err, ErrArtifactRevoked) {
		t.Errorf("revoked archive = %v, want ErrArtifactRevoked", err)
	}

	// A revoked COMPANION digest blocks it too.
	seedStableChannel(ctx, t, inst.Stores, []string{f.companionSHA})
	if _, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts()); !errors.Is(err, ErrArtifactRevoked) {
		t.Errorf("revoked companion = %v, want ErrArtifactRevoked", err)
	}
}

func TestPrebuiltRecipeRevocationsAfterInstallation(t *testing.T) {
	ctx := t.Context()
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{companion: true})
	inst, _ := testInstaller(t)
	rec, err := inst.InstallFromPrebuiltRecipe(ctx, f.variantPath, f.installOpts())
	if err != nil {
		t.Fatal(err)
	}
	ref, err := inst.ResolveExecutable(ctx, rec.Digest)
	if err != nil {
		t.Fatal(err)
	}
	for _, input := range []string{f.archiveSHA, f.companionSHA, sha256Hex([]byte("unrelated"))} {
		want := input == f.archiveSHA || input == f.companionSHA
		seedStableChannel(ctx, t, inst.Stores, []string{input})
		if _, err := inst.ResolveExecutable(ctx, rec.Digest); (err != nil) != want || errors.Is(err, ErrArtifactRevoked) != want {
			t.Errorf("resolve after revocation of %s: %v", input, err)
		}
		if err := CheckLaunchRevocations(ctx, inst.Stores, ref); (err != nil) != want || errors.Is(err, ErrArtifactRevoked) != want {
			t.Errorf("cached launch after revocation of %s: %v", input, err)
		}
		if list, err := inst.List(ctx); err != nil || len(list) != 1 || list[0].Revoked != want {
			t.Errorf("list after revocation of %s: %+v, %v", input, list, err)
		}
	}

	// Simulate an existing patched binary without requiring patchelf.
	prov, err := ReadPrebuiltRecipeProvenance(rec.InstallDir)
	if err != nil {
		t.Fatal(err)
	}
	prov.NixOSPatched = true
	path := filepath.Join(rec.InstallDir, PrebuiltRecipeProvenanceName)
	if err := writeJSONFile(path, prov); err != nil {
		t.Fatal(err)
	}
	orig := sha256Hex([]byte("original executable"))
	if err := writeNixOSCompatRecord(rec.InstallDir, NixOSCompatRecord{
		Schema: 1, OriginalExecutableSHA256: orig, PatchedExecutableSHA256: rec.ExecutableSHA256,
	}); err != nil {
		t.Fatal(err)
	}
	seedStableChannel(ctx, t, inst.Stores, []string{orig})
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); !errors.Is(err, ErrArtifactRevoked) {
		t.Errorf("original executable revocation: %v", err)
	}
	if err := os.Remove(filepath.Join(rec.InstallDir, NixOSCompatFileName)); err != nil {
		t.Fatal(err)
	}
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); err == nil {
		t.Error("missing patch provenance bypassed launch check")
	}
	prov.ArchiveSHA256 = sha256Hex([]byte("other archive"))
	prov.NixOSPatched = false
	if err := writeJSONFile(path, prov); err != nil {
		t.Fatal(err)
	}
	if _, err := inst.ResolveExecutable(ctx, rec.Digest); err == nil {
		t.Error("accepted provenance for a different archive")
	}
}

func TestInstallFromPrebuiltRecipeValidationErrors(t *testing.T) {
	cases := []struct {
		name    string
		opts    prebuiltFixtureOpts
		wantSub string
	}{
		{"build mode rejected", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			return strings.Replace(s, "mode = \"prebuilt\"", "mode = \"build\"", 1)
		}}, "install-prebuilt only accepts"},
		{"unknown top-level key", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			return s + "\nextra = true\n"
		}}, "unknown keys"},
		{"unknown compatibility key", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			return strings.Replace(s, "formats = [\"gguf\"]", "formats = [\"gguf\"]\nbogus = 1", 1)
		}}, "unknown keys"},
		{"build table rejected", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			return s + "\n[build]\n"
		}}, "[build] must be absent"},
		{"patches rejected", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			return strings.Replace(s, "mode = \"prebuilt\"", "mode = \"prebuilt\"\npatches = [\"x.patch\"]", 1)
		}}, "patches must be absent or empty"},
		{"tar.xz not installable", prebuiltFixtureOpts{format: FormatTarXzRecipe}, "not an installable format"},
		{"raw executable_path mismatch", prebuiltFixtureOpts{format: FormatRaw, rawAsset: true, executablePath: "bin/llama-server"}, "must equal package.executable"},
		{"variant/file-name mismatch", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			return strings.Replace(s, "variant = \"prebuilt-upstream-llama-vulkan\"", "variant = \"some-other-variant\"", 1)
		}}, "does not match the file name slug"},
		{"missing source.toml", prebuiltFixtureOpts{noSource: true}, "source.toml"},
		{"companion raw rejected", prebuiltFixtureOpts{companion: true, mutateVariant: func(s string) string {
			// Mutate ONLY the companion block's archive_format.
			head, tail, found := strings.Cut(s, "[[prebuilt.companions]]")
			if !found {
				return s
			}
			return head + "[[prebuilt.companions]]" + strings.Replace(tail, "archive_format = \"tar.gz\"", "archive_format = \"raw\"", 1)
		}}, "a companion is always a real archive"},
		{"missing license record", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			// The vulkan fixture carries license_files = [] plus the
			// upstream_license URL; dropping the URL leaves no record.
			return strings.Replace(s, "\nupstream_license = \"https://github.com/ggml-org/llama.cpp/blob/b13449/LICENSE\"", "", 1)
		}}, "upstream_license"},
		{"http upstream_license rejected", prebuiltFixtureOpts{mutateVariant: func(s string) string {
			return strings.Replace(s, "https://github.com/ggml-org/llama.cpp/blob/b13449/LICENSE", "http://github.com/ggml-org/llama.cpp/blob/b13449/LICENSE", 1)
		}}, "https:// URL or an SPDX expression"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newPrebuiltFixture(t, tc.opts)
			inst, _ := testInstaller(t)
			_, err := inst.InstallFromPrebuiltRecipe(context.Background(), f.variantPath, f.installOpts())
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("err = %v, want it to contain %q", err, tc.wantSub)
			}
		})
	}
}

func TestPrebuiltRecipeDigestDomainSeparation(t *testing.T) {
	// Deterministic.
	sha1 := PrebuiltRecipeSHA256([]byte("a"), []byte("b"))
	sha2 := PrebuiltRecipeSHA256([]byte("a"), []byte("b"))
	if sha1 != sha2 {
		t.Error("PrebuiltRecipeSHA256 is not deterministic")
	}
	dig1 := PrebuiltRecipeDigest("aa", "bb")
	dig2 := PrebuiltRecipeDigest("aa", "bb")
	if dig1 != dig2 {
		t.Error("PrebuiltRecipeDigest is not deterministic")
	}
	// Byte-order sensitive.
	if PrebuiltRecipeSHA256([]byte("a"), []byte("b")) == PrebuiltRecipeSHA256([]byte("b"), []byte("a")) {
		t.Error("PrebuiltRecipeSHA256 must be byte-order sensitive")
	}
	// Domain separation: the install digest is NOT a plain hash of the
	// inputs and never equals the recipe identity digest.
	archiveSHA, recipeSHA := strings.Repeat("a", 64), strings.Repeat("b", 64)
	digest := PrebuiltRecipeDigest(archiveSHA, recipeSHA)
	if digest == sha256Hex([]byte(archiveSHA+recipeSHA)) {
		t.Error("install digest must be domain-separated, not a plain concatenation hash")
	}
	if digest == PrebuiltRecipeSHA256([]byte(archiveSHA), []byte(recipeSHA)) {
		t.Error("install digest must differ from the recipe identity digest")
	}
	if PrebuiltRecipeDigest(archiveSHA, recipeSHA) == PrebuiltRecipeDigest(strings.Repeat("c", 64), recipeSHA) {
		t.Error("different archive digests must produce different install digests")
	}
}

func TestManagedPythonRequiresDedicatedAdapter(t *testing.T) {
	inst, _ := testInstaller(t)
	f := newPrebuiltFixture(t, prebuiltFixtureOpts{linkage: store.LinkageManagedPython})
	if _, err := inst.InstallFromPrebuiltRecipe(t.Context(), f.variantPath, f.installOpts()); !errors.Is(err, errNoPythonAdapter) {
		t.Fatalf("managed recipe without an adapter: %v", err)
	}
	if err := verifyInstalledExecutable(store.EngineInstall{Linkage: store.LinkageManagedPython}); !errors.Is(err, errNoPythonAdapter) {
		t.Fatalf("legacy install must not be activated: %v", err)
	}
}

func TestNativeGPUInstallPersistsRequirements(t *testing.T) {
	for _, backend := range []string{"sycl", "rocm"} {
		t.Run(backend, func(t *testing.T) {
			f := newPrebuiltFixture(t, prebuiltFixtureOpts{variant: "prebuilt-" + backend, backend: backend})
			inst, _ := testInstaller(t)
			rec, err := inst.InstallFromPrebuiltRecipe(t.Context(), f.variantPath, f.installOpts())
			if err != nil {
				t.Fatal(err)
			}
			doc, err := inst.Stores.EngineInventory().Read(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			c := doc.Installs[rec.Digest].Compatibility
			if c == nil || c.Validate() != nil || c.Backend != backend {
				t.Fatalf("saved requirements: %+v", c)
			}
			if backend == "rocm" && (c.ROCM.RuntimeVersion != "7.2" || len(c.ROCM.GFXTargets) != 1 || c.ROCM.GFXTargets[0] != "gfx1100") {
				t.Fatalf("lost ROCm requirements: %+v", c.ROCM)
			}
			if backend == "sycl" && (c.SYCL.RuntimeVersion != "2025.3.3" || c.SYCL.LoaderDiscovery != "linked") {
				t.Fatalf("lost SYCL requirements: %+v", c.SYCL)
			}
		})
	}
}
