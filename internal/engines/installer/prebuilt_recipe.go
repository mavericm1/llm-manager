package installer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/BurntSushi/toml"

	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file implements the direct prebuilt-recipe install path (owner-
// approved Option 1 amendment, ARCHITECTURE.md §1/§4/§5/§6):
// "llmmgr engine install-prebuilt <recipe.toml>" consumes a Recipe Schema
// v1 mode = "prebuilt" recipe directly — the pinned official upstream
// release asset is downloaded (or supplied locally), verified against the
// pinned SHA-256, safely extracted (in-root relative symlinks honored for
// linkage "prebuilt-upstream"), optionally NixOS-patched, and committed as
// an immutable install with Origin "prebuilt-upstream".
//
// The install digest is DOMAIN-SEPARATED (PrebuiltRecipeDigest) exactly
// like the local-build digest: it can never collide with a signed registry
// archive digest, and the revocation gate additionally checks the raw
// pinned archive digest so a revoked upstream asset is refused here too.

// PrebuiltRecipeOptions controls one InstallFromPrebuiltRecipe call.
type PrebuiltRecipeOptions struct {
	// Activate promotes the new install to the family's active pointer
	// after installation. The FIRST install for a (name, variant) family
	// activates automatically when no active pointer exists yet; later
	// installs stage alongside the active engine unless Activate is true
	// — the exact same pin/activation rules as registry Install and local
	// builds (ARCHITECTURE.md §6).
	Activate bool
	// Force overrides a pin on a different digest during activation.
	Force bool
	// LocalAssetPath is a locally available copy of the pinned upstream
	// asset (the CLI --asset flag). It must be a regular file hashing to
	// the recipe's pinned [prebuilt].sha256; when set, no network I/O
	// happens for the main asset (offline installs).
	LocalAssetPath string
	// LocalCompanionPaths[i] is the local copy of companions[i] (the CLI
	// --companion flag, repeatable in recipe order). Entries are matched
	// by position; companions without a local path are downloaded. The
	// slice must not be longer than the companion list.
	LocalCompanionPaths []string
	// SkipNixOSPatch disables the NixOS interpreter/RUNPATH compatibility
	// patch for linkage "prebuilt-upstream" (the CLI --no-nixos-patch
	// flag). The patch is otherwise applied automatically on NixOS hosts
	// running the stub-ld.
	SkipNixOSPatch bool
	// OnProgress, when non-nil, receives the throttled progress events of
	// the pinned upstream asset download AND of every companion archive
	// download that is not supplied locally (forwarded into
	// download.Request.OnProgress). The zero value (nil) is a clean
	// no-op: an install without a progress sink behaves exactly as before
	// (100% backward compatible).
	OnProgress func(download.ProgressEvent)
}

// PrebuiltRecipeProvenanceName is the additional provenance file inside
// every prebuilt-recipe install directory (the analogue of the local
// build's local-build.json): it preserves the exact recipe identity, the
// upstream asset pins and the license record inside the immutable install.
const PrebuiltRecipeProvenanceName = "prebuilt-recipe.json"

// PrebuiltRecipeProvenance is the provenance record carried by every
// prebuilt-recipe install.
type PrebuiltRecipeProvenance struct {
	Schema           int      `json:"schema"`
	Name             string   `json:"name"`
	Variant          string   `json:"variant"`
	Version          string   `json:"version"`
	Digest           string   `json:"digest"`
	RecipeSHA256     string   `json:"recipe_sha256"`
	SourceRepo       string   `json:"source_repo"`
	SourceCommit     string   `json:"source_commit"`
	UpstreamVersion  string   `json:"upstream_version"`
	ArchiveSHA256    string   `json:"archive_sha256"`
	ArchiveFormat    string   `json:"archive_format"`
	ExecutablePath   string   `json:"executable_path"`
	ExecutableSHA256 string   `json:"executable_sha256"`
	UpstreamLicense  string   `json:"upstream_license,omitempty"`
	CompanionSHA256  []string `json:"companion_sha256,omitempty"`
	NixOSPatched     bool     `json:"nixos_patched"`
	RecordedAt       string   `json:"recorded_at"`
}

// ReadPrebuiltRecipeProvenance reads the prebuilt-recipe provenance record
// from an install directory.
func ReadPrebuiltRecipeProvenance(installDir string) (PrebuiltRecipeProvenance, error) {
	var prov PrebuiltRecipeProvenance
	data, err := os.ReadFile(filepath.Join(installDir, PrebuiltRecipeProvenanceName))
	if err != nil {
		return prov, fmt.Errorf("installer: read prebuilt-recipe provenance %s: %w", installDir, err)
	}
	if err := json.Unmarshal(data, &prov); err != nil {
		return prov, fmt.Errorf("installer: parse prebuilt-recipe provenance %s: %w", installDir, err)
	}
	return prov, nil
}

// PrebuiltRecipeSHA256 returns the deterministic recipe identity digest:
// the 64-hex SHA-256 over the canonical encoding
// "prebuilt-recipe-sha\x00" + source TOML bytes + "\x00" + variant TOML
// bytes. It identifies the EXACT recipe files consumed by this install
// (the registry contract's canonical merged-JSON digest is a 0A
// packaging concern; this domain-separated digest is the local identity
// recorded in knownRecipes.json and prebuilt-recipe.json).
func PrebuiltRecipeSHA256(sourceTOML, variantTOML []byte) string {
	h := sha256.New()
	_, _ = h.Write([]byte("prebuilt-recipe-sha\x00"))
	_, _ = h.Write(sourceTOML)
	_, _ = h.Write([]byte{0})
	_, _ = h.Write(variantTOML)
	return hex.EncodeToString(h.Sum(nil))
}

// PrebuiltRecipeDigest returns the deterministic immutable install digest
// for a prebuilt-recipe install: the 64-hex SHA-256 over the canonical
// encoding "prebuilt-recipe\x00" + archiveSHA256 + "\x00" + recipeSHA256.
// The "prebuilt-recipe" domain prefix makes recipe digests strictly
// distinct from signed registry archive digests AND local-build digests
// even for byte-identical content.
func PrebuiltRecipeDigest(archiveSHA256, recipeSHA256 string) string {
	h := sha256.New()
	_, _ = h.Write([]byte("prebuilt-recipe\x00"))
	_, _ = h.Write([]byte(archiveSHA256))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(recipeSHA256))
	return hex.EncodeToString(h.Sum(nil))
}

// ---------------------------------------------------------------------------
// Recipe TOML documents (recipe-schema.md v1, mode = "prebuilt" subset).
// ---------------------------------------------------------------------------

// recipeSourceDoc is the shared source identity (recipes/<engine>/source.toml).
type recipeSourceDoc struct {
	Schema int            `toml:"schema"`
	Name   string         `toml:"name"`
	Source recipeSourceTF `toml:"source"`
}

// recipeSourceTF is the [source] table.
type recipeSourceTF struct {
	Repo            string   `toml:"repo"`
	Commit          string   `toml:"commit"`
	UpstreamVersion string   `toml:"upstream_version"`
	Submodules      []string `toml:"submodules"`
	Dep             []string `toml:"dep"`
}

// recipeVariantDoc is the per-variant definition
// (recipes/<engine>/<variant>.toml). Only the mode = "prebuilt" subset is
// decoded here: [build] is presence-probed and rejected, patches must be
// absent or empty.
type recipeVariantDoc struct {
	Revision      int               `toml:"revision"`
	Variant       string            `toml:"variant"`
	Mode          string            `toml:"mode"`
	Patches       []string          `toml:"patches"`
	Build         *recipeBuildTable `toml:"build"`
	Prebuilt      *recipePrebuiltTF `toml:"prebuilt"`
	Compatibility recipeCompatTF    `toml:"compatibility"`
	Package       recipePackageTF   `toml:"package"`
}

// recipeBuildTable is presence-probed only: a prebuilt recipe must not
// carry a [build] table.
type recipeBuildTable struct{}

// recipePrebuiltTF is the [prebuilt] table (§5.5).
type recipePrebuiltTF struct {
	URLs             []string            `toml:"urls"`
	SHA256           string              `toml:"sha256"`
	ArchiveFormat    string              `toml:"archive_format"`
	ExecutablePath   string              `toml:"executable_path"`
	ExecutableSHA256 string              `toml:"executable_sha256"`
	Companions       []recipeCompanionTF `toml:"companions"`
}

// recipeCompanionTF is one [[prebuilt.companions]] entry: exactly
// { urls, sha256, archive_format } (the recipe contract pins no size).
type recipeCompanionTF struct {
	URLs          []string `toml:"urls"`
	SHA256        string   `toml:"sha256"`
	ArchiveFormat string   `toml:"archive_format"`
}

// recipeCompatTF is the [compatibility] table (§8, shared vocabulary).
type recipeCompatTF struct {
	OS          string          `toml:"os"`
	Arch        string          `toml:"arch"`
	Backend     string          `toml:"backend"`
	CPUFeatures []string        `toml:"cpu_features"`
	Linkage     string          `toml:"linkage"`
	Formats     []string        `toml:"formats"`
	GlibcMin    string          `toml:"glibc_min"`
	CUDA        *recipeCudaTF   `toml:"cuda"`
	Vulkan      *recipeVulkanTF `toml:"vulkan"`
}

// recipeCudaTF is the [compatibility.cuda] table.
type recipeCudaTF struct {
	ToolkitVersion   string   `toml:"toolkit_version"`
	MinDriverVersion string   `toml:"min_driver_version"`
	SMTargets        []string `toml:"sm_targets"`
	PTXTargets       []string `toml:"ptx_targets"`
}

// recipeVulkanTF is the [compatibility.vulkan] table.
type recipeVulkanTF struct {
	MinAPIVersion   string `toml:"min_api_version"`
	LoaderDiscovery string `toml:"loader_discovery"`
}

// recipePackageTF is the [package] table (§5.4).
type recipePackageTF struct {
	Executable      string   `toml:"executable"`
	Adapter         string   `toml:"adapter"`
	AdapterVersion  int      `toml:"adapter_version"`
	LicenseFiles    []string `toml:"license_files"`
	UpstreamLicense string   `toml:"upstream_license"`
}

var (
	recipeNameRE    = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
	recipeVariantRE = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*$`)
	glibcMinRE      = regexp.MustCompile(`^[0-9]+\.[0-9]+$`)
)

// parsedPrebuiltRecipe is the fully validated merge of source.toml +
// <variant>.toml for one mode = "prebuilt" recipe.
type parsedPrebuiltRecipe struct {
	// sourceBytes / variantBytes are the EXACT file bytes (the recipe
	// identity digest is computed over them).
	sourceBytes  []byte
	variantBytes []byte
	// recipeSHA256 is PrebuiltRecipeSHA256(sourceBytes, variantBytes).
	recipeSHA256 string
	// sourceRepo is the pinned upstream repository URL (provenance).
	sourceRepo string
	// artifact is the registry-artifact projection of the recipe (Size is
	// filled in at asset-resolution time, companions carry no pinned
	// size in the recipe contract).
	artifact store.RegistryArtifact
	// companions are the validated companion pins in recipe order.
	companions []store.CompanionArchive
	// upstreamLicense is the optional [package].upstream_license record.
	upstreamLicense string
}

// parsePrebuiltRecipe reads and strictly validates the two TOML documents
// of one mode = "prebuilt" recipe: the sibling source.toml and the given
// <variant>.toml. Unknown keys are rejected at every level (strict
// BurntSushi/toml metadata check), and every field-level rule of
// recipe-schema.md §3–§5 relevant to installation is enforced.
func parsePrebuiltRecipe(variantTOMLPath string) (*parsedPrebuiltRecipe, error) {
	variantTOMLPath = filepath.Clean(variantTOMLPath)
	variantData, err := readRecipeTOML(variantTOMLPath)
	if err != nil {
		return nil, err
	}
	sourcePath := filepath.Join(filepath.Dir(variantTOMLPath), "source.toml")
	sourceData, err := readRecipeTOML(sourcePath)
	if err != nil {
		return nil, err
	}

	var src recipeSourceDoc
	srcMD, err := toml.Decode(string(sourceData), &src)
	if err != nil {
		return nil, fmt.Errorf("installer: parse %s: %w", sourcePath, err)
	}
	var v recipeVariantDoc
	vmd, err := toml.Decode(string(variantData), &v)
	if err != nil {
		return nil, fmt.Errorf("installer: parse %s: %w", variantTOMLPath, err)
	}
	// Strict unknown-key rejection at EVERY level (recipe-schema.md: every
	// table has an exact key set).
	if err := rejectUndecoded(srcMD, sourcePath); err != nil {
		return nil, err
	}
	if err := rejectUndecoded(vmd, variantTOMLPath); err != nil {
		return nil, err
	}

	if err := validateRecipeSource(&src, sourcePath); err != nil {
		return nil, err
	}
	compat, err := validateRecipeVariant(&v, vmd, variantTOMLPath)
	if err != nil {
		return nil, err
	}

	companions := make([]store.CompanionArchive, 0, len(v.Prebuilt.Companions))
	for _, comp := range v.Prebuilt.Companions {
		companions = append(companions, store.CompanionArchive{
			URLs:          comp.URLs,
			SHA256:        comp.SHA256,
			ArchiveFormat: comp.ArchiveFormat,
		})
	}

	recipe := &parsedPrebuiltRecipe{
		sourceBytes:     sourceData,
		variantBytes:    variantData,
		recipeSHA256:    PrebuiltRecipeSHA256(sourceData, variantData),
		sourceRepo:      src.Source.Repo,
		companions:      companions,
		upstreamLicense: strings.TrimSpace(v.Package.UpstreamLicense),
		artifact: store.RegistryArtifact{
			Name:             src.Name,
			Variant:          v.Variant,
			UpstreamVersion:  src.Source.UpstreamVersion,
			Commit:           src.Source.Commit,
			RecipeRevision:   v.Revision,
			Mode:             store.ModePrebuilt,
			Adapter:          v.Package.Adapter,
			AdapterVersion:   v.Package.AdapterVersion,
			Executable:       v.Package.Executable,
			OS:               compat.OS,
			Arch:             compat.Arch,
			Backend:          compat.Backend,
			Linkage:          compat.Linkage,
			CPUFeatures:      compat.CPUFeatures,
			Formats:          compat.Formats,
			GlibcMin:         compat.GlibcMin,
			CUDA:             compat.CUDA,
			Vulkan:           compat.Vulkan,
			ArchiveFormat:    v.Prebuilt.ArchiveFormat,
			ExecutablePath:   v.Prebuilt.ExecutablePath,
			SHA256:           v.Prebuilt.SHA256,
			ExecutableSHA256: v.Prebuilt.ExecutableSHA256,
			URLs:             v.Prebuilt.URLs,
		},
	}
	if err := validatePrebuiltPackage(&v, variantTOMLPath); err != nil {
		return nil, err
	}
	return recipe, nil
}

// readRecipeTOML reads one recipe TOML file (regular file only) and
// returns its exact bytes.
func readRecipeTOML(path string) ([]byte, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		return nil, fmt.Errorf("installer: recipe file %s: %w", path, err)
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("installer: recipe file %s is not a regular file", path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("installer: read %s: %w", path, err)
	}
	return data, nil
}

// rejectUndecoded rejects any TOML key the strict document structs do not
// consume (unknown keys are rejected at every level).
func rejectUndecoded(md toml.MetaData, path string) error {
	undecoded := md.Undecoded()
	if len(undecoded) == 0 {
		return nil
	}
	keys := make([]string, 0, len(undecoded))
	for _, k := range undecoded {
		keys = append(keys, k.String())
	}
	return fmt.Errorf("installer: %s: unknown keys: %s", path, strings.Join(keys, ", "))
}

// validateRecipeSource enforces the shared source identity rules
// (recipe-schema.md §3).
func validateRecipeSource(src *recipeSourceDoc, path string) error {
	if src.Schema != 1 {
		return fmt.Errorf("installer: %s: schema is %d, want 1", path, src.Schema)
	}
	if !recipeNameRE.MatchString(src.Name) {
		return fmt.Errorf("installer: %s: name %q must match ^[A-Za-z0-9][A-Za-z0-9._-]*$", path, src.Name)
	}
	if !strings.HasPrefix(src.Source.Repo, "https://") || len(src.Source.Repo) <= len("https://") ||
		strings.ContainsFunc(src.Source.Repo, func(r rune) bool { return r <= ' ' || r == 0x7f }) {
		return fmt.Errorf("installer: %s: source.repo must be an https:// URL without whitespace, got %q", path, src.Source.Repo)
	}
	if !isHex40(src.Source.Commit) {
		return fmt.Errorf("installer: %s: source.commit %q must be a full 40-character lowercase hex git commit SHA", path, src.Source.Commit)
	}
	if src.Source.UpstreamVersion == "" || strings.ContainsFunc(src.Source.UpstreamVersion, func(r rune) bool { return r <= ' ' || r == 0x7f }) {
		return fmt.Errorf("installer: %s: source.upstream_version must be a non-empty string without whitespace, got %q", path, src.Source.UpstreamVersion)
	}
	return nil
}

// validateRecipeVariant enforces every field-level rule of the variant
// document for mode = "prebuilt" (recipe-schema.md §5) and returns the
// validated compatibility projection.
func validateRecipeVariant(v *recipeVariantDoc, md toml.MetaData, path string) (*store.CompatibilitySummary, error) {
	if v.Revision < 1 {
		return nil, fmt.Errorf("installer: %s: revision %d must be >= 1", path, v.Revision)
	}
	if !recipeVariantRE.MatchString(v.Variant) {
		return nil, fmt.Errorf("installer: %s: variant %q must match ^[a-z0-9][a-z0-9._-]*$", path, v.Variant)
	}
	// The file name IS the variant slug (recipe-schema.md §1).
	stem := strings.TrimSuffix(filepath.Base(path), ".toml")
	if stem != v.Variant {
		return nil, fmt.Errorf("installer: %s: variant %q does not match the file name slug %q", path, v.Variant, stem)
	}
	if v.Mode != store.ModePrebuilt {
		return nil, fmt.Errorf("installer: %s: mode %q: install-prebuilt only accepts mode = \"prebuilt\" recipes (use 'llmmgr engine build' for mode = \"build\")", path, v.Mode)
	}
	if len(v.Patches) > 0 {
		return nil, fmt.Errorf("installer: %s: patches must be absent or empty in mode = \"prebuilt\" (a prebuilt binary cannot be patched)", path)
	}
	if v.Build != nil {
		return nil, fmt.Errorf("installer: %s: [build] must be absent in mode = \"prebuilt\" recipes", path)
	}
	if v.Prebuilt == nil {
		return nil, fmt.Errorf("installer: %s: [prebuilt] is required in mode = \"prebuilt\" recipes", path)
	}
	pb := v.Prebuilt

	// urls: non-empty array of unique https:// URLs without whitespace.
	if len(pb.URLs) == 0 {
		return nil, fmt.Errorf("installer: %s: prebuilt.urls must be a non-empty array", path)
	}
	urlSeen := make(map[string]bool, len(pb.URLs))
	for i, u := range pb.URLs {
		if !strings.HasPrefix(u, "https://") || len(u) <= len("https://") ||
			strings.ContainsFunc(u, func(r rune) bool { return r <= ' ' || r == 0x7f }) {
			return nil, fmt.Errorf("installer: %s: prebuilt.urls[%d] must be an https:// URL without whitespace: %q", path, i, u)
		}
		if urlSeen[u] {
			return nil, fmt.Errorf("installer: %s: prebuilt.urls contains duplicate entry %q", path, u)
		}
		urlSeen[u] = true
	}
	if !isHex64(pb.SHA256) {
		return nil, fmt.Errorf("installer: %s: prebuilt.sha256 %q must be a 64-character lowercase hex SHA-256 digest", path, pb.SHA256)
	}
	// archive_format: the recipe vocabulary includes tar.xz, but v1
	// packaging/installation does not (extract.go: tar.xz is not an
	// installable format here).
	switch pb.ArchiveFormat {
	case FormatTar, FormatTarGz, FormatTarZst, FormatZip, FormatRaw:
	case FormatTarXzRecipe:
		return nil, fmt.Errorf("installer: %s: archive_format %q is in the recipe vocabulary but is not an installable format in v1 (use tar, tar.zst, tar.gz, zip or raw)", path, pb.ArchiveFormat)
	default:
		return nil, fmt.Errorf("installer: %s: prebuilt.archive_format must be one of \"tar\", \"tar.gz\", \"tar.zst\", \"tar.xz\", \"zip\", \"raw\", got %q", path, pb.ArchiveFormat)
	}
	if err := validateSafeRelPath(pb.ExecutablePath); err != nil {
		return nil, fmt.Errorf("installer: %s: prebuilt.executable_path: %w", path, err)
	}
	if pb.ArchiveFormat == FormatRaw && pb.ExecutablePath != v.Package.Executable {
		return nil, fmt.Errorf("installer: %s: with archive_format \"raw\", prebuilt.executable_path must equal package.executable %q, got %q", path, v.Package.Executable, pb.ExecutablePath)
	}
	// executable_sha256: OPTIONAL pin; present (even empty) must be 64-hex.
	if md.IsDefined("prebuilt", "executable_sha256") {
		if !isHex64(pb.ExecutableSHA256) {
			return nil, fmt.Errorf("installer: %s: prebuilt.executable_sha256 %q must be a 64-character lowercase hex SHA-256 digest (omit the key when the digest is not pinned)", path, pb.ExecutableSHA256)
		}
	}
	// companions: each entry validates in validateCompanionTOML.
	for i := range pb.Companions {
		if err := validateCompanionTOML(&pb.Companions[i], i, path); err != nil {
			return nil, err
		}
	}

	// [compatibility]: the shared frozen vocabulary.
	compat := &store.CompatibilitySummary{
		OS:          v.Compatibility.OS,
		Arch:        v.Compatibility.Arch,
		Backend:     v.Compatibility.Backend,
		Linkage:     v.Compatibility.Linkage,
		CPUFeatures: v.Compatibility.CPUFeatures,
		Formats:     v.Compatibility.Formats,
		GlibcMin:    v.Compatibility.GlibcMin,
	}
	if v.Compatibility.CUDA != nil {
		c := v.Compatibility.CUDA
		compat.CUDA = &store.CudaInfo{
			ToolkitVersion:   c.ToolkitVersion,
			MinDriverVersion: c.MinDriverVersion,
			SMTargets:        c.SMTargets,
			PTXTargets:       c.PTXTargets,
		}
	}
	if v.Compatibility.Vulkan != nil {
		vk := v.Compatibility.Vulkan
		compat.Vulkan = &store.VulkanInfo{
			MinAPIVersion:   vk.MinAPIVersion,
			LoaderDiscovery: vk.LoaderDiscovery,
		}
	}
	if err := compat.Validate(); err != nil {
		return nil, fmt.Errorf("installer: %s: compatibility: %w", path, err)
	}
	if compat.GlibcMin != "" && !glibcMinRE.MatchString(compat.GlibcMin) {
		return nil, fmt.Errorf("installer: %s: compatibility.glibc_min %q must look like \"<major>.<minor>\" (e.g. \"2.28\")", path, compat.GlibcMin)
	}
	if compat.CUDA != nil {
		if compat.CUDA.ToolkitVersion == "" || compat.CUDA.MinDriverVersion == "" {
			return nil, fmt.Errorf("installer: %s: compatibility.cuda requires non-empty toolkit_version and min_driver_version", path)
		}
		if len(compat.CUDA.SMTargets) == 0 {
			return nil, fmt.Errorf("installer: %s: compatibility.cuda.sm_targets must be non-empty", path)
		}
	}
	if compat.Vulkan != nil {
		if compat.Vulkan.MinAPIVersion == "" {
			return nil, fmt.Errorf("installer: %s: compatibility.vulkan.min_api_version must be non-empty", path)
		}
		if compat.Vulkan.LoaderDiscovery != "volk" && compat.Vulkan.LoaderDiscovery != "linked" {
			return nil, fmt.Errorf("installer: %s: compatibility.vulkan.loader_discovery %q must be \"volk\" or \"linked\"", path, compat.Vulkan.LoaderDiscovery)
		}
	}
	return compat, nil
}

// FormatTarXzRecipe is the recipe-vocabulary tar.xz format that the
// installer vocabulary deliberately does not support (extract.go).
const FormatTarXzRecipe = "tar.xz"

// validateCompanionTOML enforces the [[prebuilt.companions]] entry rules
// (recipe-schema.md §5.5): exactly { urls, sha256, archive_format };
// unique non-empty https URLs, 64-hex sha256 and a real archive format
// (never "raw"; tar.xz is not installable in v1).
func validateCompanionTOML(comp *recipeCompanionTF, index int, path string) error {
	where := fmt.Sprintf("installer: %s: prebuilt.companions[%d]", path, index)
	if len(comp.URLs) == 0 {
		return fmt.Errorf("%s: urls must be a non-empty array", where)
	}
	urlSeen := make(map[string]bool, len(comp.URLs))
	for i, u := range comp.URLs {
		if !strings.HasPrefix(u, "https://") || len(u) <= len("https://") ||
			strings.ContainsFunc(u, func(r rune) bool { return r <= ' ' || r == 0x7f }) {
			return fmt.Errorf("%s: urls[%d] must be an https:// URL without whitespace: %q", where, i, u)
		}
		if urlSeen[u] {
			return fmt.Errorf("%s: urls contains duplicate entry %q", where, u)
		}
		urlSeen[u] = true
	}
	if !isHex64(comp.SHA256) {
		return fmt.Errorf("%s: sha256 %q must be a 64-character lowercase hex SHA-256 digest", where, comp.SHA256)
	}
	switch comp.ArchiveFormat {
	case FormatTar, FormatTarGz, FormatTarZst, FormatZip:
	case FormatTarXzRecipe:
		return fmt.Errorf("%s: archive_format %q is in the recipe vocabulary but is not an installable format in v1", where, comp.ArchiveFormat)
	case FormatRaw:
		return fmt.Errorf("%s: archive_format must not be \"raw\" (a companion is always a real archive)", where)
	default:
		return fmt.Errorf("%s: archive_format must be one of \"tar\", \"tar.gz\", \"tar.zst\", \"tar.xz\", \"zip\", got %q", where, comp.ArchiveFormat)
	}
	return nil
}

// validatePrebuiltPackage enforces the [package] license rules for
// mode = "prebuilt" (recipe-schema.md §5.4): at least one of
// license_files / upstream_license must carry the license record;
// upstream_license is an SPDX expression or an https:// URL.
func validatePrebuiltPackage(v *recipeVariantDoc, path string) error {
	pkg := v.Package
	if pkg.Executable == "" {
		return fmt.Errorf("installer: %s: package.executable must be non-empty", path)
	}
	if err := validateSafeBasename(pkg.Executable); err != nil {
		return fmt.Errorf("installer: %s: package.executable: %w", path, err)
	}
	if pkg.Adapter == "" {
		return fmt.Errorf("installer: %s: package.adapter must be non-empty", path)
	}
	if pkg.AdapterVersion < 1 {
		return fmt.Errorf("installer: %s: package.adapter_version %d must be >= 1", path, pkg.AdapterVersion)
	}
	upstream := strings.TrimSpace(pkg.UpstreamLicense)
	if len(pkg.LicenseFiles) == 0 && upstream == "" {
		return fmt.Errorf("installer: %s: mode \"prebuilt\" requires non-empty license_files or an upstream_license reference (SPDX expression or https:// URL)", path)
	}
	if upstream != "" {
		if strings.HasPrefix(upstream, "http://") {
			return fmt.Errorf("installer: %s: package.upstream_license must be an https:// URL or an SPDX expression, got %q", path, upstream)
		}
		if strings.HasPrefix(upstream, "https://") &&
			strings.ContainsFunc(upstream, func(r rune) bool { return r <= ' ' || r == 0x7f }) {
			return fmt.Errorf("installer: %s: package.upstream_license URL must not contain whitespace: %q", path, upstream)
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// InstallFromPrebuiltRecipe.
// ---------------------------------------------------------------------------

// InstallFromPrebuiltRecipe installs one Recipe Schema v1 mode =
// "prebuilt" recipe directly (owner-approved Option 1 amendment):
//
//  1. parse + strictly validate the sibling source.toml and the variant
//     TOML (unknown keys rejected; every §5 field rule enforced),
//  2. compute the deterministic recipe identity digest and the
//     domain-separated install digest,
//  3. refuse known-revoked digests (the install digest, the raw pinned
//     archive digest AND the executable/companion digests),
//  4. serialize per-family installs under the installation flock,
//  5. fast-fail on a pin blocking activation and reuse an already-
//     installed, on-disk-verified build idempotently,
//  6. resolve the asset: the local --asset file (hash-verified against
//     the pinned SHA-256) or a verified 1D download; companions likewise
//     (--companion local files or verified downloads),
//  7. stage + safely extract (in-root relative symlinks allowed for
//     linkage "prebuilt-upstream"), verify the executable against the
//     pinned executable_sha256 when present (otherwise record the
//     computed digest), extract companions beside the executable,
//  8. apply the NixOS interpreter/RUNPATH compatibility patch on stub-ld
//     hosts (NO-OP elsewhere or with SkipNixOSPatch),
//  9. atomically promote into engines/<name>/<variant>/<version>/<sha>/
//     and commit knownRecipes.json → engineInventory.json in the
//     canonical lock order with Origin "prebuilt-upstream".
func (in *Installer) InstallFromPrebuiltRecipe(ctx context.Context, variantTOMLPath string, opts PrebuiltRecipeOptions) (store.EngineInstall, error) {
	recipe, err := parsePrebuiltRecipe(variantTOMLPath)
	if err != nil {
		return store.EngineInstall{}, err
	}
	artifact := recipe.artifact
	if len(opts.LocalCompanionPaths) > len(recipe.companions) {
		return store.EngineInstall{}, fmt.Errorf("installer: %d companion file(s) given but the recipe declares %d companion(s)", len(opts.LocalCompanionPaths), len(recipe.companions))
	}

	// Step 6 (resolve) runs BEFORE the identity gates below only to learn
	// the verified asset size; the digest pins come from the recipe, so
	// the revocation gate can run on the pinned digests directly.
	digest := PrebuiltRecipeDigest(artifact.SHA256, recipe.recipeSHA256)

	// Step 3: revocation gate — the domain-separated install digest, the
	// RAW pinned archive digest (a revoked upstream asset must be refused
	// here exactly as in the registry path), the pinned executable digest
	// and every companion digest.
	revokedDigests := []string{digest, artifact.SHA256}
	if artifact.ExecutableSHA256 != "" {
		revokedDigests = append(revokedDigests, artifact.ExecutableSHA256)
	}
	for _, comp := range recipe.companions {
		revokedDigests = append(revokedDigests, comp.SHA256)
	}
	if err := in.checkNotRevoked(ctx, revokedDigests...); err != nil {
		return store.EngineInstall{}, err
	}

	// Step 4: per-engine installation flock (same lock as every other
	// install path). Store locks are never held across the download.
	release, err := acquireInstallLock(ctx, in.Paths.LocksDir(), artifact.Name, artifact.Variant)
	if err != nil {
		return store.EngineInstall{}, err
	}
	defer release()

	// Step 5: pin fast-fail + idempotent reuse.
	if opts.Activate && !opts.Force {
		doc, rerr := in.Stores.EngineInventory().Read(ctx)
		if rerr != nil {
			return store.EngineInstall{}, fmt.Errorf("installer: read engineInventory: %w", rerr)
		}
		if ptr, ok := doc.Pointers[artifact.Name+"/"+artifact.Variant]; ok &&
			ptr.PinnedDigest != "" && ptr.PinnedDigest != digest && ptr.ActiveDigest != "" {
			return store.EngineInstall{}, fmt.Errorf("%w: %s/%s is pinned to %s", ErrPinnedConflict, artifact.Name, artifact.Variant, ptr.PinnedDigest)
		}
	}
	if existing, done, ierr := in.prebuiltIdempotent(ctx, digest, opts); ierr != nil || done {
		return existing, ierr
	}

	// Step 6: resolve + verify the main asset (local file or download).
	asset, aerr := in.resolvePrebuiltAsset(ctx, artifact, opts)
	if aerr != nil {
		return store.EngineInstall{}, aerr
	}
	defer asset.cleanup()
	artifact.Size = asset.size

	// Companions: local files (hash-verified) or verified downloads.
	companionPaths := make([]string, len(recipe.companions))
	companions := recipe.companions
	for i := range companions {
		if i < len(opts.LocalCompanionPaths) && strings.TrimSpace(opts.LocalCompanionPaths[i]) != "" {
			p, err := verifyLocalCompanion(opts.LocalCompanionPaths[i], companions[i].SHA256, i)
			if err != nil {
				return store.EngineInstall{}, err
			}
			companionPaths[i] = p
			companions[i].Size = fileSizeOrZero(p)
			continue
		}
		p, size, err := in.downloadPrebuiltCompanion(ctx, artifact, i, companions[i], opts.OnProgress)
		if err != nil {
			return store.EngineInstall{}, err
		}
		companionPaths[i] = p
		companions[i].Size = size
		defer func(path string) { _ = os.Remove(path) }(p)
	}
	artifact.Companions = companions

	// The resolved artifact must now satisfy the full install-path
	// validation (size, digests, formats, companion rules).
	if err := validateArtifact(artifact); err != nil {
		return store.EngineInstall{}, err
	}

	// Steps 7–9: stage, verify, patch, promote, commit.
	now := time.Now().UTC()
	if in.Now != nil {
		now = in.Now().UTC()
	}
	staged, execSHA, _, serr := in.stagePrebuilt(ctx, artifact, recipe, asset.path, companionPaths, now, opts.SkipNixOSPatch)
	if serr != nil {
		return store.EngineInstall{}, serr
	}

	version := VersionString(artifact)
	installDir, err := in.Paths.EngineInstallDir(artifact.Name, artifact.Variant, version, digest)
	if err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: resolve install dir: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(installDir), 0o755); err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: create parent of %s: %w", installDir, err)
	}
	promoted := false
	if _, statErr := os.Stat(installDir); statErr == nil {
		// A concurrent/prior run already published this exact digest:
		// drop the staging copy and reuse the published install.
		_ = os.RemoveAll(staged)
	} else if err := os.Rename(staged, installDir); err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: promote staged prebuilt install to %s: %w", installDir, err)
	} else {
		promoted = true
	}

	record, err := in.commitPrebuiltRecipe(ctx, recipe, artifact, digest, version, installDir, execSHA, now, opts)
	if err != nil {
		if promoted {
			_ = os.RemoveAll(installDir)
		}
		return store.EngineInstall{}, err
	}
	return record, nil
}

// prebuiltIdempotent returns the existing record when this exact digest
// is already installed and verified on disk, optionally applying the
// activation rules. It reports done=true when the caller can return
// immediately.
func (in *Installer) prebuiltIdempotent(ctx context.Context, digest string, opts PrebuiltRecipeOptions) (store.EngineInstall, bool, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: read engineInventory: %w", err)
	}
	existing, ok := doc.Installs[digest]
	if !ok {
		return store.EngineInstall{}, false, nil
	}
	if err := verifyInstalledExecutable(existing); err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: existing prebuilt install %s failed verification: %w", digest, err)
	}
	if !opts.Activate {
		return existing, true, nil
	}
	if err := in.activateDigest(ctx, existing.Name, existing.Variant, digest, opts.Force); err != nil {
		return store.EngineInstall{}, false, err
	}
	return existing, true, nil
}

// resolvedAsset is one resolved (downloaded or locally supplied) main
// asset with its cleanup function.
type resolvedAsset struct {
	path    string
	size    int64
	cleanup func()
}

// resolvePrebuiltAsset resolves the pinned upstream asset: the local
// --asset file (verified to hash to the pinned SHA-256) or a verified
// 1D download with mirror fallback.
func (in *Installer) resolvePrebuiltAsset(ctx context.Context, artifact store.RegistryArtifact, opts PrebuiltRecipeOptions) (resolvedAsset, error) {
	if strings.TrimSpace(opts.LocalAssetPath) != "" {
		p := opts.LocalAssetPath
		fi, err := os.Lstat(p)
		if err != nil {
			return resolvedAsset{}, fmt.Errorf("installer: local asset %s: %w", p, err)
		}
		if !fi.Mode().IsRegular() {
			return resolvedAsset{}, fmt.Errorf("installer: local asset %s is not a regular file", p)
		}
		got, err := hashFileSHA256(p)
		if err != nil {
			return resolvedAsset{}, fmt.Errorf("installer: hash local asset %s: %w", p, err)
		}
		if got != artifact.SHA256 {
			return resolvedAsset{}, fmt.Errorf("%w: local asset %s: recipe pins %s, file hashes to %s", ErrExecutableDigestMismatch, p, artifact.SHA256, got)
		}
		return resolvedAsset{path: p, size: fi.Size(), cleanup: func() {}}, nil
	}
	if in.Downloads == nil {
		return resolvedAsset{}, errors.New("installer: no asset source: pass --asset <local-file> or configure the download client")
	}
	destDir := in.Paths.DownloadsCacheDir()
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return resolvedAsset{}, fmt.Errorf("installer: create downloads cache dir: %w", err)
	}
	ext := ".bin"
	if artifact.ArchiveFormat != FormatRaw {
		ext = "." + artifact.ArchiveFormat
	}
	dest := filepath.Join(destDir, fmt.Sprintf("engine-prebuilt-%s%s", artifact.SHA256, ext))
	res, err := in.Downloads.Download(ctx, download.Request{
		URLs:           artifact.URLs,
		DestPath:       dest,
		BookkeepingDir: destDir,
		ExpectedSHA256: artifact.SHA256,
		RequireSHA256:  true,
		OnProgress:     opts.OnProgress,
	})
	if err != nil {
		return resolvedAsset{}, fmt.Errorf("installer: download prebuilt asset %s/%s %s: %w", artifact.Name, artifact.Variant, artifact.SHA256, err)
	}
	return resolvedAsset{path: res.DestPath, size: res.Size, cleanup: func() { _ = os.Remove(res.DestPath) }}, nil
}

// downloadPrebuiltCompanion verifies one companion archive through the
// 1D client (full SHA-256 verification; the recipe contract pins no
// companion size) into the downloads cache. onProgress (may be nil) is
// forwarded into the download request.
func (in *Installer) downloadPrebuiltCompanion(ctx context.Context, artifact store.RegistryArtifact, index int, comp store.CompanionArchive, onProgress func(download.ProgressEvent)) (string, int64, error) {
	if in.Downloads == nil {
		return "", 0, fmt.Errorf("installer: companion %d of %s/%s has no local file and no download client is configured", index, artifact.Name, artifact.Variant)
	}
	destDir := in.Paths.DownloadsCacheDir()
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return "", 0, fmt.Errorf("installer: create downloads cache dir: %w", err)
	}
	dest := filepath.Join(destDir, fmt.Sprintf("engine-prebuilt-companion-%s-%d.%s", artifact.SHA256, index, comp.ArchiveFormat))
	res, err := in.Downloads.Download(ctx, download.Request{
		URLs:           comp.URLs,
		DestPath:       dest,
		BookkeepingDir: destDir,
		ExpectedSHA256: comp.SHA256,
		RequireSHA256:  true,
		OnProgress:     onProgress,
	})
	if err != nil {
		return "", 0, fmt.Errorf("installer: download companion %d of %s/%s %s: %w", index, artifact.Name, artifact.Variant, comp.SHA256, err)
	}
	return res.DestPath, res.Size, nil
}

// verifyLocalCompanion checks that a locally supplied companion file is a
// regular file hashing to the pinned SHA-256.
func verifyLocalCompanion(path, wantSHA256 string, index int) (string, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		return "", fmt.Errorf("installer: companion file %d (%s): %w", index, path, err)
	}
	if !fi.Mode().IsRegular() {
		return "", fmt.Errorf("installer: companion file %d (%s) is not a regular file", index, path)
	}
	got, err := hashFileSHA256(path)
	if err != nil {
		return "", fmt.Errorf("installer: hash companion file %d (%s): %w", index, path, err)
	}
	if got != wantSHA256 {
		return "", fmt.Errorf("%w: companion file %d (%s): recipe pins %s, file hashes to %s", ErrExecutableDigestMismatch, index, path, wantSHA256, got)
	}
	return path, nil
}

// fileSizeOrZero returns the size of path or 0 when it cannot be stat'd
// (the digest is the trust anchor; the size is bookkeeping only).
func fileSizeOrZero(path string) int64 {
	fi, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return fi.Size()
}

// stagePrebuilt extracts the verified asset and its companions into a
// fresh staging directory under engines/, verifies the executable against
// the pinned executable_sha256 (when present), applies the NixOS
// compatibility patch and writes the provenance records. It returns the
// staging directory, the final executable digest (post-patch when
// patched) and whether the NixOS patch was applied. On ANY error the
// staging directory is removed.
func (in *Installer) stagePrebuilt(ctx context.Context, artifact store.RegistryArtifact, recipe *parsedPrebuiltRecipe, archivePath string, companionPaths []string, now time.Time, skipNixOSPatch bool) (string, string, bool, error) {
	limits := in.extractionLimits(artifact)
	enginesDir := in.Paths.EnginesDir()
	if err := os.MkdirAll(enginesDir, 0o755); err != nil {
		return "", "", false, fmt.Errorf("installer: create engines dir: %w", err)
	}
	staged, err := os.MkdirTemp(enginesDir, ".staging-")
	if err != nil {
		return "", "", false, fmt.Errorf("installer: create staging dir: %w", err)
	}
	fail := func(err error) (string, string, bool, error) {
		_ = os.RemoveAll(staged)
		return "", "", false, err
	}
	if err := Extract(ctx, artifact.ArchiveFormat, archivePath, staged, artifact.ExecutablePath, limits); err != nil {
		return fail(fmt.Errorf("installer: extract %s: %w", artifact.SHA256, err))
	}
	execPath := filepath.Join(staged, filepath.FromSlash(artifact.ExecutablePath))
	if err := os.Chmod(execPath, 0o755); err != nil {
		return fail(fmt.Errorf("installer: chmod %s: %w", execPath, err))
	}
	got, err := hashFileSHA256(execPath)
	if err != nil {
		return fail(fmt.Errorf("installer: hash extracted executable: %w", err))
	}
	execSHA := got
	if artifact.ExecutableSHA256 != "" && got != artifact.ExecutableSHA256 {
		return fail(fmt.Errorf("%w: %s/%s: recipe pins %s, extracted executable hashes to %s", ErrExecutableDigestMismatch, artifact.Name, artifact.Variant, artifact.ExecutableSHA256, got))
	}
	// Companions land beside the executable so $ORIGIN-relative loading
	// finds them (the NixOS patch puts $ORIGIN first in the RUNPATH).
	for i, companionPath := range companionPaths {
		if err := in.extractCompanion(ctx, staged, execPath, i, artifact.Companions[i], companionPath, limits); err != nil {
			return fail(err)
		}
	}
	// NixOS interpreter/RPATH compatibility patch (NO-OP on non-NixOS
	// hosts, non-prebuilt-upstream linkage or with SkipNixOSPatch).
	compatRec, applied, err := applyNixOSCompat(ctx, staged, execPath, artifact.Linkage, artifact.Backend, skipNixOSPatch, now)
	if err != nil {
		return fail(err)
	}
	if applied {
		if err := writeNixOSCompatRecord(staged, compatRec); err != nil {
			return fail(err)
		}
		execSHA = compatRec.PatchedExecutableSHA256
	}
	// The provenance record preserves the recipe identity, the upstream
	// pins and the license record inside the immutable install.
	companionSHAs := make([]string, 0, len(artifact.Companions))
	for _, comp := range artifact.Companions {
		companionSHAs = append(companionSHAs, comp.SHA256)
	}
	prov := PrebuiltRecipeProvenance{
		Schema:           1,
		Name:             artifact.Name,
		Variant:          artifact.Variant,
		Version:          VersionString(artifact),
		Digest:           PrebuiltRecipeDigest(artifact.SHA256, recipe.recipeSHA256),
		RecipeSHA256:     recipe.recipeSHA256,
		SourceRepo:       recipe.sourceRepo,
		SourceCommit:     artifact.Commit,
		UpstreamVersion:  artifact.UpstreamVersion,
		ArchiveSHA256:    artifact.SHA256,
		ArchiveFormat:    artifact.ArchiveFormat,
		ExecutablePath:   filepath.ToSlash(artifact.ExecutablePath),
		ExecutableSHA256: execSHA,
		UpstreamLicense:  recipe.upstreamLicense,
		CompanionSHA256:  companionSHAs,
		NixOSPatched:     applied,
		RecordedAt:       now.Format(time.RFC3339),
	}
	if err := writeJSONFile(filepath.Join(staged, PrebuiltRecipeProvenanceName), prov); err != nil {
		return fail(err)
	}
	return staged, execSHA, applied, nil
}

// writeJSONFile writes v as indented JSON with a trailing newline to
// path.
func writeJSONFile(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("installer: marshal %s: %w", path, err)
	}
	data = append(data, '\n')
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("installer: write %s: %w", path, err)
	}
	return nil
}

// commitPrebuiltRecipe commits the prebuilt-recipe install to the two
// state stores in the canonical lock order (knownRecipes →
// engineInventory, ARCHITECTURE.md §3) and applies the exact pin /
// activation rules shared by every install path.
func (in *Installer) commitPrebuiltRecipe(ctx context.Context, recipe *parsedPrebuiltRecipe, artifact store.RegistryArtifact, digest, version, installDir, execSHA string, now time.Time, opts PrebuiltRecipeOptions) (store.EngineInstall, error) {
	// 1. knownRecipes upsert (canonical order: knownRecipes first).
	err := in.Stores.KnownRecipes().Update(ctx, func(doc *store.KnownRecipesDoc) error {
		if doc.Recipes == nil {
			doc.Recipes = map[string]store.KnownRecipe{}
		}
		doc.Recipes[artifact.Name+"/"+artifact.Variant] = store.KnownRecipe{
			Name:            artifact.Name,
			Variant:         artifact.Variant,
			Mode:            store.ModePrebuilt,
			Revision:        artifact.RecipeRevision,
			UpstreamVersion: artifact.UpstreamVersion,
			Commit:          artifact.Commit,
			RecipeSHA256:    recipe.recipeSHA256,
			Compatibility: store.CompatibilitySummary{
				OS:          artifact.OS,
				Arch:        artifact.Arch,
				Backend:     artifact.Backend,
				Linkage:     artifact.Linkage,
				CPUFeatures: artifact.CPUFeatures,
				Formats:     artifact.Formats,
				GlibcMin:    artifact.GlibcMin,
				CUDA:        artifact.CUDA,
				Vulkan:      artifact.Vulkan,
			},
			UpdatedAt: now.Format(time.RFC3339),
		}
		return nil
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: commit knownRecipes: %w", err)
	}

	// 2. engineInventory: immutable install record + pointer rules.
	record := store.EngineInstall{
		Digest:           digest,
		ExecutableSHA256: execSHA,
		Name:             artifact.Name,
		Variant:          artifact.Variant,
		Version:          version,
		UpstreamVersion:  artifact.UpstreamVersion,
		Commit:           artifact.Commit,
		RecipeRevision:   artifact.RecipeRevision,
		Adapter:          artifact.Adapter,
		AdapterVersion:   artifact.AdapterVersion,
		Executable:       filepath.Base(artifact.ExecutablePath),
		ExecutablePath:   filepath.ToSlash(artifact.ExecutablePath),
		InstallDir:       installDir,
		Origin:           store.OriginPrebuiltUpstream,
		Linkage:          artifact.Linkage,
		Backend:          artifact.Backend,
		InstalledAt:      now.Format(time.RFC3339),
	}
	err = in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		if doc.Installs == nil {
			doc.Installs = map[string]store.EngineInstall{}
		}
		doc.Installs[digest] = record
		key := artifact.Name + "/" + artifact.Variant
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		ptr := doc.Pointers[key]
		if ptr.ActiveDigest == "" {
			// First install for this family: it becomes active.
			ptr.ActiveDigest = digest
		} else if opts.Activate {
			if ptr.PinnedDigest != "" && ptr.PinnedDigest != digest && !opts.Force {
				return fmt.Errorf("%w: %s is pinned to %s", ErrPinnedConflict, key, ptr.PinnedDigest)
			}
			if ptr.ActiveDigest != digest {
				ptr.LastKnownGoodDigest = ptr.ActiveDigest
			}
			ptr.ActiveDigest = digest
		}
		doc.Pointers[key] = ptr
		return nil
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: commit engineInventory: %w", err)
	}
	return record, nil
}
