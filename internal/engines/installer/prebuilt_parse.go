package installer

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/BurntSushi/toml"

	"github.com/mavericm1/llm-manager/internal/store"
)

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
	GPUTargets  []string        `toml:"gpu_targets"`
	OS          string          `toml:"os"`
	Arch        string          `toml:"arch"`
	Backend     string          `toml:"backend"`
	CPUFeatures []string        `toml:"cpu_features"`
	Linkage     string          `toml:"linkage"`
	Formats     []string        `toml:"formats"`
	GlibcMin    string          `toml:"glibc_min"`
	CUDA        *recipeCudaTF   `toml:"cuda"`
	Vulkan      *recipeVulkanTF `toml:"vulkan"`
	SYCL        *recipeSYCLTF   `toml:"sycl"`
	ROCM        *recipeROCMTF   `toml:"rocm"`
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

// recipeSYCLTF is the [compatibility.sycl] table.
type recipeSYCLTF struct {
	RuntimeVersion  string `toml:"runtime_version"`
	LoaderDiscovery string `toml:"loader_discovery"`
}

// recipeROCMTF is the [compatibility.rocm] table.
type recipeROCMTF struct {
	GFXTargets     []string `toml:"gfx_targets"`
	RuntimeVersion string   `toml:"runtime_version"`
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
			SYCL:             compat.SYCL,
			ROCM:             compat.ROCM,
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
		GPUTargets:  v.Compatibility.GPUTargets,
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
	if v.Compatibility.SYCL != nil {
		sy := v.Compatibility.SYCL
		compat.SYCL = &store.SYCLInfo{
			RuntimeVersion:  sy.RuntimeVersion,
			LoaderDiscovery: sy.LoaderDiscovery,
		}
	}
	if v.Compatibility.ROCM != nil {
		roc := v.Compatibility.ROCM
		compat.ROCM = &store.ROCmInfo{
			RuntimeVersion: roc.RuntimeVersion, GFXTargets: roc.GFXTargets,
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
