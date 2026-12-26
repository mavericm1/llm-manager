package installer

import (
	"context"
	"embed"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/BurntSushi/toml"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// embeddedRecipeCacheKey uniquely identifies a (compile-time immutable
// embed.FS, root) discovery call so repeated CLI/TUI/sync invocations do
// not re-parse and re-hash all embedded recipe TOML files.
type embeddedRecipeCacheKey struct {
	fsys embed.FS
	root string
}

var (
	embeddedRecipeCacheMu sync.RWMutex
	embeddedRecipeCache   = map[embeddedRecipeCacheKey][]RecipeEntry{}
)

// cloneRecipeEntries returns an independent deep copy of entries so
// callers cannot mutate slices or pointer sub-structs in cached results.
func cloneRecipeEntries(entries []RecipeEntry) []RecipeEntry {
	if len(entries) == 0 {
		return nil
	}
	out := make([]RecipeEntry, len(entries))
	for i, e := range entries {
		e.Compatibility = cloneCompatibilitySummary(e.Compatibility)
		out[i] = e
	}
	return out
}

func cloneCompatibilitySummary(c store.CompatibilitySummary) store.CompatibilitySummary {
	c.GPUTargets = slices.Clone(c.GPUTargets)
	c.CPUFeatures = slices.Clone(c.CPUFeatures)
	c.Formats = slices.Clone(c.Formats)
	if c.CUDA != nil {
		cp := *c.CUDA
		cp.SMTargets = slices.Clone(cp.SMTargets)
		cp.PTXTargets = slices.Clone(cp.PTXTargets)
		c.CUDA = &cp
	}
	if c.Vulkan != nil {
		cp := *c.Vulkan
		c.Vulkan = &cp
	}
	if c.SYCL != nil {
		cp := *c.SYCL
		c.SYCL = &cp
	}
	if c.ROCM != nil {
		cp := *c.ROCM
		cp.GFXTargets = slices.Clone(cp.GFXTargets)
		c.ROCM = &cp
	}
	return c
}

// This file implements the embedded recipe catalog surface: FS-based
// discovery of the Recipe Schema v1 recipes (BOTH mode = "prebuilt" and
// mode = "build"), deterministic <name>/<variant> lookup, the
// knownRecipes.json sync that keeps ~/.local/state/llm-manager/
// knownRecipes.json populated and inspectable, the host-compatibility
// evaluation behind `llmmgr engine recipes`, and the FS-based prebuilt
// install (InstallFromPrebuiltRecipeFS) that materializes exactly the two
// recipe TOML files of one entry and delegates to the fully verified
// InstallFromPrebuiltRecipe — zero duplicated security/verification logic.

// ErrRecipeNotFound marks a <name>/<variant> selector that matches no
// recipe in the catalog. The wrapped error lists the available prebuilt
// recipes so the CLI can point the user at a workable short name.
var ErrRecipeNotFound = errors.New("installer: recipe not found")

// RecipeEntry is one discovered recipe variant: the merged identity of
// its sibling source.toml and <variant>.toml plus the exact FS paths of
// both files (slash-separated, relative to the catalog root).
type RecipeEntry struct {
	// Name and Variant form the "<name>/<variant>" catalog key.
	Name    string
	Variant string
	// Mode is "prebuilt" or "build" (store.ModePrebuilt / store.ModeBuild).
	Mode string
	// Revision is the recipe revision (>= 1).
	Revision int
	// UpstreamVersion and Commit are the pinned source identity.
	UpstreamVersion string
	Commit          string
	// RecipeSHA256 is the domain-separated recipe identity digest over the
	// EXACT source + variant TOML bytes (PrebuiltRecipeSHA256) — the same
	// identity the install path records in knownRecipes.json and
	// prebuilt-recipe.json.
	RecipeSHA256 string
	// Adapter / AdapterVersion are the [package] adapter record.
	Adapter        string
	AdapterVersion int
	// Compatibility is the validated [compatibility] projection.
	Compatibility store.CompatibilitySummary
	// SourcePath and VariantPath are the slash-separated relative FS paths
	// of the sibling source.toml and the <variant>.toml within the catalog
	// FS (e.g. "llama.cpp-prebuilt/source.toml",
	// "llama.cpp-prebuilt/prebuilt-cpu.toml").
	SourcePath  string
	VariantPath string
	// UpstreamLicense is the optional [package].upstream_license record.
	UpstreamLicense string
}

// Key returns the "<name>/<variant>" catalog key.
func (e RecipeEntry) Key() string { return e.Name + "/" + e.Variant }

// catalogVariantDoc decodes one variant TOML for catalog discovery: it
// covers BOTH modes with the exact top-level key set of Recipe Schema v1.
// The [build] table is decoded leniently (its full key set is owned by the
// frozen recipe-schema contract and validated by the recipe validator and
// scripts/build-engine.sh); everything else is strictly rejected.
type catalogVariantDoc struct {
	Revision int    `toml:"revision"`
	Variant  string `toml:"variant"`
	Mode     string `toml:"mode"`
	Patches  []struct {
		File             string `toml:"file"`
		SHA256           string `toml:"sha256"`
		Purpose          string `toml:"purpose"`
		UpstreamIssue    string `toml:"upstream_issue"`
		RemovalCondition string `toml:"removal_condition"`
	} `toml:"patches"`
	Build         *catalogBuildTF   `toml:"build"`
	Prebuilt      *recipePrebuiltTF `toml:"prebuilt"`
	Compatibility recipeCompatTF    `toml:"compatibility"`
	Package       recipePackageTF   `toml:"package"`
}

// catalogBuildTF is the lenient [build] table projection (presence and
// the documented keys; unknown nested keys are tolerated here on purpose).
type catalogBuildTF struct {
	Driver    string   `toml:"driver"`
	Toolchain string   `toml:"toolchain"`
	Image     string   `toml:"image"`
	Args      []string `toml:"args"`
	Targets   []string `toml:"targets"`
}

// DiscoverRecipes walks <root>/*/*.toml in fsys (skipping the sibling
// source.toml files, the "schema" directory and hidden/underscore
// directories) and returns one RecipeEntry per variant recipe, parsing
// BOTH mode = "prebuilt" and mode = "build" recipes, validating the
// essential Recipe Schema v1 invariants, rejecting duplicate
// (name, variant) keys across directories, and returning the entries
// deterministically sorted (prebuilt first, then Name, then Variant).
//
// The essential invariants are: schema = 1 and the source identity rules
// (validateRecipeSource), the variant slug equals the file name, revision
// >= 1, mode is "build" or "prebuilt" with the matching [build] /
// [prebuilt] table present (and the opposite table absent), no patches in
// mode = "prebuilt", the frozen compatibility vocabulary
// (store.CompatibilitySummary.Validate plus the glibc_min shape and the
// linkage/mode rule), and the required [package] fields. Full per-mode
// validation stays where installation happens: InstallFromPrebuiltRecipe
// re-validates every prebuilt rule strictly, and mode = "build" recipes
// are consumed by scripts/build-engine.sh through the frozen recipe
// contract.
func DiscoverRecipes(fsys fs.FS, root string) ([]RecipeEntry, error) {
	if fsys == nil {
		return nil, errors.New("installer: recipe catalog: no filesystem given")
	}
	if strings.TrimSpace(root) == "" {
		root = "."
	}
	if efs, ok := fsys.(embed.FS); ok && fs.ValidPath(root) {
		key := embeddedRecipeCacheKey{fsys: efs, root: root}
		embeddedRecipeCacheMu.RLock()
		cached, hit := embeddedRecipeCache[key]
		embeddedRecipeCacheMu.RUnlock()
		if hit {
			return cloneRecipeEntries(cached), nil
		}
		entries, err := discoverRecipesUncached(fsys, root)
		if err != nil {
			return nil, err
		}
		embeddedRecipeCacheMu.Lock()
		embeddedRecipeCache[key] = cloneRecipeEntries(entries)
		embeddedRecipeCacheMu.Unlock()
		return entries, nil
	}
	return discoverRecipesUncached(fsys, root)
}

func discoverRecipesUncached(fsys fs.FS, root string) ([]RecipeEntry, error) {
	top, err := fs.ReadDir(fsys, root)
	if err != nil {
		return nil, fmt.Errorf("installer: recipe catalog: read %s: %w", root, err)
	}
	var entries []RecipeEntry
	seen := map[string]string{} // "<name>/<variant>" → owning directory
	for _, dirEnt := range top {
		if !dirEnt.IsDir() {
			continue
		}
		dirName := dirEnt.Name()
		// The schema tooling directory and hidden/underscore directories
		// never carry recipes.
		if dirName == "schema" || strings.HasPrefix(dirName, ".") || strings.HasPrefix(dirName, "_") {
			continue
		}
		dirPath := path.Join(root, dirName)
		files, err := fs.ReadDir(fsys, dirPath)
		if err != nil {
			return nil, fmt.Errorf("installer: recipe catalog: read %s: %w", dirPath, err)
		}
		var (
			sourceLoaded bool
			sourcePath   string
			sourceData   []byte
			src          recipeSourceDoc
		)
		for _, fileEnt := range files {
			if fileEnt.IsDir() || !strings.HasSuffix(fileEnt.Name(), ".toml") {
				continue
			}
			if fileEnt.Name() == "source.toml" {
				continue // the shared source identity is loaded as a sibling
			}
			if !sourceLoaded {
				sourcePath = path.Join(dirPath, "source.toml")
				sourceData, src, err = loadValidatedRecipeSource(fsys, sourcePath)
				if err != nil {
					return nil, err
				}
				sourceLoaded = true
			}
			variantPath := path.Join(dirPath, fileEnt.Name())
			entry, err := discoverRecipeEntryWithSource(fsys, sourcePath, sourceData, &src, variantPath)
			if err != nil {
				return nil, err
			}
			if prev, ok := seen[entry.Key()]; ok {
				return nil, fmt.Errorf("installer: recipe catalog: duplicate recipe %q in %s and %s", entry.Key(), prev, dirPath)
			}
			seen[entry.Key()] = dirPath
			entries = append(entries, entry)
		}
	}
	sort.Slice(entries, func(i, j int) bool {
		a, b := entries[i], entries[j]
		if modeSortRank(a.Mode) != modeSortRank(b.Mode) {
			return modeSortRank(a.Mode) < modeSortRank(b.Mode)
		}
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		return a.Variant < b.Variant
	})
	return entries, nil
}

// modeSortRank orders the catalog: prebuilt recipes first (the
// prebuilt-first policy, ARCHITECTURE.md §1/§4), then build recipes.
func modeSortRank(mode string) int {
	if mode == store.ModePrebuilt {
		return 0
	}
	return 1
}

// loadValidatedRecipeSource reads, parses and validates a shared source.toml
// once for all sibling variant TOML files in the same recipe directory.
func loadValidatedRecipeSource(fsys fs.FS, sourcePath string) ([]byte, recipeSourceDoc, error) {
	sourceData, err := fs.ReadFile(fsys, sourcePath)
	if err != nil {
		return nil, recipeSourceDoc{}, fmt.Errorf("installer: recipe catalog: read %s: %w", sourcePath, err)
	}
	var src recipeSourceDoc
	srcMD, err := toml.Decode(string(sourceData), &src)
	if err != nil {
		return nil, recipeSourceDoc{}, fmt.Errorf("installer: recipe catalog: parse %s: %w", sourcePath, err)
	}
	if err := rejectUndecoded(srcMD, sourcePath); err != nil {
		return nil, recipeSourceDoc{}, err
	}
	if err := validateRecipeSource(&src, sourcePath); err != nil {
		return nil, recipeSourceDoc{}, err
	}
	return sourceData, src, nil
}

// discoverRecipeEntryWithSource reads, parses and validates one
// <variant>.toml against an already-validated sibling source.toml and
// projects them onto a RecipeEntry.
func discoverRecipeEntryWithSource(fsys fs.FS, sourcePath string, sourceData []byte, src *recipeSourceDoc, variantPath string) (RecipeEntry, error) {
	variantData, err := fs.ReadFile(fsys, variantPath)
	if err != nil {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: read %s: %w", variantPath, err)
	}

	var v catalogVariantDoc
	vmd, err := toml.Decode(string(variantData), &v)
	if err != nil {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: parse %s: %w", variantPath, err)
	}
	if err := rejectCatalogUndecoded(vmd, variantPath); err != nil {
		return RecipeEntry{}, err
	}

	// The file name IS the variant slug (recipe-schema.md §1).
	stem := strings.TrimSuffix(path.Base(variantPath), ".toml")
	if stem != v.Variant {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: variant %q does not match the file name slug %q", variantPath, v.Variant, stem)
	}
	if v.Revision < 1 {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: revision %d must be >= 1", variantPath, v.Revision)
	}
	switch v.Mode {
	case store.ModePrebuilt:
		if v.Prebuilt == nil {
			return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: [prebuilt] is required in mode = \"prebuilt\" recipes", variantPath)
		}
		if v.Build != nil {
			return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: [build] must be absent in mode = \"prebuilt\" recipes", variantPath)
		}
		if len(v.Patches) > 0 {
			return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: patches must be absent or empty in mode = \"prebuilt\" recipes", variantPath)
		}
	case store.ModeBuild:
		if v.Build == nil {
			return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: [build] is required in mode = \"build\" recipes", variantPath)
		}
		if v.Prebuilt != nil {
			return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: [prebuilt] must be absent in mode = \"build\" recipes", variantPath)
		}
	default:
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: mode %q must be \"build\" or \"prebuilt\"", variantPath, v.Mode)
	}

	compat, err := catalogCompatSummary(&v, variantPath)
	if err != nil {
		return RecipeEntry{}, err
	}
	// The prebuilt-upstream linkage classifies an official upstream release
	// binary and is only valid for mode = "prebuilt" (recipe-schema.md §5.3).
	if (compat.Linkage == store.LinkagePrebuiltUpstream || compat.Linkage == store.LinkageManagedPython) && v.Mode != store.ModePrebuilt {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: linkage %q is only valid for mode = \"prebuilt\" recipes", variantPath, compat.Linkage)
	}

	if v.Package.Executable == "" {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: package.executable must be non-empty", variantPath)
	}
	if v.Package.Adapter == "" {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: package.adapter must be non-empty", variantPath)
	}
	if v.Package.AdapterVersion < 1 {
		return RecipeEntry{}, fmt.Errorf("installer: recipe catalog: %s: package.adapter_version %d must be >= 1", variantPath, v.Package.AdapterVersion)
	}

	return RecipeEntry{
		Name:            src.Name,
		Variant:         v.Variant,
		Mode:            v.Mode,
		Revision:        v.Revision,
		UpstreamVersion: src.Source.UpstreamVersion,
		Commit:          src.Source.Commit,
		RecipeSHA256:    PrebuiltRecipeSHA256(sourceData, variantData),
		Adapter:         v.Package.Adapter,
		AdapterVersion:  v.Package.AdapterVersion,
		Compatibility:   *compat,
		SourcePath:      sourcePath,
		VariantPath:     variantPath,
		UpstreamLicense: strings.TrimSpace(v.Package.UpstreamLicense),
	}, nil
}

// rejectCatalogUndecoded rejects unknown top-level keys of a variant
// document, tolerating unknown keys INSIDE the [build] table (decoded
// leniently there: its full key set belongs to the frozen recipe-schema
// contract).
func rejectCatalogUndecoded(md toml.MetaData, variantPath string) error {
	var keys []string
	for _, k := range md.Undecoded() {
		if len(k) > 0 && k[0] == "build" {
			continue
		}
		keys = append(keys, k.String())
	}
	if len(keys) == 0 {
		return nil
	}
	return fmt.Errorf("installer: %s: unknown keys: %s", variantPath, strings.Join(keys, ", "))
}

// catalogCompatSummary projects the [compatibility] table onto the frozen
// shared compatibility vocabulary and validates it.
func catalogCompatSummary(v *catalogVariantDoc, variantPath string) (*store.CompatibilitySummary, error) {
	c := &store.CompatibilitySummary{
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
		cc := v.Compatibility.CUDA
		c.CUDA = &store.CudaInfo{
			ToolkitVersion:   cc.ToolkitVersion,
			MinDriverVersion: cc.MinDriverVersion,
			SMTargets:        cc.SMTargets,
			PTXTargets:       cc.PTXTargets,
		}
	}
	if v.Compatibility.Vulkan != nil {
		vk := v.Compatibility.Vulkan
		c.Vulkan = &store.VulkanInfo{
			MinAPIVersion:   vk.MinAPIVersion,
			LoaderDiscovery: vk.LoaderDiscovery,
		}
	}
	if v.Compatibility.SYCL != nil {
		sy := v.Compatibility.SYCL
		c.SYCL = &store.SYCLInfo{
			RuntimeVersion:  sy.RuntimeVersion,
			LoaderDiscovery: sy.LoaderDiscovery,
		}
	}
	if v.Compatibility.ROCM != nil {
		roc := v.Compatibility.ROCM
		c.ROCM = &store.ROCmInfo{
			RuntimeVersion: roc.RuntimeVersion,
			GFXTargets:     roc.GFXTargets,
		}
	}
	if err := c.Validate(); err != nil {
		return nil, fmt.Errorf("installer: recipe catalog: %s: compatibility: %w", variantPath, err)
	}
	if c.GlibcMin != "" && !glibcMinRE.MatchString(c.GlibcMin) {
		return nil, fmt.Errorf("installer: recipe catalog: %s: compatibility.glibc_min %q must look like \"<major>.<minor>\" (e.g. \"2.28\")", variantPath, c.GlibcMin)
	}
	return c, nil
}

// LookupRecipe resolves the "<name>/<variant>" selector (e.g.
// "llama.cpp/prebuilt-cpu", "llamAmpere/prebuilt-cuda12-sm86",
// "mistral.rs/prebuilt-cpu") against the discovered catalog. An unknown
// selector fails with ErrRecipeNotFound listing the available prebuilt
// recipes.
func LookupRecipe(entries []RecipeEntry, selector string) (RecipeEntry, error) {
	selector = strings.TrimSpace(selector)
	name, variant, ok := strings.Cut(selector, "/")
	if !ok || name == "" || variant == "" || strings.Contains(variant, "/") {
		return RecipeEntry{}, fmt.Errorf("installer: invalid recipe selector %q: expected <name>/<variant> (e.g. llama.cpp/prebuilt-cpu)", selector)
	}
	for _, e := range entries {
		if e.Name == name && e.Variant == variant {
			return e, nil
		}
	}
	var prebuilt []string
	for _, e := range entries {
		if e.Mode == store.ModePrebuilt {
			prebuilt = append(prebuilt, e.Key())
		}
	}
	if len(prebuilt) == 0 {
		return RecipeEntry{}, fmt.Errorf("%w: %s/%s: the catalog lists no prebuilt recipes (use 'llmmgr engine recipes' for the full catalog)", ErrRecipeNotFound, name, variant)
	}
	return RecipeEntry{}, fmt.Errorf("%w: %s/%s: available prebuilt recipes: %s (use 'llmmgr engine recipes' for the full catalog)", ErrRecipeNotFound, name, variant, strings.Join(prebuilt, ", "))
}

// SyncKnownRecipes atomically upserts every discovered recipe into
// knownRecipes.json (schema 1, canonical single-store lock: the store
// manager owns the atomic write and the flock). It returns the number of
// synced recipes so knownRecipes.json stays populated and inspectable
// (~/.local/state/llm-manager/knownRecipes.json).
func SyncKnownRecipes(ctx context.Context, stores *store.Manager, entries []RecipeEntry) (int, error) {
	if stores == nil {
		return 0, errors.New("installer: sync knownRecipes: no store manager configured")
	}
	now := time.Now().UTC().Format(time.RFC3339)
	err := stores.KnownRecipes().Update(ctx, func(doc *store.KnownRecipesDoc) error {
		if doc.Recipes == nil {
			doc.Recipes = map[string]store.KnownRecipe{}
		}
		for _, e := range entries {
			doc.Recipes[e.Key()] = store.KnownRecipe{
				Name:            e.Name,
				Variant:         e.Variant,
				Mode:            e.Mode,
				Revision:        e.Revision,
				UpstreamVersion: e.UpstreamVersion,
				Commit:          e.Commit,
				RecipeSHA256:    e.RecipeSHA256,
				Compatibility:   e.Compatibility,
				UpdatedAt:       now,
			}
		}
		return nil
	})
	if err != nil {
		return 0, fmt.Errorf("installer: sync knownRecipes: %w", err)
	}
	return len(entries), nil
}

// EvaluateRecipeCompatibility reports whether one recipe fits THIS host:
// OS/arch, the required CPU ISA features, the glibc floor (driver-dependent
// and prebuilt-upstream linkage), the NVIDIA driver version + SM/PTX
// coverage (cuda backend), the Vulkan loader/device availability (vulkan
// backend), the SYCL Level Zero loader/device availability (sycl backend)
// and the ROCm kfd interface/device availability (rocm backend). The reason
// is a concise, human-readable rejection cause ("" when compatible) —
// `llmmgr engine recipes` prints it at a glance so the user can see which
// recipes fit this machine.
func EvaluateRecipeCompatibility(entry RecipeEntry, host hwdetect.Snapshot) (compatible bool, reason string) {
	c := entry.Compatibility
	if c.Linkage == store.LinkageManagedPython && !hasVLLMLock(entry.Variant, entry.RecipeSHA256) {
		return false, errNoPythonAdapter.Error()
	}
	if c.OS != "" && c.OS != host.OS {
		return false, fmt.Sprintf("recipe targets %s but the host is %s", c.OS, orUnknown(host.OS))
	}
	if c.Arch != "" && c.Arch != host.Arch {
		return false, fmt.Sprintf("recipe targets %s but the host is %s", c.Arch, orUnknown(host.Arch))
	}
	if len(c.CPUFeatures) > 0 {
		if host.CPU.Confidence == hwdetect.ConfidenceUnknown {
			return false, fmt.Sprintf("CPU features unverified (required: %s)", strings.Join(c.CPUFeatures, ", "))
		}
		if missing, ok := host.CPU.HasFeatures(c.CPUFeatures); !ok {
			return false, fmt.Sprintf("CPU missing required features: %s", strings.Join(missing, ", "))
		}
	}
	if (c.Linkage == store.LinkageDriverDependent || c.Linkage == store.LinkagePrebuiltUpstream || c.Linkage == store.LinkageManagedPython) && c.GlibcMin != "" {
		if host.Glibc.Confidence == hwdetect.ConfidenceUnknown {
			return false, fmt.Sprintf("host glibc version unverified (required >= %s)", c.GlibcMin)
		}
		cmp, err := hwdetect.CompareVersion(host.Glibc.Version, c.GlibcMin)
		if err != nil {
			return false, fmt.Sprintf("host glibc %q could not be compared with the required %q: %v", host.Glibc.Version, c.GlibcMin, err)
		}
		if cmp < 0 {
			return false, fmt.Sprintf("host glibc %s is older than the required %s", host.Glibc.Version, c.GlibcMin)
		}
	}
	switch c.Backend {
	case "cpu":
		// CPU features and glibc were checked above.
	case "cuda":
		if host.CUDA.Confidence != hwdetect.ConfidenceVerified {
			return false, "CUDA capability unverified (nvidia-smi missing, failed or timed out)"
		}
		if !host.CUDA.Available || len(host.CUDA.GPUs) == 0 {
			return false, "no verified NVIDIA GPU available"
		}
		if c.CUDA == nil {
			return false, "recipe has no [compatibility.cuda] block"
		}
		cmp, err := hwdetect.CompareVersion(host.CUDA.DriverVersion, c.CUDA.MinDriverVersion)
		if err != nil {
			return false, fmt.Sprintf("NVIDIA driver %q could not be compared with the required %q: %v", host.CUDA.DriverVersion, c.CUDA.MinDriverVersion, err)
		}
		if cmp < 0 {
			return false, fmt.Sprintf("NVIDIA driver %s is older than the required %s", host.CUDA.DriverVersion, c.CUDA.MinDriverVersion)
		}
		if !cudaCoversHost(c.CUDA, host) {
			if len(c.CUDA.PTXTargets) == 0 {
				return false, fmt.Sprintf("no GPU matches sm_targets [%s] and the artifact ships no PTX coverage", strings.Join(c.CUDA.SMTargets, ", "))
			}
			return false, fmt.Sprintf("no GPU matches sm_targets [%s] or the PTX targets [%s]", strings.Join(c.CUDA.SMTargets, ", "), strings.Join(c.CUDA.PTXTargets, ", "))
		}
	case "vulkan":
		if host.Vulkan.Confidence != hwdetect.ConfidenceVerified {
			return false, "Vulkan capability unverified (vulkaninfo missing, failed or timed out)"
		}
		if !host.Vulkan.Available || len(host.Vulkan.Devices) == 0 {
			return false, "no verified Vulkan device available"
		}
		if c.Vulkan == nil {
			return false, "recipe has no [compatibility.vulkan] block"
		}
		if c.Vulkan.LoaderDiscovery == "linked" && !host.Vulkan.LoaderPresent {
			return false, "engine links the Vulkan loader but no Vulkan loader library was found on the host"
		}
	case "sycl":
		if host.SYCL.Confidence != hwdetect.ConfidenceVerified {
			return false, "SYCL capability unverified (sycl-ls missing, failed or timed out)"
		}
		if !host.SYCL.Available || len(host.SYCL.Devices) == 0 {
			return false, "no verified SYCL (Level Zero) GPU available"
		}
		if c.SYCL == nil {
			return false, "recipe has no [compatibility.sycl] block"
		}
		if c.SYCL.LoaderDiscovery == "linked" && !host.SYCL.LoaderPresent {
			return false, "engine links the Level Zero loader but no Level Zero loader library was found on the host"
		}
	case "rocm":
		if host.ROCM.Confidence != hwdetect.ConfidenceVerified {
			return false, "ROCm capability unverified (rocminfo missing, failed or timed out)"
		}
		if !host.ROCM.Available || len(host.ROCM.GPUs) == 0 {
			return false, "no verified ROCm GPU available"
		}
		if c.ROCM == nil {
			return false, "recipe has no [compatibility.rocm] block"
		}
		if !host.ROCM.KernelInterfacePresent {
			return false, "the AMD kfd kernel interface (/dev/kfd) is absent; the ROCm backend cannot run"
		}
	case "metal":
		if host.Metal.Confidence != hwdetect.ConfidenceVerified {
			return false, "Metal capability unverified (system_profiler missing, failed or timed out)"
		}
		if !host.Metal.Available {
			return false, "no verified Apple Metal GPU available"
		}
	default:
		return false, fmt.Sprintf("unknown backend %q", orUnknown(c.Backend))
	}
	if err := host.CheckGPURuntime(entry.Name, c.Backend, c.CUDA, c.SYCL, c.ROCM); err != nil {
		return false, err.Error()
	}
	return true, ""
}

// cudaCoversHost reports whether at least one host GPU is covered by the
// SM targets (exact match) or by PTX forward compatibility (numeric GPU SM
// >= PTX target) — the same coverage semantics as the selection resolver.
func cudaCoversHost(cuda *store.CudaInfo, host hwdetect.Snapshot) bool {
	for _, g := range host.CUDA.GPUs {
		sm, err := strconv.Atoi(g.SM)
		if err != nil || sm <= 0 {
			continue // SM not reported: coverage cannot be confirmed
		}
		for _, target := range cuda.SMTargets {
			if target == g.SM {
				return true
			}
		}
		for _, ptx := range cuda.PTXTargets {
			ptxSM, err := strconv.Atoi(ptx)
			if err != nil || ptxSM <= 0 {
				continue
			}
			if sm >= ptxSM {
				return true
			}
		}
	}
	return false
}

// orUnknown renders an empty probe value for messages.
func orUnknown(s string) string {
	if s == "" {
		return "unknown"
	}
	return s
}

// InstallFromPrebuiltRecipeFS installs one discovered prebuilt recipe
// through the embedded (or any) catalog FS: it materializes ONLY the
// entry's source.toml and <variant>.toml into a private temp directory
// (removed on exit) and delegates to the exact existing verified
// InstallFromPrebuiltRecipe — zero duplicated security/verification
// logic. The recipe identity digest is computed over the exact FS bytes,
// so the install digest is identical to a direct file-path install of the
// same recipe.
func (in *Installer) InstallFromPrebuiltRecipeFS(ctx context.Context, fsys fs.FS, entry RecipeEntry, opts PrebuiltRecipeOptions) (store.EngineInstall, error) {
	if fsys == nil {
		return store.EngineInstall{}, errors.New("installer: install from recipe FS: no filesystem given")
	}
	if entry.Mode != store.ModePrebuilt {
		return store.EngineInstall{}, fmt.Errorf("installer: %s is a mode = %q recipe; install-prebuilt only accepts mode = \"prebuilt\" recipes (use 'llmmgr engine build' for mode = \"build\")", entry.Key(), entry.Mode)
	}
	if !fs.ValidPath(entry.SourcePath) || !fs.ValidPath(entry.VariantPath) {
		return store.EngineInstall{}, fmt.Errorf("installer: install from recipe FS: unsafe recipe path (source %q, variant %q)", entry.SourcePath, entry.VariantPath)
	}
	variantBase := path.Base(entry.VariantPath)
	if !strings.HasSuffix(variantBase, ".toml") {
		return store.EngineInstall{}, fmt.Errorf("installer: install from recipe FS: variant path %q is not a .toml file", entry.VariantPath)
	}
	sourceData, err := fs.ReadFile(fsys, entry.SourcePath)
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: install from recipe FS: read %s: %w", entry.SourcePath, err)
	}
	variantData, err := fs.ReadFile(fsys, entry.VariantPath)
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: install from recipe FS: read %s: %w", entry.VariantPath, err)
	}

	// Private materialization of exactly the two recipe files (the
	// verified install path reads them from disk and re-validates every
	// rule strictly).
	tmpDir, err := os.MkdirTemp("", "llmmgr-recipe-fs-")
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: install from recipe FS: create temp dir: %w", err)
	}
	defer func() { _ = os.RemoveAll(tmpDir) }()
	sourcePath := filepath.Join(tmpDir, "source.toml")
	if err := os.WriteFile(sourcePath, sourceData, 0o644); err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: install from recipe FS: materialize %s: %w", sourcePath, err)
	}
	variantPath := filepath.Join(tmpDir, variantBase)
	if err := os.WriteFile(variantPath, variantData, 0o644); err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: install from recipe FS: materialize %s: %w", variantPath, err)
	}
	return in.InstallFromPrebuiltRecipe(ctx, variantPath, opts)
}
