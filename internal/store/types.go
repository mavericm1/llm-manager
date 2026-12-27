package store

import (
	"fmt"
	"path/filepath"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
)

// This file defines the exact five typed documents persisted under
// ~/.local/state/llm-manager/ (ARCHITECTURE.md §3,
// docs/contracts/store-layout.md). Every document carries "schema": 1.

// Registry channels (ARCHITECTURE.md §6, registry-schema.md §3).
const (
	ChannelStable       = "stable"
	ChannelExperimental = "experimental"
)

// Mode selects how an engine executable is produced (recipe-schema.md §5.1,
// prebuilt-first policy).
const (
	ModeBuild    = "build"
	ModePrebuilt = "prebuilt"
)

// Model set origins (ARCHITECTURE.md §3: imports get a reserved local
// namespace; a symlink is an explicit exception to managed ownership).
const (
	OriginHub           = "hub"
	OriginImportCopy    = "import-copy"
	OriginImportSymlink = "import-symlink"
)

// Engine install origins. "prebuilt-upstream" is the owner-approved Option
// 1 origin (ARCHITECTURE.md §4/§5 amendment): a verified official upstream
// Linux release binary consumed directly from a prebuilt recipe, never
// re-hosted or recompiled by this project.
const (
	OriginRegistry         = "registry"
	OriginLocalBuild       = "local-build"
	OriginPrebuiltUpstream = "prebuilt-upstream"
)

// Engine linkage classes (ARCHITECTURE.md §5, registry-schema.md §4.2 and
// recipe-schema.md §5.3). "prebuilt-upstream" classifies a verified official
// upstream Linux release binary (mode = "prebuilt" only) and requires
// glibc_min; "external" is an import-side classification that can never be
// relabeled as an official package.
const (
	LinkageFullyStatic      = "fully-static"
	LinkageDriverDependent  = "driver-dependent"
	LinkageManagedPython    = "managed-python"
	LinkagePrebuiltUpstream = "prebuilt-upstream"
	LinkageExternal         = "external"
)

// Compile-time proof that every document implements Document.
var (
	_ Document = (*KnownRecipesDoc)(nil)
	_ Document = (*DownloadableModelsDoc)(nil)
	_ Document = (*ModelInventoryDoc)(nil)
	_ Document = (*EngineListDoc)(nil)
	_ Document = (*EngineInventoryDoc)(nil)
)

// ---------------------------------------------------------------------------
// 1. knownRecipes.json — known engine build recipes, source pins, variant
// metadata and recipe revisions.
// ---------------------------------------------------------------------------

// KnownRecipesDoc is the knownRecipes.json document. Recipes are keyed by
// "<name>/<variant>".
type KnownRecipesDoc struct {
	Schema  int                    `json:"schema"`
	Recipes map[string]KnownRecipe `json:"recipes"`
}

// KnownRecipe is one known engine build recipe (the recipe-schema.md v1
// merged projection relevant to selection and installation).
type KnownRecipe struct {
	Name            string               `json:"name"`
	Variant         string               `json:"variant"`
	Mode            string               `json:"mode"`
	Revision        int                  `json:"revision"`
	UpstreamVersion string               `json:"upstream_version"`
	Commit          string               `json:"commit"`
	RecipeSHA256    string               `json:"recipe_sha256"`
	Compatibility   CompatibilitySummary `json:"compatibility"`
	UpdatedAt       string               `json:"updated_at"`
}

// CompatibilitySummary is the shared compatibility vocabulary, frozen
// identically across recipe schema v1 §8 and registry schema v1 §4.
// glibc_min / cuda / vulkan / sycl / rocm follow the same conditional rules:
// glibc_min appears iff linkage == "driver-dependent" or
// "prebuilt-upstream" (owner-approved Option 1 amendment), cuda iff backend
// == "cuda", vulkan iff backend == "vulkan", sycl iff backend == "sycl",
// rocm iff backend == "rocm".
type CompatibilitySummary struct {
	GPUTargets  []string    `json:"gpu_targets,omitempty"`
	OS          string      `json:"os"`
	Arch        string      `json:"arch"`
	Backend     string      `json:"backend"`
	Linkage     string      `json:"linkage"`
	CPUFeatures []string    `json:"cpu_features"`
	Formats     []string    `json:"formats"`
	GlibcMin    string      `json:"glibc_min,omitempty"`
	CUDA        *CudaInfo   `json:"cuda,omitempty"`
	Vulkan      *VulkanInfo `json:"vulkan,omitempty"`
	SYCL        *SYCLInfo   `json:"sycl,omitempty"`
	ROCM        *ROCmInfo   `json:"rocm,omitempty"`
}

// CudaInfo carries the CUDA requirement block (registry-schema.md §4.2).
type CudaInfo struct {
	ToolkitVersion   string   `json:"toolkit_version"`
	MinDriverVersion string   `json:"min_driver_version"`
	SMTargets        []string `json:"sm_targets"`
	PTXTargets       []string `json:"ptx_targets"`
}

// VulkanInfo carries the Vulkan requirement block (registry-schema.md §4.2).
type VulkanInfo struct {
	MinAPIVersion   string `json:"min_api_version"`
	LoaderDiscovery string `json:"loader_discovery"` // "volk" | "linked"
}

// SYCLInfo carries the Intel SYCL / Level Zero requirement block.
// RuntimeVersion is the oneAPI release the engine was built and linked
// against (the host runtime must provide the ABI generations it links);
// LoaderDiscovery is "linked" when the engine DT_NEEDEDs libze_loader.so.1
// directly (the upstream SYCL builds do).
type SYCLInfo struct {
	RuntimeVersion  string `json:"runtime_version"`
	LoaderDiscovery string `json:"loader_discovery"` // "linked"
}

// ROCmInfo carries the AMD ROCm / HIP requirement block. RuntimeVersion is
// the ROCm release the engine was built against (the HIP runtime ABI is
// forward-compatible within the major line).
type ROCmInfo struct {
	GFXTargets     []string `json:"gfx_targets,omitempty"`
	RuntimeVersion string   `json:"runtime_version"`
}

// NewKnownRecipesDoc returns the clean initialized schema-1 default.
func NewKnownRecipesDoc() KnownRecipesDoc {
	return KnownRecipesDoc{Schema: SchemaVersion, Recipes: map[string]KnownRecipe{}}
}

// StoreID implements Document.
func (*KnownRecipesDoc) StoreID() StoreID { return StoreKnownRecipes }

// Validate checks document invariants.
func (d *KnownRecipesDoc) Validate() error {
	if d.Schema != SchemaVersion {
		return fmt.Errorf("%w: knownRecipes schema is %d, want %d", ErrUnsupportedSchema, d.Schema, SchemaVersion)
	}
	for key, r := range d.Recipes {
		want := r.Name + "/" + r.Variant
		if key != want {
			return fmt.Errorf("knownRecipes: recipe key %q does not match name/variant %q", key, want)
		}
		if r.Name == "" || r.Variant == "" {
			return fmt.Errorf("knownRecipes: recipe %q has empty name or variant", key)
		}
		if r.Mode != ModeBuild && r.Mode != ModePrebuilt {
			return fmt.Errorf("knownRecipes: recipe %q has mode %q, want \"build\" or \"prebuilt\"", key, r.Mode)
		}
		if r.Revision < 1 {
			return fmt.Errorf("knownRecipes: recipe %q has revision %d, want >= 1", key, r.Revision)
		}
		if r.Compatibility.Linkage == LinkageManagedPython && r.Mode != ModePrebuilt {
			return fmt.Errorf("knownRecipes: recipe %q requires prebuilt mode", key)
		}
		if err := r.Compatibility.validateStored(r.Name); err != nil {
			return fmt.Errorf("knownRecipes: recipe %q: %w", key, err)
		}
	}
	return nil
}

// validateStored also decodes the two retired experimental pack records.
// This exception is confined to persisted metadata, never recipe admission.
func (c *CompatibilitySummary) validateStored(name string) error {
	legacy := c.Linkage == LinkageManagedPython && len(c.Formats) == 1 && c.Formats[0] == name &&
		((name == "basalt" && c.Backend == "cuda") ||
			(name == "strata" && (c.Backend == "cuda" || c.Backend == "hip" || c.Backend == "sycl" || c.Backend == "metal")))
	return c.validate(legacy)
}

// Validate checks the compatibility summary of a new recipe.
func (c *CompatibilitySummary) Validate() error {
	return c.validate(false)
}

func (c *CompatibilitySummary) validate(legacyPack bool) error {
	if c.OS != "linux" && c.OS != "darwin" {
		return fmt.Errorf("os %q must be \"linux\" or \"darwin\"", c.OS)
	}
	if c.Arch != "x86_64" && c.Arch != "aarch64" {
		return fmt.Errorf("arch %q must be \"x86_64\" or \"aarch64\"", c.Arch)
	}
	switch c.Backend {
	case "cpu", "cuda", "vulkan", "metal", "rocm":
	case "hip", "sycl":
		if c.Backend == "sycl" && (c.Linkage != LinkageManagedPython || c.SYCL != nil) {
			break
		}
		if c.Linkage != LinkageManagedPython || len(c.GPUTargets) == 0 {
			return fmt.Errorf("%s requires a managed Python recipe with gpu_targets", c.Backend)
		}
		for _, target := range c.GPUTargets {
			if (c.Backend == "sycl" && target != "intel-arc") || (c.Backend == "hip" && (!strings.HasPrefix(target, "gfx") || len(target) <= 3 || strings.Trim(target[3:], "0123456789abcdef") != "")) {
				return fmt.Errorf("invalid %s gpu_target %q", c.Backend, target)
			}
		}
	default:
		return fmt.Errorf("backend %q must be \"cpu\", \"cuda\", \"vulkan\", \"metal\", \"hip\", \"rocm\" or \"sycl\"", c.Backend)
	}
	nativeSYCL := c.Backend == "sycl" && (c.Linkage != LinkageManagedPython || c.SYCL != nil)
	if nativeSYCL || c.Backend == "rocm" {
		if c.OS != "linux" || c.Arch != "x86_64" || (c.Linkage != LinkageManagedPython && c.Linkage != LinkagePrebuiltUpstream && (c.Backend != "rocm" || c.Linkage != LinkageDriverDependent)) {
			return fmt.Errorf("native %s requires Linux x86_64 and supported GPU linkage", c.Backend)
		}
	}
	if len(c.GPUTargets) > 0 && (nativeSYCL || c.Linkage != LinkageManagedPython || (c.Backend != "hip" && c.Backend != "sycl")) {
		return fmt.Errorf("gpu_targets requires hip or sycl")
	}
	if c.Linkage == LinkageManagedPython {
		linux := c.OS == "linux" && (c.Arch == "x86_64" || (c.Arch == "aarch64" && (c.Backend == "cpu" || c.Backend == "cuda")))
		mac := c.OS == "darwin" && c.Arch == "aarch64" && (c.Backend == "metal" || c.Backend == "cpu")
		if !linux && !mac {
			return fmt.Errorf("unsupported managed Python platform")
		}
		for _, format := range c.Formats {
			if !legacyPack && format != "gguf" && format != "safetensors" {
				return fmt.Errorf("managed Python requires direct GGUF or safetensors support, got %q", format)
			}
		}
	}
	if c.Backend == "metal" && c.OS != "darwin" {
		return fmt.Errorf("backend \"metal\" requires os \"darwin\", got %q", c.OS)
	}
	switch c.Linkage {
	case LinkageFullyStatic, LinkageDriverDependent, LinkagePrebuiltUpstream, LinkageManagedPython:
	default:
		return fmt.Errorf("linkage %q must be \"managed-python\", \"fully-static\", \"driver-dependent\" or \"prebuilt-upstream\"", c.Linkage)
	}
	if c.OS == "darwin" {
		if c.GlibcMin != "" {
			return fmt.Errorf("glibc_min must be absent for os \"darwin\"")
		}
	} else {
		if c.Linkage == LinkageFullyStatic && c.GlibcMin != "" {
			return fmt.Errorf("glibc_min must be absent for linkage \"fully-static\"")
		}
		if (c.Linkage == LinkageDriverDependent || c.Linkage == LinkagePrebuiltUpstream || c.Linkage == LinkageManagedPython) && c.GlibcMin == "" {
			return fmt.Errorf("glibc_min is required for linkage %q", c.Linkage)
		}
	}
	if c.Backend == "cuda" && c.CUDA == nil {
		return fmt.Errorf("cuda block is required for backend \"cuda\"")
	}
	if c.Backend != "cuda" && c.CUDA != nil {
		return fmt.Errorf("cuda block must be absent for backend %q", c.Backend)
	}
	if c.Backend == "vulkan" && c.Vulkan == nil {
		return fmt.Errorf("vulkan block is required for backend \"vulkan\"")
	}
	if c.Backend != "vulkan" && c.Vulkan != nil {
		return fmt.Errorf("vulkan block must be absent for backend %q", c.Backend)
	}
	if nativeSYCL && c.SYCL == nil {
		return fmt.Errorf("sycl block is required for backend \"sycl\"")
	}
	if !nativeSYCL && c.SYCL != nil {
		return fmt.Errorf("sycl block must be absent for backend %q", c.Backend)
	}
	if c.Backend == "rocm" && c.ROCM == nil {
		return fmt.Errorf("rocm block is required for backend \"rocm\"")
	}
	if c.Backend != "rocm" && c.ROCM != nil {
		return fmt.Errorf("rocm block must be absent for backend %q", c.Backend)
	}
	if len(c.Formats) == 0 {
		return fmt.Errorf("formats must be non-empty")
	}
	if c.CUDA != nil && len(c.CUDA.SMTargets) == 0 {
		return fmt.Errorf("cuda.sm_targets must be non-empty")
	}
	if c.Vulkan != nil && c.Vulkan.LoaderDiscovery != "volk" && c.Vulkan.LoaderDiscovery != "linked" {
		return fmt.Errorf("vulkan.loader_discovery %q must be \"volk\" or \"linked\"", c.Vulkan.LoaderDiscovery)
	}
	if c.SYCL != nil && c.SYCL.RuntimeVersion == "" {
		return fmt.Errorf("sycl.runtime_version must be non-empty")
	}
	if c.SYCL != nil && c.SYCL.LoaderDiscovery != "linked" {
		return fmt.Errorf("sycl.loader_discovery %q must be \"linked\"", c.SYCL.LoaderDiscovery)
	}
	if c.ROCM != nil {
		if err := c.ROCM.ValidateTargets(); err != nil {
			return err
		}
	}
	if c.ROCM != nil && c.ROCM.RuntimeVersion == "" {
		return fmt.Errorf("rocm.runtime_version must be non-empty")
	}
	return nil
}

// ---------------------------------------------------------------------------
// 2. downloadableModels.json — known/configured downloadable-model catalog:
// canonical refs, quants and router-allowed model definitions.
// ---------------------------------------------------------------------------

// Catalog reference prefixes accepted in a DownloadableModel.HFRef
// (docs/contracts/store-layout.md §3.2). The "local:" and "sha256:" forms
// are an additive schema-v1 relaxation so locally imported model sets can
// be registered in the router catalog without any Hugging Face reference;
// every document that was valid under the "hf:"-only rule stays valid.
const (
	// RefPrefixHub is the canonical Hub reference form
	// "hf:<org>/<repo>[:<quant>][@<rev>]".
	RefPrefixHub = "hf:"
	// RefPrefixLocal marks a locally imported model set:
	// "local:<repo>[:<quant>][@<rev>]", matching the reserved local
	// namespace and the "local:<repo>@<rev>" source recorded for imports.
	RefPrefixLocal = "local:"
	// RefPrefixSetDigest marks an exact set-digest reference
	// "sha256:<64-hex>" (the lowercase hex set digest from
	// modelInventory.json).
	RefPrefixSetDigest = "sha256:"
)

// DownloadableModelsDoc is the downloadableModels.json document. Models are
// keyed by their catalog id.
type DownloadableModelsDoc struct {
	Schema int                          `json:"schema"`
	Models map[string]DownloadableModel `json:"models"`
}

// DownloadableModel is one configured downloadable / router-allowed catalog
// entry (ARCHITECTURE.md §3, §9: the router catalog is distinct from CLI
// aliases and persisted here).
type DownloadableModel struct {
	ID             string         `json:"id"`
	HFRef          string         `json:"hf_ref"`
	Quant          string         `json:"quant"`
	Revision       string         `json:"revision"`
	Description    string         `json:"description"`
	EnginePolicy   string         `json:"engine_policy"`
	RuntimeOptions map[string]any `json:"runtime_options"`
	Capabilities   []string       `json:"capabilities"`
	RouterExposed  bool           `json:"router_exposed"`
	UpdatedAt      string         `json:"updated_at"`
}

// NewDownloadableModelsDoc returns the clean initialized schema-1 default.
func NewDownloadableModelsDoc() DownloadableModelsDoc {
	return DownloadableModelsDoc{Schema: SchemaVersion, Models: map[string]DownloadableModel{}}
}

// StoreID implements Document.
func (*DownloadableModelsDoc) StoreID() StoreID { return StoreDownloadableModels }

// Validate checks document invariants.
func (d *DownloadableModelsDoc) Validate() error {
	if d.Schema != SchemaVersion {
		return fmt.Errorf("%w: downloadableModels schema is %d, want %d", ErrUnsupportedSchema, d.Schema, SchemaVersion)
	}
	for key, m := range d.Models {
		if key != m.ID {
			return fmt.Errorf("downloadableModels: model key %q does not match id %q", key, m.ID)
		}
		if err := validateCatalogRef(m.HFRef); err != nil {
			return fmt.Errorf("downloadableModels: model %q: %w", key, err)
		}
		if m.Quant != "" && strings.ToLower(m.Quant) != m.Quant {
			return fmt.Errorf("downloadableModels: model %q: quant %q must be lowercase", key, m.Quant)
		}
	}
	return nil
}

// validateCatalogRef checks one catalog hf_ref against the three valid
// reference forms (docs/contracts/store-layout.md §3.2):
//
//   - "hf:<org>/<repo>[:<quant>][@<rev>]" — the canonical Hub reference
//     (the pre-existing rule, preserved unchanged),
//   - "local:<repo>[:<quant>][@<rev>]" — a locally imported model set
//     (reserved local namespace; the repo is a single safe path segment),
//   - "sha256:<64-hex>" — an exact set-digest reference.
//
// Empty refs, bare unprefixed strings, malformed "sha256:" digests and
// refs with empty components, whitespace or traversal are rejected.
func validateCatalogRef(ref string) error {
	switch {
	case strings.HasPrefix(ref, RefPrefixHub):
		return nil // canonical Hub ref: existing behavior, unchanged
	case strings.HasPrefix(ref, RefPrefixLocal):
		return validateLocalCatalogRef(ref)
	case strings.HasPrefix(ref, RefPrefixSetDigest):
		digest := strings.TrimPrefix(ref, RefPrefixSetDigest)
		if !isLowerHexN(digest, 64) {
			return fmt.Errorf("hf_ref %q: \"sha256:\" must be followed by a 64-character lowercase hex set digest", ref)
		}
		return nil
	default:
		return fmt.Errorf("hf_ref %q must start with \"hf:\", \"local:\" or \"sha256:\"", ref)
	}
}

// validateLocalCatalogRef validates the "local:<repo>[:<quant>][@<rev>]"
// form: at most one ":" and one "@" (the ":" precedes the "@"), a
// non-empty single-segment repo free of separators, traversal, whitespace
// and control characters, and non-empty quant / revision components.
func validateLocalCatalogRef(ref string) error {
	rest := strings.TrimPrefix(ref, RefPrefixLocal)
	if i := strings.Index(rest, "@"); i >= 0 {
		rev := rest[i+1:]
		if !validLocalRev(rev) {
			return fmt.Errorf("hf_ref %q: local ref has an empty or malformed revision after \"@\"", ref)
		}
		rest = rest[:i]
	}
	if i := strings.Index(rest, ":"); i >= 0 {
		quant := rest[i+1:]
		if quant == "" || strings.ContainsAny(quant, ":@/\\") || hasSpaceOrControl(quant) {
			return fmt.Errorf("hf_ref %q: local ref has an empty or malformed quant after \":\"", ref)
		}
		rest = rest[:i]
	}
	if err := config.ValidateSegment(rest); err != nil {
		return fmt.Errorf("hf_ref %q: local ref repo %w", ref, err)
	}
	return nil
}

// validLocalRev checks a "local:" ref revision: non-empty, free of
// ":", "@", "\", whitespace and control characters, with no empty, "." or
// ".." path segments (git-style refs with internal slashes are allowed).
func validLocalRev(rev string) bool {
	if rev == "" || strings.ContainsAny(rev, ":@\\") || hasSpaceOrControl(rev) {
		return false
	}
	for _, seg := range strings.Split(rev, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return false
		}
	}
	return true
}

// hasSpaceOrControl reports whether s contains whitespace or control
// characters (runes <= 0x20 or 0x7f).
func hasSpaceOrControl(s string) bool {
	return strings.ContainsFunc(s, func(r rune) bool { return r <= ' ' || r == 0x7f })
}

// isLowerHexN reports whether s is exactly n lowercase hex characters.
func isLowerHexN(s string, n int) bool {
	if len(s) != n {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// ---------------------------------------------------------------------------
// 3. modelInventory.json — locally downloaded/imported model file sets.
// ---------------------------------------------------------------------------

// ModelInventoryDoc is the modelInventory.json document. Sets are keyed by
// their deterministic set digest.
type ModelInventoryDoc struct {
	Schema int                 `json:"schema"`
	Sets   map[string]ModelSet `json:"sets"`
}

// ModelSet is one immutable model file set (ARCHITECTURE.md §3: a model is
// an immutable file set; hash a canonical encoding of the member records
// for the set digest).
type ModelSet struct {
	SetDigest      string       `json:"set_digest"`
	Source         string       `json:"source"`
	Org            string       `json:"org"`
	Repo           string       `json:"repo"`
	Revision       string       `json:"revision"`
	Quant          string       `json:"quant"`
	Format         string       `json:"format"`
	Origin         string       `json:"origin"`
	BaseDir        string       `json:"base_dir"`
	Members        []FileMember `json:"members"`
	Metadata       GGUFMetadata `json:"metadata"`
	Aliases        []string     `json:"aliases"`
	VerifiedOrigin string       `json:"verified_origin"`
	CreatedAt      string       `json:"created_at"`
	LastUsedAt     string       `json:"last_used_at"`
}

// FileMember is one member record of a model set.
type FileMember struct {
	Role          string `json:"role"`
	RelativePath  string `json:"relative_path"`
	Size          int64  `json:"size"`
	SHA256        string `json:"sha256"`
	SymlinkTarget string `json:"symlink_target,omitempty"`
}

// GGUFMetadata is the parsed GGUF header metadata (bounded reads, 1E).
type GGUFMetadata struct {
	Architecture  string `json:"architecture"`
	ContextLength int64  `json:"context_length"`
	QuantType     string `json:"quant_type"`
	LayerCount    int    `json:"layer_count"`
	KVHeads       int    `json:"kv_heads"`
	HeadDim       int    `json:"head_dim"`
	FileType      string `json:"file_type"`
}

// NewModelInventoryDoc returns the clean initialized schema-1 default.
func NewModelInventoryDoc() ModelInventoryDoc {
	return ModelInventoryDoc{Schema: SchemaVersion, Sets: map[string]ModelSet{}}
}

// StoreID implements Document.
func (*ModelInventoryDoc) StoreID() StoreID { return StoreModelInventory }

// Validate checks document invariants.
func (d *ModelInventoryDoc) Validate() error {
	if d.Schema != SchemaVersion {
		return fmt.Errorf("%w: modelInventory schema is %d, want %d", ErrUnsupportedSchema, d.Schema, SchemaVersion)
	}
	for key, set := range d.Sets {
		if key != set.SetDigest {
			return fmt.Errorf("modelInventory: set key %q does not match set_digest %q", key, set.SetDigest)
		}
		switch set.Origin {
		case OriginHub, OriginImportCopy, OriginImportSymlink:
		default:
			return fmt.Errorf("modelInventory: set %q has origin %q, want hub|import-copy|import-symlink", key, set.Origin)
		}
		if len(set.Members) == 0 {
			return fmt.Errorf("modelInventory: set %q has no members", key)
		}
		recomputed, err := ComputeSetDigest(set.Members)
		if err != nil {
			return fmt.Errorf("modelInventory: set %q: %w", key, err)
		}
		if recomputed != set.SetDigest {
			return fmt.Errorf("modelInventory: set %q: set_digest does not match canonical member encoding (%s)", key, recomputed)
		}
	}
	return nil
}

// SharedMemberRefCounts counts how many sets reference each member
// relative path, so removal of one quant can never delete a shared file
// (such as an mmproj projector) still referenced by another set
// (ARCHITECTURE.md §3).
func (d *ModelInventoryDoc) SharedMemberRefCounts() map[string]int {
	counts := make(map[string]int)
	for _, set := range d.Sets {
		seen := make(map[string]bool, len(set.Members))
		for _, m := range set.Members {
			if seen[m.RelativePath] {
				continue // one set counts a path once
			}
			seen[m.RelativePath] = true
			counts[m.RelativePath]++
		}
	}
	return counts
}

// ---------------------------------------------------------------------------
// 4. engineList.json — verified registry engines, channel history and
// revocations. Aligned 100% with the frozen registry contract (0B).
// ---------------------------------------------------------------------------

// EngineListDoc is the engineList.json document: persisted channel history
// (registry-schema.md §9: last_snapshot, last_sha256, known_revoked_sha256
// embedded verbatim so 1G/1H can persist next_state atomically) plus the
// currently listed artifacts per channel.
type EngineListDoc struct {
	Schema   int                     `json:"schema"`
	Channels map[string]ChannelState `json:"channels"`
}

// ChannelState is the persisted state of one registry channel. The first
// three history fields are frozen by registry-schema.md §9.
type ChannelState struct {
	// Frozen channel-history fields (registry-schema.md §9).
	LastSnapshot       int      `json:"last_snapshot"`
	LastSHA256         string   `json:"last_sha256"`
	KnownRevokedSHA256 []string `json:"known_revoked_sha256"`
	// Snapshot metadata for the currently listed artifacts.
	PublishedAt        string `json:"published_at"`
	Expires            string `json:"expires"`
	SnapshotVerifiedAt string `json:"snapshot_verified_at"`
	// Includes revoked companion listings for older installed packages.
	// Only the filtered candidate view authorizes installation.
	Artifacts []RegistryArtifact `json:"artifacts"`
}

// RegistryArtifact is one signed registry artifact, field-for-field aligned
// with registry/schema/v1/schema.json (frozen 0B contract).
type RegistryArtifact struct {
	// Identity (registry-schema.md §4.1).
	Name            string `json:"name"`
	Variant         string `json:"variant"`
	UpstreamVersion string `json:"upstream_version"`
	Commit          string `json:"commit"`
	RecipeRevision  int    `json:"recipe_revision"`
	Mode            string `json:"mode"`
	Adapter         string `json:"adapter"`
	AdapterVersion  int    `json:"adapter_version"`
	Executable      string `json:"executable"`
	// Compatibility (frozen-identical to recipe schema v1 §8).
	OS          string   `json:"os"`
	Arch        string   `json:"arch"`
	Backend     string   `json:"backend"`
	Linkage     string   `json:"linkage"`
	CPUFeatures []string `json:"cpu_features"`
	Formats     []string `json:"formats"`
	// Capability metadata (§4.3). nil SupportedArchitectures marshals as
	// null = compatibility UNKNOWN; [] marshals as [] = tested, none.
	SupportedArchitectures []string    `json:"supported_architectures"`
	Features               []string    `json:"features"`
	GlibcMin               string      `json:"glibc_min,omitempty"`
	CUDA                   *CudaInfo   `json:"cuda,omitempty"`
	Vulkan                 *VulkanInfo `json:"vulkan,omitempty"`
	SYCL                   *SYCLInfo   `json:"sycl,omitempty"`
	ROCM                   *ROCmInfo   `json:"rocm,omitempty"`
	// Transport & verification (§4.4).
	ArchiveFormat    string   `json:"archive_format"`
	ExecutablePath   string   `json:"executable_path"`
	SHA256           string   `json:"sha256"`
	Size             int64    `json:"size"`
	ExecutableSHA256 string   `json:"executable_sha256"`
	URLs             []string `json:"urls"`
	// Companions are the optional split upstream runtime archives of a
	// prebuilt artifact (owner-approved Option 1 amendment,
	// registry-schema.md §4.4): prebuilt-only, extracted into the SAME
	// immutable install directory as the main asset. Absent (or empty) for
	// every build-mode artifact.
	Companions []CompanionArchive `json:"companions,omitempty"`
	Provenance ArtifactProvenance `json:"provenance"`
}

// CompanionArchive is one split upstream runtime archive of a prebuilt
// registry artifact (registry-schema.md §4.4, owner-approved Option 1
// amendment): e.g. llama.cpp's cudart-*.tar.gz bundles. Each companion
// pins its own mirror URLs, SHA-256, byte size and archive format; a
// companion is always a real archive, never a raw executable.
type CompanionArchive struct {
	URLs          []string `json:"urls"`
	SHA256        string   `json:"sha256"`
	Size          int64    `json:"size"`
	ArchiveFormat string   `json:"archive_format"`
}

// ArtifactProvenance mirrors registry-schema.md §5. SBOMSHA256 is required
// for mode == "build" and OPTIONAL for mode == "prebuilt" (owner-approved
// Option 1 amendment): omitted or empty when the artifact is not re-hosted
// by this project — the verified upstream binary is consumed directly.
type ArtifactProvenance struct {
	RecipeSHA256    string `json:"recipe_sha256"`
	FlakeLockSHA256 string `json:"flake_lock_sha256,omitempty"`
	SBOMSHA256      string `json:"sbom_sha256,omitempty"`
	AttestationURL  string `json:"attestation_url,omitempty"`
}

// NewEngineListDoc returns the clean initialized schema-1 default.
func NewEngineListDoc() EngineListDoc {
	return EngineListDoc{Schema: SchemaVersion, Channels: map[string]ChannelState{}}
}

// StoreID implements Document.
func (*EngineListDoc) StoreID() StoreID { return StoreEngineList }

// Validate checks document invariants.
func (d *EngineListDoc) Validate() error {
	if d.Schema != SchemaVersion {
		return fmt.Errorf("%w: engineList schema is %d, want %d", ErrUnsupportedSchema, d.Schema, SchemaVersion)
	}
	for name, ch := range d.Channels {
		if name != ChannelStable && name != ChannelExperimental {
			return fmt.Errorf("engineList: unknown channel %q", name)
		}
		if ch.LastSnapshot < 0 {
			return fmt.Errorf("engineList: channel %q: last_snapshot %d must be >= 0", name, ch.LastSnapshot)
		}
		for _, a := range ch.Artifacts {
			if a.Name == "" || a.Variant == "" {
				return fmt.Errorf("engineList: channel %q: artifact with empty name or variant", name)
			}
			if a.Mode != ModeBuild && a.Mode != ModePrebuilt {
				return fmt.Errorf("engineList: channel %q: artifact %s/%s has mode %q", name, a.Name, a.Variant, a.Mode)
			}
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// 5. engineInventory.json — locally installed/built engine packages,
// pointers, pins and process leases.
// ---------------------------------------------------------------------------

// EngineInventoryDoc is the engineInventory.json document. Installs are
// keyed by the archive sha256 (or local digest).
type EngineInventoryDoc struct {
	Schema   int                      `json:"schema"`
	Installs map[string]EngineInstall `json:"installs"`
	Pointers map[string]EnginePointer `json:"pointers"`
	Leases   []ProcessLease           `json:"leases"`
}

// EngineInstall is one immutable installed engine package.
type EngineInstall struct {
	// Managed Python recipes retain their host requirements for offline resolution.
	Compatibility       *CompatibilitySummary `json:"compatibility,omitempty"`
	PythonInputSHA256   []string              `json:"python_input_sha256,omitempty"`
	PythonRuntimeSHA256 string                `json:"python_runtime_sha256,omitempty"`

	Digest           string `json:"digest"`
	ExecutableSHA256 string `json:"executable_sha256"`
	Name             string `json:"name"`
	Variant          string `json:"variant"`
	Version          string `json:"version"`
	UpstreamVersion  string `json:"upstream_version"`
	Commit           string `json:"commit"`
	RecipeRevision   int    `json:"recipe_revision"`
	Adapter          string `json:"adapter"`
	AdapterVersion   int    `json:"adapter_version"`
	Executable       string `json:"executable"`
	// ExecutablePath is the executable's path RELATIVE to InstallDir, in
	// canonical slash form (e.g. "llama-b13449-bin-ubuntu-cuda-x64/bin/
	// llama-server" for upstream release archives that nest the binary in a
	// subdirectory). It is absent for the historical flat layout (the
	// executable sits directly in the install root under Executable) and
	// for local builds; use RelativeExecutablePath to resolve it.
	ExecutablePath string `json:"executable_path,omitempty"`
	InstallDir     string `json:"install_dir"`
	Origin         string `json:"origin"` // "registry" | "local-build" | "prebuilt-upstream"
	Linkage        string `json:"linkage"`
	Backend        string `json:"backend"`
	InstalledAt    string `json:"installed_at"`
}

// RelativeExecutablePath returns the executable's path relative to the
// install directory in OS-native form. Records without an explicit
// ExecutablePath keep the historical flat layout: the executable sits
// directly in the install root under its name. The result is always a
// safe relative path — absolute paths, ".." traversal, empty components,
// NUL bytes and backslashes are rejected — so callers can join it with
// InstallDir and verify containment (config.EnsureWithinRoot) without
// trusting the stored record.
func (in EngineInstall) RelativeExecutablePath() (string, error) {
	rel := in.ExecutablePath
	if rel == "" {
		// Historical records and local builds: flat layout.
		rel = in.Executable
	}
	if rel == "" {
		return "", fmt.Errorf("engineInventory: install %q has neither executable nor executable_path", in.Digest)
	}
	if strings.Contains(rel, "\x00") {
		return "", fmt.Errorf("engineInventory: install %q executable_path %q contains a NUL byte", in.Digest, rel)
	}
	if strings.Contains(rel, `\`) {
		return "", fmt.Errorf("engineInventory: install %q executable_path %q contains a backslash", in.Digest, rel)
	}
	if strings.HasPrefix(rel, "/") || filepath.IsAbs(rel) {
		return "", fmt.Errorf("engineInventory: install %q executable_path %q must be relative", in.Digest, rel)
	}
	for _, seg := range strings.Split(filepath.ToSlash(rel), "/") {
		if seg == "" || seg == "." || seg == ".." {
			return "", fmt.Errorf("engineInventory: install %q executable_path %q contains an unsafe path segment", in.Digest, rel)
		}
	}
	return filepath.FromSlash(rel), nil
}

// EnginePointer tracks the active / last-known-good / pinned digest for one
// "<name>/<variant>" family (ARCHITECTURE.md §6: updates, rollback, pins).
type EnginePointer struct {
	ActiveDigest        string `json:"active_digest"`
	LastKnownGoodDigest string `json:"last_known_good_digest"`
	PinnedDigest        string `json:"pinned_digest"`
}

// ProcessLease is one running engine process lease: PID plus process start
// identity, so a recycled PID can never impersonate a live engine
// (ARCHITECTURE.md §3: "Validate PID plus process start identity when
// reconciling stale leases").
type ProcessLease struct {
	LeaseID        string `json:"lease_id"`
	WorkloadID     string `json:"workload_id"`
	ModelSetDigest string `json:"model_set_digest"`
	EngineDigest   string `json:"engine_digest"`
	PID            int    `json:"pid"`
	ProcStartTime  uint64 `json:"proc_start_time"`
	Endpoint       string `json:"endpoint"`
	State          string `json:"state"`
	CreatedAt      string `json:"created_at"`
}

// NewEngineInventoryDoc returns the clean initialized schema-1 default.
func NewEngineInventoryDoc() EngineInventoryDoc {
	return EngineInventoryDoc{
		Schema:   SchemaVersion,
		Installs: map[string]EngineInstall{},
		Pointers: map[string]EnginePointer{},
		Leases:   []ProcessLease{},
	}
}

// StoreID implements Document.
func (*EngineInventoryDoc) StoreID() StoreID { return StoreEngineInventory }

// Validate checks document invariants.
func (d *EngineInventoryDoc) Validate() error {
	if d.Schema != SchemaVersion {
		return fmt.Errorf("%w: engineInventory schema is %d, want %d", ErrUnsupportedSchema, d.Schema, SchemaVersion)
	}
	for key, in := range d.Installs {
		if key != in.Digest {
			return fmt.Errorf("engineInventory: install key %q does not match digest %q", key, in.Digest)
		}
		if in.Linkage == LinkageManagedPython {
			c := in.Compatibility
			if c == nil || c.Linkage != in.Linkage || c.Backend != in.Backend || in.Adapter != in.Name || len(in.PythonRuntimeSHA256) != 64 || (in.Origin != OriginPrebuiltUpstream && (in.Origin != OriginRegistry || in.Name != "vllm")) {
				return fmt.Errorf("engineInventory: invalid managed Python install %q", key)
			}
			if err := c.validateStored(in.Name); err != nil {
				return fmt.Errorf("engineInventory: invalid requirements for %q: %w", key, err)
			}
		}
		if in.Origin != OriginRegistry && in.Origin != OriginLocalBuild && in.Origin != OriginPrebuiltUpstream {
			return fmt.Errorf("engineInventory: install %q has origin %q, want registry|local-build|prebuilt-upstream", key, in.Origin)
		}
	}
	for key := range d.Pointers {
		if !strings.Contains(key, "/") {
			return fmt.Errorf("engineInventory: pointer key %q must be \"<name>/<variant>\"", key)
		}
	}
	for _, lease := range d.Leases {
		if lease.LeaseID == "" {
			return fmt.Errorf("engineInventory: lease with empty lease_id")
		}
		if lease.PID <= 0 {
			return fmt.Errorf("engineInventory: lease %q has invalid pid %d", lease.LeaseID, lease.PID)
		}
	}
	return nil
}

// ValidateTargets checks optional, exact AMD code object processor names.
func (r ROCmInfo) ValidateTargets() error {
	if r.GFXTargets != nil && len(r.GFXTargets) == 0 {
		return fmt.Errorf("rocm.gfx_targets must contain at least one entry when specified")
	}
	seen := make(map[string]bool)
	for _, target := range r.GFXTargets {
		if !strings.HasPrefix(target, "gfx") || len(target) <= 3 || strings.Trim(target[3:], "0123456789abcdef") != "" || seen[target] {
			return fmt.Errorf("invalid or repeated rocm.gfx_targets entry %q", target)
		}
		seen[target] = true
	}
	return nil
}

// ValidateManagedPython checks the signed transport contract. Direct recipes
// carry their embedded lock separately and never enter this path.
func (a RegistryArtifact) ValidateManagedPython() error {
	if a.Linkage != LinkageManagedPython && a.ArchiveFormat != "python-lock" {
		return nil
	}
	linux := a.OS == "linux" && ((a.Arch == "x86_64" && (a.Backend == "sycl" || a.Backend == "rocm")) ||
		((a.Arch == "x86_64" || a.Arch == "aarch64") && (a.Backend == "cpu" || a.Backend == "cuda")))
	mac := a.OS == "darwin" && a.Arch == "aarch64" && (a.Backend == "cpu" || a.Backend == "metal")
	if (!linux && !mac) || a.Linkage != LinkageManagedPython || a.ArchiveFormat != "python-lock" ||
		a.Mode != ModePrebuilt || a.Name != "vllm" || a.Adapter != "vllm" || a.AdapterVersion != 1 ||
		a.Executable != "uv" || len(a.ExecutableSHA256) != 64 || a.Size < 1 || a.Size > 4<<20 ||
		len(a.Formats) != 1 || a.Formats[0] != "safetensors" || len(a.Companions) != a.ManagedCompanionCount() {
		return fmt.Errorf("invalid signed managed-python artifact for %s/%s", a.Name, a.Variant)
	}
	seen := map[string]bool{a.SHA256: true}
	for _, c := range a.Companions {
		if c.ArchiveFormat != "tar.gz" || seen[c.SHA256] {
			return fmt.Errorf("invalid managed Python companion")
		}
		seen[c.SHA256] = true
	}
	return nil
}

// ManagedCompanionCount includes uv, CPython and the AMD SDK module on ROCm.
func (a RegistryArtifact) ManagedCompanionCount() int {
	if a.Backend == "rocm" {
		return 3
	}
	return 2
}

// Revoked includes bootstrap dependencies even when the primary lock is unchanged.
func (a RegistryArtifact) Revoked(digests map[string]bool) bool {
	if digests[a.SHA256] || digests[a.ExecutableSHA256] {
		return true
	}
	for _, comp := range a.Companions {
		if digests[comp.SHA256] {
			return true
		}
	}
	return false
}

// Revoked checks the installed executable and all pinned bootstrap inputs.
func (in EngineInstall) Revoked(digests map[string]bool) bool {
	if digests[in.Digest] || (in.ExecutableSHA256 != "" && digests[in.ExecutableSHA256]) {
		return true
	}
	for _, d := range in.PythonInputSHA256 {
		if digests[d] {
			return true
		}
	}
	return false
}
