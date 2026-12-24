package aliases

import (
	"errors"
	"fmt"
	"path"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
)

// Member roles (store-layout.md §3.3: members carry role "model" for a
// single or split GGUF and role "mmproj" for the vision projector; a
// safetensors snapshot set (workstream 3A) additionally carries role
// "config" for config.json / generation_config.json / the shard index and
// role "tokenizer" for tokenizer files — the roles reserved by the frozen
// 1B runtime adapter contract, docs/contracts/runtime-adapter.md §2.3).
const (
	// RoleCompanion is transfer-only. It never enters the runtime weight set.
	RoleCompanion = "companion"
	RoleModel     = "model"
	RoleMMProj    = "mmproj"
	RoleConfig    = "config"
	RoleTokenizer = "tokenizer"
)

// FormatGGUF is the GGUF model format planned since v1 (ARCHITECTURE.md §2).
const FormatGGUF = "gguf"

// FormatSafetensors is the safetensors snapshot-set format (workstream 3A,
// ARCHITECTURE.md §3: "Later, a safetensors set includes shard indexes,
// weights, tokenizer and configuration").
const FormatSafetensors = "safetensors"

var (
	// ErrInvalidTreePath marks a repository tree entry path that is unsafe:
	// traversal (".."), leading "/", backslash, NUL, control characters,
	// empty segments, or a duplicate path.
	ErrInvalidTreePath = errors.New("aliases: invalid tree path")
	// ErrNoMatchingQuant marks a repository tree with no GGUF weight set
	// matching the requested quantization. The error carries the sorted list
	// of available candidate quant sets (ARCHITECTURE.md §2: "show candidates
	// and require a more specific selection").
	ErrNoMatchingQuant = errors.New("aliases: no matching quantization")
	// ErrAmbiguousQuant marks more than one candidate GGUF weight set. The
	// error carries all candidate sets; the planner NEVER guesses by file
	// size and never downloads every quant (ARCHITECTURE.md §2).
	ErrAmbiguousQuant = errors.New("aliases: ambiguous quantization")
	// ErrIncompleteShards marks a split GGUF shard set that is not
	// contiguous, has inconsistent totals, a total < 2, or missing or
	// duplicate parts (ARCHITECTURE.md §3: "Require contiguous shard
	// numbers, consistent totals").
	ErrIncompleteShards = errors.New("aliases: incomplete shard set")
	// ErrNoMatchingMMProj marks a vision request where the repository tree
	// contains no vision projector file.
	ErrNoMatchingMMProj = errors.New("aliases: no vision projector (mmproj) available")
	// ErrAmbiguousMMProj marks a vision request where more than one
	// projector exists and the selector did not match exactly one.
	ErrAmbiguousMMProj = errors.New("aliases: ambiguous vision projector (mmproj)")
	// ErrIncompleteSnapshot marks a safetensors snapshot repository that
	// lacks a required snapshot member: the root config.json, at least one
	// tokenizer file, or any weight file (model.safetensors or
	// model.safetensors.index.json).
	ErrIncompleteSnapshot = errors.New("aliases: incomplete safetensors snapshot")
)

// PlanOptions controls format, weight, projector and optional file selection.
type PlanOptions struct {
	Preview        *PullPreview
	Companions     []string
	CompanionsOnly bool
	// GGUFFile is an exact repository path to one weight file or shard.
	GGUFFile string
	// Format selects the planned model format: "" (auto — GGUF whenever
	// .gguf files exist, else safetensors when the pinned repository has
	// config.json plus model.safetensors or model.safetensors.index.json),
	// "gguf" or "safetensors". Any other value is rejected.
	Format string
	// IncludeVision requests an mmproj member for a vision workload. When
	// false, projector files in the tree are ignored.
	IncludeVision bool
	// MMProjSelector disambiguates when the tree contains more than one
	// projector. Prefer an exact repository path, then a unique
	// case-insensitive substring of the basename.
	MMProjSelector string
}

// PlanRequest carries the fully resolved reference context into member
// planning (alias expansion and commit pinning already happened).
type PlanRequest struct {
	// InputSpelling is the user's original input, preserved verbatim.
	InputSpelling string
	// Ref is the expanded canonical reference (quant normalized, rev
	// defaulted).
	Ref Ref
	// ResolvedCommit is the pinned 40-hex commit SHA the tree was listed at.
	ResolvedCommit string
	// BaseURL is the Hub origin used to build pinned /resolve/ URLs.
	BaseURL string
	// Options controls the selection of files from the pinned tree.
	Options PlanOptions
}

// PlannedMember is one member of a planned model file set.
type PlannedMember struct {
	// Role identifies a store member or a transfer-only companion.
	Role string
	// RelativePath is the member path relative to the repository root,
	// preserved exactly as the Hub reports it (directory names included so
	// engines can discover siblings by convention, ARCHITECTURE.md §3).
	RelativePath string
	// ExpectedSize is the expected file size in bytes.
	ExpectedSize int64
	// ExpectedSHA256 is the trusted expected content SHA-256: the LFS OID
	// (64-hex) when the Hub reports LFS metadata, otherwise "" (unknown).
	// A 40-hex Git blob OID is NEVER stored here.
	ExpectedSHA256 string
	// ResolveURL is the pinned download URL
	// "<base>/<org>/<repo>/resolve/<commit>/<escaped-path>".
	ResolveURL string
	// InlineBytes optionally carries already-fetched, digest-verified small
	// support file bytes (such as Git-blob config.json/params/template) so
	// Pull can write them directly without a second HTTP fetch.
	InlineBytes []byte `json:"-"`
}

// MemberPlan is the planned model file set: the resolved set identity, kept
// separately from the user's input spelling (ARCHITECTURE.md §2).
type MemberPlan struct {
	// InputSpelling is the user's original input, verbatim.
	InputSpelling string
	// CanonicalRef is the expanded canonical reference string.
	CanonicalRef string
	// Org and Repo identify the Hub repository.
	Org  string
	Repo string
	// RequestedRev is the revision as requested (defaulted to "main").
	RequestedRev string
	// ResolvedCommit is the pinned 40-hex commit SHA.
	ResolvedCommit string
	// Quant is the selected quantization: the normalized requested quant,
	// or the detected quant of the auto-selected single set, or "" when no
	// quantization is identifiable. A safetensors plan without a requested
	// quant carries "safetensors".
	Quant string
	// Format is "gguf" or "safetensors" (workstream 3A).
	Format string
	// Members is the ordered member list. For a GGUF plan: weight members
	// first (shards in index order), then the optional mmproj member. For a
	// safetensors plan: weight members first (shards in index order), then
	// config.json, generation_config.json, the shard index and the
	// tokenizer files in deterministic order.
	Members []PlannedMember
}

// QuantCandidate identifies one candidate GGUF weight set for error
// reporting (ARCHITECTURE.md §2: show candidates, never guess).
type QuantCandidate struct {
	// Quant is the best-effort detected quantization label of the set
	// ("" when no quant token is identifiable).
	Quant string
	// Paths lists the member relative paths of the set, sorted.
	Paths []string
}

// QuantCandidateList is the structured candidate list carried by
// ErrNoMatchingQuant and ErrAmbiguousQuant errors.
type QuantCandidateList []QuantCandidate

// String renders the candidate list as a sorted, human-readable block.
func (l QuantCandidateList) String() string {
	items := make([]QuantCandidate, len(l))
	copy(items, l)
	sort.Slice(items, func(i, j int) bool {
		if items[i].Quant != items[j].Quant {
			return items[i].Quant < items[j].Quant
		}
		return strings.Join(items[i].Paths, ",") < strings.Join(items[j].Paths, ",")
	})
	parts := make([]string, 0, len(items))
	for _, c := range items {
		label := c.Quant
		if label == "" {
			label = "(no quant token)"
		}
		parts = append(parts, fmt.Sprintf("%s [%s]", label, strings.Join(c.Paths, ", ")))
	}
	return strings.Join(parts, "; ")
}

// shardPattern matches split GGUF shard naming, anchored at the end of the
// file basename: "model-00001-of-00004.gguf" (ARCHITECTURE.md §3),
// case-insensitive per the workstream contract.
var shardPattern = regexp.MustCompile(`(?i)-(\d{5})-of-(\d{5})\.gguf$`)

// quantLikePattern is a conservative heuristic used ONLY to label candidate
// sets in error reporting and in MemberPlan.Quant for auto-selected sets
// (e.g. Q4_K_M, IQ4_XS, F16, BF16, NVFP4, MXFP4_MOE, TQ1_0, F8_E4M3,
// PTQ1_0). Quant matching itself is exact token-boundary equality and does
// not use this pattern.
var quantLikePattern = regexp.MustCompile(`^(?:IQ?[0-9][0-9A-Za-z_]*|BF[0-9]{2,3}|F[0-9]{2,3}|Q[0-9][0-9A-Za-z_]*|NVFP4|MXFP4(?:_MOE)?|TQ[12]_0|F8_E4M3|PTQ1_0)$`)

// Auxiliary GGUF kinds: non-standalone files that are never weight-set
// candidates (classifyAuxiliaryGGUF).
const (
	// auxKindDrafter marks speculative-decoding drafter files (DFlash /
	// MTP draft heads), e.g. dflash-<model>.gguf or files under a
	// dflash/ directory (Muse Glimmer 1.5 DFlash-2 drafters).
	auxKindDrafter = "drafter"
	// auxKindImatrix marks calibration imatrix data files.
	auxKindImatrix = "imatrix"
	// auxKindLoRA marks LoRA adapter GGUF files
	// (e.g. Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf).
	auxKindLoRA = "lora"
)

var (
	// auxMtpPattern matches MTP / speculative-decoding draft heads on a
	// basename (the same convention as the local model scanner,
	// internal/modelstore/scan.go).
	auxMtpPattern = regexp.MustCompile(`(?i)^mtp[-_.]|[-_.]mtp[-_.]`)
	// auxLoRAPattern matches a "lora" token in a GGUF basename stem:
	// "-LoRA", ".lora", "_lora" or a bare "lora" stem (case-insensitive).
	auxLoRAPattern = regexp.MustCompile(`(?i)(?:^|[-_.])lora(?:[-_.]|$)`)
)

// classifyAuxiliaryGGUF classifies a non-projector GGUF repository path as
// a non-standalone auxiliary file, or "" for a standalone weight file:
//
//   - speculative-decoding drafter (auxKindDrafter): any path segment or
//     the basename contains "dflash" (case-insensitive —
//     "dflash-<model>.gguf" or "dflash/<file>.gguf"), or the basename
//     matches the MTP pattern;
//   - calibration imatrix (auxKindImatrix): the basename contains
//     "imatrix" (case-insensitive);
//   - LoRA adapter (auxKindLoRA): the basename stem carries a "lora"
//     token.
func classifyAuxiliaryGGUF(relPath string) string {
	b := path.Base(relPath)
	if auxMtpPattern.MatchString(b) || strings.Contains("/"+strings.ToLower(relPath), "/mtp/") {
		return auxKindDrafter
	}
	// The basename is the last segment: one loop covers every segment and
	// the basename itself.
	for _, seg := range strings.Split(relPath, "/") {
		if strings.Contains(strings.ToLower(seg), "dflash") {
			return auxKindDrafter
		}
	}
	if strings.Contains(strings.ToLower(b), "imatrix") {
		return auxKindImatrix
	}
	if auxLoRAPattern.MatchString(stripGGUFExt(b)) {
		return auxKindLoRA
	}
	return ""
}

// auxKindDescription returns the human-readable description of an auxiliary
// GGUF kind (advisory report notes).
func auxKindDescription(kind string) string {
	switch kind {
	case auxKindDrafter:
		return "speculative-decoding drafter"
	case auxKindImatrix:
		return "calibration imatrix data"
	case auxKindLoRA:
		return "LoRA adapter"
	default:
		return "auxiliary file"
	}
}

// weightSet is one candidate GGUF weight set: a single file or a complete
// split-shard group.
type weightSet struct {
	// members are the set's tree entries, sorted by relative path.
	members []TreeEntry
	// quantTokens is the union of quant tokens found in the members'
	// directory segments and file stems.
	quantTokens []string
	// isShardGroup reports whether the set is a split-shard group.
	isShardGroup bool
}

// BuildMemberPlan plans the model file set from a pinned repository tree.
//
// Algorithm (ARCHITECTURE.md §2–§3):
//
//  1. Validate every entry path (reject traversal "..", leading "/",
//     backslash, NUL, control characters, duplicate paths). Non-"file"
//     entries (directories, symlinks) are skipped; non-.gguf files are
//     ignored.
//  2. Separate vision projectors (basenames containing "mmproj",
//     case-insensitive) from weight .gguf files, excluding auxiliary GGUF
//     files (classifyAuxiliaryGGUF: speculative-decoding drafters, MTP
//     draft heads, calibration imatrix data, LoRA adapters).
//  3. Group split GGUF shards BEFORE quant matching
//     ("-NNNNN-of-MMMMM.gguf" suffixes, case-insensitive) and validate the
//     completeness of every split group that becomes a matched candidate:
//     contiguous indices 1..N, identical totals N >= 2, no missing or
//     duplicate parts.
//  4. Match the requested quantization at exact token boundaries (case
//     insensitive) against file stems or parent directory tokens, so
//     Q4_K never matches Q4_K_M or Q4_K_S. Unique selection: 0 matches →
//     ErrNoMatchingQuant (with the sorted candidate list); >1 matches →
//     ErrAmbiguousQuant (all candidates; never guess by file size); empty
//     quant with exactly one set → select it; empty quant on a multi-quant
//     repo → ErrAmbiguousQuant.
//  5. Select the mmproj member per PlanOptions, then emit the ordered
//     MemberPlan.
func BuildMemberPlan(req PlanRequest, entries []TreeEntry) (MemberPlan, error) {
	if err := validatePlanRequest(req); err != nil {
		return MemberPlan{}, err
	}
	ref := req.Ref
	if ref.Rev == "" {
		ref.Rev = DefaultRev
	}
	base, err := normalizeBaseURL(req.BaseURL)
	if err != nil {
		return MemberPlan{}, err
	}

	// Format selection (workstream 3A): explicit "gguf"/"safetensors" wins;
	// "" auto-selects GGUF whenever .gguf files exist and safetensors when
	// the pinned repository has no .gguf files but carries a snapshot
	// marker (config.json + weights).
	format, ferr := selectPlanFormat(req.Options.Format, entries)
	if ferr != nil {
		return MemberPlan{}, ferr
	}
	if format == FormatSafetensors && (req.Options.GGUFFile != "" || len(req.Options.Companions) > 0 || req.Options.CompanionsOnly) {
		return MemberPlan{}, fmt.Errorf("%w: GGUF file requested for a safetensors snapshot", ErrNoMatchingQuant)
	}
	if format == FormatSafetensors {
		plan, serr := BuildSafetensorsPlan(ref, req.ResolvedCommit, base, entries, nil)
		if serr != nil {
			return MemberPlan{}, serr
		}
		plan.InputSpelling = req.InputSpelling
		return plan, nil
	}

	sets, projectors, err := ggufSets(entries)
	if err != nil {
		return MemberPlan{}, err
	}
	plan := MemberPlan{
		InputSpelling:  req.InputSpelling,
		CanonicalRef:   ref.String(),
		Org:            ref.Org,
		Repo:           ref.Repo,
		RequestedRev:   ref.Rev,
		ResolvedCommit: req.ResolvedCommit,
		Quant:          ref.Quant,
		Format:         FormatGGUF,
	}
	if req.Options.CompanionsOnly {
		if len(req.Options.Companions) == 0 || req.Options.GGUFFile != "" || req.Options.IncludeVision || req.Options.MMProjSelector != "" || ref.Quant != "" {
			return MemberPlan{}, errors.New("companions-only requires a companion and a repository without weight, quant or vision selections")
		}
		return appendCompanions(plan, base, entries, req.Options.Companions)
	}
	if file := req.Options.GGUFFile; file != "" {
		var selected []weightSet
		for _, set := range sets {
			for _, member := range set.members {
				if member.Path == file {
					selected = append(selected, set)
					break
				}
			}
		}
		if len(selected) == 0 {
			return MemberPlan{}, fmt.Errorf("%w: no GGUF weight set contains %q", ErrNoMatchingQuant, file)
		}
		sets = selected
	}

	// 3. Unique selection by quantization.
	selected, err := selectWeightSet(sets, ref.Quant)
	if err != nil {
		return MemberPlan{}, err
	}

	// 4. Shard completeness for the matched split group.
	if selected.isShardGroup {
		if err := validateShardCompleteness(selected); err != nil {
			return MemberPlan{}, err
		}
	}

	// 5. Vision projector selection.
	mmproj, err := selectMMProj(projectors, req.Options)
	if err != nil {
		return MemberPlan{}, err
	}

	// Emit the plan.
	if plan.Quant == "" {
		plan.Quant = detectSetQuantLabel(selected)
	}
	plan.Members = append(plan.Members, plannedMembersForSet(base, ref.Org, ref.Repo, req.ResolvedCommit, RoleModel, selected)...)
	if mmproj != nil {
		plan.Members = append(plan.Members, plannedMemberFor(base, ref.Org, ref.Repo, req.ResolvedCommit, RoleMMProj, *mmproj))
	}
	return appendCompanions(plan, base, entries, req.Options.Companions)
}

func appendCompanions(plan MemberPlan, base string, entries []TreeEntry, selectors []string) (MemberPlan, error) {
	if len(selectors) == 0 {
		return plan, nil
	}
	var companions []TreeEntry
	for _, e := range entries {
		if e.Type == TreeTypeFile && CompanionKind(e.Path) != "" {
			companions = append(companions, e)
		}
	}
	sort.Slice(companions, func(i, j int) bool { return companions[i].Path < companions[j].Path })
	if len(selectors) == 1 && selectors[0] == "all" {
		if len(companions) == 0 {
			return MemberPlan{}, errors.New("no optional companion files available")
		}
		for _, e := range companions {
			plan.Members = append(plan.Members, plannedMemberFor(base, plan.Org, plan.Repo, plan.ResolvedCommit, RoleCompanion, e))
		}
		return plan, nil
	}
	seen := make(map[string]bool, len(selectors))
	for _, selector := range selectors {
		if selector == "all" {
			return MemberPlan{}, errors.New("use --companion all by itself")
		}
		var matches []TreeEntry
		for _, e := range companions {
			if selector == CompanionKind(e.Path) || selector == e.Path {
				matches = append(matches, e)
			}
		}
		if len(matches) != 1 {
			var names []string
			for _, e := range matches {
				names = append(names, e.Path)
			}
			return MemberPlan{}, fmt.Errorf("companion %q matched %d files %v; choose an exact path from llmmgr quants", selector, len(matches), names)
		}
		if seen[matches[0].Path] {
			continue
		}
		seen[matches[0].Path] = true
		plan.Members = append(plan.Members, plannedMemberFor(base, plan.Org, plan.Repo, plan.ResolvedCommit, RoleCompanion, matches[0]))
	}
	return plan, nil
}

// SupportFileKind identifies the small, non-weight files offered with GGUF models.
func SupportFileKind(name string) string {
	switch name {
	case "config.json", "generation_config.json":
		return "config"
	case "template":
		return "template"
	case "params":
		return "params"
	}
	return ""
}

// CompanionKind identifies optional downloads without treating them as weights.
func CompanionKind(name string) string {
	if kind := SupportFileKind(name); kind != "" {
		return kind
	}
	if !strings.HasSuffix(strings.ToLower(name), ".gguf") || isMMProjBasename(path.Base(name)) {
		return ""
	}
	kind := classifyAuxiliaryGGUF(name)
	if kind == auxKindDrafter {
		if strings.Contains(strings.ToLower(name), "dflash") {
			return "dflash"
		}
		return "mtp"
	}
	return kind
}

// GGUFChoices returns complete weight sets using the same path, shard and
// quantization rules as a pull. Each slice is one independently selectable set.
func GGUFChoices(entries []TreeEntry, quant string) ([][]TreeEntry, error) {
	sets, _, err := ggufSets(entries)
	if err != nil {
		return nil, err
	}
	var choices [][]TreeEntry
	for _, set := range sets {
		if quant != "" && !tokenMatches(set.quantTokens, quant) {
			continue
		}
		if set.isShardGroup && validateShardCompleteness(set) != nil {
			continue
		}
		choices = append(choices, set.members)
	}
	return choices, nil
}

func ggufSets(entries []TreeEntry) ([]weightSet, []TreeEntry, error) {
	// 1. Validate paths and classify entries.
	seenPaths := make(map[string]bool, len(entries))
	var weights []TreeEntry
	var projectors []TreeEntry
	for _, e := range entries {
		if err := validateTreePath(e.Path); err != nil {
			return nil, nil, err
		}
		if seenPaths[e.Path] {
			return nil, nil, fmt.Errorf("%w: duplicate tree path %q", ErrInvalidTreePath, e.Path)
		}
		seenPaths[e.Path] = true
		if e.Type != TreeTypeFile {
			continue // directories and symlinks are never members
		}
		b := path.Base(e.Path)
		if !strings.HasSuffix(strings.ToLower(b), ".gguf") {
			continue // non-GGUF files are not weight or projector members
		}
		if isMMProjBasename(b) {
			projectors = append(projectors, e)
			continue
		}
		// Auxiliary GGUF files (speculative-decoding drafters, MTP draft
		// heads, calibration imatrix data, LoRA adapters) are never
		// weight-set candidates: they are not standalone weights.
		if classifyAuxiliaryGGUF(e.Path) != "" {
			continue
		}
		weights = append(weights, e)
	}

	return groupWeightSets(weights), projectors, nil
}

// validatePlanRequest checks the planning request invariants.
func validatePlanRequest(req PlanRequest) error {
	if req.InputSpelling == "" {
		return errors.New("aliases: plan: input spelling must not be empty")
	}
	if !IsCommitSHA(req.ResolvedCommit) {
		return fmt.Errorf("aliases: plan: resolved commit %q is not a 40-char lowercase hex SHA", req.ResolvedCommit)
	}
	if req.Ref.Org == "" || req.Ref.Repo == "" {
		return errors.New("aliases: plan: org and repo must not be empty")
	}
	if err := config.ValidateSegment(req.Ref.Org); err != nil {
		return fmt.Errorf("aliases: plan: org %q: %w", req.Ref.Org, err)
	}
	if err := config.ValidateSegment(req.Ref.Repo); err != nil {
		return fmt.Errorf("aliases: plan: repo %q: %w", req.Ref.Repo, err)
	}
	if req.Ref.Quant != "" && NormalizeQuant(req.Ref.Quant) != req.Ref.Quant {
		return fmt.Errorf("aliases: plan: quant %q must be normalized (uppercase)", req.Ref.Quant)
	}
	if req.Ref.Rev != "" {
		if err := validateRev(req.Ref.Rev); err != nil {
			return err
		}
	}
	return nil
}

// validateTreePath validates one repository tree entry path: non-empty,
// no leading "/", no "..", "." or empty segments, no backslash, NUL or
// control characters, and no whitespace. Whitespace is rejected because
// every Hub-derived path segment must survive the frozen store contract's
// ValidateSegment (store-layout.md §2.1), which rejects whitespace too —
// failing here is louder than failing later in the model store (1F).
func validateTreePath(p string) error {
	if p == "" {
		return fmt.Errorf("%w: empty path", ErrInvalidTreePath)
	}
	if strings.HasPrefix(p, "/") {
		return fmt.Errorf("%w: %q has a leading \"/\"", ErrInvalidTreePath, p)
	}
	if strings.Contains(p, `\`) {
		return fmt.Errorf("%w: %q contains a backslash", ErrInvalidTreePath, p)
	}
	if strings.Contains(p, "\x00") {
		return fmt.Errorf("%w: %q contains a NUL byte", ErrInvalidTreePath, p)
	}
	for i := 0; i < len(p); i++ {
		if p[i] <= ' ' || p[i] == 0x7f {
			return fmt.Errorf("%w: %q contains whitespace or control characters", ErrInvalidTreePath, p)
		}
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("%w: %q has an empty, \".\" or \"..\" segment", ErrInvalidTreePath, p)
		}
	}
	if path.Clean(p) != p {
		return fmt.Errorf("%w: %q is not a canonical relative path", ErrInvalidTreePath, p)
	}
	return nil
}

// isMMProjBasename reports whether a GGUF basename is a vision projector:
// "mmproj-*.gguf" or "*mmproj*.gguf", case-insensitive.
func isMMProjBasename(b string) bool {
	return strings.Contains(strings.ToLower(b), "mmproj")
}

// groupWeightSets groups weight .gguf files into candidate sets: files whose
// basename ends with "-NNNNN-of-MMMMM.gguf" join their shard group
// (same directory + same prefix), everything else is a single-file set.
func groupWeightSets(files []TreeEntry) []weightSet {
	type groupKey struct{ dir, prefix string }
	groups := map[groupKey]*weightSet{}
	var singles []weightSet

	for _, f := range files {
		b := path.Base(f.Path)
		dir := path.Dir(f.Path)
		if dir == "." {
			dir = ""
		}
		if m := shardPattern.FindStringSubmatch(b); m != nil {
			prefix := strings.TrimSuffix(b, m[0])
			key := groupKey{dir: dir, prefix: prefix}
			g, ok := groups[key]
			if !ok {
				g = &weightSet{isShardGroup: true}
				groups[key] = g
			}
			g.members = append(g.members, f)
			continue
		}
		singles = append(singles, weightSet{members: []TreeEntry{f}})
	}

	sets := make([]weightSet, 0, len(groups)+len(singles))
	for _, g := range groups {
		sort.Slice(g.members, func(i, j int) bool { return g.members[i].Path < g.members[j].Path })
		g.quantTokens = collectQuantTokens(g.members)
		sets = append(sets, *g)
	}
	for i := range singles {
		singles[i].quantTokens = collectQuantTokens(singles[i].members)
		sets = append(sets, singles[i])
	}
	// Deterministic order: by the first member path.
	sort.Slice(sets, func(i, j int) bool { return sets[i].members[0].Path < sets[j].members[0].Path })
	return sets
}

// collectQuantTokens gathers quant tokens from the members' directory
// segments and file stems (split on "-" and "."; "_" is part of quant names
// and never splits). Additionally, unsloth Dynamic compound quants are
// collected: when "UD" is immediately followed by a quant-like token within
// the same segment, "UD-"+T (e.g. "UD-Q4_K_XL", "UD-IQ2_M") is added as a
// token too. Strict boundaries are preserved: "Q4_K" still never matches
// "Q4_K_M", "Q4_K_S" or "Q4_K_XL".
func collectQuantTokens(members []TreeEntry) []string {
	seen := map[string]bool{}
	var tokens []string
	add := func(t string) {
		if t == "" || seen[t] {
			return
		}
		seen[t] = true
		tokens = append(tokens, t)
	}
	addSegment := func(seg string) {
		parts := splitQuantTokens(seg)
		for i, t := range parts {
			add(t)
			// Compound Dynamic quant: "UD" adjacent to a quant-like token.
			if i+1 < len(parts) && strings.EqualFold(t, "UD") && quantLikePattern.MatchString(strings.ToUpper(parts[i+1])) {
				add("UD-" + parts[i+1])
			}
		}
	}
	for _, m := range members {
		dir := path.Dir(m.Path)
		if dir != "." && dir != "" {
			for _, seg := range strings.Split(dir, "/") {
				addSegment(seg)
			}
		}
		stem := stripGGUFExt(path.Base(m.Path))
		addSegment(stem)
	}
	sort.Strings(tokens)
	return tokens
}

// splitQuantTokens splits a path segment into comparison tokens on "-" and
// "." boundaries. Underscores are NOT boundaries: "Q4_K_M" is one token, so
// "Q4_K" never matches "Q4_K_M" or "Q4_K_S".
func splitQuantTokens(s string) []string {
	return strings.FieldsFunc(s, func(r rune) bool { return r == '-' || r == '.' })
}

// stripGGUFExt removes a trailing ".gguf" extension (case-insensitive).
func stripGGUFExt(b string) string {
	if strings.HasSuffix(strings.ToLower(b), ".gguf") {
		return b[:len(b)-len(".gguf")]
	}
	return b
}

// tokenMatches reports whether any token equals quant at an exact token
// boundary (case-insensitive).
func tokenMatches(tokens []string, quant string) bool {
	for _, t := range tokens {
		if strings.EqualFold(t, quant) {
			return true
		}
	}
	return false
}

// selectWeightSet applies the unique selection rule (ARCHITECTURE.md §2):
// a requested quant must match exactly one set; an empty quant selects the
// only set and refuses to guess among several.
func selectWeightSet(sets []weightSet, quant string) (weightSet, error) {
	if quant == "" {
		switch len(sets) {
		case 0:
			return weightSet{}, fmt.Errorf("%w: no GGUF weight files found", ErrNoMatchingQuant)
		case 1:
			return sets[0], nil
		default:
			return weightSet{}, fmt.Errorf("%w: no quant requested and %d candidate sets available: %s",
				ErrAmbiguousQuant, len(sets), candidateList(sets))
		}
	}
	var matches []weightSet
	for _, s := range sets {
		if tokenMatches(s.quantTokens, quant) {
			matches = append(matches, s)
		}
	}
	switch len(matches) {
	case 0:
		return weightSet{}, fmt.Errorf("%w: %q not found among candidate sets: %s",
			ErrNoMatchingQuant, quant, candidateList(sets))
	case 1:
		return matches[0], nil
	default:
		return weightSet{}, fmt.Errorf("%w: %d candidate sets match %q: %s",
			ErrAmbiguousQuant, len(matches), quant, candidateList(matches))
	}
}

// candidateList renders candidate sets for error messages.
func candidateList(sets []weightSet) QuantCandidateList {
	out := make(QuantCandidateList, 0, len(sets))
	for _, s := range sets {
		c := QuantCandidate{Quant: detectSetQuantLabel(s)}
		for _, m := range s.members {
			c.Paths = append(c.Paths, m.Path)
		}
		out = append(out, c)
	}
	return out
}

// detectSetQuantLabel returns the best-effort quant label of a set: the
// first quant-like token (sorted) among the set's tokens, or "" when none.
func detectSetQuantLabel(s weightSet) string {
	for _, t := range s.quantTokens { // already sorted
		if quantLikePattern.MatchString(strings.ToUpper(t)) {
			return strings.ToUpper(t)
		}
	}
	return ""
}

// validateShardCompleteness checks that a split-shard group is contiguous
// (indices 1..N), has identical totals, a total >= 2, and no missing or
// duplicate parts.
func validateShardCompleteness(s weightSet) error {
	totals := map[int]int{} // total -> count of parts declaring it
	indices := map[int]string{}
	for _, m := range s.members {
		mm := shardPattern.FindStringSubmatch(path.Base(m.Path))
		if mm == nil {
			return fmt.Errorf("%w: shard set member %q does not match -NNNNN-of-MMMMM.gguf naming", ErrIncompleteShards, m.Path)
		}
		idx, err1 := strconv.Atoi(mm[1])
		total, err2 := strconv.Atoi(mm[2])
		if err1 != nil || err2 != nil {
			return fmt.Errorf("%w: shard %q has unparsable index/total", ErrIncompleteShards, m.Path)
		}
		totals[total]++
		if prev, dup := indices[idx]; dup {
			return fmt.Errorf("%w: shard set has duplicate part %d (%s and %s)", ErrIncompleteShards, idx, prev, m.Path)
		}
		indices[idx] = m.Path
	}
	if len(totals) != 1 {
		return fmt.Errorf("%w: shard set has inconsistent totals %v", ErrIncompleteShards, keysOf(totals))
	}
	var total int
	for t := range totals {
		total = t
	}
	if total < 2 {
		return fmt.Errorf("%w: shard set total %d must be >= 2", ErrIncompleteShards, total)
	}
	for i := 1; i <= total; i++ {
		if _, ok := indices[i]; !ok {
			return fmt.Errorf("%w: shard set is missing part %05d-of-%05d", ErrIncompleteShards, i, total)
		}
	}
	if len(indices) != total {
		return fmt.Errorf("%w: shard set has %d parts but total is %d", ErrIncompleteShards, len(indices), total)
	}
	return nil
}

// keysOf returns the sorted keys of an int->count map (diagnostics).
func keysOf(m map[int]int) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

// selectMMProj picks the vision projector per PlanOptions: requested with 0
// projectors → ErrNoMatchingMMProj; exactly 1 → attach; >1 with a selector
// matching exactly one → attach; otherwise → ErrAmbiguousMMProj with the
// candidate list.
func selectMMProj(projectors []TreeEntry, opts PlanOptions) (*TreeEntry, error) {
	if !opts.IncludeVision {
		return nil, nil
	}
	sort.Slice(projectors, func(i, j int) bool { return projectors[i].Path < projectors[j].Path })
	switch len(projectors) {
	case 0:
		return nil, fmt.Errorf("%w: repository has no mmproj-*.gguf projector file", ErrNoMatchingMMProj)
	case 1:
		return &projectors[0], nil
	default:
		if opts.MMProjSelector != "" {
			sel := strings.ToLower(opts.MMProjSelector)
			var matches []TreeEntry
			for _, p := range projectors {
				if p.Path == opts.MMProjSelector {
					return &p, nil
				}
				if strings.Contains(strings.ToLower(path.Base(p.Path)), sel) {
					matches = append(matches, p)
				}
			}
			if len(matches) == 1 {
				return &matches[0], nil
			}
		}
		names := make([]string, 0, len(projectors))
		for _, p := range projectors {
			names = append(names, p.Path)
		}
		return nil, fmt.Errorf("%w: %d projectors available, selector %q does not match exactly one: %s",
			ErrAmbiguousMMProj, len(projectors), opts.MMProjSelector, strings.Join(names, ", "))
	}
}

// plannedMembersForSet builds the ordered member list of a weight set:
// shards in index order (or the single file), all with role RoleModel.
func plannedMembersForSet(base, org, repo, commit, role string, s weightSet) []PlannedMember {
	members := make([]TreeEntry, len(s.members))
	copy(members, s.members)
	if s.isShardGroup {
		sort.SliceStable(members, func(i, j int) bool {
			return shardIndexOf(members[i].Path) < shardIndexOf(members[j].Path)
		})
	}
	out := make([]PlannedMember, 0, len(members))
	for _, m := range members {
		out = append(out, plannedMemberFor(base, org, repo, commit, role, m))
	}
	return out
}

// plannedMemberFor builds one PlannedMember with its pinned resolve URL.
func plannedMemberFor(base, org, repo, commit, role string, e TreeEntry) PlannedMember {
	sha := ""
	if e.LFS != nil {
		// Only a 64-hex LFS OID is a SHA-256; a Git OID never lands here.
		sha = e.LFS.OID
	}
	return PlannedMember{
		Role:           role,
		RelativePath:   e.Path,
		ExpectedSize:   e.Size,
		ExpectedSHA256: sha,
		ResolveURL:     base + "/" + org + "/" + repo + "/resolve/" + commit + "/" + escapePathSegments(e.Path),
	}
}

// shardIndexOf extracts the shard index from a shard member path (0 when
// the path does not match the shard pattern).
func shardIndexOf(p string) int {
	m := shardPattern.FindStringSubmatch(path.Base(p))
	if m == nil {
		return 0
	}
	idx, err := strconv.Atoi(m[1])
	if err != nil {
		return 0
	}
	return idx
}
