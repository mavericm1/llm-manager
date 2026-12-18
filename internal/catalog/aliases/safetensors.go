package aliases

import (
	"errors"
	"fmt"
	"path"
	"sort"
	"strings"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/safetensors"
)

// Safetensors snapshot-set file names at the repository root (workstream
// 3A, ARCHITECTURE.md §3: "a safetensors set includes shard indexes,
// weights, tokenizer and configuration").
const (
	// ConfigFileName is the required root model configuration.
	ConfigFileName = "config.json"
	// GenerationConfigFileName is the optional root generation config.
	GenerationConfigFileName = "generation_config.json"
	// ShardIndexFileName is the sharded-weight shard index.
	ShardIndexFileName = "model.safetensors.index.json"
	// SingleWeightsFileName is the single-file weight tensor file.
	SingleWeightsFileName = "model.safetensors"
)

// tokenizerFileNames lists the recognized root tokenizer files. A snapshot
// set requires at least one of them (store role "tokenizer").
var tokenizerFileNames = []string{
	"tokenizer.json",
	"tokenizer_config.json",
	"special_tokens_map.json",
	"tokenizer.model",
	"vocab.json",
	"merges.txt",
	"chat_template.jinja",
}

// SnapshotTokenizerFileNames returns the recognized safetensors snapshot
// tokenizer file names in canonical order (a copy; callers may not mutate
// the planner's view).
func SnapshotTokenizerFileNames() []string {
	return append([]string(nil), tokenizerFileNames...)
}

// BuildSafetensorsPlan plans a safetensors snapshot model file set from a
// pinned repository tree (workstream 3A).
//
// Requirements (ARCHITECTURE.md §3):
//
//   - the root config.json MUST be present (store role "config"); a missing
//     config fails with ErrIncompleteSnapshot;
//   - at least one tokenizer file (tokenizer.json, tokenizer_config.json,
//     special_tokens_map.json, tokenizer.model, vocab.json, merges.txt or
//     chat_template.jinja) MUST be present (store role "tokenizer"); none
//     fails with ErrIncompleteSnapshot;
//   - generation_config.json is included (role "config") when present;
//   - weights (store role "model"): a sharded repository (root
//     model.safetensors.index.json present) includes the index (role
//     "config") plus every shard listed in shardIndex.Shards; any shard
//     missing from the tree fails with ErrIncompleteShards listing the
//     missing shards (a nil shardIndex for a sharded repository is a caller
//     error — Resolver.Resolve fetches the index at the pinned commit via
//     HubClient.FetchBoundedFile first). A single-file repository includes
//     model.safetensors (role "model"). Neither fails with
//     ErrIncompleteSnapshot.
//
// The returned MemberPlan carries Format "safetensors", the canonical
// quantization (the reference quant, or "safetensors" when the reference
// selects none) and the ordered, validated member list. InputSpelling is
// left empty; the caller (Resolver.Resolve) records it.
func BuildSafetensorsPlan(ref Ref, resolvedCommit, baseURL string, tree []TreeEntry, shardIndex *safetensors.ShardIndex) (MemberPlan, error) {
	if err := validateSafetensorsPlanRequest(ref, resolvedCommit); err != nil {
		return MemberPlan{}, err
	}
	base, err := normalizeBaseURL(baseURL)
	if err != nil {
		return MemberPlan{}, err
	}
	rev := ref.Rev
	if rev == "" {
		rev = DefaultRev
	}

	// Validate every entry path and index the root files.
	seenPaths := make(map[string]bool, len(tree))
	files := make(map[string]TreeEntry, len(tree))
	for _, e := range tree {
		if err := validateTreePath(e.Path); err != nil {
			return MemberPlan{}, err
		}
		if seenPaths[e.Path] {
			return MemberPlan{}, fmt.Errorf("%w: duplicate tree path %q", ErrInvalidTreePath, e.Path)
		}
		seenPaths[e.Path] = true
		if e.Type != TreeTypeFile {
			continue // directories and symlinks are never members
		}
		files[e.Path] = e
	}

	// Required: root config.json.
	configEntry, hasConfig := files[ConfigFileName]
	if !hasConfig {
		return MemberPlan{}, fmt.Errorf("%w: %s/%s has no root %s", ErrIncompleteSnapshot, ref.Org, ref.Repo, ConfigFileName)
	}

	// Required: at least one tokenizer file.
	var tokenizerEntries []TreeEntry
	for _, name := range tokenizerFileNames {
		if e, ok := files[name]; ok {
			tokenizerEntries = append(tokenizerEntries, e)
		}
	}
	if len(tokenizerEntries) == 0 {
		return MemberPlan{}, fmt.Errorf("%w: %s/%s has no tokenizer file (want one of: %s)",
			ErrIncompleteSnapshot, ref.Org, ref.Repo, strings.Join(tokenizerFileNames, ", "))
	}
	sort.Slice(tokenizerEntries, func(i, j int) bool { return tokenizerEntries[i].Path < tokenizerEntries[j].Path })

	quant := ref.Quant
	if quant == "" {
		quant = FormatSafetensors
	}
	plan := MemberPlan{
		CanonicalRef:   ref.String(),
		Org:            ref.Org,
		Repo:           ref.Repo,
		RequestedRev:   rev,
		ResolvedCommit: resolvedCommit,
		Quant:          quant,
		Format:         FormatSafetensors,
	}

	// Weights: sharded (index) or single-file.
	indexEntry, hasIndex := files[ShardIndexFileName]
	singleEntry, hasSingle := files[SingleWeightsFileName]
	switch {
	case hasIndex:
		if shardIndex == nil {
			return MemberPlan{}, fmt.Errorf(
				"%w: %s/%s lists %s but no parsed shard index was supplied; fetch it at the pinned commit (HubClient.FetchBoundedFile) and pass it to BuildSafetensorsPlan — Resolver.Resolve does this automatically",
				ErrIncompleteShards, ref.Org, ref.Repo, ShardIndexFileName)
		}
		var missing []string
		for _, shard := range shardIndex.Shards {
			if _, ok := files[shard]; !ok {
				missing = append(missing, shard)
			}
		}
		if len(missing) > 0 {
			sort.Strings(missing)
			return MemberPlan{}, fmt.Errorf("%w: %d shard file(s) listed in %s are missing from the repository tree: %s",
				ErrIncompleteShards, len(missing), ShardIndexFileName, strings.Join(missing, ", "))
		}
		for _, shard := range shardIndex.Shards {
			plan.Members = append(plan.Members, plannedMemberFor(base, ref.Org, ref.Repo, resolvedCommit, RoleModel, files[shard]))
		}
	case hasSingle:
		plan.Members = append(plan.Members, plannedMemberFor(base, ref.Org, ref.Repo, resolvedCommit, RoleModel, singleEntry))
	default:
		return MemberPlan{}, fmt.Errorf("%w: %s/%s has neither %s nor %s",
			ErrIncompleteSnapshot, ref.Org, ref.Repo, SingleWeightsFileName, ShardIndexFileName)
	}

	// Configuration members.
	plan.Members = append(plan.Members, plannedMemberFor(base, ref.Org, ref.Repo, resolvedCommit, RoleConfig, configEntry))
	if e, ok := files[GenerationConfigFileName]; ok {
		plan.Members = append(plan.Members, plannedMemberFor(base, ref.Org, ref.Repo, resolvedCommit, RoleConfig, e))
	}
	if hasIndex {
		plan.Members = append(plan.Members, plannedMemberFor(base, ref.Org, ref.Repo, resolvedCommit, RoleConfig, indexEntry))
	}

	// Tokenizer members (sorted by path for determinism).
	for _, e := range tokenizerEntries {
		plan.Members = append(plan.Members, plannedMemberFor(base, ref.Org, ref.Repo, resolvedCommit, RoleTokenizer, e))
	}
	return plan, nil
}

// validateSafetensorsPlanRequest checks the safetensors planning request
// invariants (the same component rules as the GGUF planner).
func validateSafetensorsPlanRequest(ref Ref, resolvedCommit string) error {
	if !IsCommitSHA(resolvedCommit) {
		return fmt.Errorf("aliases: safetensors plan: resolved commit %q is not a 40-char lowercase hex SHA", resolvedCommit)
	}
	if ref.Org == "" || ref.Repo == "" {
		return errors.New("aliases: safetensors plan: org and repo must not be empty")
	}
	if err := config.ValidateSegment(ref.Org); err != nil {
		return fmt.Errorf("aliases: safetensors plan: org %q: %w", ref.Org, err)
	}
	if err := config.ValidateSegment(ref.Repo); err != nil {
		return fmt.Errorf("aliases: safetensors plan: repo %q: %w", ref.Repo, err)
	}
	if ref.Quant != "" && NormalizeQuant(ref.Quant) != ref.Quant {
		return fmt.Errorf("aliases: safetensors plan: quant %q must be normalized (uppercase)", ref.Quant)
	}
	if ref.Rev != "" {
		if err := validateRev(ref.Rev); err != nil {
			return err
		}
	}
	return nil
}

// selectPlanFormat resolves the planned format for PlanOptions.Format:
//
//   - "gguf" / "safetensors" select that format explicitly;
//   - "" (auto) keeps the exact v1 GGUF behavior whenever any .gguf file
//     exists, auto-selects "safetensors" when the pinned repository has NO
//     .gguf files and carries a snapshot marker (root config.json plus
//     model.safetensors or model.safetensors.index.json), and otherwise
//     falls back to "gguf" (whose planner reports the familiar
//     ErrNoMatchingQuant).
func selectPlanFormat(requested string, entries []TreeEntry) (string, error) {
	switch requested {
	case FormatGGUF:
		return FormatGGUF, nil
	case FormatSafetensors:
		return FormatSafetensors, nil
	case "":
	default:
		return "", fmt.Errorf("aliases: plan: unknown format %q, want %q, %q or \"\" (auto)",
			requested, FormatGGUF, FormatSafetensors)
	}
	if treeHasGGUFFiles(entries) {
		return FormatGGUF, nil
	}
	if treeHasSafetensorsSnapshot(entries) {
		return FormatSafetensors, nil
	}
	return FormatGGUF, nil
}

// treeHasGGUFFiles reports whether the tree contains any .gguf file (the v1
// GGUF planning trigger; case-insensitive suffix match).
func treeHasGGUFFiles(entries []TreeEntry) bool {
	for _, e := range entries {
		if e.Type != TreeTypeFile {
			continue
		}
		if strings.HasSuffix(strings.ToLower(path.Base(e.Path)), ".gguf") {
			return true
		}
	}
	return false
}

// treeHasSafetensorsSnapshot reports whether the tree carries a safetensors
// snapshot marker: a root config.json plus model.safetensors or
// model.safetensors.index.json.
func treeHasSafetensorsSnapshot(entries []TreeEntry) bool {
	if !treeHasFile(entries, ConfigFileName) {
		return false
	}
	return treeHasFile(entries, SingleWeightsFileName) || treeHasFile(entries, ShardIndexFileName)
}

// treeHasFile reports whether the tree contains the exact file path.
func treeHasFile(entries []TreeEntry, p string) bool {
	for _, e := range entries {
		if e.Type == TreeTypeFile && e.Path == p {
			return true
		}
	}
	return false
}
