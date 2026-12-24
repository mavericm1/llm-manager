package aliases

import (
	"context"
	"errors"
	"fmt"
	"path"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
)

// Pinned-repository quant & projector inventory (manager-assigned workstream:
// HF model search & quant browser). ListRepoQuants expands the user's input
// (aliases.toml), pins the revision ONCE (HubClient.ResolveCommit),
// enumerates the tree at the pinned commit (HubClient.ListTree) and
// summarizes every GGUF quant set (reusing the exact shard-grouping and
// mmproj separation rules of plan.go) or the safetensors snapshot of the
// repository. Nothing here downloads anything: the report is read-only
// metadata for the `llmmgr quants` browser.

// ErrNoRepoWeights marks a repository whose pinned tree carries neither GGUF
// weight files nor safetensors weight files.
var ErrNoRepoWeights = errors.New("aliases: repository has no GGUF or safetensors weights")

// PLETableWarning explains why pulling this GGUF alone cannot serve a model.
const PLETableWarning = "PLE table only. This file cannot run on its own. Choose compatible model weights."

// IsPLETable recognizes separately distributed Qwen4 PLE tables. Keep
// interrupted transfers resumable even for these auxiliary files.
func IsPLETable(name string) bool {
	base := strings.ToLower(path.Base(name))
	return strings.HasSuffix(base, "-ple-q4.gguf") || strings.HasSuffix(base, "-ple-q8_0.gguf")
}

// QuantSummary is one quantizable weight set of a repository: a single GGUF
// file, a complete split-shard GGUF group, or the safetensors snapshot
// summary of a safetensors repository.
type QuantSummary struct {
	// Quant is the detected quantization label (e.g. "Q4_K_M", uppercase),
	// "" when no quant token is identifiable, or "safetensors" for a
	// safetensors snapshot summary.
	Quant string `json:"quant"`
	// Format is "gguf" or "safetensors".
	Format string `json:"format"`
	// ShardCount is the number of weight files in the set (1 for a single
	// file or a safetensors snapshot with one shard).
	ShardCount int `json:"shard_count"`
	// TotalBytes is the exact total size across every shard of the set:
	// the LFS size when the Hub reports LFS metadata with Size > 0, else
	// the entry size.
	TotalBytes int64 `json:"total_bytes"`
	// Files lists the member paths of the set, sorted.
	Files []string `json:"files"`
	// PullRef is the reference `llmmgr pull` accepts for this set:
	// "hf:<org>/<repo>:<quant>" for a GGUF set with a quant token, or
	// "hf:<org>/<repo>" otherwise (no quant suffix, safetensors snapshots).
	PullRef string `json:"pull_ref"`
}

// ProjectorSummary describes an mmproj file.
type ProjectorSummary = FileSummary

// FileSummary describes one optional file in a pinned repository.
type FileSummary struct {
	// Filename is the file basename.
	Filename string `json:"filename"`
	// RelativePath is the file path relative to the repository root.
	RelativePath string `json:"relative_path"`
	// Size is the file size in bytes (LFS size when reported > 0).
	Size int64 `json:"size"`
}

// RepoQuantsReport is the read-only quant & projector inventory of one
// pinned repository.
type RepoQuantsReport struct {
	// InputSpelling is the user's original input, verbatim (an alias name
	// or an hf: reference).
	InputSpelling string `json:"input_spelling"`
	// CanonicalRef is the expanded canonical reference string.
	CanonicalRef string `json:"canonical_ref"`
	// Org and Repo identify the Hub repository.
	Org  string `json:"org"`
	Repo string `json:"repo"`
	// RequestedRev is the revision as requested (defaulted to "main").
	RequestedRev string `json:"requested_rev"`
	// ResolvedCommit is the pinned 40-hex commit SHA the tree was listed at.
	ResolvedCommit string `json:"resolved_commit"`
	// Format is "gguf" or "safetensors": the repository's weight format.
	Format string `json:"format"`
	// Quants lists the quant sets, sorted by TotalBytes ascending then
	// Quant ascending. Incomplete shard groups are excluded (with a note).
	Quants []QuantSummary `json:"quants"`
	// Projectors lists the mmproj files, sorted by RelativePath ascending.
	Projectors []ProjectorSummary `json:"projectors"`
	// Companions lists optional files separately from runnable sets.
	Companions []FileSummary `json:"companions,omitempty"`
	// Notes records advisory caveats: excluded incomplete shard groups and
	// explicit-quant references that still list every quant.
	Notes []string `json:"notes,omitempty"`
}

// SummarizeRepoQuants summarizes a pinned repository tree into a
// RepoQuantsReport. The resolvedCommit must be the pinned 40-hex commit SHA
// the tree was enumerated at (ARCHITECTURE.md §2: pin once, enumerate at
// the pin only); InputSpelling is left empty — Resolver.ListRepoQuants
// records it, exactly like BuildSafetensorsPlan leaves it to Resolve.
//
// Algorithm:
//
//  1. Validate every entry path and reject duplicate paths (the plan.go
//     rules). Non-"file" entries are skipped.
//  2. Separate vision projectors (basenames containing "mmproj",
//     case-insensitive — isMMProjBasename) from weight .gguf files, and
//     exclude auxiliary GGUF files (classifyAuxiliaryGGUF: speculative-
//     decoding drafters, MTP draft heads, calibration imatrix data, LoRA
//     adapters) with an advisory note.
//  3. GGUF repositories: group the weight files with the exact plan.go
//     shard grouping ("-NNNNN-of-MMMMM.gguf", same directory + prefix),
//     label each set with detectSetQuantLabel, validate split-group
//     completeness and EXCLUDE broken partial sets with a note. TotalBytes
//     sums the LFS size (when > 0) else the entry size across all shards.
//  4. Repositories without GGUF weights but with *.safetensors weight files
//     summarize their safetensors snapshot as a single "safetensors" set.
//  5. A repository with neither fails with ErrNoRepoWeights.
func SummarizeRepoQuants(ref Ref, resolvedCommit string, tree []TreeEntry) (RepoQuantsReport, error) {
	if !IsCommitSHA(resolvedCommit) {
		return RepoQuantsReport{}, fmt.Errorf("aliases: quants: resolved commit %q is not a 40-char lowercase hex SHA", resolvedCommit)
	}
	if ref.Org == "" || ref.Repo == "" {
		return RepoQuantsReport{}, errors.New("aliases: quants: org and repo must not be empty")
	}
	if err := config.ValidateSegment(ref.Org); err != nil {
		return RepoQuantsReport{}, fmt.Errorf("aliases: quants: org %q: %w", ref.Org, err)
	}
	if err := config.ValidateSegment(ref.Repo); err != nil {
		return RepoQuantsReport{}, fmt.Errorf("aliases: quants: repo %q: %w", ref.Repo, err)
	}
	if ref.Quant != "" && NormalizeQuant(ref.Quant) != ref.Quant {
		return RepoQuantsReport{}, fmt.Errorf("aliases: quants: quant %q must be normalized (uppercase)", ref.Quant)
	}
	if ref.Rev != "" {
		if err := validateRev(ref.Rev); err != nil {
			return RepoQuantsReport{}, err
		}
	}

	// 1–2. Classify the tree (plan.go rules: path validation, duplicate
	// rejection, mmproj separation, auxiliary exclusion).
	seenPaths := make(map[string]bool, len(tree))
	var weights, projectors, safetensors []TreeEntry
	var auxNotes []string
	var companions []FileSummary
	hasGGUF := treeHasGGUFFiles(tree)
	for _, e := range tree {
		if err := validateTreePath(e.Path); err != nil {
			return RepoQuantsReport{}, err
		}
		if seenPaths[e.Path] {
			return RepoQuantsReport{}, fmt.Errorf("%w: duplicate tree path %q", ErrInvalidTreePath, e.Path)
		}
		seenPaths[e.Path] = true
		if e.Type != TreeTypeFile {
			continue // directories and symlinks are never weights or projectors
		}
		b := path.Base(e.Path)
		switch {
		case strings.HasSuffix(strings.ToLower(b), ".gguf"):
			if isMMProjBasename(b) {
				projectors = append(projectors, e)
				continue
			}
			// Auxiliary GGUF files (speculative-decoding drafters, MTP
			// draft heads, calibration imatrix data, LoRA adapters) are
			// never standalone weight sets: excluded with an advisory note.
			if kind := classifyAuxiliaryGGUF(e.Path); kind != "" {
				companions = append(companions, fileSummary(e))
				auxNotes = append(auxNotes, fmt.Sprintf(
					"excluded from weights, optional %s: %s", auxKindDescription(kind), e.Path))
				continue
			}
			weights = append(weights, e)
		case hasGGUF && SupportFileKind(e.Path) != "":
			companions = append(companions, fileSummary(e))
		case strings.HasSuffix(strings.ToLower(b), ".safetensors"):
			// Weight tensor files only: model.safetensors.index.json is a
			// JSON index, not a weight file, and never matches this suffix.
			safetensors = append(safetensors, e)
		}
	}

	sort.Slice(companions, func(i, j int) bool { return companions[i].RelativePath < companions[j].RelativePath })
	report := RepoQuantsReport{
		Companions:     companions,
		CanonicalRef:   ref.String(),
		Org:            ref.Org,
		Repo:           ref.Repo,
		RequestedRev:   ref.Rev,
		ResolvedCommit: resolvedCommit,
	}
	if ref.Quant != "" {
		report.Notes = append(report.Notes, fmt.Sprintf(
			"reference selects quant %q; every quant of the repository is listed", ref.Quant))
	}
	report.Notes = append(report.Notes, auxNotes...)

	// 3. GGUF repositories: reuse the exact plan.go grouping and labeling.
	if len(weights) > 0 {
		report.Format = FormatGGUF
		for _, set := range groupWeightSets(weights) {
			if set.isShardGroup {
				if err := validateShardCompleteness(set); err != nil {
					// Broken partial sets are excluded, never guessed
					// (ARCHITECTURE.md §2: never guess by file size).
					report.Notes = append(report.Notes, fmt.Sprintf(
						"excluded incomplete shard set [%s]: %v", candidateList([]weightSet{set}), err))
					continue
				}
			}
			if len(set.members) == 1 && IsPLETable(set.members[0].Path) {
				report.Notes = append(report.Notes, set.members[0].Path+" — "+PLETableWarning)
			}
			quant := detectSetQuantLabel(set)
			summary := QuantSummary{
				Quant:      quant,
				Format:     FormatGGUF,
				ShardCount: len(set.members),
				Files:      make([]string, 0, len(set.members)),
				PullRef:    pullRefForQuant(ref.Org, ref.Repo, quant),
			}
			for _, m := range set.members {
				summary.TotalBytes += entrySizeBytes(m)
				summary.Files = append(summary.Files, m.Path)
			}
			sort.Strings(summary.Files)
			report.Quants = append(report.Quants, summary)
		}
		if len(report.Quants) == 0 {
			return RepoQuantsReport{}, fmt.Errorf("%w: %s/%s has only incomplete shard sets: %s",
				ErrNoRepoWeights, ref.Org, ref.Repo, strings.Join(report.Notes, "; "))
		}
	} else if len(safetensors) > 0 {
		// 4. Safetensors snapshot summary: one synthetic "safetensors" set
		// covering every weight shard of the snapshot.
		report.Format = FormatSafetensors
		sort.Slice(safetensors, func(i, j int) bool { return safetensors[i].Path < safetensors[j].Path })
		summary := QuantSummary{
			Quant:      FormatSafetensors,
			Format:     FormatSafetensors,
			ShardCount: len(safetensors),
			Files:      make([]string, 0, len(safetensors)),
			PullRef:    pullRefForQuant(ref.Org, ref.Repo, ""),
		}
		for _, e := range safetensors {
			summary.TotalBytes += entrySizeBytes(e)
			summary.Files = append(summary.Files, e.Path)
		}
		report.Quants = append(report.Quants, summary)
	} else if len(companions) > 0 {
		report.Format = FormatGGUF
	} else {
		// 5. Neither GGUF nor safetensors weights.
		return RepoQuantsReport{}, fmt.Errorf("%w: %s/%s at %s", ErrNoRepoWeights, ref.Org, ref.Repo, resolvedCommit)
	}

	// Deterministic ordering: TotalBytes asc, then Quant asc.
	sort.Slice(report.Quants, func(i, j int) bool {
		if report.Quants[i].TotalBytes != report.Quants[j].TotalBytes {
			return report.Quants[i].TotalBytes < report.Quants[j].TotalBytes
		}
		return report.Quants[i].Quant < report.Quants[j].Quant
	})

	// Projectors (mmproj files), sorted by relative path.
	for _, p := range projectors {
		report.Projectors = append(report.Projectors, ProjectorSummary{
			Filename:     path.Base(p.Path),
			RelativePath: p.Path,
			Size:         entrySizeBytes(p),
		})
	}
	sort.Slice(report.Projectors, func(i, j int) bool {
		return report.Projectors[i].RelativePath < report.Projectors[j].RelativePath
	})
	return report, nil
}

// ListRepoQuants resolves a user input (an aliases.toml name or an
// "hf:<org>/<repo>[:<quant>][@<rev>]" reference), pins the revision exactly
// once, enumerates the tree at the pinned commit and returns the quant &
// projector inventory. An explicit ":<quant>" in the input never narrows the
// listing: every quant of the repository is listed (a note records the
// requested quant), because browsing the full inventory is the point.
func (r *Resolver) ListRepoQuants(ctx context.Context, input string) (RepoQuantsReport, error) {
	if r.hub == nil {
		return RepoQuantsReport{}, errors.New("aliases: resolver: nil hub client")
	}
	exp, err := Expand(input, r.aliases, "")
	if err != nil {
		return RepoQuantsReport{}, err
	}
	ref := exp.Ref
	tree, err := r.pinTree(ctx, ref)
	if err != nil {
		return RepoQuantsReport{}, err
	}
	report, err := SummarizeRepoQuants(ref, tree.commit, tree.entries)
	if err != nil {
		return RepoQuantsReport{}, fmt.Errorf("quants %q: %w", input, err)
	}
	report.InputSpelling = exp.InputSpelling
	return report, nil
}

// pullRefForQuant builds the pull reference of a quant set:
// "hf:<org>/<repo>:<quant>" when a quant token is identifiable, otherwise
// "hf:<org>/<repo>" (never a dangling ":" suffix).
func pullRefForQuant(org, repo, quant string) string {
	ref := RefPrefix + org + "/" + repo
	if quant != "" {
		ref += ":" + quant
	}
	return ref
}

// entrySizeBytes returns the exact byte size of a tree entry: the LFS size
// when the Hub reports LFS metadata with Size > 0, else the entry size.
func entrySizeBytes(e TreeEntry) int64 {
	if e.LFS != nil && e.LFS.Size > 0 {
		return e.LFS.Size
	}
	return e.Size
}

func fileSummary(e TreeEntry) FileSummary {
	return FileSummary{Filename: path.Base(e.Path), RelativePath: e.Path, Size: entrySizeBytes(e)}
}
