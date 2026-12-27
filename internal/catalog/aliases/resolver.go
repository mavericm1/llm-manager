package aliases

import (
	"bytes"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"errors"
	"fmt"
	"sort"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/safetensors"
)

// Resolver combines the full phase-1 reference resolution pipeline
// (ARCHITECTURE.md §2): alias expansion → canonical reference parsing →
// pinned Hub commit resolution (once) → repository tree enumeration at the
// pinned commit → GGUF member planning.
//
// It is the single entry point the CLI (1L) and the model store (1F) use to
// turn a user reference into a pinned MemberPlan. Nothing downstream
// re-resolves references or guesses paths.
type Resolver struct {
	aliases map[string]config.AliasEntry
	hub     *HubClient
	hubErr  error
}

// NewResolver returns a Resolver over the given alias document and Hub
// client. A nil aliases document yields an empty alias table (hf: references
// still work). The Hub client must not be nil; Resolve reports a typed error
// otherwise.
func NewResolver(aliases *config.Aliases, hub *HubClient) *Resolver {
	r := &Resolver{hub: hub}
	if aliases != nil {
		r.aliases = make(map[string]config.AliasEntry, len(aliases.Entries))
		for k, v := range aliases.Entries {
			r.aliases[k] = v
		}
	}
	return r
}

// NewStoreResolver keeps local inventory and serving available when a Hub
// mirror is misconfigured. Return the original error on any operation that
// needs the Hub, including a pull with a previously prepared preview.
func NewStoreResolver(aliases *config.Aliases, endpoint, token string) *Resolver {
	hub, err := NewHubClient(endpoint, token)
	r := NewResolver(aliases, hub)
	r.hubErr = err
	return r
}

func (r *Resolver) requireHub() error {
	if r.hubErr != nil {
		return r.hubErr
	}
	if r.hub == nil {
		return errors.New("aliases: resolver: nil hub client")
	}
	return nil
}

// PullPreview keeps the displayed optional files and the eventual download
// on the same repository snapshot, even if the branch moves during selection.
type PullPreview struct {
	ref            Ref
	endpoint       string
	commit         string
	entries        []TreeEntry
	Companions     []FileSummary
	CompanionsOnly bool
}

func (r *Resolver) PreviewPull(ctx context.Context, input, quant string) (*PullPreview, error) {
	exp, err := Expand(input, r.aliases, quant)
	if err != nil {
		return nil, err
	}
	tree, err := r.pinTree(ctx, exp.Ref)
	if err != nil {
		return nil, err
	}
	if !treeHasGGUFFiles(tree.entries) {
		return tree, nil
	}
	for _, entry := range tree.entries {
		if entry.Type != TreeTypeFile || CompanionKind(entry.Path) == "" {
			continue
		}
		if err := validateTreePath(entry.Path); err != nil {
			return nil, err
		}
		tree.Companions = append(tree.Companions, fileSummary(entry))
	}
	sort.Slice(tree.Companions, func(i, j int) bool {
		return tree.Companions[i].RelativePath < tree.Companions[j].RelativePath
	})
	if len(tree.Companions) > 0 {
		sets, _, err := ggufSets(tree.entries)
		if err != nil {
			return nil, err
		}
		tree.CompanionsOnly = len(sets) == 0 && exp.Ref.Quant == ""
	}
	return tree, nil
}

func (r *Resolver) pinTree(ctx context.Context, ref Ref) (*PullPreview, error) {
	if err := r.requireHub(); err != nil {
		return nil, err
	}
	commit, err := r.hub.ResolveCommit(ctx, ref.Org, ref.Repo, ref.Rev)
	if err != nil {
		return nil, err
	}
	entries, err := r.hub.ListTree(ctx, ref.Org, ref.Repo, commit)
	if err != nil {
		return nil, err
	}
	return &PullPreview{ref: ref, endpoint: r.hub.BaseURL, commit: commit, entries: entries}, nil
}

// Resolve resolves a user input (alias name or hf: reference) with an
// optional explicit CLI --quant override and format/vision options into a
// pinned MemberPlan.
//
// The floating revision is pinned to its exact commit exactly once before
// the tree is enumerated; every member's ResolveURL is built from that
// pinned commit (ARCHITECTURE.md §2–§3).
//
// Format selection (workstream 3A): opts.Format "" auto-selects GGUF
// whenever .gguf files exist and safetensors when the pinned repository has
// no .gguf files but carries a snapshot marker. For a sharded safetensors
// repository the resolver fetches model.safetensors.index.json at the
// pinned commit via HubClient.FetchBoundedFile BEFORE finalizing the plan.
func (r *Resolver) Resolve(ctx context.Context, input, cliQuant string, opts PlanOptions) (MemberPlan, error) {
	if err := r.requireHub(); err != nil {
		return MemberPlan{}, err
	}
	exp, err := Expand(input, r.aliases, cliQuant)
	if err != nil {
		return MemberPlan{}, err
	}
	ref := exp.Ref
	tree := opts.Preview
	if tree == nil {
		tree, err = r.pinTree(ctx, ref)
		if err != nil {
			return MemberPlan{}, err
		}
	} else if tree.ref != ref || tree.endpoint != r.hub.BaseURL {
		return MemberPlan{}, errors.New("pull selection no longer matches the previewed repository")
	}
	commit, entries := tree.commit, tree.entries
	format, ferr := selectPlanFormat(opts.Format, entries)
	if ferr != nil {
		return MemberPlan{}, ferr
	}
	if format == FormatSafetensors && (opts.GGUFFile != "" || len(opts.Companions) > 0 || opts.CompanionsOnly) {
		return MemberPlan{}, fmt.Errorf("%w: GGUF file requested for a safetensors snapshot", ErrNoMatchingQuant)
	}
	if format == FormatSafetensors {
		plan, serr := r.resolveSafetensors(ctx, exp, commit, entries)
		if serr != nil {
			return MemberPlan{}, fmt.Errorf("resolve %q: %w", input, serr)
		}
		return plan, nil
	}
	req := PlanRequest{
		InputSpelling:  exp.InputSpelling,
		Ref:            ref,
		ResolvedCommit: commit,
		BaseURL:        r.hub.BaseURL,
		Options:        opts,
	}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil {
		return MemberPlan{}, fmt.Errorf("resolve %q: %w", input, err)
	}
	for i := range plan.Members {
		mem := &plan.Members[i]
		if mem.Role != RoleCompanion || SupportFileKind(mem.RelativePath) == "" || mem.ExpectedSHA256 != "" {
			continue
		}
		for _, entry := range entries {
			if entry.Path != mem.RelativePath {
				continue
			}
			raw, err := r.hub.FetchBoundedFile(ctx, mem.ResolveURL)
			if err != nil {
				return MemberPlan{}, fmt.Errorf("resolve %q: %w", input, err)
			}
			mem.ExpectedSHA256, err = verifiedSupportDigest(entry, raw)
			if err != nil {
				return MemberPlan{}, fmt.Errorf("resolve %q: %w", input, err)
			}
			mem.InlineBytes = raw
			break
		}
	}
	return plan, nil
}

// Small support files are often Git blobs with no LFS digest. Check the
// pinned tree's Git object ID before deriving the downloader's SHA-256.
func verifiedSupportDigest(entry TreeEntry, raw []byte) (string, error) {
	blob := sha1.New()
	_, _ = fmt.Fprintf(blob, "blob %d\x00", len(raw))
	blob.Write(raw)
	if int64(len(raw)) != entry.Size || fmt.Sprintf("%x", blob.Sum(nil)) != entry.GitOID {
		return "", fmt.Errorf("support file %q does not match the pinned Git blob", entry.Path)
	}
	return fmt.Sprintf("%x", sha256.Sum256(raw)), nil

}

// resolveSafetensors builds the safetensors MemberPlan for an already
// enumerated tree, fetching and parsing model.safetensors.index.json at the
// pinned commit when the repository is sharded.
func (r *Resolver) resolveSafetensors(ctx context.Context, exp Expanded, commit string, entries []TreeEntry) (MemberPlan, error) {
	var shardIndex *safetensors.ShardIndex
	if treeHasFile(entries, ShardIndexFileName) {
		url := r.hub.BaseURL + "/" + exp.Ref.Org + "/" + exp.Ref.Repo + "/resolve/" + commit + "/" + escapePathSegments(ShardIndexFileName)
		raw, err := r.hub.FetchBoundedFile(ctx, url)
		if err != nil {
			return MemberPlan{}, err
		}
		idx, perr := safetensors.ParseShardIndex(bytes.NewReader(raw))
		if perr != nil {
			return MemberPlan{}, fmt.Errorf("aliases: resolver: %s/%s@%s: %w", exp.Ref.Org, exp.Ref.Repo, commit, perr)
		}
		shardIndex = &idx
	}
	plan, err := BuildSafetensorsPlan(exp.Ref, commit, r.hub.BaseURL, entries, shardIndex)
	if err != nil {
		return MemberPlan{}, err
	}
	plan.InputSpelling = exp.InputSpelling
	return plan, nil
}
