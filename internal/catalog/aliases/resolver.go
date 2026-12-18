package aliases

import (
	"context"
	"errors"
	"fmt"

	"github.com/llm-manager/llm-manager/internal/config"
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

// Resolve resolves a user input (alias name or hf: reference) with an
// optional explicit CLI --quant override and vision options into a pinned
// MemberPlan.
//
// The floating revision is pinned to its exact commit exactly once before
// the tree is enumerated; every member's ResolveURL is built from that
// pinned commit (ARCHITECTURE.md §2–§3).
func (r *Resolver) Resolve(ctx context.Context, input, cliQuant string, opts PlanOptions) (MemberPlan, error) {
	if r.hub == nil {
		return MemberPlan{}, errors.New("aliases: resolver: nil hub client")
	}
	exp, err := Expand(input, r.aliases, cliQuant)
	if err != nil {
		return MemberPlan{}, err
	}
	ref := exp.Ref
	commit, err := r.hub.ResolveCommit(ctx, ref.Org, ref.Repo, ref.Rev)
	if err != nil {
		return MemberPlan{}, err
	}
	entries, err := r.hub.ListTree(ctx, ref.Org, ref.Repo, commit)
	if err != nil {
		return MemberPlan{}, err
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
	return plan, nil
}
