package aliases

import (
	"errors"
	"fmt"
	"strings"

	"github.com/llm-manager/llm-manager/internal/config"
)

var (
	// ErrUnknownAlias marks an input that is neither an "hf:" reference nor
	// a known alias name.
	ErrUnknownAlias = errors.New("aliases: unknown alias")
	// ErrAliasCycle marks a direct (a -> a) or multi-hop (a -> b -> c -> a)
	// alias cycle. Cycles are rejected loudly, never resolved (ARCHITECTURE.md §2).
	ErrAliasCycle = errors.New("aliases: alias cycle")
	// ErrConflictingQuant marks an explicit CLI --quant override that
	// conflicts with the quantization already carried by the alias or
	// reference (ARCHITECTURE.md §2: "Reject cycles, conflicting explicit
	// quants and ambiguous matches"). Quants are compared case-insensitively;
	// equal quants merge cleanly.
	ErrConflictingQuant = errors.New("aliases: conflicting quantization")
)

// Expanded is the result of alias expansion: the user's input spelling kept
// separately from the expanded canonical reference (ARCHITECTURE.md §2).
type Expanded struct {
	// InputSpelling is the exact string the user typed (an alias name or an
	// hf: reference), preserved verbatim for diagnostics and set identity.
	InputSpelling string
	// Ref is the expanded canonical reference with the merged, normalized
	// quantization and the defaulted revision.
	Ref Ref
	// Chain lists the alias names traversed during expansion, in order. It
	// is empty for direct hf: references.
	Chain []string
}

// Expand resolves input to a canonical Ref, applying these rules
// (ARCHITECTURE.md §2: "Expand aliases before parsing HF references. Reject
// cycles, conflicting explicit quants and ambiguous matches"):
//
//   - If input is an "hf:" reference it is parsed directly (no alias lookup).
//   - Otherwise input must be a name in aliases; the entry's hf_ref is
//     followed. A target whose remainder after "hf:" is itself a known alias
//     name continues the chain (multi-hop aliases); otherwise the target must
//     be a parseable "hf:" reference.
//   - Direct (a -> a) and multi-hop (a -> b -> c -> a) cycles are rejected
//     with ErrAliasCycle.
//   - Every quantization encountered — alias entry quants, the reference's
//     own quant and the explicit CLI override cliQuant — must agree
//     case-insensitively; a mismatch fails loudly with ErrConflictingQuant.
//     Equal quants (any spelling) merge cleanly.
//
// The merged quant is stored normalized (uppercase) in the returned Ref.
func Expand(input string, aliases map[string]config.AliasEntry, cliQuant string) (Expanded, error) {
	out := Expanded{InputSpelling: input}

	var (
		ref   Ref
		quant string // merged normalized quantization, "" = unset
		seen  = map[string]bool{}
	)
	mergeQuant := func(q string) error {
		if q == "" {
			return nil
		}
		nq := NormalizeQuant(q)
		if quant == "" {
			quant = nq
			return nil
		}
		if quant != nq {
			return fmt.Errorf("%w: %q conflicts with %q", ErrConflictingQuant, nq, quant)
		}
		return nil
	}

	cur := input
	for {
		if strings.HasPrefix(cur, RefPrefix) {
			r, err := ParseRef(cur)
			if err != nil {
				return Expanded{}, err
			}
			ref = r
			break
		}
		entry, ok := aliases[cur]
		if !ok {
			return Expanded{}, fmt.Errorf("%w: %q is not a known alias and not an %q reference",
				ErrUnknownAlias, cur, RefPrefix)
		}
		if seen[cur] {
			return Expanded{}, fmt.Errorf("%w: %s", ErrAliasCycle, strings.Join(out.Chain, " -> "))
		}
		seen[cur] = true
		out.Chain = append(out.Chain, cur)
		if err := mergeQuant(entry.Quant); err != nil {
			return Expanded{}, fmt.Errorf("alias %q: %w", cur, err)
		}
		target := entry.HFRef
		// A target whose remainder after "hf:" is a known alias name is a
		// chain hop (multi-hop aliases); anything else must be the final
		// hf: reference.
		trimmed := strings.TrimPrefix(target, RefPrefix)
		if _, isAlias := aliases[trimmed]; isAlias {
			cur = trimmed
			continue
		}
		if !strings.HasPrefix(target, RefPrefix) {
			return Expanded{}, fmt.Errorf("%w: alias %q target %q is not a known alias and not an %q reference",
				ErrUnknownAlias, cur, target, RefPrefix)
		}
		cur = target
	}

	if err := mergeQuant(ref.Quant); err != nil {
		return Expanded{}, fmt.Errorf("reference %q: %w", ref.String(), err)
	}
	if err := mergeQuant(cliQuant); err != nil {
		return Expanded{}, fmt.Errorf("--quant %q: %w", cliQuant, err)
	}
	ref.Quant = quant
	out.Ref = ref
	return out, nil
}
