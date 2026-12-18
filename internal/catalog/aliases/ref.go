// Package aliases resolves user model references into pinned, planned model
// file sets (workstream 1C, ARCHITECTURE.md §2).
//
// Resolution pipeline:
//
//  1. Expand local aliases (aliases.toml, config.Aliases) BEFORE parsing HF
//     references. Direct and multi-hop alias cycles are rejected loudly
//     (ErrAliasCycle); explicit CLI --quant overrides are merged with the
//     alias/reference quant or rejected (ErrConflictingQuant).
//  2. Parse the canonical first-class reference form
//     "hf:<org>/<repo>[:<quant>][@<rev>]" strictly, defaulting rev to "main".
//  3. Pin a floating revision to its exact 40-hex commit ONCE (HubClient),
//     then enumerate the repository tree at that pinned commit only.
//  4. Group split GGUF shards BEFORE quant matching, match the unique
//     quantization at exact token boundaries, validate shard completeness,
//     and produce an ordered MemberPlan (roles "model"/"mmproj", sizes and
//     LFS SHA-256 digests, pinned /resolve/ URLs).
//
// The user's input spelling is always preserved separately from the expanded
// canonical reference (ARCHITECTURE.md §2: "Record the resolved set identity
// separately from the user's input spelling").
package aliases

import (
	"errors"
	"fmt"
	"strings"

	"github.com/llm-manager/llm-manager/internal/config"
)

// RefPrefix is the first-class model reference prefix (ARCHITECTURE.md §2).
const RefPrefix = "hf:"

// DefaultRev is the Hub revision used when a reference omits "@<rev>"
// (ARCHITECTURE.md §2: <rev> stands for a Hub revision — tag, branch or
// commit; the default branch is "main").
const DefaultRev = "main"

// ErrInvalidRef marks a reference that does not match the canonical
// "hf:<org>/<repo>[:<quant>][@<rev>]" form or contains an unsafe component.
var ErrInvalidRef = errors.New("aliases: invalid model reference")

// Ref is a parsed canonical Hugging Face reference:
// "hf:<org>/<repo>[:<quant>][@<rev>]".
type Ref struct {
	// Org is the Hub organization/user namespace.
	Org string
	// Repo is the repository name.
	Repo string
	// Quant is the normalized (uppercase) quantization token, e.g. "Q4_K_M",
	// or "" when the reference does not select a quantization.
	Quant string
	// Rev is the requested Hub revision (tag, branch or commit). It is
	// DefaultRev when the reference omits "@<rev>".
	Rev string
}

// ParseRef strictly parses a canonical reference of the form
// "hf:<org>/<repo>[:<quant>][@<rev>]".
//
// Validation rules:
//   - the "hf:" prefix is required;
//   - exactly one "/" separates org and repo; both must be safe single
//     segments (non-empty, no "..", no traversal, no whitespace, NUL,
//     backslashes, control characters);
//   - an optional ":<quant>" selects a quantization; the quant token must be
//     non-empty and free of ":", "@", "/", "\", whitespace, NUL and control
//     characters; it is normalized to uppercase (NormalizeQuant);
//   - an optional "@<rev>" pins the revision; rev must be non-empty and free
//     of ":", "@", "\", whitespace, NUL, control characters and ".." path
//     segments; internal slashes are allowed (git refs such as
//     "refs/heads/main");
//   - at most one ":" and one "@"; when both are present ":" must precede "@".
//
// Rev defaults to DefaultRev ("main") when omitted.
func ParseRef(input string) (Ref, error) {
	if !strings.HasPrefix(input, RefPrefix) {
		return Ref{}, fmt.Errorf("%w: %q must start with %q", ErrInvalidRef, input, RefPrefix)
	}
	rest := strings.TrimPrefix(input, RefPrefix)

	// Split off the optional "@<rev>" at the first "@".
	var revPart string
	hasRev := false
	if i := strings.Index(rest, "@"); i >= 0 {
		revPart = rest[i+1:]
		rest = rest[:i]
		hasRev = true
	}
	if hasRev {
		if err := validateRev(revPart); err != nil {
			return Ref{}, err
		}
	}

	// Split off the optional ":<quant>" at the first ":".
	var quantPart string
	hasQuant := false
	if i := strings.Index(rest, ":"); i >= 0 {
		quantPart = rest[i+1:]
		rest = rest[:i]
		hasQuant = true
	}
	if hasQuant {
		if err := validateQuant(quantPart); err != nil {
			return Ref{}, err
		}
	}

	// Split org/repo at the single "/".
	i := strings.Index(rest, "/")
	if i < 0 {
		return Ref{}, fmt.Errorf("%w: %q must contain <org>/<repo>", ErrInvalidRef, input)
	}
	org := rest[:i]
	repo := rest[i+1:]
	if strings.Contains(repo, "/") {
		return Ref{}, fmt.Errorf("%w: %q has extra \"/\" after the repo name", ErrInvalidRef, input)
	}
	if err := config.ValidateSegment(org); err != nil {
		return Ref{}, fmt.Errorf("%w: org %q: %w", ErrInvalidRef, org, err)
	}
	if err := config.ValidateSegment(repo); err != nil {
		return Ref{}, fmt.Errorf("%w: repo %q: %w", ErrInvalidRef, repo, err)
	}

	ref := Ref{Org: org, Repo: repo, Rev: DefaultRev}
	if hasQuant {
		ref.Quant = NormalizeQuant(quantPart)
	}
	if hasRev {
		ref.Rev = revPart
	}
	return ref, nil
}

// String returns the canonical reference form "hf:<org>/<repo>[:<QUANT>][@<rev>]",
// always with the (defaulted) revision and the normalized quant spelling.
func (r Ref) String() string {
	var b strings.Builder
	b.WriteString(RefPrefix)
	b.WriteString(r.Org)
	b.WriteString("/")
	b.WriteString(r.Repo)
	if r.Quant != "" {
		b.WriteString(":")
		b.WriteString(r.Quant)
	}
	rev := r.Rev
	if rev == "" {
		rev = DefaultRev
	}
	b.WriteString("@")
	b.WriteString(rev)
	return b.String()
}

// NormalizeQuant normalizes a quantization token case-insensitively to its
// canonical uppercase spelling: NormalizeQuant("q4_k_m") == "Q4_K_M". The
// original Hub filenames are never rewritten; only the comparison spelling
// is normalized (ARCHITECTURE.md §2).
func NormalizeQuant(q string) string {
	return strings.ToUpper(q)
}

// IsCommitSHA reports whether s is a full 40-character lowercase hex commit
// SHA (a pinned Git revision).
func IsCommitSHA(s string) bool {
	if len(s) != 40 {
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

// validateQuant checks an explicit ":<quant>" token.
func validateQuant(q string) error {
	if q == "" {
		return fmt.Errorf("%w: empty quant token after \":\"", ErrInvalidRef)
	}
	if strings.ContainsAny(q, ":@/\\") {
		return fmt.Errorf("%w: quant %q must not contain \":\", \"@\", \"/\" or \"\\\"", ErrInvalidRef, q)
	}
	if err := validateNoControl(q); err != nil {
		return fmt.Errorf("%w: quant %q: %w", ErrInvalidRef, q, err)
	}
	return nil
}

// validateRev checks an "@<rev>" revision: slashes are allowed (git refs),
// but empty segments, "." / ".." segments, "@" (at most one, and it already
// introduced the revision) and control characters are not.
func validateRev(rev string) error {
	if rev == "" {
		return fmt.Errorf("%w: empty revision after \"@\"", ErrInvalidRef)
	}
	if strings.ContainsAny(rev, ":@\\") {
		return fmt.Errorf("%w: revision %q must not contain \":\", \"@\" or \"\\\"", ErrInvalidRef, rev)
	}
	if err := validateNoControl(rev); err != nil {
		return fmt.Errorf("%w: revision %q: %w", ErrInvalidRef, rev, err)
	}
	for _, seg := range strings.Split(rev, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("%w: revision %q has an empty, \".\" or \"..\" path segment", ErrInvalidRef, rev)
		}
	}
	return nil
}

// validateNoControl rejects whitespace (including the empty string check via
// the caller) and control characters in a reference component.
func validateNoControl(s string) error {
	if s == "" {
		return errors.New("empty component")
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c <= ' ' || c == 0x7f {
			return fmt.Errorf("component %q contains whitespace or control characters", s)
		}
	}
	return nil
}
