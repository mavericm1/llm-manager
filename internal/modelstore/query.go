package modelstore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// List returns every published model set, deterministically sorted by
// (org, repo, revision, quant, set digest).
func (m *Manager) List(ctx context.Context) ([]store.ModelSet, error) {
	doc, err := m.stores.ModelInventory().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("modelstore: list: %w", err)
	}
	sets := make([]store.ModelSet, 0, len(doc.Sets))
	for _, s := range doc.Sets {
		sets = append(sets, s)
	}
	sort.Slice(sets, func(i, j int) bool {
		a, b := &sets[i], &sets[j]
		if a.Org != b.Org {
			return a.Org < b.Org
		}
		if a.Repo != b.Repo {
			return a.Repo < b.Repo
		}
		if a.Revision != b.Revision {
			return a.Revision < b.Revision
		}
		if a.Quant != b.Quant {
			return a.Quant < b.Quant
		}
		return a.SetDigest < b.SetDigest
	})
	return sets, nil
}

// Reference prefixes understood by Lookup besides bare digests, aliases
// and the "hf:" canonical form (store-layout.md §3.2).
const (
	// SHA256RefPrefix marks an explicit set-digest reference
	// "sha256:<64-hex>".
	SHA256RefPrefix = store.RefPrefixSetDigest
	// LocalRefPrefix marks a locally imported model set reference
	// "local:<repo>[:<quant>][@<rev>]".
	LocalRefPrefix = store.RefPrefixLocal
)

// Lookup resolves a query to exactly one published model set. Resolution
// order (first match wins):
//
//  1. exact set_digest (64-hex);
//  2. an explicit set-digest reference "sha256:<64-hex>";
//  3. unique set-digest prefix of at least 8 hex characters — an ambiguous
//     prefix fails with ErrAmbiguousModel (never guess);
//  4. a recorded alias (set identity separately from user input spelling);
//  5. the canonical reference form "hf:<org>/<repo>[:<quant>][@<rev>]" —
//     a missing @<rev> matches any revision; multiple matches fail with
//     ErrAmbiguousModel;
//  6. the local import reference form "local:<repo>[:<quant>][@<rev>]" —
//     matches locally imported sets only (Hub sets never match, imports
//     never match the hf: form); multiple matches fail with
//     ErrAmbiguousModel.
//
// A query that matches nothing fails with ErrModelNotFound.
func (m *Manager) Lookup(ctx context.Context, query string) (store.ModelSet, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return store.ModelSet{}, errors.New("modelstore: lookup: query must not be empty")
	}
	doc, err := m.stores.ModelInventory().Read(ctx)
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: lookup %q: %w", query, err)
	}
	return LookupInDoc(*doc, query)
}

// LookupInDoc resolves a model query against an already-loaded
// ModelInventoryDoc without re-acquiring the inventory lock or re-parsing JSON.
func LookupInDoc(doc store.ModelInventoryDoc, query string) (store.ModelSet, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return store.ModelSet{}, errors.New("modelstore: lookup: query must not be empty")
	}

	// 1. Exact set digest.
	if isSHA256Hex(query) {
		if set, ok := doc.Sets[query]; ok {
			return set, nil
		}
	}

	// 2. Explicit set-digest reference "sha256:<64-hex>".
	if strings.HasPrefix(query, SHA256RefPrefix) {
		digest := strings.TrimPrefix(query, SHA256RefPrefix)
		if isSHA256Hex(digest) {
			if set, ok := doc.Sets[digest]; ok {
				return set, nil
			}
			return store.ModelSet{}, fmt.Errorf("%w: %q", ErrModelNotFound, query)
		}
		// A malformed digest falls through to the other forms (and
		// ultimately to ErrModelNotFound).
	}

	// 2. Unique digest prefix (>= 8 hex characters).
	if len(query) >= 8 && isHexQuery(query) {
		matches := setsWithPrefix(doc.Sets, query)
		switch len(matches) {
		case 1:
			return matches[0], nil
		case 0:
			// Fall through: the prefix may still be an alias or ref.
		default:
			return store.ModelSet{}, fmt.Errorf("%w: digest prefix %q matches %d sets", ErrAmbiguousModel, query, len(matches))
		}
	}

	// 3. Recorded alias.
	var aliasMatches []store.ModelSet
	for _, s := range doc.Sets {
		for _, a := range s.Aliases {
			if a == query {
				aliasMatches = append(aliasMatches, s)
				break
			}
		}
	}
	switch len(aliasMatches) {
	case 1:
		return aliasMatches[0], nil
	case 0:
		// Fall through to the canonical-reference form.
	default:
		return store.ModelSet{}, fmt.Errorf("%w: alias %q matches %d sets", ErrAmbiguousModel, query, len(aliasMatches))
	}

	// 5. Canonical reference form.
	if strings.HasPrefix(query, aliases.RefPrefix) {
		matches := matchCanonicalRef(doc.Sets, query)
		switch len(matches) {
		case 1:
			return matches[0], nil
		case 0:
			// Fall through to not-found.
		default:
			return store.ModelSet{}, fmt.Errorf("%w: reference %q matches %d sets", ErrAmbiguousModel, query, len(matches))
		}
	}

	// 6. Local import reference form "local:<repo>[:<quant>][@<rev>]".
	if strings.HasPrefix(query, LocalRefPrefix) {
		matches := matchLocalRef(doc.Sets, query)
		switch len(matches) {
		case 1:
			return matches[0], nil
		case 0:
			// Fall through to not-found.
		default:
			return store.ModelSet{}, fmt.Errorf("%w: local reference %q matches %d sets", ErrAmbiguousModel, query, len(matches))
		}
	}

	return store.ModelSet{}, fmt.Errorf("%w: %q", ErrModelNotFound, query)
}

// setsWithPrefix returns the sets whose digest starts with prefix.
func setsWithPrefix(sets map[string]store.ModelSet, prefix string) []store.ModelSet {
	var out []store.ModelSet
	for _, s := range sets {
		if strings.HasPrefix(s.SetDigest, prefix) {
			out = append(out, s)
		}
	}
	return out
}

// matchCanonicalRef matches Hub-origin sets against the canonical reference
// query "hf:<org>/<repo>[:<quant>][@<rev>]". A missing "@<rev>" matches any
// revision; the quant compares case-insensitively. An unparseable query
// matches nothing.
func matchCanonicalRef(sets map[string]store.ModelSet, query string) []store.ModelSet {
	rest := strings.TrimPrefix(query, aliases.RefPrefix)
	hasRev := strings.Contains(rest, "@")
	ref, err := aliases.ParseRef(query)
	if err != nil {
		return nil
	}
	var matches []store.ModelSet
	for _, s := range sets {
		if s.Origin != store.OriginHub {
			continue // local imports live outside the hf: namespace
		}
		if s.Org != ref.Org || s.Repo != ref.Repo {
			continue
		}
		if ref.Quant != "" && !strings.EqualFold(s.Quant, ref.Quant) {
			continue
		}
		if hasRev && !revisionSelectsSet(s, ref.Rev) {
			continue
		}
		matches = append(matches, s)
	}
	return matches
}

// revisionSelectsSet reports whether the queried revision "<rev>" selects
// the set s. A 40-hex commit SHA must equal the set's pinned revision
// exactly. A floating revision (a branch or tag name) instead matches the
// revision recorded in the set's canonical source reference — the rev the
// set was pulled at ("hf:<org>/<repo>[:<quant>]@<rev>") — because the
// store pins every Hub set to its resolved commit and a floating query can
// never equal that pin (a catalog entry registered from a pulled set's own
// source reference must resolve to that very set). A source without a
// recorded revision matches any floating query.
func revisionSelectsSet(s store.ModelSet, rev string) bool {
	if aliases.IsCommitSHA(rev) {
		return strings.EqualFold(s.Revision, rev)
	}
	if i := strings.LastIndex(s.Source, "@"); i >= 0 {
		return strings.EqualFold(s.Source[i+1:], rev)
	}
	return true
}

// matchLocalRef matches locally imported sets against the local reference
// query "local:<repo>[:<quant>][@<rev>]". Only sets in the reserved local
// namespace (Org == LocalOrg, non-Hub origin) ever match — Hub sets and
// the hf: namespace stay strictly separate. A missing "@<rev>" matches any
// revision; the quant compares case-insensitively. An unparseable query
// matches nothing.
func matchLocalRef(sets map[string]store.ModelSet, query string) []store.ModelSet {
	rest := strings.TrimPrefix(query, LocalRefPrefix)
	hasRev := strings.Contains(rest, "@")

	// Split off the optional "@<rev>" at the first "@", then the optional
	// ":<quant>" at the first ":"; what remains is the repo.
	rev := ""
	if i := strings.Index(rest, "@"); i >= 0 {
		rev = rest[i+1:]
		if rev == "" || strings.ContainsAny(rev, ":@\\") {
			return nil
		}
		rest = rest[:i]
	}
	var quant string
	if i := strings.Index(rest, ":"); i >= 0 {
		quant = rest[i+1:]
		if quant == "" || strings.ContainsAny(quant, ":@/\\") {
			return nil
		}
		rest = rest[:i]
	}
	repo := rest
	if repo == "" || strings.ContainsAny(repo, "/\\") {
		return nil
	}

	var matches []store.ModelSet
	for _, s := range sets {
		if s.Org != LocalOrg || s.Origin == store.OriginHub {
			continue // the local: namespace never reaches Hub sets
		}
		if s.Repo != repo {
			continue
		}
		if quant != "" && !strings.EqualFold(s.Quant, quant) {
			continue
		}
		if hasRev && !strings.EqualFold(s.Revision, rev) {
			continue
		}
		matches = append(matches, s)
	}
	return matches
}

// isHexQuery reports whether s consists solely of lowercase hex characters
// (any length); digest-prefix queries require >= 8 characters.
func isHexQuery(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// InspectMemberStatus is the on-disk status of one inspected member.
type InspectMemberStatus string

const (
	// InspectStatusOK marks a member present on disk with the recorded size.
	InspectStatusOK InspectMemberStatus = "ok"
	// InspectStatusMissing marks a member file (or symlink target) that does
	// not exist.
	InspectStatusMissing InspectMemberStatus = "missing"
	// InspectStatusMismatch marks a member whose on-disk size differs from
	// the recorded size.
	InspectStatusMismatch InspectMemberStatus = "mismatch"
)

// InspectMember is one member of an InspectReport with its resolved
// absolute path and on-disk status.
type InspectMember struct {
	Role          string              `json:"role"`
	RelativePath  string              `json:"relative_path"`
	AbsPath       string              `json:"abs_path"`
	Size          int64               `json:"size"`
	SHA256        string              `json:"sha256"`
	SymlinkTarget string              `json:"symlink_target,omitempty"`
	DefaultLink   bool                `json:"default_link,omitempty"`
	Exists        bool                `json:"exists"`
	Status        InspectMemberStatus `json:"status"`
}

// InspectReport is the full inspection of one model set.
type InspectReport struct {
	Set         store.ModelSet  `json:"set"`
	BaseDir     string          `json:"base_dir"`
	Members     []InspectMember `json:"members"`
	ActiveLease bool            `json:"active_lease"`
}

// Inspect resolves a query (see Lookup) and reports the set, its resolved
// absolute member paths, on-disk status and active-lease status.
func (m *Manager) Inspect(ctx context.Context, query string) (InspectReport, error) {
	set, err := m.Lookup(ctx, query)
	if err != nil {
		return InspectReport{}, err
	}
	active, err := m.stores.IsModelSetActive(ctx, set.SetDigest)
	if err != nil {
		return InspectReport{}, fmt.Errorf("modelstore: inspect %q: %w", query, err)
	}
	base, members, err := m.InspectMembers(set)
	if err != nil {
		return InspectReport{}, err
	}
	return InspectReport{Set: set, BaseDir: base, Members: members, ActiveLease: active}, nil
}

// InspectMembers checks an inventory snapshot without another inventory
// lookup, lease scan or file hash. Launch still performs full validation.
func (m *Manager) InspectMembers(set store.ModelSet) (string, []InspectMember, error) {
	absBase, err := m.baseDirFor(set)
	if err != nil {
		return "", nil, err
	}
	var members []InspectMember
	for _, mem := range set.Members {
		im := InspectMember{
			Role:          mem.Role,
			RelativePath:  mem.RelativePath,
			Size:          mem.Size,
			SHA256:        mem.SHA256,
			SymlinkTarget: mem.SymlinkTarget,
		}
		var fi os.FileInfo
		var serr error
		if set.Origin == store.OriginImportSymlink && mem.SymlinkTarget != "" {
			if path, err := managedMemberPath(absBase, mem.RelativePath); err == nil {
				if _, err := os.Lstat(path); errors.Is(err, os.ErrNotExist) {
					im.DefaultLink = m.hasDefaultLink(set, mem)
				}
			}
			im.AbsPath = mem.SymlinkTarget
			fi, serr = os.Stat(im.AbsPath)
		} else {
			im.AbsPath, fi, serr = statManagedFile(absBase, mem.RelativePath)
			if errors.Is(serr, config.ErrPathEscape) {
				return "", nil, serr
			}
		}
		if serr == nil && fi.Mode().IsRegular() {
			im.Exists = true
			if fi.Size() != mem.Size {
				im.Status = InspectStatusMismatch
			} else {
				im.Status = InspectStatusOK
			}
		} else {
			im.Status = InspectStatusMissing
		}
		members = append(members, im)
	}
	return absBase, members, nil
}

// TouchLastUsed updates last_used_at of the set atomically in
// modelInventory.json. A missing set fails with ErrModelNotFound.
func (m *Manager) TouchLastUsed(ctx context.Context, setDigest string) error {
	if !isSHA256Hex(setDigest) {
		return fmt.Errorf("modelstore: touch: %q is not a 64-hex set digest", setDigest)
	}
	now := nowRFC3339()
	return m.stores.ModelInventory().Update(ctx, func(doc *store.ModelInventoryDoc) error {
		set, ok := doc.Sets[setDigest]
		if !ok {
			return fmt.Errorf("%w: %s", ErrModelNotFound, setDigest)
		}
		set.LastUsedAt = now
		doc.Sets[setDigest] = set
		return nil
	})
}

// ResolveMembers materializes a model set into 1B adapter resolved members
// (docs/contracts/runtime-adapter.md §2.3), ready for workload construction:
//
//   - every member path is validated to stay inside the set's base directory
//     within the models directory — except explicit import-symlink targets,
//     which are the sanctioned exception to managed-file ownership;
//   - every member file must be regular and match its recorded size;
//   - import-symlink members are REVALIDATED before use: the external target
//     must still exist, be a regular file, and match the recorded size and
//     SHA-256 exactly — a moved, changed or broken target fails with the
//     typed ErrSymlinkTargetChanged;
//   - store roles map cleanly onto adapter roles: a single "model" member
//     becomes RoleWeights, multiple "model" members (split shards) become
//     RoleWeightsShard, "mmproj" stays RoleMMProj, "config" becomes
//     RoleConfig and "tokenizer" becomes RoleTokenizer (safetensors
//     snapshot sets, workstream 3A).
func (m *Manager) ResolveMembers(ctx context.Context, set store.ModelSet) ([]adapters.ResolvedMember, error) {
	return m.resolveMembers(ctx, set, false)
}

// ResolveCachedMembers runs the same checks as ResolveMembers but returns
// ErrVerificationPending instead of hashing a large uncached symlink target.
// A caller may retry with ResolveMembers in the background.
func (m *Manager) ResolveCachedMembers(ctx context.Context, set store.ModelSet) ([]adapters.ResolvedMember, error) {
	return m.resolveMembers(ctx, set, true)
}

func (m *Manager) resolveMembers(ctx context.Context, set store.ModelSet, cacheOnly bool) ([]adapters.ResolvedMember, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(set.Members) == 0 {
		return nil, fmt.Errorf("modelstore: resolve members of set %q: no members", set.SetDigest)
	}
	absBase, err := m.baseDirFor(set)
	if err != nil {
		return nil, err
	}
	modelCount := 0
	for _, mem := range set.Members {
		if mem.Role == aliases.RoleModel {
			modelCount++
		}
	}
	out := make([]adapters.ResolvedMember, 0, len(set.Members))
	batch := verificationBatch{manager: m}
	defer batch.flush(ctx) // retain successful checks if a later file fails
	for _, mem := range set.Members {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		adapterRole, ok := mapStoreRole(mem.Role, modelCount)
		if !ok {
			return nil, fmt.Errorf("modelstore: resolve members of set %q: member %q has role %q, want model|mmproj|config|tokenizer",
				set.SetDigest, mem.RelativePath, mem.Role)
		}
		absPath, rerr := batch.resolveMemberPath(ctx, set, mem, absBase, cacheOnly)
		if rerr != nil {
			return nil, fmt.Errorf("modelstore: resolve members of set %q: member %q: %w", set.SetDigest, mem.RelativePath, rerr)
		}
		out = append(out, adapters.ResolvedMember{
			Role:         adapterRole,
			RelativePath: mem.RelativePath,
			AbsPath:      absPath,
			Size:         mem.Size,
			SHA256:       mem.SHA256,
		})
	}
	batch.flush(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// mapStoreRole maps a store-level member role onto the 1B adapter role
// (runtime-adapter.md §2.3 frozen role mapping): a single "model" member
// becomes RoleWeights, multiple "model" members (split shards) become
// RoleWeightsShard, "mmproj" stays RoleMMProj, and safetensors snapshot
// members map "config" → RoleConfig and "tokenizer" → RoleTokenizer
// (workstream 3A).
func mapStoreRole(storeRole string, modelCount int) (string, bool) {
	switch storeRole {
	case aliases.RoleModel:
		if modelCount > 1 {
			return adapters.RoleWeightsShard, true
		}
		return adapters.RoleWeights, true
	case aliases.RoleMMProj:
		return adapters.RoleMMProj, true
	case aliases.RoleConfig:
		return adapters.RoleConfig, true
	case aliases.RoleTokenizer:
		return adapters.RoleTokenizer, true
	default:
		return "", false
	}
}

// resolveMemberPath resolves and validates one member to its absolute path,
// revalidating import-symlink targets before use.
func (b *verificationBatch) resolveMemberPath(ctx context.Context, set store.ModelSet, mem store.FileMember, absBase string, cacheOnly bool) (string, error) {
	if set.Origin == store.OriginImportSymlink && mem.SymlinkTarget != "" {
		return b.validateSymlinkTarget(ctx, mem, cacheOnly)
	}
	abs, fi, err := statManagedFile(absBase, mem.RelativePath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("%w: %s", ErrMemberMissing, abs)
		}
		return "", fmt.Errorf("stat %s: %w", abs, err)
	}
	if !fi.Mode().IsRegular() {
		return "", fmt.Errorf("%s is not a regular file", abs)
	}
	if fi.Size() != mem.Size {
		return "", fmt.Errorf("member size changed: got %d bytes, recorded %d", fi.Size(), mem.Size)
	}
	return abs, nil
}

// validateSymlinkTarget revalidates an import-symlink member's external
// target against the recorded metadata BEFORE use (ARCHITECTURE.md §3:
// "Record its target, revalidate changes before use"). The target must be
// an absolute canonical path, exist as a regular file, and match the
// recorded size and SHA-256 exactly; otherwise the typed
// ErrSymlinkTargetChanged is returned (a missing target ALSO satisfies
// errors.Is(err, ErrMemberMissing) — it is both a broken link and a
// missing member).
//
// Fast path: targets of at least 16 MiB skip the multi-gigabyte re-read
// when the disposable verification cache (<CacheHome>/symlink-verify.json)
// holds an entry whose exact (target, size, dev, ino, mtime_ns, ctime_ns)
// identity matches the current stat AND whose recorded SHA-256 equals the
// member digest. Every smaller target and every cache miss or stat
// mismatch runs the full byte-for-byte SHA-256 re-hash; a matching re-hash
// refreshes the cache entry, a mutated target fails with
// ErrSymlinkTargetChanged.
func (b *verificationBatch) validateSymlinkTarget(ctx context.Context, mem store.FileMember, cacheOnly bool) (string, error) {
	m := b.manager
	target := mem.SymlinkTarget
	reason, err := m.checkSymlinkTarget(mem)
	if err != nil {
		return "", err
	}
	if reason == "" {
		return target, nil
	}
	var lock *ModelLock
	if mem.Size >= symlinkVerifyCacheThreshold {
		b.cold = true
		if cacheOnly {
			return "", ErrVerificationPending
		}
		// A TUI and its detached server may encounter the same cold file.
		// Wait only on this target, then re-stat it before trusting a hit.
		lock, err = b.lockTarget(ctx, mem)
		if err != nil {
			if ctx.Err() != nil {
				return "", ctx.Err()
			}
			m.warnCache("verification lock unavailable, checking independently")
		} else {
			defer func() { lock.Unlock() }()
			reason, err = m.checkSymlinkTarget(mem)
			if err != nil {
				return "", err
			}
			if reason == "" {
				return target, nil
			}
		}
	} else {
		b.flush(ctx)
	}
	var tick func(int64)
	if m.OnVerification != nil && mem.Size >= symlinkVerifyCacheThreshold && ctx.Err() == nil {
		tick = m.OnVerification(reason, mem.Size)
	}
	var progress func(int64)
	if tick != nil && ctx.Err() == nil {
		tick(0)
		// Reserve 100% for a matching digest and a stable file identity.
		progress = func(done int64) {
			if done < mem.Size && ctx.Err() == nil {
				tick(done)
			}
		}
	}
	sha, fi, err := hashSymlinkTarget(ctx, target, progress)
	if ctx.Err() != nil {
		return "", ctx.Err()
	}
	if err != nil {
		return "", fmt.Errorf("%w: target %q: %w", ErrSymlinkTargetChanged, target, err)
	}
	if sha != mem.SHA256 {
		return "", fmt.Errorf("%w: target %q sha256 %s, recorded %s", ErrSymlinkTargetChanged, target, sha, mem.SHA256)
	}
	// Verified: refresh the disposable cache for large targets so the next
	// validation skips the re-read.
	if entry, ok := symlinkCacheEntryFor(target, fi, sha); ok {
		b.pending = append(b.pending, verifiedTarget{entry, lock, tick})
		lock = nil // the batch now owns the target lock through publication
		b.bytes += entry.Size
		if b.bytes >= maxVerificationBatchBytes {
			b.flush(ctx)
		}
		return target, ctx.Err()
	}
	if tick != nil && ctx.Err() == nil {
		tick(mem.Size)
	}
	return target, nil
}

// checkSymlinkTarget returns an empty reason only on an exact cache hit.
func (m *Manager) checkSymlinkTarget(mem store.FileMember) (string, error) {
	target := mem.SymlinkTarget
	if !filepath.IsAbs(target) {
		return "", fmt.Errorf("%w: symlink target %q is not absolute", ErrSymlinkTargetChanged, target)
	}
	fi, err := os.Stat(target) // follows the link: a broken target is ErrNotExist
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("%w: target %q is broken (missing): %w", ErrSymlinkTargetChanged, target, ErrMemberMissing)
		}
		return "", fmt.Errorf("%w: target %q: %w", ErrSymlinkTargetChanged, target, err)
	}
	if !fi.Mode().IsRegular() {
		return "", fmt.Errorf("%w: target %q is not a regular file", ErrSymlinkTargetChanged, target)
	}
	if fi.Size() != mem.Size {
		return "", fmt.Errorf("%w: target %q size %d, recorded %d", ErrSymlinkTargetChanged, target, fi.Size(), mem.Size)
	}
	// Fast path: a large target whose exact on-disk identity was verified
	// against this very digest skips the full re-read (sub-millisecond).
	if current, ok := symlinkCacheEntryFor(target, fi, mem.SHA256); ok {
		return m.symlinkRecheckReason(current), nil
	}
	return "file identity unavailable", nil
}
