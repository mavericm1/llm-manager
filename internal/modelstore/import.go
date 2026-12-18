package modelstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/llm-manager/llm-manager/internal/catalog/aliases"
	"github.com/llm-manager/llm-manager/internal/gguf"
	"github.com/llm-manager/llm-manager/internal/store"
)

// shardFileNamePattern matches split GGUF shard naming anchored at the end
// of the file basename (the same convention as aliases.shardPattern):
// "<prefix>-00001-of-00004.gguf" (case-insensitive), e.g.
// "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf".
var shardFileNamePattern = regexp.MustCompile(`(?i)^(.+)-(\d{5})-of-(\d{5})\.gguf$`)

// discoverShardSet returns the ordered canonical paths of every shard of a
// split GGUF set: when srcPath names a shard ("...-NNNNN-of-MMMMM.gguf"),
// ALL sibling shards "00001..MMMMM" are located in the same directory and
// every file must exist (a missing shard fails the import loudly — a split
// set is never partially imported); otherwise the single path is returned
// unchanged (single non-split GGUF imports keep their exact behavior).
func discoverShardSet(canon string) ([]string, error) {
	m := shardFileNamePattern.FindStringSubmatch(filepath.Base(canon))
	if m == nil {
		return []string{canon}, nil
	}
	total, err := strconv.Atoi(m[3])
	if err != nil || total < 2 {
		// A degenerate "-00001-of-00001" style name is not a real split
		// set: keep the historical single-file behavior.
		return []string{canon}, nil
	}
	dir := filepath.Dir(canon)
	prefix := m[1]
	paths := make([]string, 0, total)
	var missing []string
	for i := 1; i <= total; i++ {
		p := filepath.Join(dir, fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, i, total))
		fi, serr := os.Stat(p)
		if serr != nil || !fi.Mode().IsRegular() {
			missing = append(missing, filepath.Base(p))
			continue
		}
		paths = append(paths, p)
	}
	if len(missing) > 0 {
		return nil, fmt.Errorf("split GGUF shard set %q is incomplete: missing shard file(s): %s",
			filepath.Base(canon), strings.Join(missing, ", "))
	}
	sort.Slice(paths, func(i, j int) bool {
		return shardIndexOfName(paths[i]) < shardIndexOfName(paths[j])
	})
	return paths, nil
}

// shardIndexOfName extracts the shard index from a shard file name (0 when
// the name does not match the shard pattern).
func shardIndexOfName(name string) int {
	m := shardFileNamePattern.FindStringSubmatch(name)
	if m == nil {
		return 0
	}
	idx, err := strconv.Atoi(m[2])
	if err != nil {
		return 0
	}
	return idx
}

// ImportOptions controls one local GGUF import.
type ImportOptions struct {
	// Name is an optional display repo name; it defaults to the sanitized
	// filename stem of the source file.
	Name string
	// Quant is an optional quantization label (normalized to uppercase).
	Quant string
	// MMProjPath is an optional companion vision projector file, imported
	// alongside the main model with the same copy/symlink mode.
	MMProjPath string
	// Copy selects the managed-copy mode (Origin "import-copy": the content
	// is streamed atomically into the model directory). False selects the
	// managed-symlink mode (Origin "import-symlink": a managed symlink to
	// the canonical target is created; removal unlinks only the link).
	Copy bool
	// Aliases records user-chosen lookup names on the set.
	Aliases []string
}

// Import registers a local GGUF file (and an optional companion mmproj) in
// the reserved local namespace (ARCHITECTURE.md §3: "Give local imports a
// reserved local namespace and content-based revision"): org "local", a
// sanitized repo name, and a content-based revision derived from the
// SHA-256 of the file content.
//
// Split GGUF sets are discovered automatically: when srcPath names a shard
// ("...-00001-of-00002.gguf"), EVERY sibling shard 00001..0000N is located
// in the same directory, the complete set is verified with
// gguf.VerifyShardFiles, and every shard is hashed and materialized (copy
// or managed symlink) with role "model". A missing sibling shard fails the
// import loudly — a split set is never partially imported. Single
// non-split GGUF imports keep their exact historical behavior.
//
// The source file(s) must exist and be regular files; symlinks are resolved
// to their canonical targets. GGUF headers are parsed and validated via 1E
// and the full local content is hashed BEFORE anything is published. In
// copy mode the content is streamed atomically (sibling .tmp → fsync →
// rename → dir fsync) into models/local/<repo>/<rev>/<basename>; in symlink
// mode a managed symlink to the canonical absolute target is created and
// its target recorded on the member (the explicit exception to managed-file
// ownership). Imported hashes describe local content, never Hub
// authentication (VerifiedOrigin "local-import").
//
// The set digest is computed with 1A ComputeSetDigest and committed
// atomically to modelInventory.json under the per-model flock.
func (m *Manager) Import(ctx context.Context, srcPath string, opts ImportOptions) (store.ModelSet, error) {
	if strings.TrimSpace(srcPath) == "" {
		return store.ModelSet{}, errors.New("modelstore: import: source path must not be empty")
	}
	canon, err := canonicalRegularFile(srcPath)
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", srcPath, err)
	}

	// Split GGUF sibling discovery: a shard source expands to the complete
	// ordered shard set in the same directory (missing shards fail loudly).
	shardPaths, derr := discoverShardSet(canon)
	if derr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", canon, derr)
	}

	// Optional companion projector: same regular-file rules.
	mmprojCanon := ""
	if strings.TrimSpace(opts.MMProjPath) != "" {
		mmprojCanon, err = canonicalRegularFile(opts.MMProjPath)
		if err != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import mmproj %q: %w", opts.MMProjPath, err)
		}
	}

	// Parse and validate GGUF headers (1E) before anything else: a single
	// file validates as before; a shard set validates its full consistency.
	info, gerr := gguf.VerifyShardFiles(shardPaths)
	if gerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: GGUF verification failed: %w", canon, gerr)
	}
	if mmprojCanon != "" {
		if _, perr := gguf.ParseFile(mmprojCanon); perr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import mmproj %q: %w", mmprojCanon, perr)
		}
	}

	// Reserved local namespace: org "local", sanitized repo. The stem of a
	// split set drops the "-NNNNN-of-MMMMM" shard suffix; a single file
	// keeps its historical stem.
	repo := opts.Name
	if strings.TrimSpace(repo) == "" {
		repo = filepath.Base(shardPaths[0])
		if m := shardFileNamePattern.FindStringSubmatch(repo); m != nil {
			repo = m[1]
		}
		if ext := filepath.Ext(repo); strings.EqualFold(ext, ".gguf") {
			repo = strings.TrimSuffix(repo, ext)
		}
	}
	repo = sanitizeRepoName(repo)

	// Hash EVERY shard (index order) and the optional mmproj.
	sizes := make([]int64, len(shardPaths))
	shas := make([]string, len(shardPaths))
	for i, p := range shardPaths {
		sha, size, herr := hashFile(p)
		if herr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import %q: hash: %w", p, herr)
		}
		shas[i], sizes[i] = sha, size
	}

	mmSHA, mmSize := "", int64(0)
	if mmprojCanon != "" {
		mmSHA, mmSize, derr = hashFile(mmprojCanon)
		if derr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import mmproj %q: hash: %w", mmprojCanon, derr)
		}
	}

	// Build the canonical member records FIRST (no disk writes yet): the
	// set identity is fully determined by the recorded members, so an
	// already-published set is detected before anything is materialized.
	// One "model" member per shard (index order), then the optional mmproj.
	origin := store.OriginImportSymlink
	if opts.Copy {
		origin = store.OriginImportCopy
	}
	members := make([]store.FileMember, 0, len(shardPaths)+1)
	sources := make([]string, 0, len(shardPaths)+1)
	for i, p := range shardPaths {
		target := ""
		if origin == store.OriginImportSymlink {
			target = p
		}
		members = append(members, store.FileMember{
			Role:          aliases.RoleModel,
			RelativePath:  filepath.Base(p),
			Size:          sizes[i],
			SHA256:        shas[i],
			SymlinkTarget: target,
		})
		sources = append(sources, p)
	}
	if mmprojCanon != "" {
		target := ""
		if origin == store.OriginImportSymlink {
			target = mmprojCanon
		}
		members = append(members, store.FileMember{
			Role:          aliases.RoleMMProj,
			RelativePath:  filepath.Base(mmprojCanon),
			Size:          mmSize,
			SHA256:        mmSHA,
			SymlinkTarget: target,
		})
		sources = append(sources, mmprojCanon)
	}
	setDigest, derr := store.ComputeSetDigest(members)
	if derr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", canon, derr)
	}

	// Content-based revision: a single file keeps the historical
	// file-content digest; a split set (and only it) derives its revision
	// from the full set digest.
	rev := "sha256-" + shas[0][:12]
	if len(shardPaths) > 1 {
		rev = "sha256-" + setDigest[:12]
	}

	// Fast path: the identical set is already published — nothing to do.
	doc, rerr := m.stores.ModelInventory().Read(ctx)
	if rerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: read inventory: %w", canon, rerr)
	}
	if existing, ok := doc.Sets[setDigest]; ok {
		m.seedSymlinkCache(existing)
		return existing, nil
	}

	// Per-model flock for the local identity; released on every exit path.
	lock, lerr := acquireModelLock(ctx, m.paths.LocksDir(), ModelLockKey(LocalOrg, repo, rev))
	if lerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", canon, lerr)
	}
	defer lock.Unlock()

	baseDir := filepath.Join("models", LocalOrg, repo, rev)
	baseAbs, berr := m.baseDirFor(store.ModelSet{SetDigest: setDigest, BaseDir: baseDir})
	if berr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", canon, berr)
	}

	// Re-check under the lock: a concurrent import may have published the
	// identical set while we were hashing.
	doc, rerr = m.stores.ModelInventory().Read(ctx)
	if rerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: read inventory: %w", canon, rerr)
	}
	if existing, ok := doc.Sets[setDigest]; ok {
		m.seedSymlinkCache(existing)
		return existing, nil
	}

	if derr := os.MkdirAll(baseAbs, 0o755); derr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: create %q: %w", canon, baseAbs, derr)
	}

	// Materialize the managed files: copies or managed symlinks — every
	// shard and the optional mmproj.
	for i, mem := range members {
		dest := filepath.Join(baseAbs, mem.RelativePath)
		if merr := m.materializeImportMember(ctx, sources[i], dest, mem, origin); merr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", canon, merr)
		}
	}

	now := nowRFC3339()
	set := store.ModelSet{
		SetDigest:      setDigest,
		Source:         "local:" + repo + "@" + rev,
		Org:            LocalOrg,
		Repo:           repo,
		Revision:       rev,
		Quant:          aliases.NormalizeQuant(opts.Quant),
		Format:         aliases.FormatGGUF,
		Origin:         origin,
		BaseDir:        baseDir,
		Members:        members,
		Metadata:       info.Primary.ToStoreMetadata(),
		Aliases:        append([]string(nil), opts.Aliases...),
		VerifiedOrigin: VerifiedOriginLocalImport,
		CreatedAt:      now,
		LastUsedAt:     now,
	}
	if uerr := m.stores.ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		d.Sets[setDigest] = set
		return nil
	}); uerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: commit inventory: %w", canon, uerr)
	}
	// Seed the disposable symlink verification cache (symlink mode only).
	m.seedSymlinkCache(set)
	return set, nil
}

// materializeImportMember creates the managed file (copy) or managed
// symlink for one imported source at dest, matching the recorded member mem
// (whose Size/SHA256/SymlinkTarget were pre-computed). In copy mode the
// content is streamed atomically (sibling .tmp → fsync → rename → dir
// fsync) and the streamed digest is cross-checked against the recorded
// identity; in symlink mode the managed link is created (or refreshed) to
// point at the canonical absolute target.
func (m *Manager) materializeImportMember(ctx context.Context, src, dest string, mem store.FileMember, origin string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if origin == store.OriginImportCopy {
		// Reuse an existing identical managed copy (idempotent re-import).
		if fi, serr := os.Lstat(dest); serr == nil {
			if fi.Mode().IsRegular() {
				sha, size, herr := hashFile(dest)
				if herr == nil && sha == mem.SHA256 && size == mem.Size {
					return nil
				}
			}
			if err := os.Remove(dest); err != nil {
				return fmt.Errorf("remove stale managed copy %s: %w", dest, err)
			}
		} else if !errors.Is(serr, os.ErrNotExist) {
			return fmt.Errorf("stat %s: %w", dest, serr)
		}
		sha, size, cerr := copyFileAtomic(src, dest)
		if cerr != nil {
			return cerr
		}
		if sha != mem.SHA256 || size != mem.Size {
			return fmt.Errorf("content of %s changed during import (copied %s/%d, expected %s/%d)", src, sha, size, mem.SHA256, mem.Size)
		}
		return nil
	}

	// Symlink mode: create (or refresh) the managed symlink.
	if fi, serr := os.Lstat(dest); serr == nil {
		needCreate := true
		if fi.Mode()&os.ModeSymlink != 0 {
			if cur, rerr := os.Readlink(dest); rerr == nil && cur == mem.SymlinkTarget {
				needCreate = false // already the managed link to the canonical target
			}
		}
		if needCreate {
			if err := os.Remove(dest); err != nil {
				return fmt.Errorf("remove stale entry at managed path %s: %w", dest, err)
			}
		}
	} else if !errors.Is(serr, os.ErrNotExist) {
		return fmt.Errorf("stat %s: %w", dest, serr)
	}
	if err := os.Symlink(mem.SymlinkTarget, dest); err != nil {
		return fmt.Errorf("create symlink %s -> %s: %w", dest, mem.SymlinkTarget, err)
	}
	return nil
}

// copyFileAtomic streams src into a sibling temporary file in dest's
// directory, hashes the full content in the same pass, then publishes
// atomically: fsync the temp file, rename over dest, fsync the directory.
// On any error the temp file is removed and dest is never touched.
func copyFileAtomic(src, dest string) (string, int64, error) {
	in, err := os.Open(src)
	if err != nil {
		return "", 0, fmt.Errorf("modelstore: open %s: %w", src, err)
	}
	defer func() { _ = in.Close() }()
	fi, err := in.Stat()
	if err != nil {
		return "", 0, fmt.Errorf("modelstore: stat %s: %w", src, err)
	}
	if !fi.Mode().IsRegular() {
		return "", 0, fmt.Errorf("modelstore: %s is not a regular file", src)
	}
	dir := filepath.Dir(dest)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", 0, fmt.Errorf("modelstore: create dir %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, filepath.Base(dest)+".tmp.*")
	if err != nil {
		return "", 0, fmt.Errorf("modelstore: create temp file in %s: %w", dir, err)
	}
	tmpPath := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
	}
	h := sha256.New()
	size, cerr := io.Copy(tmp, io.TeeReader(in, h))
	if cerr == nil {
		cerr = tmp.Sync()
	}
	if cerr == nil {
		cerr = tmp.Close()
	}
	if cerr == nil {
		cerr = os.Chmod(tmpPath, 0o644)
	}
	if cerr == nil {
		cerr = os.Rename(tmpPath, dest)
	}
	if cerr == nil {
		cerr = fsyncDir(dir)
	}
	if cerr != nil {
		cleanup()
		return "", 0, fmt.Errorf("modelstore: copy %s -> %s: %w", src, dest, cerr)
	}
	return hex.EncodeToString(h.Sum(nil)), size, nil
}

// fsyncDir fsyncs an open directory handle so a rename is durable.
func fsyncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("modelstore: open dir %s: %w", dir, err)
	}
	defer func() { _ = d.Close() }()
	if err := d.Sync(); err != nil {
		return fmt.Errorf("modelstore: fsync dir %s: %w", dir, err)
	}
	return nil
}

// canonicalRegularFile resolves path to its canonical absolute form and
// verifies it names an existing regular file (symlinks resolve to their
// canonical target).
func canonicalRegularFile(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", fmt.Errorf("resolve path %q: %w", path, err)
	}
	canon, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Errorf("resolve symlinks for %q: %w", path, err)
	}
	fi, err := os.Stat(canon)
	if err != nil {
		return "", fmt.Errorf("stat %q: %w", canon, err)
	}
	if !fi.Mode().IsRegular() {
		return "", fmt.Errorf("%q is not a regular file", canon)
	}
	return canon, nil
}

// sanitizeRepoName maps an arbitrary display name to a safe single path
// segment for the reserved local namespace: lowercased, [a-z0-9._-] only
// (everything else becomes "-"), no leading/trailing "-" or ".", bounded
// length, never empty and never "." / "..".
func sanitizeRepoName(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '_', r == '.', r == '-':
			b.WriteRune(r)
		default:
			b.WriteByte('-')
		}
	}
	out := b.String()
	for strings.Contains(out, "--") {
		out = strings.ReplaceAll(out, "--", "-")
	}
	out = strings.Trim(out, "-.")
	if out == "" {
		out = "model"
	}
	if len(out) > 80 {
		out = strings.Trim(out[:80], "-.")
	}
	return out
}
