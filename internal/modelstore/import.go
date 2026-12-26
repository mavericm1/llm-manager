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
	"syscall"
	"time"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/fileidentity"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/store"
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
// complete set digest, including any projector and symlink target.
//
// Split GGUF sets are discovered automatically: when srcPath names a shard
// ("...-00001-of-00002.gguf"), EVERY sibling shard 00001..0000N is located
// in the same directory, the complete set is verified with
// gguf.VerifyShardFiles, and every shard is hashed and materialized (copy
// or managed symlink) with role "model". A missing sibling shard fails the
// import loudly — a split set is never partially imported. Single
// files use the same set-based revision as split models.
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

	stage, err := m.newImportStage(opts.Copy)
	if err != nil {
		return store.ModelSet{}, err
	}
	defer stage.cleanup()
	for _, p := range shardPaths {
		if err := stage.add(ctx, aliases.RoleModel, filepath.Base(p), p); err != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", p, err)
		}
	}
	if mmprojCanon != "" {
		if err := stage.add(ctx, aliases.RoleMMProj, filepath.Base(mmprojCanon), mmprojCanon); err != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import mmproj %q: %w", mmprojCanon, err)
		}
	}
	return m.finishImport(ctx, stage, repo, aliases.FormatGGUF, aliases.NormalizeQuant(opts.Quant), info.Primary.ToStoreMetadata(), opts.Aliases)
}

// finishImport publishes either format under the same identity and locking rules.
func (m *Manager) finishImport(ctx context.Context, stage *importStage, repo, format, quant string, metadata store.GGUFMetadata, names []string) (store.ModelSet, error) {
	members := stage.members
	setDigest, derr := store.ComputeSetDigest(members)
	if derr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", repo, derr)
	}

	// Include the projector and symlink target in the storage identity. A
	// weight hash alone would let a symlink replace an independent copy.
	rev := "sha256-" + setDigest[:12]

	doc, unlock, lerr := m.lockSetOwner(ctx, setDigest, ModelLockKey(LocalOrg, repo, rev))
	if lerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", repo, lerr)
	}
	defer unlock()

	// An existing digest may belong to another name, a legacy revision
	// or a Hub download. Verify the actual owner's files before aliasing.
	if existing, ok, err := m.reuseImport(ctx, doc, setDigest, names, stage); err != nil || ok {
		return existing, err
	}

	baseDir := filepath.Join("models", LocalOrg, repo, rev)
	baseAbs, berr := m.baseDirFor(store.ModelSet{SetDigest: setDigest, BaseDir: baseDir})
	if berr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import %q: %w", repo, berr)
	}

	now := nowRFC3339()
	set := store.ModelSet{
		SetDigest: setDigest,
		Source:    "local:" + repo + "@" + rev,
		Org:       LocalOrg,
		Repo:      repo,
		Revision:  rev,
		Quant:     quant,
		Format:    format,
		Origin:    stage.origin,
		BaseDir:   baseDir,
		Members:   members,
		Metadata:  metadata,

		VerifiedOrigin: VerifiedOriginLocalImport,
		CreatedAt:      now,
		LastUsedAt:     now,
	}
	var published store.ModelSet
	err := stage.materialize(ctx, baseAbs)
	if err != nil {
		err = fmt.Errorf("modelstore: import %q: %w", repo, err)
	} else {
		published, err = m.publishImport(ctx, set, names, stage)
	}
	if err == nil {
		// The target lock is released. Seed only the identities captured
		// during hashing, so a subsequent change still misses the cache.
		m.seedSymlinkCache(ctx, stage)
	} else if len(stage.created) > 0 {
		if cleanupErr := m.rollbackImport(ctx, set, stage.created); cleanupErr != nil {
			err = errors.Join(err, fmt.Errorf("modelstore: incomplete import cleanup: %w", cleanupErr))
		}
	}
	return published, err
}

// importStage records members in canonical order. Copy imports read each
// source once, hashing while staging on the destination filesystem. Numeric
// staging names keep nested snapshot paths out of the temporary directory.
type importStage struct {
	stores       *store.Manager
	dir          string
	origin       string
	members      []store.FileMember
	destinations map[string]bool
	targets      map[string]os.FileInfo // symlink targets observed while hashing, by relative path
	created      map[string]os.FileInfo // only files placed by this import
	spaceErr     error                  // insufficient staging space permits verified reuse only
	copySizes    map[copyMemberSize]bool
}

type copyMemberSize struct {
	role, path string
	size       int64
}

func (m *Manager) newImportStage(copyFiles bool) (*importStage, error) {
	if !copyFiles {
		return &importStage{origin: store.OriginImportSymlink, targets: make(map[string]os.FileInfo)}, nil
	}
	root := m.paths.ModelsDir()
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, fmt.Errorf("modelstore: create models directory: %w", err)
	}
	dir, err := os.MkdirTemp(root, ".import-stage-*")
	if errors.Is(err, syscall.ENOSPC) {
		return &importStage{stores: m.stores, origin: store.OriginImportCopy, spaceErr: err}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("modelstore: create import staging directory: %w", err)
	}
	return &importStage{stores: m.stores, origin: store.OriginImportCopy, dir: dir}, nil
}

// Avoid reading multi-GB sources on a full disk when no managed copy
// could match. This cheap filter can only rule out reuse. A positive
// match still requires a full set digest and verification of the copy.
func (s *importStage) checkCopyCandidate(ctx context.Context, role, rel, src string) error {
	if s.copySizes == nil {
		doc, err := s.stores.ModelInventory().Read(ctx)
		if err != nil {
			return err
		}
		s.copySizes = make(map[copyMemberSize]bool)
		for _, set := range doc.Sets {
			if set.Origin == store.OriginImportCopy || set.Origin == store.OriginHub {
				for _, mem := range set.Members {
					s.copySizes[copyMemberSize{mem.Role, mem.RelativePath, mem.Size}] = true
				}
			}
		}
	}
	fi, err := os.Stat(src)
	if err != nil {
		return err
	}
	if !s.copySizes[copyMemberSize{role, rel, fi.Size()}] {
		return s.spaceErr
	}
	return nil
}

func (s *importStage) cleanup() {
	if s.dir != "" {
		_ = os.RemoveAll(s.dir)
		s.dir = ""
	}
}

func (s *importStage) stagedPath(i int) string {
	return filepath.Join(s.dir, strconv.Itoa(i))
}

func (s *importStage) add(ctx context.Context, role, rel, src string) error {
	if s.destinations == nil {
		s.destinations = make(map[string]bool)
	}
	if s.destinations[rel] {
		return fmt.Errorf("duplicate member destination %q", rel)
	}
	s.destinations[rel] = true
	mem := store.FileMember{Role: role, RelativePath: rel}
	var err error
	if s.origin == store.OriginImportCopy && s.spaceErr == nil {
		mem.SHA256, mem.Size, err = stageCopyAndHash(ctx, src, s.stagedPath(len(s.members)))
		if errors.Is(err, download.ErrInsufficientDiskSpace) || errors.Is(err, syscall.ENOSPC) {
			// Release any earlier shards now. Hash the remaining sources
			// to see whether this is an idempotent reimport.
			s.spaceErr = err
			s.cleanup()
		}
	}
	if s.spaceErr != nil {
		if err := s.checkCopyCandidate(ctx, role, rel, src); err != nil {
			return err
		}
		mem.SHA256, mem.Size, err = hashFileCtx(ctx, src)
	}
	if s.origin == store.OriginImportSymlink {
		mem.SymlinkTarget = src
		var fi os.FileInfo
		mem.SHA256, fi, err = hashSymlinkTarget(ctx, src, nil)
		if err == nil {
			mem.Size = fi.Size()
			s.targets[rel] = fi
		}
	}
	if err != nil {
		return fmt.Errorf("hash %q: %w", rel, err)
	}
	s.members = append(s.members, mem)
	return nil
}

// checkTargets takes only a stat per link after waiting for publication
// locks. A fresh stat must never be substituted for the hashed identity.
func (s *importStage) checkTargets(ctx context.Context) error {
	if s.origin != store.OriginImportSymlink {
		return nil
	}
	for _, mem := range s.members {
		if err := ctx.Err(); err != nil {
			return err
		}
		fi, err := os.Stat(mem.SymlinkTarget)
		if err != nil {
			return fmt.Errorf("%w: target %q: %w", ErrSymlinkTargetChanged, mem.SymlinkTarget, err)
		}
		if !fileidentity.SameRegularFile(s.targets[mem.RelativePath], fi) {
			return fmt.Errorf("%w: target %q changed during import", ErrSymlinkTargetChanged, mem.SymlinkTarget)
		}
	}
	return nil
}

// materialize runs under the model lock once the set digest is known.
func (s *importStage) materialize(ctx context.Context, base string) error {
	dirs := make(map[string]bool)
	s.created = make(map[string]os.FileInfo)
	for i, mem := range s.members {
		if err := ctx.Err(); err != nil {
			return err
		}
		dest, err := managedMemberPath(base, mem.RelativePath)
		if err != nil {
			return err
		}
		dir := filepath.Dir(dest)
		if !dirs[dir] {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return fmt.Errorf("create %q: %w", dir, err)
			}
			dirs[dir] = true
		}
		exists, err := existingImportMember(ctx, dest, mem)
		if err != nil {
			return err
		}
		if exists {
			continue
		}
		if s.origin == store.OriginImportCopy {
			staged := s.stagedPath(i)
			// Record the inode while it is still in our private directory.
			fi, err := os.Lstat(staged)
			if err != nil {
				return fmt.Errorf("stat staged copy %s: %w", staged, err)
			}
			if err := os.Rename(staged, dest); err != nil {
				return fmt.Errorf("promote staged copy %s: %w", dest, err)
			}
			s.created[mem.RelativePath] = fi
			continue
		}
		if err := os.Symlink(mem.SymlinkTarget, dest); err != nil {
			return fmt.Errorf("create symlink %s: %w", dest, err)
		}
		fi, err := os.Lstat(dest)
		if err != nil {
			return fmt.Errorf("stat new member %s: %w", dest, err)
		}
		if fi.Mode()&os.ModeSymlink == 0 {
			return fmt.Errorf("managed link %s was replaced during import", dest)
		}
		if target, err := os.Readlink(dest); err != nil || target != mem.SymlinkTarget {
			return fmt.Errorf("%w: managed link %s changed during import", ErrSymlinkTargetChanged, dest)
		}
		s.created[mem.RelativePath] = fi
	}
	for dir := range dirs {
		if err := fsyncDir(dir); err != nil {
			return err
		}
	}
	return nil
}

// An earlier import may already have placed an identical file. Reuse it
// without taking ownership of it for rollback.
func existingImportMember(ctx context.Context, dest string, mem store.FileMember) (bool, error) {
	fi, err := os.Lstat(dest)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("stat %s: %w", dest, err)
	}
	if mem.SymlinkTarget != "" {
		if target, err := os.Readlink(dest); err == nil && target == mem.SymlinkTarget {
			return true, nil
		}
	} else if fi.Mode().IsRegular() && fi.Size() == mem.Size {
		sha, size, err := hashFileCtx(ctx, dest)
		if err != nil {
			return false, fmt.Errorf("hash existing %q: %w", dest, err)
		}
		if sha == mem.SHA256 && size == mem.Size {
			return true, nil
		}
	}
	return false, fmt.Errorf("managed path %s already exists with different content", dest)
}

// stageCopyAndHash streams src into dest (inside a staging directory on the
// target filesystem) using a 256 KiB buffer while computing its SHA-256 in
// the same pass, then fsyncs the staged file.
func stageCopyAndHash(ctx context.Context, src, dest string) (string, int64, error) {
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
	// The staging directory is created directly under the models root.
	// Measure its parent so diagnostics point to the persistent location.
	if err := download.CheckDiskSpace(filepath.Dir(dest), fi.Size()); err != nil {
		return "", 0, err
	}
	out, err := os.OpenFile(dest, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return "", 0, fmt.Errorf("modelstore: create staged file %s: %w", dest, err)
	}
	h := sha256.New()
	bufp := ioBufPool.Get().(*[]byte)
	defer ioBufPool.Put(bufp)
	buf := *bufp
	var total int64
	for {
		if err := ctx.Err(); err != nil {
			_ = out.Close()
			_ = os.Remove(dest)
			return "", 0, err
		}
		n, rerr := in.Read(buf)
		if n > 0 {
			if _, werr := out.Write(buf[:n]); werr != nil {
				_ = out.Close()
				_ = os.Remove(dest)
				return "", 0, fmt.Errorf("modelstore: write staged %s: %w", dest, werr)
			}
			_, _ = h.Write(buf[:n])
			total += int64(n)
		}
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				break
			}
			_ = out.Close()
			_ = os.Remove(dest)
			return "", 0, fmt.Errorf("modelstore: read %s: %w", src, rerr)
		}
	}
	if err := out.Sync(); err != nil {
		_ = out.Close()
		_ = os.Remove(dest)
		return "", 0, fmt.Errorf("modelstore: fsync staged %s: %w", dest, err)
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(dest)
		return "", 0, fmt.Errorf("modelstore: close staged %s: %w", dest, err)
	}
	return hex.EncodeToString(h.Sum(nil)), total, nil
}

// rollbackImport runs before the revision and publication locks are released.
// A failed directory fsync can follow a successful inventory rename. Re-read
// the inventory even after cancellation, and keep the files if in doubt.
func (m *Manager) rollbackImport(ctx context.Context, set store.ModelSet, created map[string]os.FileInfo) error {
	cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	doc, err := m.stores.ModelInventory().Read(cleanup)
	if err != nil {
		return err
	}
	if _, published := doc.Sets[set.SetDigest]; published {
		return nil
	}
	base, err := m.baseDirFor(set)
	if err != nil {
		return err
	}
	refs := otherMemberRefs(doc, set)
	var roots []string
	var failures []error
	for rel, original := range created {
		if refs[rel] > 0 {
			continue
		}
		path, err := managedMemberPath(base, rel)
		if err != nil {
			failures = append(failures, err)
			continue
		}
		current, err := os.Lstat(path)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			failures = append(failures, err)
			continue
		}
		if !os.SameFile(original, current) {
			continue
		}
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			failures = append(failures, err)
			continue
		}
		roots = append(roots, filepath.Dir(path))
	}
	m.pruneEmptyDirs(roots)
	return errors.Join(failures...)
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

// checkPublishedFiles checks the published owner before reuse. A managed
// copy needs a full hash. Link imports have already hashed each external
// target during staging, but the managed link can change independently.
func (m *Manager) checkPublishedFiles(ctx context.Context, set store.ModelSet) error {
	base, err := m.baseDirFor(set)
	if err != nil {
		return err
	}
	for _, mem := range set.Members {
		if err := ctx.Err(); err != nil {
			return err
		}
		if set.Origin == store.OriginImportSymlink {
			path, err := managedMemberPath(base, mem.RelativePath)
			if err != nil {
				return err
			}
			target, err := os.Readlink(path)
			if err != nil {
				return fmt.Errorf("modelstore: check existing link %q: %w", mem.RelativePath, err)
			}
			if target != mem.SymlinkTarget || !filepath.IsAbs(target) {
				return fmt.Errorf("%w: managed link %q no longer points to its imported target", ErrSymlinkTargetChanged, mem.RelativePath)
			}
			continue
		}
		path, fi, err := statManagedFile(base, mem.RelativePath)
		if err != nil {
			return fmt.Errorf("modelstore: check existing copy: %w", err)
		}
		if !fi.Mode().IsRegular() || fi.Size() != mem.Size {
			return fmt.Errorf("modelstore: existing copy of %q changed", mem.RelativePath)
		}
		sha, size, err := hashFileCtx(ctx, path)
		if err != nil {
			return fmt.Errorf("modelstore: verify existing copy: %w", err)
		}
		if sha != mem.SHA256 || size != mem.Size {
			return fmt.Errorf("modelstore: existing copy of %q changed", mem.RelativePath)
		}
	}
	return nil
}
