// Package modelstore implements the local model store (workstream 1F):
// model file-set transactions, locking, imports, lookup and removal on top
// of the frozen 1A JSON stores (ARCHITECTURE.md §3,
// docs/contracts/store-layout.md).
//
// A model is an immutable file set: source reference, resolved revision,
// selected quant, format and an ordered list of (role, relative path, size,
// SHA-256) member records. Sets are published by atomically rewriting
// modelInventory.json under its store lock (sibling temp file, fsync,
// rename, directory fsync); readers see only complete sets.
//
// Lock discipline (ARCHITECTURE.md §3):
//
//   - The modelInventory store lock is NEVER held across Hub queries, HTTP
//     downloads or GGUF hashing/parsing. Store transactions (Store.Read /
//     Store.Update) are short read-modify-write operations only.
//   - A per-model flock under <state>/locks/model-<sha256(org/repo@rev)>.lock
//     serializes mutations (Pull and Remove) of the same
//     "<org>/<repo>@<rev>" — including sets that share member files such as
//     an mmproj projector — and is released on every exit path.
//   - Multi-store updates go through store.Manager.LockMany in the canonical
//     order; this package only ever touches modelInventory (and, for lease
//     reconciliation before removal, engineInventory) one store at a time.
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
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Typed error classes. Callers classify failures with errors.Is.
var (
	// ErrModelNotFound marks a query that matches no published model set.
	ErrModelNotFound = errors.New("modelstore: model not found")
	// ErrAmbiguousModel marks a query that matches more than one model set
	// (an ambiguous digest prefix, alias or canonical reference). The caller
	// must ask for a more specific selection; the store never guesses.
	ErrAmbiguousModel = errors.New("modelstore: ambiguous model reference")
	// ErrModelSetActive marks a removal refused because a live process lease
	// references the set (ARCHITECTURE.md §3: "Reject removal of active
	// sets"). Neither state nor disk was touched when this is returned.
	ErrModelSetActive = errors.New("modelstore: model set is active")
	// ErrMissingTrustedDigest marks a remote weight or mmproj member whose
	// trusted expected SHA-256 could not be resolved (ARCHITECTURE.md §3
	// pull step 2: a Git object ID or generic HTTP ETag is not a SHA-256).
	ErrMissingTrustedDigest = errors.New("modelstore: missing trusted SHA-256 for remote member")
	// ErrSymlinkTargetChanged marks an import-symlink member whose external
	// target moved, changed or broke: the recorded size/SHA-256 no longer
	// match the target content (ARCHITECTURE.md §3: "Record its target,
	// revalidate changes before use").
	ErrSymlinkTargetChanged = errors.New("modelstore: symlink target changed")
	// ErrVerificationPending means a large imported file needs a full
	// recheck. No resolved paths are returned until that check passes.
	ErrVerificationPending = errors.New("modelstore: imported file verification pending")
	// ErrMemberMissing marks a member file that is not present on disk.
	ErrMemberMissing = errors.New("modelstore: member file missing")
)

// LocalOrg is the reserved local-namespace organization for imports
// (ARCHITECTURE.md §3: "Give local imports a reserved local namespace and
// content-based revision").
const LocalOrg = "local"

// VerifiedOriginLocalImport is the VerifiedOrigin recorded for imports.
// Imported hashes describe local content, never Hub authentication.
const VerifiedOriginLocalImport = "local-import"

// VerifiedOriginHubAPI is the VerifiedOrigin recorded for Hub pulls: sizes
// and digests came from Hub LFS metadata (tree LFS block or probe).
const VerifiedOriginHubAPI = "hf-api-lfs-metadata"

// DefaultMaxConcurrent is the default bounded concurrency for multi-member
// pulls and Hub metadata probes (matching config.Download.Concurrent).
const DefaultMaxConcurrent = 4

// Manager is the model store facade: it publishes and queries model file
// sets in modelInventory.json, performs the 6-step pull transaction, local
// imports, lease-safe removal and runtime member resolution.
//
// The resolver and download client are optional: nil selects offline-only
// operation (List/Lookup/Inspect/Touch/ResolveMembers/Import/Remove still
// work; Pull reports a typed configuration error).
type Manager struct {
	paths         config.Paths
	stores        *store.Manager
	resolver      *aliases.Resolver
	download      *download.Client
	maxConcurrent int
	verification  symlinkCacheView

	// OnVerification starts a large imported-file check. The optional
	// callback receives byte counts for this file, starting at zero.
	OnVerification func(reason string, total int64) func(done int64)
	// OnCacheWarning receives non-fatal verification cache diagnostics.
	// Neither callback exposes model paths or digests.
	OnCacheWarning func(reason string)
}

// NewManager builds the model store manager. stores must not be nil;
// resolver and download may be nil for offline-only operation.
func NewManager(paths config.Paths, stores *store.Manager, resolver *aliases.Resolver, dl *download.Client) *Manager {
	if stores == nil {
		panic("modelstore: NewManager requires a non-nil store.Manager")
	}
	return &Manager{
		paths:         paths,
		stores:        stores,
		resolver:      resolver,
		download:      dl,
		maxConcurrent: DefaultMaxConcurrent,
	}
}

// SetMaxConcurrent overrides the maximum concurrent member transfers and
// metadata probes used by Pull (values < 1 fall back to DefaultMaxConcurrent).
func (m *Manager) SetMaxConcurrent(n int) {
	if n < 1 {
		m.maxConcurrent = DefaultMaxConcurrent
		return
	}
	m.maxConcurrent = n
}

func (m *Manager) concurrency() int {
	if m.maxConcurrent < 1 {
		return DefaultMaxConcurrent
	}
	return m.maxConcurrent
}

// Paths returns the underlying XDG layout.
func (m *Manager) Paths() config.Paths { return m.paths }

// Stores returns the underlying 1A store manager.
func (m *Manager) Stores() *store.Manager { return m.stores }

// baseDirFor resolves a set's BaseDir (a "models/<org>/<repo>/<rev>" path
// relative to the data home, store-layout.md §3.3) to a validated absolute
// path guaranteed to be within the models directory.
//
// The "models/" prefix is stripped and the remainder resolved against
// ModelsDir() — NOT DataHome() — so a config.toml models_dir override
// independent of data_dir works end-to-end (with the default layout
// ModelsDir() == <data>/models, so the resolution is byte-identical and
// existing modelInventory.json sets keep working unchanged).
func (m *Manager) baseDirFor(set store.ModelSet) (string, error) {
	rel := set.BaseDir
	switch {
	case rel == "models":
		rel = ""
	case strings.HasPrefix(rel, "models/"):
		rel = strings.TrimPrefix(rel, "models/")
	default:
		return "", fmt.Errorf("modelstore: set %q has base_dir %q outside the models directory", set.SetDigest, set.BaseDir)
	}
	modelsDir := m.paths.ModelsDir()
	abs, err := managedDirectory(modelsDir, rel)
	if err != nil {
		return "", fmt.Errorf("modelstore: set %q base_dir %q: %w", set.SetDigest, set.BaseDir, err)
	}
	return abs, nil
}

// hasDefaultLink checks for a pre-override import link when the configured
// member is absent. This is read-only evidence, never an alternate root
// for writes or removal. Only accept the exact recorded absolute target.
func (m *Manager) hasDefaultLink(set store.ModelSet, mem store.FileMember) bool {
	if set.Origin != store.OriginImportSymlink || !filepath.IsAbs(mem.SymlinkTarget) || !strings.HasPrefix(set.BaseDir, "models/") ||
		m.paths.ModelsDir() == filepath.Join(m.paths.DataHome(), "models") {
		return false
	}
	base, err := managedDirectory(m.paths.DataHome(), set.BaseDir)
	if err != nil {
		return false
	}
	path, err := managedMemberPath(base, mem.RelativePath)
	if err != nil {
		return false
	}
	target, err := os.Readlink(path)
	return err == nil && target == mem.SymlinkTarget
}

// managedDirectory allows a configured storage root to be a symlink, but
// inventory paths below it must have a unique physical directory. Even a
// link within the root could redirect removal to a different revision.
func managedDirectory(root, rel string) (string, error) {
	dir := root
	if rel == "" || rel == "." {
		return dir, nil
	}
	for _, part := range strings.Split(filepath.ToSlash(rel), "/") {
		if err := config.ValidateSegment(part); err != nil {
			return "", fmt.Errorf("%w: %w", config.ErrPathEscape, err)
		}
		dir = filepath.Join(dir, part)
		fi, err := os.Lstat(dir)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", fmt.Errorf("modelstore: check directory %q: %w", dir, err)
		}
		if !fi.IsDir() {
			return "", fmt.Errorf("%w: expected managed directory at %q", config.ErrPathEscape, dir)
		}
	}
	return dir, nil
}

// statManagedFile shares the same path rules across inspection, launch,
// pinned pulls and copy reuse. Only explicit link imports may follow links.
func statManagedFile(base, rel string) (string, os.FileInfo, error) {
	path, err := managedMemberPath(base, rel)
	if err != nil {
		return "", nil, err
	}
	fi, err := os.Lstat(path)
	if err == nil && fi.Mode()&os.ModeSymlink != 0 {
		return path, nil, fmt.Errorf("%w: managed file %q is a symlink", config.ErrPathEscape, rel)
	}
	return path, fi, err
}

// hashFileCtx SHA-256 hashes the ENTIRE regular file at path with a 256 KiB
// read buffer while checking ctx cancellation between chunks.
func hashFileCtx(ctx context.Context, path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer func() { _ = f.Close() }()
	return hashOpenFileCtx(ctx, f)
}

var ioBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 256*1024)
		return &b
	},
}

func hashOpenFileCtx(ctx context.Context, f *os.File) (string, int64, error) {
	return hashOpenFileProgress(ctx, f, nil)
}

func hashOpenFileProgress(ctx context.Context, f *os.File, progress func(int64)) (string, int64, error) {
	last := time.Now()
	h := sha256.New()
	bufp := ioBufPool.Get().(*[]byte)
	defer ioBufPool.Put(bufp)
	buf := *bufp
	var total int64
	for {
		if err := ctx.Err(); err != nil {
			return "", 0, err
		}
		n, rerr := f.Read(buf)
		if n > 0 {
			_, _ = h.Write(buf[:n])
			total += int64(n)
			if progress != nil && time.Since(last) >= 2*time.Second {
				progress(total)
				last = time.Now()
			}
		}
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				break
			}
			return "", 0, rerr
		}
	}
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return hex.EncodeToString(sum[:]), total, nil
}

// isSHA256Hex reports whether s is exactly 64 lowercase hex characters.
func isSHA256Hex(s string) bool { return isHexN(s, 64) }

// isHexN reports whether s is exactly n lowercase hex characters.
func isHexN(s string, n int) bool {
	if len(s) != n {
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

// nowRFC3339 returns the current UTC time in RFC3339 form (store timestamps).
func nowRFC3339() string { return time.Now().UTC().Format(time.RFC3339) }
