// Package installer implements the verified engine installer (workstream
// 1H; ARCHITECTURE.md §6 "Trust and installation sequence" steps 4–5):
// safe bounded extraction of signed registry archives, immutable verified
// installs under engines/<name>/<variant>/<version>/<sha>/, and the
// update/promote/pin/rollback/prune lifecycle with revocation enforcement.
//
// Extraction security rules (ARCHITECTURE.md §6 step 4: "Bound expansion,
// reject escaping paths, links and unexpected entries"):
//
//   - ONLY regular files and directories are written by default. Symlinks,
//     hardlinks, device nodes, FIFOs and sockets are rejected before
//     anything is written. The single documented exception is
//     ExtractLimits.AllowInRootSymlinks (owner-approved Option 1
//     amendment): official upstream release archives (linkage
//     "prebuilt-upstream") legitimately contain RELATIVE symlinks that
//     resolve strictly inside the extraction root; those are honored,
//     while absolute, escaping, hardlink, device, FIFO and socket entries
//     stay rejected.
//   - Absolute paths, ".." traversal, NUL bytes, backslashes and duplicate
//     destination paths are rejected; every target path is verified with
//     config.EnsureWithinRoot.
//   - Expansion is bounded by ExtractLimits (total bytes, entry count and
//     per-file bytes), enforced with io.LimitReader while copying so a
//     decompression bomb fails immediately instead of filling the disk.
package installer

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"

	"github.com/klauspost/compress/zstd"

	"github.com/mavericm1/llm-manager/internal/config"
)

const extractBufSize = 256 << 10

var (
	extractCopyBufPool = sync.Pool{
		New: func() any {
			b := make([]byte, extractBufSize)
			return &b
		},
	}
	extractReaderPool = sync.Pool{
		New: func() any {
			return bufio.NewReaderSize(nil, extractBufSize)
		},
	}
)

// writerOnly and readerOnly hide *os.File's io.ReaderFrom / io.WriterTo so
// io.CopyBuffer actually uses the supplied 256 KiB pooled buffer when the
// opposite endpoint is a non-file stream (tar/zip reader or sha256.Hash).
type (
	writerOnly struct{ io.Writer }
	readerOnly struct{ io.Reader }
)

func getBufferedReader(r io.Reader) (*bufio.Reader, func()) {
	br := extractReaderPool.Get().(*bufio.Reader)
	br.Reset(r)
	return br, func() {
		br.Reset(nil)
		extractReaderPool.Put(br)
	}
}

// Archive formats supported by the registry (registry-schema.md §4.4).
// "tar.xz" is in the registry vocabulary but is NOT an installable format
// here: v1 packaging uses tar.zst or the uncompressed "tar"
// (ARCHITECTURE.md §6).
const (
	FormatTar    = "tar"
	FormatTarZst = "tar.zst"
	FormatTarGz  = "tar.gz"
	FormatZip    = "zip"
	FormatRaw    = "raw"
)

// Default extraction bounds (ARCHITECTURE.md §6: 2 GiB per release asset).
const (
	DefaultMaxTotalBytes = int64(2) << 30 // 2 GiB
	DefaultMaxFileBytes  = int64(2) << 30 // 2 GiB
	DefaultMaxEntries    = 4096
)

// maxSymlinkTargetBytes bounds a symlink link target read out of a zip
// entry (the target is stored as the entry content). Real link targets are
// short paths; the bound only exists so a hostile entry cannot stream
// unbounded data.
const maxSymlinkTargetBytes = 4096

// O_NOFOLLOW so extraction never writes THROUGH a pre-existing symlink
// inside the staging directory (defense in depth on top of entry
// validation).
const syscallONoFollow = syscall.O_NOFOLLOW

// ExtractLimits bounds archive expansion so a hostile or corrupt archive
// fails fast instead of exhausting disk or memory.
type ExtractLimits struct {
	// MaxTotalBytes is the maximum total uncompressed bytes written.
	// Zero or negative selects DefaultMaxTotalBytes (2 GiB).
	MaxTotalBytes int64
	// MaxEntries is the maximum number of entries (files + directories).
	// Zero or negative selects DefaultMaxEntries (4096).
	MaxEntries int
	// MaxFileBytes is the maximum size of a single extracted file.
	// Zero or negative selects DefaultMaxFileBytes (2 GiB).
	MaxFileBytes int64
	// AllowInRootSymlinks permits tar/zip symlinks whose link target is a
	// non-empty RELATIVE name (no NUL bytes, no backslashes) that resolves
	// strictly inside the destination root (owner-approved Option 1
	// amendment for prebuilt-upstream artifacts: official upstream release
	// archives contain in-root symlinks such as libggml.so →
	// libggml.so.0). Absolute symlinks, symlinks escaping the destination
	// root, hardlinks, device nodes, FIFOs and sockets remain rejected in
	// every case. The default false keeps the historical strict rule:
	// only regular files and directories are written.
	AllowInRootSymlinks bool
}

// withDefaults returns the limits with non-positive fields replaced by the
// documented defaults.
func (l ExtractLimits) withDefaults() ExtractLimits {
	if l.MaxTotalBytes <= 0 {
		l.MaxTotalBytes = DefaultMaxTotalBytes
	}
	if l.MaxFileBytes <= 0 {
		l.MaxFileBytes = DefaultMaxFileBytes
	}
	if l.MaxEntries <= 0 {
		l.MaxEntries = DefaultMaxEntries
	}
	return l
}

var (
	// ErrUnsafeEntry marks an archive entry that violates the extraction
	// rules: absolute paths, traversal, NUL bytes, backslashes, duplicates,
	// or any non-regular/non-directory entry (symlink, hardlink, device,
	// FIFO, socket).
	ErrUnsafeEntry = errors.New("installer: unsafe archive entry")
	// ErrLimitsExceeded marks an archive whose expansion exceeds the
	// configured ExtractLimits (decompression-bomb protection).
	ErrLimitsExceeded = errors.New("installer: extraction limits exceeded")
)

// Extract safely extracts a verified registry archive into destDir.
//
// format is one of FormatTar, FormatTarZst, FormatTarGz, FormatZip or
// FormatRaw. For FormatRaw, rawTargetName is the safe relative file name
// the bare executable is copied to inside destDir (registry-schema.md §4.4: for
// "raw" it equals the executable name); the copy is made executable with
// mode 0755. For archives, only regular files and directories are written;
// every entry is validated BEFORE anything is written, and expansion is
// bounded by limits.
func Extract(ctx context.Context, format, archivePath, destDir, rawTargetName string, limits ExtractLimits) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	limits = limits.withDefaults()
	fi, err := os.Stat(archivePath)
	if err != nil {
		return fmt.Errorf("installer: stat archive %s: %w", archivePath, err)
	}
	if fi.IsDir() {
		return fmt.Errorf("installer: %s is a directory, not an archive", archivePath)
	}
	if fi.Size() > limits.MaxTotalBytes {
		return fmt.Errorf("%w: archive %s is %d bytes, above MaxTotalBytes %d", ErrLimitsExceeded, archivePath, fi.Size(), limits.MaxTotalBytes)
	}

	switch format {
	case FormatTar:
		f, err := os.Open(archivePath)
		if err != nil {
			return fmt.Errorf("installer: open %s: %w", archivePath, err)
		}
		defer func() { _ = f.Close() }()
		br, releaseBR := getBufferedReader(f)
		defer releaseBR()
		return extractTar(ctx, tar.NewReader(br), destDir, limits)
	case FormatTarZst:
		f, err := os.Open(archivePath)
		if err != nil {
			return fmt.Errorf("installer: open %s: %w", archivePath, err)
		}
		defer func() { _ = f.Close() }()
		br, releaseBR := getBufferedReader(f)
		defer releaseBR()
		// Single-goroutine decoder avoids allocating GOMAXPROCS decode windows
		// while releasing the window immediately on Close (no pool retention).
		zr, err := zstd.NewReader(br, zstd.WithDecoderConcurrency(1))
		if err != nil {
			return fmt.Errorf("installer: zstd reader for %s: %w", archivePath, err)
		}
		defer zr.Close()
		return extractTar(ctx, tar.NewReader(zr), destDir, limits)
	case FormatTarGz:
		f, err := os.Open(archivePath)
		if err != nil {
			return fmt.Errorf("installer: open %s: %w", archivePath, err)
		}
		defer func() { _ = f.Close() }()
		br, releaseBR := getBufferedReader(f)
		defer releaseBR()
		gz, err := gzip.NewReader(br)
		if err != nil {
			return fmt.Errorf("installer: gzip reader for %s: %w", archivePath, err)
		}
		defer func() { _ = gz.Close() }()
		return extractTar(ctx, tar.NewReader(gz), destDir, limits)
	case FormatZip:
		return extractZip(ctx, archivePath, destDir, limits)
	case FormatRaw:
		return extractRaw(archivePath, destDir, rawTargetName, limits)
	default:
		return fmt.Errorf("installer: unsupported archive format %q", format)
	}
}

// extractTar extracts a tar stream (already decompressed) into destDir.
func extractTar(ctx context.Context, tr *tar.Reader, destDir string, limits ExtractLimits) error {
	st := &extractState{destDir: destDir, limits: limits, seen: map[string]bool{}}
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		hdr, err := tr.Next()
		if err != nil {
			if errors.Is(err, io.EOF) {
				if limits.AllowInRootSymlinks {
					return verifyExtractedSymlinks(destDir)
				}
				return nil
			}
			return fmt.Errorf("installer: read tar header: %w", err)
		}
		if st.count >= limits.MaxEntries {
			return fmt.Errorf("%w: archive has more than %d entries", ErrLimitsExceeded, limits.MaxEntries)
		}
		if hdr.FileInfo().IsDir() {
			// Owner-approved Option 1 amendment (2026-12-18): official
			// upstream release tarballs (mistral.rs v0.9.5 CUDA) carry a
			// bare "./" root-directory entry. It describes the extraction
			// root itself: skip it as a no-op WITHOUT writing anything —
			// the root's mode/ownership are NEVER taken from archive
			// metadata. Every other entry keeps the full validation
			// below; validateEntryPath still rejects any NON-directory
			// entry that resolves to the root.
			if isRootDirectoryEntry(hdr.Name) {
				st.count++
				continue
			}
			if err := st.makeDir(hdr.Name); err != nil {
				return err
			}
			st.count++
			continue
		}
		// Symlinks are honored ONLY when AllowInRootSymlinks is set, and
		// then only when the link target is relative and resolves strictly
		// inside the destination root (writeSymlink enforces both).
		if hdr.Typeflag == tar.TypeSymlink && limits.AllowInRootSymlinks {
			if err := st.writeSymlink(hdr.Name, hdr.Linkname); err != nil {
				return err
			}
			st.count++
			continue
		}
		// Everything else that is not a regular file (hardlinks,
		// character/block devices, FIFOs, sockets — and every symlink when
		// AllowInRootSymlinks is false) is rejected BEFORE anything is
		// written: only regular files and directories are allowed by
		// default (ARCHITECTURE.md §6 step 4).
		if hdr.Typeflag != tar.TypeReg {
			return fmt.Errorf("%w: tar entry %q has type %q (only regular files and directories are allowed)", ErrUnsafeEntry, hdr.Name, hdr.Typeflag)
		}
		if err := st.writeFile(hdr.Name, tr, hdr.Size); err != nil {
			return err
		}
		st.count++
	}
}

// extractZip extracts a zip archive into destDir.
func extractZip(ctx context.Context, archivePath, destDir string, limits ExtractLimits) error {
	zr, err := zip.OpenReader(archivePath)
	if err != nil {
		return fmt.Errorf("installer: open zip %s: %w", archivePath, err)
	}
	defer func() { _ = zr.Close() }()
	st := &extractState{destDir: destDir, limits: limits, seen: map[string]bool{}}
	for _, zf := range zr.File {
		if err := ctx.Err(); err != nil {
			return err
		}
		if st.count >= limits.MaxEntries {
			return fmt.Errorf("%w: archive has more than %d entries", ErrLimitsExceeded, limits.MaxEntries)
		}
		if zf.FileInfo().IsDir() {
			// Owner-approved Option 1 amendment (2026-12-18): a zip
			// directory entry describing the root itself ("./") is a
			// benign no-op, skipped without writing (same rationale as
			// the tar branch above).
			if isRootDirectoryEntry(zf.Name) {
				st.count++
				continue
			}
			if err := st.makeDir(zf.Name); err != nil {
				return err
			}
			st.count++
			continue
		}
		mode := zf.Mode()
		if mode&os.ModeSymlink != 0 {
			if !limits.AllowInRootSymlinks {
				return fmt.Errorf("%w: zip entry %q is a symlink", ErrUnsafeEntry, zf.Name)
			}
			// A zip symlink stores its (relative) target as the entry
			// content. Read it bounded, then apply the exact same
			// in-root validation as tar symlinks.
			rc, oerr := zf.Open()
			if oerr != nil {
				return fmt.Errorf("installer: open zip entry %q: %w", zf.Name, oerr)
			}
			target, rerr := io.ReadAll(io.LimitReader(rc, maxSymlinkTargetBytes+1))
			_ = rc.Close()
			if rerr != nil {
				return fmt.Errorf("installer: read zip symlink %q: %w", zf.Name, rerr)
			}
			if int64(len(target)) > maxSymlinkTargetBytes {
				return fmt.Errorf("%w: zip symlink %q target exceeds %d bytes", ErrUnsafeEntry, zf.Name, maxSymlinkTargetBytes)
			}
			if err := st.writeSymlink(zf.Name, string(target)); err != nil {
				return err
			}
			st.count++
			continue
		}
		if !mode.IsRegular() {
			return fmt.Errorf("%w: zip entry %q is not a regular file (mode %s)", ErrUnsafeEntry, zf.Name, mode)
		}
		if zf.UncompressedSize64 > uint64(limits.MaxFileBytes) {
			return fmt.Errorf("%w: zip entry %q declares %d bytes, above MaxFileBytes %d", ErrLimitsExceeded, zf.Name, zf.UncompressedSize64, limits.MaxFileBytes)
		}
		rc, err := zf.Open()
		if err != nil {
			return fmt.Errorf("installer: open zip entry %q: %w", zf.Name, err)
		}
		err = st.writeFile(zf.Name, io.LimitReader(rc, int64(zf.UncompressedSize64)+1), int64(zf.UncompressedSize64))
		_ = rc.Close()
		if err != nil {
			return err
		}
		st.count++
	}
	if limits.AllowInRootSymlinks {
		return verifyExtractedSymlinks(destDir)
	}
	return nil
}

// extractRaw copies the bare executable asset into destDir with mode 0755
// (registry-schema.md §4.4: "raw" means the asset is the bare executable).
func extractRaw(archivePath, destDir, rawTargetName string, limits ExtractLimits) error {
	rel, err := validateEntryPath(rawTargetName)
	if err != nil {
		return fmt.Errorf("installer: raw target name: %w", err)
	}
	target, err := config.EnsureWithinRoot(destDir, filepath.Join(destDir, rel))
	if err != nil {
		return fmt.Errorf("%w: raw target %q: %w", ErrUnsafeEntry, rawTargetName, err)
	}
	src, err := os.Open(archivePath)
	if err != nil {
		return fmt.Errorf("installer: open raw asset %s: %w", archivePath, err)
	}
	defer func() { _ = src.Close() }()
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return fmt.Errorf("installer: create dir %s: %w", filepath.Dir(target), err)
	}
	dst, err := os.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_TRUNC|syscallONoFollow, 0o755)
	if err != nil {
		return fmt.Errorf("installer: create raw target %s: %w", target, err)
	}
	defer func() { _ = dst.Close() }()
	n, err := io.Copy(dst, io.LimitReader(src, limits.MaxFileBytes+1))
	if err != nil {
		return fmt.Errorf("installer: copy raw asset: %w", err)
	}
	if n > limits.MaxFileBytes {
		return fmt.Errorf("%w: raw asset is larger than MaxFileBytes %d", ErrLimitsExceeded, limits.MaxFileBytes)
	}
	if err := dst.Chmod(0o755); err != nil {
		return fmt.Errorf("installer: chmod %s: %w", target, err)
	}
	return nil
}

// extractState carries per-extraction bookkeeping: the destination root,
// the limits and the set of already-written destination paths (duplicates
// are rejected).
type extractState struct {
	destDir string
	limits  ExtractLimits
	seen    map[string]bool
	count   int
	written int64
}

// validateTarget validates one entry name and resolves it to an absolute
// path inside destDir, rejecting symlink parent traversal and duplicates.
func (s *extractState) validateTarget(name string) (string, error) {
	rel, err := validateEntryPath(name)
	if err != nil {
		return "", err
	}
	if err := ensureNoSymlinkParents(s.destDir, rel, name); err != nil {
		return "", err
	}
	target, err := config.EnsureWithinRoot(s.destDir, filepath.Join(s.destDir, rel))
	if err != nil {
		return "", fmt.Errorf("%w: entry %q escapes destination root: %w", ErrUnsafeEntry, name, err)
	}
	if s.seen[rel] {
		return "", fmt.Errorf("%w: duplicate destination path %q", ErrUnsafeEntry, rel)
	}
	s.seen[rel] = true
	return target, nil
}

// isRootDirectoryEntry reports whether name describes the destination
// root directory itself ("." or "./" and equivalent Clean spellings).
// Owner-approved Option 1 amendment (2026-12-18): such a DIRECTORY entry
// is a benign no-op carried by official upstream release tarballs
// (mistral.rs v0.9.5 CUDA ships "./" and "./lib/"); callers skip it
// without writing anything, so the root's mode/ownership are never taken
// from archive metadata. The empty name is NOT a root entry (it stays a
// hard rejection everywhere). Non-directory entries with this shape are
// unaffected here and stay rejected by validateEntryPath.
func isRootDirectoryEntry(name string) bool {
	if name == "" || strings.Contains(name, "..") {
		return false
	}
	return filepath.Clean(name) == "."
}

// validateEntryPath is the path-shape half of the entry validation: the
// name must be a relative path made of safe components (no "..", no
// absolute prefix, no NUL, no backslash, no whitespace/control characters)
// and must resolve within destDir. It returns the clean relative path.
func validateEntryPath(name string) (string, error) {
	if name == "" {
		return "", fmt.Errorf("%w: empty entry name", ErrUnsafeEntry)
	}
	if strings.Contains(name, "\x00") {
		return "", fmt.Errorf("%w: entry %q contains a NUL byte", ErrUnsafeEntry, name)
	}
	if strings.Contains(name, `\`) {
		return "", fmt.Errorf("%w: entry %q contains a backslash", ErrUnsafeEntry, name)
	}
	if filepath.IsAbs(name) || strings.HasPrefix(name, "/") {
		return "", fmt.Errorf("%w: entry %q is an absolute path", ErrUnsafeEntry, name)
	}
	// Reject traversal components before Clean: filepath.Clean alone
	// silently collapses "a/../b" into "b".
	for seg := range strings.SplitSeq(name, "/") {
		if seg == ".." {
			return "", fmt.Errorf("%w: entry %q contains traversal", ErrUnsafeEntry, name)
		}
	}
	cleaned := filepath.Clean(name)
	for seg := range strings.SplitSeq(cleaned, string(os.PathSeparator)) {
		if seg == ".." {
			return "", fmt.Errorf("%w: entry %q contains traversal", ErrUnsafeEntry, name)
		}
		if seg == "" || seg == "." {
			continue // trailing separators and "./" prefixes are harmless
		}
		if err := config.ValidateSegment(seg); err != nil {
			return "", fmt.Errorf("%w: entry %q: %w", ErrUnsafeEntry, name, err)
		}
	}
	if cleaned == "." || cleaned == "" {
		return "", fmt.Errorf("%w: entry %q resolves to the destination root", ErrUnsafeEntry, name)
	}
	return cleaned, nil
}

// makeDir creates a validated directory inside destDir.
func (s *extractState) makeDir(name string) error {
	target, err := s.validateTarget(name)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(target, 0o755); err != nil {
		return fmt.Errorf("installer: create directory %s: %w", target, err)
	}
	return nil
}

// writeFile copies one bounded stream into a validated destination file,
// enforcing MaxFileBytes per file and MaxTotalBytes cumulatively. The
// caller's reader is already limit-wrapped, so a decompression bomb fails
// immediately instead of filling the disk.
func (s *extractState) writeFile(name string, r io.Reader, declaredSize int64) error {
	target, err := s.validateTarget(name)
	if err != nil {
		return err
	}
	if declaredSize > s.limits.MaxFileBytes {
		return fmt.Errorf("%w: entry %q declares %d bytes, above MaxFileBytes %d", ErrLimitsExceeded, name, declaredSize, s.limits.MaxFileBytes)
	}
	remaining := s.limits.MaxTotalBytes - s.written
	if remaining <= 0 {
		return fmt.Errorf("%w: cumulative expansion would exceed MaxTotalBytes %d", ErrLimitsExceeded, s.limits.MaxTotalBytes)
	}
	bound := s.limits.MaxFileBytes
	if remaining < bound {
		bound = remaining
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return fmt.Errorf("installer: create parent directory %s: %w", filepath.Dir(target), err)
	}
	dst, err := os.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_TRUNC|syscallONoFollow, 0o644)
	if err != nil {
		return fmt.Errorf("installer: create %s: %w", target, err)
	}
	defer func() { _ = dst.Close() }()
	bufp := extractCopyBufPool.Get().(*[]byte)
	n, err := io.CopyBuffer(writerOnly{dst}, io.LimitReader(r, bound+1), *bufp)
	extractCopyBufPool.Put(bufp)
	if err != nil {
		_ = dst.Close()
		_ = os.Remove(target)
		return fmt.Errorf("installer: write %s: %w", target, err)
	}
	if n > bound {
		_ = dst.Close()
		_ = os.Remove(target)
		return fmt.Errorf("%w: entry %q exceeds its byte bound (%d)", ErrLimitsExceeded, name, bound)
	}
	s.written += n
	return nil
}

// writeSymlink creates one validated symlink inside destDir. It is only
// reachable when ExtractLimits.AllowInRootSymlinks is set (the callers
// gate on it). The link target must be a non-empty RELATIVE name without
// NUL bytes or backslashes, and resolving linkname step-by-step from the
// symlink's parent must remain strictly inside destDir (never leaving
// destDir at any intermediate step or targeting destDir itself).
func (s *extractState) writeSymlink(name, linkname string) error {
	if linkname == "" {
		return fmt.Errorf("%w: symlink %q has an empty link target", ErrUnsafeEntry, name)
	}
	if strings.Contains(linkname, "\x00") {
		return fmt.Errorf("%w: symlink %q link target contains a NUL byte", ErrUnsafeEntry, name)
	}
	if strings.Contains(linkname, `\`) {
		return fmt.Errorf("%w: symlink %q link target contains a backslash", ErrUnsafeEntry, name)
	}
	if filepath.IsAbs(linkname) || strings.HasPrefix(linkname, "/") {
		return fmt.Errorf("%w: symlink %q has an absolute link target %q", ErrUnsafeEntry, name, linkname)
	}
	target, err := s.validateTarget(name)
	if err != nil {
		return err
	}
	cleanDest := filepath.Clean(s.destDir)
	resolved := filepath.Clean(filepath.Join(filepath.Dir(target), linkname))
	if resolved == cleanDest {
		return fmt.Errorf("%w: symlink %q targets the destination root itself", ErrUnsafeEntry, name)
	}
	if _, err := config.EnsureWithinRoot(s.destDir, resolved); err != nil {
		return fmt.Errorf("%w: symlink %q target %q escapes the destination root: %w", ErrUnsafeEntry, name, linkname, err)
	}
	realRoot, err := canonicalRoot(s.destDir)
	if err != nil {
		return err
	}
	relLinkDir, err := filepath.Rel(cleanDest, filepath.Dir(target))
	if err != nil {
		return fmt.Errorf("%w: symlink %q escapes destination root: %w", ErrUnsafeEntry, name, err)
	}
	if err := verifySymlinkTarget(realRoot, filepath.Join(realRoot, relLinkDir), linkname, name); err != nil {
		return err
	}
	// Standalone CPython archives may start with a link and omit parent entries.
	if err := os.MkdirAll(filepath.Dir(target), 0755); err != nil {
		return fmt.Errorf("installer: create symlink parent: %w", err)
	}
	if err := os.Symlink(linkname, target); err != nil {
		return fmt.Errorf("installer: create symlink %s: %w", target, err)
	}
	return nil
}

// ensureNoSymlinkParents rejects any entry whose existing parent directories
// inside destDir traverse a symlink (or non-directory). Combined with
// O_NOFOLLOW on file creation, this guarantees every clean relative path
// addresses a unique physical location inside destDir.
func ensureNoSymlinkParents(destDir, rel, entryName string) error {
	parent := filepath.Dir(rel)
	if parent == "." || parent == "" {
		return nil
	}
	cur := filepath.Clean(destDir)
	for seg := range strings.SplitSeq(parent, string(os.PathSeparator)) {
		if seg == "" || seg == "." {
			continue
		}
		cur = filepath.Join(cur, seg)
		info, err := os.Lstat(cur)
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("installer: inspect parent %q of %q: %w", cur, entryName, err)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: entry %q traverses symlink parent %q", ErrUnsafeEntry, entryName, seg)
		}
		if !info.IsDir() {
			return fmt.Errorf("%w: entry %q parent %q is not a directory", ErrUnsafeEntry, entryName, seg)
		}
	}
	return nil
}

func canonicalRoot(root string) (string, error) {
	cleanRoot := filepath.Clean(root)
	realRoot, err := filepath.EvalSymlinks(cleanRoot)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cleanRoot, nil
		}
		return "", fmt.Errorf("installer: resolve root %q: %w", cleanRoot, err)
	}
	return realRoot, nil
}

func isWithinRoot(root, candidate string) bool {
	return candidate == root || strings.HasPrefix(candidate, root+string(os.PathSeparator))
}

// verifyExtractedSymlinks walks root without following symlinks and ensures
// every symlink resolves strictly inside root (catching reverse-order symlink
// chains and post-flattening escapes).
func verifyExtractedSymlinks(root string) error {
	realRoot, err := canonicalRoot(root)
	if err != nil {
		return err
	}
	return filepath.WalkDir(realRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.Type()&os.ModeSymlink == 0 {
			return nil
		}
		linkname, err := os.Readlink(path)
		if err != nil {
			return fmt.Errorf("installer: read symlink %q: %w", path, err)
		}
		rel, err := filepath.Rel(realRoot, path)
		if err != nil {
			rel = path
		}
		return verifySymlinkTarget(realRoot, filepath.Dir(path), linkname, rel)
	})
}

// verifySymlinkTarget walks linkname component-by-component starting from
// linkDir under realRoot, expanding existing symlinks up to maxSymlinkHops
// and rejecting any intermediate or final escape outside realRoot.
func verifySymlinkTarget(realRoot, linkDir, linkname, label string) error {
	if linkname == "" {
		return fmt.Errorf("%w: symlink %q has an empty link target", ErrUnsafeEntry, label)
	}
	if strings.Contains(linkname, "\x00") {
		return fmt.Errorf("%w: symlink %q link target contains a NUL byte", ErrUnsafeEntry, label)
	}
	if strings.Contains(linkname, `\`) {
		return fmt.Errorf("%w: symlink %q link target contains a backslash", ErrUnsafeEntry, label)
	}
	if filepath.IsAbs(linkname) || strings.HasPrefix(linkname, "/") {
		return fmt.Errorf("%w: symlink %q has an absolute link target %q", ErrUnsafeEntry, label, linkname)
	}
	cur := filepath.Clean(linkDir)
	if !isWithinRoot(realRoot, cur) {
		return fmt.Errorf("%w: symlink %q parent %q escapes destination root", ErrUnsafeEntry, label, cur)
	}
	const maxSymlinkHops = 40
	parts := strings.Split(linkname, "/")
	hops := 0
	for len(parts) > 0 {
		seg := parts[0]
		parts = parts[1:]
		if seg == "" || seg == "." {
			continue
		}
		if seg == ".." {
			if cur == realRoot {
				return fmt.Errorf("%w: symlink %q target %q escapes the destination root", ErrUnsafeEntry, label, linkname)
			}
			cur = filepath.Dir(cur)
			if !isWithinRoot(realRoot, cur) {
				return fmt.Errorf("%w: symlink %q target %q escapes the destination root", ErrUnsafeEntry, label, linkname)
			}
			continue
		}
		next := filepath.Join(cur, seg)
		info, err := os.Lstat(next)
		if errors.Is(err, os.ErrNotExist) {
			cur = next
			continue
		}
		if err != nil {
			return fmt.Errorf("installer: inspect symlink target %q of %q: %w", next, label, err)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			hops++
			if hops > maxSymlinkHops {
				return fmt.Errorf("%w: symlink %q exceeds maximum link depth", ErrUnsafeEntry, label)
			}
			sub, err := os.Readlink(next)
			if err != nil {
				return fmt.Errorf("installer: read chained symlink %q: %w", next, err)
			}
			if sub == "" || strings.Contains(sub, "\x00") || strings.Contains(sub, `\`) || filepath.IsAbs(sub) || strings.HasPrefix(sub, "/") {
				return fmt.Errorf("%w: symlink %q chains through unsafe target %q", ErrUnsafeEntry, label, sub)
			}
			expanded := strings.Split(sub, "/")
			parts = append(expanded, parts...)
			continue
		}
		cur = next
	}
	if cur == realRoot || !isWithinRoot(realRoot, cur) {
		return fmt.Errorf("%w: symlink %q targets or escapes the destination root", ErrUnsafeEntry, label)
	}
	return nil
}

// ensureRegularExecutable validates that relExecPath inside root is a regular
// file (not a symlink or directory, and with no symlink parents) before making
// it executable.
func ensureRegularExecutable(root, relExecPath string) (string, error) {
	rel, err := validateEntryPath(relExecPath)
	if err != nil {
		return "", err
	}
	if err := ensureNoSymlinkParents(root, rel, relExecPath); err != nil {
		return "", err
	}
	execPath, err := config.EnsureWithinRoot(root, filepath.Join(root, filepath.FromSlash(rel)))
	if err != nil {
		return "", fmt.Errorf("%w: executable %q escapes root: %w", ErrUnsafeEntry, relExecPath, err)
	}
	info, err := os.Lstat(execPath)
	if err != nil {
		return "", fmt.Errorf("installer: stat executable %s: %w", execPath, err)
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%w: extracted executable %q is not a regular file (mode %s)", ErrUnsafeEntry, relExecPath, info.Mode())
	}
	if err := os.Chmod(execPath, 0o755); err != nil {
		return "", fmt.Errorf("installer: chmod %s: %w", execPath, err)
	}
	return execPath, nil
}
