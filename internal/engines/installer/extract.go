// Package installer implements the verified engine installer (workstream
// 1H; ARCHITECTURE.md §6 "Trust and installation sequence" steps 4–5):
// safe bounded extraction of signed registry archives, immutable verified
// installs under engines/<name>/<variant>/<version>/<sha>/, and the
// update/promote/pin/rollback/prune lifecycle with revocation enforcement.
//
// Extraction security rules (ARCHITECTURE.md §6 step 4: "Bound expansion,
// reject escaping paths, links and unexpected entries"):
//
//   - ONLY regular files and directories are written. Symlinks, hardlinks,
//     device nodes, FIFOs and sockets are rejected before anything is
//     written.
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
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/klauspost/compress/zstd"

	"github.com/llm-manager/llm-manager/internal/config"
)

// Archive formats supported by the registry (registry-schema.md §4.4).
// "tar.xz" is in the registry vocabulary but is NOT an installable format
// here: v1 packaging uses tar.zst (ARCHITECTURE.md §6).
const (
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
// format is one of FormatTarZst, FormatTarGz, FormatZip or FormatRaw. For
// FormatRaw, rawTargetName is the safe relative file name the bare
// executable is copied to inside destDir (registry-schema.md §4.4: for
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
	case FormatTarZst:
		f, err := os.Open(archivePath)
		if err != nil {
			return fmt.Errorf("installer: open %s: %w", archivePath, err)
		}
		defer func() { _ = f.Close() }()
		zr, err := zstd.NewReader(f)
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
		gz, err := gzip.NewReader(f)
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
				return nil
			}
			return fmt.Errorf("installer: read tar header: %w", err)
		}
		if st.count >= limits.MaxEntries {
			return fmt.Errorf("%w: archive has more than %d entries", ErrLimitsExceeded, limits.MaxEntries)
		}
		if hdr.FileInfo().IsDir() {
			if err := st.makeDir(hdr.Name); err != nil {
				return err
			}
			st.count++
			continue
		}
		// Everything that is not a regular file (symlinks, hardlinks,
		// character/block devices, FIFOs, sockets) is rejected BEFORE
		// anything is written: only regular files and directories are
		// allowed (ARCHITECTURE.md §6 step 4).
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
			if err := st.makeDir(zf.Name); err != nil {
				return err
			}
			st.count++
			continue
		}
		mode := zf.Mode()
		if mode&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: zip entry %q is a symlink", ErrUnsafeEntry, zf.Name)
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
// path inside destDir, rejecting duplicates.
func (s *extractState) validateTarget(name string) (string, error) {
	rel, err := validateEntryPath(name)
	if err != nil {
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
	// Clean first, but reject any traversal component explicitly: Clean
	// alone would silently collapse "a/../b" into "b".
	cleaned := filepath.Clean(name)
	for _, seg := range strings.Split(cleaned, string(os.PathSeparator)) {
		if seg == ".." {
			return "", fmt.Errorf("%w: entry %q contains traversal", ErrUnsafeEntry, name)
		}
	}
	for _, seg := range strings.Split(cleaned, string(os.PathSeparator)) {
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
	n, err := io.Copy(dst, io.LimitReader(r, bound+1))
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
