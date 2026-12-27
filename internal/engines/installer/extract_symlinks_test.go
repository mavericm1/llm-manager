package installer

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment: ExtractLimits.AllowInRootSymlinks
// honors RELATIVE symlinks that resolve strictly inside the destination
// root (official upstream release archives contain them), while absolute,
// escaping, hardlink, device, FIFO and socket entries stay rejected.
// ---------------------------------------------------------------------------

// extractToTemp extracts the given tar.gz bytes into a fresh temp
// destination and returns the destination path.
func extractTarGzToTemp(t *testing.T, archive []byte, limits ExtractLimits) string {
	t.Helper()
	dir := t.TempDir()
	archivePath := filepath.Join(dir, "archive.tar.gz")
	if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
		t.Fatalf("write archive: %v", err)
	}
	dest := filepath.Join(dir, "dest")
	if err := os.MkdirAll(dest, 0o755); err != nil {
		t.Fatalf("mkdir dest: %v", err)
	}
	if err := Extract(context.Background(), FormatTarGz, archivePath, dest, "", limits); err != nil {
		t.Fatalf("Extract: %v", err)
	}
	return dest
}

func TestExtractAllowInRootSymlinksTar(t *testing.T) {
	// A real-world shape: bin/llama-server plus an in-root relative
	// symlink lib/libggml.so -> libggml.so.0 (both regular files).
	archive := buildTarGz(t, []tarEntry{
		{name: "bin/", typeflag: tar.TypeDir, mode: 0o755},
		{name: "bin/llama-server", body: []byte("#!/bin/sh\n"), mode: 0o755},
		{name: "lib/", typeflag: tar.TypeDir, mode: 0o755},
		{name: "lib/libggml.so.0", body: []byte("ELF-ish"), mode: 0o644},
		{name: "lib/libggml.so", typeflag: tar.TypeSymlink, linkname: "libggml.so.0"},
		// A symlink resolving through a ".." component but staying inside
		// the root is also honored.
		{name: "bin/llama-cli", typeflag: tar.TypeSymlink, linkname: "../lib/libggml.so.0"},
	})
	dest := extractTarGzToTemp(t, archive, ExtractLimits{AllowInRootSymlinks: true})

	target, err := os.Readlink(filepath.Join(dest, "lib", "libggml.so"))
	if err != nil || target != "libggml.so.0" {
		t.Fatalf("libggml.so symlink = %q, %v", target, err)
	}
	target, err = os.Readlink(filepath.Join(dest, "bin", "llama-cli"))
	if err != nil || target != "../lib/libggml.so.0" {
		t.Fatalf("llama-cli symlink = %q, %v", target, err)
	}
	// The symlink targets resolve inside the destination.
	if _, err := os.Stat(filepath.Join(dest, "lib", "libggml.so")); err != nil {
		t.Fatalf("symlink target does not resolve: %v", err)
	}
}

func TestExtractSymlinksRejectedByDefault(t *testing.T) {
	// The default (AllowInRootSymlinks false) keeps the strict rule: an
	// in-root relative symlink is rejected like every other link.
	archive := buildTarGz(t, []tarEntry{
		{name: "lib/libggml.so.0", body: []byte("ELF-ish"), mode: 0o644},
		{name: "lib/libggml.so", typeflag: tar.TypeSymlink, linkname: "libggml.so.0"},
	})
	dir := t.TempDir()
	archivePath := filepath.Join(dir, "archive.tar.gz")
	if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
		t.Fatalf("write archive: %v", err)
	}
	dest := filepath.Join(dir, "dest")
	err := Extract(context.Background(), FormatTarGz, archivePath, dest, "", ExtractLimits{})
	if err == nil || !strings.Contains(err.Error(), "unsafe archive entry") {
		t.Fatalf("Extract err = %v, want the unsafe-entry rejection", err)
	}
}

func TestExtractAllowInRootSymlinksRejectsUnsafeTargets(t *testing.T) {
	cases := []struct {
		name     string
		linkname string
	}{
		{"absolute", "/etc/passwd"},
		{"escape parent", "../../etc/passwd"},
		{"escape sibling", "../outside"},
		{"destination root itself", "."},
		{"empty", ""},
		{"backslash", `a\b`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			archive := buildTarGz(t, []tarEntry{
				{name: "link", typeflag: tar.TypeSymlink, linkname: tc.linkname},
			})
			dir := t.TempDir()
			archivePath := filepath.Join(dir, "archive.tar.gz")
			if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
				t.Fatalf("write archive: %v", err)
			}
			dest := filepath.Join(dir, "dest")
			err := Extract(context.Background(), FormatTarGz, archivePath, dest, "", ExtractLimits{AllowInRootSymlinks: true})
			if err == nil {
				t.Fatalf("linkname %q: Extract succeeded, want rejection", tc.linkname)
			}
			if !strings.Contains(err.Error(), "unsafe archive entry") {
				t.Errorf("linkname %q: err = %v, want the unsafe-entry rejection", tc.linkname, err)
			}
		})
	}
}

func TestExtractAllowInRootSymlinksStillRejectsHardlinks(t *testing.T) {
	// Hardlinks stay rejected even with AllowInRootSymlinks: only regular
	// files, directories and in-root symlinks are writable.
	archive := buildTarGz(t, []tarEntry{
		{name: "original", body: []byte("data"), mode: 0o644},
		{name: "hardlink", typeflag: tar.TypeLink, linkname: "original"},
	})
	dir := t.TempDir()
	archivePath := filepath.Join(dir, "archive.tar.gz")
	if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
		t.Fatalf("write archive: %v", err)
	}
	dest := filepath.Join(dir, "dest")
	err := Extract(context.Background(), FormatTarGz, archivePath, dest, "", ExtractLimits{AllowInRootSymlinks: true})
	if err == nil || !strings.Contains(err.Error(), "unsafe archive entry") {
		t.Fatalf("Extract err = %v, want the unsafe-entry rejection", err)
	}
}

// buildZipWithSymlink builds a zip archive whose single entry is a symlink
// storing target as its content.
func buildZipWithSymlink(t *testing.T, name, target string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	hdr := &zip.FileHeader{Name: name, Method: zip.Deflate}
	hdr.SetMode(os.ModeSymlink | 0o777)
	w, err := zw.CreateHeader(hdr)
	if err != nil {
		t.Fatalf("zip create: %v", err)
	}
	if _, err := w.Write([]byte(target)); err != nil {
		t.Fatalf("zip write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}
	return buf.Bytes()
}

func TestExtractZipSymlinkInRoot(t *testing.T) {
	// A regular file plus an in-root symlink.
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	fhdr := &zip.FileHeader{Name: "lib/data.so", Method: zip.Deflate}
	fhdr.SetMode(0o644)
	w, err := zw.CreateHeader(fhdr)
	if err != nil {
		t.Fatalf("zip create: %v", err)
	}
	if _, err := w.Write([]byte("ELF-ish")); err != nil {
		t.Fatalf("zip write: %v", err)
	}
	shdr := &zip.FileHeader{Name: "lib/link.so", Method: zip.Deflate}
	shdr.SetMode(os.ModeSymlink | 0o777)
	sw, err := zw.CreateHeader(shdr)
	if err != nil {
		t.Fatalf("zip create symlink: %v", err)
	}
	if _, err := sw.Write([]byte("data.so")); err != nil {
		t.Fatalf("zip write symlink: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}

	dir := t.TempDir()
	archivePath := filepath.Join(dir, "archive.zip")
	if err := os.WriteFile(archivePath, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write archive: %v", err)
	}
	dest := filepath.Join(dir, "dest")

	// Allowed with the flag.
	if err := Extract(context.Background(), FormatZip, archivePath, dest, "", ExtractLimits{AllowInRootSymlinks: true}); err != nil {
		t.Fatalf("Extract: %v", err)
	}
	target, err := os.Readlink(filepath.Join(dest, "lib", "link.so"))
	if err != nil || target != "data.so" {
		t.Fatalf("zip symlink = %q, %v", target, err)
	}

	// Rejected without the flag (fresh destination).
	dest2 := filepath.Join(dir, "dest2")
	err = Extract(context.Background(), FormatZip, archivePath, dest2, "", ExtractLimits{})
	if err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("Extract err = %v, want the symlink rejection", err)
	}

	// An escaping zip symlink target is rejected even with the flag.
	esc := buildZipWithSymlink(t, "escape", "../../etc/passwd")
	escPath := filepath.Join(dir, "escape.zip")
	if err := os.WriteFile(escPath, esc, 0o644); err != nil {
		t.Fatalf("write archive: %v", err)
	}
	err = Extract(context.Background(), FormatZip, escPath, filepath.Join(dir, "dest3"), "", ExtractLimits{AllowInRootSymlinks: true})
	if err == nil || !strings.Contains(err.Error(), "unsafe archive entry") {
		t.Fatalf("escaping zip symlink err = %v, want the unsafe-entry rejection", err)
	}
}

func TestExtractRejectsSymlinkChainingAndDuplicateOverwrite(t *testing.T) {
	cases := []struct {
		name    string
		entries []tarEntry
	}{
		{
			name: "symlink parent chain escape",
			entries: []tarEntry{
				{name: "a/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "a/b/c/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "a/b/c/s1", typeflag: tar.TypeSymlink, linkname: "../.."},
				{name: "a/b/c/s1/s2", typeflag: tar.TypeSymlink, linkname: "../../.."},
			},
		},
		{
			name: "forward chained symlink escape in linkname",
			entries: []tarEntry{
				{name: "a/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "a/b/c/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "a/b/c/s1", typeflag: tar.TypeSymlink, linkname: "../.."},
				{name: "x", typeflag: tar.TypeSymlink, linkname: "a/b/c/s1/../../../etc/passwd"},
			},
		},
		{
			name: "reverse chained symlink escape in linkname",
			entries: []tarEntry{
				{name: "a/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "a/b/c/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "x", typeflag: tar.TypeSymlink, linkname: "a/b/c/s1/../../../etc/passwd"},
				{name: "a/b/c/s1", typeflag: tar.TypeSymlink, linkname: "../.."},
			},
		},
		{
			name: "symlink loop",
			entries: []tarEntry{
				{name: "a", typeflag: tar.TypeSymlink, linkname: "b"},
				{name: "b", typeflag: tar.TypeSymlink, linkname: "a"},
			},
		},
		{
			name: "duplicate overwrite through symlink parent",
			entries: []tarEntry{
				{name: "a/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "a/lib.so", body: []byte("original"), mode: 0o644},
				{name: "a/b/c/", typeflag: tar.TypeDir, mode: 0o755},
				{name: "a/b/c/s1", typeflag: tar.TypeSymlink, linkname: "../.."},
				{name: "a/b/c/s1/lib.so", body: []byte("overwritten"), mode: 0o644},
			},
		},
		{
			name: "embedded traversal collapsed by Clean",
			entries: []tarEntry{
				{name: "a/../b", body: []byte("data"), mode: 0o644},
			},
		},
		{
			name: "root-collapsing directory traversal",
			entries: []tarEntry{
				{name: "a/..", typeflag: tar.TypeDir, mode: 0o755},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			archive := buildTarGz(t, tc.entries)
			dir := t.TempDir()
			archivePath := filepath.Join(dir, "attack.tar.gz")
			if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
				t.Fatalf("write archive: %v", err)
			}
			dest := filepath.Join(dir, "dest")
			if err := os.MkdirAll(dest, 0o755); err != nil {
				t.Fatalf("mkdir dest: %v", err)
			}
			err := Extract(context.Background(), FormatTarGz, archivePath, dest, "", ExtractLimits{AllowInRootSymlinks: true})
			if !errors.Is(err, ErrUnsafeEntry) {
				t.Fatalf("Extract err = %v, want ErrUnsafeEntry", err)
			}
			if tc.name == "duplicate overwrite through symlink parent" {
				got, rerr := os.ReadFile(filepath.Join(dest, "a", "lib.so"))
				if rerr != nil || string(got) != "original" {
					t.Fatalf("a/lib.so = %q, %v; want untouched original", got, rerr)
				}
			}
		})
	}
}

func TestExtractCompanionRejectsFlattenedSymlinkEscape(t *testing.T) {
	dir := t.TempDir()
	staged := filepath.Join(dir, "staged")
	if err := os.MkdirAll(staged, 0o755); err != nil {
		t.Fatalf("mkdir staged: %v", err)
	}
	execPath := filepath.Join(staged, "llama-server")
	if err := os.WriteFile(execPath, []byte("bin"), 0o755); err != nil {
		t.Fatalf("write exec: %v", err)
	}
	// Inside tmp/, wrap/a/link -> ../.. resolves to tmp/wrap (inside tmp),
	// but after wrapper flattening it becomes staged/a/link -> ../.., escaping staged.
	archive := buildTarGz(t, []tarEntry{
		{name: "wrap/", typeflag: tar.TypeDir, mode: 0o755},
		{name: "wrap/a/", typeflag: tar.TypeDir, mode: 0o755},
		{name: "wrap/a/link", typeflag: tar.TypeSymlink, linkname: "../.."},
	})
	compPath := filepath.Join(dir, "companion.tar.gz")
	if err := os.WriteFile(compPath, archive, 0o644); err != nil {
		t.Fatalf("write companion: %v", err)
	}
	in := &Installer{}
	comp := store.CompanionArchive{ArchiveFormat: FormatTarGz, SHA256: "test"}
	err := in.extractCompanion(context.Background(), staged, execPath, 0, comp, compPath, ExtractLimits{AllowInRootSymlinks: true})
	if !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("extractCompanion err = %v, want ErrUnsafeEntry", err)
	}
}

func TestEnsureRegularExecutableRejectsSymlinkWithoutChmod(t *testing.T) {
	dir := t.TempDir()
	outside := filepath.Join(dir, "outside")
	if err := os.WriteFile(outside, []byte("secret"), 0o600); err != nil {
		t.Fatalf("write outside: %v", err)
	}
	root := filepath.Join(dir, "root")
	if err := os.MkdirAll(filepath.Join(root, "bin"), 0o755); err != nil {
		t.Fatalf("mkdir root: %v", err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "bin", "server")); err != nil {
		t.Fatalf("symlink: %v", err)
	}
	if _, err := ensureRegularExecutable(root, "bin/server"); !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("ensureRegularExecutable err = %v, want ErrUnsafeEntry", err)
	}
	info, err := os.Stat(outside)
	if err != nil {
		t.Fatalf("stat outside: %v", err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("outside mode changed to %o, want 0600", info.Mode().Perm())
	}
}
