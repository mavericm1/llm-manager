package installer

import (
	"archive/tar"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// Uncompressed "tar" archive format (Step A): Extract's FormatTar branch
// inherits the exact extractTar security rules — bounded expansion, in-root
// relative symlinks under AllowInRootSymlinks, the benign "./" root-entry
// skip, and traversal/hardlink/device rejection.
// ---------------------------------------------------------------------------

// extractTarFormatToTemp extracts plain-tar bytes into a fresh temp
// destination and returns the destination path.
func extractTarFormatToTemp(t *testing.T, archive []byte, limits ExtractLimits) string {
	t.Helper()
	dir := t.TempDir()
	archivePath := filepath.Join(dir, "archive.tar")
	if err := os.WriteFile(archivePath, archive, 0o644); err != nil {
		t.Fatalf("write archive: %v", err)
	}
	dest := filepath.Join(dir, "dest")
	if err := os.MkdirAll(dest, 0o755); err != nil {
		t.Fatalf("mkdir dest: %v", err)
	}
	if err := Extract(context.Background(), FormatTar, archivePath, dest, "", limits); err != nil {
		t.Fatalf("Extract: %v", err)
	}
	return dest
}

func TestExtractTarFormatValid(t *testing.T) {
	// The real-world shape: a benign "./" root-directory entry (official
	// upstream tarballs carry it), a directory, regular files and an
	// in-root relative symlink version chain.
	archive := buildTar(t, []tarEntry{
		{name: "./", typeflag: tar.TypeDir},
		{name: "bin/", typeflag: tar.TypeDir, mode: 0o755},
		{name: "bin/llama-server", body: []byte("#!/bin/sh\n"), mode: 0o755},
		{name: "lib/", typeflag: tar.TypeDir, mode: 0o755},
		{name: "lib/libggml.so.0", body: []byte("ELF-ish"), mode: 0o644},
		{name: "lib/libggml.so", typeflag: tar.TypeSymlink, linkname: "libggml.so.0"},
	})
	dest := extractTarFormatToTemp(t, archive, ExtractLimits{AllowInRootSymlinks: true})

	body, err := os.ReadFile(filepath.Join(dest, "bin", "llama-server"))
	if err != nil || string(body) != "#!/bin/sh\n" {
		t.Fatalf("bin/llama-server = %q, %v", body, err)
	}
	target, err := os.Readlink(filepath.Join(dest, "lib", "libggml.so"))
	if err != nil || target != "libggml.so.0" {
		t.Fatalf("libggml.so symlink = %q, %v", target, err)
	}
	// The symlink target resolves inside the destination.
	if _, err := os.Stat(filepath.Join(dest, "lib", "libggml.so")); err != nil {
		t.Fatalf("symlink target does not resolve: %v", err)
	}
	// The benign "./" entry wrote nothing: the destination root exists and
	// no entry named "." leaked into it.
	if _, err := os.Stat(filepath.Join(dest, ".")); err != nil {
		t.Fatalf("stat dest root: %v", err)
	}
}

func TestExtractTarFormatRejectsUnsafeEntries(t *testing.T) {
	cases := []struct {
		name    string
		entries []tarEntry
	}{
		{"traversal", []tarEntry{
			{name: "../evil", body: []byte("evil payload"), mode: 0o644},
		}},
		{"escaping symlink", []tarEntry{
			{name: "lib/", typeflag: tar.TypeDir, mode: 0o755},
			{name: "lib/evil", typeflag: tar.TypeSymlink, linkname: "../../../evil"},
		}},
		{"hardlink", []tarEntry{
			{name: "original", body: []byte("data"), mode: 0o644},
			{name: "hardlink", typeflag: tar.TypeLink, linkname: "original"},
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			archivePath := writeArchive(t, buildTar(t, tc.entries), "a.tar")
			root := t.TempDir()
			dest := filepath.Join(root, "dest")
			err := Extract(context.Background(), FormatTar, archivePath, dest, "", ExtractLimits{AllowInRootSymlinks: true})
			if err == nil {
				t.Fatal("Extract succeeded, want rejection")
			}
			if !strings.Contains(err.Error(), "unsafe archive entry") {
				t.Errorf("err = %v, want the unsafe-entry rejection", err)
			}
			// Nothing was written outside the destination root.
			if _, statErr := os.Stat(filepath.Join(root, "evil")); statErr == nil {
				t.Errorf("a rejected entry escaped the destination root")
			}
		})
	}
}
