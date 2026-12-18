package installer

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/klauspost/compress/zstd"
)

// ---------------------------------------------------------------------------
// Archive builders (test fixtures).
// ---------------------------------------------------------------------------

// tarEntry is one synthetic tar entry.
type tarEntry struct {
	name     string
	body     []byte
	typeflag byte // 0 / '0' = regular, tar.TypeSymlink, tar.TypeLink, ...
	linkname string
	mode     int64
}

// buildTar writes the entries into a tar stream.
func buildTar(t *testing.T, entries []tarEntry) []byte {
	t.Helper()
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	for _, e := range entries {
		hdr := &tar.Header{
			Name:     e.name,
			Mode:     e.mode,
			Typeflag: e.typeflag,
			Linkname: e.linkname,
		}
		if e.typeflag == 0 || e.typeflag == '0' {
			hdr.Typeflag = tar.TypeReg
			hdr.Size = int64(len(e.body))
		}
		if strings.HasSuffix(e.name, "/") {
			hdr.Typeflag = tar.TypeDir
			hdr.Size = 0
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatalf("tar WriteHeader: %v", err)
		}
		if len(e.body) > 0 {
			if _, err := tw.Write(e.body); err != nil {
				t.Fatalf("tar Write: %v", err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("tar Close: %v", err)
	}
	return buf.Bytes()
}

// buildTarZst compresses a tar stream with zstd.
func buildTarZst(t *testing.T, entries []tarEntry) []byte {
	t.Helper()
	raw := buildTar(t, entries)
	var buf bytes.Buffer
	zw, err := zstd.NewWriter(&buf)
	if err != nil {
		t.Fatalf("zstd NewWriter: %v", err)
	}
	if _, err := zw.Write(raw); err != nil {
		t.Fatalf("zstd Write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zstd Close: %v", err)
	}
	return buf.Bytes()
}

// buildTarGz compresses a tar stream with gzip.
func buildTarGz(t *testing.T, entries []tarEntry) []byte {
	t.Helper()
	raw := buildTar(t, entries)
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(raw); err != nil {
		t.Fatalf("gzip Write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("gzip Close: %v", err)
	}
	return buf.Bytes()
}

// buildZip builds a zip archive from regular-file entries.
func buildZip(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip Create: %v", err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatalf("zip Write: %v", err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip Close: %v", err)
	}
	return buf.Bytes()
}

// writeArchive writes data to a temp file and returns its path.
func writeArchive(t *testing.T, data []byte, name string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write archive: %v", err)
	}
	return path
}

// ---------------------------------------------------------------------------
// Valid extraction.
// ---------------------------------------------------------------------------

func TestExtractTarZstValid(t *testing.T) {
	archive := buildTarZst(t, []tarEntry{
		{name: "llama-server", body: []byte("fake-executable"), mode: 0o644},
		{name: "docs/", mode: 0o755},
		{name: "docs/readme.txt", body: []byte("hello"), mode: 0o644},
		{name: "LICENSE", body: []byte("MIT"), mode: 0o644},
	})
	archivePath := writeArchive(t, archive, "a.tar.zst")
	dest := filepath.Join(t.TempDir(), "staging")
	if err := os.MkdirAll(dest, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := Extract(context.Background(), FormatTarZst, archivePath, dest, "llama-server", ExtractLimits{}); err != nil {
		t.Fatalf("Extract tar.zst: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(dest, "llama-server"))
	if err != nil || string(got) != "fake-executable" {
		t.Fatalf("llama-server: %q, %v", got, err)
	}
	if _, err := os.ReadFile(filepath.Join(dest, "docs", "readme.txt")); err != nil {
		t.Fatalf("nested file missing: %v", err)
	}
	fi, err := os.Stat(filepath.Join(dest, "docs"))
	if err != nil || !fi.IsDir() {
		t.Fatalf("docs dir: %v", err)
	}
}

func TestExtractTarGzValid(t *testing.T) {
	archive := buildTarGz(t, []tarEntry{
		{name: "llama-server", body: []byte("gz-executable"), mode: 0o755},
	})
	archivePath := writeArchive(t, archive, "a.tar.gz")
	dest := t.TempDir()
	if err := Extract(context.Background(), FormatTarGz, archivePath, dest, "llama-server", ExtractLimits{}); err != nil {
		t.Fatalf("Extract tar.gz: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(dest, "llama-server"))
	if err != nil || string(got) != "gz-executable" {
		t.Fatalf("llama-server: %q, %v", got, err)
	}
}

func TestExtractZipValid(t *testing.T) {
	archive := buildZip(t, map[string]string{
		"llama-server":         "zip-executable",
		"share/doc/readme.txt": "readme",
	})
	archivePath := writeArchive(t, archive, "a.zip")
	dest := t.TempDir()
	if err := Extract(context.Background(), FormatZip, archivePath, dest, "llama-server", ExtractLimits{}); err != nil {
		t.Fatalf("Extract zip: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(dest, "llama-server"))
	if err != nil || string(got) != "zip-executable" {
		t.Fatalf("llama-server: %q, %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(dest, "share", "doc", "readme.txt")); err != nil {
		t.Fatalf("nested zip file missing: %v", err)
	}
}

func TestExtractRawValid(t *testing.T) {
	archivePath := writeArchive(t, []byte("raw-executable-bytes"), "engine.bin")
	dest := t.TempDir()
	if err := Extract(context.Background(), FormatRaw, archivePath, dest, "llama-server", ExtractLimits{}); err != nil {
		t.Fatalf("Extract raw: %v", err)
	}
	target := filepath.Join(dest, "llama-server")
	got, err := os.ReadFile(target)
	if err != nil || string(got) != "raw-executable-bytes" {
		t.Fatalf("raw target: %q, %v", got, err)
	}
	fi, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o755 {
		t.Fatalf("raw executable mode = %o, want 755", fi.Mode().Perm())
	}
}

func TestExtractUnsupportedFormat(t *testing.T) {
	archivePath := writeArchive(t, []byte("x"), "a.tar.xz")
	err := Extract(context.Background(), "tar.xz", archivePath, t.TempDir(), "x", ExtractLimits{})
	if err == nil {
		t.Fatal("expected error for unsupported format")
	}
}

// ---------------------------------------------------------------------------
// Security rejections.
// ---------------------------------------------------------------------------

func TestExtractRejectsTraversal(t *testing.T) {
	for _, name := range []string{"../evil", "a/../../evil", ".."} {
		archive := buildTarGz(t, []tarEntry{
			{name: "ok.txt", body: []byte("fine"), mode: 0o644},
			{name: name, body: []byte("evil"), mode: 0o644},
		})
		archivePath := writeArchive(t, archive, "a.tar.gz")
		dest := t.TempDir()
		err := Extract(context.Background(), FormatTarGz, archivePath, dest, "ok.txt", ExtractLimits{})
		if !errors.Is(err, ErrUnsafeEntry) {
			t.Fatalf("entry %q: expected ErrUnsafeEntry, got %v", name, err)
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(dest), "evil")); err == nil {
			t.Fatalf("entry %q escaped the staging directory", name)
		}
	}
}

func TestExtractRejectsAbsolutePaths(t *testing.T) {
	archive := buildTarGz(t, []tarEntry{
		{name: "/etc/passwd", body: []byte("evil"), mode: 0o644},
	})
	archivePath := writeArchive(t, archive, "a.tar.gz")
	err := Extract(context.Background(), FormatTarGz, archivePath, t.TempDir(), "passwd", ExtractLimits{})
	if !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("expected ErrUnsafeEntry, got %v", err)
	}
}

func TestExtractRejectsBackslashAndNul(t *testing.T) {
	if _, err := validateEntryPath("a\\b"); !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("backslash: expected ErrUnsafeEntry, got %v", err)
	}
	if _, err := validateEntryPath("a\x00b"); !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("NUL: expected ErrUnsafeEntry, got %v", err)
	}
	archive := buildTarGz(t, []tarEntry{
		{name: `a\b`, body: []byte("x"), mode: 0o644},
	})
	archivePath := writeArchive(t, archive, "a.tar.gz")
	err := Extract(context.Background(), FormatTarGz, archivePath, t.TempDir(), "x", ExtractLimits{})
	if !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("backslash entry: expected ErrUnsafeEntry, got %v", err)
	}
}

func TestExtractRejectsSymlink(t *testing.T) {
	archive := buildTarGz(t, []tarEntry{
		{name: "link", typeflag: tar.TypeSymlink, linkname: "/etc/passwd", mode: 0o777},
	})
	archivePath := writeArchive(t, archive, "a.tar.gz")
	err := Extract(context.Background(), FormatTarGz, archivePath, t.TempDir(), "link", ExtractLimits{})
	if !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("symlink: expected ErrUnsafeEntry, got %v", err)
	}
}

func TestExtractRejectsHardlink(t *testing.T) {
	archive := buildTarGz(t, []tarEntry{
		{name: "hardlink", typeflag: tar.TypeLink, linkname: "llama-server", mode: 0o644},
	})
	archivePath := writeArchive(t, archive, "a.tar.gz")
	err := Extract(context.Background(), FormatTarGz, archivePath, t.TempDir(), "hardlink", ExtractLimits{})
	if !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("hardlink: expected ErrUnsafeEntry, got %v", err)
	}
}

func TestExtractRejectsZipSymlink(t *testing.T) {
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	hdr := &zip.FileHeader{Name: "link", Method: zip.Deflate}
	hdr.SetMode(os.ModeSymlink | 0o777)
	w, err := zw.CreateHeader(hdr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("/etc/passwd")); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	archivePath := writeArchive(t, buf.Bytes(), "a.zip")
	err = Extract(context.Background(), FormatZip, archivePath, t.TempDir(), "link", ExtractLimits{})
	if !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("zip symlink: expected ErrUnsafeEntry, got %v", err)
	}
}

func TestExtractRejectsDuplicateEntries(t *testing.T) {
	archive := buildTarGz(t, []tarEntry{
		{name: "dup.txt", body: []byte("first"), mode: 0o644},
		{name: "dup.txt", body: []byte("second"), mode: 0o644},
	})
	archivePath := writeArchive(t, archive, "a.tar.gz")
	err := Extract(context.Background(), FormatTarGz, archivePath, t.TempDir(), "dup.txt", ExtractLimits{})
	if !errors.Is(err, ErrUnsafeEntry) {
		t.Fatalf("duplicate: expected ErrUnsafeEntry, got %v", err)
	}
}

func TestExtractRejectsDecompressionBomb(t *testing.T) {
	// A highly compressible 2 MiB tar stream with a tight MaxTotalBytes
	// must fail immediately (io.LimitReader), not fill the disk.
	big := make([]byte, 2<<20)
	archive := buildTarGz(t, []tarEntry{
		{name: "bomb.bin", body: big, mode: 0o644},
	})
	archivePath := writeArchive(t, archive, "bomb.tar.gz")
	dest := t.TempDir()
	limits := ExtractLimits{MaxTotalBytes: 256 * 1024, MaxFileBytes: 256 * 1024}
	err := Extract(context.Background(), FormatTarGz, archivePath, dest, "bomb.bin", limits)
	if !errors.Is(err, ErrLimitsExceeded) {
		t.Fatalf("bomb: expected ErrLimitsExceeded, got %v", err)
	}
}

func TestExtractRejectsTooManyEntries(t *testing.T) {
	entries := make([]tarEntry, 0, 5)
	for i := range 5 {
		entries = append(entries, tarEntry{name: string(rune('a'+i)) + ".txt", body: []byte("x"), mode: 0o644})
	}
	archive := buildTarGz(t, entries)
	archivePath := writeArchive(t, archive, "many.tar.gz")
	limits := ExtractLimits{MaxEntries: 3}
	err := Extract(context.Background(), FormatTarGz, archivePath, t.TempDir(), "a.txt", limits)
	if !errors.Is(err, ErrLimitsExceeded) {
		t.Fatalf("entries: expected ErrLimitsExceeded, got %v", err)
	}
}

func TestExtractLimitsDefaults(t *testing.T) {
	l := ExtractLimits{}.withDefaults()
	if l.MaxTotalBytes != DefaultMaxTotalBytes || l.MaxFileBytes != DefaultMaxFileBytes || l.MaxEntries != DefaultMaxEntries {
		t.Fatalf("unexpected defaults: %+v", l)
	}
}
