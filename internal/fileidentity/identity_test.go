package fileidentity

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFileAndDirectorySnapshots(t *testing.T) {
	stat := func(path string) os.FileInfo {
		t.Helper()
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		return info
	}
	dir := t.TempDir()
	d := stat(dir)
	if !SameVersion(d, stat(dir)) || SameRegularFile(d, d) {
		t.Fatal("an unchanged directory is valid only for metadata checks")
	}
	if SameVersion(nil, nil) || SameVersion(d, nil) || SameVersion(nil, d) {
		t.Fatal("a missing snapshot cannot establish identity")
	}
	path := filepath.Join(dir, "engine")
	if err := os.WriteFile(path, []byte("engine"), 0700); err != nil {
		t.Fatal(err)
	}
	before := stat(path)
	if !SameRegularFile(before, stat(path)) {
		t.Fatal("unchanged regular file rejected")
	}
	if err := os.Chmod(path, 0600); err != nil {
		t.Fatal(err)
	}
	if SameVersion(before, stat(path)) {
		t.Fatal("mode change missed")
	}
}
