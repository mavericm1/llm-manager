package modelstore

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRemoveRejectsDirectoryInPlaceOfFile(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	set := importLocalGGUF(t, ms, "directory", "F32", readFixture(t))
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(base, set.Members[0].RelativePath)
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(path, 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.Remove(t.Context(), set.SetDigest); err == nil {
		t.Error("removed a directory in place of a model")
	}
	if fi, err := os.Stat(path); err != nil || !fi.IsDir() {
		t.Errorf("directory lost: %v", err)
	}
	if _, err := ms.Lookup(t.Context(), set.SetDigest); err != nil {
		t.Errorf("inventory changed: %v", err)
	}
}
