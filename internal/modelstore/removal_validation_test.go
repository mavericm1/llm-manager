package modelstore

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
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
	// Only a member with a recorded target qualifies for link-only
	// cleanup. An origin alone must never authorize removing a directory.
	if err := ms.stores.ModelInventory().Update(t.Context(), func(doc *store.ModelInventoryDoc) error {
		set.Origin = store.OriginImportSymlink
		doc.Sets[set.SetDigest] = set
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.Remove(t.Context(), set.SetDigest); err == nil {
		t.Error("removed a directory for a member without a recorded symlink target")
	}
	if fi, err := os.Stat(path); err != nil || !fi.IsDir() {
		t.Errorf("directory lost: %v", err)
	}
	if _, err := ms.Lookup(t.Context(), set.SetDigest); err != nil {
		t.Errorf("inventory changed: %v", err)
	}
}
