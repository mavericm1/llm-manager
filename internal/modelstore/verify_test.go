package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestVerifySnapshotReportsAllDamagedMembers(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	set, err := ms.ImportSnapshotDir(t.Context(), writeSnapshotDir(t), ImportOptions{Copy: true})
	if err != nil {
		t.Fatal(err)
	}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(base, set.Members[0].RelativePath)); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(filepath.Join(base, set.Members[1].RelativePath), 1); err != nil {
		t.Fatal(err)
	}
	report, err := ms.Verify(t.Context(), set)
	if err != nil || report.OK || len(report.Members) != len(set.Members) || report.Members[0].Status != "missing" || report.Members[1].Status != "size_mismatch" || report.Members[2].Status != "ok" {
		t.Fatalf("%+v, %v", report, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := ms.Verify(ctx, set); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel: %v", err)
	}
}

func TestVerifyChecksManagedLink(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	set, err := ms.ImportSnapshotDir(t.Context(), writeSnapshotDir(t), ImportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(base, set.Members[0].RelativePath)
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(set.Members[1].SymlinkTarget, path); err != nil {
		t.Fatal(err)
	}
	report, err := ms.Verify(t.Context(), set)
	if err != nil || report.OK || report.Members[0].Status != "link_mismatch" {
		t.Fatalf("%+v, %v", report, err)
	}
}

func TestVerifyLinkedShardAndRelocatedBase(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "model-00001-of-00002.gguf")
	if err := os.WriteFile(first, buildShardGGUF(t, 0, 2, 3), 0600); err != nil {
		t.Fatal(err)
	}
	second := filepath.Join(dir, "actual.gguf")
	if err := os.WriteFile(second, buildShardGGUF(t, 1, 2, 4), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(second, filepath.Join(dir, "model-00002-of-00002.gguf")); err != nil {
		t.Fatal(err)
	}
	ms, _ := newTestManager(t, "", nil)
	set, err := ms.Import(t.Context(), first, ImportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if report, err := ms.Verify(t.Context(), set); err != nil || !report.OK {
		t.Fatalf("linked sibling: %+v %v", report, err)
	}
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	relocated := filepath.Join(t.TempDir(), "relocated")
	if err := os.Rename(base, relocated); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(relocated, base); err != nil {
		t.Fatal(err)
	}
	report, err := ms.Verify(t.Context(), set)
	if err != nil || report.OK || len(report.Members) != 2 || report.Members[0].Status != "invalid_path" {
		t.Fatalf("relocated: %+v %v", report, err)
	}
}
