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
