package download

import (
	"errors"
	"path/filepath"
	"testing"
)

func TestCheckDiskSpaceSmallRequestPasses(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	// A deeply nested, not-yet-existing destination: the check must walk up
	// to the nearest existing ancestor.
	dest := filepath.Join(dir, "models", "org", "repo", "rev", "model.gguf")
	if err := CheckDiskSpace(dest, 1); err != nil {
		t.Errorf("CheckDiskSpace(1 byte) = %v, want nil", err)
	}
	// Negative requirements are clamped to zero and pass.
	if err := CheckDiskSpace(dest, -5); err != nil {
		t.Errorf("CheckDiskSpace(negative) = %v, want nil", err)
	}
}

func TestCheckDiskSpaceHugeRequestFails(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	// 1 PiB: no test filesystem has that much free space.
	const huge int64 = 1 << 50
	err := CheckDiskSpace(dest, huge)
	if err == nil {
		t.Fatal("CheckDiskSpace(1 PiB) succeeded, want ErrInsufficientDiskSpace")
	}
	if !errors.Is(err, ErrInsufficientDiskSpace) {
		t.Fatalf("CheckDiskSpace error = %v, want it to wrap ErrInsufficientDiskSpace", err)
	}
	var dse *DiskSpaceError
	if !errors.As(err, &dse) {
		t.Fatalf("CheckDiskSpace error = %v, want a *DiskSpaceError", err)
	}
	if dse.Required != huge {
		t.Errorf("Required = %d, want %d", dse.Required, huge)
	}
	if dse.Available >= dse.Required {
		t.Errorf("Available = %d, must be below Required = %d", dse.Available, dse.Required)
	}
	if dse.Path == "" {
		t.Error("DiskSpaceError.Path is empty, want the measured directory")
	}
}
