package download

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
)

// ErrInsufficientDiskSpace marks a transfer whose required bytes (missing
// bytes + staging overhead) exceed the free space on the destination
// filesystem. Match it with errors.Is.
var ErrInsufficientDiskSpace = errors.New("download: insufficient disk space")

// DiskSpaceError is the typed error returned by CheckDiskSpace when the
// filesystem holding destPath cannot satisfy requiredBytes.
type DiskSpaceError struct {
	// Path is the existing ancestor directory that was measured.
	Path string
	// Required is the number of bytes needed (missing bytes + overhead).
	Required int64
	// Available is the space actually free on that filesystem.
	Available int64
}

func (e *DiskSpaceError) Error() string {
	return fmt.Sprintf("download: %s: %s: need %d bytes, only %d available on the filesystem holding %s",
		ErrInsufficientDiskSpace.Error(), e.Path, e.Required, e.Available, e.Path)
}

// Unwrap reports ErrInsufficientDiskSpace so errors.Is matches.
func (e *DiskSpaceError) Unwrap() error { return ErrInsufficientDiskSpace }

// CheckDiskSpace verifies that the filesystem holding destPath has at least
// requiredBytes free. It stats the nearest existing ancestor directory of
// destPath (so it works before the destination file exists) and compares the
// unprivileged available-bytes count against requiredBytes — the missing
// bytes plus staging overhead the caller computed. On failure it returns the
// typed *DiskSpaceError carrying required vs available bytes.
func CheckDiskSpace(destPath string, requiredBytes int64) error {
	if requiredBytes < 0 {
		requiredBytes = 0
	}
	dir := nearestExistingDir(destPath)
	if dir == "" {
		return fmt.Errorf("download: no existing ancestor directory for %q", destPath)
	}
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return fmt.Errorf("download: statfs %s: %w", dir, err)
	}
	// Bavail is bytes available to the unprivileged user (excludes the
	// root-reserved blocks); this is the conservative, correct budget for
	// the llmmgr process.
	available := int64(st.Bavail) * int64(st.Bsize)
	if available < requiredBytes {
		return &DiskSpaceError{Path: dir, Required: requiredBytes, Available: available}
	}
	return nil
}

// nearestExistingDir walks up from p until it finds an existing directory.
func nearestExistingDir(p string) string {
	dir := filepath.Dir(p)
	for {
		if fi, err := os.Stat(dir); err == nil && fi.IsDir() {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}
