// Package fileidentity compares filesystem snapshots taken before and after
// verification. A changed snapshot invalidates any result for the old file.
package fileidentity

import "os"

// Identity identifies an on-disk file and the version observed by stat.
type Identity struct {
	Dev, Ino         uint64
	MtimeNs, CtimeNs int64
}

// SameVersion compares two existing files or directories. On Linux and
// Darwin the change time also catches writes that restore the original
// size and modification time. Other platforms use ordinary file metadata.
func SameVersion(a, b os.FileInfo) bool {
	if a == nil || b == nil || !os.SameFile(a, b) || a.Size() != b.Size() ||
		a.Mode() != b.Mode() || !a.ModTime().Equal(b.ModTime()) {
		return false
	}
	first, firstOK := FromInfo(a)
	second, secondOK := FromInfo(b)
	return firstOK == secondOK && first == second
}

// SameRegularFile requires both snapshots to describe a regular file.
func SameRegularFile(a, b os.FileInfo) bool {
	return a != nil && a.Mode().IsRegular() && SameVersion(a, b)
}
