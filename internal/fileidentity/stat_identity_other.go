//go:build !linux && !darwin

package fileidentity

import "os"

// FromInfo returns no persistent identity on unsupported platforms.
func FromInfo(_ os.FileInfo) (dev, ino uint64, mtimeNs, ctimeNs int64, ok bool) {
	return 0, 0, 0, 0, false
}
