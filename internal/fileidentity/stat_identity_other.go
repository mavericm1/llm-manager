//go:build !linux && !darwin

package fileidentity

import "os"

// FromInfo returns no persistent identity on unsupported platforms.
func FromInfo(_ os.FileInfo) (Identity, bool) {
	return Identity{}, false
}
