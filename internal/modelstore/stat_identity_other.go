//go:build !linux && !darwin

package modelstore

import "os"

func statIdentity(_ os.FileInfo) (dev, ino uint64, mtimeNs, ctimeNs int64, ok bool) {
	return 0, 0, 0, 0, false
}
