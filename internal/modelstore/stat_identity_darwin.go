//go:build darwin

package modelstore

import (
	"os"
	"syscall"
)

// statIdentity extracts the cache-relevant on-disk identity of a stat
// result on Darwin: device, inode and the exact modification/change
// nanosecond timestamps (Mtimespec / Ctimespec).
func statIdentity(fi os.FileInfo) (dev, ino uint64, mtimeNs, ctimeNs int64, ok bool) {
	st, isStat := fi.Sys().(*syscall.Stat_t)
	if !isStat {
		return 0, 0, 0, 0, false
	}
	return uint64(st.Dev), uint64(st.Ino), st.Mtimespec.Sec*int64(1e9) + int64(st.Mtimespec.Nsec),
		st.Ctimespec.Sec*int64(1e9) + int64(st.Ctimespec.Nsec), true
}
