//go:build linux

package modelstore

import (
	"os"
	"syscall"
)

// statIdentity extracts the cache-relevant on-disk identity of a stat
// result: device, inode and the exact modification/change nanosecond
// timestamps. ok is false when the platform does not expose them (the
// caller then always re-hashes).
func statIdentity(fi os.FileInfo) (dev, ino uint64, mtimeNs, ctimeNs int64, ok bool) {
	st, isStat := fi.Sys().(*syscall.Stat_t)
	if !isStat {
		return 0, 0, 0, 0, false
	}
	return uint64(st.Dev), uint64(st.Ino), st.Mtim.Sec*int64(1e9) + int64(st.Mtim.Nsec),
		st.Ctim.Sec*int64(1e9) + int64(st.Ctim.Nsec), true
}
