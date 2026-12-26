//go:build darwin

package fileidentity

import (
	"os"
	"syscall"
)

// FromInfo extracts the identity from a Darwin stat result.
func FromInfo(fi os.FileInfo) (Identity, bool) {
	st, isStat := fi.Sys().(*syscall.Stat_t)
	if !isStat {
		return Identity{}, false
	}
	return Identity{
		Dev: uint64(st.Dev), Ino: uint64(st.Ino),
		MtimeNs: st.Mtimespec.Nano(), CtimeNs: st.Ctimespec.Nano(),
	}, true
}
