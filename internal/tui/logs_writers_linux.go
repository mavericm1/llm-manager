//go:build linux

package tui

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

// logWriterInfo describes an OS process that currently holds a log file open
// for writing.
type logWriterInfo struct {
	PID     int
	Process string
}

// findOpenLogWriters inspects /proc/<pid>/fd for processes owned by the
// current user that hold any direct `<logsDir>/<stem>.log` file open with
// write permission (O_WRONLY or O_RDWR, reflected by the 0o200 bit on the
// Linux procfs fd symlink mode). Read-only readers (tail, less, ReadLog)
// are excluded so only active writers are marked LIVE.
func findOpenLogWriters(logsDir string) map[string]logWriterInfo {
	if strings.TrimSpace(logsDir) == "" {
		return nil
	}
	canonicalDir := filepath.Clean(logsDir)
	if resolved, err := filepath.EvalSymlinks(canonicalDir); err == nil {
		canonicalDir = resolved
	}
	prefix := canonicalDir + string(os.PathSeparator)

	procDir, err := os.Open("/proc")
	if err != nil {
		return nil
	}
	procNames, err := procDir.Readdirnames(-1)
	_ = procDir.Close()
	if err != nil {
		return nil
	}
	selfPID := os.Getpid()
	selfUID := uint32(os.Getuid())
	writers := map[string]logWriterInfo{}

	for _, name := range procNames {
		pid, ok := parsePositivePID(name)
		if !ok {
			continue
		}
		procPath := "/proc/" + name
		// Skip processes owned by other UIDs before opening /proc/<pid>/fd.
		if pfi, serr := os.Stat(procPath); serr == nil {
			if st, ok := pfi.Sys().(*syscall.Stat_t); ok && st.Uid != selfUID {
				continue
			}
		}
		fdDir := procPath + "/fd"
		fdFile, err := os.Open(fdDir)
		if err != nil {
			continue // EACCES for other users or process exited
		}
		fdNames, err := fdFile.Readdirnames(-1)
		_ = fdFile.Close()
		if err != nil {
			continue
		}
		var procName string
		procLoaded := false
		for _, fdName := range fdNames {
			fdPath := fdDir + "/" + fdName
			info, err := os.Lstat(fdPath)
			if err != nil {
				continue
			}
			// On Linux procfs, /proc/<pid>/fd/<n> symlink mode encodes the
			// open flags: 0o200 is set iff opened with O_WRONLY or O_RDWR.
			if info.Mode()&0o200 == 0 {
				continue
			}
			target, err := os.Readlink(fdPath)
			if err != nil || strings.HasSuffix(target, " (deleted)") {
				continue
			}
			if !strings.HasPrefix(target, prefix) {
				continue
			}
			rel := strings.TrimPrefix(target, prefix)
			if strings.ContainsRune(rel, os.PathSeparator) || !strings.HasSuffix(rel, ".log") {
				continue
			}
			stem := strings.TrimSuffix(rel, ".log")
			if !procLoaded {
				procName = readProcComm(procPath)
				procLoaded = true
			}
			// Prefer external child/daemon PIDs over selfPID if both happen
			// to hold the descriptor momentarily during spawn.
			if existing, ok := writers[stem]; !ok || (existing.PID == selfPID && pid != selfPID) {
				writers[stem] = logWriterInfo{PID: pid, Process: procName}
			}
		}
	}
	return writers
}

func parsePositivePID(s string) (int, bool) {
	if len(s) == 0 || len(s) > 10 {
		return 0, false
	}
	n := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < '0' || c > '9' {
			return 0, false
		}
		n = n*10 + int(c-'0')
	}
	return n, n > 0
}

func readProcComm(procPath string) string {
	data, err := os.ReadFile(procPath + "/comm")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(data))
}
