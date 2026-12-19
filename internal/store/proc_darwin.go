//go:build darwin

package store

import (
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// ReadProcStartTime reads the process start timestamp (Unix seconds) for
// pid on Darwin via `ps -o lstart= -p <pid>`. It exists so a recycled PID
// cannot impersonate a previously leased engine process (ARCHITECTURE.md §3).
// When pid does not exist, the returned error wraps os.ErrNotExist so
// ReconcileStaleLeases treats exiting-race lookups identically to Linux.
func ReadProcStartTime(pid int) (uint64, error) {
	if pid <= 0 {
		return 0, fmt.Errorf("store: invalid pid %d", pid)
	}
	cmd := exec.Command("/bin/ps", "-o", "lstart=", "-p", strconv.Itoa(pid))
	cmd.Env = []string{"LC_ALL=C", "PATH=/bin:/usr/bin"}
	out, err := cmd.Output()
	if err != nil {
		return 0, fmt.Errorf("store: read start time for pid %d: %w", pid, os.ErrNotExist)
	}
	line := strings.TrimSpace(string(out))
	if line == "" {
		return 0, fmt.Errorf("store: empty start time for pid %d: %w", pid, os.ErrNotExist)
	}
	t, err := time.ParseInLocation(time.ANSIC, line, time.Local)
	if err != nil {
		return 0, fmt.Errorf("store: parse start time %q for pid %d: %w", line, pid, err)
	}
	if t.Unix() < 0 {
		return 0, fmt.Errorf("store: negative start time for pid %d", pid)
	}
	return uint64(t.Unix()), nil
}
