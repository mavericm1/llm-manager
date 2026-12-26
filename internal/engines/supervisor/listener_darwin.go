//go:build darwin

package supervisor

import (
	"context"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// macOS ships lsof. Ask for only the process groups listening on the
// assigned address. A worker may serve instead of the process group leader.
func verifyListener(ctx context.Context, pgid, port int) error {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	addr := loopbackHost + ":" + strconv.Itoa(port)
	cmd := exec.CommandContext(ctx, "/usr/sbin/lsof", "-nP", "-a", "-iTCP@"+addr, "-sTCP:LISTEN", "-Fg")
	cmd.Env = []string{"LC_ALL=C", "PATH=/bin:/usr/bin:/usr/sbin"}
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("supervisor: verify listener for %s with lsof: %w", addr, err)
	}
	owned := false
	for line := range strings.SplitSeq(string(out), "\n") {
		if group, ok := strings.CutPrefix(line, "g"); ok {
			if group != strconv.Itoa(pgid) {
				return errForeignListener
			}
			owned = true
		}
	}
	if !owned {
		return fmt.Errorf("supervisor: no listener group for %s", addr)
	}
	return nil
}
