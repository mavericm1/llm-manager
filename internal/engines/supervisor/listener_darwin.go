//go:build darwin

package supervisor

import (
	"context"
	"fmt"
	"os/exec"
	"strconv"
	"time"
)

// macOS ships lsof. Query all TCP listeners on the assigned port with
// process group and socket name fields so loopback (127.0.0.1, [::1]) and
// wildcard (*:port) listeners owned by this process group are accepted
// while foreign listeners on the same port are rejected.
func verifyListener(ctx context.Context, pgid, port int) error {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	portStr := strconv.Itoa(port)
	addr := loopbackHost + ":" + portStr
	cmd := exec.CommandContext(ctx, "/usr/sbin/lsof", "-nP", "-a", "-iTCP:"+portStr, "-sTCP:LISTEN", "-Fgn")
	cmd.Env = []string{"LC_ALL=C", "PATH=/bin:/usr/bin:/usr/sbin"}
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("supervisor: verify listener for %s with lsof: %w", addr, err)
	}
	return parseDarwinLsofListeners(string(out), pgid, port)
}
