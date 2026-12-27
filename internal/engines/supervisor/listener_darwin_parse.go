package supervisor

import (
	"fmt"
	"strconv"
	"strings"
)

// parseDarwinLsofListeners parses the output of
// `lsof -nP -a -iTCP:<port> -sTCP:LISTEN -Fgn`.
//
// Each process block starts with `p<pid>` followed by `g<pgid>`, then one or
// more file-descriptor records carrying `n<addr>` socket names. Any listener
// reachable on loopback (`127.0.0.1:<port>`, `[::1]:<port>`,
// `[::ffff:127.0.0.1]:<port>`, or wildcard `*:<port>`, `0.0.0.0:<port>`,
// `[::]:<port>`) owned by a different process group returns errForeignListener.
func parseDarwinLsofListeners(out string, pgid, port int) error {
	portStr := strconv.Itoa(port)
	wantPGID := strconv.Itoa(pgid)
	currentPGID := ""
	owned := false
	for line := range strings.SplitSeq(out, "\n") {
		line = strings.TrimSuffix(line, "\r")
		if len(line) < 2 {
			continue
		}
		switch line[0] {
		case 'p':
			currentPGID = ""
		case 'g':
			currentPGID = line[1:]
		case 'n':
			if !darwinListenerMatchesLoopback(line[1:], portStr) {
				continue
			}
			if currentPGID == "" || currentPGID != wantPGID {
				return errForeignListener
			}
			owned = true
		}
	}
	if !owned {
		return fmt.Errorf("supervisor: no listener group for %s:%s", loopbackHost, portStr)
	}
	return nil
}

func darwinListenerMatchesLoopback(name, portStr string) bool {
	switch name {
	case loopbackHost + ":" + portStr,
		"[::1]:" + portStr,
		"[::ffff:" + loopbackHost + "]:" + portStr,
		"*:" + portStr,
		"0.0.0.0:" + portStr,
		"[::]:" + portStr:
		return true
	default:
		return false
	}
}
