//go:build linux

package supervisor

import (
	"fmt"
	"maps"
	"os"
	"testing"
)

func TestListenerSocketsAcrossFamilies(t *testing.T) {
	// Model /proc/net directly so these cases also run in IPv4-only sandboxes.
	// A mapped loopback bind can win every IPv4 connection against a
	// wildcard listener sharing its port via SO_REUSEPORT.
	const (
		loopback       = "0100007F"
		wildcard       = "00000000"
		mappedLoopback = "0000000000000000FFFF00000100007F"
		mappedWildcard = "0000000000000000FFFF000000000000"
		ipv6Wildcard   = "00000000000000000000000000000000"
	)
	for _, tc := range []struct {
		name, ipv4 string
		ipv6       []string
		want       map[string]bool
	}{
		{"mapped competitor", wildcard, []string{mappedLoopback}, map[string]bool{"socket:[41]": true, "socket:[61]": true}},
		{"unrelated IPv6 wildcard", loopback, []string{ipv6Wildcard}, map[string]bool{"socket:[41]": true}},
		{"dual-stack wildcard", "", []string{ipv6Wildcard}, map[string]bool{"socket:[61]": true}},
		{"mapped wildcard", "", []string{mappedWildcard}, map[string]bool{"socket:[61]": true}},
		{"mapped first", "", []string{mappedLoopback, ipv6Wildcard}, map[string]bool{"socket:[61]": true}},
		{"mapped last", "", []string{ipv6Wildcard, mappedLoopback}, map[string]bool{"socket:[62]": true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			writeTable := func(name string, inode int, addresses ...string) {
				t.Helper()
				data := "sl local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n"
				for i, addr := range addresses {
					if addr != "" {
						data += fmt.Sprintf("%d: %s:1F90 %s:0000 0A 0:0 0:0 0 1000 0 %d\n", i, addr, addr, inode+i)
					}
				}
				if err := os.WriteFile(dir+"/"+name, []byte(data), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			writeTable("tcp", 41, tc.ipv4)
			writeTable("tcp6", 61, tc.ipv6...)
			got, err := listenerSockets(t.Context(), dir, 8080)
			if err != nil || !maps.Equal(got, tc.want) {
				t.Fatalf("listener sockets = %v, %v, want %v", got, err, tc.want)
			}
		})
	}
}
