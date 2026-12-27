package supervisor

import (
	"errors"
	"testing"
)

func TestParseDarwinLsofListeners(t *testing.T) {
	cases := []struct {
		name        string
		out         string
		pgid        int
		port        int
		wantErr     bool
		wantForeign bool
	}{
		{
			name: "owned ipv4 loopback",
			out:  "p123\ng100\nf5\nn127.0.0.1:8080\n",
			pgid: 100,
			port: 8080,
		},
		{
			name: "owned wildcard listener",
			out:  "p123\ng100\nf5\nn*:8080\n",
			pgid: 100,
			port: 8080,
		},
		{
			name: "owned ipv4 numeric wildcard",
			out:  "p123\ng100\nf5\nn0.0.0.0:8080\n",
			pgid: 100,
			port: 8080,
		},
		{
			name: "owned ipv6 numeric wildcard",
			out:  "p123\ng100\nf5\nn[::]:8080\n",
			pgid: 100,
			port: 8080,
		},
		{
			name: "owned ipv6 loopback",
			out:  "p123\ng100\nf5\nn[::1]:8080\n",
			pgid: 100,
			port: 8080,
		},
		{
			name: "owned dual-stack mapped loopback",
			out:  "p123\ng100\nf5\nn[::ffff:127.0.0.1]:8080\n",
			pgid: 100,
			port: 8080,
		},
		{
			name:        "foreign wildcard listener",
			out:         "p456\ng200\nf5\nn*:8080\n",
			pgid:        100,
			port:        8080,
			wantErr:     true,
			wantForeign: true,
		},
		{
			name:        "foreign ipv4 numeric wildcard",
			out:         "p456\ng200\nf5\nn0.0.0.0:8080\n",
			pgid:        100,
			port:        8080,
			wantErr:     true,
			wantForeign: true,
		},
		{
			name:        "foreign ipv6 numeric wildcard",
			out:         "p456\ng200\nf5\nn[::]:8080\n",
			pgid:        100,
			port:        8080,
			wantErr:     true,
			wantForeign: true,
		},
		{
			name:        "owned plus foreign listener",
			out:         "p123\ng100\nf5\nn127.0.0.1:8080\np456\ng200\nf6\nn*:8080\n",
			pgid:        100,
			port:        8080,
			wantErr:     true,
			wantForeign: true,
		},
		{
			name:        "missing pgid on matching listener",
			out:         "p456\nf5\nn127.0.0.1:8080\n",
			pgid:        100,
			port:        8080,
			wantErr:     true,
			wantForeign: true,
		},
		{
			name:    "non-loopback interface ignored",
			out:     "p456\ng200\nf5\nn192.168.1.5:8080\n",
			pgid:    100,
			port:    8080,
			wantErr: true,
		},
		{
			name:    "empty output",
			out:     "",
			pgid:    100,
			port:    8080,
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := parseDarwinLsofListeners(tc.out, tc.pgid, tc.port)
			if !tc.wantErr {
				if err != nil {
					t.Fatalf("parseDarwinLsofListeners err = %v, want nil", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("parseDarwinLsofListeners err = nil, want error")
			}
			if tc.wantForeign && !errors.Is(err, errForeignListener) {
				t.Fatalf("err = %v, want errForeignListener", err)
			}
			if !tc.wantForeign && errors.Is(err, errForeignListener) {
				t.Fatalf("err = %v, did not want errForeignListener", err)
			}
		})
	}
}
