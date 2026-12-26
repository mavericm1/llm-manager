//go:build linux

package supervisor

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"syscall"
)

// /proc/net/tcp identifies the listening socket, not its owner. Match its
// inode to an open descriptor in the child's process group. Account for
// every matching listener in case multiple processes use SO_REUSEPORT.
func verifyListener(ctx context.Context, pgid, port int) error {
	sockets, err := listenerSockets(ctx, "/proc/net", port)
	if err != nil {
		return err
	}
	if len(sockets) == 0 {
		return fmt.Errorf("supervisor: no listener for %s:%d", loopbackHost, port)
	}
	// Most engines serve directly. Look for workers only when needed.
	if err := matchSocketFDs(ctx, pgid, sockets); err != nil || len(sockets) == 0 {
		return err
	}
	processes, err := os.ReadDir("/proc")
	if err != nil {
		return fmt.Errorf("supervisor: list engine workers: %w", err)
	}
	for _, proc := range processes {
		if err := ctx.Err(); err != nil {
			return err
		}
		pid, err := strconv.Atoi(proc.Name())
		if err != nil || pid == pgid {
			continue
		}
		if group, err := syscall.Getpgid(pid); err != nil || group != pgid {
			continue
		}
		if err := matchSocketFDs(ctx, pid, sockets); err != nil || len(sockets) == 0 {
			return err
		}
	}
	return errForeignListener
}

func listenerSockets(ctx context.Context, procNet string, port int) (map[string]bool, error) {
	sockets := make(map[string]bool)
	if err := readListeners(ctx, procNet+"/tcp", port, sockets); err != nil {
		return nil, err
	}
	// A socket bound to ::ffff:127.0.0.1 can receive the probe ahead of
	// an IPv4 wildcard listener when both use SO_REUSEPORT.
	if err := readListeners(ctx, procNet+"/tcp6", port, sockets); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return sockets, nil
}

func readListeners(ctx context.Context, path string, port int, sockets map[string]bool) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("supervisor: open TCP socket table: %w", err)
	}
	defer func() { _ = f.Close() }()
	wantPort := fmt.Sprintf("%04X", port)
	var ipv6Wildcards []string
	scanner := bufio.NewScanner(f)
	scanner.Scan() // heading
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		fields := strings.Fields(scanner.Text())
		if len(fields) < 10 {
			return fmt.Errorf("supervisor: malformed %s socket record", path)
		}
		// Linux lists all TCP_LISTEN entries before connected sockets.
		if fields[3] != "0A" {
			break
		}
		addr, p, _ := strings.Cut(fields[1], ":")
		if p != wantPort {
			continue
		}
		// Loopback and wildcard, including IPv4-mapped addresses, in
		// native-endian 32-bit words on the supported Linux architectures.
		socket := "socket:[" + fields[9] + "]"
		switch addr {
		case "0100007F", "00000000", "0000000000000000FFFF00000100007F", "0000000000000000FFFF000000000000":
			sockets[socket] = true
		case "00000000000000000000000000000000":
			ipv6Wildcards = append(ipv6Wildcards, socket)
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("supervisor: read TCP socket table: %w", err)
	}
	// /proc/net/tcp6 does not expose IPV6_V6ONLY. Only consider :: as
	// a dual-stack fallback when neither IPv4 nor mapped sockets matched.
	if len(sockets) == 0 {
		for _, socket := range ipv6Wildcards {
			sockets[socket] = true
		}
	}
	return nil
}

func matchSocketFDs(ctx context.Context, pid int, sockets map[string]bool) error {
	dir := fmt.Sprintf("/proc/%d/fd", pid)
	descriptors, err := os.ReadDir(dir)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("supervisor: list engine descriptors: %w", err)
	}
	for _, fd := range descriptors {
		if err := ctx.Err(); err != nil {
			return err
		}
		target, err := os.Readlink(dir + "/" + fd.Name())
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("supervisor: inspect engine socket: %w", err)
		}
		delete(sockets, target)
		if len(sockets) == 0 {
			break
		}
	}
	return nil
}
