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
	sockets := make(map[string]bool)
	if err := readListeners(ctx, "/proc/net/tcp", port, sockets); err != nil {
		return err
	}
	if len(sockets) == 0 {
		// Some servers accept IPv4 via a dual-stack IPv6 listener.
		if err := readListeners(ctx, "/proc/net/tcp6", port, sockets); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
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

func readListeners(ctx context.Context, path string, port int, sockets map[string]bool) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("supervisor: open TCP socket table: %w", err)
	}
	defer func() { _ = f.Close() }()
	wantPort := fmt.Sprintf("%04X", port)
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
		// 127.0.0.1 and wildcard, in native-endian 32-bit words on the
		// supported Linux architectures. Ignore other interfaces.
		switch addr {
		case "0100007F", "00000000", "0000000000000000FFFF00000100007F", "00000000000000000000000000000000":
			sockets["socket:["+fields[9]+"]"] = true
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("supervisor: read TCP socket table: %w", err)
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
