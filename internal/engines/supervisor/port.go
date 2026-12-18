package supervisor

import (
	"fmt"
	"net"
)

// loopbackHost is the only host engines are spawned on in v1: one compiled
// engine executable per resident workload serves HTTP on an ephemeral
// loopback port (ARCHITECTURE.md §1 process boundary).
const loopbackHost = "127.0.0.1"

// ReserveLoopbackPort reserves an ephemeral 127.0.0.1 TCP port by listening
// on 127.0.0.1:0, reading the assigned port and closing the listener
// immediately before spawn (ARCHITECTURE.md §7 step 2: "Reserve an ephemeral
// 127.0.0.1 port, release it just before spawn, and retry boundedly on a
// confirmed bind race. The gap is a TOCTOU window"). The caller must treat
// the returned port as reserved only until the child binds it; a confirmed
// bind race is detected by the adapter's error classification and retried
// with a fresh port.
func ReserveLoopbackPort() (int, error) {
	l, err := net.Listen("tcp", loopbackHost+":0")
	if err != nil {
		return 0, fmt.Errorf("supervisor: reserve loopback port: %w", err)
	}
	tcpAddr, ok := l.Addr().(*net.TCPAddr)
	if !ok {
		_ = l.Close()
		return 0, fmt.Errorf("supervisor: reserved address %v is not a TCP address", l.Addr())
	}
	port := tcpAddr.Port
	if err := l.Close(); err != nil {
		return 0, fmt.Errorf("supervisor: release loopback port %d: %w", port, err)
	}
	if port <= 0 {
		return 0, fmt.Errorf("supervisor: reserved invalid port %d", port)
	}
	return port, nil
}

// endpointURL builds the engine base URL for a loopback port, e.g.
// "http://127.0.0.1:34567" (the frozen ProcessHandle.Endpoint form).
func endpointURL(port int) string {
	return fmt.Sprintf("http://%s:%d", loopbackHost, port)
}
