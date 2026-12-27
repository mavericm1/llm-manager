//go:build darwin

package supervisor

import (
	"fmt"
	"net"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
)

func TestDarwinWildcardListenerCollision(t *testing.T) {
	ln, err := net.Listen("tcp4", "0.0.0.0:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	port := ln.Addr().(*net.TCPAddr).Port
	// No real process group can match -1. lsof may report a foreign
	// listener or omit the wildcard from the loopback address query.
	err = verifyListener(t.Context(), -1, port)
	if err == nil {
		t.Fatal("accepted another process group's wildcard listener")
	}
	probeErr := fmt.Errorf("%w: %w", errListenerCheck, err)
	log, err := NewLogWriter(t.TempDir(), "wildcard", 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = log.Close() }()
	c := classifyStartFailure(vllm.Adapter{}, log, port, probeErr)
	if c.Class != adapters.ErrClassAddressInUse || !c.Retryable {
		t.Fatalf("missed wildcard collision after %v: %+v", probeErr, c)
	}
}
