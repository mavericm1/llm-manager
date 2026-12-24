package fake

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

func TestLoaderStartStop(t *testing.T) {
	l, err := NewLoader(LoaderConfig{})
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	w := fakeWorkload()
	h, err := l.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if h.State() != adapters.StateReady {
		t.Errorf("state = %q, want ready", h.State())
	}
	if h.ID() == "" || h.PID() <= 0 {
		t.Errorf("handle identity: id=%q pid=%d", h.ID(), h.PID())
	}
	if h.Workload().ID != w.ID {
		t.Errorf("Workload = %+v, want the started workload", h.Workload())
	}
	if h.ResidencyKey() != w.ResidencyKey() {
		t.Errorf("ResidencyKey mismatch")
	}
	if h.Endpoint() == "" {
		t.Error("Endpoint is empty")
	}

	// The endpoint serves the fake engine.
	resp, err := http.Get(h.Endpoint() + "/health")
	if err != nil {
		t.Fatalf("health via endpoint: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || strings.TrimSpace(string(body)) != "ok" {
		t.Errorf("health = %d %q, want 200 ok", resp.StatusCode, body)
	}

	// Graceful stop.
	if err := h.Stop(context.Background()); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if h.State() != adapters.StateStopped {
		t.Errorf("state after Stop = %q, want stopped", h.State())
	}
	select {
	case exit := <-h.Wait():
		if !exit.Intentional {
			t.Error("ExitResult.Intentional = false after graceful Stop")
		}
		if exit.ExitCode != 0 {
			t.Errorf("ExitCode = %d, want 0", exit.ExitCode)
		}
		if exit.Classified.Class != adapters.ErrClassNone {
			t.Errorf("Classified.Class = %q, want none", exit.Classified.Class)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Wait did not deliver an ExitResult after Stop")
	}
	// Stop is idempotent.
	if err := h.Stop(context.Background()); err != nil {
		t.Errorf("second Stop: %v", err)
	}

	// Logs exist and the ring is populated.
	if h.LogPath() == "" {
		t.Error("LogPath is empty")
	}
	tail := h.LogTail(4096)
	if !strings.Contains(tail, "ready") || !strings.Contains(tail, "stopped") {
		t.Errorf("LogTail missing lifecycle lines: %q", tail)
	}
	if got := h.LogTail(0); got != "" {
		t.Errorf("LogTail(0) = %q, want empty", got)
	}
}

func TestLoaderStartInvalidWorkload(t *testing.T) {
	l, err := NewLoader(LoaderConfig{})
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	bad := fakeWorkload()
	bad.ID = ""
	if _, err := l.Start(context.Background(), bad); err == nil {
		t.Fatal("Start accepted an invalid workload")
	}
}

func TestLoaderStartInjectedFailure(t *testing.T) {
	l, err := NewLoader(LoaderConfig{StartErr: errInjected})
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	_, err = l.Start(context.Background(), fakeWorkload())
	if err == nil {
		t.Fatal("Start succeeded despite injected failure")
	}
	if !strings.Contains(err.Error(), "injected start failure") {
		t.Errorf("error %q does not mention the injected failure", err.Error())
	}
}

func TestLoaderStartDelayHonorsCancellation(t *testing.T) {
	l, err := NewLoader(LoaderConfig{StartDelay: 5 * time.Second})
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err = l.Start(ctx, fakeWorkload())
	if err == nil {
		t.Fatal("Start succeeded despite context cancellation")
	}
	if !strings.Contains(err.Error(), "context deadline exceeded") {
		t.Errorf("error %q does not report the deadline", err.Error())
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Errorf("Start waited %v despite cancellation", elapsed)
	}
}

func TestLoaderCrashInjection(t *testing.T) {
	l, err := NewLoader(LoaderConfig{})
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	h, err := l.Start(context.Background(), fakeWorkload())
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	fh := h.(*FakeHandle)
	fh.InjectCrash()

	if h.State() != adapters.StateCrashed {
		t.Errorf("state = %q, want crashed", h.State())
	}
	select {
	case exit := <-h.Wait():
		if exit.Intentional {
			t.Error("ExitResult.Intentional = true after crash")
		}
		if exit.Classified.Class == adapters.ErrClassNone {
			t.Error("crash ExitResult has no classified error")
		}
		if exit.ExitedAt.IsZero() {
			t.Error("crash ExitResult has zero ExitedAt")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Wait did not deliver an ExitResult after crash")
	}
	// The backing server is closed: the endpoint no longer serves.
	resp, err := http.Get(h.Endpoint() + "/health")
	if err == nil {
		_ = resp.Body.Close()
		t.Error("endpoint still serves after crash")
	}
	// Crash injection is idempotent.
	fh.InjectCrash()
	if h.State() != adapters.StateCrashed {
		t.Errorf("state after second InjectCrash = %q, want crashed", h.State())
	}
}

func TestLoaderCrashAfterConfig(t *testing.T) {
	l, err := NewLoader(LoaderConfig{CrashAfter: 50 * time.Millisecond})
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	h, err := l.Start(context.Background(), fakeWorkload())
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for h.State() != adapters.StateCrashed && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if h.State() != adapters.StateCrashed {
		t.Errorf("state = %q, want crashed after CrashAfter", h.State())
	}
}

func TestLoaderMultipleHandles(t *testing.T) {
	l, err := NewLoader(LoaderConfig{})
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	defer func() { _ = l.Close() }()

	h1, err := l.Start(context.Background(), fakeWorkload())
	if err != nil {
		t.Fatalf("Start 1: %v", err)
	}
	w2 := fakeWorkload()
	w2.ID = "second"
	h2, err := l.Start(context.Background(), w2)
	if err != nil {
		t.Fatalf("Start 2: %v", err)
	}
	if h1.ID() == h2.ID() {
		t.Error("handles share an ID")
	}
	if h1.PID() == h2.PID() {
		t.Error("handles share a PID")
	}
	if len(l.Handles()) != 2 {
		t.Errorf("Handles = %d, want 2", len(l.Handles()))
	}
	if err := l.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if h1.State() != adapters.StateStopped || h2.State() != adapters.StateStopped {
		t.Errorf("Close left states %q/%q, want stopped/stopped", h1.State(), h2.State())
	}
}

var errInjected = &injectedError{}

type injectedError struct{}

func (*injectedError) Error() string { return "injected engine failure" }
