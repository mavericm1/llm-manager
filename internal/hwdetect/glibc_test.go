package hwdetect

import (
	"context"
	"os/exec"
	"strings"
	"testing"
	"time"
)

func TestProbeGlibcFromLdd(t *testing.T) {
	runner := newStubRunner(func(name string, args []string) ([]byte, []byte, error) {
		if name == "ldd" && len(args) == 1 && args[0] == "--version" {
			return []byte("ldd (Ubuntu GLIBC 2.39-0ubuntu8.3) 2.39\nCopyright (C) 2023 Free Software Foundation, Inc.\nThis is free software; see the source for copying conditions.\nThere is NO warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.\n"), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	info := ProbeGlibc(context.Background(), runner)
	if info.Version != "2.39" {
		t.Errorf("version = %q, want 2.39", info.Version)
	}
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
	call := runner.call(0)
	if call.Name != "ldd" || len(call.Args) != 1 || call.Args[0] != "--version" {
		t.Errorf("argv = %q %q, want ldd --version (explicit argv, no shell)", call.Name, call.Args)
	}
}

func TestProbeGlibcLoaderFallback(t *testing.T) {
	runner := newStubRunner(func(name string, args []string) ([]byte, []byte, error) {
		switch name {
		case "ldd":
			return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
		case "/lib64/ld-linux-x86-64.so.2":
			return []byte("GNU C Library (GNU libc) stable release version 2.35.\nCopyright (C) 2022 Free Software Foundation, Inc.\n"), nil, nil
		}
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	})
	info := ProbeGlibc(context.Background(), runner)
	if info.Version != "2.35" {
		t.Errorf("version = %q, want 2.35", info.Version)
	}
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
	if !joinedNotesContain(info.Notes, "ldd not found") {
		t.Errorf("missing ldd-not-found note, got %v", info.Notes)
	}
}

func TestProbeGlibcNothingAvailable(t *testing.T) {
	// Nix sandbox style: no ldd, no standard loader. Unknown, never guessed.
	runner := newNotFoundRunner()
	info := ProbeGlibc(context.Background(), runner)
	if info.Version != "" {
		t.Errorf("version = %q, want empty", info.Version)
	}
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "unknown, not absent") {
		t.Errorf("notes must state unknown-not-absent, got %v", info.Notes)
	}
}

func TestProbeGlibcGarbageOutput(t *testing.T) {
	runner := newStubRunner(func(name string, _ []string) ([]byte, []byte, error) {
		return []byte("some totally unrelated output without any version\n"), nil, nil
	})
	info := ProbeGlibc(context.Background(), runner)
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.Version != "" {
		t.Errorf("version = %q, want empty on unparsable output", info.Version)
	}
}

func TestProbeGlibcDeadline(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	info := ProbeGlibc(ctx, blockingRunner{})
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.Version != "" {
		t.Errorf("version = %q, want empty after timeout", info.Version)
	}
	if !joinedNotesContain(info.Notes, "deadline") {
		t.Errorf("missing deadline note, got %v", info.Notes)
	}
}

func TestProbeGlibcNilRunner(t *testing.T) {
	info := ProbeGlibc(context.Background(), nil)
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if len(info.Notes) == 0 {
		t.Error("nil runner must produce an explanatory note")
	}
}

func TestProbeGlibcCancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	info := ProbeGlibc(ctx, newNotFoundRunner())
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if !joinedNotesContain(info.Notes, "skipped") {
		t.Errorf("cancelled context must be noted, got %v", info.Notes)
	}
}

func TestExtractGlibcVersion(t *testing.T) {
	cases := []struct {
		output string
		want   string
	}{
		{"ldd (Ubuntu GLIBC 2.39-0ubuntu8.3) 2.39\n", "2.39"},
		{"ldd (GNU libc) 2.35\nCopyright (C) 2022\n", "2.35"},
		{"GNU C Library (GNU libc) stable release version 2.28.\n", "2.28"},
		{"ldd (Debian GLIBC 2.36-9+deb12u4) 2.36\n", "2.36"},
		{"no digits here\n", ""},
		{"", ""},
	}
	for _, c := range cases {
		if got := extractGlibcVersion(c.output); got != c.want {
			t.Errorf("extractGlibcVersion(%q) = %q, want %q", c.output, got, c.want)
		}
	}
}

func TestExecRunnerMissingCommand(t *testing.T) {
	// Environment-independent: a definitely-absent binary must surface
	// exec.ErrNotFound through the production runner.
	r := ExecRunner{Timeout: 500 * time.Millisecond}
	_, _, err := r.Run(context.Background(), "llmmgr-definitely-not-a-real-binary-xyz")
	if err == nil {
		t.Fatal("expected an error for a missing binary")
	}
	if !strings.Contains(err.Error(), "not found") {
		t.Errorf("error = %v, want a not-found error", err)
	}
}
