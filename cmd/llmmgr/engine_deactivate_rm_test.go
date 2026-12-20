package main

import (
	"strings"
	"testing"
)

func TestCLIEngineActivateDeactivateRm(t *testing.T) {
	app := newTestApp(t)
	fixtures := seedEngineFixtures(t, app, 2)

	run := func(args ...string) (int, string, string) {
		outBuf := &safeBuffer{}
		errBuf := &safeBuffer{}
		app.Stdout = outBuf
		app.Stderr = errBuf
		code := dispatchCLI(app, args...)
		return code, outBuf.String(), errBuf.String()
	}

	// Install fixture 0 and fixture 1 (fixture 1 becomes active).
	if code, _, e := run("engine", "install", "llama.cpp/cpu-generic", "--digest", fixtures[0].digest); code != 0 {
		t.Fatalf("install 0 failed (%d): %s", code, e)
	}
	if code, _, e := run("engine", "install", "llama.cpp/cpu-generic", "--digest", fixtures[1].digest); code != 0 {
		t.Fatalf("install 1 failed (%d): %s", code, e)
	}

	// Removing the active digest without --force fails.
	if code, _, e := run("engine", "rm", fixtures[1].digest[:12]); code == 0 || !strings.Contains(e, "active") {
		t.Fatalf("engine rm active without --force: code=%d err=%q", code, e)
	}

	// Deactivate using `<name>/<variant>` form.
	if code, o, e := run("engine", "deactivate", "llama.cpp/cpu-generic"); code != 0 || !strings.Contains(o, "deactivated") {
		t.Fatalf("engine deactivate failed (%d): out=%q err=%q", code, o, e)
	}

	// Now removing fixture 1 by short digest succeeds without --force.
	if code, o, e := run("engine", "rm", fixtures[1].digest[:12]); code != 0 || !strings.Contains(o, "removed") {
		t.Fatalf("engine rm after deactivate failed (%d): out=%q err=%q", code, o, e)
	}

	// Re-activate fixture 0 using short digest.
	if code, o, e := run("engine", "activate", fixtures[0].digest[:12]); code != 0 || !strings.Contains(o, "activated") {
		t.Fatalf("engine activate failed (%d): out=%q err=%q", code, o, e)
	}

	// Deactivate using `<name> <variant>` 2-arg form.
	if code, o, e := run("engine", "deactivate", "llama.cpp", "cpu-generic"); code != 0 || !strings.Contains(o, "deactivated") {
		t.Fatalf("engine deactivate 2-arg failed (%d): out=%q err=%q", code, o, e)
	}

	// Re-activate and remove with --force.
	if code, _, e := run("engine", "activate", fixtures[0].digest[:12]); code != 0 {
		t.Fatalf("re-activate failed (%d): %s", code, e)
	}
	if code, o, e := run("engine", "rm", "--force", fixtures[0].digest[:12]); code != 0 || !strings.Contains(o, "removed") {
		t.Fatalf("engine rm --force failed (%d): out=%q err=%q", code, o, e)
	}

	// Ensure --help mentions activate, deactivate, and rm.
	code, helpOut, _ := run("engine", "--help")
	if code != 0 {
		t.Fatalf("engine --help exited %d", code)
	}
	for _, sub := range []string{"activate", "deactivate", "rm"} {
		if !strings.Contains(helpOut, sub) {
			t.Errorf("engine --help missing %q", sub)
		}
	}
}
