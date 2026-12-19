package main

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/tui"
)

// newTUIApp builds an isolated test App (redirected streams, temp XDG
// root) for the tui command tests.
func newTUIApp(t *testing.T) *App {
	t.Helper()
	return newTestApp(t)
}

func TestTUICmdHelp(t *testing.T) {
	app := newTUIApp(t)
	code := dispatch(app, []string{"tui", "--help"})
	if code != 0 {
		t.Fatalf("tui --help exit code = %d, want 0", code)
	}
	if !strings.Contains(app.Stdout.(*safeBuffer).String(), "usage: llmmgr tui") {
		t.Fatalf("tui --help stdout missing usage:\n%s", app.Stdout.(*safeBuffer).String())
	}
}

// TestTUICmdHelpNoMouse verifies the --no-mouse flag is documented in the
// tui help (mouse navigation is on by default).
func TestTUICmdHelpNoMouse(t *testing.T) {
	app := newTUIApp(t)
	code := dispatch(app, []string{"tui", "--help"})
	if code != 0 {
		t.Fatalf("tui --help exit code = %d, want 0", code)
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "--no-mouse") {
		t.Fatalf("tui --help missing --no-mouse:\n%s", out)
	}
	if !strings.Contains(out, "disable mouse support") {
		t.Fatalf("tui --help missing the --no-mouse description:\n%s", out)
	}
}

func TestTUICmdShortHelp(t *testing.T) {
	app := newTUIApp(t)
	code := dispatch(app, []string{"tui", "-h"})
	if code != 0 {
		t.Fatalf("tui -h exit code = %d, want 0", code)
	}
	if !strings.Contains(app.Stdout.(*safeBuffer).String(), "usage: llmmgr tui") {
		t.Fatalf("tui -h stdout missing usage:\n%s", app.Stdout.(*safeBuffer).String())
	}
}

func TestTUICmdUnknownTab(t *testing.T) {
	app := newTUIApp(t)
	code := dispatch(app, []string{"tui", "--tab", "bogus"})
	if code != 2 {
		t.Fatalf("tui --tab bogus exit code = %d, want 2", code)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "unknown --tab") {
		t.Fatalf("tui --tab bogus stderr missing error:\n%s", app.Stderr.(*safeBuffer).String())
	}
}

func TestTUICmdUnknownFlag(t *testing.T) {
	app := newTUIApp(t)
	code := dispatch(app, []string{"tui", "--nope"})
	if code != 2 {
		t.Fatalf("tui --nope exit code = %d, want 2", code)
	}
}

// TestTUICmdTabNames covers the full --tab surface: every documented tab
// name resolves (with trimming and case-insensitivity), unknown names do
// not.
func TestTUICmdTabNames(t *testing.T) {
	for _, name := range []string{
		"dashboard", "models", "hub", "engines", "catalog",
		"aliases", "profiles", "logs", "bench", "config",
		" Dashboard ", "MODELS",
	} {
		if _, ok := tui.TabFromName(name); !ok {
			t.Errorf("TabFromName(%q) = false, want true", name)
		}
	}
	for _, name := range []string{"", "serve", "run", "bogus", "dashboardx"} {
		if _, ok := tui.TabFromName(name); ok {
			t.Errorf("TabFromName(%q) = true, want false", name)
		}
	}
}

func TestTUIUsageListsCommand(t *testing.T) {
	if !strings.Contains(usageText, "tui") {
		t.Fatalf("usage text does not list the tui command:\n%s", usageText)
	}
}
