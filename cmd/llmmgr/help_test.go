package main

import (
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// Parent subcommand --help / -h / help: every parent (engine, catalog,
// profile, bench) prints structured subcommand usage to Stdout and exits
// 0; a MISSING subcommand keeps exiting 2 with the usage on Stderr.
// ---------------------------------------------------------------------------

// parentHelpCase is one parent command and the subcommand names its help
// text must list.
type parentHelpCase struct {
	parent   string
	contains []string
}

var parentHelpCases = []parentHelpCase{
	{"engine", []string{"list", "recipes", "install", "install-prebuilt", "update", "activate", "deactivate", "rm", "pin", "unpin", "rollback", "prune", "build", "export", "import"}},
	{"catalog", []string{"add", "list", "rm"}},
	{"profile", []string{"list", "show", "set", "rm"}},
	{"bench", []string{"list", "import-community"}},
}

// TestParentSubcommandHelp verifies -h, --help and help on every parent
// subcommand: exit 0, non-empty structured usage on Stdout, every
// subcommand listed, and never an "unknown subcommand" error anywhere.
func TestParentSubcommandHelp(t *testing.T) {
	forms := []string{"-h", "--help", "help"}
	for _, pc := range parentHelpCases {
		for _, form := range forms {
			t.Run(pc.parent+" "+form, func(t *testing.T) {
				app := newTestApp(t)
				code := dispatchCLI(app, append([]string{pc.parent}, form)...)
				if code != 0 {
					t.Fatalf("llmmgr %s %s = %d, want 0; stderr: %s",
						pc.parent, form, code, app.Stderr.(*safeBuffer).String())
				}
				out := app.Stdout.(*safeBuffer).String()
				if strings.TrimSpace(out) == "" {
					t.Fatalf("llmmgr %s %s printed no help on stdout", pc.parent, form)
				}
				if !strings.Contains(out, "llmmgr "+pc.parent) {
					t.Errorf("help text missing the %q header:\n%s", pc.parent, out)
				}
				for _, want := range pc.contains {
					if !strings.Contains(out, want) {
						t.Errorf("help text missing subcommand %q:\n%s", want, out)
					}
				}
				for _, stream := range []string{out, app.Stderr.(*safeBuffer).String()} {
					if strings.Contains(stream, "unknown subcommand") {
						t.Errorf("help request printed %q:\n%s", "unknown subcommand", stream)
					}
				}
			})
		}
	}
}

// TestBenchLeafSubcommandHelp verifies the bench leaf subcommands answer
// -h/--help with exit 0 and non-empty usage on Stdout.
func TestBenchLeafSubcommandHelp(t *testing.T) {
	cases := [][]string{
		{"bench", "list", "--help"},
		{"bench", "list", "-h"},
		{"bench", "import-community", "--help"},
		{"bench", "import-community", "-h"},
	}
	for _, args := range cases {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, args...)
			if code != 0 {
				t.Fatalf("llmmgr %s = %d, want 0; stderr: %s",
					strings.Join(args, " "), code, app.Stderr.(*safeBuffer).String())
			}
			out := app.Stdout.(*safeBuffer).String()
			if strings.TrimSpace(out) == "" {
				t.Fatalf("llmmgr %s printed no usage on stdout", strings.Join(args, " "))
			}
			if !strings.Contains(out, "usage: llmmgr "+strings.Join(args[:2], " ")) {
				t.Errorf("usage header missing:\n%s", out)
			}
			if strings.Contains(out, "unknown subcommand") {
				t.Errorf("help request printed %q:\n%s", "unknown subcommand", out)
			}
		})
	}
}

// TestParentSubcommandMissingKeepsExit2 verifies the existing contract: a
// bare parent command exits 2 with the usage message on Stderr and writes
// nothing to Stdout.
func TestParentSubcommandMissingKeepsExit2(t *testing.T) {
	for _, pc := range parentHelpCases {
		if pc.parent == "bench" {
			// A bare `llmmgr bench` is a bench run without a model
			// reference: exit 2, usage on stderr (unchanged contract).
			continue
		}
		t.Run(pc.parent, func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, pc.parent)
			if code != 2 {
				t.Fatalf("llmmgr %s = %d, want 2", pc.parent, code)
			}
			errOut := app.Stderr.(*safeBuffer).String()
			if !strings.Contains(errOut, "subcommand is required") {
				t.Errorf("stderr missing the subcommand-required message:\n%s", errOut)
			}
			if out := app.Stdout.(*safeBuffer).String(); strings.TrimSpace(out) != "" {
				t.Errorf("stdout must stay empty on the missing-subcommand error:\n%s", out)
			}
		})
	}
}

// TestEngineUnknownSubcommandStillRejected verifies an unknown engine
// subcommand keeps failing loudly with exit 2 (help never masks errors).
func TestEngineUnknownSubcommandStillRejected(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "engine", "frobnicate")
	if code != 2 {
		t.Fatalf("llmmgr engine frobnicate = %d, want 2", code)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "unknown subcommand") {
		t.Fatalf("expected an unknown-subcommand error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}
