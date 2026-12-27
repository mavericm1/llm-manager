package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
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
	{"engine", []string{"list", "recipes", "install", "install-prebuilt", "update", "activate", "deactivate", "rm", "pin", "unpin", "rollback", "prune", "build", "export", "import", "external"}},
	{"catalog", []string{"add", "list", "check", "rm"}},
	{"profile", []string{"list", "show", "set", "rm"}},
	{"bench", []string{"list", "import-community"}},
	{"cluster", []string{"status"}},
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

var updateCLIReference = flag.Bool("update-cli-reference", false, "regenerate docs/cli.md from built-in help")

func TestCLIReference(t *testing.T) {
	var b strings.Builder
	b.WriteString("# Command reference\n\nGenerated from built-in help. Run `llmmgr <command> --help` for live usage.\n")
	for _, section := range []struct{ name, text string }{
		{"llmmgr", usageText}, {"engine", engineHelpText}, {"engine external", engineExternalHelpText}, {"catalog", catalogHelpText}, {"profile", profileHelpText}, {"logs", logsHelpText}, {"bench", benchHelpText},
	} {
		fmt.Fprintf(&b, "\n## %s\n\n```text\n%s\n```\n", section.name, strings.TrimSpace(section.text))
	}
	b.WriteString("\n## Leaf command options\n")
	leafCmds := [][]string{
		{"run"},
		{"serve"},
		{"cluster", "status"},
		{"pull"},
		{"import"},
		{"search"},
		{"quants"},
		{"list"},
		{"inspect"},
		{"verify"},
		{"rm"},
		{"ps"},
		{"tui"},
		{"bench", "<model-query>"},
		{"bench", "list"},
		{"bench", "import-community"},
		{"optimize"},
		{"catalog", "add"},
		{"catalog", "list"},
		{"catalog", "check"},
		{"profile", "set"},
		{"engine", "recipes"},
		{"engine", "install"},
		{"engine", "install-prebuilt"},
		{"engine", "update"},
		{"engine", "build"},
		{"engine", "export"},
		{"engine", "import"},
		{"engine", "external", "list"},
		{"engine", "external", "show"},
		{"engine", "external", "validate"},
		{"engine", "external", "explain"},
	}
	for _, cmd := range leafCmds {
		app := newTestApp(t)
		if code := dispatchCLI(app, append(append([]string(nil), cmd...), "--help")...); code != 0 {
			t.Errorf("llmmgr %s --help exited %d, want 0", strings.Join(cmd, " "), code)
		}
		text := strings.TrimSpace(app.Stdout.(*safeBuffer).String())
		if text == "" {
			text = strings.TrimSpace(app.Stderr.(*safeBuffer).String())
		}
		if text == "" {
			t.Fatalf("llmmgr %s --help produced no output", strings.Join(cmd, " "))
		}
		text = strings.ReplaceAll(text, "\n    \t", "\n    ")
		fmt.Fprintf(&b, "\n### llmmgr %s\n\n```text\n%s\n```\n", strings.Join(cmd, " "), text)
	}
	const path = "../../docs/cli.md"
	if *updateCLIReference {
		if err := os.WriteFile(path, []byte(b.String()), 0644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := os.ReadFile(path)
	if err != nil || string(got) != b.String() {
		t.Fatalf("regenerate docs/cli.md with nix develop --command go test ./cmd/llmmgr -run '^TestCLIReference$' -update-cli-reference (read error: %v)", err)
	}
}

// TestOfflineWalkthrough exercises the literal commands in the guide with
// an isolated inventory. Only the simple local commands below are accepted.
func TestOfflineWalkthrough(t *testing.T) {
	data, err := os.ReadFile("../../docs/model-management.md")
	if err != nil {
		t.Fatal(err)
	}
	_, rest, ok := strings.Cut(string(data), "```sh\n")
	if !ok {
		t.Fatal("offline example missing")
	}
	block, _, ok := strings.Cut(rest, "\n```")
	if !ok {
		t.Fatal("unterminated example")
	}
	a := newTestApp(t)
	for _, line := range strings.Split(block, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || fields[0] != "llmmgr" {
			t.Fatalf("unexpected example line %q", line)
		}
		switch fields[1] {
		case "import", "inspect", "verify", "list", "rm":
		default:
			t.Fatalf("unexpected command: %s", line)
		}
		for i, arg := range fields {
			if strings.HasPrefix(arg, "testdata/") {
				fields[i] = "../../" + arg
			}
		}
		if dispatchCLI(a, fields[1:]...) != 0 {
			t.Fatalf("%s: %s", line, a.Stderr.(*safeBuffer).String())
		}
	}
	doc, err := a.Stores().ModelInventory().Read(t.Context())
	if err != nil || len(doc.Sets) != 0 {
		t.Fatalf("expected clean inventory: %v", err)
	}
	if err := filepath.WalkDir(a.Paths.ModelsDir(), func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.IsDir() {
			t.Errorf("unexpected managed file: %s", path)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestCommandHelpAndUsageStreams(t *testing.T) {
	for _, tc := range []struct {
		command string
		code    int
	}{
		{"search --limit --help", 2},
		{"search query --limit -h", 2},
		{"search --limit nope --help", 2},
		{"search --format --help", 2},
		{"search one -- --help", 2},
		{"quants --format -h", 2},
		{"quants --bogus --help", 2},
		{"quants one -- --help", 2},
		{"cluster unknown", 2},
		{"cluster status --bogus", 2},
		{"tui --bogus", 2},
		{"tui --tab --help", 2},
		{"search query --json --help", 0},
		{"quants hf:org/repo --json -h", 0},
		{"tui --no-mouse --help", 0},
		{"cluster status --help", 0},
	} {
		t.Run(tc.command, func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, strings.Fields(tc.command)...)
			out, diagnostic := app.Stdout.(*safeBuffer).String(), app.Stderr.(*safeBuffer).String()
			if code != tc.code || (tc.code == 0 && (out == "" || diagnostic != "")) ||
				(tc.code != 0 && (diagnostic == "" || out != "")) {
				t.Fatalf("got code %d, stdout %q and stderr %q", code, out, diagnostic)
			}
		})
	}
}

func TestLeafHelpExitStatus(t *testing.T) {
	for _, command := range []string{"engine list", "engine activate", "engine deactivate", "engine pin", "engine unpin", "engine rollback", "engine rm", "engine prune", "profile list", "profile show", "profile rm", "catalog rm"} {
		for _, form := range []string{"-h", "--help"} {
			app := newTestApp(t)
			if code := dispatchCLI(app, append(strings.Fields(command), form)...); code != 0 {
				t.Errorf("%s %s exited %d", command, form, code)
			}
		}
	}
	for _, args := range [][]string{{"serve", "--port", "--help"}, {"run", "--invalid"}, {"catalog", "add", "--", "--help"}} {
		if code := dispatchCLI(newTestApp(t), args...); code != 2 {
			t.Errorf("%v exited %d, want usage error", args, code)
		}
	}
}
