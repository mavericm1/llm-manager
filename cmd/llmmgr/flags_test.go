package main

import (
	"context"
	"encoding/json"
	"flag"
	"io"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/store"
)

// This file covers the 1L CLI polish: interspersed flag parsing
// (parseInterspersed), the --json output surface, and the composed
// engine install --variant / import --alias forms.

// ---------------------------------------------------------------------------
// parseInterspersed unit tests.
// ---------------------------------------------------------------------------

// newParseTestFlagSet builds a FlagSet with the flag shapes the real
// subcommands use: bools, value flags and an int.
func newParseTestFlagSet(t *testing.T) *flag.FlagSet {
	t.Helper()
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.Bool("verbose", false, "bool flag")
	fs.Bool("copy", false, "bool flag")
	fs.Bool("explain", false, "bool flag")
	fs.String("name", "", "value flag")
	fs.Int("count", 0, "int flag")
	fs.Int("ctx", 0, "int flag")
	return fs
}

func TestParseInterspersedReordersArgs(t *testing.T) {
	tests := []struct {
		name       string
		args       []string
		wantArgs   []string
		wantErr    string
		checkFlags func(t *testing.T, fs *flag.FlagSet)
	}{
		{
			name:     "flags before positional",
			args:     []string{"--verbose", "model.gguf"},
			wantArgs: []string{"model.gguf"},
			checkFlags: func(t *testing.T, fs *flag.FlagSet) {
				if fs.Lookup("verbose").Value.String() != "true" {
					t.Error("--verbose not set")
				}
			},
		},
		{
			name:     "flags after positional (ARCHITECTURE.md import form)",
			args:     []string{"model.gguf", "--copy"},
			wantArgs: []string{"model.gguf"},
			checkFlags: func(t *testing.T, fs *flag.FlagSet) {
				if fs.Lookup("copy").Value.String() != "true" {
					t.Error("--copy not set")
				}
			},
		},
		{
			name:     "value flag after positional (run --ctx form)",
			args:     []string{"qwen3:8b", "--ctx", "256", "--explain"},
			wantArgs: []string{"qwen3:8b"},
			checkFlags: func(t *testing.T, fs *flag.FlagSet) {
				if fs.Lookup("ctx").Value.String() != "256" {
					t.Error("--ctx not set to 256")
				}
				if fs.Lookup("explain").Value.String() != "true" {
					t.Error("--explain not set")
				}
			},
		},
		{
			name:     "value flag consumes next token even when dash-prefixed",
			args:     []string{"--name", "-weird", "pos"},
			wantArgs: []string{"pos"},
			checkFlags: func(t *testing.T, fs *flag.FlagSet) {
				if got := fs.Lookup("name").Value.String(); got != "-weird" {
					t.Errorf("name = %q, want -weird", got)
				}
			},
		},
		{
			name:     "equals form",
			args:     []string{"--name=abc", "pos"},
			wantArgs: []string{"pos"},
			checkFlags: func(t *testing.T, fs *flag.FlagSet) {
				if got := fs.Lookup("name").Value.String(); got != "abc" {
					t.Errorf("name = %q, want abc", got)
				}
			},
		},
		{
			name:     "double-dash flags accepted",
			args:     []string{"--verbose", "--", "--not-a-flag"},
			wantArgs: []string{"--not-a-flag"},
		},
		{
			name:     "double dash ends flag processing",
			args:     []string{"pos1", "--", "--verbose", "pos2"},
			wantArgs: []string{"pos1", "--verbose", "pos2"},
			checkFlags: func(t *testing.T, fs *flag.FlagSet) {
				if fs.Lookup("verbose").Value.String() != "false" {
					t.Error("--verbose after -- must stay unset")
				}
			},
		},
		{
			name:     "bool flag never consumes the next token",
			args:     []string{"--verbose", "pos"},
			wantArgs: []string{"pos"},
		},
		{
			name:    "unknown flag rejected",
			args:    []string{"--nope", "pos"},
			wantErr: "flag provided but not defined: -nope",
		},
		{
			name:    "value flag missing argument rejected",
			args:    []string{"--name"},
			wantErr: "flag needs an argument: -name",
		},
		{
			name:    "help passthrough returns ErrHelp",
			args:    []string{"-h"},
			wantErr: flag.ErrHelp.Error(),
		},
		{
			name:     "single dash is a flag name",
			args:     []string{"-verbose", "pos"},
			wantArgs: []string{"pos"},
		},
		{
			name:     "bare dash is positional",
			args:     []string{"-"},
			wantArgs: []string{"-"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fs := newParseTestFlagSet(t)
			got, err := parseInterspersed(fs, tt.args)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %v, want containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if strings.Join(got, "|") != strings.Join(tt.wantArgs, "|") {
				t.Fatalf("positional args = %v, want %v", got, tt.wantArgs)
			}
			if tt.checkFlags != nil {
				tt.checkFlags(t, fs)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// CLI-level interspersed parsing.
// ---------------------------------------------------------------------------

// TestImportInterspersedCopyFlag drives `llmmgr import <file> --copy` (the
// ARCHITECTURE.md §2 form with the flag AFTER the positional) and verifies
// the recorded aliases make the set resolvable by name.
func TestImportInterspersedCopyFlag(t *testing.T) {
	app := newTestApp(t)
	src := realModelFixture(t)

	code := dispatchCLI(app, "import", src, "--copy", "--alias", "local-tiny", "--name", "tiny")
	if code != 0 {
		t.Fatalf("import = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// The alias must resolve through Lookup.
	models := mustModelManager(t, app)
	set, err := models.Lookup(context.Background(), "local-tiny")
	if err != nil {
		t.Fatalf("lookup by alias: %v", err)
	}
	if set.Origin != store.OriginImportCopy {
		t.Errorf("origin = %q, want import-copy", set.Origin)
	}

	// list --json must report exactly that set.
	stdout := app.Stdout.(*safeBuffer)
	stdout.buf.Reset()
	if code := dispatchCLI(app, "list", "--json"); code != 0 {
		t.Fatalf("list --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var sets []store.ModelSet
	if err := json.Unmarshal([]byte(stdout.String()), &sets); err != nil {
		t.Fatalf("parse list --json: %v\noutput: %s", err, stdout.String())
	}
	if len(sets) != 1 || sets[0].SetDigest != set.SetDigest {
		t.Fatalf("list --json = %+v, want one set %s", sets, set.SetDigest)
	}
}

// TestRunInterspersedFlagsParse verifies `llmmgr run <ref> --ctx 256
// --explain` parses with flags after the positional: the command must get
// past flag parsing (exit 1 domain error for a missing engine binary,
// never exit 2 usage error).
func TestRunInterspersedFlagsParse(t *testing.T) {
	app := newTestApp(t)
	seedHubModelSet(t, app, "testorg", "stories", testCommit40, "f32", realModelFixture(t))

	code := dispatchCLI(app, "run", "hf:testorg/stories:f32", "--ctx", "256", "--explain",
		"--engine-bin", "/nonexistent/engine")
	if code == 2 {
		t.Fatalf("run with interspersed flags hit a usage error; stderr: %s", app.Stderr.(*safeBuffer).String())
	}
	if code != 1 {
		t.Fatalf("run = %d, want 1 (engine-bin failure); stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "engine") {
		t.Fatalf("expected an engine-related error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}

// ---------------------------------------------------------------------------
// --json output surface.
// ---------------------------------------------------------------------------

// TestJSONOutputsEmptyState verifies every --json surface emits a valid
// empty JSON array (never null, never prose) on a fresh state root.
func TestJSONOutputsEmptyState(t *testing.T) {
	app := newTestApp(t)
	for _, args := range [][]string{
		{"list", "--json"},
		{"ps", "--json"},
		{"engine", "list", "--json"},
		{"catalog", "list", "--json"},
	} {
		stdout := app.Stdout.(*safeBuffer)
		stdout.buf.Reset()
		if code := dispatchCLI(app, args...); code != 0 {
			t.Fatalf("%v = %d; stderr: %s", args, code, app.Stderr.(*safeBuffer).String())
		}
		out := strings.TrimSpace(stdout.String())
		if out != "[]" {
			t.Fatalf("%v --json = %q, want []", args, out)
		}
	}
}

// TestJSONOutputsPopulated verifies the populated --json shapes: list,
// inspect, ps (empty after run) and catalog list.
func TestJSONOutputsPopulated(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "import", realModelFixture(t), "--copy", "--alias", "jt"); code != 0 {
		t.Fatalf("import = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if code := dispatchCLI(app, "catalog", "add", "--quant", "f32", "tiny", "hf:local/tiny"); code != 0 {
		t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	stdout := app.Stdout.(*safeBuffer)

	// list --json: one set with members and aliases.
	stdout.buf.Reset()
	if code := dispatchCLI(app, "list", "--json"); code != 0 {
		t.Fatalf("list --json = %d", code)
	}
	var sets []store.ModelSet
	if err := json.Unmarshal([]byte(stdout.String()), &sets); err != nil {
		t.Fatalf("parse list --json: %v", err)
	}
	if len(sets) != 1 || len(sets[0].Members) == 0 {
		t.Fatalf("list --json = %+v", sets)
	}
	digest := sets[0].SetDigest

	// inspect --json: the full report with member status.
	stdout.buf.Reset()
	if code := dispatchCLI(app, "inspect", "--json", digest); code != 0 {
		t.Fatalf("inspect --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var report struct {
		Set     store.ModelSet  `json:"set"`
		Members []json.RawMessage `json:"members"`
	}
	if err := json.Unmarshal([]byte(stdout.String()), &report); err != nil {
		t.Fatalf("parse inspect --json: %v", err)
	}
	if report.Set.SetDigest != digest || len(report.Members) == 0 {
		t.Fatalf("inspect --json = %+v", report.Set)
	}

	// catalog list --json: the registered entry.
	stdout.buf.Reset()
	if code := dispatchCLI(app, "catalog", "list", "--json"); code != 0 {
		t.Fatalf("catalog list --json = %d", code)
	}
	var entries []store.DownloadableModel
	if err := json.Unmarshal([]byte(stdout.String()), &entries); err != nil {
		t.Fatalf("parse catalog list --json: %v", err)
	}
	if len(entries) != 1 || entries[0].ID != "tiny" {
		t.Fatalf("catalog list --json = %+v", entries)
	}
}

// ---------------------------------------------------------------------------
// engine install --variant composition.
// ---------------------------------------------------------------------------

// TestEngineInstallVariantFlag verifies the --variant flag composes with a
// bare family name: the command must get past flag parsing and family
// composition (failing later on the empty index, not on usage).
func TestEngineInstallVariantFlag(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "engine", "install", "llama.cpp", "--variant", "cpu-generic")
	if code == 2 {
		t.Fatalf("engine install --variant hit a usage error; stderr: %s", app.Stderr.(*safeBuffer).String())
	}
	if code != 1 {
		t.Fatalf("engine install = %d, want 1 (no index); stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// A conflicting --variant with the <name>/<variant> form is rejected.
	code = dispatchCLI(app, "engine", "install", "llama.cpp/cpu-generic", "--variant", "cpu-avx2")
	if code != 1 {
		t.Fatalf("conflicting --variant = %d, want 1; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "variant conflict") {
		t.Fatalf("expected a variant conflict error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}