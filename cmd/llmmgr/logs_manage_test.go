package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestLogsCLIHelpAndBackwardsCompat(t *testing.T) {
	// Help forms for logs, logs prune, and logs rm.
	helpCases := []struct {
		args     []string
		contains []string
	}{
		{[]string{"logs", "--help"}, []string{"llmmgr logs", "prune", "rm"}},
		{[]string{"logs", "-h"}, []string{"llmmgr logs", "prune", "rm"}},
		{[]string{"logs", "help"}, []string{"llmmgr logs", "prune", "rm"}},
		{[]string{"logs", "prune", "--help"}, []string{"llmmgr logs prune", "--dry-run"}},
		{[]string{"logs", "prune", "--dry-run", "--help"}, []string{"llmmgr logs prune", "--dry-run"}},
		{[]string{"logs", "rm", "--help"}, []string{"llmmgr logs rm", "--force"}},
		{[]string{"logs", "rm", "example", "--force", "-h"}, []string{"llmmgr logs rm", "--force"}},
	}
	for _, tc := range helpCases {
		t.Run(strings.Join(tc.args, " "), func(t *testing.T) {
			app := newTestApp(t)
			if code := dispatchCLI(app, tc.args...); code != 0 {
				t.Fatalf("llmmgr %s = %d, want 0; stderr: %s",
					strings.Join(tc.args, " "), code, app.Stderr.(*safeBuffer).String())
			}
			out := app.Stdout.(*safeBuffer).String()
			if errOut := app.Stderr.(*safeBuffer).String(); errOut != "" {
				t.Errorf("unexpected stderr on help: %q", errOut)
			}
			for _, want := range tc.contains {
				if !strings.Contains(out, want) {
					t.Errorf("stdout missing %q:\n%s", want, out)
				}
			}
		})
	}

	for _, subcommand := range []string{"prune", "rm", "remove", "delete"} {
		t.Run(subcommand+" invalid flag after help", func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, "logs", subcommand, "-h", "--bogus")
			out, errOut := app.Stdout.(*safeBuffer).String(), app.Stderr.(*safeBuffer).String()
			if code != 2 || out != "" || !strings.Contains(errOut, "bogus") || strings.Count(errOut, "usage: llmmgr logs ") != 1 {
				t.Errorf("exit %d stdout %q stderr %q", code, out, errOut)
			}
		})
	}

	// Backwards-compatible list and read.
	app := newTestApp(t)
	logsDir := app.Paths.LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}
	if err := os.WriteFile(filepath.Join(logsDir, "inst-1.log"), []byte("line one\nline two\n"), 0o600); err != nil {
		t.Fatalf("write log: %v", err)
	}

	if code := dispatchCLI(app, "logs"); code != 0 {
		t.Fatalf("llmmgr logs = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if out := app.Stdout.(*safeBuffer).String(); !strings.Contains(out, "inst-1") {
		t.Errorf("llmmgr logs output = %q, want inst-1", out)
	}

	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "logs", "--tail", "64", "inst-1"); code != 0 {
		t.Fatalf("llmmgr logs --tail 64 inst-1 = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if out := app.Stdout.(*safeBuffer).String(); !strings.Contains(out, "line two") {
		t.Errorf("llmmgr logs inst-1 output = %q, want line two", out)
	}
}

func TestLogsCLIPruneAndDryRun(t *testing.T) {
	app := newTestApp(t)
	logsDir := app.Paths.LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}

	_ = os.WriteFile(filepath.Join(logsDir, "old-1.log"), []byte("123456"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "old-2.log"), []byte("1234567890"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "live-1.log"), []byte("active engine\n"), 0o600)

	seedLiveLease(t, app, store.ProcessLease{
		LeaseID:        "live-1",
		WorkloadID:     "live",
		ModelSetDigest: strings.Repeat("a", 64),
		EngineDigest:   strings.Repeat("b", 64),
		Endpoint:       "127.0.0.1:38388",
		State:          "ready",
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
	})

	// Escaping symlink must never be followed or deleted.
	outside := filepath.Join(t.TempDir(), "outside.txt")
	_ = os.WriteFile(outside, []byte("do not delete\n"), 0o600)
	_ = os.Symlink(outside, filepath.Join(logsDir, "escape.log"))

	// 1. Dry-run reports 2 logs, 16 B, keeping 1 active, deletes nothing.
	if code := dispatchCLI(app, "logs", "prune", "--dry-run"); code != 0 {
		t.Fatalf("logs prune --dry-run = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "would prune 2 inactive log(s)") || !strings.Contains(out, "16 B") || !strings.Contains(out, "keeping 1 active") {
		t.Errorf("dry-run output = %q", out)
	}
	if _, err := os.Stat(filepath.Join(logsDir, "old-1.log")); err != nil {
		t.Fatalf("dry-run deleted old-1.log: %v", err)
	}

	// 2. Real prune removes inactive logs, preserves active lease & outside target.
	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "logs", "prune"); code != 0 {
		t.Fatalf("logs prune = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out = app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "pruned 2 inactive log(s)") || !strings.Contains(out, "freed 16 B") || !strings.Contains(out, "kept 1 active") {
		t.Errorf("prune output = %q", out)
	}
	if _, err := os.Stat(filepath.Join(logsDir, "old-1.log")); !os.IsNotExist(err) {
		t.Errorf("old-1.log should be deleted")
	}
	if _, err := os.Stat(filepath.Join(logsDir, "old-2.log")); !os.IsNotExist(err) {
		t.Errorf("old-2.log should be deleted")
	}
	if _, err := os.Stat(filepath.Join(logsDir, "live-1.log")); err != nil {
		t.Errorf("live-1.log must be preserved: %v", err)
	}
	if _, err := os.Stat(outside); err != nil {
		t.Errorf("outside symlink target must be preserved: %v", err)
	}

	// 3. Second prune reports nothing to prune.
	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "logs", "prune"); code != 0 {
		t.Fatalf("second logs prune = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if out := app.Stdout.(*safeBuffer).String(); !strings.Contains(out, "nothing to prune") {
		t.Errorf("second prune output = %q, want nothing to prune", out)
	}
}

func TestLogsCLIRmAliasesForceAndSafety(t *testing.T) {
	app := newTestApp(t)
	logsDir := app.Paths.LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}

	_ = os.WriteFile(filepath.Join(logsDir, "a.log"), []byte("aaa"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "b.log"), []byte("bbbb"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "c.log"), []byte("ccccc"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "d.log"), []byte("dddddd"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "active-1.log"), []byte("running\n"), 0o600)

	seedLiveLease(t, app, store.ProcessLease{
		LeaseID:        "active-1",
		WorkloadID:     "active",
		ModelSetDigest: strings.Repeat("a", 64),
		EngineDigest:   strings.Repeat("b", 64),
		Endpoint:       "127.0.0.1:38389",
		State:          "ready",
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
	})

	// Missing argument -> exit 2.
	if code := dispatchCLI(app, "logs", "rm"); code != 2 {
		t.Fatalf("logs rm (no args) = %d, want 2", code)
	}

	// Delete multiple logs (stem and .log suffix).
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "logs", "rm", "a", "b.log"); code != 0 {
		t.Fatalf("logs rm a b.log = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if _, err := os.Stat(filepath.Join(logsDir, "a.log")); !os.IsNotExist(err) {
		t.Errorf("a.log still exists")
	}
	if _, err := os.Stat(filepath.Join(logsDir, "b.log")); !os.IsNotExist(err) {
		t.Errorf("b.log still exists")
	}

	// Aliases: delete and remove.
	if code := dispatchCLI(app, "logs", "delete", "c"); code != 0 {
		t.Fatalf("logs delete c = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if code := dispatchCLI(app, "logs", "remove", "d.log"); code != 0 {
		t.Fatalf("logs remove d.log = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// Refuse active log without --force.
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "logs", "rm", "active-1"); code != 1 {
		t.Fatalf("logs rm active-1 = %d, want 1", code)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "active") {
		t.Errorf("stderr = %q, want active refusal message", app.Stderr.(*safeBuffer).String())
	}
	if _, err := os.Stat(filepath.Join(logsDir, "active-1.log")); err != nil {
		t.Fatalf("active-1.log was removed without --force: %v", err)
	}

	// Allow active log with --force.
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "logs", "rm", "--force", "active-1"); code != 0 {
		t.Fatalf("logs rm --force active-1 = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if _, err := os.Stat(filepath.Join(logsDir, "active-1.log")); !os.IsNotExist(err) {
		t.Errorf("active-1.log still exists after --force")
	}

	// Reject path traversal and escaping symlink even with --force.
	outside := filepath.Join(t.TempDir(), "secret.txt")
	_ = os.WriteFile(outside, []byte("secret\n"), 0o600)
	_ = os.Symlink(outside, filepath.Join(logsDir, "escape.log"))

	if code := dispatchCLI(app, "logs", "rm", "--force", "../secret"); code != 1 {
		t.Fatalf("logs rm ../secret = %d, want 1", code)
	}
	if code := dispatchCLI(app, "logs", "rm", "--force", "escape"); code != 1 {
		t.Fatalf("logs rm escape = %d, want 1", code)
	}
	if _, err := os.Stat(outside); err != nil {
		t.Fatalf("outside target damaged: %v", err)
	}
}
