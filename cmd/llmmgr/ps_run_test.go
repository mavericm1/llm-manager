package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/store"
)

// This file is the Step A CLI gate:
//
//   - TestPsPrintsLeaseIDUnderInstance proves `llmmgr ps` prints the exact
//     lease ID (<workload>-N) under INSTANCE — the identifier
//     `llmmgr logs <instance>` accepts (the former WorkloadID rendering
//     dropped the per-process "-N" suffix and named no log file),
//   - TestDefaultRunAlias unit-tests the run alias derivation and
//     sanitization,
//   - TestRunWiresPublicModelID proves `run` passes the alias (default and
//     explicit --alias) into the workload as PublicModelID, observed
//     through the engine command line the supervisor actually spawns.

// seedLiveLease records one lease for the TEST process itself (current PID
// + the real process start identity), so the supervisor's stale-lease
// reconciliation (PID alive AND start time matching) keeps it.
func seedLiveLease(t *testing.T, app *App, lease store.ProcessLease) {
	t.Helper()
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("read process start time: %v", err)
	}
	lease.PID = os.Getpid()
	lease.ProcStartTime = start
	err = app.Stores().EngineInventory().Update(context.Background(), func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, lease)
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineInventory lease: %v", err)
	}
}

func TestPsPrintsLeaseIDUnderInstance(t *testing.T) {
	app := newTestApp(t)
	seedLiveLease(t, app, store.ProcessLease{
		LeaseID:        "abc-1",
		WorkloadID:     "abc",
		ModelSetDigest: strings.Repeat("a", 64),
		EngineDigest:   strings.Repeat("b", 64),
		Endpoint:       "127.0.0.1:38388",
		State:          "ready",
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
	})

	if code := dispatchCLI(app, "ps"); code != 0 {
		t.Fatalf("ps = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 2 {
		t.Fatalf("ps output = %q, want a header plus exactly one lease row", out)
	}
	if !strings.Contains(lines[0], "INSTANCE") {
		t.Fatalf("ps header = %q, want an INSTANCE column", lines[0])
	}
	fields := strings.Fields(lines[1])
	if len(fields) == 0 || fields[0] != "abc-1" {
		t.Fatalf("ps INSTANCE column = %q, want the lease ID %q (the exact id 'llmmgr logs <instance>' accepts)",
			fields, "abc-1")
	}
}

func TestDefaultRunAlias(t *testing.T) {
	set := store.ModelSet{Org: "org", Repo: "repo", Quant: "Q4_K_M"}
	cases := []struct {
		name  string
		query string
		set   store.ModelSet
		want  string
	}{
		{"bare alias query passes through", "tiny", set, "tiny"},
		{"hf: prefix is stripped", "hf:org/repo:Q4_K_M", set, "org/repo:Q4_K_M"},
		{"local: prefix is stripped", "local:tiny", set, "tiny"},
		{"commas and control characters are sanitized out", "hf:or,g/re,po\t\x7f", set, "org/repo"},
		{"query without usable identity falls back to set.Repo", "hf:", set, "repo"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := defaultRunAlias(tc.query, tc.set)
			if got != tc.want {
				t.Errorf("defaultRunAlias(%q) = %q, want %q", tc.query, got, tc.want)
			}
			// The derived ID must always survive the adapters'
			// validatePublicModelID rules: no commas, no control chars.
			if strings.ContainsAny(got, ",") {
				t.Errorf("defaultRunAlias(%q) = %q, must not contain a comma", tc.query, got)
			}
			for i := 0; i < len(got); i++ {
				if got[i] <= 0x20 || got[i] == 0x7f {
					t.Errorf("defaultRunAlias(%q) = %q, must not contain control characters", tc.query, got)
				}
			}
		})
	}
}

// TestRunWiresPublicModelID drives the real `run` command against a fake
// engine binary that records its command line: the llama adapter appends
// "--alias <PublicModelID>" only when the workload carries a public ID, so
// the captured argv proves the wiring end to end (both the default derived
// alias and an explicit --alias). The fake engine exits immediately, so
// the supervisor's readiness race fails the start (exit 1) — the captured
// arguments are the assertion, not the exit code.
func TestRunWiresPublicModelID(t *testing.T) {
	cases := []struct {
		name      string
		extra     []string
		wantAlias string
	}{
		{"default alias derived from the query", nil, "testorg/stories:f32"},
		{"explicit --alias wins", []string{"--alias", "my-model"}, "my-model"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			app := newTestApp(t)
			seedHubModelSet(t, app, "testorg", "stories", testCommit40, "f32", realModelFixture(t))

			capture := filepath.Join(t.TempDir(), "args.txt")
			script := filepath.Join(t.TempDir(), "fake-engine")
			body := "#!/bin/sh\nprintf '%s\\n' \"$@\" > " + capture + "\nexit 0\n"
			if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
				t.Fatalf("write fake engine: %v", err)
			}

			args := append([]string{"run", "hf:testorg/stories:f32", "--engine-bin", script}, tc.extra...)
			code := dispatchCLI(app, args...)
			if code != 1 {
				t.Fatalf("run = %d, want 1 (the fake engine exits before readiness); stderr: %s",
					code, app.Stderr.(*safeBuffer).String())
			}
			data, err := os.ReadFile(capture)
			if err != nil {
				t.Fatalf("read captured engine args: %v (stderr: %s)", err, app.Stderr.(*safeBuffer).String())
			}
			fields := strings.Fields(string(data))
			idx := -1
			for i, f := range fields {
				if f == "--alias" {
					idx = i
					break
				}
			}
			if idx < 0 || idx+1 >= len(fields) {
				t.Fatalf("engine command line carries no --alias: %q (stderr: %s)",
					string(data), app.Stderr.(*safeBuffer).String())
			}
			if fields[idx+1] != tc.wantAlias {
				t.Errorf("--alias = %q, want %q", fields[idx+1], tc.wantAlias)
			}
		})
	}
}
