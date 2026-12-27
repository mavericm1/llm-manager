package main

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/modelstore"
)

func TestVerifyOffline(t *testing.T) {
	app := newTestApp(t)
	models := mustModelManager(t, app)
	source := copyModelFixture(t)
	for _, copyFiles := range []bool{true, false} {
		if _, err := models.Import(t.Context(), source, modelstore.ImportOptions{Copy: copyFiles}); err != nil {
			t.Fatal(err)
		}
	}
	check := func(wantCode int) []modelstore.Verification {
		t.Helper()
		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "verify", "--all", "--json"); code != wantCode {
			t.Fatalf("exit %d: %s", code, app.Stderr)
		}
		var rows []modelstore.Verification
		out := app.Stdout.(*safeBuffer).String()
		if err := json.Unmarshal([]byte(out), &rows); err != nil || len(rows) != 2 || strings.Contains(out, source) {
			t.Fatalf("report: %s (%v)", out, err)
		}
		return rows
	}
	for _, r := range check(0) {
		if !r.OK || r.Members[0].ActualSHA256 != r.Members[0].ExpectedSHA256 {
			t.Fatalf("clean: %+v", r)
		}
	}
	data, err := os.ReadFile(source)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)-1] ^= 1
	if err := os.WriteFile(source, data, 0600); err != nil {
		t.Fatal(err)
	}
	rows := check(1)
	if rows[0].OK == rows[1].OK {
		t.Fatalf("expected exactly one bad set: %+v", rows)
	}
	for _, r := range rows {
		if r.OK {
			continue
		}
		if r.Members[0].Status != "digest_mismatch" {
			t.Fatalf("changed bytes: %+v", r)
		}
		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "verify", r.SetDigest[:12]); code != 1 || !strings.Contains(app.Stdout.(*safeBuffer).String(), "digest_mismatch") {
			t.Fatalf("text report: %d %s", code, app.Stdout)
		}
	}
}

func TestVerifyArguments(t *testing.T) {
	for _, args := range [][]string{{"verify"}, {"verify", " "}, {"verify", "--all", "query"}, {"verify", "one", "two"}} {
		if code := dispatchCLI(newTestApp(t), args...); code != 2 {
			t.Errorf("%v: exit %d", args, code)
		}
	}
	app := newTestApp(t)
	if code := dispatchCLI(app, "verify", "--json", "--all"); code != 0 || strings.TrimSpace(app.Stdout.(*safeBuffer).String()) != "[]" {
		t.Fatalf("empty inventory: %d %s", code, app.Stdout)
	}
}
