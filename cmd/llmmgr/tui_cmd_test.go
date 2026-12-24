package main

import (
	"strings"
	"testing"
)

func TestTUICmdUnknownTab(t *testing.T) {
	app := newTestApp(t)
	code := dispatch(app, []string{"tui", "--tab", "bogus"})
	if code != 2 {
		t.Fatalf("tui --tab bogus exit code = %d, want 2", code)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "unknown --tab") {
		t.Fatalf("tui --tab bogus stderr missing error:\n%s", app.Stderr.(*safeBuffer).String())
	}
}

func TestTUICmdUnknownFlag(t *testing.T) {
	app := newTestApp(t)
	code := dispatch(app, []string{"tui", "--nope"})
	if code != 2 {
		t.Fatalf("tui --nope exit code = %d, want 2", code)
	}
}
