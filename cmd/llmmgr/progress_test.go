package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/modelstore"
)

// ---------------------------------------------------------------------------
// Deterministic fake clock for the progress renderer.
// ---------------------------------------------------------------------------

type fakeClock struct {
	now time.Time
}

func (c *fakeClock) Now() time.Time { return c.now }

func (c *fakeClock) Advance(d time.Duration) { c.now = c.now.Add(d) }

// newTestRenderer builds a renderer writing to buf with a forced TTY mode
// and the injected fake clock.
func newTestRenderer(buf *bytes.Buffer, forceTTY bool, clock *fakeClock) *ProgressRenderer {
	r := NewProgressRenderer(buf)
	r.ForceTTY = &forceTTY
	r.Clock = clock.Now
	return r
}

const (
	mib = 1 << 20
	gib = 1 << 30
)

// ---------------------------------------------------------------------------
// TTY mode: single-line \r bar, accurate rate (resumed bytes EXCLUDED),
// accurate ETA, >= 100ms throttling and the final newline.
// ---------------------------------------------------------------------------

func TestProgressRendererTTYBar(t *testing.T) {
	var buf bytes.Buffer
	clock := &fakeClock{now: time.Unix(1700000000, 0).UTC()}
	r := newTestRenderer(&buf, true, clock)

	// probing → downloading frames at a deterministic cadence.
	r.Notify(progressInput{Phase: "probing", Label: "llama.cpp/cpu-avx2", URL: "https://registry.example/engine.tar.zst"})
	clock.Advance(time.Second)
	r.Notify(progressInput{Phase: "downloading", Label: "llama.cpp/cpu-avx2", BytesTransferred: 10 * mib, TotalBytes: 100 * mib})
	clock.Advance(10 * time.Second)
	r.Notify(progressInput{Phase: "downloading", Label: "llama.cpp/cpu-avx2", BytesTransferred: 70 * mib, TotalBytes: 100 * mib})

	out := buf.String()
	if !strings.Contains(out, "\r") {
		t.Fatalf("TTY mode must rewrite a single line with \\r:\n%q", out)
	}
	// Bar frame: percentage, human-readable sizes.
	if !strings.Contains(out, "[") || !strings.Contains(out, "]") {
		t.Errorf("TTY bar brackets missing:\n%q", out)
	}
	if !strings.Contains(out, "70%") {
		t.Errorf("TTY bar missing the 70%% percentage:\n%q", out)
	}
	if !strings.Contains(out, "70.0 MiB / 100 MiB") {
		t.Errorf("TTY bar missing human-readable sizes:\n%q", out)
	}
	// Rate: (70-10) MiB over 10s = 6.0 MiB/s.
	if !strings.Contains(out, "6.0 MiB/s") {
		t.Errorf("TTY bar missing the 6.0 MiB/s rate:\n%q", out)
	}
	// ETA: 30 MiB remaining at 6.0 MiB/s = 5s.
	if !strings.Contains(out, "ETA 5s") {
		t.Errorf("TTY bar missing ETA 5s:\n%q", out)
	}

	// Completion terminates the bar with a newline.
	clock.Advance(time.Second)
	r.Notify(progressInput{Phase: "verifying", Label: "llama.cpp/cpu-avx2", BytesTransferred: 100 * mib, TotalBytes: 100 * mib})
	clock.Advance(time.Second)
	r.Notify(progressInput{Phase: "complete", Label: "llama.cpp/cpu-avx2", BytesTransferred: 100 * mib, TotalBytes: 100 * mib})
	out = buf.String()
	if !strings.HasSuffix(out, "\n") {
		t.Errorf("verifying/complete must end with a newline:\n%q", out)
	}
	if !strings.Contains(out, "verifying 100 MiB") {
		t.Errorf("verifying line missing:\n%q", out)
	}
	if !strings.Contains(out, "complete: 100 MiB in 12s (8.3 MiB/s)") {
		t.Errorf("complete line missing the elapsed time and average rate:\n%q", out)
	}
}

func TestProgressRendererTTYRateExcludesResumedBytes(t *testing.T) {
	var buf bytes.Buffer
	clock := &fakeClock{now: time.Unix(1700000000, 0).UTC()}
	r := newTestRenderer(&buf, true, clock)

	// A resumed transfer: 1 GiB already on disk, 1 GiB total.
	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: 1 * gib, ResumedFrom: 1 * gib, TotalBytes: 2 * gib})
	clock.Advance(10 * time.Second)
	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: int64(1.5 * gib), ResumedFrom: 1 * gib, TotalBytes: 2 * gib})

	out := buf.String()
	// Correct: 512 MiB newly downloaded over 10s = 51.2 MiB/s.
	if !strings.Contains(out, "51.2 MiB/s") {
		t.Errorf("rate must count only newly downloaded bytes (51.2 MiB/s), got:\n%q", out)
	}
	// Wrong (resumed bytes counted as instant bandwidth): 1.5 GiB / 10s.
	if strings.Contains(out, "153.6 MiB/s") {
		t.Errorf("resumed bytes must NOT count toward the rate:\n%q", out)
	}
	if !strings.Contains(out, "(resumed)") {
		t.Errorf("resumed transfers must print (resumed):\n%q", out)
	}
}

func TestProgressRendererTTYThrottle(t *testing.T) {
	var buf bytes.Buffer
	clock := &fakeClock{now: time.Unix(1700000000, 0).UTC()}
	r := newTestRenderer(&buf, true, clock)

	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: 10 * mib, TotalBytes: 100 * mib})
	frames := strings.Count(buf.String(), "\r")
	if frames != 1 {
		t.Fatalf("first downloading frame must render, got %d \\r", frames)
	}

	// 50ms later: throttled (< 100ms, same phase) → no new frame.
	clock.Advance(50 * time.Millisecond)
	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: 20 * mib, TotalBytes: 100 * mib})
	if got := strings.Count(buf.String(), "\r"); got != frames {
		t.Errorf("a 50ms-later frame must be throttled, got %d \\r (want %d)", got, frames)
	}

	// 150ms after the first frame (>= 100ms since last render) → renders.
	clock.Advance(100 * time.Millisecond)
	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: 30 * mib, TotalBytes: 100 * mib})
	if got := strings.Count(buf.String(), "\r"); got != frames+1 {
		t.Errorf("a >= 100ms-later frame must render, got %d \\r (want %d)", got, frames+1)
	}

	// A phase change (verifying) always renders regardless of the throttle.
	r.Notify(progressInput{Phase: "verifying", Label: "model.gguf", BytesTransferred: 100 * mib, TotalBytes: 100 * mib})
	if got := strings.Count(buf.String(), "\r"); got != frames+2 {
		t.Errorf("a phase change must always render, got %d \\r (want %d)", got, frames+2)
	}
}

// ---------------------------------------------------------------------------
// Non-TTY mode: zero carriage returns, clean milestone lines.
// ---------------------------------------------------------------------------

func TestProgressRendererNonTTYMilestones(t *testing.T) {
	var buf bytes.Buffer
	clock := &fakeClock{now: time.Unix(1700000000, 0).UTC()}
	r := newTestRenderer(&buf, false, clock)

	r.Notify(progressInput{Phase: "probing", Label: "model.gguf", URL: "https://cdn.example/model.gguf"})
	for _, bt := range []int64{mib / 2, 25 * mib, 50 * mib, 75 * mib, 100 * mib} {
		clock.Advance(time.Second)
		r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: bt, TotalBytes: 100 * mib})
	}
	clock.Advance(time.Second)
	r.Notify(progressInput{Phase: "verifying", Label: "model.gguf", BytesTransferred: 100 * mib, TotalBytes: 100 * mib})
	r.Notify(progressInput{Phase: "complete", Label: "model.gguf", BytesTransferred: 100 * mib, TotalBytes: 100 * mib})

	out := buf.String()
	if strings.Contains(out, "\r") {
		t.Fatalf("non-TTY mode must never emit carriage returns:\n%q", out)
	}
	for _, want := range []string{
		"downloading 0% (512 KiB / 100 MiB)",
		"downloading 25% (25.0 MiB / 100 MiB",
		"downloading 50% (50.0 MiB / 100 MiB",
		"downloading 75% (75.0 MiB / 100 MiB",
		"downloading 100% (100 MiB / 100 MiB",
		"verifying 100 MiB",
		"complete:",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("non-TTY output missing %q:\n%s", want, out)
		}
	}
	// Every line is newline-terminated and none is a bare \r update.
	for _, line := range strings.Split(strings.TrimSuffix(out, "\n"), "\n") {
		if line == "" {
			t.Errorf("non-TTY output contains an empty line:\n%q", out)
		}
	}
}

func TestProgressRendererNonTTYUnknownTotal(t *testing.T) {
	var buf bytes.Buffer
	clock := &fakeClock{now: time.Unix(1700000000, 0).UTC()}
	r := newTestRenderer(&buf, false, clock)

	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: 50 * mib, TotalBytes: 0})
	clock.Advance(10 * time.Second)
	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: 120 * mib, TotalBytes: 0})

	out := buf.String()
	if strings.Contains(out, "\r") {
		t.Fatalf("non-TTY mode must never emit carriage returns:\n%q", out)
	}
	if strings.Contains(out, "%") {
		t.Errorf("unknown total must not print a bogus percentage:\n%s", out)
	}
	if strings.Contains(out, "ETA") {
		t.Errorf("unknown total must not print an ETA:\n%s", out)
	}
	if !strings.Contains(out, "downloading 50.0 MiB") {
		t.Errorf("unknown total must print the transferred bytes:\n%s", out)
	}
	// 70 MiB newly downloaded over 10s = 7.0 MiB/s.
	if !strings.Contains(out, "7.0 MiB/s") {
		t.Errorf("unknown total must print the rate:\n%s", out)
	}
}

func TestProgressRendererResumedMarkerNonTTY(t *testing.T) {
	var buf bytes.Buffer
	clock := &fakeClock{now: time.Unix(1700000000, 0).UTC()}
	r := newTestRenderer(&buf, false, clock)

	r.Notify(progressInput{Phase: "downloading", Label: "model.gguf", BytesTransferred: 60 * mib, ResumedFrom: 50 * mib, TotalBytes: 100 * mib})
	out := buf.String()
	if !strings.Contains(out, "(resumed)") {
		t.Errorf("resumed transfers must print (resumed) cleanly:\n%s", out)
	}
	if !strings.Contains(out, "downloading 60% (60.0 MiB / 100 MiB") {
		t.Errorf("resumed milestone line unexpected:\n%s", out)
	}
}

// ---------------------------------------------------------------------------
// Secret safety: signed query strings never reach any rendered output.
// ---------------------------------------------------------------------------

func TestProgressRendererSecretSafety(t *testing.T) {
	const secret = "SECRET"
	signedURL := "https://cdn.example/obj?X-Amz-Signature=" + secret + "&X-Amz-Credential=TOKEN"
	for _, forceTTY := range []bool{true, false} {
		name := "non-tty"
		if forceTTY {
			name = "tty"
		}
		t.Run(name, func(t *testing.T) {
			var buf bytes.Buffer
			clock := &fakeClock{now: time.Unix(1700000000, 0).UTC()}
			r := newTestRenderer(&buf, forceTTY, clock)

			r.Notify(progressInput{Phase: "probing", Label: "llama.cpp/cpu-avx2", URL: signedURL})
			clock.Advance(time.Second)
			r.Notify(progressInput{Phase: "downloading", Label: "llama.cpp/cpu-avx2", URL: signedURL, BytesTransferred: 10 * mib, TotalBytes: 100 * mib})
			r.Notify(progressInput{Phase: "verifying", Label: "llama.cpp/cpu-avx2", URL: signedURL, BytesTransferred: 100 * mib, TotalBytes: 100 * mib})
			r.Notify(progressInput{Phase: "complete", Label: "llama.cpp/cpu-avx2", URL: signedURL, BytesTransferred: 100 * mib, TotalBytes: 100 * mib})

			out := buf.String()
			if strings.Contains(out, secret) {
				t.Errorf("signed query string leaked into rendered output:\n%s", out)
			}
			if strings.Contains(out, "TOKEN") {
				t.Errorf("signed credential leaked into rendered output:\n%s", out)
			}
			// The redacted origin survives (the URL stays informative).
			if !strings.Contains(out, "https://cdn.example/obj") {
				t.Errorf("redacted URL missing from the probing line:\n%s", out)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Pull progress wiring: app.pullProgress writes to Stderr ONLY.
// ---------------------------------------------------------------------------

func TestPullProgressWritesOnlyToStderr(t *testing.T) {
	app := newTestApp(t)
	app.pullProgress(modelstore.PullProgress{
		Phase:            modelstore.PullPhaseDownloading,
		RelativePath:     "model.gguf",
		BytesTransferred: 25 * mib,
		TotalBytes:       100 * mib,
		MembersDone:      0,
		MembersTotal:     2,
	})
	app.pullProgress(modelstore.PullProgress{
		Phase:        modelstore.PullPhaseComplete,
		MembersDone:  2,
		MembersTotal: 2,
	})
	if out := app.Stdout.(*safeBuffer).String(); out != "" {
		t.Errorf("pull progress must never touch stdout:\n%s", out)
	}
	errOut := app.Stderr.(*safeBuffer).String()
	if !strings.Contains(errOut, "downloading 25% (25.0 MiB / 100 MiB) (0/2 members)") {
		t.Errorf("pull progress missing the member milestone line:\n%s", errOut)
	}
	if !strings.Contains(errOut, "complete (2/2 members)") {
		t.Errorf("pull progress missing the set-level complete line:\n%s", errOut)
	}
}

// ---------------------------------------------------------------------------
// JSON stdout cleanliness: engine install-prebuilt --json keeps stdout a
// single parseable JSON document (progress, if any, is stderr-only).
// ---------------------------------------------------------------------------

func TestEngineInstallPrebuiltJSONStdoutClean(t *testing.T) {
	app := newTestApp(t)
	recipePath, assetPath, _ := writePrebuiltCLIRecipe(t)

	code := dispatchCLI(app, "engine", "install-prebuilt", recipePath, "--asset", assetPath, "--no-nixos-patch", "--json")
	if code != 0 {
		t.Fatalf("engine install-prebuilt --json = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	stdout := app.Stdout.(*safeBuffer).String()
	var row engineInstallPrebuiltJSON
	if err := json.Unmarshal([]byte(stdout), &row); err != nil {
		t.Fatalf("stdout is not parseable JSON %q: %v", stdout, err)
	}
	if row.Origin != "prebuilt-upstream" {
		t.Errorf("JSON row = %+v", row)
	}
	// Progress never leaks into stdout: the document is the whole stdout.
	if strings.Contains(stdout, "llmmgr:") {
		t.Errorf("stdout must contain only the JSON document:\n%s", stdout)
	}
}

// ---------------------------------------------------------------------------
// End-to-end installer OnProgress forwarding: a registry install downloads
// through the CLI and the progress lines land on Stderr (never Stdout).
// ---------------------------------------------------------------------------

func TestEngineInstallProgressOnStderr(t *testing.T) {
	app := newTestApp(t)
	fixtures := seedEngineFixtures(t, app, 1)

	code := installEngine(t, app, fixtures[0].digest)
	if code != 0 {
		t.Fatalf("engine install = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	errOut := app.Stderr.(*safeBuffer).String()
	// The installer forwarded the 1D progress events into the renderer:
	// probing + downloading milestone + verifying + complete on stderr.
	if !strings.Contains(errOut, "probing") {
		t.Errorf("engine install progress missing the probing line:\n%s", errOut)
	}
	if !strings.Contains(errOut, "downloading") {
		t.Errorf("engine install progress missing the downloading milestone:\n%s", errOut)
	}
	if !strings.Contains(errOut, "verifying") || !strings.Contains(errOut, "complete") {
		t.Errorf("engine install progress missing verifying/complete:\n%s", errOut)
	}
	// The label is the safe engine key, never a raw signed URL.
	if !strings.Contains(errOut, "llama.cpp/cpu-generic") {
		t.Errorf("engine install progress missing the engine label:\n%s", errOut)
	}
	// Stdout carries only the install result.
	stdout := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(stdout, "installed") {
		t.Errorf("engine install result missing from stdout:\n%s", stdout)
	}
	if strings.Contains(stdout, "downloading") || strings.Contains(stdout, "probing") {
		t.Errorf("progress must never reach stdout:\n%s", stdout)
	}
}
