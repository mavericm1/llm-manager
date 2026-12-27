package main

import (
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/modelstore"
)

func (a *App) outf(format string, args ...any) {
	a.ioMu.Lock()
	defer a.ioMu.Unlock()
	_, _ = fmt.Fprintf(a.Stdout, format, args...)
}

func (a *App) errf(format string, args ...any) {
	a.ioMu.Lock()
	defer a.ioMu.Unlock()
	_, _ = fmt.Fprintf(a.Stderr, format, args...)
}

// Number files across the command's model managers. Keep stdout usable
// for JSON and avoid exposing local paths or digests in progress logs.
func (a *App) withVerificationProgress(mgr *modelstore.Manager) *modelstore.Manager {
	mgr.OnVerification = func(reason string, total int64) func(int64) {
		file := a.verificationFiles.Add(1)
		return func(done int64) {
			a.errf("llmmgr: verifying imported file #%d %d/%d bytes (%s)\n", file, done, total, reason)
		}
	}
	mgr.OnCacheWarning = func(reason string) {
		a.errf("llmmgr: warning: imported model verification: %s\n", reason)
	}
	return mgr
}

// This file implements the single-line TTY download progress renderer and
// the non-TTY milestone fallback for every long download the CLI performs
// (pull, run, engine install / update / install-prebuilt and the cold-start
// auto-install). Pure Go stdlib only; the renderer writes EXCLUSIVELY to
// its configured writer (always app.Stderr in production), so the
// machine-readable --json stdout surface is never polluted.

// progressRenderInterval throttles TTY bar re-renders. Phase changes and
// completion always render regardless of the throttle.
const progressRenderInterval = 100 * time.Millisecond

// progressBarWidth is the fixed width of the TTY bar's bracketed track.
const progressBarWidth = 30

// progressMilestoneBytes is the spacing of the non-TTY milestone lines for
// downloads whose total size is unknown.
const progressMilestoneBytes = 64 << 20 // 64 MiB

// progressInput is the renderer's neutral progress notification. It mirrors
// download.ProgressEvent plus the CLI-facing label and member counters, so
// the same renderer serves the 1D transfer stream (engine installs) and the
// modelstore pull stream without either package knowing about the CLI.
type progressInput struct {
	// Phase is the transfer stage ("probing", "downloading", "verifying",
	// "complete", plus the modelstore pull phases).
	Phase string
	// Label is the safe display identity of the download (a member
	// relative path or an engine "<name>/<variant>" key). It is NEVER a
	// raw URL.
	Label string
	// URL is the optional source URL of the event. It is defensively
	// redacted with download.RedactURL before display, so signed CDN
	// query parameters can never reach any stream.
	URL string
	// BytesTransferred is the total bytes now held by the .partial file
	// (resumed prefix + newly downloaded bytes).
	BytesTransferred int64
	// ResumedFrom is the offset the current attempt resumed from.
	ResumedFrom int64
	// TotalBytes is the expected total size, or 0 when unknown.
	TotalBytes int64
	// MembersDone / MembersTotal are the modelstore pull member counters
	// (0 when not applicable).
	MembersDone  int
	MembersTotal int
}

// ProgressRenderer renders download progress on one stream:
//
//   - TTY mode: a crisp single-line "\r"-rewritten progress bar with
//     human-readable byte sizes, percentage, the rolling transfer rate and
//     the ETA, throttled to >= 100ms (phase changes and completion always
//     render), with the final newline on "verifying" / "complete";
//   - non-TTY mode (pipes, CI, tests): clean milestone lines (0% / 25% /
//     50% / 75% / 100% plus verifying / complete), never a carriage return.
//
// The zero value is NOT usable; build one with NewProgressRenderer. All
// writes go to the writer given at construction — never to stdout.
type ProgressRenderer struct {
	w io.Writer

	// ForceTTY overrides the TTY auto-detection when non-nil (tests inject
	// it to drive both modes deterministically).
	ForceTTY *bool
	// Clock supplies the renderer's "now". nil selects time.Now; tests
	// inject a fake clock for deterministic rate / ETA / throttle proofs.
	Clock func() time.Time

	// Per-transfer state (reset whenever the label changes or a new
	// attempt starts).
	label            string
	haveBase         bool
	baseFresh        int64
	baseTime         time.Time
	nextPct          int
	haveMilestone    bool
	lastMilestone    int64
	lastPhase        string
	haveLast         bool
	lastRender       time.Time
	lastLineLen      int
}

// NewProgressRenderer builds a renderer that writes exclusively to w.
func NewProgressRenderer(w io.Writer) *ProgressRenderer {
	return &ProgressRenderer{w: w}
}

// isTerminal reports whether w is a character device (a TTY): the
// auto-detection behind the single-line bar mode. Anything that is not an
// *os.File (pipes, buffers, tests) is non-TTY.
func isTerminal(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	fi, err := f.Stat()
	if err != nil {
		return false
	}
	return fi.Mode()&os.ModeCharDevice != 0
}

// now returns the renderer's clock reading.
func (r *ProgressRenderer) now() time.Time {
	if r.Clock != nil {
		return r.Clock()
	}
	return time.Now()
}

// tty reports the effective render mode.
func (r *ProgressRenderer) tty() bool {
	if r.ForceTTY != nil {
		return *r.ForceTTY
	}
	return isTerminal(r.w)
}

// resetFor clears the per-transfer state (rate baseline, milestones,
// throttle) and binds the renderer to label.
func (r *ProgressRenderer) resetFor(label string) {
	r.label = label
	r.haveBase = false
	r.baseFresh = 0
	r.baseTime = time.Time{}
	r.nextPct = 0
	r.haveMilestone = false
	r.lastMilestone = 0
	r.lastPhase = ""
	r.haveLast = false
	r.lastRender = time.Time{}
	r.lastLineLen = 0
}

// Notify renders one progress notification. It is safe to call from the
// transfer goroutine; the renderer keeps no locks of its own (one renderer
// per download stream).
func (r *ProgressRenderer) Notify(ev progressInput) {
	if ev.Label != r.label {
		r.resetFor(ev.Label)
	}
	tty := r.tty()
	now := r.now()
	switch ev.Phase {
	case "downloading":
		r.renderDownloading(ev, tty, now)
	case "verifying":
		r.emit(r.verifyLine(ev), tty, true, now)
	case "complete":
		r.emit(r.completeLine(ev, now), tty, true, now)
		// A finished transfer clears the per-transfer state so a re-pull
		// or re-install of the same label starts from a clean baseline.
		r.resetFor(ev.Label)
	case "probing":
		// A new attempt (including a mid-stream retry): the resume offset
		// may have moved, so the rate baseline restarts here.
		r.resetFor(ev.Label)
		r.emit(r.phaseLine(ev), tty, true, now)
	default:
		r.emit(r.phaseLine(ev), tty, true, now)
	}
	r.lastPhase = ev.Phase
}

// renderDownloading handles one throttled downloading event: the TTY bar
// or the non-TTY milestone lines.
func (r *ProgressRenderer) renderDownloading(ev progressInput, tty bool, now time.Time) {
	// The rate counts ONLY newly downloaded bytes: BytesTransferred
	// includes the resumed prefix, so the baseline excludes ResumedFrom
	// (resumed bytes are never counted as instant bandwidth).
	fresh := ev.BytesTransferred - ev.ResumedFrom
	if fresh < 0 {
		fresh = 0
	}
	if !r.haveBase {
		r.baseFresh, r.baseTime, r.haveBase = fresh, now, true
	}
	var rate float64
	if d := now.Sub(r.baseTime); d > 0 && fresh > r.baseFresh {
		rate = float64(fresh-r.baseFresh) / d.Seconds()
	}
	if tty {
		// Throttle: skip when the last render was < 100ms ago, unless the
		// phase just changed into "downloading" (first bar frame).
		if r.lastPhase == "downloading" && r.haveLast && now.Sub(r.lastRender) < progressRenderInterval {
			return
		}
		r.emit(r.barLine(ev, rate), tty, false, now)
		return
	}
	r.milestoneLine(ev, fresh, rate, now)
}

// emit writes one rendered line to the renderer's writer. TTY bar frames
// are prefixed with "\r" (in-place rewrite) and carry no newline until the
// final line; non-TTY lines always end with "\n" and NEVER contain a
// carriage return. In-place frames are padded to the previous frame's
// length so shorter updates erase stale remnants.
func (r *ProgressRenderer) emit(line string, tty, final bool, now time.Time) {
	r.lastRender, r.haveLast = now, true
	var b strings.Builder
	if tty {
		b.WriteByte('\r')
		if !final {
			if pad := r.lastLineLen - len(line); pad > 0 {
				line += strings.Repeat(" ", pad)
			}
			r.lastLineLen = len(line)
		}
	}
	b.WriteString(line)
	if final || !tty {
		b.WriteByte('\n')
	}
	_, _ = fmt.Fprint(r.w, b.String())
}

// barLine builds the single-line TTY progress bar frame.
func (r *ProgressRenderer) barLine(ev progressInput, rate float64) string {
	var b strings.Builder
	b.WriteString(progressPrefix(ev.Label))
	if ev.TotalBytes > 0 {
		pct := float64(ev.BytesTransferred) / float64(ev.TotalBytes) * 100
		if pct < 0 {
			pct = 0
		}
		if pct > 100 {
			pct = 100
		}
		filled := int(pct * progressBarWidth / 100)
		b.WriteString("[")
		b.WriteString(strings.Repeat("#", filled))
		b.WriteString(strings.Repeat("-", progressBarWidth-filled))
		b.WriteString("]")
		fmt.Fprintf(&b, " %3.0f%% %s / %s", pct, formatBytes(ev.BytesTransferred), formatBytes(ev.TotalBytes))
		if rate > 0 {
			fmt.Fprintf(&b, "  %s", formatRate(rate))
			if rem := ev.TotalBytes - ev.BytesTransferred; rem > 0 {
				fmt.Fprintf(&b, "  ETA %s", formatETA(etaDuration(rem, rate)))
			}
		}
	} else {
		// Unknown total: transferred bytes + rate only — never a bogus
		// percentage or a negative ETA.
		fmt.Fprintf(&b, "%s", formatBytes(ev.BytesTransferred))
		if rate > 0 {
			fmt.Fprintf(&b, "  %s", formatRate(rate))
		}
	}
	if ev.ResumedFrom > 0 {
		b.WriteString(" (resumed)")
	}
	return b.String()
}

// milestoneLine renders the non-TTY milestone lines for one downloading
// event: 0% / 25% / 50% / 75% / 100% when the total is known, else the
// first event and every progressMilestoneBytes of newly transferred bytes.
func (r *ProgressRenderer) milestoneLine(ev progressInput, fresh int64, rate float64, now time.Time) {
	if ev.TotalBytes > 0 {
		pct := int(ev.BytesTransferred * 100 / ev.TotalBytes)
		if pct > 100 {
			pct = 100
		}
		if pct < r.nextPct {
			return
		}
		r.nextPct = (pct/25 + 1) * 25
		var b strings.Builder
		fmt.Fprintf(&b, "%sdownloading %d%% (%s / %s", progressPrefix(ev.Label), pct,
			formatBytes(ev.BytesTransferred), formatBytes(ev.TotalBytes))
		if rate > 0 {
			fmt.Fprintf(&b, ", %s", formatRate(rate))
			if rem := ev.TotalBytes - ev.BytesTransferred; rem > 0 {
				fmt.Fprintf(&b, ", ETA %s", formatETA(etaDuration(rem, rate)))
			}
		}
		b.WriteString(")")
		if ev.ResumedFrom > 0 {
			b.WriteString(" (resumed)")
		}
		if ev.MembersTotal > 0 {
			fmt.Fprintf(&b, " (%d/%d members)", ev.MembersDone, ev.MembersTotal)
		}
		r.emit(b.String(), false, true, now)
		return
	}
	// Unknown total: the first event, then every 64 MiB of new bytes.
	if r.haveMilestone && fresh-r.lastMilestone < progressMilestoneBytes {
		return
	}
	r.haveMilestone, r.lastMilestone = true, fresh
	var b strings.Builder
	fmt.Fprintf(&b, "%sdownloading %s", progressPrefix(ev.Label), formatBytes(ev.BytesTransferred))
	if rate > 0 {
		fmt.Fprintf(&b, " (%s)", formatRate(rate))
	}
	if ev.ResumedFrom > 0 {
		b.WriteString(" (resumed)")
	}
	if ev.MembersTotal > 0 {
		fmt.Fprintf(&b, " (%d/%d members)", ev.MembersDone, ev.MembersTotal)
	}
	r.emit(b.String(), false, true, now)
}

// phaseLine renders one line for every non-download phase (probing,
// checking, reused, the modelstore pull phases and any future phase):
// the phase name, the redacted URL when present and the member counters.
func (r *ProgressRenderer) phaseLine(ev progressInput) string {
	var b strings.Builder
	b.WriteString(progressPrefix(ev.Label))
	b.WriteString(ev.Phase)
	if ev.URL != "" {
		// Defensive redaction: the transfer layer already redacts, and a
		// signed query string can NEVER reach any stream from here.
		b.WriteString(" ")
		b.WriteString(download.RedactURL(ev.URL))
	}
	if ev.BytesTransferred > 0 && ev.Phase != "downloading" && ev.Phase != "verifying" && ev.Phase != "complete" {
		fmt.Fprintf(&b, " %s", formatBytes(ev.BytesTransferred))
	}
	if ev.MembersTotal > 0 {
		fmt.Fprintf(&b, " (%d/%d members)", ev.MembersDone, ev.MembersTotal)
	}
	return b.String()
}

// verifyLine renders the verifying line (the TTY bar terminates with a
// newline on this line).
func (r *ProgressRenderer) verifyLine(ev progressInput) string {
	var b strings.Builder
	b.WriteString(progressPrefix(ev.Label))
	fmt.Fprintf(&b, "verifying %s", formatBytes(ev.BytesTransferred))
	if ev.MembersTotal > 0 {
		fmt.Fprintf(&b, " (%d/%d members)", ev.MembersDone, ev.MembersTotal)
	}
	return b.String()
}

// completeLine renders the final complete line: the verified size, the
// total elapsed time and the average rate over the newly downloaded bytes.
func (r *ProgressRenderer) completeLine(ev progressInput, now time.Time) string {
	var b strings.Builder
	b.WriteString(progressPrefix(ev.Label))
	b.WriteString("complete")
	size := ev.BytesTransferred
	if size == 0 {
		size = ev.TotalBytes
	}
	if size > 0 {
		fmt.Fprintf(&b, ": %s", formatBytes(size))
		if r.haveBase {
			if d := now.Sub(r.baseTime); d > 0 {
				fmt.Fprintf(&b, " in %s", formatETA(d))
				fresh := size - ev.ResumedFrom
				if fresh < 0 {
					fresh = 0
				}
				if fresh > 0 {
					fmt.Fprintf(&b, " (%s)", formatRate(float64(fresh)/d.Seconds()))
				}
			}
		}
	}
	if ev.MembersTotal > 0 {
		fmt.Fprintf(&b, " (%d/%d members)", ev.MembersDone, ev.MembersTotal)
	}
	if ev.ResumedFrom > 0 {
		b.WriteString(" (resumed)")
	}
	return b.String()
}

// progressPrefix renders the "llmmgr: <label>: " head of every line (or
// "llmmgr: " when the event carries no label, e.g. set-level pull phases).
func progressPrefix(label string) string {
	if label == "" {
		return "llmmgr: "
	}
	return "llmmgr: " + label + ": "
}

// etaDuration computes the ETA for remaining bytes at the given rate.
func etaDuration(remainingBytes int64, bytesPerSec float64) time.Duration {
	if bytesPerSec <= 0 || remainingBytes <= 0 {
		return 0
	}
	return time.Duration(float64(remainingBytes)/bytesPerSec*1e9) * time.Nanosecond
}

// formatETA renders a duration compactly: "14s", "2m15s" or "1h05m".
func formatETA(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	s := int64(d / time.Second)
	switch {
	case s <= 0:
		return "0s"
	case s < 60:
		return fmt.Sprintf("%ds", s)
	case s < 3600:
		return fmt.Sprintf("%dm%02ds", s/60, s%60)
	default:
		return fmt.Sprintf("%dh%02dm", s/3600, (s%3600)/60)
	}
}

// formatRate renders a byte rate as MiB/s with one decimal.
func formatRate(bytesPerSec float64) string {
	return fmt.Sprintf("%.1f MiB/s", bytesPerSec/(1024*1024))
}

// formatBytes renders a byte count human-readably (B / KiB / MiB / GiB /
// TiB) with a precision that keeps the value compact.
func formatBytes(n int64) string {
	if n < 0 {
		n = 0
	}
	if n < 1024 {
		return fmt.Sprintf("%d B", n)
	}
	f := float64(n)
	switch {
	case f >= 1<<30:
		return formatScaled(f/(1<<30), "GiB")
	case f >= 1<<20:
		return formatScaled(f/(1<<20), "MiB")
	default:
		return formatScaled(f/1024, "KiB")
	}
}

// formatScaled renders a pre-divided value with its unit.
func formatScaled(v float64, unit string) string {
	switch {
	case v >= 100:
		return fmt.Sprintf("%.0f %s", v, unit)
	case v >= 10:
		return fmt.Sprintf("%.1f %s", v, unit)
	default:
		return fmt.Sprintf("%.2f %s", v, unit)
	}
}

// downloadProgressAdapter wires a 1D download.ProgressEvent stream into a
// ProgressRenderer under a fixed safe label (an engine "<name>/<variant>"
// key or a recipe argument — never a raw URL). The event URL is
// defensively re-redacted by the renderer.
func downloadProgressAdapter(r *ProgressRenderer, label string) func(download.ProgressEvent) {
	return func(ev download.ProgressEvent) {
		r.Notify(progressInput{
			Phase:            string(ev.Phase),
			Label:            label,
			URL:              ev.URL,
			BytesTransferred: ev.BytesTransferred,
			ResumedFrom:      ev.ResumedFrom,
			TotalBytes:       ev.TotalBytes,
		})
	}
}

// pullRenderers holds the per-App progress renderer used by the pull/run
// progress callback (app.pullProgress). The App struct itself stays
// untouched: the registry keeps the per-command renderer state (rate
// baseline, throttle, milestones) without exporting new CLI surface. One
// process installs at most a handful of entries; tests create one App per
// test.
var (
	pullRenderersMu sync.Mutex
	pullRenderers   = map[*App]*ProgressRenderer{}
)

// pullRenderer returns (building on first use) the progress renderer for
// this App's pull/run progress. It writes exclusively to app.Stderr, so
// the machine-readable stdout surface of pull/run is never polluted.
func (a *App) pullRenderer() *ProgressRenderer {
	pullRenderersMu.Lock()
	defer pullRenderersMu.Unlock()
	r, ok := pullRenderers[a]
	if !ok {
		r = NewProgressRenderer(a.Stderr)
		pullRenderers[a] = r
	}
	return r
}
