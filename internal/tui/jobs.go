package tui

// Background job system: every long-running operation (pull, install,
// update, build, import, search, quants, bench, optimize, bulk import)
// runs asynchronously in a goroutine and reports back through tea.Msg, so
// the TUI stays 100% responsive and renders live progress, percentages,
// bytes transferred and error notifications.

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// jobProgress is one live progress snapshot of a running job (read by the
// app for the progress row and the job detail pane).
type jobProgress struct {
	// ID is the job ID (jobRunner.Cancel and the Downloads tab match on it).
	ID int
	// Label is the job label.
	Label string
	// Phase is the current phase ("resolving", "downloading", ...).
	Phase string
	// Detail is a free-form detail line (member path, recipe key, ...).
	Detail string
	// Percent is the completion percentage in [0,100], or -1 when
	// unknown.
	Percent float64
	// BytesTransferred / TotalBytes drive the byte counters.
	BytesTransferred int64
	TotalBytes       int64
	// StartedAt is when the job started.
	StartedAt time.Time
	// Done marks the job finished (kept briefly for the summary).
	Done bool
	// Canceled marks a job whose context was cancelled through jobRunner.Cancel.
	Canceled bool
	// Err is the terminal error, when any.
	Err string
}

// jobResult is the terminal message of one job.
type jobResult struct {
	// ID is the job ID.
	ID int
	// Label is the job label.
	Label string
	// Value is the operation result (typed per action; nil for
	// fire-and-forget actions).
	Value any
	// Err is the terminal error, when any.
	Err error
	// At is when the job finished.
	At time.Time
}

// jobEmitter is the progress callback handed to every job function.
type jobEmitter func(phase, detail string, percent float64, bytesDone, bytesTotal int64)

// jobRunner owns the live job registry (thread-safe).
type jobRunner struct {
	mu      sync.Mutex
	jobs    map[int]*jobProgress
	cancels map[int]context.CancelFunc
	seq     atomic.Int64
	order   []int
}

func newJobRunner() *jobRunner {
	return &jobRunner{
		jobs:    map[int]*jobProgress{},
		cancels: map[int]context.CancelFunc{},
	}
}

// CancelAll cancels every currently running background job context (called
// on TUI exit so background goroutines terminate cleanly).
func (r *jobRunner) CancelAll() {
	r.mu.Lock()
	cancels := make([]context.CancelFunc, 0, len(r.cancels))
	for id, fn := range r.cancels {
		cancels = append(cancels, fn)
		delete(r.cancels, id)
	}
	r.mu.Unlock()
	for _, fn := range cancels {
		fn()
	}
}

// start launches fn in a goroutine with a cancellable context and returns
// the tea.Cmd delivering the terminal jobResult message.
func (r *jobRunner) start(label string, fn func(ctx context.Context, emit jobEmitter) (any, error)) (int, tea.Cmd) {
	id := int(r.seq.Add(1))
	ctx, cancel := context.WithCancel(context.Background())
	r.mu.Lock()
	r.jobs[id] = &jobProgress{ID: id, Label: label, StartedAt: time.Now(), Percent: -1}
	r.cancels[id] = cancel
	r.order = append(r.order, id)
	// Keep the registry bounded: drop the oldest finished jobs beyond 32,
	// never evicting an active running job (e.g. a long model download).
	for len(r.order) > 32 {
		evicted := false
		for i, oid := range r.order {
			if j, ok := r.jobs[oid]; !ok || j.Done {
				r.order = append(r.order[:i], r.order[i+1:]...)
				delete(r.jobs, oid)
				evicted = true
				break
			}
		}
		if !evicted {
			break
		}
	}
	r.mu.Unlock()

	emit := func(phase, detail string, percent float64, bytesDone, bytesTotal int64) {
		r.mu.Lock()
		if j, ok := r.jobs[id]; ok && !j.Done {
			j.Phase = phase
			j.Detail = detail
			j.Percent = percent
			j.BytesTransferred = bytesDone
			j.TotalBytes = bytesTotal
		}
		r.mu.Unlock()
	}

	return id, func() tea.Msg {
		defer func() {
			r.mu.Lock()
			delete(r.cancels, id)
			r.mu.Unlock()
			cancel()
		}()
		value, err := fn(ctx, emit)
		r.mu.Lock()
		if j, ok := r.jobs[id]; ok {
			j.Done = true
			if err != nil {
				j.Err = err.Error()
			}
		}
		r.mu.Unlock()
		cancel()
		return jobResult{ID: id, Label: label, Value: value, Err: err, At: time.Now()}
	}
}

// Cancel cancels one running job by ID: it invokes the stored CancelFunc
// (aborting the job's context) and marks the job canceled. The terminal
// jobResult still arrives (with the context error) so completion handlers
// run normally. It reports whether the job was known.
func (r *jobRunner) Cancel(id int) bool {
	r.mu.Lock()
	cancel, ok := r.cancels[id]
	if j, exists := r.jobs[id]; exists && !j.Done {
		j.Canceled = true
	}
	r.mu.Unlock()
	if ok && cancel != nil {
		cancel()
	}
	return ok
}

// snapshot returns a consistent copy of the live job table (newest first).
func (r *jobRunner) snapshot() []jobProgress {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]jobProgress, 0, len(r.jobs))
	for i := len(r.order) - 1; i >= 0; i-- {
		id := r.order[i]
		if j, ok := r.jobs[id]; ok {
			out = append(out, *j)
		}
	}
	return out
}

// viewProgress rotates the single progress row on the existing UI refresh.
// Track the job by ID so changes elsewhere in the list don't interrupt its turn.
func (m *Model) viewProgress(now time.Time) string {
	active := slices.DeleteFunc(m.jobs.snapshot(), func(j jobProgress) bool { return j.Done })
	if len(active) < 2 {
		m.progressID = 0
		m.rotateAt = time.Time{}
		if len(active) == 0 {
			return ""
		}
		return m.jobLine(active[0], m.width)
	}

	// Snapshots are newest first. If the current job finished, advance
	// immediately to the next older job, wrapping back to the newest.
	i := slices.IndexFunc(active, func(j jobProgress) bool { return j.ID <= m.progressID })
	if i < 0 {
		i = 0
	}
	if active[i].ID == m.progressID && !now.Before(m.rotateAt) {
		i = (i + 1) % len(active)
	}
	if active[i].ID != m.progressID {
		m.progressID = active[i].ID
		m.rotateAt = now.Add(3 * time.Second)
	}

	count := fmt.Sprintf("[%d/%d] ", i+1, len(active))
	// Keep room for at least a one-cell meter and " 100%".
	if m.width < len(count)+6 {
		count = ""
	}
	return mutedStyle.Render(count) + m.jobLine(active[i], m.width-len(count))
}

func (m *Model) jobLine(j jobProgress, width int) string {
	if ref, pull := strings.CutPrefix(j.Label, "pull "); pull && m.svc.DownloadTracker().LabelPaused(ref) {
		j.Label = "paused · " + ref
		j.Phase = ""
	}
	return formatProgress(j, width)
}

// formatProgress puts the meter and percentage first so a long model
// reference or file path can never push them off the screen.
func formatProgress(j jobProgress, width int) string {
	percent := ""
	if j.Percent >= 0 {
		percent = fmt.Sprintf("%d%%", int(j.Percent))
	}
	barWidth := min(16, max(1, width/5))
	prefix := progressBar(j.Percent, barWidth)
	if percent != "" {
		if width < barWidth+1+len(percent) {
			return warnStyle.Render(truncateLine(percent, width))
		}
		prefix += " " + warnStyle.Render(percent)
	}
	available := width - lipglossWidth(prefix) - 1
	if available <= 0 {
		return prefix
	}

	text := sanitizeLogLine(j.Label)
	if j.Phase != "" {
		phase := " [" + sanitizeLogLine(j.Phase) + "]"
		// Keep the operation name readable even on very narrow screens.
		labelWidth := max(12, available-lipglossWidth(phase))
		text = lipgloss.NewStyle().MaxWidth(labelWidth).Render(text) + phase
	}
	if !j.StartedAt.IsZero() {
		text += " " + time.Since(j.StartedAt).Round(time.Second).String()
	}
	if j.TotalBytes > 0 {
		text += fmt.Sprintf(" · %s/%s", HumanBytes(j.BytesTransferred), HumanBytes(j.TotalBytes))
	} else if j.BytesTransferred > 0 {
		text = HumanBytes(j.BytesTransferred) + " · " + text
	}
	if j.Detail != "" {
		text += " · " + sanitizeLogLine(j.Detail)
	}
	return prefix + " " + warnStyle.MaxWidth(available).Render(text)
}

// progressBar renders a compact text progress bar.
func progressBar(percent float64, width int) string {
	if width <= 0 {
		width = 20
	}
	if percent < 0 {
		return mutedStyle.Render(repeat("░", width))
	}
	if percent > 100 {
		percent = 100
	}
	filled := int(percent / 100 * float64(width))
	if filled > width {
		filled = width
	}
	bar := repeat("█", filled) + repeat("░", width-filled)
	return lipgloss.NewStyle().Foreground(colorCyan).Render(bar)
}

func repeat(s string, n int) string {
	if n <= 0 {
		return ""
	}
	out := make([]byte, 0, n*len(s))
	for i := 0; i < n; i++ {
		out = append(out, s...)
	}
	return string(out)
}
