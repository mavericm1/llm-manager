package tui

// Downloads tab: one table with three kinds of rows — ACTIVE downloads
// (running pull jobs with live progress from the job registry and the
// shared download tracker), INTERRUPTED/RESUMABLE downloads (staged
// .partial files scanned from the model store, with their resume
// bookkeeping) and RECENT completions/failures (a bounded in-model list
// fed by the pull job completion handlers). Pulls resume natively:
// re-pulling a reference resumes its .partial mid-file.

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Download row kinds (the "kind" column badges).
const (
	downloadKindActive  = "active"
	downloadKindPartial = "partial"
	downloadKindRecent  = "recent"
)

// downloadHistoryBound bounds the in-model recent completions/failures list.
const downloadHistoryBound = 50

// downloadsState is the downloads tab state.
type downloadsState struct {
	// partials is the last scanned interrupted/resumable transfers.
	partials []PartialTransfer
	// recent is the bounded recent completions/failures list (newest first).
	recent []downloadHistory
	cursor int
	filter string
	loaded bool
}

// downloadHistory is one finished or failed pull recorded in the model.
type downloadHistory struct {
	// Ref is the pulled reference.
	Ref string
	// Display is the ModelDisplayID of the published set ("" on failure).
	Display string
	// Err is the failure message ("" on success).
	Err string
	// At is when the pull finished.
	At time.Time
}

// downloadRow is one rendered Downloads table row (any of the three kinds).
type downloadRow struct {
	Kind  string
	JobID int // active jobs only (jobRunner.Cancel)

	Ref   string // pull reference (active/recent rows)
	Label string // rendered label (job label / dest base / ref)

	// Live progress (active rows).
	Phase       string
	Detail      string
	Percent     float64
	BytesDone   int64
	TotalBytes  int64
	StartedAt   time.Time
	Paused      bool
	ResumedFrom int64

	// Partial transfer (partial rows).
	DestPath        string
	PartialPath     string
	Size            int64
	Age             time.Duration
	BookkeepingPath string
	ExpectedSize    int64

	// Recent rows.
	Err string
	At  time.Time

	// Org/Repo are derived when known (per-model revision checks).
	Org  string
	Repo string
}

// refreshDownloads rescans the interrupted/resumable partial transfers
// (active rows and recent completions are live from the job registry and
// the pull job handlers).
func (m *Model) refreshDownloads() tea.Cmd {
	svc := m.svc
	return m.startJob("downloads", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ListPartialTransfers()
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("downloads: %v", err)
			return nil
		}
		m.downloads.partials, _ = value.([]PartialTransfer)
		m.downloads.loaded = true
		if count := len(m.downloadsRows()); m.downloads.cursor >= count {
			m.downloads.cursor = max(0, count-1)
		}
		return nil
	})
}

// recordDownloadHistory appends one finished pull to the bounded recent
// list (newest first).
func (m *Model) recordDownloadHistory(entry downloadHistory) {
	m.downloads.recent = append([]downloadHistory{entry}, m.downloads.recent...)
	if len(m.downloads.recent) > downloadHistoryBound {
		m.downloads.recent = m.downloads.recent[:downloadHistoryBound]
	}
}

// downloadsRows returns the combined, filter-narrowed Downloads table rows:
// active pull jobs (live), then interrupted partials, then recent
// completions/failures (newest first).
func (m *Model) downloadsRows() []downloadRow {
	var rows []downloadRow
	// Active pull jobs with live progress (job registry, newest first).
	if m.svc != nil {
		for _, j := range m.jobs.snapshot() {
			if j.Done || !strings.HasPrefix(j.Label, "pull ") {
				continue
			}
			ref := strings.TrimPrefix(j.Label, "pull ")
			row := downloadRow{
				Kind:       downloadKindActive,
				JobID:      j.ID,
				Ref:        ref,
				Label:      j.Label,
				Phase:      j.Phase,
				Detail:     j.Detail,
				Percent:    j.Percent,
				BytesDone:  j.BytesTransferred,
				TotalBytes: j.TotalBytes,
				StartedAt:  j.StartedAt,
				Org:        "",
				Repo:       "",
			}
			if j.Canceled {
				row.Phase = "canceling"
			}
			row.Org, row.Repo = hfRefOrgRepo(ref)
			// Live tracker state (pause flag + resumed-from) when the
			// member transfer is registered.
			if info, ok := m.svc.DownloadTracker().FindByLabel(ref); ok {
				row.Paused = info.Paused
				row.ResumedFrom = info.ResumedFrom
				if row.TotalBytes == 0 {
					row.TotalBytes = info.TotalBytes
				}
			}
			rows = append(rows, row)
		}
	}
	// Interrupted / resumable partial transfers. Skip any .partial whose
	// destination is actively being written by a live tracked transfer so it
	// does not appear twice or get discarded out from under a running pull.
	modelsDir := ""
	activeDests := map[string]bool{}
	if m.svc != nil {
		modelsDir = m.svc.effPaths().ModelsDir()
		for _, tr := range m.svc.DownloadTracker().Snapshot() {
			if tr.DestPath != "" {
				activeDests[filepath.Clean(tr.DestPath)] = true
			}
		}
	}
	for _, pt := range m.downloads.partials {
		if activeDests[filepath.Clean(pt.DestPath)] {
			continue
		}
		org, repo, rev := partialOrgRepoRev(modelsDir, pt.DestPath)
		ref := ""
		if org != "" && repo != "" {
			ref = store.RefPrefixHub + org + "/" + repo
			if aliases.IsCommitSHA(rev) {
				ref += "@" + rev
			}
		}
		row := downloadRow{
			Kind:            downloadKindPartial,
			Ref:             ref,
			Label:           filepath.Base(pt.DestPath),
			DestPath:        pt.DestPath,
			PartialPath:     pt.PartialPath,
			Size:            pt.Size,
			Age:             pt.Age,
			BookkeepingPath: pt.BookkeepingPath,
			ExpectedSize:    pt.ExpectedSize,
			Org:             org,
			Repo:            repo,
		}
		rows = append(rows, row)
	}
	// Recent completions / failures (newest first).
	for _, h := range m.downloads.recent {
		row := downloadRow{
			Kind:  downloadKindRecent,
			Ref:   h.Ref,
			Label: h.Ref,
			Err:   h.Err,
			At:    h.At,
		}
		if h.Err == "" {
			row.Phase = "done: " + h.Display
		} else {
			row.Phase = "failed"
		}
		row.Org, row.Repo = hfRefOrgRepo(h.Ref)
		rows = append(rows, row)
	}
	// Inline filter (case-insensitive substring over the row surface).
	f := strings.TrimSpace(m.downloads.filter)
	if f == "" {
		return rows
	}
	lf := strings.ToLower(f)
	out := make([]downloadRow, 0, len(rows))
	for _, r := range rows {
		hay := strings.ToLower(r.Label + " " + r.Ref + " " + r.Phase + " " + r.Detail + " " + r.DestPath)
		if strings.Contains(hay, lf) {
			out = append(out, r)
		}
	}
	return out
}

// selectedDownloadRow returns the cursor-selected (filtered) row.
func (m *Model) selectedDownloadRow() (downloadRow, bool) {
	rows := m.downloadsRows()
	if m.downloads.cursor >= len(rows) {
		return downloadRow{}, false
	}
	return rows[m.downloads.cursor], true
}

// hfRefOrgRepo extracts the org/repo components of an "hf:" reference
// (cutting any :quant or @rev suffix); ("", "") when the ref is not a Hub
// reference.
func hfRefOrgRepo(ref string) (string, string) {
	ref = strings.TrimSpace(ref)
	if !strings.HasPrefix(ref, store.RefPrefixHub) {
		return "", ""
	}
	rest := strings.TrimPrefix(ref, store.RefPrefixHub)
	if i := strings.IndexAny(rest, ":@"); i >= 0 {
		rest = rest[:i]
	}
	org, repo, ok := strings.Cut(rest, "/")
	if !ok || org == "" || repo == "" {
		return "", ""
	}
	return org, repo
}

// partialOrgRepoRev derives the org, repo and revision of a partial transfer
// from its destination path under the model store (<models>/<org>/<repo>/<rev>/…).
func partialOrgRepoRev(modelsDir, dest string) (string, string, string) {
	rel, err := filepath.Rel(modelsDir, dest)
	if err != nil {
		return "", "", ""
	}
	parts := strings.Split(filepath.ToSlash(rel), "/")
	if len(parts) < 3 || parts[0] == "" || parts[1] == "" || parts[0] == ".." {
		return "", "", ""
	}
	rev := ""
	if len(parts) >= 4 {
		rev = parts[2]
	}
	return parts[0], parts[1], rev
}

// updateDownloads routes the downloads tab keys.
func (m *Model) updateDownloads(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	rows := m.downloadsRows()
	count := len(rows)
	switch key.String() {
	case "esc": // back to Hub
		m.hub.inDownloads = false
		return m, nil
	case "j", "down":
		if m.downloads.cursor < count-1 {
			m.downloads.cursor++
		}
		return m, nil
	case "k", "up":
		if m.downloads.cursor > 0 {
			m.downloads.cursor--
		}
		return m, nil
	case "g":
		m.downloads.cursor = 0
		return m, nil
	case "G":
		if count > 0 {
			m.downloads.cursor = count - 1
		}
		return m, nil
	case "/":
		m.inputMode = "filter downloads"
		m.input.SetValue(m.downloads.filter)
		m.input.Focus()
		return m, nil
	case "r":
		return m, m.refreshDownloads()
	case "u": // check ALL local models for newer revisions
		return m, m.checkModelUpdatesJob("", "")
	}
	row, ok := m.selectedDownloadRow()
	if !ok {
		// Actions that need no selection stay available with an empty
		// list (the pull form).
		if key.String() == "p" {
			return m, m.openPullForm("")
		}
		m.setStatusErr("no download selected")
		return m, nil
	}
	switch key.String() {
	case "p": // pull / resume the selected ref (resumes .partial mid-file)
		return m, m.openPullForm(row.Ref)
	case "x": // stop the selected active download (cancel its job)
		if row.Kind != downloadKindActive {
			m.setStatusErr("stop applies to active downloads")
			return m, nil
		}
		if !m.jobs.Cancel(row.JobID) {
			m.setStatusErr("job is no longer running")
			return m, nil
		}
		m.setStatus("stopped %s — re-pull (p) resumes from the .partial", row.Label)
		m.addActivity(fmt.Sprintf("job %s canceled from the Downloads tab", row.Label))
		return m, nil
	case " ": // pause / resume the selected active download
		if row.Kind != downloadKindActive {
			m.setStatusErr("pause/resume applies to active downloads")
			return m, nil
		}
		tr := m.svc.DownloadTracker()
		info, registered := tr.FindByLabel(row.Ref)
		if !registered {
			// Not streaming yet (resolving/probing/verifying): stop with
			// a note — re-pulling resumes from the .partial.
			m.jobs.Cancel(row.JobID)
			m.setStatus("no active transfer to pause — stopped %s; re-pull (p) resumes from the .partial", row.Label)
			return m, nil
		}
		if info.Paused {
			tr.Unpause(info.ID)
			m.setStatus("resumed %s", row.Ref)
		} else {
			tr.Pause(info.ID)
			m.setStatus("paused %s — space resumes; the .partial stays resumable", row.Ref)
		}
		return m, nil
	case "enter": // detail viewer
		return m, m.openModal(newViewerModal("Download — "+row.Label, m.formatDownloadDetail(row), m.width, m.height))
	case "D": // discard the selected partial (confirm)
		if row.Kind != downloadKindPartial {
			m.setStatusErr("discard applies to interrupted partial transfers")
			return m, nil
		}
		if m.svc != nil {
			for _, tr := range m.svc.DownloadTracker().Snapshot() {
				if filepath.Clean(tr.DestPath) == filepath.Clean(row.DestPath) {
					m.setStatusErr("cannot discard a partial while its download is active — stop it first (x)")
					return m, nil
				}
			}
		}
		svc := m.svc
		partialPath := row.PartialPath
		return m, m.openModal(&confirmModal{
			title: "Discard partial transfer",
			body: fmt.Sprintf("Discard the staged partial transfer?\n\n%s\n\n"+
				"The .partial file and its resume bookkeeping are deleted;\n"+
				"the next pull of %s starts over from byte 0.",
				partialPath, orDash(row.DestPath)),
			onConfirm: func(m *Model) tea.Cmd {
				return m.startJob("discard partial", func(ctx context.Context, _ jobEmitter) (any, error) {
					return nil, svc.DiscardPartialTransfer(partialPath)
				}, func(_ any, err error) tea.Cmd {
					if err != nil {
						m.setStatusErr("discard: %v", err)
						return nil
					}
					m.setStatus("discarded %s", filepath.Base(partialPath))
					return m.refreshDownloads()
				})
			},
		})
	case "U": // check the selected model for a newer revision
		if row.Org == "" || row.Repo == "" {
			m.setStatusErr("no model selected for a revision check")
			return m, nil
		}
		return m, m.checkModelUpdatesJob(row.Org, row.Repo)
	case "d": // remove a finished row from the recent list
		if row.Kind != downloadKindRecent {
			m.setStatusErr("only finished (recent) rows can be removed from the list")
			return m, nil
		}
		kept := m.downloads.recent[:0:0]
		removed := false
		for _, h := range m.downloads.recent {
			if !removed && h.At.Equal(row.At) && h.Ref == row.Ref {
				removed = true
				continue
			}
			kept = append(kept, h)
		}
		m.downloads.recent = kept
		if count := len(m.downloadsRows()); m.downloads.cursor >= count {
			m.downloads.cursor = max(0, count-1)
		}
		m.setStatus("removed %s from the recent list (files untouched)", row.Ref)
		return m, nil
	}
	return m, nil
}

// checkModelUpdatesJob runs the read-only revision check (optionally
// filtered to one org/repo) and renders the report viewer.
func (m *Model) checkModelUpdatesJob(org, repo string) tea.Cmd {
	svc := m.svc
	return m.startJob("update check", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.CheckModelUpdates(ctx)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("update check: %v", err)
			return nil
		}
		reports, _ := value.([]ModelUpdateReport)
		if org != "" {
			filtered := make([]ModelUpdateReport, 0, len(reports))
			for _, r := range reports {
				if r.Org == org && r.Repo == repo {
					filtered = append(filtered, r)
				}
			}
			reports = filtered
		}
		title := "Model revision check (read-only)"
		if org != "" {
			title = "Model revision check — " + org + "/" + repo
		}
		m.setStatus("checked %d model set(s) — read-only, nothing was updated", len(reports))
		return m.openModal(newViewerModal(title, formatModelUpdateReports(reports), m.width, m.height))
	})
}

// formatDownloadDetail renders the detail viewer of one Downloads row:
// bytes, resumed-from, phase, elapsed and the bookkeeping path where known.
func (m *Model) formatDownloadDetail(row downloadRow) string {
	var b strings.Builder
	fmt.Fprintf(&b, "kind:    %s\n", row.Kind)
	fmt.Fprintf(&b, "label:   %s\n", row.Label)
	if row.Ref != "" {
		fmt.Fprintf(&b, "ref:     %s\n", row.Ref)
	}
	switch row.Kind {
	case downloadKindActive:
		fmt.Fprintf(&b, "phase:   %s\n", orDash(row.Phase))
		if row.Detail != "" {
			fmt.Fprintf(&b, "detail:  %s\n", row.Detail)
		}
		if row.Paused {
			b.WriteString("state:   PAUSED (space resumes)\n")
		}
		if row.TotalBytes > 0 {
			fmt.Fprintf(&b, "bytes:   %s / %s (%.1f%%)\n", HumanBytes(row.BytesDone), HumanBytes(row.TotalBytes), row.Percent)
		} else {
			fmt.Fprintf(&b, "bytes:   %s downloaded\n", HumanBytes(row.BytesDone))
		}
		fmt.Fprintf(&b, "resumed from: %s\n", HumanBytes(row.ResumedFrom))
		fmt.Fprintf(&b, "elapsed: %s\n", time.Since(row.StartedAt).Round(time.Second))
	case downloadKindPartial:
		fmt.Fprintf(&b, "dest:    %s\n", row.DestPath)
		fmt.Fprintf(&b, "partial: %s\n", row.PartialPath)
		fmt.Fprintf(&b, "size:    %s", HumanBytes(row.Size))
		if row.ExpectedSize > 0 {
			fmt.Fprintf(&b, " / %s expected", HumanBytes(row.ExpectedSize))
		}
		b.WriteString("\n")
		fmt.Fprintf(&b, "age:     %s since the last write\n", row.Age.Round(time.Second))
		fmt.Fprintf(&b, "bookkeeping: %s\n", orDash(row.BookkeepingPath))
		b.WriteString("re-pull (p) resumes this transfer mid-file.\n")
	case downloadKindRecent:
		if row.Err != "" {
			fmt.Fprintf(&b, "result:  FAILED\nerror:   %s\n", row.Err)
		} else {
			fmt.Fprintf(&b, "result:  %s\n", orDash(row.Phase))
		}
		fmt.Fprintf(&b, "finished: %s ago\n", time.Since(row.At).Round(time.Second))
	}
	return b.String()
}

// viewDownloads renders the combined downloads table.
func (m *Model) viewDownloads() string {
	header := ""
	if m.downloads.filter != "" {
		header = mutedStyle.Render(truncateLine("filter: "+m.downloads.filter+"  (/ to edit)", m.paneTableWidth())) + "\n"
	}
	rows := m.downloadsRows()
	cells := make([][]string, 0, len(rows))
	for _, row := range rows {
		cells = append(cells, m.downloadRowCells(row))
	}
	if !m.downloads.loaded {
		return pane("Hub · Downloads", true, header+mutedStyle.Render("  loading…"), m.width, m.bodyBudget())
	}
	return pane("Hub · Downloads (transfers · partials · recent · Esc back)", true, header+renderTable(
		[]string{"kind", "label", "phase / status", "progress", "size", "age"},
		cells, m.downloads.cursor, m.height-12, m.paneTableWidth()), m.width, m.bodyBudget())
}

// downloadRowCells renders one row's table cells.
func (m *Model) downloadRowCells(row downloadRow) []string {
	var kindCell, phaseCell, progressCell, sizeCell, ageCell string
	switch row.Kind {
	case downloadKindActive:
		if row.Paused {
			kindCell = badge("warn", "paused")
		} else {
			kindCell = badge("active", "active")
		}
		phaseCell = orDash(row.Phase)
		progressCell = progressBar(row.Percent, 12)
		if row.TotalBytes > 0 {
			sizeCell = HumanBytes(row.BytesDone) + " / " + HumanBytes(row.TotalBytes)
		} else {
			sizeCell = HumanBytes(row.BytesDone)
		}
		ageCell = time.Since(row.StartedAt).Round(time.Second).String()
	case downloadKindPartial:
		kindCell = badge("warn", "partial")
		phaseCell = "resumable"
		sizeCell = HumanBytes(row.Size)
		if row.ExpectedSize > 0 {
			sizeCell += " / " + HumanBytes(row.ExpectedSize)
		}
		ageCell = row.Age.Round(time.Second).String()
	case downloadKindRecent:
		if row.Err != "" {
			kindCell = badge("err", "failed")
		} else {
			kindCell = badge("ok", "done")
		}
		phaseCell = orDash(row.Phase)
		ageCell = time.Since(row.At).Round(time.Second).String()
	}
	return []string{kindCell, row.Label, phaseCell, progressCell, sizeCell, ageCell}
}
