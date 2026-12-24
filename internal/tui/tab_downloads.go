package tui

// Downloads tab: one table with four kinds of rows — ACTIVE downloads
// (running pull jobs with live progress from the job registry and the
// shared download tracker), EXTERNAL downloads (pulls started by a CLI
// `llmmgr pull`/`run` in another process, read from the cross-process
// activity journal and merged in on every rescan — including after a
// detach/reattach, when the journal is the only record of them),
// INTERRUPTED/RESUMABLE downloads (staged .partial files scanned from the
// model store, with their resume bookkeeping) and RECENT
// completions/failures (a bounded list fed by the pull job completion
// handlers and by terminal journal records). Pulls resume natively:
// re-pulling a reference resumes its .partial mid-file.

import (
	"context"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Download row kinds (the "kind" column badges).
const (
	downloadKindActive   = "active"
	downloadKindExternal = "external"
	downloadKindPartial  = "partial"
	downloadKindRecent   = "recent"
)

// downloadHistoryBound bounds the in-model recent completions/failures list.
const downloadHistoryBound = 50

// downloadsState is the downloads tab state.
type downloadsState struct {
	// partials is the last scanned interrupted/resumable transfers.
	partials []PartialTransfer
	// external is the last scanned cross-process pull activity (CLI
	// pulls still running, plus terminal journal records).
	external []download.ActivityRecord
	// dismissed holds journal record paths removed from the recent list
	// with 'd' (the in-memory recent list alone cannot hide them, or
	// they would reappear on the next rescan).
	dismissed map[string]bool
	// recent is the bounded recent completions/failures list (newest first).
	recent     []downloadHistory
	cursor     int
	filter     string
	loaded     bool
	refreshing bool
}

// downloadHistory is one finished or failed pull recorded in the model.
type downloadHistory struct {
	// Ref is the pulled reference.
	Ref            string
	Companions     []string
	CompanionsOnly bool
	GGUFFile       string
	MMProj         string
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

	Companions     []string
	CompanionsOnly bool
	GGUFFile       string
	MMProj         string
	Ref            string // pull reference (active/recent rows)
	Label          string // rendered label (job label / dest base / ref)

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
	DestPath     string
	Partials     []PartialTransfer
	Size         int64
	Age          time.Duration
	ExpectedSize int64

	// Recent rows.
	Err string
	At  time.Time

	// External rows: the writing process PID and its journal record path
	// (dismissal key for journal-backed recent rows; "" otherwise).
	PID          int
	ActivityPath string

	// Org/Repo are derived when known (per-model revision checks).
	Org  string
	Repo string
}

// downloadsMsg carries one asynchronous Downloads tab rescan (partial
// transfers plus cross-process pull activity) without spamming the job
// registry or activity log on periodic ticks.
type downloadsMsg struct {
	partials []PartialTransfer
	external []download.ActivityRecord
	err      error
}

// refreshDownloads rescans the interrupted/resumable partial transfers
// and the cross-process activity journal (so CLI-started pulls appear —
// and keep updating — while this tab is open and after a reattach).
// Active in-process rows and recent completions are live from the job
// registry and the pull job handlers. Concurrent rescans are coalesced:
// a call while a rescan is in flight is a no-op (the periodic tick calls
// this every few ticks while the tab is open).
func (m *Model) refreshDownloads() tea.Cmd {
	if m.downloads.refreshing {
		return nil
	}
	m.downloads.refreshing = true
	svc := m.svc
	return func() tea.Msg {
		partials, err := svc.ListPartialTransfers()
		if err != nil {
			return downloadsMsg{err: err}
		}
		return downloadsMsg{partials: partials, external: svc.ListExternalDownloads()}
	}
}

// applyDownloadsMsg applies one completed rescan result to the tab state.
func (m *Model) applyDownloadsMsg(msg downloadsMsg) {
	m.downloads.refreshing = false
	if msg.err != nil {
		m.setStatusErr("downloads: %v", msg.err)
		return
	}
	m.downloads.partials = msg.partials
	m.downloads.external = msg.external
	m.downloads.loaded = true
	if count := len(m.downloadsRows()); m.downloads.cursor >= count {
		m.downloads.cursor = max(0, count-1)
	}
}

// recordDownloadHistory appends one finished pull to the bounded recent
// list (newest first).
func (m *Model) recordDownloadHistory(entry downloadHistory) {
	m.downloads.recent = append([]downloadHistory{entry}, m.downloads.recent...)
	if len(m.downloads.recent) > downloadHistoryBound {
		m.downloads.recent = m.downloads.recent[:downloadHistoryBound]
	}
}

// downloadPercent uses the same model-wide counters for local and CLI pulls.
func downloadPercent(done, total int64, filesDone, filesTotal int) float64 {
	if total <= 0 {
		done, total = int64(filesDone), int64(filesTotal)
	}
	if total <= 0 {
		return -1
	}
	return min(100, float64(done)*100/float64(total))
}

// downloadsRows returns the combined, filter-narrowed Downloads table rows:
// active pull jobs (live), then interrupted partials, then recent
// completions/failures (newest first).
func (m *Model) downloadsRows() []downloadRow {
	var rows []downloadRow
	// Active pull jobs with live progress (job registry, newest first).
	jobRefs := map[string]bool{}
	if m.svc != nil {
		for _, j := range m.jobs.snapshot() {
			if j.Done || !strings.HasPrefix(j.Label, "pull ") {
				continue
			}
			ref := strings.TrimPrefix(j.Label, "pull ")
			jobRefs[ref] = true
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
			tr := m.svc.DownloadTracker()
			row.Paused = tr.LabelPaused(ref)
			if row.Paused && !j.Canceled {
				row.Phase = "paused"
			}
			if info, ok := tr.FindByLabel(ref); ok {
				row.ResumedFrom = info.ResumedFrom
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
				activeDests[partialFamily(tr.DestPath)] = true
			}
		}
	}
	// External pulls: CLI-started downloads still running in another
	// process (activity journal), with live progress from their last
	// journal update. A record already represented by an in-process pull
	// job (same input or canonical ref) is skipped — the job row above
	// is authoritative. The current member destination joins the covered
	// set so its .partial does not also appear as a resumable partial.
	for _, rec := range m.downloads.external {
		if rec.Status != download.ActivityActive {
			continue
		}
		for _, dest := range rec.DestPaths {
			activeDests[partialFamily(dest)] = true
		}
		if rec.DestPath != "" {
			activeDests[partialFamily(rec.DestPath)] = true
		}
		if jobRefs[rec.Ref] || (rec.CanonicalRef != "" && jobRefs[rec.CanonicalRef]) {
			continue
		}
		label := rec.Ref
		if label == "" {
			label = rec.CanonicalRef
		}
		row := downloadRow{
			Kind:           downloadKindExternal,
			GGUFFile:       rec.GGUFFile,
			Companions:     rec.Companions,
			CompanionsOnly: rec.CompanionsOnly,
			MMProj:         journalProjector(rec, modelsDir),
			Ref:            label,
			Label:          label,
			Phase:          rec.Phase,
			Detail:         rec.Detail,
			BytesDone:      rec.BytesDone,
			TotalBytes:     rec.TotalBytes,
			ResumedFrom:    rec.ResumedFrom,
			DestPath:       rec.DestPath,
			StartedAt:      rec.StartedAt,
			PID:            rec.PID,
			ActivityPath:   rec.Path,
		}
		row.Percent = downloadPercent(row.BytesDone, row.TotalBytes, rec.MembersDone, rec.MembersTotal)
		row.Org, row.Repo = hfRefOrgRepo(rec.CanonicalRef)
		if row.Org == "" {
			row.Org, row.Repo = hfRefOrgRepo(rec.Ref)
		}
		rows = append(rows, row)
	}
	partials := partialRows(modelsDir, m.downloads.partials, activeDests, jobRefs)
	// An interrupted pull can finalize as failed on exit. Keep its error
	// in the resumable row instead of listing the same attempt twice.
	interrupted := make(map[string]*downloadRow)
	interruptedByRef := make(map[string]*downloadRow)
	for i := range partials {
		if partials[i].Ref != "" {
			interruptedByRef[partials[i].Ref] = &partials[i]
		}
		for _, pt := range partials[i].Partials {
			if pt.JournalPath != "" {
				interrupted[pt.JournalPath] = &partials[i]
			}
		}
	}
	// Recent completions / failures (newest first): the in-memory list
	// from this process's pull jobs, merged with terminal journal
	// records (CLI completions, and this process's own pulls after a
	// reattach when the in-memory list is gone). A journal record that
	// duplicates an in-memory entry (same ref finished at ~the same
	// time) or was dismissed with 'd' is skipped.
	var recentRows []downloadRow
	for _, h := range m.downloads.recent {
		if h.Err != "" {
			if row := interruptedByRef[h.Ref]; row != nil {
				if row.Err == "" {
					row.Err = h.Err
				}
				continue
			}
		}
		row := downloadRow{
			Kind:     downloadKindRecent,
			Ref:      h.Ref,
			GGUFFile: h.GGUFFile, Companions: h.Companions,
			CompanionsOnly: h.CompanionsOnly,
			MMProj:         h.MMProj,
			Label:          h.Ref,
			Err:            h.Err,
			At:             h.At,
		}
		if h.Err == "" {
			row.Phase = "done: " + h.Display
		} else {
			row.Phase = "failed"
		}
		row.Org, row.Repo = hfRefOrgRepo(h.Ref)
		recentRows = append(recentRows, row)
	}
	for _, rec := range m.downloads.external {
		if rec.Status == download.ActivityActive {
			continue
		}
		if row := interrupted[rec.Path]; row != nil && rec.Status == download.ActivityFailed {
			row.Err = rec.Err
			continue
		}
		if rec.Path != "" && m.downloads.dismissed[rec.Path] {
			continue
		}
		if journalDuplicatesRecent(rec, m.downloads.recent) {
			continue
		}
		label := rec.Ref
		if label == "" {
			label = rec.CanonicalRef
		}
		row := downloadRow{
			Kind:           downloadKindRecent,
			GGUFFile:       rec.GGUFFile,
			Companions:     rec.Companions,
			CompanionsOnly: rec.CompanionsOnly,
			MMProj:         journalProjector(rec, modelsDir),
			Ref:            label,
			Label:          label,
			Err:            rec.Err,
			At:             rec.UpdatedAt,
			PID:            rec.PID,
			ActivityPath:   rec.Path,
		}
		if rec.Err == "" {
			row.Phase = "done: " + rec.Display
		} else {
			row.Phase = "failed"
		}
		row.Org, row.Repo = hfRefOrgRepo(rec.CanonicalRef)
		if row.Org == "" {
			row.Org, row.Repo = hfRefOrgRepo(rec.Ref)
		}
		recentRows = append(recentRows, row)
	}
	sort.SliceStable(recentRows, func(i, j int) bool { return recentRows[i].At.After(recentRows[j].At) })
	if len(recentRows) > downloadHistoryBound {
		recentRows = recentRows[:downloadHistoryBound]
	}
	rows = append(rows, partials...)
	rows = append(rows, recentRows...)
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

// partialRows preserves newest-first ordering. Prefer the original pull
// selection, falling back to a shard family for files with no journal.
func partialRows(modelsDir string, partials []PartialTransfer, activeDests, jobRefs map[string]bool) []downloadRow {
	var rows []downloadRow
	groups := make(map[string]int)
	for _, pt := range partials {
		key := partialFamily(pt.DestPath)
		if activeDests[key] {
			continue
		}
		org, repo, rev := partialOrgRepoRev(modelsDir, pt.DestPath)
		ref, label := "", filepath.Base(pt.DestPath)
		if org != "" && repo != "" {
			ref = store.RefPrefixHub + org + "/" + repo
			if aliases.IsCommitSHA(rev) {
				ref = (aliases.Ref{Org: org, Repo: repo, Quant: pt.Quant, Rev: rev}).String()
				if pt.JournalPath != "" || pt.Quant != "" {
					key = ref + "\x00" + pt.GGUFFile + "\x00" + pt.MMProj
					if len(pt.Companions) > 0 {
						key += "\x00" + pt.JournalPath
					}
				}
				label = strings.TrimSuffix(strings.TrimPrefix(ref, store.RefPrefixHub), "@"+rev)
			}
		}
		if jobRefs[ref] {
			continue
		}
		i, ok := groups[key]
		if !ok {
			i = len(rows)
			groups[key] = i
			rows = append(rows, downloadRow{
				Kind: downloadKindPartial, Ref: ref, Label: label, Org: org, Repo: repo,
				Companions:     pt.Companions,
				CompanionsOnly: pt.CompanionsOnly,
				GGUFFile:       pt.GGUFFile, MMProj: pt.MMProj, DestPath: pt.DestPath, Age: pt.Age, ExpectedSize: pt.ExpectedSize,
			})
		} else if rows[i].ExpectedSize > 0 && pt.ExpectedSize > 0 {
			rows[i].ExpectedSize += pt.ExpectedSize
		} else {
			rows[i].ExpectedSize = 0
		}
		row := &rows[i]
		row.Partials = append(row.Partials, pt)
		row.Size += pt.Size
		row.Detail += " " + pt.DestPath
	}
	return rows
}

// journalDuplicatesRecent reports whether a terminal journal record is
// already represented by an in-memory recent entry: same input or
// canonical ref, finished within five minutes of the journal's finalize
// time (the same pull seen from both sides).
func journalDuplicatesRecent(rec download.ActivityRecord, recent []downloadHistory) bool {
	for _, h := range recent {
		if h.Ref != rec.Ref && (rec.CanonicalRef == "" || h.Ref != rec.CanonicalRef) {
			continue
		}
		d := h.At.Sub(rec.UpdatedAt)
		if d < 0 {
			d = -d
		}
		if d < 5*time.Minute {
			return true
		}
	}
	return false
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
	action := key.String()
	if action == "p" && row.Kind == downloadKindActive && row.Paused {
		// Resume the existing job with its original plan and projector.
		action = " "
	}
	switch action {
	case "p": // pull / resume the selected ref (resumes .partial mid-file)
		if row.Kind == downloadKindPartial && aliases.IsPLETable(row.DestPath) {
			m.setStatus(aliases.PLETableWarning)
		}
		for _, pt := range row.Partials {
			if pt.UpdateFrom != "" {
				return m, m.resumeModelUpdate(row)
			}
		}
		return m, m.companionPullForm(row.Ref, nil, row.MMProj, row.GGUFFile, nil, PullOpts{Companions: row.Companions,
			CompanionsOnly: row.CompanionsOnly})
	case "x": // stop the selected active download (cancel its job)
		if row.Kind == downloadKindExternal {
			m.setStatusErr("download started outside the TUI (pid %d) — stop it in its terminal; its progress keeps updating here", row.PID)
			return m, nil
		}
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
		if row.Kind == downloadKindExternal {
			m.setStatusErr("download started outside the TUI (pid %d) — pause it in its terminal; its progress keeps updating here", row.PID)
			return m, nil
		}
		if row.Kind != downloadKindActive {
			m.setStatusErr("pause/resume applies to active downloads")
			return m, nil
		}
		tr := m.svc.DownloadTracker()
		if row.Paused {
			tr.SetLabelPaused(row.Ref, false)
			m.setStatus("resumed %s", row.Ref)
			return m, nil
		}
		if !tr.SetLabelPaused(row.Ref, true) {
			// Not streaming yet (resolving/probing/verifying): stop with
			// a note — re-pulling resumes from the .partial.
			m.jobs.Cancel(row.JobID)
			m.setStatus("no active transfer to pause — stopped %s; re-pull (p) resumes from the .partial", row.Label)
			return m, nil
		}
		m.setStatus("paused %s — space resumes; the .partial stays resumable", row.Ref)
		return m, nil
	case "enter": // detail viewer
		return m, m.openModal(newViewerModal("Download — "+row.Label, m.formatDownloadDetail(row), m.width, m.height))
	case "D": // discard the selected partial (confirm)
		if row.Kind != downloadKindPartial {
			m.setStatusErr("discard applies to interrupted partial transfers")
			return m, nil
		}
		if len(row.Partials) == 1 {
			return m, m.confirmDiscardPartials(row.Label, row.Partials, true)
		}
		actions := []paletteAction{{
			Title: "Discard all files for this download",
			Hint:  "includes completed files",
			Run:   func(m *Model) tea.Cmd { return m.confirmDiscardPartials(row.Label, row.Partials, true) },
		}}
		for _, pt := range row.Partials {
			actions = append(actions, paletteAction{
				Title: filepath.Base(pt.DestPath), Hint: HumanBytes(pt.Size),
				Run: func(m *Model) tea.Cmd { return m.confirmDiscardPartials(row.Label, []PartialTransfer{pt}, false) },
			})
		}
		picker := newPickerModal("Discard download or one partial file", actions)
		picker.cursor = 1 // Keep the first individual file selected by default.
		return m, m.openModal(picker)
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
		// Journal-backed rows have no in-memory entry to remove: dismiss
		// the record path (and remove the disposable terminal journal
		// file best-effort so dismissal also persists across reattach).
		if row.ActivityPath != "" {
			if m.downloads.dismissed == nil {
				m.downloads.dismissed = map[string]bool{}
			}
			m.downloads.dismissed[row.ActivityPath] = true
			_ = os.Remove(row.ActivityPath)
		}
		if count := len(m.downloadsRows()); m.downloads.cursor >= count {
			m.downloads.cursor = max(0, count-1)
		}
		m.setStatus("removed %s from the recent list (files untouched)", row.Ref)
		return m, nil
	}
	return m, nil
}

func (m *Model) confirmDiscardPartials(label string, files []PartialTransfer, all bool) tea.Cmd {
	svc := m.svc
	var completed map[string]os.FileInfo
	if all {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		var err error
		completed, err = svc.completedForDiscard(ctx, files)
		if err != nil {
			m.setStatusErr("discard: %v", err)
			return nil
		}
	}
	var total int64
	var listing strings.Builder
	for _, pt := range files {
		total += pt.Size
		fmt.Fprintf(&listing, "\n%s", pt.PartialPath)
	}
	target := filepath.Base(files[0].PartialPath)
	if all {
		target = fmt.Sprintf("%d partial files", len(files))
		if len(files) == 1 {
			target = "1 partial file"
		}
		if len(completed) > 0 {
			target = fmt.Sprintf("%d files including %d completed", len(files)+len(completed), len(completed))
			listing.WriteString("\n\nCompleted files to remove")
			for _, path := range slices.Sorted(maps.Keys(completed)) {
				total += completed[path].Size()
				fmt.Fprintf(&listing, "\n%s", path)
			}
		}
	}
	return m.openModal(&confirmModal{
		title: "Discard download files",
		body: fmt.Sprintf("Discard %s (%s) for %s?\n\n"+
			"Only the files listed below and their resume data will be removed.\n%s",
			target, HumanBytes(total), label, listing.String()),
		onConfirm: func(m *Model) tea.Cmd {
			return m.startJob("discard download", func(ctx context.Context, _ jobEmitter) (any, error) {
				return nil, svc.discardPartials(ctx, files, completed)
			}, func(_ any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("discard: %v", err)
				} else {
					m.setStatus("discarded %s (%s)", target, HumanBytes(total))
				}
				return m.refreshDownloads()
			})
		},
	})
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
		return m.showModelUpdates(reports)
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
	case downloadKindExternal:
		fmt.Fprintf(&b, "source:  external process (pid %d) — started via CLI, not controlled by the TUI\n", row.PID)
		fmt.Fprintf(&b, "phase:   %s\n", orDash(row.Phase))
		if row.Detail != "" {
			fmt.Fprintf(&b, "detail:  %s\n", row.Detail)
		}
		if row.DestPath != "" {
			fmt.Fprintf(&b, "dest:    %s\n", row.DestPath)
		}
		if row.TotalBytes > 0 {
			fmt.Fprintf(&b, "bytes:   %s / %s (%.1f%%)\n", HumanBytes(row.BytesDone), HumanBytes(row.TotalBytes), row.Percent)
		} else {
			fmt.Fprintf(&b, "bytes:   %s downloaded\n", HumanBytes(row.BytesDone))
		}
		fmt.Fprintf(&b, "resumed from: %s\n", HumanBytes(row.ResumedFrom))
		fmt.Fprintf(&b, "elapsed: %s\n", time.Since(row.StartedAt).Round(time.Second))
	case downloadKindPartial:
		fmt.Fprintf(&b, "saved:   %s in %d partial file(s)\n", HumanBytes(row.Size), len(row.Partials))
		if row.Err != "" {
			fmt.Fprintf(&b, "last error: %s\n", row.Err)
		}
		if row.MMProj != "" {
			fmt.Fprintf(&b, "vision:  %s\n", row.MMProj)
		}
		b.WriteString("Press p to resume the model pull.\n")
		for _, pt := range row.Partials {
			fmt.Fprintf(&b, "\ndest:    %s\npartial: %s\nsize:    %s", pt.DestPath, pt.PartialPath, HumanBytes(pt.Size))
			if pt.ExpectedSize > 0 {
				fmt.Fprintf(&b, " / %s expected", HumanBytes(pt.ExpectedSize))
			}
			fmt.Fprintf(&b, "\nage:     %s since the last write\nbookkeeping: %s\n", pt.Age.Round(time.Second), orDash(pt.BookkeepingPath))
			if aliases.IsPLETable(pt.DestPath) {
				b.WriteString(aliases.PLETableWarning + "\n")
			}
		}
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
	title := "Hub · Downloads (transfers · partials · recent · Esc back)"
	if m.width < 64 {
		title = "Hub · Downloads"
	}
	return pane(title, true, header+renderTable(
		[]string{"kind", "label", "phase / status", "progress", "size", "age"},
		cells, m.downloads.cursor, m.tableRows(), m.paneTableWidth()), m.width, m.bodyBudget())
}

// downloadRowCells renders one row's table cells.
func (m *Model) downloadRowCells(row downloadRow) []string {
	var kindCell, phaseCell, progressCell, sizeCell, ageCell string
	switch row.Kind {
	case downloadKindActive, downloadKindExternal:
		kindCell = badge("active", row.Kind)
		if row.Paused {
			kindCell = badge("warn", "paused")
		}
		phaseCell = orDash(row.Phase)
		progressCell = "  — "
		if row.Percent >= 0 {
			progressCell = fmt.Sprintf("%3d%%", int(row.Percent))
		}
		if m.width >= 80 {
			progressCell += " " + progressBar(row.Percent, min(12, (m.width-50)/5))
		}
		sizeCell = HumanBytes(row.BytesDone)
		if row.TotalBytes > 0 {
			sizeCell += " / " + HumanBytes(row.TotalBytes)
		}
		ageCell = time.Since(row.StartedAt).Round(time.Second).String()
	case downloadKindPartial:
		kindCell = badge("warn", "partial")
		phaseCell = "resumable"
		if len(row.Partials) > 1 {
			phaseCell = fmt.Sprintf("%d files · resume", len(row.Partials))
		} else if aliases.IsPLETable(row.DestPath) {
			phaseCell = "resumable · PLE only"
		}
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
