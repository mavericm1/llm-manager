package download

// Cross-process download activity journal: every model pull (CLI
// `llmmgr pull`/`run` in its own process, or a TUI pull job) writes one
// small JSON record per pull invocation under
// <CacheHome>/download-activity/<pid>-<seq>-<startns>.json, updated
// (atomically, via tmp+rename) as progress arrives and finalized with the
// terminal status. Keeping the journal in its own sibling directory under
// <CacheHome> (alongside tui-sessions.json) leaves <CacheHome>/downloads
// strictly for in-flight transfer resume bookkeeping so it is empty after
// every committed pull. The TUI — a different process from a CLI pull —
// reads these records to list externally-started downloads as live rows in
// its Downloads tab (and to keep showing recent completions after a
// restart / reattach), instead of only noticing a staged .partial on a
// rescan.
//
// Security rules mirror the Tracker: records never contain URLs, signed
// query parameters or tokens — only the pull reference, local paths and
// byte counters. Writes are best-effort: a journal failure never affects
// the download itself. A record whose process died mid-pull stays
// "active" on disk; readers must liveness-check PID + ProcStartTime and
// treat dead actives as interrupted (their .partial row represents them).

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Activity statuses recorded in the journal.
const (
	ActivityActive   = "active"
	ActivityComplete = "complete"
	ActivityFailed   = "failed"
	ActivityStopped  = "stopped"
)

// DownloadedFile identifies a file published by this attempt, excluding
// pre-existing members that the pull merely checked and reused.
type DownloadedFile struct {
	Size       int64     `json:"size"`
	ModifiedAt time.Time `json:"modified_at"`
}

// ActivityRecord is one on-disk pull-activity record.
type ActivityRecord struct {
	// PID / ProcStartTime identify the writing process (liveness is
	// verified against both, so a recycled PID is never mistaken for the
	// pull process). ProcStartTime is the platform process start time
	// (0 = unknown).
	PID           int    `json:"pid"`
	ProcStartTime uint64 `json:"proc_start_time"`
	// Ref is the user input reference (alias or hf:… spelling).
	Ref string `json:"ref"`
	// CanonicalRef is the resolved canonical reference, once known (""
	// during resolving).
	CanonicalRef string `json:"canonical_ref,omitempty"`
	// Label is the optional tracker-style label of the pull.
	Label string `json:"label,omitempty"`
	// MMProj is the resolved projector path, relative to the pinned model root.
	MMProj string `json:"mmproj,omitempty"`
	// UpdateFrom identifies the previous local set for a resumable update.
	UpdateFrom     string   `json:"update_from,omitempty"`
	Companions     []string `json:"companions,omitempty"`
	CompanionsOnly bool     `json:"companions_only,omitempty"`
	GGUFFile       string   `json:"gguf_file,omitempty"`
	// Phase / Detail / DestPath describe the latest progress event.
	Phase    string `json:"phase,omitempty"`
	Detail   string `json:"detail,omitempty"`
	DestPath string `json:"dest_path,omitempty"`
	// DestPaths remembers all members so a restarted UI can associate
	// interrupted shards and companion files with this pull.
	DestPaths []string `json:"dest_paths,omitempty"`
	// An empty map distinguishes a new pull with no completions from a
	// legacy record (nil) that didn't track individual completions.
	Downloaded map[string]DownloadedFile `json:"downloaded"`
	// Byte counters of the latest progress event.
	BytesDone   int64 `json:"bytes_done"`
	TotalBytes  int64 `json:"total_bytes"`
	ResumedFrom int64 `json:"resumed_from"`
	// MembersDone / MembersTotal are the pull member counters.
	MembersDone  int `json:"members_done"`
	MembersTotal int `json:"members_total"`
	// Status is active|complete|failed|stopped; Display is the published set
	// identity on completion; Err is the terminal failure ("" on success).
	Status    string    `json:"status"`
	Display   string    `json:"display,omitempty"`
	Err       string    `json:"err,omitempty"`
	StartedAt time.Time `json:"started_at"`
	UpdatedAt time.Time `json:"updated_at"`
	// Path is the record file path (reader-populated, never persisted).
	Path string `json:"-"`
}

// ActivityDir returns the journal directory under the cache home
// (<CacheHome>/download-activity). Returns "" when cacheHome is empty so
// callers never accidentally write into the current working directory.
func ActivityDir(cacheHome string) string {
	if strings.TrimSpace(cacheHome) == "" {
		return ""
	}
	return filepath.Join(cacheHome, "download-activity")
}

// ActivityUpdate is one progress snapshot handed to ActivityWriter.Update.
type ActivityUpdate struct {
	Downloaded     bool
	Companions     []string
	CompanionsOnly bool
	GGUFFile       string
	UpdateFrom     string
	MMProj         string
	CanonicalRef   string
	Phase          string
	Detail         string
	DestPath       string
	BytesDone      int64
	TotalBytes     int64
	ResumedFrom    int64
	MembersDone    int
	MembersTotal   int
}

// activityWriteInterval throttles progress writes (phase changes and the
// terminal finalize always write immediately).
const activityWriteInterval = 250 * time.Millisecond

var activitySeq atomic.Int64

// ActivityWriter owns one journal record file for one pull invocation.
type ActivityWriter struct {
	mu   sync.Mutex
	dir  string
	path string
	rec  ActivityRecord
	seen map[string]bool
	last time.Time
	done bool
}

// NewActivityWriter creates the record for one pull and writes its initial
// "resolving" snapshot (so the pull is visible cross-process before the
// first byte lands). pid/procStart identify the writing process; dir is
// the journal directory (see ActivityDir). All errors are best-effort:
// callers treat a nil writer as "no journaling".
func NewActivityWriter(dir, ref, label string, pid int, procStart uint64) (*ActivityWriter, error) {
	if dir == "" || strings.TrimSpace(ref) == "" || pid <= 0 {
		return nil, fmt.Errorf("download: activity journal: invalid arguments")
	}
	now := time.Now()
	name := fmt.Sprintf("%d-%d-%d.json", pid, activitySeq.Add(1), now.UnixNano())
	w := &ActivityWriter{
		dir:  dir,
		path: filepath.Join(dir, name),
		seen: make(map[string]bool),
		rec: ActivityRecord{
			PID: pid, ProcStartTime: procStart,
			Ref: ref, Label: label,
			Phase: "resolving", Status: ActivityActive,
			StartedAt: now, UpdatedAt: now,
			Downloaded: make(map[string]DownloadedFile),
		},
	}
	w.rec.Path = w.path
	if err := w.writeLocked(now); err != nil {
		return nil, err
	}
	return w, nil
}

// Path returns the record file path.
func (w *ActivityWriter) Path() string { return w.path }

// Update records one progress snapshot (throttled; a phase change or a
// member change writes immediately).
func (w *ActivityWriter) Update(u ActivityUpdate) {
	if w == nil {
		return
	}
	now := time.Now()
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.done {
		return
	}
	changed := u.Phase != w.rec.Phase ||
		u.MembersDone != w.rec.MembersDone || u.MembersTotal != w.rec.MembersTotal
	if len(u.Companions) > 0 && len(w.rec.Companions) == 0 {
		w.rec.Companions = append([]string(nil), u.Companions...)
		w.rec.CompanionsOnly = u.CompanionsOnly
		changed = true
	}
	if u.GGUFFile != "" && u.GGUFFile != w.rec.GGUFFile {
		w.rec.GGUFFile = u.GGUFFile
		changed = true
	}
	if u.UpdateFrom != "" && u.UpdateFrom != w.rec.UpdateFrom {
		w.rec.UpdateFrom = u.UpdateFrom
		changed = true
	}
	if u.MMProj != "" && u.MMProj != w.rec.MMProj {
		w.rec.MMProj = u.MMProj
		changed = true
	}
	if u.CanonicalRef != "" && u.CanonicalRef != w.rec.CanonicalRef {
		w.rec.CanonicalRef = u.CanonicalRef
		changed = true
	}
	if u.Phase != "" {
		w.rec.Phase = u.Phase
	}
	w.rec.Detail = u.Detail
	if u.DestPath != "" {
		w.rec.DestPath = u.DestPath
		if u.Downloaded {
			if info, err := os.Lstat(u.DestPath); err == nil && info.Mode().IsRegular() {
				w.rec.Downloaded[u.DestPath] = DownloadedFile{Size: info.Size(), ModifiedAt: info.ModTime()}
				changed = true
			}
		}
		if !w.seen[u.DestPath] {
			w.seen[u.DestPath] = true
			w.rec.DestPaths = append(w.rec.DestPaths, u.DestPath)
			changed = true
		}
	}
	w.rec.BytesDone = u.BytesDone
	w.rec.TotalBytes = u.TotalBytes
	w.rec.ResumedFrom = u.ResumedFrom
	w.rec.MembersDone = u.MembersDone
	w.rec.MembersTotal = u.MembersTotal
	if changed || now.Sub(w.last) >= activityWriteInterval {
		_ = w.writeLocked(now)
	}
}

// Finalize marks the terminal status (complete, stopped or failed) and writes the final record.
func (w *ActivityWriter) Finalize(status, display string, err error) {
	if w == nil {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.done {
		return
	}
	w.done = true
	w.rec.Status = status
	if status == ActivityComplete {
		w.rec.Phase = string(PhaseComplete)
	}
	w.rec.Display = display
	if err != nil {
		w.rec.Err = capActivityErr(redactURLError(err).Error())
	}
	_ = w.writeLocked(time.Now())
}

func capActivityErr(s string) string {
	const maxRunes = 500
	runes := []rune(s)
	if len(runes) > maxRunes {
		return string(runes[:maxRunes-1]) + "…"
	}
	return s
}

// writeLocked persists the current record atomically (tmp + rename).
// w.mu must be held.
func (w *ActivityWriter) writeLocked(now time.Time) error {
	if err := os.MkdirAll(w.dir, 0o755); err != nil {
		return err
	}
	w.rec.UpdatedAt = now
	data, err := json.Marshal(w.rec)
	if err != nil {
		return err
	}
	tmp := w.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmp, w.path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	w.last = now
	return nil
}

// ListActivityRecords reads every journal record in dir (best-effort:
// unreadable or malformed files are skipped), newest first by UpdatedAt.
// A missing directory yields no records and no error.
func ListActivityRecords(dir string) ([]ActivityRecord, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []ActivityRecord
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		path := filepath.Join(dir, e.Name())
		data, rerr := os.ReadFile(path)
		if rerr != nil {
			continue
		}
		var rec ActivityRecord
		if json.Unmarshal(data, &rec) != nil || rec.PID <= 0 || rec.Ref == "" {
			continue
		}
		rec.Path = path
		out = append(out, rec)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].UpdatedAt.After(out[j].UpdatedAt) })
	return out, nil
}
