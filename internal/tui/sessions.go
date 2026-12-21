package tui

// Ephemeral verified session tracking for detached TUI-launched `llmmgr
// serve` and `llmmgr run` background processes.
//
// Persistence lives strictly under <CacheHome>/tui-sessions.json (disposable
// runtime metadata like symlink-verify.json) — <StateHome> remains solely
// the five frozen schema-1 JSON state files plus logs/ and locks/.
//
// Security & PID-recycling invariants:
//
//   - NEVER stores API keys, tokens or credentials.
//   - Every session records PID + ProcStartTime (store.ReadProcStartTime).
//     ReconcileSessions prunes dead or recycled PIDs automatically, and no
//     signal is ever sent without re-verifying ProcStartTime first.
//   - Writes are atomic (sibling .tmp → fsync → rename → dir fsync).

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

const (
	sessionFileSchema = 1
	sessionsFileName  = "tui-sessions.json"

	// SessionKindServe marks a detached `llmmgr serve` router server.
	SessionKindServe = "serve"
	// SessionKindRun marks a detached `llmmgr run` model runner.
	SessionKindRun = "run"

	// EnvTUIManaged is set in the environment of `llmmgr serve` / `llmmgr run`
	// children spawned by the TUI itself so they do not double-register a
	// separate CLI session record in tui-sessions.json.
	EnvTUIManaged = "LLMMGR_TUI_MANAGED"
)

// DetachedSession is one live background process record (either TUI-launched
// or externally launched via `llmmgr serve`). It NEVER carries secrets.
type DetachedSession struct {
	ID            string `json:"id"`
	Kind          string `json:"kind"` // SessionKindServe | SessionKindRun
	PID           int    `json:"pid"`
	ProcStartTime uint64 `json:"proc_start_time"`
	// Address is "host:port" for serve, or "http://127.0.0.1:<port>" for run.
	Address     string `json:"address"`
	ModelLabel  string `json:"model_label,omitempty"`
	EngineLabel string `json:"engine_label,omitempty"`
	// InstanceID is the supervisor instance/lease ID parsed from `run` output.
	InstanceID  string `json:"instance_id,omitempty"`
	AuthEnabled bool   `json:"auth_enabled,omitempty"`
	// External marks a session started outside the TUI (e.g. `llmmgr serve`
	// from a terminal or service manager) rather than spawned by the TUI.
	External bool `json:"external,omitempty"`
	// LogID is the log file stem under <StateHome>/logs/<LogID>.log.
	LogID     string `json:"log_id"`
	StartedAt string `json:"started_at"`
}

type sessionsDoc struct {
	Schema   int               `json:"schema"`
	Sessions []DetachedSession `json:"sessions"`
}

var sessionsMu sync.Mutex

func sessionsFilePath(paths config.Paths) string {
	return filepath.Join(paths.CacheHome(), sessionsFileName)
}

// isSessionAlive reports whether sess's process is still alive AND still has
// the exact recorded process start time (guarding against PID recycling).
func isSessionAlive(sess DetachedSession) bool {
	if sess.PID <= 0 || sess.ProcStartTime == 0 {
		return false
	}
	st, err := store.ReadProcStartTime(sess.PID)
	return err == nil && st == sess.ProcStartTime
}

// ReconcileSessions loads <CacheHome>/tui-sessions.json, drops dead or
// PID-recycled entries (atomically rewriting the file when pruned), and
// returns the live sessions. A missing file yields an empty slice with nil
// error.
func ReconcileSessions(paths config.Paths) ([]DetachedSession, error) {
	sessionsMu.Lock()
	defer sessionsMu.Unlock()

	doc, exists, err := readSessionsDocLocked(sessionsFilePath(paths))
	if err != nil {
		return nil, err
	}
	if !exists {
		return nil, nil
	}
	alive := make([]DetachedSession, 0, len(doc.Sessions))
	pruned := false
	for _, s := range doc.Sessions {
		if isSessionAlive(s) {
			alive = append(alive, s)
		} else {
			pruned = true
		}
	}
	if pruned {
		doc.Sessions = alive
		if werr := writeSessionsDocLocked(sessionsFilePath(paths), doc); werr != nil {
			return alive, fmt.Errorf("tui: reconcile sessions write: %w", werr)
		}
	}
	return alive, nil
}

// errUnsupportedSessionSchema marks a tui-sessions.json written by an
// unrecognized newer schema version so UpsertSession fails loudly instead
// of silently overwriting it (AGENTGUIDE.md §3).
var errUnsupportedSessionSchema = errors.New("unsupported sessions schema")

// UpsertSession atomically records or updates one detached session in
// <CacheHome>/tui-sessions.json.
func UpsertSession(paths config.Paths, sess DetachedSession) error {
	sessionsMu.Lock()
	defer sessionsMu.Unlock()

	path := sessionsFilePath(paths)
	doc, _, err := readSessionsDocLocked(path)
	if err != nil {
		if errors.Is(err, errUnsupportedSessionSchema) {
			return err
		}
		// A corrupt disposable cache file is replaced cleanly.
		doc = sessionsDoc{Schema: sessionFileSchema}
	}
	kept := make([]DetachedSession, 0, len(doc.Sessions)+1)
	for _, existing := range doc.Sessions {
		if existing.ID == sess.ID {
			continue
		}
		if existing.Kind == sess.Kind && existing.PID == sess.PID && existing.ProcStartTime == sess.ProcStartTime {
			continue
		}
		if sess.Kind == SessionKindServe && existing.Kind == SessionKindServe && !isSessionAlive(existing) {
			continue
		}
		if isSessionAlive(existing) {
			kept = append(kept, existing)
		}
	}
	kept = append(kept, sess)
	doc.Schema = sessionFileSchema
	doc.Sessions = kept
	return writeSessionsDocLocked(path, doc)
}

// RemoveSession atomically removes one session ID from
// <CacheHome>/tui-sessions.json. A missing file or unknown ID is a no-op.
func RemoveSession(paths config.Paths, id string) error {
	sessionsMu.Lock()
	defer sessionsMu.Unlock()

	path := sessionsFilePath(paths)
	doc, exists, err := readSessionsDocLocked(path)
	if err != nil || !exists {
		return err
	}
	kept := make([]DetachedSession, 0, len(doc.Sessions))
	changed := false
	for _, s := range doc.Sessions {
		if s.ID == id {
			changed = true
			continue
		}
		kept = append(kept, s)
	}
	if !changed {
		return nil
	}
	doc.Schema = sessionFileSchema
	doc.Sessions = kept
	return writeSessionsDocLocked(path, doc)
}

func readSessionsDocLocked(path string) (sessionsDoc, bool, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return sessionsDoc{Schema: sessionFileSchema}, false, nil
		}
		return sessionsDoc{}, false, fmt.Errorf("tui: read sessions %s: %w", path, err)
	}
	var doc sessionsDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		return sessionsDoc{}, true, fmt.Errorf("tui: parse sessions %s: %w", path, err)
	}
	if doc.Schema != sessionFileSchema {
		return sessionsDoc{}, true, fmt.Errorf("tui: %w %d", errUnsupportedSessionSchema, doc.Schema)
	}
	return doc, true, nil
}

func writeSessionsDocLocked(path string, doc sessionsDoc) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("tui: create sessions dir %s: %w", dir, err)
	}
	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return fmt.Errorf("tui: marshal sessions: %w", err)
	}
	data = append(data, '\n')
	tmp := fmt.Sprintf("%s.tmp.%d.%s", filepath.Base(path), os.Getpid(), sessionRandToken())
	tmpPath := filepath.Join(dir, tmp)
	f, err := os.OpenFile(tmpPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return fmt.Errorf("tui: create sessions temp file: %w", err)
	}
	err = func() error {
		if _, err := f.Write(data); err != nil {
			return err
		}
		if err := f.Sync(); err != nil {
			return err
		}
		return f.Close()
	}()
	if err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return fmt.Errorf("tui: write sessions temp file: %w", err)
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("tui: rename sessions file: %w", err)
	}
	if d, derr := os.Open(dir); derr == nil {
		syncErr := d.Sync()
		closeErr := d.Close()
		if syncErr != nil {
			return fmt.Errorf("tui: sync sessions dir: %w", syncErr)
		}
		if closeErr != nil {
			return fmt.Errorf("tui: close sessions dir: %w", closeErr)
		}
	}
	return nil
}

func sessionRandToken() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}
