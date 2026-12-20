package tui

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ErrLogActive is returned when deleting a log file that is currently active
// without force.
var ErrLogActive = errors.New("log is currently active")

// ActiveLogInfo describes why a log file is currently considered active.
type ActiveLogInfo struct {
	PID     int
	Process string
	Reason  string
}

func (a ActiveLogInfo) describe() string {
	switch {
	case a.PID > 0 && a.Process != "":
		return fmt.Sprintf("%s: pid %d (%s)", a.Reason, a.PID, a.Process)
	case a.PID > 0:
		return fmt.Sprintf("%s: pid %d", a.Reason, a.PID)
	case a.Process != "":
		return fmt.Sprintf("%s (%s)", a.Reason, a.Process)
	case a.Reason != "":
		return a.Reason
	default:
		return "active"
	}
}

// DeletedLog records one log file removed (or selected in dry-run) by prune.
type DeletedLog struct {
	ID    string
	Bytes int64
}

// PruneLogsResult summarizes a log prune operation.
type PruneLogsResult struct {
	Removed    []DeletedLog
	BytesFreed int64
	KeptActive []string
	DryRun     bool
}

// DeleteLogResult summarizes a single log file deletion.
type DeleteLogResult struct {
	ID         string
	BytesFreed int64
	Forced     bool
}

// NormalizeLogID normalizes a user-supplied log identifier (accepting either
// `<stem>` or `<stem>.log`) and validates it as a single safe path segment.
func NormalizeLogID(raw string) (string, error) {
	id := strings.TrimSuffix(raw, ".log")
	if err := config.ValidateSegment(id); err != nil {
		return "", fmt.Errorf("invalid log id %q: %w", raw, err)
	}
	return id, nil
}

// safeLogPath resolves `<logsDir>/<id>.log` with strict path-traversal and
// symlink containment guarantees matching ReadLog, plus an Lstat check that
// rejects symlinks (including internal or dangling symlinks) and non-regular
// files.
func safeLogPath(logsDir, id string) (string, os.FileInfo, error) {
	if err := config.ValidateSegment(id); err != nil {
		return "", nil, fmt.Errorf("invalid log id %q: %w", id, err)
	}
	path, err := config.SafeJoin(logsDir, id+".log")
	if err != nil {
		return "", nil, fmt.Errorf("invalid log path for %q: %w", id, err)
	}
	info, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "", nil, fmt.Errorf("log %q does not exist: %w", id, os.ErrNotExist)
		}
		return "", nil, fmt.Errorf("stat log %q: %w", id, err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return "", nil, fmt.Errorf("refusing to follow symlink for log %q", id)
	}
	if !info.Mode().IsRegular() {
		return "", nil, fmt.Errorf("log %q is not a regular file", id)
	}
	return path, info, nil
}

// liveDetachedSessions returns live verified detached TUI sessions from
// <CacheHome>/tui-sessions.json. When readOnly is true, stale entries are
// filtered in memory without rewriting the file on disk.
func liveDetachedSessions(paths config.Paths, readOnly bool) ([]DetachedSession, error) {
	if !readOnly {
		return ReconcileSessions(paths)
	}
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
	for _, s := range doc.Sessions {
		if isSessionAlive(s) {
			alive = append(alive, s)
		}
	}
	return alive, nil
}

// FindActiveLogs identifies every log ID currently in active use by combining:
//  1. caller-provided active RuntimeManager instances,
//  2. live verified process leases in engineInventory.json (PID + start time),
//  3. live verified detached TUI sessions in tui-sessions.json (PID + start time),
//  4. OS-level open write FDs pointing into LogsDir (Linux /proc).
//
// When readOnly is false, stale leases and sessions are reconciled on disk.
func FindActiveLogs(ctx context.Context, paths config.Paths, stores *store.Manager, instances []InstanceInfo, readOnly bool) (map[string]ActiveLogInfo, error) {
	active := make(map[string]ActiveLogInfo)

	// 1. In-process / caller-supplied runtime instances.
	for _, inst := range instances {
		info := ActiveLogInfo{
			PID:    inst.PID,
			Reason: "active instance",
		}
		switch inst.Source {
		case "tui-router":
			info.Process = "llmmgr serve"
		case "tui-run":
			info.Process = "llmmgr run"
		default:
			info.Process = "engine"
		}
		if inst.LogID != "" {
			active[inst.LogID] = info
		}
		if inst.InstanceID != "" && inst.InstanceID != inst.LogID {
			if _, exists := active[inst.InstanceID]; !exists {
				active[inst.InstanceID] = info
			}
		}
	}

	// 2. Persisted engineInventory.json process leases (PID + start time verified).
	if stores != nil {
		doc, err := stores.EngineInventory().Read(ctx)
		if err != nil {
			return nil, fmt.Errorf("read engine leases: %w", err)
		}
		if len(doc.Leases) > 0 {
			removed, rerr := store.ReconcileStaleLeases(doc)
			if rerr != nil {
				return nil, fmt.Errorf("reconcile engine leases: %w", rerr)
			}
			leases := doc.Leases
			if len(removed) > 0 && !readOnly {
				var persisted []store.ProcessLease
				if uerr := stores.EngineInventory().Update(ctx, func(live *store.EngineInventoryDoc) error {
					if _, err := store.ReconcileStaleLeases(live); err != nil {
						return err
					}
					persisted = append([]store.ProcessLease(nil), live.Leases...)
					return nil
				}); uerr != nil {
					return nil, fmt.Errorf("persist reconciled engine leases: %w", uerr)
				}
				leases = persisted
			}
			for _, l := range leases {
				if l.LeaseID == "" {
					continue
				}
				if _, exists := active[l.LeaseID]; !exists {
					active[l.LeaseID] = ActiveLogInfo{
						PID:     l.PID,
						Process: "engine",
						Reason:  "active lease",
					}
				}
			}
		}
	}

	// 3. Detached TUI sessions (PID + start time verified).
	if paths.CacheHome() != "" {
		sessions, err := liveDetachedSessions(paths, readOnly)
		if err != nil {
			return nil, fmt.Errorf("reconcile detached sessions: %w", err)
		}
		for _, sess := range sessions {
			proc := "llmmgr"
			switch sess.Kind {
			case SessionKindServe:
				proc = "llmmgr serve"
			case SessionKindRun:
				proc = "llmmgr run"
			}
			info := ActiveLogInfo{
				PID:     sess.PID,
				Process: proc,
				Reason:  "active session",
			}
			if sess.LogID != "" {
				if _, exists := active[sess.LogID]; !exists {
					active[sess.LogID] = info
				}
			}
			if sess.InstanceID != "" {
				if _, exists := active[sess.InstanceID]; !exists {
					active[sess.InstanceID] = info
				}
			}
		}
	}

	// 4. OS-level open write FDs pointing directly into LogsDir.
	for id, w := range findOpenLogWriters(paths.LogsDir()) {
		existing, exists := active[id]
		info := ActiveLogInfo{
			PID:     w.PID,
			Process: w.Process,
			Reason:  "open writer",
		}
		if exists {
			if info.PID == 0 {
				info.PID = existing.PID
			}
			if info.Process == "" {
				info.Process = existing.Process
			}
		}
		active[id] = info
	}

	return active, nil
}

// DeleteLogFile safely deletes a single log file inside paths.LogsDir().
// rawID may be passed with or without the ".log" suffix. Active logs are
// refused with ErrLogActive unless force is true. Symlinks and path traversal
// are always rejected.
func DeleteLogFile(ctx context.Context, paths config.Paths, stores *store.Manager, instances []InstanceInfo, rawID string, force bool) (DeleteLogResult, error) {
	id, err := NormalizeLogID(rawID)
	if err != nil {
		return DeleteLogResult{}, err
	}
	path, info, err := safeLogPath(paths.LogsDir(), id)
	if err != nil {
		return DeleteLogResult{}, err
	}

	active, err := FindActiveLogs(ctx, paths, stores, instances, false)
	if err != nil {
		if !force {
			return DeleteLogResult{}, fmt.Errorf("check active logs: %w", err)
		}
	}
	activeInfo, isActive := active[id]
	if isActive && !force {
		return DeleteLogResult{}, fmt.Errorf("%w: %q (%s)", ErrLogActive, id, activeInfo.describe())
	}

	if err := os.Remove(path); err != nil {
		if os.IsNotExist(err) {
			return DeleteLogResult{}, fmt.Errorf("log %q does not exist: %w", id, os.ErrNotExist)
		}
		return DeleteLogResult{}, fmt.Errorf("remove log %q: %w", id, err)
	}
	return DeleteLogResult{
		ID:         id,
		BytesFreed: info.Size(),
		Forced:     isActive && force,
	}, nil
}

// PruneLogFiles deletes all inactive regular `.log` files in paths.LogsDir(),
// preserving every active log (open write FDs, active runtime instances, live
// verified engine leases, and live verified detached TUI sessions). Symlinks
// and non-regular files are never followed or deleted. When dryRun is true, no
// files are removed and no state files are modified.
func PruneLogFiles(ctx context.Context, paths config.Paths, stores *store.Manager, instances []InstanceInfo, dryRun bool) (PruneLogsResult, error) {
	res := PruneLogsResult{DryRun: dryRun}
	logsDir := paths.LogsDir()
	dirEntries, err := os.ReadDir(logsDir)
	if err != nil {
		if os.IsNotExist(err) {
			return res, nil
		}
		return res, fmt.Errorf("read logs dir: %w", err)
	}

	active, err := FindActiveLogs(ctx, paths, stores, instances, dryRun)
	if err != nil {
		return res, fmt.Errorf("check active logs: %w", err)
	}

	for _, de := range dirEntries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".log") {
			continue
		}
		id := strings.TrimSuffix(de.Name(), ".log")
		path, info, err := safeLogPath(logsDir, id)
		if err != nil {
			// Skip symlinks, non-regular files, or invalid names safely.
			continue
		}
		if _, isActive := active[id]; isActive {
			res.KeptActive = append(res.KeptActive, id)
			continue
		}
		size := info.Size()
		if !dryRun {
			if err := os.Remove(path); err != nil {
				if os.IsNotExist(err) {
					continue
				}
				return res, fmt.Errorf("remove log %q: %w", id, err)
			}
		}
		res.Removed = append(res.Removed, DeletedLog{ID: id, Bytes: size})
		res.BytesFreed += size
	}

	sort.Slice(res.Removed, func(i, j int) bool { return res.Removed[i].ID < res.Removed[j].ID })
	sort.Strings(res.KeptActive)
	return res, nil
}

// DeleteLog deletes one log file in the service's effective LogsDir.
func (s *Service) DeleteLog(ctx context.Context, instances []InstanceInfo, id string, force bool) (DeleteLogResult, error) {
	return DeleteLogFile(ctx, s.effPaths(), s.Stores(), instances, id, force)
}

// PruneLogs deletes all inactive log files in the service's effective LogsDir.
func (s *Service) PruneLogs(ctx context.Context, instances []InstanceInfo, dryRun bool) (PruneLogsResult, error) {
	return PruneLogFiles(ctx, s.effPaths(), s.Stores(), instances, dryRun)
}
