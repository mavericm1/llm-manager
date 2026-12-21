package tui

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/mavericm1/llm-manager/internal/store"
)

// LogEntry describes one log file in <StateHome>/logs/ enriched with file
// metadata, resolved model/engine/server context, and live open-writer
// detection so logs currently being written to by open llmmgr/engine
// processes stand out immediately.
type LogEntry struct {
	// ID is the log file stem (<LogsDir>/<ID>.log).
	ID string
	// Size is the current file size in bytes.
	Size int64
	// ModTime is the last modification timestamp.
	ModTime time.Time
	// Active reports whether an open llmmgr or engine process is currently
	// writing to this log file.
	Active bool
	// WriterPID is the PID of the active writer process (0 when idle).
	WriterPID int
	// WriterProc is the OS process name or runtime role (e.g. "llmmgr",
	// "llama-server").
	WriterProc string
	// Source is the human-readable context for this log (e.g. "router
	// server", "qwen4-35b-a3b · llamAmpere/cuda12", or "model run").
	Source string
	// ModelName is the resolved model name (empty for non-model logs such as
	// the router server).
	ModelName string
	// EngineName is the resolved engine name/variant (empty when unknown or
	// not applicable).
	EngineName string
}

// ListLogEntries returns every .log file in <StateHome>/logs/ enriched with
// size, modification time, resolved model/engine context, and live writer
// status (combining open write FDs, RuntimeManager instances, and active
// process leases). Active logs sort first, then newest modification time.
func (s *Service) ListLogEntries(ctx context.Context, instances []InstanceInfo) ([]LogEntry, error) {
	logsDir := s.effPaths().LogsDir()
	dirEntries, err := os.ReadDir(logsDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("tui: read logs dir: %w", err)
	}

	// Build digest-prefix lookup maps from local inventories (best-effort)
	// so `<model12>-<engine12>-<N>` logs show human-readable model & engine
	// names even after the process exits.
	modelByPrefix, engineByPrefix := s.logDigestLabels(ctx)

	// Active runtime instances indexed by their log file stem.
	instByLogID := make(map[string]InstanceInfo, len(instances))
	for _, inst := range instances {
		logID := inst.LogID
		if logID == "" {
			logID = inst.InstanceID
		}
		if logID != "" {
			instByLogID[logID] = inst
		}
		if inst.InstanceID != "" && inst.InstanceID != logID {
			if _, exists := instByLogID[inst.InstanceID]; !exists {
				instByLogID[inst.InstanceID] = inst
			}
		}
	}

	// Live active logs combining open write FDs, verified leases, detached
	// sessions, and caller-supplied instances (best-effort on store read
	// errors so listing logs still works even if a store is unreadable).
	activeLogs, err := FindActiveLogs(ctx, s.effPaths(), s.Stores(), instances, true)
	if err != nil {
		// Fall back to open write FDs only.
		activeLogs = make(map[string]ActiveLogInfo)
		for id, w := range findOpenLogWriters(logsDir) {
			activeLogs[id] = ActiveLogInfo{PID: w.PID, Process: w.Process, Reason: "open writer"}
		}
	}

	out := make([]LogEntry, 0, len(dirEntries))
	for _, de := range dirEntries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".log") {
			continue
		}
		id := strings.TrimSuffix(de.Name(), ".log")
		var size int64
		var modTime time.Time
		if info, ierr := de.Info(); ierr == nil {
			size = info.Size()
			modTime = info.ModTime()
		} else if info, serr := os.Stat(filepath.Join(logsDir, de.Name())); serr == nil {
			size = info.Size()
			modTime = info.ModTime()
		}

		source, modelName, engineName := inferLogSource(id, modelByPrefix, engineByPrefix)
		entry := LogEntry{
			ID:         id,
			Size:       size,
			ModTime:    modTime,
			Source:     source,
			ModelName:  modelName,
			EngineName: engineName,
		}

		if inst, ok := instByLogID[id]; ok {
			entry.Active = true
			entry.WriterPID = inst.PID
			switch inst.Source {
			case "tui-router":
				entry.WriterProc = "llmmgr serve"
				entry.Source = "router server"
				entry.ModelName = ""
				entry.EngineName = ""
			case "tui-run":
				entry.WriterProc = "llmmgr run"
				if inst.ModelLabel != "" {
					entry.ModelName = inst.ModelLabel
				}
				if inst.EngineLabel != "" {
					entry.EngineName = inst.EngineLabel
				}
				if src := joinModelEngine(entry.ModelName, entry.EngineName); src != "" {
					entry.Source = src
				}
			default:
				entry.WriterProc = "engine"
				if inst.ModelLabel != "" && entry.ModelName == "" {
					entry.ModelName = inst.ModelLabel
				}
				if inst.EngineLabel != "" && entry.EngineName == "" {
					entry.EngineName = inst.EngineLabel
				}
				if entry.Source == "" {
					entry.Source = joinModelEngine(entry.ModelName, entry.EngineName)
				}
			}
		}
		if a, ok := activeLogs[id]; ok {
			entry.Active = true
			if a.PID > 0 {
				entry.WriterPID = a.PID
			}
			if a.Process != "" && (entry.WriterProc == "" || a.Reason == "open writer") {
				entry.WriterProc = a.Process
			}
		}
		if entry.Source == "" {
			if entry.WriterProc != "" {
				entry.Source = entry.WriterProc
			} else {
				entry.Source = "instance"
			}
		}
		out = append(out, entry)
	}

	sortLogEntries(out)
	return out, nil
}

// sortLogEntries places currently active (open writer) logs first, then
// sorts newest-modified first with deterministic ID tie-breaking.
func sortLogEntries(entries []LogEntry) {
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].Active != entries[j].Active {
			return entries[i].Active
		}
		if !entries[i].ModTime.Equal(entries[j].ModTime) {
			return entries[i].ModTime.After(entries[j].ModTime)
		}
		return entries[i].ID > entries[j].ID
	})
}

// modelShortLabel returns the concise human-readable label for a model set,
// preferring its first alias when present and falling back to ModelDisplayID.
func modelShortLabel(ms store.ModelSet) string {
	if len(ms.Aliases) > 0 && strings.TrimSpace(ms.Aliases[0]) != "" {
		return strings.TrimSpace(ms.Aliases[0])
	}
	return ModelDisplayID(ms)
}

// formatEngineLabel renders an engine install's canonical human-readable
// name/variant label (e.g. "llamAmpere/cuda12", or "llamAmpere" when variant
// is empty).
func formatEngineLabel(name, variant string) string {
	name = strings.TrimSpace(name)
	variant = strings.TrimSpace(variant)
	switch {
	case name != "" && variant != "":
		return name + "/" + variant
	case name != "":
		return name
	default:
		return variant
	}
}

// joinModelEngine combines non-empty model and engine labels with " · ".
func joinModelEngine(model, engine string) string {
	switch {
	case model != "" && engine != "":
		return model + " · " + engine
	case model != "":
		return model
	default:
		return engine
	}
}

// digestLabels loads best-effort full-digest -> human label maps from
// modelInventory.json and engineInventory.json.
func (s *Service) digestLabels(ctx context.Context) (models map[string]string, engines map[string]string) {
	models = map[string]string{}
	engines = map[string]string{}

	if inv, err := s.Stores().ModelInventory().Read(ctx); err == nil {
		for _, ms := range inv.Sets {
			if ms.SetDigest == "" {
				continue
			}
			models[ms.SetDigest] = modelShortLabel(ms)
		}
	}
	if einv, err := s.Stores().EngineInventory().Read(ctx); err == nil {
		for _, eng := range einv.Installs {
			if eng.Digest == "" {
				continue
			}
			engines[eng.Digest] = formatEngineLabel(eng.Name, eng.Variant)
		}
	}
	return models, engines
}

// logDigestLabels loads best-effort 12-hex digest prefix -> human label
// maps from modelInventory.json and engineInventory.json.
func (s *Service) logDigestLabels(ctx context.Context) (models map[string]string, engines map[string]string) {
	fullModels, fullEngines := s.digestLabels(ctx)
	models = make(map[string]string, len(fullModels))
	engines = make(map[string]string, len(fullEngines))
	for digest, label := range fullModels {
		if prefix := ShortDigest(digest); prefix != "" {
			models[prefix] = label
		}
	}
	for digest, label := range fullEngines {
		if prefix := ShortDigest(digest); prefix != "" {
			engines[prefix] = label
		}
	}
	return models, engines
}

// inferLogSource derives a friendly source label from a log file stem and
// also returns explicit model and engine names when available.
//   - "tui-serve-*" -> "router server"
//   - "tui-run-*"   -> "model run"
//   - "<model12>-<engine12>-<N>" -> "<model> · <engine>" (when resolved)
func inferLogSource(id string, models, engines map[string]string) (source, modelName, engineName string) {
	switch {
	case strings.HasPrefix(id, "tui-serve-"):
		return "router server", "", ""
	case strings.HasPrefix(id, "tui-run-"):
		return "model run", "", ""
	}
	parts := strings.Split(id, "-")
	if len(parts) >= 3 && len(parts[0]) == 12 && len(parts[1]) == 12 {
		mLabel := models[parts[0]]
		eLabel := engines[parts[1]]
		switch {
		case mLabel != "" && eLabel != "":
			return mLabel + " · " + eLabel, mLabel, eLabel
		case mLabel != "":
			return mLabel, mLabel, ""
		case eLabel != "":
			return eLabel, "", eLabel
		}
	}
	return "", "", ""
}

// formatRelativeAge formats a timestamp compactly relative to now (e.g.
// "now", "12s", "4m", "3h", "2d").
func formatRelativeAge(t, now time.Time) string {
	if t.IsZero() {
		return "—"
	}
	d := now.Sub(t)
	if d < 0 {
		d = 0
	}
	switch {
	case d < 5*time.Second:
		return "now"
	case d < time.Minute:
		return fmt.Sprintf("%ds", int(d.Seconds()))
	case d < time.Hour:
		return fmt.Sprintf("%dm", int(d.Minutes()))
	case d < 24*time.Hour:
		return fmt.Sprintf("%dh", int(d.Hours()))
	default:
		return fmt.Sprintf("%dd", int(d.Hours()/24))
	}
}

// sanitizeLogLine strips terminal escape sequences and non-printable control
// runes from one log line so raw engine output cannot corrupt TUI layout.
func sanitizeLogLine(s string) string {
	s = strings.ReplaceAll(s, "\r", "")
	s = strings.ReplaceAll(s, "\t", "  ")
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); {
		if s[i] == 0x1b && i+1 < len(s) && s[i+1] == '[' {
			// Skip CSI escape sequence.
			j := i + 2
			for j < len(s) && (s[j] < 0x40 || s[j] > 0x7e) {
				j++
			}
			if j < len(s) {
				j++
			}
			i = j
			continue
		}
		b.WriteByte(s[i])
		i++
	}
	cleaned := b.String()
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return -1
		}
		return r
	}, cleaned)
}
