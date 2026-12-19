package tui

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/store"
)

// TestListLogEntriesDetectsOpenWritersAndSortsLiveFirst verifies that logs
// held open for writing by an OS process are marked Active (with WriterPID)
// and sorted ahead of closed logs, while read-only readers (like tail/less)
// are NOT misclassified as active writers.
func TestListLogEntriesDetectsOpenWritersAndSortsLiveFirst(t *testing.T) {
	svc, _ := newTestRuntime(t)
	logsDir := svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}

	// 1. Closed newer log.
	closedNew := filepath.Join(logsDir, "closed-new.log")
	if err := os.WriteFile(closedNew, []byte("newer closed log\n"), 0o600); err != nil {
		t.Fatalf("write closed-new: %v", err)
	}
	// 2. Closed older log.
	closedOld := filepath.Join(logsDir, "closed-old.log")
	if err := os.WriteFile(closedOld, []byte("older closed log\n"), 0o600); err != nil {
		t.Fatalf("write closed-old: %v", err)
	}
	oldTime := time.Now().Add(-2 * time.Hour)
	_ = os.Chtimes(closedOld, oldTime, oldTime)

	// 3. Read-only open log (must NOT be flagged Active).
	readOnlyPath := filepath.Join(logsDir, "reader-only.log")
	if err := os.WriteFile(readOnlyPath, []byte("read only\n"), 0o600); err != nil {
		t.Fatalf("write reader-only: %v", err)
	}
	roFile, err := os.Open(readOnlyPath)
	if err != nil {
		t.Fatalf("open read-only: %v", err)
	}
	defer func() { _ = roFile.Close() }()

	// 4. Open-for-writing log (backdated ModTime to prove Active beats ModTime).
	livePath := filepath.Join(logsDir, "tui-serve-999999.log")
	wrFile, err := os.OpenFile(livePath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		t.Fatalf("open live writer: %v", err)
	}
	if _, err := wrFile.WriteString("live server started\n"); err != nil {
		_ = wrFile.Close()
		t.Fatalf("write live: %v", err)
	}
	midTime := time.Now().Add(-30 * time.Minute)
	_ = os.Chtimes(livePath, midTime, midTime)

	entries, err := svc.ListLogEntries(context.Background(), nil)
	if err != nil {
		t.Fatalf("ListLogEntries: %v", err)
	}
	if len(entries) != 4 {
		t.Fatalf("len(entries) = %d, want 4", len(entries))
	}

	byID := map[string]LogEntry{}
	for _, e := range entries {
		byID[e.ID] = e
	}
	if runtime.GOOS == "linux" {
		if entries[0].ID != "tui-serve-999999" || !entries[0].Active {
			t.Fatalf("entries[0] = %+v, want active tui-serve-999999 sorted first", entries[0])
		}
		if entries[0].WriterPID != os.Getpid() {
			t.Errorf("WriterPID = %d, want %d", entries[0].WriterPID, os.Getpid())
		}
		if entries[0].Source != "router server" {
			t.Errorf("Source = %q, want %q", entries[0].Source, "router server")
		}
		if byID["reader-only"].Active {
			t.Error("read-only open file was misclassified as Active writer")
		}
	}
	if byID["closed-new"].Active || byID["closed-old"].Active {
		t.Error("closed log marked Active")
	}

	// Closing the writer immediately flips Active -> false on next scan.
	_ = wrFile.Close()
	after, err := svc.ListLogEntries(context.Background(), nil)
	if err != nil {
		t.Fatalf("ListLogEntries after close: %v", err)
	}
	for _, e := range after {
		if e.ID == "tui-serve-999999" && e.Active {
			t.Error("closed writer still marked Active")
		}
	}
	// With all closed, newest ModTime sorts before oldest ModTime.
	idxNew, idxOld := -1, -1
	for i, e := range after {
		switch e.ID {
		case "closed-new":
			idxNew = i
		case "closed-old":
			idxOld = i
		}
	}
	if idxNew < 0 || idxOld < 0 || idxNew >= idxOld {
		t.Errorf("expected closed-new (%d) before closed-old (%d)", idxNew, idxOld)
	}
}

// TestListLogEntriesResolvesDigestAndInstanceLabels verifies that
// `<model12>-<engine12>-N` logs resolve human-readable model aliases and
// engine names from local inventories, and active InstanceInfo rows mark
// their logs Active even across non-procfs runtimes.
func TestListLogEntriesResolvesDigestAndInstanceLabels(t *testing.T) {
	svc, _ := newTestRuntime(t)
	logsDir := svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}

	ctx := context.Background()
	engineDigest := "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff"
	members := []store.FileMember{{
		Role:         "weights",
		RelativePath: "qwen4.gguf",
		Size:         1024,
		SHA256:       "aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899",
	}}
	modelDigest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("ComputeSetDigest: %v", err)
	}
	if err := svc.stores.ModelInventory().Update(ctx, func(doc *store.ModelInventoryDoc) error {
		if doc.Sets == nil {
			doc.Sets = map[string]store.ModelSet{}
		}
		doc.Sets[modelDigest] = store.ModelSet{
			SetDigest: modelDigest,
			Source:    "local:qwen4",
			Org:       "local",
			Repo:      "qwen4-35b",
			Format:    "gguf",
			Origin:    store.OriginImportCopy,
			Members:   members,
			Aliases:   []string{"qwen4-35b"},
		}
		return nil
	}); err != nil {
		t.Fatalf("seed modelInventory: %v", err)
	}
	if err := svc.stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		if doc.Installs == nil {
			doc.Installs = map[string]store.EngineInstall{}
		}
		doc.Installs[engineDigest] = store.EngineInstall{
			Name:             "llamAmpere",
			Variant:          "prebuilt-cuda12-sm86",
			Version:          "v0.9.1.2-r1",
			UpstreamVersion:  "v0.9.1.2",
			Adapter:          "llama-server",
			AdapterVersion:   1,
			Executable:       "llama-server",
			ExecutableSHA256: engineDigest,
			InstallDir:       "/tmp/engine",
			Origin:           store.OriginPrebuiltUpstream,
			Linkage:          "prebuilt-upstream",
			Backend:          "cuda",
			Digest:           engineDigest,
		}
		return nil
	}); err != nil {
		t.Fatalf("seed engineInventory: %v", err)
	}

	logID := ShortDigest(modelDigest) + "-" + ShortDigest(engineDigest) + "-4"
	if err := os.WriteFile(filepath.Join(logsDir, logID+".log"), []byte("engine ready\n"), 0o600); err != nil {
		t.Fatalf("write engine log: %v", err)
	}

	instances := []InstanceInfo{{
		InstanceID: logID,
		LogID:      logID,
		Source:     "external",
		PID:        54321,
		State:      "ready",
	}}
	entries, err := svc.ListLogEntries(context.Background(), instances)
	if err != nil {
		t.Fatalf("ListLogEntries: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("len(entries) = %d, want 1", len(entries))
	}
	e := entries[0]
	if !e.Active || e.WriterPID != 54321 {
		t.Errorf("active/pid = %v/%d, want true/54321", e.Active, e.WriterPID)
	}
	if e.Source != "qwen4-35b · llamAmpere" {
		t.Errorf("Source = %q, want %q", e.Source, "qwen4-35b · llamAmpere")
	}
}

// TestReadLogSeeksTailOnLargeFile verifies ReadLog seeks directly to the
// tail of large log files and aligns cleanly to a newline boundary.
func TestReadLogSeeksTailOnLargeFile(t *testing.T) {
	svc, _ := newTestRuntime(t)
	logsDir := svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}

	var sb strings.Builder
	for i := range 3000 {
		fmt.Fprintf(&sb, "line-%04d: payload-abcdefghijklmnopqrstuvwxyz-0123456789\n", i)
	}
	if err := os.WriteFile(filepath.Join(logsDir, "big-engine.log"), []byte(sb.String()), 0o600); err != nil {
		t.Fatalf("write big log: %v", err)
	}

	tail, err := svc.ReadLog("big-engine", 2048)
	if err != nil {
		t.Fatalf("ReadLog: %v", err)
	}
	if len(tail) > 2048 {
		t.Errorf("tail len = %d, want <= 2048", len(tail))
	}
	if !strings.Contains(tail, "line-2999:") {
		t.Error("tail missing final line-2999")
	}
	if strings.Contains(tail, "line-0001:") {
		t.Error("tail unexpectedly includes head line-0001")
	}
	// First line should start cleanly at "line-" (not mid-line).
	firstLine := strings.SplitN(tail, "\n", 2)[0]
	if !strings.HasPrefix(firstLine, "line-") {
		t.Errorf("tail started mid-line: %q", firstLine)
	}
}

// TestReadLogBlocksSymlinkEscape verifies ReadLog rejects symlinks inside
// LogsDir that escape outside LogsDir (AGENTGUIDE.md §4 / SafeJoin).
func TestReadLogBlocksSymlinkEscape(t *testing.T) {
	svc, _ := newTestRuntime(t)
	logsDir := svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}
	outside := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(outside, []byte("top-secret\n"), 0o600); err != nil {
		t.Fatalf("write outside: %v", err)
	}
	linkPath := filepath.Join(logsDir, "escape.log")
	if err := os.Symlink(outside, linkPath); err != nil {
		t.Skipf("symlink unavailable: %v", err)
	}
	if _, err := svc.ReadLog("escape", 4096); err == nil {
		t.Fatal("ReadLog read through escaping symlink; want path-escape error")
	}
}

// TestLogsTabLiveFilterPreviewAndActivityToggle verifies the upgraded TabLogs
// UI: LIVE highlighting, inline right-pane tail preview, live-only filter
// (`a`), preview <-> activity toggle (`v`), PID/source search filter (`/`),
// and full-screen viewer modal (`Enter` + `Esc` clearing openedID).
func TestLogsTabLiveFilterPreviewAndActivityToggle(t *testing.T) {
	m := newTestModel(t, TabLogs)
	logsDir := m.svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}
	_ = os.WriteFile(filepath.Join(logsDir, "tui-serve-live.log"), []byte("serving http://127.0.0.1:8080\nrequest ok\n"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "old-crash.log"), []byte("cuda error: out of memory\n"), 0o600)

	entries := []LogEntry{
		{ID: "tui-serve-live", Active: true, WriterPID: 7777, WriterProc: "llmmgr", Source: "router server", Size: 40, ModTime: time.Now()},
		{ID: "old-crash", Active: false, Source: "qwen4 · llamAmpere", Size: 26, ModTime: time.Now().Add(-time.Hour)},
	}
	// Deliver entries and run the returned preview load command.
	_, cmd := m.Update(logEntriesMsg{entries: entries})
	if cmd == nil {
		t.Fatal("applyLogEntries did not schedule inline preview load")
	}
	_, _ = m.Update(cmd())

	view := ansiSGR.ReplaceAllString(m.View(), "")
	if !strings.Contains(view, "● LIVE") {
		t.Errorf("Logs view missing ● LIVE badge:\n%s", view)
	}
	if !strings.Contains(view, "● WRITING") || !strings.Contains(view, "pid 7777") {
		t.Errorf("Logs inline preview missing WRITING/PID banner:\n%s", view)
	}
	if !strings.Contains(view, "request ok") {
		t.Errorf("Logs inline preview missing tailed log content:\n%s", view)
	}

	// Press 'a' -> live-only filter hides idle log.
	_, _ = m.Update(keyMsgFromString("a"))
	if !m.logs.liveOnly {
		t.Fatal("pressing 'a' did not enable liveOnly")
	}
	if got := len(m.filteredLogEntries()); got != 1 {
		t.Fatalf("liveOnly filtered len = %d, want 1", got)
	}
	// Press 'a' again -> back to all logs.
	_, _ = m.Update(keyMsgFromString("a"))
	if got := len(m.filteredLogEntries()); got != 2 {
		t.Fatalf("all filtered len = %d, want 2", got)
	}

	// Move cursor down -> preview updates to old-crash.
	_, cmd = m.Update(keyMsgFromString("j"))
	if m.logs.cursor != 1 {
		t.Fatalf("cursor = %d, want 1", m.logs.cursor)
	}
	if cmd != nil {
		_, _ = m.Update(cmd())
	}
	view2 := ansiSGR.ReplaceAllString(m.View(), "")
	if !strings.Contains(view2, "cuda error: out of memory") {
		t.Errorf("cursor move did not update inline preview:\n%s", view2)
	}

	// Filter by PID matches live log only.
	m.logs.filter = "7777"
	if got := m.filteredLogEntries(); len(got) != 1 || got[0].ID != "tui-serve-live" {
		t.Errorf("filter by PID = %+v, want [tui-serve-live]", got)
	}
	m.logs.filter = ""

	// Toggle 'v' -> Activity Feed pane.
	m.addActivity("server started")
	_, _ = m.Update(keyMsgFromString("v"))
	if !m.logs.showActivity {
		t.Fatal("pressing 'v' did not toggle to Activity Feed")
	}
	if !strings.Contains(ansiSGR.ReplaceAllString(m.View(), ""), "Activity Feed") {
		t.Error("Activity Feed pane not rendered after 'v'")
	}
	_, _ = m.Update(keyMsgFromString("v"))

	// Press Enter -> opens full-screen viewer modal; Esc clears openedID.
	m.logs.cursor = 0
	_, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	vm, ok := m.modal.(*viewerModal)
	if !ok {
		t.Fatalf("Enter opened %T, want *viewerModal", m.modal)
	}
	if !strings.Contains(vm.title, "● LIVE Log") || !strings.Contains(vm.title, "pid 7777") {
		t.Errorf("viewer modal title = %q, want LIVE + pid 7777", vm.title)
	}
	_, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.modal != nil || m.logs.openedID != "" {
		t.Errorf("after Esc: modal=%v openedID=%q, want nil/empty", m.modal, m.logs.openedID)
	}
}
