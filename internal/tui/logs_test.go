package tui

import (
	"context"
	"errors"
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
	if e.Source != "qwen4-35b · llamAmpere/prebuilt-cuda12-sm86" {
		t.Errorf("Source = %q, want %q", e.Source, "qwen4-35b · llamAmpere/prebuilt-cuda12-sm86")
	}
	if e.ModelName != "qwen4-35b" {
		t.Errorf("ModelName = %q, want %q", e.ModelName, "qwen4-35b")
	}
	if e.EngineName != "llamAmpere/prebuilt-cuda12-sm86" {
		t.Errorf("EngineName = %q, want %q", e.EngineName, "llamAmpere/prebuilt-cuda12-sm86")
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

// drainTUICmds executes returned Bubble Tea commands (including BatchMsg)
// synchronously until no follow-up command remains (bounded to prevent loops).
func drainTUICmds(t *testing.T, m *Model, cmd tea.Cmd) {
	t.Helper()
	queue := []tea.Cmd{}
	if cmd != nil {
		queue = append(queue, cmd)
	}
	for steps := 0; len(queue) > 0 && steps < 32; steps++ {
		c := queue[0]
		queue = queue[1:]
		if c == nil {
			continue
		}
		msg := c()
		if msg == nil {
			continue
		}
		if batch, ok := msg.(tea.BatchMsg); ok {
			queue = append(queue, batch...)
			continue
		}
		_, next := m.Update(msg)
		if next != nil {
			queue = append(queue, next)
		}
	}
}

// TestDeleteLogFileSafetyAndActiveProtection verifies DeleteLogFile:
//   - deletes inactive logs by stem or <stem>.log,
//   - rejects path traversal and escaping/internal/dangling symlinks,
//   - refuses active logs held by live verified leases, detached sessions,
//     runtime instances, or open write FDs unless force=true,
//   - reconciles stale leases so dead-PID logs can be deleted.
func TestDeleteLogFileSafetyAndActiveProtection(t *testing.T) {
	svc, _ := newTestRuntime(t)
	ctx := context.Background()
	logsDir := svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}

	// 1. Delete inactive logs by stem and by <stem>.log.
	p1 := filepath.Join(logsDir, "idle-one.log")
	p2 := filepath.Join(logsDir, "idle-two.log")
	_ = os.WriteFile(p1, []byte("hello world\n"), 0o600)
	_ = os.WriteFile(p2, []byte("second log\n"), 0o600)

	res1, err := svc.DeleteLog(ctx, nil, "idle-one", false)
	if err != nil {
		t.Fatalf("DeleteLog(idle-one): %v", err)
	}
	if res1.ID != "idle-one" || res1.BytesFreed != 12 {
		t.Errorf("res1 = %+v, want ID=idle-one BytesFreed=12", res1)
	}
	if _, err := os.Stat(p1); !os.IsNotExist(err) {
		t.Errorf("idle-one.log still exists after delete")
	}

	res2, err := svc.DeleteLog(ctx, nil, "idle-two.log", false)
	if err != nil {
		t.Fatalf("DeleteLog(idle-two.log): %v", err)
	}
	if res2.ID != "idle-two" || res2.BytesFreed != 11 {
		t.Errorf("res2 = %+v, want ID=idle-two BytesFreed=11", res2)
	}

	// 2. Reject path traversal inputs.
	for _, bad := range []string{"", ".", "..", "../escape", "sub/file", `a\b`, "bad\x00id"} {
		if _, err := svc.DeleteLog(ctx, nil, bad, true); err == nil {
			t.Errorf("DeleteLog(%q) succeeded, want validation error", bad)
		}
	}

	// 3. Reject escaping, internal, and dangling symlinks (never delete target).
	outside := filepath.Join(t.TempDir(), "secret.txt")
	_ = os.WriteFile(outside, []byte("secret\n"), 0o600)
	if err := os.Symlink(outside, filepath.Join(logsDir, "escape.log")); err == nil {
		if _, err := svc.DeleteLog(ctx, nil, "escape", true); err == nil {
			t.Fatal("DeleteLog allowed escaping symlink")
		}
		if _, err := os.Stat(outside); err != nil {
			t.Fatalf("outside target was damaged: %v", err)
		}
	}
	realTarget := filepath.Join(logsDir, "real-target.log")
	_ = os.WriteFile(realTarget, []byte("keep me\n"), 0o600)
	if err := os.Symlink(realTarget, filepath.Join(logsDir, "internal-link.log")); err == nil {
		if _, err := svc.DeleteLog(ctx, nil, "internal-link", true); err == nil {
			t.Fatal("DeleteLog allowed internal symlink")
		}
		if _, err := os.Stat(realTarget); err != nil {
			t.Fatalf("internal symlink target was damaged: %v", err)
		}
	}
	if err := os.Symlink(filepath.Join(logsDir, "does-not-exist.log"), filepath.Join(logsDir, "dangling.log")); err == nil {
		if _, err := svc.DeleteLog(ctx, nil, "dangling", true); err == nil {
			t.Fatal("DeleteLog allowed dangling symlink")
		}
	}

	// 4. Active live verified engine lease refuses delete unless forced.
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("ReadProcStartTime: %v", err)
	}
	leasedPath := filepath.Join(logsDir, "leased-1.log")
	_ = os.WriteFile(leasedPath, []byte("running engine\n"), 0o600)
	stalePath := filepath.Join(logsDir, "stale-1.log")
	_ = os.WriteFile(stalePath, []byte("dead engine\n"), 0o600)
	if err := svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases,
			store.ProcessLease{
				LeaseID:        "leased-1",
				WorkloadID:     "leased",
				ModelSetDigest: strings.Repeat("a", 64),
				EngineDigest:   strings.Repeat("b", 64),
				PID:            os.Getpid(),
				ProcStartTime:  start,
				Endpoint:       "127.0.0.1:18080",
				State:          "ready",
				CreatedAt:      time.Now().UTC().Format(time.RFC3339),
			},
			store.ProcessLease{
				LeaseID:        "stale-1",
				WorkloadID:     "stale",
				ModelSetDigest: strings.Repeat("a", 64),
				EngineDigest:   strings.Repeat("b", 64),
				PID:            os.Getpid(),
				ProcStartTime:  start + 99999, // mismatched start time = recycled/stale
				Endpoint:       "127.0.0.1:18081",
				State:          "ready",
				CreatedAt:      time.Now().UTC().Format(time.RFC3339),
			},
		)
		return nil
	}); err != nil {
		t.Fatalf("seed leases: %v", err)
	}

	if _, err := svc.DeleteLog(ctx, nil, "leased-1", false); !errors.Is(err, ErrLogActive) {
		t.Fatalf("DeleteLog(leased-1, force=false) err = %v, want ErrLogActive", err)
	}
	if _, err := os.Stat(leasedPath); err != nil {
		t.Fatalf("leased-1.log was removed despite refusal: %v", err)
	}
	// Stale lease is reconciled and its log can be deleted.
	if _, err := svc.DeleteLog(ctx, nil, "stale-1", false); err != nil {
		t.Fatalf("DeleteLog(stale-1, force=false) failed: %v", err)
	}
	// Force deletes active leased log.
	resForce, err := svc.DeleteLog(ctx, nil, "leased-1", true)
	if err != nil {
		t.Fatalf("DeleteLog(leased-1, force=true): %v", err)
	}
	if !resForce.Forced {
		t.Errorf("resForce.Forced = false, want true")
	}

	// 5. Active detached session refuses delete unless forced.
	sessPath := filepath.Join(logsDir, "tui-serve-live.log")
	_ = os.WriteFile(sessPath, []byte("serving\n"), 0o600)
	if err := UpsertSession(svc.Paths(), DetachedSession{
		ID:            "serve-1",
		Kind:          SessionKindServe,
		PID:           os.Getpid(),
		ProcStartTime: start,
		Address:       "127.0.0.1:8080",
		LogID:         "tui-serve-live",
		StartedAt:     time.Now().UTC().Format(time.RFC3339),
	}); err != nil {
		t.Fatalf("UpsertSession: %v", err)
	}
	if _, err := svc.DeleteLog(ctx, nil, "tui-serve-live", false); !errors.Is(err, ErrLogActive) {
		t.Fatalf("DeleteLog(tui-serve-live) err = %v, want ErrLogActive", err)
	}

	// 6. Active InstanceInfo refuses delete unless forced.
	instPath := filepath.Join(logsDir, "inst-active.log")
	_ = os.WriteFile(instPath, []byte("active instance\n"), 0o600)
	instances := []InstanceInfo{{InstanceID: "inst-active", LogID: "inst-active", PID: 4242, Source: "tui-run"}}
	if _, err := svc.DeleteLog(ctx, instances, "inst-active", false); !errors.Is(err, ErrLogActive) {
		t.Fatalf("DeleteLog(inst-active) err = %v, want ErrLogActive", err)
	}

	// 7. On Linux: open write FD refuses delete, read-only FD allows delete.
	if runtime.GOOS == "linux" {
		wrPath := filepath.Join(logsDir, "open-writer.log")
		wrF, err := os.OpenFile(wrPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			t.Fatalf("open writer: %v", err)
		}
		defer func() { _ = wrF.Close() }()
		if _, err := svc.DeleteLog(ctx, nil, "open-writer", false); !errors.Is(err, ErrLogActive) {
			t.Fatalf("DeleteLog(open-writer) err = %v, want ErrLogActive", err)
		}

		roPath := filepath.Join(logsDir, "open-reader.log")
		_ = os.WriteFile(roPath, []byte("reader\n"), 0o600)
		roF, err := os.Open(roPath)
		if err != nil {
			t.Fatalf("open reader: %v", err)
		}
		defer func() { _ = roF.Close() }()
		if _, err := svc.DeleteLog(ctx, nil, "open-reader", false); err != nil {
			t.Fatalf("DeleteLog(open-reader) err = %v, want nil", err)
		}
	}
}

// TestPruneLogFilesPreservesActiveAndDryRun verifies PruneLogFiles skips
// active logs and symlinks, supports side-effect-free dry-run, and reports
// exact counts and freed bytes.
func TestPruneLogFilesPreservesActiveAndDryRun(t *testing.T) {
	svc, _ := newTestRuntime(t)
	ctx := context.Background()
	logsDir := svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}

	// Inactive regular logs.
	_ = os.WriteFile(filepath.Join(logsDir, "old-a.log"), []byte("12345"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "old-b.log"), []byte("1234567890"), 0o600)
	// Active leased log.
	start, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatalf("ReadProcStartTime: %v", err)
	}
	_ = os.WriteFile(filepath.Join(logsDir, "active-lease.log"), []byte("live"), 0o600)
	if err := svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, store.ProcessLease{
			LeaseID:        "active-lease",
			WorkloadID:     "active",
			ModelSetDigest: strings.Repeat("a", 64),
			EngineDigest:   strings.Repeat("b", 64),
			PID:            os.Getpid(),
			ProcStartTime:  start,
			Endpoint:       "127.0.0.1:18082",
			State:          "ready",
			CreatedAt:      time.Now().UTC().Format(time.RFC3339),
		})
		return nil
	}); err != nil {
		t.Fatalf("seed lease: %v", err)
	}
	// Escaping symlink (must be ignored, target untouched).
	outside := filepath.Join(t.TempDir(), "keep.txt")
	_ = os.WriteFile(outside, []byte("preserve\n"), 0o600)
	_ = os.Symlink(outside, filepath.Join(logsDir, "escape.log"))

	// Dry-run removes nothing.
	dry, err := svc.PruneLogs(ctx, nil, true)
	if err != nil {
		t.Fatalf("PruneLogs(dryRun=true): %v", err)
	}
	if !dry.DryRun || len(dry.Removed) != 2 || dry.BytesFreed != 15 {
		t.Fatalf("dry = %+v, want 2 removed, 15 bytes", dry)
	}
	if len(dry.KeptActive) != 1 || dry.KeptActive[0] != "active-lease" {
		t.Errorf("dry.KeptActive = %v, want [active-lease]", dry.KeptActive)
	}
	if _, err := os.Stat(filepath.Join(logsDir, "old-a.log")); err != nil {
		t.Fatalf("dry-run deleted old-a.log: %v", err)
	}

	// Real prune deletes inactive logs and preserves active + outside target.
	res, err := svc.PruneLogs(ctx, nil, false)
	if err != nil {
		t.Fatalf("PruneLogs(dryRun=false): %v", err)
	}
	if len(res.Removed) != 2 || res.BytesFreed != 15 {
		t.Fatalf("res = %+v, want 2 removed, 15 bytes", res)
	}
	if _, err := os.Stat(filepath.Join(logsDir, "old-a.log")); !os.IsNotExist(err) {
		t.Errorf("old-a.log should be deleted")
	}
	if _, err := os.Stat(filepath.Join(logsDir, "old-b.log")); !os.IsNotExist(err) {
		t.Errorf("old-b.log should be deleted")
	}
	if _, err := os.Stat(filepath.Join(logsDir, "active-lease.log")); err != nil {
		t.Errorf("active-lease.log must be preserved: %v", err)
	}
	if _, err := os.Stat(outside); err != nil {
		t.Errorf("outside symlink target must be preserved: %v", err)
	}
}

// TestLogsTabDeleteAndPruneModalsAndButtons verifies TUI TabLogs parity:
//   - [d Delete] button / d / delete / backspace refuses active logs with an
//     error status and confirms+deletes inactive logs,
//   - [P Prune] button / P opens confirm modal with count & bytes, prunes
//     inactive logs while keeping active logs, and shows a friendly status
//     when 0 inactive logs remain,
//   - helpText() documents both shortcuts.
func TestLogsTabDeleteAndPruneModalsAndButtons(t *testing.T) {
	m := newTestModel(t, TabLogs)
	m.width = 140
	m.height = 36
	logsDir := m.svc.Paths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}
	_ = os.WriteFile(filepath.Join(logsDir, "live-1.log"), []byte("live data\n"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "idle-1.log"), []byte("idle one\n"), 0o600)
	_ = os.WriteFile(filepath.Join(logsDir, "idle-2.log"), []byte("idle two!!\n"), 0o600)

	m.instances = []InstanceInfo{{InstanceID: "live-1", LogID: "live-1", PID: 9001, Source: "tui-run"}}
	entries := []LogEntry{
		{ID: "live-1", Active: true, WriterPID: 9001, WriterProc: "llmmgr run", Source: "model run", Size: 10, ModTime: time.Now()},
		{ID: "idle-1", Active: false, Source: "instance", Size: 9, ModTime: time.Now().Add(-time.Minute)},
		{ID: "idle-2", Active: false, Source: "instance", Size: 11, ModTime: time.Now().Add(-2 * time.Minute)},
	}
	_, cmd := m.Update(logEntriesMsg{entries: entries})
	drainTUICmds(t, m, cmd)

	// Verify [d Delete] and [P Prune] buttons are laid out on row 2.
	spans := layoutButtonBar(tabButtons(m), m.width, 0)
	var delBtn, pruneBtn *buttonSpan
	for i := range spans {
		switch spans[i].Key {
		case "d":
			delBtn = &spans[i]
		case "P":
			pruneBtn = &spans[i]
		}
	}
	if delBtn == nil || pruneBtn == nil {
		t.Fatalf("TabLogs button bar missing [d Delete] or [P Prune]: %+v", spans)
	}

	// 1. Clicking [d Delete] on active log refuses with clear error status.
	m.logs.cursor = 0
	_, cmd = m.Update(tea.MouseMsg{X: delBtn.startX + 1, Y: 2, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
	drainTUICmds(t, m, cmd)
	if m.modal != nil {
		t.Fatalf("clicking Delete on active log opened modal %T, want nil", m.modal)
	}
	if !m.statusIsErr || !strings.Contains(m.statusMsg, "cannot delete active log") {
		t.Errorf("status = (%v, %q), want error refusing active log", m.statusIsErr, m.statusMsg)
	}
	if _, err := os.Stat(filepath.Join(logsDir, "live-1.log")); err != nil {
		t.Fatalf("active log live-1.log was deleted")
	}

	// 2. Selecting idle-1 and pressing backspace opens confirm modal; confirming deletes it.
	m.logs.cursor = 1
	_, _ = m.Update(tea.KeyMsg{Type: tea.KeyBackspace})
	cm, ok := m.modal.(*confirmModal)
	if !ok {
		t.Fatalf("backspace on inactive log opened %T, want *confirmModal", m.modal)
	}
	if !strings.Contains(cm.body, "idle-1") {
		t.Errorf("confirm body = %q, want idle-1", cm.body)
	}
	_, cmd = m.Update(keyMsgFromString("y"))
	drainTUICmds(t, m, cmd)
	if _, err := os.Stat(filepath.Join(logsDir, "idle-1.log")); !os.IsNotExist(err) {
		t.Fatalf("idle-1.log still exists after confirmed delete")
	}
	if m.statusIsErr || !strings.Contains(m.statusMsg, "deleted log idle-1") {
		t.Errorf("status after delete = (%v, %q)", m.statusIsErr, m.statusMsg)
	}

	// 3. Clicking [P Prune] opens confirm modal showing remaining inactive count & bytes; confirming prunes idle-2 and keeps live-1.
	_, _ = m.Update(tea.MouseMsg{X: pruneBtn.startX + 1, Y: 2, Button: tea.MouseButtonLeft, Action: tea.MouseActionPress})
	pcm, ok := m.modal.(*confirmModal)
	if !ok {
		t.Fatalf("clicking [P Prune] opened %T, want *confirmModal", m.modal)
	}
	if !strings.Contains(pcm.body, "1 inactive log(s)") || !strings.Contains(pcm.body, "11 B") {
		t.Errorf("prune confirm body = %q, want count and bytes", pcm.body)
	}
	_, cmd = m.Update(keyMsgFromString("y"))
	drainTUICmds(t, m, cmd)
	if _, err := os.Stat(filepath.Join(logsDir, "idle-2.log")); !os.IsNotExist(err) {
		t.Fatalf("idle-2.log still exists after confirmed prune")
	}
	if _, err := os.Stat(filepath.Join(logsDir, "live-1.log")); err != nil {
		t.Fatalf("live-1.log must be preserved after prune: %v", err)
	}

	// 4. Pressing P when 0 inactive logs remain shows friendly status without modal.
	_, _ = m.Update(keyMsgFromString("P"))
	if m.modal != nil {
		t.Fatalf("pressing P with 0 inactive logs opened modal %T, want nil", m.modal)
	}
	if m.statusIsErr || !strings.Contains(m.statusMsg, "no inactive logs to prune") {
		t.Errorf("status with 0 inactive = (%v, %q)", m.statusIsErr, m.statusMsg)
	}

	// 5. Help text documents d and P under Logs.
	help := helpText()
	if !strings.Contains(help, "delete the selected inactive log") || !strings.Contains(help, "prune all inactive logs") {
		t.Errorf("helpText missing Logs delete/prune entries")
	}
}
