package router

import (
	"bufio"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

// provisionedEntry builds a routable catalog entry over the fake engine.
func provisionedEntry(t *testing.T, id string) CatalogEntry {
	t.Helper()
	return CatalogEntry{
		PublicID:     id,
		Workload:     newTestWorkload(t, id, id),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
}

// ---------------------------------------------------------------------------
// ReloadCatalog: add, remove, reject-invalid, stream-undisturbed.
// ---------------------------------------------------------------------------

func TestReloadCatalogAddsModelImmediately(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{ChatReply: "reload test reply"},
	})
	entryA := provisionedEntry(t, "reload-a")
	rt, srv := testRouter(t, Config{}, loader, entryA)

	// B is unknown before the reload (exact catalog lookup only).
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("reload-b", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("pre-reload request for B = %d, want 404: %s", resp.StatusCode, body)
	}

	// Atomic hot-reload: A stays, B is added.
	entryB := provisionedEntry(t, "reload-b")
	if err := rt.ReloadCatalog(entryA, entryB); err != nil {
		t.Fatalf("ReloadCatalog: %v", err)
	}

	// B is immediately visible on GET /v1/models...
	statuses := modelsStatuses(t, srv)
	if _, ok := statuses["reload-a"]; !ok {
		t.Errorf("A vanished from /v1/models after reload: %v", statuses)
	}
	if _, ok := statuses["reload-b"]; !ok {
		t.Errorf("B missing from /v1/models after reload: %v", statuses)
	}

	// ...and immediately routable (cold load through the fake engine).
	resp2 := postJSON(t, srv, "/v1/chat/completions", chatBody("reload-b", false))
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("post-reload request for B = %d, want 200: %s", resp2.StatusCode, body2)
	}

	if got := rt.MetricsSnapshot().CatalogReloadsTotal; got != 1 {
		t.Errorf("CatalogReloadsTotal = %d, want 1", got)
	}
}

func TestReloadCatalogRemovesModel(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{ChatReply: "removal test reply"},
	})
	entryA := provisionedEntry(t, "remove-a")
	entryB := provisionedEntry(t, "remove-b")
	rt, srv := testRouter(t, Config{}, loader, entryA, entryB)

	// Load A first so its resident slot must survive the reload.
	respA := postJSON(t, srv, "/v1/chat/completions", chatBody("remove-a", false))
	bodyA, _ := io.ReadAll(respA.Body)
	_ = respA.Body.Close()
	if respA.StatusCode != http.StatusOK {
		t.Fatalf("request A = %d, want 200: %s", respA.StatusCode, bodyA)
	}

	// Reload WITHOUT B: B is gone, A (and its resident) stay.
	if err := rt.ReloadCatalog(entryA); err != nil {
		t.Fatalf("ReloadCatalog: %v", err)
	}
	statuses := modelsStatuses(t, srv)
	if _, ok := statuses["remove-b"]; ok {
		t.Errorf("B still listed after removal: %v", statuses)
	}
	if _, ok := statuses["remove-a"]; !ok {
		t.Errorf("A vanished after reload: %v", statuses)
	}

	// New requests for B answer 404 ...
	respB := postJSON(t, srv, "/v1/chat/completions", chatBody("remove-b", false))
	bodyB, _ := io.ReadAll(respB.Body)
	_ = respB.Body.Close()
	if respB.StatusCode != http.StatusNotFound {
		t.Fatalf("post-removal request for B = %d, want 404: %s", respB.StatusCode, bodyB)
	}
	// ...while A's still-cataloged resident continues undisturbed.
	respA2 := postJSON(t, srv, "/v1/chat/completions", chatBody("remove-a", false))
	bodyA2, _ := io.ReadAll(respA2.Body)
	_ = respA2.Body.Close()
	if respA2.StatusCode != http.StatusOK {
		t.Fatalf("request A after reload = %d, want 200: %s", respA2.StatusCode, bodyA2)
	}
	if got := rt.MetricsSnapshot().CatalogReloadsTotal; got != 1 {
		t.Errorf("CatalogReloadsTotal = %d, want 1", got)
	}
}

func TestReloadCatalogInvalidLeavesCatalogUntouched(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{ChatReply: "integrity test reply"},
	})
	entryA := provisionedEntry(t, "intact-a")
	entryB := provisionedEntry(t, "intact-b")
	rt, srv := testRouter(t, Config{}, loader, entryA, entryB)

	// Duplicate public ID → clean rejection, catalog 100% untouched.
	dup := provisionedEntry(t, "intact-a")
	if err := rt.ReloadCatalog(entryA, entryB, dup); err == nil {
		t.Error("duplicate-ID reload accepted, want rejection")
	}
	// Empty public ID → rejection.
	empty := CatalogEntry{PublicID: "   ", Workload: newTestWorkload(t, "empty", "empty")}
	if err := rt.ReloadCatalog(empty); err == nil {
		t.Error("empty-ID reload accepted, want rejection")
	}
	// Missing workload → rejection.
	noWorkload := CatalogEntry{PublicID: "no-workload"}
	if err := rt.ReloadCatalog(noWorkload); err == nil {
		t.Error("no-workload reload accepted, want rejection")
	}

	// The existing catalog is completely intact after all three failures.
	if got := rt.MetricsSnapshot().CatalogReloadFailuresTotal; got != 3 {
		t.Errorf("CatalogReloadFailuresTotal = %d, want 3", got)
	}
	statuses := modelsStatuses(t, srv)
	if len(statuses) != 2 {
		t.Fatalf("catalog after failed reloads = %v, want exactly A and B", statuses)
	}
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("intact-b", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("request B after failed reloads = %d, want 200: %s", resp.StatusCode, body)
	}
	if got := rt.MetricsSnapshot().CatalogReloadsTotal; got != 0 {
		t.Errorf("CatalogReloadsTotal = %d, want 0 (failed reloads never count)", got)
	}
}

func TestCatalogReplaceUnit(t *testing.T) {
	t.Parallel()
	w1 := newTestWorkload(t, "unit-1", "unit-1")
	w2 := newTestWorkload(t, "unit-2", "unit-2")
	c, err := NewCatalog(CatalogEntry{PublicID: "first", Workload: w1})
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}

	// Invalid replacements fail cleanly and leave the catalog untouched.
	if err := c.Replace(CatalogEntry{PublicID: "second", Workload: w2},
		CatalogEntry{PublicID: "second", Workload: w2}); err == nil {
		t.Error("Replace accepted duplicates")
	}
	if _, ok := c.Get("second"); ok {
		t.Error("failed Replace partially applied")
	}
	if _, ok := c.Get("first"); !ok {
		t.Error("failed Replace destroyed the existing catalog")
	}

	// A valid replacement swaps atomically.
	if err := c.Replace(CatalogEntry{PublicID: "second", Workload: w2}); err != nil {
		t.Fatalf("Replace: %v", err)
	}
	if _, ok := c.Get("first"); ok {
		t.Error("old entry survived a valid Replace")
	}
	if _, ok := c.Get("second"); !ok {
		t.Error("new entry missing after Replace")
	}

	// An empty replacement is a valid (empty) catalog.
	if err := c.Replace(); err != nil {
		t.Fatalf("Replace() empty: %v", err)
	}
	if len(c.List()) != 0 {
		t.Error("catalog not empty after Replace()")
	}
}

// TestReloadCatalogDoesNotInterruptInFlightStream verifies the core
// hot-reload guarantee under -race: an SSE stream running WHILE the catalog
// is atomically replaced completes fully — no truncation, no error, and the
// resident slot keeps serving afterwards.
func TestReloadCatalogDoesNotInterruptInFlightStream(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		Server: fake.ServerConfig{
			ChatReply:    "alpha beta gamma delta epsilon zeta eta theta",
			StreamChunks: 8,
			ChunkDelay:   60 * time.Millisecond,
		},
	})
	entryA := provisionedEntry(t, "stream-reload")
	rt, srv := testRouter(t, Config{}, loader, entryA)

	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
		strings.NewReader(chatBody("stream-reload", true)))
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("POST stream = %d, want 200: %s", resp.StatusCode, body)
	}

	// Read the first chunk, then hot-reload the catalog MID-STREAM.
	scanner := bufio.NewScanner(resp.Body)
	gotFirst := false
	for scanner.Scan() {
		if strings.HasPrefix(scanner.Text(), "data: {") {
			gotFirst = true
			break
		}
	}
	if !gotFirst {
		t.Fatal("no SSE chunk received before the reload")
	}
	entryB := provisionedEntry(t, "stream-reload-new")
	if err := rt.ReloadCatalog(entryA, entryB); err != nil {
		t.Fatalf("ReloadCatalog mid-stream: %v", err)
	}

	// The stream continues to completion, uninterrupted: the first loop
	// consumed chunk 1, so exactly the remaining 7 chunks plus the
	// terminator must follow.
	chunks := 1 // the chunk read before the reload
	sawDone := false
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		if strings.Contains(line, "[DONE]") {
			sawDone = true
			continue
		}
		chunks++
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("read stream across reload: %v", err)
	}
	if chunks != 8 {
		t.Errorf("received %d SSE chunks across the reload, want 8 (no truncation)", chunks)
	}
	if !sawDone {
		t.Error("stream did not terminate with data: [DONE] after the reload")
	}

	// The resident slot survived the reload and keeps serving.
	if got := modelsStatuses(t, srv)["stream-reload"]; got != StatusReady {
		t.Errorf("status(stream-reload) after reload = %q, want ready", got)
	}
	resp2 := postJSON(t, srv, "/v1/chat/completions", chatBody("stream-reload", false))
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Errorf("post-reload request on the surviving resident = %d, want 200: %s", resp2.StatusCode, body2)
	}
}
