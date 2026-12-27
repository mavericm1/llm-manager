package download

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// testPayload returns a deterministic payload (300 KiB: large enough to be
// meaningful, small enough for fast tests).
func testPayload(t *testing.T) []byte {
	t.Helper()
	b := make([]byte, 300*1024)
	for i := range b {
		b[i] = byte(i * 31 % 251)
	}
	return b
}

func hexSHA256(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func newTestClient() *Client {
	return &Client{
		AllowInsecureLoopback: true,
		BaseBackoff:           time.Millisecond,
		MaxBackoff:            2 * time.Millisecond,
	}
}

// serveContentWithRange serves content with full Range support and records
// the Range headers it receives.
func serveContentWithRange(t *testing.T, w http.ResponseWriter, r *http.Request, content []byte, log *headerRecorder) {
	t.Helper()
	if log != nil {
		log.addRange(r.Header.Get("Range"))
	}
	rangeHeader := r.Header.Get("Range")
	if rangeHeader == "" {
		w.Header().Set("Content-Length", strconv.Itoa(len(content)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(content)
		return
	}
	if !strings.HasPrefix(rangeHeader, "bytes=") {
		w.Header().Set("Content-Range", fmt.Sprintf("bytes */%d", len(content)))
		w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
		return
	}
	startStr := strings.TrimSuffix(strings.TrimPrefix(rangeHeader, "bytes="), "-")
	start, err := strconv.ParseInt(startStr, 10, 64)
	if err != nil || start < 0 || start > int64(len(content)) {
		w.Header().Set("Content-Range", fmt.Sprintf("bytes */%d", len(content)))
		w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
		return
	}
	w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(content)-1, len(content)))
	w.Header().Set("Content-Length", strconv.Itoa(len(content)-int(start)))
	w.WriteHeader(http.StatusPartialContent)
	_, _ = w.Write(content[start:])
}

// eventCollector gathers progress events thread-safely.
type eventCollector struct {
	mu     sync.Mutex
	events []ProgressEvent
}

func (c *eventCollector) add(ev ProgressEvent) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.events = append(c.events, ev)
}

func (c *eventCollector) all() []ProgressEvent {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]ProgressEvent(nil), c.events...)
}

func (c *eventCollector) hasPhase(p Phase) bool {
	for _, ev := range c.all() {
		if ev.Phase == p {
			return true
		}
	}
	return false
}

func TestDownloadFreshSuccessAndAtomicPromotion(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	log := &headerRecorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, content, log)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	bkDir := filepath.Join(dir, "bookkeeping")
	events := &eventCollector{}

	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		// A signed query must never surface in SourceURL or progress events.
		URLs:           []string{srv.URL + "/model.gguf?token=SECRET"},
		DestPath:       dest,
		BookkeepingDir: bkDir,
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
		OnProgress:     events.add,
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}

	if res.DestPath != dest {
		t.Errorf("Result.DestPath = %q, want %q", res.DestPath, dest)
	}
	if res.SHA256 != hexSHA256(content) {
		t.Errorf("Result.SHA256 = %q, want %q", res.SHA256, hexSHA256(content))
	}
	if res.Size != int64(len(content)) {
		t.Errorf("Result.Size = %d, want %d", res.Size, len(content))
	}
	if res.ResumedFrom != 0 {
		t.Errorf("Result.ResumedFrom = %d, want 0 for a fresh download", res.ResumedFrom)
	}
	if res.Attempts != 1 {
		t.Errorf("Result.Attempts = %d, want 1", res.Attempts)
	}
	if want := srv.URL + "/model.gguf"; res.SourceURL != want {
		t.Errorf("Result.SourceURL = %q, want the redacted %q", res.SourceURL, want)
	}

	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(content) {
		t.Error("destination content does not match the source")
	}

	// Atomic promotion: zero .partial leftover.
	if _, err := os.Stat(dest + ".partial"); !errors.Is(err, os.ErrNotExist) {
		t.Errorf(".partial leftover after promotion: %v", err)
	}
	// Bookkeeping entry cleaned up.
	entries, err := os.ReadDir(bkDir)
	if err != nil {
		t.Fatalf("read bookkeeping dir: %v", err)
	}
	if len(entries) != 0 {
		t.Errorf("bookkeeping dir holds %d entries after success, want 0", len(entries))
	}

	// Full phase coverage and no secret leaks in any event.
	for _, p := range []Phase{PhaseProbing, PhaseDownloading, PhaseVerifying, PhaseComplete} {
		if !events.hasPhase(p) {
			t.Errorf("no progress event for phase %q", p)
		}
	}
	for _, ev := range events.all() {
		if strings.Contains(ev.URL, "SECRET") {
			t.Errorf("progress event leaked the signed query: %+v", ev)
		}
	}
	if ranges := log.rangeHeaders(); len(ranges) != 1 || ranges[0] != "" {
		t.Errorf("fresh download Range headers = %v, want exactly one empty (no Range)", ranges)
	}
}

func TestDownloadResumeWithRange(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	prefix := content[:100*1024]
	log := &headerRecorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, content, log)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	partial := dest + ".partial"
	bkDir := filepath.Join(dir, "bookkeeping")

	// Simulate an interrupted download: the .partial holds the first 100 KiB
	// and the bookkeeping record matches the current identity.
	if err := os.WriteFile(partial, prefix, 0o644); err != nil {
		t.Fatalf("seed partial: %v", err)
	}
	bk := bookkeeping{ExpectedSHA256: hexSHA256(content), ExpectedSize: int64(len(content)), DestPath: dest}
	if err := writeJSONFile(bookkeepingPath(bkDir, dest), bk); err != nil {
		t.Fatalf("seed bookkeeping: %v", err)
	}

	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       dest,
		BookkeepingDir: bkDir,
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if res.ResumedFrom != int64(len(prefix)) {
		t.Errorf("Result.ResumedFrom = %d, want %d", res.ResumedFrom, len(prefix))
	}
	if ranges := log.rangeHeaders(); len(ranges) != 1 || ranges[0] != fmt.Sprintf("bytes=%d-", len(prefix)) {
		t.Errorf("Range headers = %v, want exactly [bytes=%d-]", ranges, len(prefix))
	}
	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(content) {
		t.Error("resumed file content does not match the source (full-file re-hash failed?)")
	}
	if _, err := os.Stat(partial); !errors.Is(err, os.ErrNotExist) {
		t.Errorf(".partial leftover after promotion: %v", err)
	}
}

func TestDownloadCorruptPrefixCaughtByFullFileHash(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	log := &headerRecorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, content, log)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	partial := dest + ".partial"
	bkDir := filepath.Join(dir, "bookkeeping")

	// Tamper: the .partial prefix was corrupted on disk (same length, wrong
	// bytes). The bookkeeping identity still matches, so the client resumes —
	// and the FULL-file re-hash must catch the corrupt prefix.
	corrupt := make([]byte, 100*1024)
	for i := range corrupt {
		corrupt[i] = 0xFF
	}
	if err := os.WriteFile(partial, corrupt, 0o644); err != nil {
		t.Fatalf("seed partial: %v", err)
	}
	bk := bookkeeping{ExpectedSHA256: hexSHA256(content), ExpectedSize: int64(len(content)), DestPath: dest}
	if err := writeJSONFile(bookkeepingPath(bkDir, dest), bk); err != nil {
		t.Fatalf("seed bookkeeping: %v", err)
	}

	c := newTestClient()
	_, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       dest,
		BookkeepingDir: bkDir,
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err == nil {
		t.Fatal("Download succeeded over a corrupt resumed prefix, want ErrDigestMismatch")
	}
	if !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("Download error = %v, want ErrDigestMismatch", err)
	}
	// The corrupt .partial and bookkeeping entry are deleted; DestPath is
	// NEVER touched.
	if _, err := os.Stat(partial); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("corrupt .partial survived: %v", err)
	}
	if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("DestPath exists after a failed verification: %v", err)
	}
	entries, err := os.ReadDir(bkDir)
	if err != nil {
		t.Fatalf("read bookkeeping dir: %v", err)
	}
	if len(entries) != 0 {
		t.Errorf("bookkeeping dir holds %d entries after failure, want 0", len(entries))
	}
}

func TestDownloadServerIgnoresRangeRestartsFromZero(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	log := &headerRecorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		log.addRange(r.Header.Get("Range"))
		// Always ignore Range and serve the full content with 200 OK.
		w.Header().Set("Content-Length", strconv.Itoa(len(content)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(content)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	partial := dest + ".partial"
	bkDir := filepath.Join(dir, "bookkeeping")

	if err := os.WriteFile(partial, content[:50*1024], 0o644); err != nil {
		t.Fatalf("seed partial: %v", err)
	}
	bk := bookkeeping{ExpectedSHA256: hexSHA256(content), ExpectedSize: int64(len(content)), DestPath: dest}
	if err := writeJSONFile(bookkeepingPath(bkDir, dest), bk); err != nil {
		t.Fatalf("seed bookkeeping: %v", err)
	}

	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       dest,
		BookkeepingDir: bkDir,
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if res.ResumedFrom != 0 {
		t.Errorf("Result.ResumedFrom = %d, want 0 (server ignored Range)", res.ResumedFrom)
	}
	if ranges := log.rangeHeaders(); len(ranges) != 1 || !strings.HasPrefix(ranges[0], "bytes=") {
		t.Errorf("Range headers = %v, want the client to have attempted a resume", ranges)
	}
	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(content) {
		t.Error("file written after a 200-restart does not match the source")
	}
	if _, err := os.Stat(partial); !errors.Is(err, os.ErrNotExist) {
		t.Errorf(".partial leftover after promotion: %v", err)
	}
}

func TestDownloadBadContentRangeRejected(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	const prefixLen = 100 * 1024

	cases := []struct {
		name         string
		contentRange string
	}{
		{"start mismatch", fmt.Sprintf("bytes %d-%d/%d", prefixLen+5, len(content)-1, len(content))},
		{"total mismatch", fmt.Sprintf("bytes %d-%d/%d", prefixLen, len(content)-1, len(content)+999)},
		{"malformed", "bytes nonsense"},
		{"end beyond total", fmt.Sprintf("bytes %d-%d/%d", prefixLen, len(content), len(content))},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				// Claim a 206 with a bogus Content-Range.
				w.Header().Set("Content-Range", tc.contentRange)
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write(content[prefixLen:])
			}))
			defer srv.Close()

			dir := t.TempDir()
			dest := filepath.Join(dir, "model.gguf")
			partial := dest + ".partial"
			bkDir := filepath.Join(dir, "bookkeeping")
			if err := os.WriteFile(partial, content[:prefixLen], 0o644); err != nil {
				t.Fatalf("seed partial: %v", err)
			}
			bk := bookkeeping{ExpectedSHA256: hexSHA256(content), ExpectedSize: int64(len(content)), DestPath: dest}
			if err := writeJSONFile(bookkeepingPath(bkDir, dest), bk); err != nil {
				t.Fatalf("seed bookkeeping: %v", err)
			}

			c := newTestClient()
			_, err := c.Download(context.Background(), Request{
				URLs:           []string{srv.URL + "/model.gguf"},
				DestPath:       dest,
				BookkeepingDir: bkDir,
				ExpectedSHA256: hexSHA256(content),
				ExpectedSize:   int64(len(content)),
			})
			if err == nil {
				t.Fatal("Download accepted a bogus Content-Range, want rejection")
			}
			if !strings.Contains(err.Error(), "Content-Range") {
				t.Errorf("error = %v, want it to mention the Content-Range rejection", err)
			}
			if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
				t.Error("DestPath exists after a rejected Content-Range")
			}
		})
	}
}

func TestDownloadChangedDigestInvalidatesStalePartial(t *testing.T) {
	t.Parallel()
	oldContent := []byte("the old model bytes")
	newContent := testPayload(t)
	log := &headerRecorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, newContent, log)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	partial := dest + ".partial"
	bkDir := filepath.Join(dir, "bookkeeping")

	// Stale .partial + bookkeeping from a PREVIOUS, different expectation.
	if err := os.WriteFile(partial, oldContent, 0o644); err != nil {
		t.Fatalf("seed partial: %v", err)
	}
	stale := bookkeeping{ExpectedSHA256: hexSHA256(oldContent), ExpectedSize: int64(len(oldContent)), DestPath: dest}
	if err := writeJSONFile(bookkeepingPath(bkDir, dest), stale); err != nil {
		t.Fatalf("seed bookkeeping: %v", err)
	}

	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       dest,
		BookkeepingDir: bkDir,
		ExpectedSHA256: hexSHA256(newContent),
		ExpectedSize:   int64(len(newContent)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if res.ResumedFrom != 0 {
		t.Errorf("Result.ResumedFrom = %d, want 0 (stale partial must be discarded)", res.ResumedFrom)
	}
	if ranges := log.rangeHeaders(); len(ranges) != 1 || ranges[0] != "" {
		t.Errorf("Range headers = %v, want none (fresh download from byte 0)", ranges)
	}
	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(newContent) {
		t.Error("downloaded content does not match the new expectation")
	}
}

func TestDownloadRequireSHA256MissingFailsBeforeNetwork(t *testing.T) {
	t.Parallel()
	var requests atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	dir := t.TempDir()
	c := newTestClient()
	_, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: "",
		RequireSHA256:  true,
	})
	if !errors.Is(err, ErrMissingExpectedDigest) {
		t.Fatalf("Download error = %v, want ErrMissingExpectedDigest", err)
	}
	if requests.Load() != 0 {
		t.Errorf("server received %d requests, want 0 (validation must precede any network I/O)", requests.Load())
	}

	// A malformed (non-64-hex) digest is rejected the same way.
	_, err = c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: testGitOID, // 40-char Git OID: NOT a SHA-256
		RequireSHA256:  true,
	})
	if !errors.Is(err, ErrMissingExpectedDigest) {
		t.Fatalf("Download error (Git OID digest) = %v, want ErrMissingExpectedDigest", err)
	}
	if requests.Load() != 0 {
		t.Errorf("server received %d requests, want still 0", requests.Load())
	}
}

func TestDownloadCrossOriginRedirectStripsAuthAndRedacts(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	var cdnAuth atomic.Value // string
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cdnAuth.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Length", strconv.Itoa(len(content)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(content)
	}))
	defer cdn.Close()

	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer test-token" {
			t.Errorf("origin Authorization = %q, want Bearer test-token", got)
		}
		http.Redirect(w, r, cdn.URL+"/signed/model.gguf?X-Amz-Signature=SECRET", http.StatusFound)
	}))
	defer origin.Close()

	dir := t.TempDir()
	events := &eventCollector{}
	c := &Client{
		Token:                 "test-token",
		AllowInsecureLoopback: true,
		BaseBackoff:           time.Millisecond,
		MaxBackoff:            2 * time.Millisecond,
	}
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{origin.URL + "/org/repo/resolve/commit/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
		OnProgress:     events.add,
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if got, _ := cdnAuth.Load().(string); got != "" {
		t.Errorf("CDN received Authorization %q, want it stripped cross-origin", got)
	}
	got, err := os.ReadFile(res.DestPath)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(content) {
		t.Error("downloaded content does not match the source")
	}
	for _, ev := range events.all() {
		if strings.Contains(ev.URL, "SECRET") {
			t.Errorf("progress event leaked the signed query: %+v", ev)
		}
	}
	if strings.Contains(res.SourceURL, "SECRET") {
		t.Errorf("Result.SourceURL leaked the signed query: %q", res.SourceURL)
	}
}

func TestDownloadExpiredSignedURLRecovers(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	var originHits atomic.Int64
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("sig") == "expired" {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Length", strconv.Itoa(len(content)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(content)
	}))
	defer cdn.Close()

	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := originHits.Add(1)
		sig := "expired"
		if n > 1 {
			sig = "fresh"
		}
		http.Redirect(w, r, cdn.URL+"/signed/model.gguf?sig="+sig+"&X-Amz-Signature=SECRET", http.StatusFound)
	}))
	defer origin.Close()

	dir := t.TempDir()
	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{origin.URL + "/org/repo/resolve/commit/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if originHits.Load() != 2 {
		t.Errorf("origin hit %d times, want 2 (initial + re-resolution after expiry)", originHits.Load())
	}
	if res.Attempts < 2 {
		t.Errorf("Result.Attempts = %d, want >= 2", res.Attempts)
	}
	got, err := os.ReadFile(res.DestPath)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(content) {
		t.Error("downloaded content does not match the source")
	}
}

func TestDownloadTransientRetryThenSuccess(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	var hits atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		if n <= 2 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()

	dir := t.TempDir()
	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if hits.Load() != 3 {
		t.Errorf("server hit %d times, want 3 (two 503s then success)", hits.Load())
	}
	if res.Attempts != 3 {
		t.Errorf("Result.Attempts = %d, want 3", res.Attempts)
	}
}

func TestDownloadMirrorFallback(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	var primaryHits atomic.Int64
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer primary.Close()

	var mirrorHits atomic.Int64
	mirror := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mirrorHits.Add(1)
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer mirror.Close()

	dir := t.TempDir()
	c := newTestClient()
	res, err := c.Download(context.Background(), Request{
		URLs:           []string{primary.URL + "/model.gguf", mirror.URL + "/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if mirrorHits.Load() != 1 {
		t.Errorf("mirror hit %d times, want 1", mirrorHits.Load())
	}
	// The primary 5xx is transient: it is retried up to MaxRetries+1 times
	// (default 4 → 5 attempts) before falling back to the mirror.
	if primaryHits.Load() != 5 {
		t.Errorf("primary hit %d times, want 5 (1 + MaxRetries)", primaryHits.Load())
	}
	if want := mirror.URL + "/model.gguf"; res.SourceURL != want {
		t.Errorf("Result.SourceURL = %q, want the mirror %q", res.SourceURL, want)
	}
	got, err := os.ReadFile(res.DestPath)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(content) {
		t.Error("downloaded content does not match the source")
	}
}

func TestDownloadNonRetryableFallsToNextMirror(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	var primaryHits atomic.Int64
	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		w.WriteHeader(http.StatusNotFound)
	}))
	defer primary.Close()

	mirror := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer mirror.Close()

	dir := t.TempDir()
	c := newTestClient()
	_, err := c.Download(context.Background(), Request{
		URLs:           []string{primary.URL + "/model.gguf", mirror.URL + "/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	})
	if err != nil {
		t.Fatalf("Download: %v", err)
	}
	if primaryHits.Load() != 1 {
		t.Errorf("primary hit %d times, want exactly 1 (404 fails fast, no retries)", primaryHits.Load())
	}
}

func TestDownloadContextCancelMidStreamLeavesPartialResumable(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	half := len(content) / 2

	var startedOnce sync.Once
	started := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if rh := r.Header.Get("Range"); rh != "" {
			// Resume request: serve the tail.
			startStr := strings.TrimSuffix(strings.TrimPrefix(rh, "bytes="), "-")
			start, err := strconv.ParseInt(startStr, 10, 64)
			if err != nil {
				w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
				return
			}
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, len(content)-1, len(content)))
			w.Header().Set("Content-Length", strconv.Itoa(len(content)-int(start)))
			w.WriteHeader(http.StatusPartialContent)
			_, _ = w.Write(content[start:])
			return
		}
		// First request: stream half, then stall until released.
		w.Header().Set("Content-Length", strconv.Itoa(len(content)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(content[:half])
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		startedOnce.Do(func() { close(started) })
		<-release
		_, _ = w.Write(content[half:])
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	partial := dest + ".partial"
	bkDir := filepath.Join(dir, "bookkeeping")

	c := newTestClient()
	req := Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       dest,
		BookkeepingDir: bkDir,
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
	}

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := c.Download(ctx, req)
		errCh <- err
	}()

	// Wait until the server has streamed the first half.
	select {
	case <-started:
	case <-time.After(10 * time.Second):
		t.Fatal("server never started streaming")
	}
	// Wait until the client has persisted part of the stream.
	deadline := time.Now().Add(10 * time.Second)
	for partialSize(partial) == 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if partialSize(partial) == 0 || partialSize(partial) > int64(half) {
		t.Fatalf("partial size before cancel = %d, want 0 < size <= %d", partialSize(partial), half)
	}

	cancel()
	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Errorf("Download error = %v, want context.Canceled", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Download did not abort promptly after cancellation")
	}
	close(release) // let the stalled handler finish

	// The .partial survived and is resumable: a second run completes it.
	// Download has returned, so the partial size is now stable.
	sizeAtEnd := partialSize(partial)
	if sizeAtEnd == 0 || sizeAtEnd > int64(half) {
		t.Fatalf("partial size after cancel = %d, want 0 < size <= %d", sizeAtEnd, half)
	}
	if _, err := os.Stat(partial); err != nil {
		t.Fatalf(".partial must survive cancellation for resume: %v", err)
	}
	res, err := c.Download(context.Background(), req)
	if err != nil {
		t.Fatalf("resumed Download: %v", err)
	}
	if res.ResumedFrom != sizeAtEnd {
		t.Errorf("Result.ResumedFrom = %d, want %d (the cancelled run's progress)", res.ResumedFrom, sizeAtEnd)
	}
	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatalf("read destination: %v", err)
	}
	if hexSHA256(got) != hexSHA256(content) {
		t.Error("resumed file content does not match the source")
	}
}

func TestDownloadNonHTTPSRejected(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	c := &Client{} // strict: AllowInsecureLoopback false
	_, err := c.Download(context.Background(), Request{
		URLs:           []string{"http://127.0.0.1:1/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: testSHA256,
	})
	if err == nil {
		t.Fatal("Download accepted a plaintext HTTP URL, want refusal")
	}
	if !strings.Contains(err.Error(), "non-HTTPS") {
		t.Errorf("error = %v, want a non-HTTPS refusal", err)
	}

	// AllowInsecureLoopback never permits non-loopback plaintext HTTP.
	loose := &Client{AllowInsecureLoopback: true}
	_, err = loose.Download(context.Background(), Request{
		URLs:           []string{"http://example.invalid/model.gguf"},
		DestPath:       filepath.Join(dir, "model.gguf"),
		ExpectedSHA256: testSHA256,
	})
	if err == nil || !strings.Contains(err.Error(), "non-HTTPS") {
		t.Errorf("error = %v, want a non-HTTPS refusal for a non-loopback host", err)
	}
}

func TestDownloadValidationErrors(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	c := newTestClient()

	// Empty URL list.
	if _, err := c.Download(context.Background(), Request{DestPath: filepath.Join(dir, "a")}); err == nil {
		t.Error("Download with no URLs succeeded, want an error")
	}
	// Empty URL entry.
	if _, err := c.Download(context.Background(), Request{URLs: []string{""}, DestPath: filepath.Join(dir, "a")}); err == nil {
		t.Error("Download with an empty URL succeeded, want an error")
	}
	// Missing destination.
	if _, err := c.Download(context.Background(), Request{URLs: []string{"https://example.invalid/a"}}); err == nil {
		t.Error("Download without DestPath succeeded, want an error")
	}
}

func TestParseContentRange(t *testing.T) {
	t.Parallel()
	cr, err := parseContentRange("bytes 0-99/100")
	if err != nil || cr.start != 0 || cr.end != 99 || cr.total != 100 {
		t.Errorf("parseContentRange(bytes 0-99/100) = %+v, %v", cr, err)
	}
	cr, err = parseContentRange("bytes 100-199/*")
	if err != nil || cr.start != 100 || cr.end != 199 || cr.total != -1 {
		t.Errorf("parseContentRange(bytes 100-199/*) = %+v, %v", cr, err)
	}
	for _, bad := range []string{"", "0-99/100", "bytes", "bytes abc/100", "bytes 0/100", "bytes 0-99", "bytes 0-99/x"} {
		if _, err := parseContentRange(bad); err == nil {
			t.Errorf("parseContentRange(%q) succeeded, want an error", bad)
		}
	}
}

func TestDownloadSizeMismatch(t *testing.T) {
	t.Parallel()
	content := testPayload(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", strconv.Itoa(len(content)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(content)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "model.gguf")
	c := newTestClient()
	// Expect one byte more than the server actually serves.
	_, err := c.Download(context.Background(), Request{
		URLs:           []string{srv.URL + "/model.gguf"},
		DestPath:       dest,
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)) + 1,
	})
	if !errors.Is(err, ErrSizeMismatch) {
		t.Fatalf("Download error = %v, want ErrSizeMismatch", err)
	}
	if _, err := os.Stat(dest + ".partial"); !errors.Is(err, os.ErrNotExist) {
		t.Errorf(".partial survived a size mismatch: %v", err)
	}
	if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
		t.Error("DestPath exists after a size mismatch")
	}
}

func TestUnpinnedSizeProgress(t *testing.T) {
	content := testPayload(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()
	events := &eventCollector{}
	_, err := newTestClient().Download(t.Context(), Request{URLs: []string{srv.URL + "/engine"}, DestPath: filepath.Join(t.TempDir(), "engine"), ExpectedSHA256: hexSHA256(content), OnProgress: events.add})
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range events.all() {
		if e.Phase != PhaseProbing && e.TotalBytes != int64(len(content)) {
			t.Fatalf("%s reports %d/%d, expected total %d", e.Phase, e.BytesTransferred, e.TotalBytes, len(content))
		}
	}
}

func TestVerifyAndPromoteRejectsEditWithRestoredMtime(t *testing.T) {
	content := testPayload(t)
	dest := filepath.Join(t.TempDir(), "weights")
	partial := dest + ".partial"
	if err := os.WriteFile(partial, content, 0600); err != nil {
		t.Fatal(err)
	}
	before, err := os.Stat(partial)
	if err != nil {
		t.Fatal(err)
	}
	ts := &transferState{
		req:         Request{ExpectedSize: int64(len(content))},
		dest:        dest,
		partial:     partial,
		expectedSHA: hexSHA256(content),
	}
	// Use the pause gate between hash reads to change a byte the verifier
	// has already consumed. The final SHA-256 still matches its expectation.
	reads := 0
	beforeRead := func() error {
		reads++
		if reads != 2 {
			return nil
		}
		// Allow a clock tick on filesystems with coarse change timestamps.
		time.Sleep(20 * time.Millisecond)
		content[0] ^= 1
		if err := os.WriteFile(partial, content, 0600); err != nil {
			t.Fatal(err)
		}
		return os.Chtimes(partial, before.ModTime(), before.ModTime())
	}
	ts.emit = func(ev ProgressEvent) {
		if ev.Phase == PhaseVerifying {
			ts.gate = beforeRead
		}
	}
	_, out, err := verifyAndPromote(t.Context(), ts, "https://example.test/weights")
	if reads < 2 || out != outcomeFatal || err == nil || !strings.Contains(err.Error(), "changed during verification") {
		t.Fatalf("expected changed partial to fail verification, got %v, %v", out, err)
	}
	if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("destination was written: %v", err)
	}
	if data, err := os.ReadFile(partial); err != nil || hexSHA256(data) != hexSHA256(content) {
		t.Fatalf("another writer's partial was discarded or damaged: %v", err)
	}
}

func TestDownloadRejectsReplacementDuringVerification(t *testing.T) {
	content := testPayload(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()
	dest := filepath.Join(t.TempDir(), "weights")
	partial := dest + ".partial"
	replaced := false
	_, err := newTestClient().Download(t.Context(), Request{
		URLs: []string{srv.URL}, DestPath: dest, ExpectedSHA256: hexSHA256(content),
		OnProgress: func(ev ProgressEvent) {
			if ev.Phase != PhaseVerifying || replaced {
				return
			}
			replaced = true
			if err := os.Rename(partial, partial+".saved"); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(partial, []byte("replacement"), 0600); err != nil {
				t.Fatal(err)
			}
		},
	})
	if !replaced || err == nil {
		t.Fatalf("download accepted a swapped partial: replaced=%v, err=%v", replaced, err)
	}
	if data, err := os.ReadFile(partial); err != nil || string(data) != "replacement" {
		t.Fatalf("replacement was moved or discarded: %q %v", data, err)
	}
	if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("destination was written: %v", err)
	}
}

func TestDownloadRecoverAfterInterruptedVerification(t *testing.T) {
	content := testPayload(t)
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()
	dir := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req := Request{
		URLs: []string{srv.URL}, DestPath: filepath.Join(dir, "weights"),
		BookkeepingDir: dir, ExpectedSize: int64(len(content)), ExpectedSHA256: hexSHA256(content),
		OnProgress: func(ev ProgressEvent) {
			if ev.Phase == PhaseVerifying {
				cancel()
			}
		},
	}
	c := newTestClient()
	if _, err := c.Download(ctx, req); !errors.Is(err, context.Canceled) {
		t.Fatalf("interrupted verification: %v", err)
	}
	req.OnProgress = nil
	res, err := c.Download(context.Background(), req)
	if err != nil || hits.Load() != 1 || res.Attempts != 0 || res.ResumedFrom != req.ExpectedSize || res.SHA256 != req.ExpectedSHA256 {
		t.Fatalf("recovery = %+v, %v, hits=%d", res, err, hits.Load())
	}
	if data, err := os.ReadFile(req.DestPath); err != nil || hexSHA256(data) != req.ExpectedSHA256 {
		t.Fatalf("wrong promoted file: %v", err)
	}
}

func TestDownloadBoundsChunkedResponse(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.(http.Flusher).Flush()
		_, _ = w.Write(testPayload(t))
	}))
	defer srv.Close()
	req := Request{URLs: []string{srv.URL}, DestPath: filepath.Join(t.TempDir(), "file"), ExpectedSize: 16}
	req.OnProgress = func(ev ProgressEvent) {
		if ev.BytesTransferred > req.ExpectedSize || ev.Phase == PhaseVerifying {
			t.Fatalf("oversized body reached disk or verification: %+v", ev)
		}
	}
	if _, err := newTestClient().Download(context.Background(), req); !errors.Is(err, ErrSizeMismatch) {
		t.Fatalf("oversized transfer: %v", err)
	}
	if _, err := os.Stat(req.DestPath + ".partial"); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("partial survived: %v", err)
	}
}

func TestDownloadRecoveredShardHonorsPause(t *testing.T) {
	const label = "queued"
	c := newTestClient()
	c.Tracker = NewTracker()
	prior := c.Tracker.Register(TransferMeta{Label: label})
	c.Tracker.SetLabelPaused(label, true)
	c.Tracker.Unregister(prior)
	content := testPayload(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		t.Error("recovered file requested from network")
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()
	dir := t.TempDir()
	dest := filepath.Join(dir, "queued.gguf")
	if err := os.WriteFile(dest+".partial", content, 0600); err != nil {
		t.Fatal(err)
	}
	bk := bookkeeping{ExpectedSHA256: hexSHA256(content), ExpectedSize: int64(len(content)), DestPath: dest}
	if err := writeJSONFile(bookkeepingPath(dir, dest), bk); err != nil {
		t.Fatal(err)
	}
	req := Request{URLs: []string{srv.URL}, Label: label, DestPath: dest, BookkeepingDir: dir, ExpectedSHA256: bk.ExpectedSHA256, ExpectedSize: bk.ExpectedSize}
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	req.OnProgress = func(ev ProgressEvent) { t.Errorf("progress while paused: %s", ev.Phase) }
	if _, err := c.Download(ctx, req); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("paused recovery: %v", err)
	}
	if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("promoted while paused: %v", err)
	}
	c.Tracker.SetLabelPaused(label, false)
	req.OnProgress = nil
	if res, err := c.Download(t.Context(), req); err != nil || res.Attempts != 0 || res.SHA256 != bk.ExpectedSHA256 {
		t.Fatalf("resume: %+v %v", res, err)
	}
}

func TestDownloadMirrorAfterBadSize(t *testing.T) {
	for _, mode := range []string{"header", "chunked", "range"} {
		t.Run(mode, func(t *testing.T) {
			content := testPayload(t)
			dir := t.TempDir()
			dest := filepath.Join(dir, "model.gguf")
			bk := bookkeeping{ExpectedSHA256: hexSHA256(content), ExpectedSize: int64(len(content)), DestPath: dest}
			if err := writeJSONFile(bookkeepingPath(dir, dest), bk); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(dest+".partial", content[:5], 0600); err != nil {
				t.Fatal(err)
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/good" {
					if r.Header.Get("Range") != "" {
						t.Error("resumed a discarded partial")
					}
					if saved, err := readBookkeeping(dir, dest); err != nil || saved != bk {
						t.Errorf("missing resume identity: %+v %v", saved, err)
					}
					serveContentWithRange(t, w, r, content, nil)
					return
				}
				switch mode {
				case "header":
					w.Header().Set("Content-Length", "3")
					_, _ = w.Write([]byte("bad"))
				case "chunked":
					w.(http.Flusher).Flush()
					_, _ = w.Write(content)
					_, _ = w.Write([]byte("extra"))
				case "range":
					w.Header().Set("Content-Range", fmt.Sprintf("bytes 5-9/%d", len(content)))
					w.WriteHeader(http.StatusPartialContent)
					_, _ = w.Write(content[5:12])
				}
			}))
			defer srv.Close()
			req := Request{URLs: []string{srv.URL + "/bad", srv.URL + "/good"}, DestPath: dest, BookkeepingDir: dir, ExpectedSize: bk.ExpectedSize, ExpectedSHA256: bk.ExpectedSHA256}
			got, err := newTestClient().Download(t.Context(), req)
			if err != nil || got.Attempts != 2 || got.ResumedFrom != 0 || got.SHA256 != bk.ExpectedSHA256 {
				t.Fatalf("mirror: %+v, %v", got, err)
			}
		})
	}
}

func TestDownloadDigestMismatchDoesNotFallThroughToMirror(t *testing.T) {
	content := testPayload(t)
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()
	dir := t.TempDir()
	req := Request{
		URLs: []string{srv.URL + "/first", srv.URL + "/other"}, DestPath: filepath.Join(dir, "model"),
		BookkeepingDir: dir, ExpectedSize: int64(len(content)), ExpectedSHA256: strings.Repeat("0", 64),
	}
	if _, err := newTestClient().Download(t.Context(), req); !errors.Is(err, ErrDigestMismatch) || hits.Load() != 1 {
		t.Fatalf("digest mismatch: %v after %d requests", err, hits.Load())
	}
	for _, path := range []string{req.DestPath, req.DestPath + ".partial", bookkeepingPath(dir, req.DestPath)} {
		if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("unexpected file at %q: %v", path, err)
		}
	}
}

func TestDownloadCorruptCompletedPartialRedownloads(t *testing.T) {
	content := testPayload(t)
	corrupt := append([]byte(nil), content...)
	corrupt[0] ^= 0xff

	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if r.Header.Get("Range") != "" {
			t.Errorf("unexpected Range header after discarding corrupt partial: %q", r.Header.Get("Range"))
		}
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "weights.gguf")
	bk := bookkeeping{
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
		DestPath:       dest,
	}
	if err := os.WriteFile(dest+".partial", corrupt, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONFile(bookkeepingPath(dir, dest), bk); err != nil {
		t.Fatal(err)
	}

	req := Request{
		URLs:           []string{srv.URL},
		DestPath:       dest,
		BookkeepingDir: dir,
		ExpectedSize:   bk.ExpectedSize,
		ExpectedSHA256: bk.ExpectedSHA256,
	}
	res, err := newTestClient().Download(t.Context(), req)
	if err != nil {
		t.Fatalf("Download with corrupt completed partial failed: %v", err)
	}
	if hits.Load() != 1 || res.Attempts != 1 || res.ResumedFrom != 0 || res.SHA256 != bk.ExpectedSHA256 {
		t.Fatalf("res = %+v, hits = %d", res, hits.Load())
	}
	data, err := os.ReadFile(dest)
	if err != nil || hexSHA256(data) != bk.ExpectedSHA256 {
		t.Fatalf("promoted file mismatch: err=%v", err)
	}
}

func TestDownloadUnreadableCompletedPartialRedownloads(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("chmod 000 remains readable when running as root")
	}
	content := testPayload(t)
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if r.Header.Get("Range") != "" {
			t.Errorf("unexpected Range header after discarding unreadable partial: %q", r.Header.Get("Range"))
		}
		serveContentWithRange(t, w, r, content, nil)
	}))
	defer srv.Close()

	dir := t.TempDir()
	dest := filepath.Join(dir, "weights.gguf")
	partial := dest + ".partial"
	bk := bookkeeping{
		ExpectedSHA256: hexSHA256(content),
		ExpectedSize:   int64(len(content)),
		DestPath:       dest,
	}
	if err := os.WriteFile(partial, content, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(partial, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(partial, 0o600) })
	if err := writeJSONFile(bookkeepingPath(dir, dest), bk); err != nil {
		t.Fatal(err)
	}

	req := Request{
		URLs:           []string{srv.URL},
		DestPath:       dest,
		BookkeepingDir: dir,
		ExpectedSize:   bk.ExpectedSize,
		ExpectedSHA256: bk.ExpectedSHA256,
	}
	res, err := newTestClient().Download(t.Context(), req)
	if err != nil {
		t.Fatalf("Download with unreadable completed partial failed: %v", err)
	}
	if hits.Load() != 1 || res.Attempts != 1 || res.ResumedFrom != 0 || res.SHA256 != bk.ExpectedSHA256 {
		t.Fatalf("res = %+v, hits = %d", res, hits.Load())
	}
}
