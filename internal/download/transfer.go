package download

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/mavericm1/llm-manager/internal/fileidentity"
)

var transferBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 256*1024)
		return &b
	},
}

// Phase identifies a stage of a transfer (ProgressEvent.Phase).
type Phase string

const (
	// PhaseProbing marks the start of an attempt against one mirror URL.
	PhaseProbing Phase = "probing"
	// PhaseDownloading marks streaming progress into the .partial file.
	PhaseDownloading Phase = "downloading"
	// PhaseVerifying marks the full-file SHA-256 verification pass.
	PhaseVerifying Phase = "verifying"
	// PhaseComplete marks successful atomic promotion.
	PhaseComplete Phase = "complete"
)

// progressEmitInterval throttles downloading progress events.
const progressEmitInterval = 1 << 20 // 1 MiB

var (
	// ErrMissingExpectedDigest marks a transfer started with RequireSHA256
	// but no trusted expected SHA-256 (ARCHITECTURE.md §3: "Require a trusted
	// expected SHA-256 for remote weights").
	ErrMissingExpectedDigest = errors.New("download: trusted expected SHA-256 is required")
	// ErrDigestMismatch marks a transfer whose full-file SHA-256 verification
	// failed; the corrupt .partial is deleted and DestPath is never touched.
	ErrDigestMismatch = errors.New("download: SHA-256 digest mismatch")
	// ErrSizeMismatch marks a transfer whose final size differs from the
	// expected size; the corrupt .partial is deleted and DestPath is never
	// touched.
	ErrSizeMismatch = errors.New("download: file size mismatch")
)

// ProgressEvent is a transfer progress notification. URL is ALWAYS redacted
// (signed CDN query parameters, fragments and userinfo never leak).
type ProgressEvent struct {
	// Phase is the current transfer stage.
	Phase Phase
	// URL is the redacted source URL of the current attempt.
	URL string
	// BytesTransferred is the total bytes now held by the .partial file
	// (resumed prefix + newly downloaded bytes).
	BytesTransferred int64
	// ResumedFrom is the offset the current attempt resumed from.
	ResumedFrom int64
	// TotalBytes is the expected total size, or 0 when unknown.
	TotalBytes int64
}

// Request describes one verified transfer.
type Request struct {
	// URLs lists 1+ source URLs (pinned origin first). Mirrors are tried in
	// order on failure; expired signed URLs are re-resolved at URLs[0].
	URLs []string
	// DestPath is the final destination file. The transfer stages to the
	// sibling <DestPath>.partial on the SAME filesystem, so the final
	// rename is atomic.
	DestPath string
	// BookkeepingDir is the optional cache directory (under downloads/)
	// holding the resume-identity bookkeeping file. When empty, resume is
	// disabled and any existing .partial is discarded.
	BookkeepingDir string
	// ExpectedSHA256 is the trusted expected SHA-256 (64-char lowercase
	// hex), or "" when unknown.
	ExpectedSHA256 string
	// ExpectedSize is the expected total size in bytes (<= 0 when unknown).
	ExpectedSize int64
	// RequireSHA256 rejects the transfer before any network request when
	// ExpectedSHA256 is missing or malformed.
	RequireSHA256 bool
	// StagingOverhead is extra free space (beyond the missing bytes) that
	// must exist on the destination filesystem before downloading.
	StagingOverhead int64
	// Label is the optional human-readable transfer label recorded in the
	// Client's Tracker (default: the destination base name). It must never
	// contain URLs, signed query parameters or tokens.
	Label string
	// OnProgress, when non-nil, receives throttled progress events.
	OnProgress func(ProgressEvent)
}

// Result describes a completed, verified transfer.
type Result struct {
	// DestPath is the atomically promoted destination file.
	DestPath string
	// PromotedFile identifies the verified file before completion callbacks
	// can replace it. A nil identity rules out conditional cleanup.
	PromotedFile os.FileInfo `json:"-"`
	// SHA256 is the verified full-file SHA-256 (lowercase hex).
	SHA256 string
	// Size is the verified file size in bytes.
	Size int64
	// ResumedFrom is the byte offset the transfer resumed from (0 when it
	// started fresh).
	ResumedFrom int64
	// Attempts counts the HTTP attempts made across all mirrors.
	Attempts int
	// SourceURL is the redacted URL that produced the successful transfer.
	SourceURL string
}

// bookkeeping is the resume-identity record stored in BookkeepingDir, keyed
// by the hash of DestPath.
type bookkeeping struct {
	ExpectedSHA256 string `json:"expected_sha256"`
	ExpectedSize   int64  `json:"expected_size"`
	DestPath       string `json:"dest_path"`
}

// transferState carries mutable state across one transfer's attempts.
type transferState struct {
	req             Request
	dest            string
	partial         string
	expectedSHA     string
	offset          int64
	resumedFrom     int64
	attempts        int
	expiredRetries  int
	bookkeepingPath string
	urlOverride     string
	emit            func(ProgressEvent)
	// gate, when non-nil, blocks between writes or hash reads when the transfer is
	// paused in the Tracker (nil when no Tracker is attached).
	gate    func() error
	lastErr error
}

// discard deletes the corrupt .partial and its bookkeeping entry. DestPath
// is NEVER touched by any failure path.
func (ts *transferState) discard() {
	_ = os.Remove(ts.partial)
	if ts.bookkeepingPath != "" {
		_ = os.Remove(ts.bookkeepingPath)
	}
}

// outcome is the per-attempt control flow decision.
type outcome int

const (
	outcomeDone       outcome = iota // transfer verified and promoted
	outcomeRetry                     // bounded backoff, retry the (possibly re-resolved) URL
	outcomeNextMirror                // fail fast on this URL, try the next mirror
	outcomeFatal                     // abort the whole transfer with a fatal error
)

// Download performs the Pull Transaction transfer steps (ARCHITECTURE.md §3
// steps 3–5) for one file: it streams the source to a sibling .partial file,
// resumes with Range only when the recorded identity matches, re-hashes the
// ENTIRE file (including resumed bytes), verifies size and SHA-256, and
// promotes atomically only on success. A size or digest mismatch discards
// the corrupt partial and its bookkeeping. A replacement discovered during
// verification is left untouched.
func (c *Client) Download(ctx context.Context, req Request) (Result, error) {
	if err := c.validateRequest(req); err != nil {
		return Result{}, err
	}
	dest := filepath.Clean(req.DestPath)
	partialPath := dest + ".partial"
	expectedSHA := strings.ToLower(strings.TrimSpace(req.ExpectedSHA256))

	// trackID is the Tracker registry ID ("" when no Tracker is attached);
	// the emit closure and the pause gate read it at call time.
	var trackID string

	emit := func(ev ProgressEvent) {
		if trackID != "" {
			c.Tracker.Update(trackID, ev.Phase, ev.BytesTransferred, ev.TotalBytes, ev.ResumedFrom)
		}
		if req.OnProgress != nil {
			req.OnProgress(ev)
		}
	}

	// Resume decision: keep an existing .partial ONLY when its recorded
	// identity matches the current expectation exactly (and the partial is
	// no larger than the expected size); otherwise discard it and
	// restart from byte 0.
	offset, err := resolveResume(req, dest, partialPath, expectedSHA)
	if err != nil {
		return Result{}, err
	}

	// Free-space precheck for the remaining bytes + staging overhead on the
	// actual destination filesystem, BEFORE downloading.
	remaining := int64(0)
	if req.ExpectedSize > 0 {
		remaining = req.ExpectedSize - offset
		if remaining < 0 {
			remaining = 0
		}
	}
	overhead := req.StagingOverhead
	if overhead < 0 {
		overhead = 0
	}
	if err := CheckDiskSpace(partialPath, remaining+overhead); err != nil {
		return Result{}, err
	}

	// Record the transfer identity so a later run can resume safely.
	var bkPath string
	recordIdentity := func() error {
		if req.BookkeepingDir == "" {
			return nil
		}
		bkPath = bookkeepingPath(req.BookkeepingDir, dest)
		bk := bookkeeping{ExpectedSHA256: expectedSHA, ExpectedSize: req.ExpectedSize, DestPath: dest}
		return writeJSONFile(bkPath, bk)
	}
	if err := recordIdentity(); err != nil {
		return Result{}, err
	}

	ts := &transferState{
		req:             req,
		dest:            dest,
		partial:         partialPath,
		expectedSHA:     expectedSHA,
		offset:          offset,
		resumedFrom:     offset,
		bookkeepingPath: bkPath,
		emit:            emit,
	}

	// Live transfer registry (optional): register on start under a
	// dedicated cancellable context (Tracker.Stop/Cancel abort through it)
	// and uninstall on return. The gate blocks the streaming loop between
	// chunk writes while the transfer is paused (lock-free fast path). If
	// Cancel discarded the transfer mid-stream, clean up .partial and
	// bookkeeping once the file handle is closed so no raced files survive.
	if c.Tracker != nil {
		label := strings.TrimSpace(req.Label)
		if label == "" {
			label = filepath.Base(dest)
		}
		tctx, cancel := context.WithCancel(ctx)
		ctx = tctx
		defer cancel()
		trackID = c.Tracker.Register(TransferMeta{
			DestPath:        dest,
			Label:           label,
			BookkeepingPath: bkPath,
			Cancel:          cancel,
		})
		tr := c.Tracker.lookupTransfer(trackID)
		defer func() {
			c.Tracker.Unregister(trackID)
			if tr != nil && tr.discarded.Load() {
				ts.discard()
			}
		}()
		ts.gate = func() error { return waitTransfer(tr, ctx) }
	}

	// A stop during verification leaves a complete, identity-matched file.
	// Recheck every byte locally before making any HTTP request. If the
	// recovered .partial fails integrity checks or hits a transient local I/O
	// error, discard it and fall through to download cleanly from byte 0
	// rather than failing without trying any mirror.
	if offset > 0 && offset == req.ExpectedSize {
		res, out, err := verifyAndPromote(ctx, ts, req.URLs[0])
		switch {
		case out == outcomeDone:
			return res, nil
		case out == outcomeRetry || errors.Is(err, ErrDigestMismatch) || errors.Is(err, ErrSizeMismatch):
			ts.discard()
			ts.offset, ts.resumedFrom = 0, 0
			if serr := CheckDiskSpace(partialPath, req.ExpectedSize+overhead); serr != nil {
				return Result{}, serr
			}
			if rerr := recordIdentity(); rerr != nil {
				return Result{}, rerr
			}
		default:
			return res, err
		}
	}

	for mi := 0; mi < len(req.URLs); mi++ {
		current := req.URLs[mi]
	attemptLoop:
		for attempt := 0; attempt <= c.maxRetries(); attempt++ {
			if err := ctx.Err(); err != nil {
				return Result{}, err
			}
			// A queued shard or retry may already be paused before its request.
			if ts.gate != nil {
				if err := ts.gate(); err != nil {
					return Result{}, err
				}
			}
			res, out, err := c.attemptOnce(ctx, ts, current)
			if ts.urlOverride != "" {
				current = ts.urlOverride
				ts.urlOverride = ""
			}
			switch out {
			case outcomeDone:
				return res, nil
			case outcomeFatal:
				// A bad size has already discarded this mirror's bytes and
				// bookkeeping. Start the next pinned URL at zero with the
				// original trusted identity. A digest mismatch stays fatal.
				if errors.Is(err, ErrSizeMismatch) && mi+1 < len(req.URLs) {
					ts.offset, ts.resumedFrom = 0, 0
					if err := recordIdentity(); err != nil {
						return Result{}, err
					}
					break attemptLoop
				}
				return Result{}, err
			case outcomeRetry:
				if attempt == c.maxRetries() {
					break attemptLoop
				}
				if serr := c.sleep(ctx, attempt); serr != nil {
					return Result{}, serr
				}
			case outcomeNextMirror:
				// Fail fast on this URL; fall through to the next mirror.
				break attemptLoop
			}
		}
	}
	if ts.lastErr == nil {
		ts.lastErr = errors.New("download: transfer failed")
	}
	return Result{}, fmt.Errorf("download: all %d URL(s) failed: %w", len(req.URLs), ts.lastErr)
}

// attemptOnce performs one HTTP attempt against url, updating ts. It returns
// (result, outcome, fatalError).
func (c *Client) attemptOnce(ctx context.Context, ts *transferState, rawURL string) (Result, outcome, error) {
	ts.attempts++
	ts.emit(ProgressEvent{
		Phase:       PhaseProbing,
		URL:         RedactURL(rawURL),
		ResumedFrom: ts.offset,
		TotalBytes:  ts.req.ExpectedSize,
	})

	header := http.Header{}
	if ts.offset > 0 {
		header.Set("Range", fmt.Sprintf("bytes=%d-", ts.offset))
	}
	resp, err := c.Do(ctx, http.MethodGet, rawURL, header)
	if err != nil {
		ts.lastErr = err
		if ctx.Err() != nil {
			return Result{}, outcomeFatal, ctx.Err()
		}
		// Mid-stream reset or connect failure: the bytes already written to
		// the .partial remain valid, so refresh the offset from disk.
		ts.offset = partialSize(ts.partial)
		return Result{}, outcomeRetry, nil
	}
	defer func() { _ = resp.Body.Close() }()

	switch {
	case resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusPartialContent:
		truncate := false
		claimed := int64(-1)
		// Recipe assets often pin only a digest. HTTP sizes are display
		// hints only and never replace the trusted verification inputs.
		progressTotal := ts.req.ExpectedSize
		if resp.StatusCode == http.StatusPartialContent {
			cr, perr := parseContentRange(resp.Header.Get("Content-Range"))
			if perr != nil {
				ts.lastErr = fmt.Errorf("download: %s: malformed Content-Range %q: %w", RedactURL(rawURL), resp.Header.Get("Content-Range"), perr)
				return Result{}, outcomeNextMirror, nil
			}
			if cr.start != ts.offset {
				ts.lastErr = fmt.Errorf("download: %s: Content-Range start %d does not match resume offset %d", RedactURL(rawURL), cr.start, ts.offset)
				return Result{}, outcomeNextMirror, nil
			}
			if cr.end < cr.start {
				ts.lastErr = fmt.Errorf("download: %s: Content-Range end %d precedes start %d", RedactURL(rawURL), cr.end, cr.start)
				return Result{}, outcomeNextMirror, nil
			}
			if ts.req.ExpectedSize > 0 && cr.total != ts.req.ExpectedSize {
				ts.lastErr = fmt.Errorf("download: %s: Content-Range total %d does not match expected size %d", RedactURL(rawURL), cr.total, ts.req.ExpectedSize)
				return Result{}, outcomeNextMirror, nil
			}
			if cr.total >= 0 && cr.end >= cr.total {
				ts.lastErr = fmt.Errorf("download: %s: Content-Range end %d exceeds total %d", RedactURL(rawURL), cr.end, cr.total)
				return Result{}, outcomeNextMirror, nil
			}
			claimed = cr.end - cr.start + 1
			if progressTotal <= 0 && cr.total > 0 {
				progressTotal = cr.total
			}
		} else {
			// 200 OK: the server ignored Range — truncate the .partial to 0,
			// reset the resume point and write the full response from byte 0.
			truncate = true
			ts.offset = 0
			ts.resumedFrom = 0
			if ts.req.ExpectedSize > 0 && resp.ContentLength >= 0 && resp.ContentLength != ts.req.ExpectedSize {
				ts.discard()
				return Result{}, outcomeFatal, fmt.Errorf("%w: %s: expected %d bytes, server declared %d", ErrSizeMismatch, RedactURL(rawURL), ts.req.ExpectedSize, resp.ContentLength)
			}
			if resp.ContentLength > 0 {
				claimed = resp.ContentLength
				if progressTotal <= 0 {
					progressTotal = claimed
				}
			}
		}
		if err := streamToFile(ctx, resp, ts.partial, ts.offset, truncate, claimed, rawURL, progressTotal, ts.emit, ts.gate); err != nil {
			if errors.Is(err, ErrSizeMismatch) {
				ts.discard()
				return Result{}, outcomeFatal, err
			}
			ts.lastErr = err
			if ctx.Err() != nil {
				return Result{}, outcomeFatal, ctx.Err()
			}
			ts.offset = partialSize(ts.partial)
			return Result{}, outcomeRetry, nil
		}
		return verifyAndPromote(ctx, ts, rawURL)

	case resp.StatusCode == http.StatusRequestedRangeNotSatisfiable:
		// 416: the stale .partial cannot be resumed — discard it and retry
		// from byte 0.
		_ = os.Remove(ts.partial)
		ts.offset = 0
		ts.resumedFrom = 0
		ts.lastErr = fmt.Errorf("download: %s: 416 Range Not Satisfiable; discarded .partial, restarting from byte 0", RedactURL(rawURL))
		return Result{}, outcomeRetry, nil

	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden:
		// A signed CDN URL likely expired. Re-request the pinned origin URL
		// (URLs[0]) so a fresh signed redirect URL is obtained — but only
		// when the status actually arrived after a cross-origin redirect; a
		// 401/403 from the origin itself is a hard failure.
		if !redirectedCrossOrigin(rawURL, resp) {
			ts.lastErr = fmt.Errorf("download: %s: status %d from the trusted origin", RedactURL(rawURL), resp.StatusCode)
			return Result{}, outcomeNextMirror, nil
		}
		if ts.expiredRetries >= c.maxRetries() {
			ts.lastErr = fmt.Errorf("download: %s: status %d persisted after %d re-resolutions at the pinned origin", RedactURL(rawURL), resp.StatusCode, ts.expiredRetries)
			return Result{}, outcomeNextMirror, nil
		}
		ts.expiredRetries++
		ts.urlOverride = ts.req.URLs[0]
		ts.lastErr = fmt.Errorf("download: %s: status %d (signed URL expired?); re-resolving at the pinned origin", RedactURL(rawURL), resp.StatusCode)
		return Result{}, outcomeRetry, nil

	case retryableStatus(resp.StatusCode):
		ts.lastErr = fmt.Errorf("download: %s: transient status %d", RedactURL(rawURL), resp.StatusCode)
		return Result{}, outcomeRetry, nil

	default:
		ts.lastErr = fmt.Errorf("download: %s: unexpected status %d", RedactURL(rawURL), resp.StatusCode)
		return Result{}, outcomeNextMirror, nil
	}
}

// verifyAndPromote re-reads and SHA-256 hashes the ENTIRE .partial file from
// byte 0 (covering both resumed and newly downloaded bytes), verifies exact
// size and digest, and checks ownership before promotion or discard.
func verifyAndPromote(ctx context.Context, ts *transferState, rawURL string) (Result, outcome, error) {
	// A complete recovered shard can enter verification without passing
	// through the HTTP attempt loop, including while its pull is paused.
	if ts.gate != nil {
		if err := ts.gate(); err != nil {
			return Result{}, outcomeFatal, err
		}
	}
	f, err := os.Open(ts.partial)
	if err != nil {
		ts.lastErr = fmt.Errorf("download: open %s for verification: %w", ts.partial, err)
		return Result{}, outcomeRetry, nil
	}
	defer func() { _ = f.Close() }()
	original, err := f.Stat()
	if err != nil {
		ts.lastErr = fmt.Errorf("download: stat %s: %w", ts.partial, err)
		return Result{}, outcomeRetry, nil
	}
	sizeNow := original.Size()
	progressTotal := ts.req.ExpectedSize
	if progressTotal <= 0 {
		progressTotal = sizeNow
	}
	ts.emit(ProgressEvent{
		Phase:            PhaseVerifying,
		URL:              RedactURL(rawURL),
		BytesTransferred: sizeNow,
		ResumedFrom:      ts.resumedFrom,
		TotalBytes:       progressTotal,
	})

	hash, size, err := hashOpenFileCtx(ctx, f, ts.gate)
	if err != nil {
		if ctx.Err() != nil {
			return Result{}, outcomeFatal, ctx.Err()
		}
		ts.lastErr = fmt.Errorf("download: hash %s: %w", ts.partial, err)
		return Result{}, outcomeRetry, nil
	}
	if err := f.Sync(); err != nil {
		ts.lastErr = fmt.Errorf("download: fsync %s: %w", ts.partial, err)
		return Result{}, outcomeRetry, nil
	}
	// Never promote, discard or retry over another writer's replacement.
	current, err := os.Lstat(ts.partial)
	if err != nil {
		return Result{}, outcomeFatal, fmt.Errorf("download: recheck %s: %w", ts.partial, err)
	}
	if !fileidentity.SameRegularFile(original, current) {
		return Result{}, outcomeFatal, fmt.Errorf("download: %s changed during verification", ts.partial)
	}
	if ts.req.ExpectedSize > 0 && size != ts.req.ExpectedSize {
		ts.discard()
		err = fmt.Errorf("%w: %s: expected %d bytes, got %d", ErrSizeMismatch, RedactURL(rawURL), ts.req.ExpectedSize, size)
		ts.lastErr = err
		return Result{}, outcomeFatal, err
	}
	if ts.expectedSHA != "" && hash != ts.expectedSHA {
		ts.discard()
		err = fmt.Errorf("%w: %s: expected %s, got %s", ErrDigestMismatch, RedactURL(rawURL), ts.expectedSHA, hash)
		ts.lastErr = err
		return Result{}, outcomeFatal, err
	}
	promoted, err := promoteFile(f, ts.dest)
	if err != nil {
		ts.lastErr = err
		return Result{}, outcomeRetry, nil
	}
	if ts.bookkeepingPath != "" {
		_ = os.Remove(ts.bookkeepingPath)
	}
	ts.emit(ProgressEvent{
		Phase:            PhaseComplete,
		URL:              RedactURL(rawURL),
		BytesTransferred: size,
		ResumedFrom:      ts.resumedFrom,
		TotalBytes:       progressTotal,
	})
	return Result{
		DestPath:     ts.dest,
		PromotedFile: promoted,
		SHA256:       hash,
		Size:         size,
		ResumedFrom:  ts.resumedFrom,
		Attempts:     ts.attempts,
		SourceURL:    RedactURL(rawURL),
	}, outcomeDone, nil
}

// streamToFile copies the response body into the .partial file. For a 206 it
// appends at offset (after truncating any bytes beyond offset); for a 200 it
// writes from byte 0. When claimed >= 0 the exact number of body bytes is
// enforced. Short streams can retry, oversized streams are discarded.
// Progress is throttled. The optional
// gate blocks between chunk writes while the transfer is paused (Tracker);
// a gate error aborts the attempt — the bytes already written to the
// .partial remain valid for the resume.
func streamToFile(ctx context.Context, resp *http.Response, partialPath string, offset int64, truncate bool, claimed int64, rawURL string, totalBytes int64, emit func(ProgressEvent), gate func() error) error {
	flags := os.O_WRONLY | os.O_CREATE
	if truncate {
		flags |= os.O_TRUNC
	}
	f, err := os.OpenFile(partialPath, flags, 0o644)
	if err != nil {
		return fmt.Errorf("download: open partial file %s: %w", partialPath, err)
	}
	defer func() { _ = f.Close() }()
	if !truncate {
		// The .partial must hold exactly the resumed prefix before appending.
		if err := f.Truncate(offset); err != nil {
			return fmt.Errorf("download: truncate %s: %w", partialPath, err)
		}
		if _, err := f.Seek(offset, io.SeekStart); err != nil {
			return fmt.Errorf("download: seek %s: %w", partialPath, err)
		}
	}

	redacted := RedactURL(rawURL)
	lastEmit := int64(-progressEmitInterval) // force an emit on the first chunk
	var written int64
	bufp := transferBufPool.Get().(*[]byte)
	defer transferBufPool.Put(bufp)
	buf := *bufp
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		if gate != nil {
			if err := gate(); err != nil {
				return err
			}
		}
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			// A pause may have arrived during a blocking network read.
			if gate != nil {
				if err := gate(); err != nil {
					return err
				}
			}
			// Bound disk use even when the response is chunked or a range
			// contains more bytes than its declared segment.
			if (totalBytes > 0 && int64(n) > totalBytes-offset-written) || (claimed >= 0 && int64(n) > claimed-written) {
				return fmt.Errorf("%w: %s: response exceeds declared size", ErrSizeMismatch, redacted)
			}
			if _, werr := f.Write(buf[:n]); werr != nil {
				return fmt.Errorf("download: write %s: %w", partialPath, werr)
			}
			written += int64(n)
			if written-lastEmit >= progressEmitInterval {
				lastEmit = written
				emit(ProgressEvent{
					Phase:            PhaseDownloading,
					URL:              redacted,
					BytesTransferred: offset + written,
					ResumedFrom:      offset,
					TotalBytes:       totalBytes,
				})
			}
		}
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				break
			}
			return fmt.Errorf("download: read response body from %s: %w", redacted, rerr)
		}
	}
	if claimed >= 0 && written != claimed {
		return fmt.Errorf("download: %s: response declared %d bytes but the stream carried %d", redacted, claimed, written)
	}
	emit(ProgressEvent{
		Phase:            PhaseDownloading,
		URL:              redacted,
		BytesTransferred: offset + written,
		ResumedFrom:      offset,
		TotalBytes:       totalBytes,
	})
	return nil
}

// resolveResume decides the resume offset for an existing .partial. It
// returns the offset when the recorded identity matches the current
// expectation exactly (ExpectedSHA256, and ExpectedSize when known) and the
// partial is no larger than ExpectedSize; otherwise it discards the
// stale .partial and returns 0.
func resolveResume(req Request, dest, partialPath, expectedSHA string) (int64, error) {
	fi, err := os.Lstat(partialPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return 0, nil
		}
		return 0, fmt.Errorf("download: stat %s: %w", partialPath, err)
	}
	if !fi.Mode().IsRegular() {
		return 0, fmt.Errorf("download: partial %s is not a regular file", partialPath)
	}
	offset := fi.Size()
	if offset == 0 {
		return 0, nil
	}
	// Resume requires a known identity AND a known total at least this large.
	if req.BookkeepingDir == "" || expectedSHA == "" || req.ExpectedSize <= 0 || offset > req.ExpectedSize {
		if err := os.Remove(partialPath); err != nil && !errors.Is(err, os.ErrNotExist) {
			return 0, fmt.Errorf("download: discard stale partial %s: %w", partialPath, err)
		}
		return 0, nil
	}
	bk, err := readBookkeeping(req.BookkeepingDir, dest)
	if err != nil || bk.ExpectedSHA256 != expectedSHA || bk.ExpectedSize != req.ExpectedSize || bk.DestPath != dest {
		if err := os.Remove(partialPath); err != nil && !errors.Is(err, os.ErrNotExist) {
			return 0, fmt.Errorf("download: discard stale partial %s: %w", partialPath, err)
		}
		return 0, nil
	}
	return offset, nil
}

// validateRequest enforces the pre-flight rules BEFORE any network request:
// at least one URL, HTTPS-only URLs (loopback HTTP only with explicit
// allowance), a destination path, and — when RequireSHA256 is set — a
// well-formed trusted expected SHA-256.
func (c *Client) validateRequest(req Request) error {
	if len(req.URLs) == 0 {
		return errors.New("download: at least one URL is required")
	}
	for _, raw := range req.URLs {
		u, err := url.Parse(raw)
		if err != nil {
			return fmt.Errorf("download: invalid URL %s", RedactURL(raw))
		}
		if err := c.validateURL(u); err != nil {
			return err
		}
	}
	if req.DestPath == "" {
		return errors.New("download: DestPath is required")
	}
	if req.RequireSHA256 {
		digest := strings.ToLower(strings.TrimSpace(req.ExpectedSHA256))
		if digest == "" || !isHexN(digest, 64) {
			return fmt.Errorf("%w: RequireSHA256 is set but ExpectedSHA256 is not a 64-character lowercase hex digest", ErrMissingExpectedDigest)
		}
	}
	return nil
}

// redirectedCrossOrigin reports whether the response arrived after a redirect
// to a different origin than the requested URL.
func redirectedCrossOrigin(requestedURL string, resp *http.Response) bool {
	if resp.Request == nil || resp.Request.URL == nil {
		return false
	}
	u, err := url.Parse(requestedURL)
	if err != nil {
		return false
	}
	return origin(resp.Request.URL) != origin(u)
}

// hashOpenFileCtx SHA-256 hashes the entire newly opened file with a
// 256 KiB read buffer while checking cancellation and pause between chunks, and
// returns the lowercase hex digest and the exact byte count.
func hashOpenFileCtx(ctx context.Context, f *os.File, gate func() error) (string, int64, error) {
	h := sha256.New()
	bufp := transferBufPool.Get().(*[]byte)
	defer transferBufPool.Put(bufp)
	buf := *bufp
	var total int64
	for {
		if err := ctx.Err(); err != nil {
			return "", 0, err
		}
		if gate != nil {
			if err := gate(); err != nil {
				return "", 0, err
			}
		}
		n, rerr := f.Read(buf)
		if n > 0 {
			_, _ = h.Write(buf[:n])
			total += int64(n)
		}
		if rerr != nil {
			if errors.Is(rerr, io.EOF) {
				break
			}
			return "", 0, rerr
		}
	}
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return hex.EncodeToString(sum[:]), total, nil
}

// promoteFile renames the verified, synced partial and syncs its parent.
func promoteFile(f *os.File, dest string) (os.FileInfo, error) {
	partialPath := f.Name()
	if err := os.Rename(partialPath, dest); err != nil {
		return nil, fmt.Errorf("download: rename %s -> %s: %w", partialPath, dest, err)
	}
	// Renaming changes ctime. Take the snapshot afterwards, still using the
	// descriptor that was hashed. Without this identity the model store
	// can neither publish the download nor remove it as a duplicate.
	promoted, _ := f.Stat()
	dir := filepath.Dir(dest)
	d, err := os.Open(dir)
	if err != nil {
		return nil, fmt.Errorf("download: open dir %s for fsync: %w", dir, err)
	}
	if err := d.Sync(); err != nil {
		_ = d.Close()
		return nil, fmt.Errorf("download: fsync dir %s: %w", dir, err)
	}
	if err := d.Close(); err != nil {
		return nil, fmt.Errorf("download: close dir %s: %w", dir, err)
	}
	return promoted, nil
}

// bookkeepingPath returns the bookkeeping file for dest under dir, keyed by
// the SHA-256 hash of the cleaned destination path.
func bookkeepingPath(dir, dest string) string {
	sum := sha256.Sum256([]byte(dest))
	return filepath.Join(dir, hex.EncodeToString(sum[:])+".json")
}

// readBookkeeping reads and decodes the bookkeeping file for dest.
func readBookkeeping(dir, dest string) (bookkeeping, error) {
	var bk bookkeeping
	data, err := os.ReadFile(bookkeepingPath(dir, dest))
	if err != nil {
		return bk, err
	}
	if err := json.Unmarshal(data, &bk); err != nil {
		return bk, fmt.Errorf("download: decode bookkeeping %s: %w", bookkeepingPath(dir, dest), err)
	}
	return bk, nil
}

// writeJSONFile atomically writes v as JSON to path: sibling temp file in the
// same directory, fsync, rename over the target, fsync the directory.
func writeJSONFile(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("download: marshal bookkeeping: %w", err)
	}
	data = append(data, '\n')
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("download: create dir %s: %w", dir, err)
	}
	f, err := os.CreateTemp(dir, filepath.Base(path)+".tmp.*")
	if err != nil {
		return fmt.Errorf("download: create temp bookkeeping file: %w", err)
	}
	tmpPath := f.Name()
	err = func() error {
		if _, err := f.Write(data); err != nil {
			return fmt.Errorf("download: write temp bookkeeping file: %w", err)
		}
		if err := f.Sync(); err != nil {
			return fmt.Errorf("download: fsync temp bookkeeping file: %w", err)
		}
		return f.Close()
	}()
	if err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return fmt.Errorf("download: rename bookkeeping temp -> %s: %w", path, err)
	}
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("download: open dir %s for fsync: %w", dir, err)
	}
	if err := d.Sync(); err != nil {
		_ = d.Close()
		return fmt.Errorf("download: fsync dir %s: %w", dir, err)
	}
	if err := d.Close(); err != nil {
		return fmt.Errorf("download: close dir %s: %w", dir, err)
	}
	return nil
}

// contentRange is a parsed Content-Range header value.
type contentRange struct {
	start int64
	end   int64
	total int64 // -1 when the server reported "*"
}

// parseContentRange parses "bytes <start>-<end>/<total>" (total may be "*").
func parseContentRange(v string) (contentRange, error) {
	v = strings.TrimSpace(v)
	const prefix = "bytes "
	if len(v) <= len(prefix) || !strings.EqualFold(v[:len(prefix)], prefix) {
		return contentRange{}, errors.New(`missing "bytes " unit prefix`)
	}
	rest := v[len(prefix):]
	slash := strings.IndexByte(rest, '/')
	if slash < 0 {
		return contentRange{}, errors.New(`missing "/" separator`)
	}
	spanPart, totalPart := rest[:slash], strings.TrimSpace(rest[slash+1:])
	hyphen := strings.IndexByte(spanPart, '-')
	if hyphen < 0 {
		return contentRange{}, errors.New(`missing "-" in byte range`)
	}
	startStr, endStr := strings.TrimSpace(spanPart[:hyphen]), strings.TrimSpace(spanPart[hyphen+1:])
	start, err := strconv.ParseInt(startStr, 10, 64)
	if err != nil {
		return contentRange{}, fmt.Errorf("invalid range start %q", startStr)
	}
	end, err := strconv.ParseInt(endStr, 10, 64)
	if err != nil {
		return contentRange{}, fmt.Errorf("invalid range end %q", endStr)
	}
	total := int64(-1)
	if totalPart != "*" {
		total, err = strconv.ParseInt(totalPart, 10, 64)
		if err != nil {
			return contentRange{}, fmt.Errorf("invalid total %q", totalPart)
		}
	}
	return contentRange{start: start, end: end, total: total}, nil
}

// partialSize returns the current size of path, or 0 when it does not exist.
func partialSize(path string) int64 {
	fi, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return fi.Size()
}
