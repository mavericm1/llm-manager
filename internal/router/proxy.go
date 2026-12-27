package router

import (
	"context"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptrace"
	"net/http/httputil"
	"net/url"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// proxyDiscardLogger silences ReverseProxy transport errors (which can
// contain private loopback URLs) without allocating a logger per request.
var proxyDiscardLogger = log.New(io.Discard, "", 0)

// proxyBufferPool implements httputil.BufferPool using a sync.Pool of
// 32 KiB slices so ReverseProxy does not allocate a fresh 32 KiB copy
// buffer on every proxied inference request.
type proxyBufferPool struct {
	pool sync.Pool
}

var sharedProxyBufPool httputil.BufferPool = &proxyBufferPool{
	pool: sync.Pool{
		New: func() any {
			b := make([]byte, 32<<10)
			return &b
		},
	},
}

func (p *proxyBufferPool) Get() []byte {
	return *(p.pool.Get().(*[]byte))
}

func (p *proxyBufferPool) Put(b []byte) {
	if cap(b) == 32<<10 {
		b = b[:32<<10]
		p.pool.Put(&b)
	}
}

func copyHeaderValues(dst, src http.Header, key string) {
	if vals := src.Values(key); len(vals) > 0 {
		cp := make([]string, len(vals))
		copy(cp, vals)
		dst[key] = cp
	}
}

// newProxyTransport builds a dedicated loopback HTTP transport shared across
// proxied engine requests: generous per-host idle connection pooling avoids
// ephemeral port churn under concurrent traffic, and DisableCompression avoids
// wasted CPU on local loopback JSON/SSE streams.
func newProxyTransport() *http.Transport {
	return &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 64,
		IdleConnTimeout:     90 * time.Second,
		DisableCompression:  true,
	}
}

// clusterHeaderTimeout bounds how long the master waits for a worker to return
// response headers (including cold load and prompt processing) without capping
// subsequent SSE streaming duration.
func (rt *Router) clusterHeaderTimeout() time.Duration {
	load := rt.sched.cfg.LoadTimeout
	if load <= 0 {
		load = DefaultLoadTimeout
	}
	return load + min(load, 10*time.Second)
}

// releaseOnCloseBody wraps an upstream request body reader and invokes release
// as soon as http.Transport closes the request body (immediately after the
// request payload has been transmitted to the local engine), so large vision
// payloads don't pin the BodyLimiter budget throughout multi-minute SSE
// responses.
type releaseOnCloseBody struct {
	r       io.Reader
	release func()
}

func (b *releaseOnCloseBody) Read(p []byte) (int, error) { return b.r.Read(p) }
func (b *releaseOnCloseBody) Close() error {
	if b.release != nil {
		b.release()
	}
	return nil
}

type proxyTarget struct {
	address, session, digest string
	publicID                 string
	worker                   *peer
	resident                 *Lease
	closeAfterStream         bool
}

func connectionClosed(err error) bool {
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.EPIPE)
}

// A single broken connection doesn't establish that the engine died.
// Drain only when the resident's own listener refuses a TCP connection.
// Report a confirmed loss to callers that already sent response headers.
// Never resend the request, probe peers, or act on a client cancellation.
func (t proxyTarget) checkDisconnect(ctx context.Context, host string, err error) bool {
	if t.resident == nil || ctx.Err() != nil {
		return false
	}
	if errors.Is(err, syscall.ECONNREFUSED) {
		t.resident.markUnreachable()
		return true
	}
	return connectionClosed(err) && t.resident.checkListener(ctx, host, probeListener)
}

func probeListener(ctx context.Context, host string) error {
	dialer := net.Dialer{Timeout: 250 * time.Millisecond}
	conn, err := dialer.DialContext(ctx, "tcp", host)
	if err == nil {
		_ = conn.Close()
	}
	return err
}

type listenerCheck struct {
	// Protected by scheduler.mu. A dial covers the disconnects that
	// preceded it. Only a confirmed loss also covers later disconnects.
	started, completed int
	callers            int
	busy               chan struct{}
}

// Serialize dials per resident. Disconnects during an inconclusive or
// successful dial share one fresh check. A canceled caller never supplies
// a result for another lease. Every caller still holds its lease, so the
// final Release will wake the queue after admission resumes.
func (l *Lease) checkListener(ctx context.Context, host string, probe func(context.Context, string) error) bool {
	s := l.s
	s.mu.Lock()
	slot := s.slots[l.key]
	// watchExit removes a reaped slot before closing its exited channel.
	if slot == nil || slot.handle != l.handle || slot.unreachable {
		s.mu.Unlock()
		return ctx.Err() == nil
	}
	if slot.listenerCheck == nil {
		slot.listenerCheck = &listenerCheck{}
	}
	check := slot.listenerCheck
	check.callers++
	defer func() {
		check.callers--
		if check.callers == 0 {
			slot.listenerCheck = nil
		}
		s.mu.Unlock()
	}()
	want := check.started + 1
	for ctx.Err() == nil {
		if s.slots[l.key] != slot || slot.unreachable {
			return true
		}
		if s.closed || slot.state != slotReady || check.completed >= want {
			return false
		}
		if done := check.busy; done != nil {
			s.mu.Unlock()
			select {
			case <-ctx.Done():
			case <-done:
			}
			s.mu.Lock()
			continue
		}
		check.started++
		check.busy = make(chan struct{})
		s.mu.Unlock()
		err := probe(ctx, host)
		s.mu.Lock()
		close(check.busy)
		check.busy = nil
		if ctx.Err() == nil {
			check.completed = check.started
			if s.slots[l.key] == slot && errors.Is(err, syscall.ECONNREFUSED) {
				s.markUnreachableLocked(slot)
			}
		}
	}
	return false
}

func (p *peer) target(id string) proxyTarget {
	publicID := ""
	if p.prefix != "" && p.localID(id) != id {
		publicID = id
	}
	return proxyTarget{
		worker:   p,
		address:  p.address + clusterPath,
		session:  p.session,
		digest:   p.state.Models[id].Digest,
		publicID: publicID,
	}
}

func (t proxyTarget) authorize(h http.Header, c *cluster) {
	if t.session != "" {
		h.Set("Authorization", "Bearer "+t.session)
		h.Set(digestHeader, t.digest)
		if c.origin != "" {
			h.Set(originHeader, c.origin)
		}
	}
}

// proxyTo forwards one bounded request body to the resident engine through
// an unbuffered reverse proxy (ARCHITECTURE.md §9 step 4: "Stream SSE
// without response buffering (FlushInterval = -1); propagate client
// cancellation upstream").
//
// The client request context is propagated directly upstream: a client
// disconnect mid-stream cancels the engine request. The lease is held for
// the ENTIRE lifetime of the stream — ServeHTTP only returns when the
// response completed, errored or the connection broke — and a partially
// generated stream is never replayed on a mid-stream engine failure.
func (rt *Router) proxyTo(route inferenceRoute, w http.ResponseWriter, r *http.Request, dest proxyTarget, body io.Reader, contentLength int64, releaseBody func(), modify func(*http.Response) error) (dialFailed bool) {
	target, err := url.Parse(dest.address)
	if err != nil || target.Scheme == "" || target.Host == "" {
		route.writeError(w, http.StatusBadGateway, errTypeServer, "upstream_error", "",
			"resident engine endpoint is not reachable")
		return
	}

	reqCtx := r.Context()
	var headerTimedOut atomic.Bool
	var timerMu sync.Mutex
	var timerStopped bool
	var headerTimer *time.Timer
	stopHeaderTimer := func() {
		timerMu.Lock()
		timerStopped = true
		if headerTimer != nil {
			headerTimer.Stop()
		}
		timerMu.Unlock()
	}
	if dest.session != "" {
		var cancel context.CancelFunc
		reqCtx, cancel = context.WithCancel(reqCtx)
		defer cancel()
		if timeout := rt.clusterHeaderTimeout(); timeout > 0 {
			headerTimer = time.AfterFunc(timeout, func() {
				timerMu.Lock()
				stopped := timerStopped
				if !stopped {
					headerTimedOut.Store(true)
				}
				timerMu.Unlock()
				if !stopped {
					cancel()
				}
			})
			defer stopHeaderTimer()
		}
		// Release the master's body budget as soon as the request payload is
		// written to the worker (post-dial, so retries can no longer happen),
		// and disarm the pre-header timer once the worker begins responding so
		// multi-minute SSE streams are never interrupted.
		reqCtx = httptrace.WithClientTrace(reqCtx, &httptrace.ClientTrace{
			WroteRequest: func(httptrace.WroteRequestInfo) {
				if releaseBody != nil {
					releaseBody()
				}
			},
			GotFirstResponseByte: stopHeaderTimer,
		})
	}

	outReq := r.WithContext(reqCtx)
	outReq.RequestURI = ""
	outReq.Trailer = nil
	outReq.TransferEncoding = nil
	outReq.URL = &url.URL{Path: route.path}
	// Only the original protocols forward query parameters. Autoload is
	// consumed by the scheduler, never by the resident engine.
	if dest.session != "" || route.endpoint != "" || route.api&AllNativeAPIs != 0 {
		outReq.URL.RawQuery = r.URL.RawQuery
	}
	// Remove client credentials, forwarding metadata, upgrade requests and
	// hop-by-hop controls before ReverseProxy inspects the request.
	outReq.Header = make(http.Header, 6)
	copyHeaderValues(outReq.Header, r.Header, "Accept")
	copyHeaderValues(outReq.Header, r.Header, "Content-Type")
	if route.anthropic() {
		copyHeaderValues(outReq.Header, r.Header, "Anthropic-Version")
		copyHeaderValues(outReq.Header, r.Header, "Anthropic-Beta")
	}
	dest.authorize(outReq.Header, rt.cluster)
	// Hold a remote request's body budget across TCP dial so a dial failure can
	// reuse the same bounded bytes on a fallback node; WroteRequest releases it
	// immediately once transmitted.
	if dest.session != "" {
		outReq.Body = io.NopCloser(body)
	} else {
		outReq.Body = &releaseOnCloseBody{r: body, release: releaseBody}
	}
	outReq.ContentLength = contentLength

	var receivedResponse bool
	proxy := &httputil.ReverseProxy{
		Transport: rt.transport,
		// FlushInterval -1: unbuffered SSE streaming — every engine flush
		// reaches the client immediately.
		FlushInterval: -1,
		BufferPool:    sharedProxyBufPool,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.Host = target.Host
			// ReverseProxy clears Close before calling Rewrite. This affects
			// only the engine connection, never the client or forwarding hop.
			pr.Out.Close = dest.closeAfterStream
		},
		ErrorLog: proxyDiscardLogger, // transport errors can contain private URLs
		ModifyResponse: func(resp *http.Response) error {
			receivedResponse = true
			stopHeaderTimer()
			if dest.session != "" && releaseBody != nil {
				releaseBody()
			}
			resp.Header.Del("Set-Cookie")
			resp.Header.Del("Location")
			if dest.session == "" && (route.api == Txt2Img || route.api == Img2Img) {
				if err := scrubSDResponse(resp); err != nil {
					return err
				}
			}
			if modify != nil && resp.StatusCode == http.StatusOK {
				if err := modify(resp); err != nil {
					return err
				}
			}
			if dest.publicID != "" && resp.StatusCode == http.StatusOK {
				return rewritePrefixedResponse(route, resp, dest.publicID)
			}
			return nil
		},
		ErrorHandler: func(rw http.ResponseWriter, req *http.Request, err error) {
			stopHeaderTimer()
			// Client disconnected before response headers arrived: nothing
			// left to write (avoid a misleading 502 error response).
			if r.Context().Err() != nil {
				return
			}
			// Bounded wait for worker response headers expired. Delivery is
			// uncertain, so drop the unresponsive peer and never replay.
			if headerTimedOut.Load() {
				if dest.worker != nil {
					rt.cluster.drop(dest.worker)
				}
				route.writeError(rw, http.StatusGatewayTimeout, errTypeServer, "upstream_timeout", "",
					"serving node timed out before responding")
				return
			}
			message, failedToConnect := dest.proxyFailure(err, receivedResponse)
			// A buffered response can lose its connection in ModifyResponse,
			// after upstream headers but before we send anything to the client.
			dest.checkDisconnect(r.Context(), target.Host, err)
			if dest.worker != nil && !errors.Is(err, context.Canceled) {
				rt.cluster.drop(dest.worker)
				if failedToConnect {
					dialFailed = true
					return
				}
			}
			// The client is still connected. Even an upstream cancellation
			// needs an error response or HTTP defaults to an empty 200.
			route.writeError(rw, http.StatusBadGateway, errTypeServer, "upstream_error", "", message)
		},
	}
	// ReverseProxy aborts a truncated response after headers without
	// calling ErrorHandler. Check before the caller releases its lease.
	var returned bool
	if dest.resident != nil {
		defer func() {
			if !returned && receivedResponse {
				dest.checkDisconnect(r.Context(), target.Host, io.ErrUnexpectedEOF)
			}
		}()
	}
	proxy.ServeHTTP(w, outReq)
	returned = true
	return dialFailed
}

// Never include private addresses or body data in a diagnostic. Only a
// failed TCP dial before delivery permits trying another provider.
func (t proxyTarget) proxyFailure(err error, receivedResponse bool) (message string, failedToConnect bool) {
	source := "resident engine"
	if t.worker != nil {
		source = "serving node"
	}
	var op *net.OpError
	switch {
	case receivedResponse:
		return source + " returned an invalid response", false
	case errors.Is(err, context.Canceled):
		return source + " request was canceled", false
	case errors.As(err, &op) && op.Op == "dial":
		return "could not connect to the " + source, true
	case connectionClosed(err):
		return source + " closed the connection before responding", false
	default:
		return source + " request failed before a response was available", false
	}
}
