package router

import (
	"context"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"time"
)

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
func (rt *Router) proxyTo(route inferenceRoute, w http.ResponseWriter, r *http.Request, lease *Lease, body io.Reader, contentLength int64, releaseBody func(), modify func(*http.Response) error) {
	target, err := url.Parse(lease.Endpoint())
	if err != nil || target.Scheme == "" || target.Host == "" {
		route.writeError(w, http.StatusBadGateway, errTypeServer, "upstream_error", "",
			"resident engine endpoint is not reachable")
		return
	}

	outReq := r.WithContext(r.Context())
	outReq.RequestURI = ""
	outReq.Trailer = nil
	outReq.TransferEncoding = nil
	outReq.URL = &url.URL{Path: route.path}
	// Only the original protocols forward query parameters. Autoload is
	// consumed by the scheduler, never by the resident engine.
	if route.endpoint != "" || route.api&AllNativeAPIs != 0 {
		outReq.URL.RawQuery = r.URL.RawQuery
	}
	// Remove client credentials, forwarding metadata, upgrade requests and
	// hop-by-hop controls before ReverseProxy inspects the request.
	outReq.Header = make(http.Header)
	allowed := []string{"Accept", "Content-Type"}
	if route.anthropic() {
		allowed = append(allowed, "Anthropic-Version", "Anthropic-Beta")
	}
	for _, key := range allowed {
		for _, v := range r.Header.Values(key) {
			outReq.Header.Add(key, v)
		}
	}
	outReq.Body = &releaseOnCloseBody{r: body, release: releaseBody}
	outReq.ContentLength = contentLength

	proxy := &httputil.ReverseProxy{
		Transport: rt.transport,
		// FlushInterval -1: unbuffered SSE streaming — every engine flush
		// reaches the client immediately.
		FlushInterval: -1,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.Host = target.Host
		},
		ErrorLog: log.New(io.Discard, "", 0), // transport errors can contain private URLs
		ModifyResponse: func(resp *http.Response) error {
			resp.Header.Del("Set-Cookie")
			resp.Header.Del("Location")
			if route.api == Txt2Img || route.api == Img2Img {
				return scrubSDResponse(resp)
			}
			if modify != nil && resp.StatusCode == http.StatusOK {
				return modify(resp)
			}
			return nil
		},
		ErrorHandler: func(rw http.ResponseWriter, req *http.Request, err error) {
			// Client disconnected before response headers arrived: nothing
			// left to write (avoid a misleading 502 error response).
			if errors.Is(err, context.Canceled) || req.Context().Err() != nil {
				return
			}
			// Reached only when the failure happened before any response
			// byte was written (mid-stream failures terminate the stream
			// without replay). Avoid leaking internal loopback addresses.
			route.writeError(rw, http.StatusBadGateway, errTypeServer, "upstream_error", "",
				"resident engine request failed; consult the manager logs for details")
		},
	}
	proxy.ServeHTTP(w, outReq)
}
