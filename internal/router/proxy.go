package router

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
)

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
func (rt *Router) proxyTo(w http.ResponseWriter, r *http.Request, lease *Lease, body []byte) {
	target, err := url.Parse(lease.Endpoint())
	if err != nil || target.Scheme == "" || target.Host == "" {
		WriteOpenAIError(w, http.StatusBadGateway, errTypeServer, "upstream_error", "",
			"resident engine endpoint is not reachable")
		return
	}

	outReq := r.Clone(r.Context())
	outReq.RequestURI = ""
	outReq.Body = io.NopCloser(bytes.NewReader(body))
	outReq.ContentLength = int64(len(body))

	proxy := &httputil.ReverseProxy{
		// FlushInterval -1: unbuffered SSE streaming — every engine flush
		// reaches the client immediately.
		FlushInterval: -1,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.Host = target.Host
			// Never forward client auth to the engine.
			pr.Out.Header.Del("Authorization")
		},
		ErrorHandler: func(rw http.ResponseWriter, _ *http.Request, err error) {
			// Reached only when the failure happened before any response
			// byte was written (mid-stream failures terminate the stream
			// without replay).
			WriteOpenAIError(rw, http.StatusBadGateway, errTypeServer, "upstream_error", "",
				"engine request failed: "+err.Error())
		},
	}
	proxy.ServeHTTP(w, outReq)
}
