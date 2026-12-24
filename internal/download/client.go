// Package download implements auth-safe, resumable, integrity-verified HTTP
// transfers (workstream 1D; ARCHITECTURE.md §3 "Pull transaction" steps 2–5
// and §6 "Trust and installation" step 4).
//
// Security rules enforced here:
//
//   - Signed URLs (query strings, fragments, userinfo) are NEVER logged,
//     embedded in error messages, or included in progress events
//     (RedactURL).
//   - The bearer token is sent ONLY to the trusted origin; Authorization is
//     explicitly deleted on ANY cross-origin redirect (ARCHITECTURE.md §3:
//     "Send HF_TOKEN only to the configured trusted origin. Strip
//     Authorization on cross-origin CDN redirects and redact signed URLs").
//   - HTTPS is strictly enforced; plaintext HTTP is allowed only for explicit
//     loopback test servers (AllowInsecureLoopback).
//   - Transfers stage to a sibling .partial file, resume with Range only for
//     the same expected identity, re-hash the ENTIRE file (including resumed
//     bytes) and promote atomically only after size + SHA-256 verification.
package download

import (
	"context"
	"fmt"
	"math/rand/v2"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	// maxRedirects bounds redirect following (shared with the metadata probe).
	maxRedirects = 10
	// defaultMaxRetries is the bounded retry count when MaxRetries is unset.
	defaultMaxRetries = 4
	// defaultBaseBackoff is the initial exponential-backoff delay.
	defaultBaseBackoff = 250 * time.Millisecond
	// defaultMaxBackoff caps the exponential-backoff delay.
	defaultMaxBackoff = 30 * time.Second
)

// Client performs auth-safe HTTP requests and verified transfers.
//
// Zero values are valid: HTTPClient nil selects a default client with no
// overall timeout (the caller's context governs every request), MaxRetries 0
// selects defaultMaxRetries, BaseBackoff/MaxBackoff 0 select their defaults,
// and AllowInsecureLoopback false enforces HTTPS strictly.
type Client struct {
	// HTTPClient is the underlying HTTP client. The client enforces its own
	// bounded, origin-safe redirect policy on top of it (CheckRedirect is
	// always overridden).
	HTTPClient *http.Client
	// TrustedOrigin is the origin ("scheme://host[:port]") that may receive
	// the Bearer token. When empty, it is derived from the initial request
	// URL of each request.
	TrustedOrigin string
	// Token is the optional HF token, sent as "Authorization: Bearer <token>"
	// ONLY to TrustedOrigin. Never serialize or log it.
	Token string
	// MaxRetries bounds transient-failure retries per URL (default 4).
	// A negative value means no retries.
	MaxRetries int
	// BaseBackoff is the initial retry delay; it doubles per attempt up to
	// MaxBackoff, with full jitter (default 250ms / 30s).
	BaseBackoff time.Duration
	// MaxBackoff caps the retry delay.
	MaxBackoff time.Duration
	// AllowInsecureLoopback permits plaintext HTTP for loopback hosts
	// (127.0.0.1, ::1, localhost) so unit tests can run local fixtures. It
	// never permits non-loopback plaintext HTTP.
	AllowInsecureLoopback bool
	// Tracker is the OPTIONAL live transfer registry: when non-nil,
	// Download registers the transfer on start, reports progress phases and
	// byte counts, honors Pause between chunk writes and unregisters on
	// return. A nil Tracker (the default) disables every hook.
	Tracker *Tracker
}

// Transfers returns a snapshot of the live transfer registry (nil when no
// Tracker is attached): the accessor the TUI Downloads tab reads.
func (c *Client) Transfers() []TransferInfo {
	if c == nil || c.Tracker == nil {
		return nil
	}
	return c.Tracker.Snapshot()
}

// Do issues a request for rawURL with the additional header set, enforcing
// the HTTPS policy, the bounded redirect limit and the origin-safe
// Authorization policy. Every returned error carries only redacted URLs.
func (c *Client) Do(ctx context.Context, method, rawURL string, header http.Header) (*http.Response, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		// The parse error itself embeds the raw URL; never wrap it.
		return nil, fmt.Errorf("download: invalid URL %s", RedactURL(rawURL))
	}
	if err := c.validateURL(u); err != nil {
		return nil, err
	}
	trusted, err := c.trustedOriginFor(u)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, method, u.String(), nil)
	if err != nil {
		return nil, fmt.Errorf("download: build request %s: %w", RedactURL(rawURL), err)
	}
	for k, vs := range header {
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	if c.Token != "" && origin(u) == trusted {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	resp, err := c.effectiveClient(trusted).Do(req)
	if err != nil {
		return nil, fmt.Errorf("download: %s %s: %w", method, RedactURL(rawURL), redactURLError(err))
	}
	return resp, nil
}

// defaultDownloadTransport is shared by download.Clients when HTTPClient is
// nil: it leaves overall body streaming unbounded (for multi-GB models) while
// bounding TCP dial, TLS handshake, and response-header stalls so a hung CDN
// socket fails cleanly instead of blocking indefinitely.
var defaultDownloadTransport = &http.Transport{
	Proxy: http.ProxyFromEnvironment,
	DialContext: (&net.Dialer{
		Timeout:   30 * time.Second,
		KeepAlive: 30 * time.Second,
	}).DialContext,
	ForceAttemptHTTP2:     true,
	MaxIdleConns:          64,
	MaxIdleConnsPerHost:   16,
	IdleConnTimeout:       90 * time.Second,
	TLSHandshakeTimeout:   15 * time.Second,
	ResponseHeaderTimeout: 30 * time.Second,
	ExpectContinueTimeout: 1 * time.Second,
}

// baseClient returns a copy so probes and downloads can set different redirect
// policies while sharing the same transport.
func (c *Client) baseClient() http.Client {
	if c.HTTPClient != nil {
		return *c.HTTPClient
	}
	return http.Client{Transport: defaultDownloadTransport}
}

// effectiveClient returns a shallow copy of the configured HTTP client with
// the mandatory redirect policy enforced: bounded redirect count, HTTPS
// enforcement on every hop, and explicit Authorization handling per origin.
func (c *Client) effectiveClient(trusted string) *http.Client {
	cc := c.baseClient()
	cc.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= maxRedirects {
			return fmt.Errorf("download: too many redirects (> %d)", maxRedirects)
		}
		if err := c.validateURL(req.URL); err != nil {
			return err
		}
		if c.Token != "" && origin(req.URL) == trusted {
			req.Header.Set("Authorization", "Bearer "+c.Token)
		} else {
			// Belt-and-braces on top of net/http's own cross-domain
			// stripping: explicitly delete the bearer token on ANY
			// cross-origin redirect.
			req.Header.Del("Authorization")
		}
		return nil
	}
	return &cc
}

// trustedOriginFor resolves the effective trusted origin for a request URL:
// the configured TrustedOrigin when set, otherwise the URL's own origin.
func (c *Client) trustedOriginFor(u *url.URL) (string, error) {
	if c.TrustedOrigin == "" {
		return origin(u), nil
	}
	tu, err := url.Parse(c.TrustedOrigin)
	if err != nil || tu.Host == "" || (tu.Scheme != "https" && tu.Scheme != "http") {
		return "", fmt.Errorf("download: invalid TrustedOrigin %q", RedactURL(c.TrustedOrigin))
	}
	return origin(tu), nil
}

// validateURL enforces the transport policy: HTTPS only, except plaintext
// HTTP to a loopback host when AllowInsecureLoopback is explicitly enabled.
func (c *Client) validateURL(u *url.URL) error {
	if u.Host == "" {
		return fmt.Errorf("download: URL has no host: %s", RedactURL(u.String()))
	}
	switch u.Scheme {
	case "https":
		return nil
	case "http":
		if c.AllowInsecureLoopback && isLoopbackHost(u.Hostname()) {
			return nil
		}
		return fmt.Errorf("download: refusing non-HTTPS URL %s (HTTPS is mandatory; AllowInsecureLoopback permits loopback test servers only)", RedactURL(u.String()))
	default:
		return fmt.Errorf("download: unsupported URL scheme %q in %s", u.Scheme, RedactURL(u.String()))
	}
}

// origin normalizes a URL to "scheme://host:port" with the scheme's default
// port filled in (443 for https, 80 for http), lowercased, IPv6 bracketed.
func origin(u *url.URL) string {
	host := strings.ToLower(u.Hostname())
	port := u.Port()
	if port == "" {
		switch u.Scheme {
		case "https":
			port = "443"
		case "http":
			port = "80"
		}
	}
	return u.Scheme + "://" + net.JoinHostPort(host, port)
}

// isLoopbackHost reports whether host is a loopback address.
func isLoopbackHost(host string) bool {
	switch host {
	case "127.0.0.1", "::1", "localhost":
		return true
	}
	return false
}

// retryableStatus reports whether an HTTP status code warrants a bounded
// retry: 408, 429 and any 5xx.
func retryableStatus(code int) bool {
	switch code {
	case http.StatusRequestTimeout, http.StatusTooManyRequests:
		return true
	}
	return code >= 500 && code <= 599
}

// maxRetries returns the effective retry bound (default 4 when unset; a
// negative value means no retries).
func (c *Client) maxRetries() int {
	if c.MaxRetries < 0 {
		return 0
	}
	if c.MaxRetries == 0 {
		return defaultMaxRetries
	}
	return c.MaxRetries
}

// backoffDelay returns the bounded exponential-backoff delay for an attempt
// index, with full jitter (uniform in [0, cap]).
func (c *Client) backoffDelay(attempt int) time.Duration {
	base := c.BaseBackoff
	if base <= 0 {
		base = defaultBaseBackoff
	}
	maxDelay := c.MaxBackoff
	if maxDelay <= 0 {
		maxDelay = defaultMaxBackoff
	}
	d := base
	for i := 0; i < attempt && d < maxDelay; i++ {
		d *= 2
	}
	if d > maxDelay {
		d = maxDelay
	}
	if d <= 0 {
		return 0
	}
	return time.Duration(rand.Int64N(int64(d) + 1))
}

// sleep waits for the bounded backoff delay for the given attempt, honoring
// ctx.Done() immediately.
func (c *Client) sleep(ctx context.Context, attempt int) error {
	d := c.backoffDelay(attempt)
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
