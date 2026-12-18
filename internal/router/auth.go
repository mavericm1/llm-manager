package router

import (
	"crypto/subtle"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strings"
)

// ErrBindPolicyRejected marks a bind address that violates the router bind
// policy: a non-loopback host without a bearer API key (ARCHITECTURE.md §9:
// "require authentication for LAN binding").
var ErrBindPolicyRejected = errors.New("router: bind policy violation")

// IsLoopbackHost reports whether host designates the loopback interface:
// "localhost", an IPv4 127.0.0.0/8 address, the IPv6 "::1" address, or any
// other IP the net stack classifies as loopback. A trailing port is
// accepted and ignored.
func IsLoopbackHost(host string) bool {
	h := strings.TrimSpace(host)
	if h == "" {
		return false
	}
	// Accept "host:port" forms; a bare IPv6 literal without brackets is
	// handled by the ParseIP fallback below.
	if stripped, _, err := net.SplitHostPort(h); err == nil {
		h = stripped
	}
	h = strings.Trim(h, "[]") // "[::1]" form
	if strings.EqualFold(h, "localhost") {
		return true
	}
	if ip := net.ParseIP(h); ip != nil {
		return ip.IsLoopback()
	}
	return false
}

// ValidateBindPolicy enforces the ARCHITECTURE.md §9 bind policy: binding to
// loopback is always allowed; any non-loopback host (0.0.0.0, a LAN IP, a
// public name) REQUIRES a non-empty bearer API key. It returns
// ErrBindPolicyRejected (wrapped) when the policy is violated.
func ValidateBindPolicy(host, apiKey string) error {
	if IsLoopbackHost(host) {
		return nil
	}
	if strings.TrimSpace(apiKey) == "" {
		return fmt.Errorf("%w: refusing to bind %q: non-loopback binds require a bearer API key (set --api-key or the router APIKey config)", ErrBindPolicyRejected, host)
	}
	return nil
}

// requireBearerAuth wraps a handler protecting the /v1/* routes with bearer
// authentication when an API key is configured (ARCHITECTURE.md §9: "Support
// an optional bearer API key ... require authentication for LAN binding.
// Protect model and inference routes"). With no API key configured the
// handler is passed through (loopback-only by bind policy). The comparison
// is constant-time (crypto/subtle) and the key is never logged.
func (rt *Router) requireBearerAuth(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if rt.apiKey == "" {
			next.ServeHTTP(w, r)
			return
		}
		header := r.Header.Get("Authorization")
		const prefix = "Bearer "
		if !strings.HasPrefix(header, prefix) {
			WriteOpenAIError(w, http.StatusUnauthorized, errTypeAuth, "missing_api_key", "",
				"missing bearer token: provide \"Authorization: Bearer <key>\"")
			return
		}
		provided := strings.TrimSpace(strings.TrimPrefix(header, prefix))
		if subtle.ConstantTimeCompare([]byte(provided), []byte(rt.apiKey)) != 1 {
			WriteOpenAIError(w, http.StatusUnauthorized, errTypeAuth, "invalid_api_key", "",
				"invalid bearer token")
			return
		}
		next.ServeHTTP(w, r)
	})
}
