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
		return fmt.Errorf("warning: %w: refusing to bind %q: non-loopback binds require a bearer API key (set LLMMGR_API_KEY or credentials.toml)", ErrBindPolicyRejected, host)
	}
	return nil
}

// Only Anthropic routes permit x-api-key as an alternative to Bearer.
func (rt *Router) requireBearerAuth(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if rt.authorized(inferenceRoute{}, w, r) {
			next.ServeHTTP(w, r)
		}
	})
}

func (rt *Router) authorized(route inferenceRoute, w http.ResponseWriter, r *http.Request) bool {
	auth, keys := r.Header.Values("Authorization"), r.Header.Values("X-Api-Key")
	if len(auth) > 1 || len(keys) > 1 || (len(auth) > 0 && len(keys) > 0) {
		route.writeError(w, http.StatusUnauthorized, errTypeAuth, "invalid_api_key", "", "provide only one credential")
		return false
	}
	if len(auth) == 0 && len(keys) == 0 {
		if rt.apiKey == "" {
			return true
		}
		msg := "provide Authorization: Bearer <key>"
		if route.anthropic() {
			msg += " or x-api-key"
		}
		route.writeError(w, http.StatusUnauthorized, errTypeAuth, "missing_api_key", "", msg)
		return false
	}
	// Preserve unauthenticated legacy loopback endpoints. On native routes
	// validate the syntax of supplied credentials even when the key is optional.
	if rt.apiKey == "" && route.api == 0 {
		return true
	}
	var token string
	switch {
	case len(auth) == 1 && strings.HasPrefix(auth[0], "Bearer "):
		token = strings.TrimSpace(strings.TrimPrefix(auth[0], "Bearer "))
	case route.anthropic() && len(keys) == 1:
		token = keys[0]
	}
	if token == "" || strings.ContainsAny(token, ", \t") || (rt.apiKey != "" && subtle.ConstantTimeCompare([]byte(token), []byte(rt.apiKey)) != 1) {
		route.writeError(w, http.StatusUnauthorized, errTypeAuth, "invalid_api_key", "", "invalid router credential")
		return false
	}
	return true
}
