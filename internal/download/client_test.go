package download

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

// headerRecorder stores header values observed by test handlers without data
// races (handlers run on their own goroutines).
type headerRecorder struct {
	mu     sync.Mutex
	auths  []string
	ranges []string
}

func (r *headerRecorder) addAuth(v string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.auths = append(r.auths, v)
}

func (r *headerRecorder) addRange(v string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ranges = append(r.ranges, v)
}

func (r *headerRecorder) authHeaders() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.auths...)
}

func (r *headerRecorder) rangeHeaders() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.ranges...)
}

func TestClientCrossOriginRedirectStripsAuthorization(t *testing.T) {
	t.Parallel()
	var cdnHit atomic.Int64
	var cdnAuth atomic.Value // string
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cdnHit.Add(1)
		cdnAuth.Store(r.Header.Get("Authorization"))
		_, _ = w.Write([]byte("payload"))
	}))
	defer cdn.Close()

	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer test-token" {
			t.Errorf("origin Authorization = %q, want %q", got, "Bearer test-token")
		}
		http.Redirect(w, r, cdn.URL+"/obj?X-Amz-Signature=SECRET", http.StatusFound)
	}))
	defer origin.Close()

	// TrustedOrigin is deliberately unset: it must be derived from the
	// initial request URL.
	c := &Client{Token: "test-token", AllowInsecureLoopback: true}
	resp, err := c.Do(context.Background(), http.MethodGet, origin.URL+"/obj", nil)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if cdnHit.Load() != 1 {
		t.Errorf("CDN hit %d times, want 1", cdnHit.Load())
	}
	if got, _ := cdnAuth.Load().(string); got != "" {
		t.Errorf("CDN received Authorization %q, want it explicitly stripped", got)
	}
}

func TestClientSameOriginRedirectKeepsAuthorization(t *testing.T) {
	t.Parallel()
	var finalAuth atomic.Value // string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/start":
			http.Redirect(w, r, "/final", http.StatusFound)
		case "/final":
			finalAuth.Store(r.Header.Get("Authorization"))
			_, _ = w.Write([]byte("payload"))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	c := &Client{Token: "test-token", AllowInsecureLoopback: true}
	resp, err := c.Do(context.Background(), http.MethodGet, srv.URL+"/start", nil)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got, _ := finalAuth.Load().(string); got != "Bearer test-token" {
		t.Errorf("same-origin redirect Authorization = %q, want it kept", got)
	}
}

func TestClientMaxRedirectsBounded(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/loop", http.StatusFound)
	}))
	defer srv.Close()

	c := &Client{AllowInsecureLoopback: true}
	_, err := c.Do(context.Background(), http.MethodGet, srv.URL+"/loop", nil)
	if err == nil {
		t.Fatal("Do followed redirects forever, want a bounded failure")
	}
	if !strings.Contains(err.Error(), "too many redirects") {
		t.Errorf("error = %v, want a too-many-redirects failure", err)
	}
}

func TestClientRejectsNonHTTPS(t *testing.T) {
	t.Parallel()
	// Strict mode: even loopback plaintext HTTP is refused.
	strict := &Client{}
	_, err := strict.Do(context.Background(), http.MethodGet, "http://127.0.0.1:1/file", nil)
	if err == nil {
		t.Fatal("strict client accepted plaintext HTTP, want refusal")
	}
	if !strings.Contains(err.Error(), "non-HTTPS") {
		t.Errorf("error = %v, want a non-HTTPS refusal", err)
	}

	// AllowInsecureLoopback never permits non-loopback plaintext HTTP.
	loose := &Client{AllowInsecureLoopback: true}
	_, err = loose.Do(context.Background(), http.MethodGet, "http://example.invalid/file", nil)
	if err == nil {
		t.Fatal("client accepted non-loopback plaintext HTTP, want refusal")
	}
	if !strings.Contains(err.Error(), "non-HTTPS") {
		t.Errorf("error = %v, want a non-HTTPS refusal", err)
	}

	// Unsupported schemes are rejected outright.
	_, err = loose.Do(context.Background(), http.MethodGet, "ftp://127.0.0.1/file", nil)
	if err == nil {
		t.Fatal("client accepted ftp scheme, want refusal")
	}
}

func TestClientRedactsSignedURLInErrors(t *testing.T) {
	t.Parallel()
	// A connection failure against a signed URL must not leak the query.
	c := &Client{AllowInsecureLoopback: true}
	// Port 1 on loopback: nothing listens, the connect fails fast.
	_, err := c.Do(context.Background(), http.MethodGet, "http://127.0.0.1:1/obj?X-Amz-Signature=SECRET", nil)
	if err == nil {
		t.Fatal("Do against a dead port succeeded, want an error")
	}
	if strings.Contains(err.Error(), "SECRET") {
		t.Errorf("error leaked the signed query: %v", err)
	}
}
