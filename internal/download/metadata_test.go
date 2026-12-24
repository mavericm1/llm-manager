package download

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

const (
	// testSHA256 is a valid 64-char lowercase hex SHA-256.
	testSHA256 = "abababababababababababababababababababababababababababababababab"
	// testGitOID is a 40-char Git blob OID — NOT a SHA-256.
	testGitOID = "abcdef0123456789abcdef0123456789abcdef01"
)

func TestNormalizeSHA256Value(t *testing.T) {
	t.Parallel()
	cases := []struct {
		in   string
		want string
	}{
		{`"` + testSHA256 + `"`, testSHA256},
		{`W/"` + testSHA256 + `"`, testSHA256},
		{testSHA256, testSHA256},
		{`  "` + testSHA256 + `"  `, testSHA256},
		// A 40-char Git blob OID is not a SHA-256.
		{`"` + testGitOID + `"`, ""},
		{testGitOID, ""},
		// Generic short / weak / malformed ETags are not SHA-256.
		{`"deadbeef"`, ""},
		{`W/"deadbeef"`, ""},
		{`"ABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABAB"`, ""}, // uppercase rejected
		{strings.Repeat("a", 63), ""},
		{strings.Repeat("a", 65), ""},
		{``, ""},
	}
	for _, tc := range cases {
		if got := normalizeSHA256Value(tc.in); got != tc.want {
			t.Errorf("normalizeSHA256Value(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestProbeMetadataLinkedHeaders(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodHead {
			t.Errorf("method = %s, want HEAD", r.Method)
		}
		w.Header().Set("X-Linked-Etag", `"`+testSHA256+`"`)
		w.Header().Set("X-Linked-Size", "12345")
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := &Client{AllowInsecureLoopback: true}
	meta, err := c.ProbeMetadata(context.Background(), srv.URL+"/org/repo/resolve/commit/model.gguf")
	if err != nil {
		t.Fatalf("ProbeMetadata: %v", err)
	}
	if meta.SHA256 != testSHA256 {
		t.Errorf("SHA256 = %q, want %q", meta.SHA256, testSHA256)
	}
	if meta.Size != 12345 {
		t.Errorf("Size = %d, want 12345", meta.Size)
	}
}

func TestProbeMetadataSharesDownloadTransport(t *testing.T) {
	t.Parallel()
	// A HEAD followed by a GET should reuse the download connection. Using
	// http.DefaultTransport for the probe exposes it to unrelated server cleanup.
	var probeAddr atomic.Value
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			probeAddr.Store(r.RemoteAddr)
		} else if r.RemoteAddr != probeAddr.Load() {
			t.Error("GET did not reuse the HEAD connection")
		}
	}))
	defer srv.Close()

	c := &Client{AllowInsecureLoopback: true}
	if _, err := c.ProbeMetadata(t.Context(), srv.URL); err != nil {
		t.Fatal(err)
	}
	resp, err := c.Do(t.Context(), http.MethodGet, srv.URL, nil)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
}

func TestProbeMetadataWeakEtag(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Linked-Etag", `W/"`+testSHA256+`"`)
		w.Header().Set("X-Linked-Size", "7")
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := &Client{AllowInsecureLoopback: true}
	meta, err := c.ProbeMetadata(context.Background(), srv.URL+"/model.gguf")
	if err != nil {
		t.Fatalf("ProbeMetadata: %v", err)
	}
	if meta.SHA256 != testSHA256 {
		t.Errorf("SHA256 = %q, want the weak-ETag-normalized %q", meta.SHA256, testSHA256)
	}
	if meta.Size != 7 {
		t.Errorf("Size = %d, want 7", meta.Size)
	}
}

func TestProbeMetadataRejectsGitOIDAndGenericETags(t *testing.T) {
	t.Parallel()
	for _, etag := range []string{`"` + testGitOID + `"`, `"deadbeef"`, `W/"not-a-digest"`} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("X-Linked-Etag", etag)
			w.Header().Set("X-Linked-Size", "99")
			w.WriteHeader(http.StatusOK)
		}))
		c := &Client{AllowInsecureLoopback: true}
		meta, err := c.ProbeMetadata(context.Background(), srv.URL+"/model.gguf")
		srv.Close()
		if err != nil {
			t.Fatalf("ProbeMetadata(etag %q): %v", etag, err)
		}
		if meta.SHA256 != "" {
			t.Errorf("ProbeMetadata(etag %q) SHA256 = %q, want empty (a Git OID or generic ETag is not a SHA-256)", etag, meta.SHA256)
		}
		if meta.Size != 99 {
			t.Errorf("ProbeMetadata(etag %q) Size = %d, want 99", etag, meta.Size)
		}
	}
}

func TestProbeMetadataContentLengthFallback(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// No LFS headers at all: size comes from Content-Length, and the
		// generic ETag is rejected (not a SHA-256).
		w.Header().Set("Content-Length", "777")
		w.Header().Set("ETag", `"deadbeef"`)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	c := &Client{AllowInsecureLoopback: true}
	meta, err := c.ProbeMetadata(context.Background(), srv.URL+"/model.gguf")
	if err != nil {
		t.Fatalf("ProbeMetadata: %v", err)
	}
	if meta.Size != 777 {
		t.Errorf("Size = %d, want 777 from Content-Length", meta.Size)
	}
	if meta.SHA256 != "" {
		t.Errorf("SHA256 = %q, want empty for a generic ETag", meta.SHA256)
	}
}

func TestProbeMetadataRedirectHeadersAvoidCDN(t *testing.T) {
	t.Parallel()
	var cdnHit atomic.Int64
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cdnHit.Add(1)
		t.Errorf("CDN must not be contacted when the redirect carries LFS metadata")
		w.WriteHeader(http.StatusOK)
	}))
	defer cdn.Close()

	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer test-token" {
			t.Errorf("origin Authorization = %q, want Bearer test-token", got)
		}
		// The Hub attaches LFS metadata to the 302 it issues.
		w.Header().Set("X-Linked-Etag", `"`+testSHA256+`"`)
		w.Header().Set("X-Linked-Size", "4242")
		http.Redirect(w, r, cdn.URL+"/signed/obj?X-Amz-Signature=SECRET", http.StatusFound)
	}))
	defer origin.Close()

	c := &Client{Token: "test-token", AllowInsecureLoopback: true}
	meta, err := c.ProbeMetadata(context.Background(), origin.URL+"/org/repo/resolve/commit/model.gguf")
	if err != nil {
		t.Fatalf("ProbeMetadata: %v", err)
	}
	if meta.SHA256 != testSHA256 {
		t.Errorf("SHA256 = %q, want %q from the redirect headers", meta.SHA256, testSHA256)
	}
	if meta.Size != 4242 {
		t.Errorf("Size = %d, want 4242 from the redirect headers", meta.Size)
	}
	if cdnHit.Load() != 0 {
		t.Errorf("CDN hit %d times, want 0 (redirect metadata suffices)", cdnHit.Load())
	}
}

func TestProbeMetadataFollowsRedirectWithoutLeakingToken(t *testing.T) {
	t.Parallel()
	var cdnHit atomic.Int64
	var cdnAuth atomic.Value // string
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cdnHit.Add(1)
		cdnAuth.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Length", "314")
		w.WriteHeader(http.StatusOK)
	}))
	defer cdn.Close()

	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer test-token" {
			t.Errorf("origin Authorization = %q, want Bearer test-token", got)
		}
		// No LFS metadata on the redirect: the probe must follow it.
		http.Redirect(w, r, cdn.URL+"/signed/obj?X-Amz-Signature=SECRET", http.StatusFound)
	}))
	defer origin.Close()

	c := &Client{Token: "test-token", AllowInsecureLoopback: true}
	meta, err := c.ProbeMetadata(context.Background(), origin.URL+"/org/repo/resolve/commit/model.gguf")
	if err != nil {
		t.Fatalf("ProbeMetadata: %v", err)
	}
	if meta.Size != 314 {
		t.Errorf("Size = %d, want 314 from the final Content-Length", meta.Size)
	}
	if meta.SHA256 != "" {
		t.Errorf("SHA256 = %q, want empty (no trusted digest available)", meta.SHA256)
	}
	if cdnHit.Load() != 1 {
		t.Errorf("CDN hit %d times, want 1", cdnHit.Load())
	}
	if got, _ := cdnAuth.Load().(string); got != "" {
		t.Errorf("CDN received Authorization %q, want it stripped cross-origin", got)
	}
}

func TestProbeMetadataUnexpectedStatus(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	c := &Client{AllowInsecureLoopback: true}
	_, err := c.ProbeMetadata(context.Background(), srv.URL+"/missing.gguf")
	if err == nil {
		t.Fatal("ProbeMetadata succeeded on 404, want an error")
	}
	if !strings.Contains(err.Error(), "404") {
		t.Errorf("error = %v, want it to mention the 404 status", err)
	}
}

func TestProbeMetadataRejectsNonHTTPS(t *testing.T) {
	t.Parallel()
	c := &Client{} // strict
	_, err := c.ProbeMetadata(context.Background(), "http://127.0.0.1:1/model.gguf")
	if err == nil || !strings.Contains(err.Error(), "non-HTTPS") {
		t.Errorf("ProbeMetadata error = %v, want a non-HTTPS refusal", err)
	}
}

func TestProbeMetadataErrorRedactsSignedURL(t *testing.T) {
	t.Parallel()
	originHit := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		originHit <- struct{}{}
		http.Redirect(w, r, "http://127.0.0.1:1/signed?X-Amz-Signature=SECRET", http.StatusFound)
	}))
	defer srv.Close()

	c := &Client{AllowInsecureLoopback: true}
	_, err := c.ProbeMetadata(context.Background(), srv.URL+"/model.gguf?token=SECRET2")
	if err == nil {
		t.Fatal("ProbeMetadata succeeded, want a connection error")
	}
	for _, secret := range []string{"SECRET", "SECRET2"} {
		if strings.Contains(err.Error(), secret) {
			t.Errorf("error leaked %q: %v", secret, err)
		}
	}
	<-originHit
}
