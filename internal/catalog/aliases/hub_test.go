package aliases

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

const (
	testCommit  = "0123456789abcdef0123456789abcdef01234567"
	testGitOID  = "abcdef0123456789abcdef0123456789abcdef01"
	testLFSOID  = "abababababababababababababababababababababababababababababababab"
	testLFSOID2 = "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"
)

// newTestHubClient returns a HubClient pointed at the test server.
func newTestHubClient(t *testing.T, srv *httptest.Server, token string) *HubClient {
	t.Helper()
	h, err := NewHubClient(srv.URL, token)
	if err != nil {
		t.Fatalf("NewHubClient(%q): %v", srv.URL, err)
	}
	return h
}

func TestResolveCommitPinsFloatingRevisionOnce(t *testing.T) {
	t.Parallel()
	var revisionCalls, treeCalls atomic.Int64
	var lastTreePath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/TestOrg/TestRepo/revision/main":
			revisionCalls.Add(1)
			_, _ = fmt.Fprintf(w, `{"sha":%q,"modelId":"TestOrg/TestRepo","private":false}`, testCommit)
		case "/api/models/TestOrg/TestRepo/tree/" + testCommit:
			treeCalls.Add(1)
			lastTreePath = r.URL.Path
			if r.URL.Query().Get("recursive") != "true" {
				t.Errorf("tree query recursive = %q, want true", r.URL.Query().Get("recursive"))
			}
			_, _ = fmt.Fprint(w, `[{"type":"file","oid":`+fmt.Sprintf("%q", testGitOID)+`, "size":100,"path":"model.gguf"}]`)
		default:
			t.Errorf("unexpected request path %q", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	h := newTestHubClient(t, srv, "")
	ctx := context.Background()

	commit, err := h.ResolveCommit(ctx, "TestOrg", "TestRepo", "main")
	if err != nil {
		t.Fatalf("ResolveCommit: %v", err)
	}
	if commit != testCommit {
		t.Errorf("ResolveCommit = %q, want %q", commit, testCommit)
	}
	if revisionCalls.Load() != 1 {
		t.Errorf("revision endpoint called %d times, want exactly 1", revisionCalls.Load())
	}

	// An already-pinned SHA short-circuits: no second network round trip.
	commit2, err := h.ResolveCommit(ctx, "TestOrg", "TestRepo", testCommit)
	if err != nil {
		t.Fatalf("ResolveCommit(pinned): %v", err)
	}
	if commit2 != testCommit {
		t.Errorf("ResolveCommit(pinned) = %q, want %q", commit2, testCommit)
	}
	if revisionCalls.Load() != 1 {
		t.Errorf("revision endpoint called %d times after pinned resolve, want still 1", revisionCalls.Load())
	}

	// The tree is enumerated at the pinned SHA only.
	entries, err := h.ListTree(ctx, "TestOrg", "TestRepo", commit)
	if err != nil {
		t.Fatalf("ListTree: %v", err)
	}
	if treeCalls.Load() != 1 {
		t.Errorf("tree endpoint called %d times, want 1", treeCalls.Load())
	}
	if lastTreePath != "/api/models/TestOrg/TestRepo/tree/"+testCommit {
		t.Errorf("tree path = %q, want the pinned-commit path", lastTreePath)
	}
	if len(entries) != 1 || entries[0].Path != "model.gguf" || entries[0].Type != TreeTypeFile {
		t.Errorf("entries = %+v, want one file model.gguf", entries)
	}
	if entries[0].GitOID != testGitOID {
		t.Errorf("GitOID = %q, want %q", entries[0].GitOID, testGitOID)
	}
	if entries[0].LFS != nil {
		t.Errorf("LFS = %+v, want nil for a non-LFS entry", entries[0].LFS)
	}
}

func TestResolveCommitRejectsBadSHA(t *testing.T) {
	t.Parallel()
	for _, bad := range []string{"", "main", "xyz", "0123456789ABCDEF0123456789abcdef01234567", strings.Repeat("a", 64)} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = fmt.Fprintf(w, `{"sha":%q}`, bad)
		}))
		h := newTestHubClient(t, srv, "")
		_, err := h.ResolveCommit(context.Background(), "o", "r", "main")
		srv.Close()
		if err == nil {
			t.Fatalf("ResolveCommit with sha %q succeeded, want error", bad)
		}
		if !strings.Contains(err.Error(), "not a 40-char lowercase hex") {
			t.Errorf("ResolveCommit error = %v, want a loud 40-hex failure", err)
		}
	}
}

func TestResolveCommitNotFound(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"Entry not found"}`, http.StatusNotFound)
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	_, err := h.ResolveCommit(context.Background(), "o", "r", "main")
	if err == nil {
		t.Fatal("ResolveCommit on 404 succeeded, want error")
	}
	if !strings.Contains(err.Error(), "404") {
		t.Errorf("ResolveCommit error = %v, want it to mention 404", err)
	}
}

func TestListTreeRejectsUnpinnedCommit(t *testing.T) {
	t.Parallel()
	var called atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called.Add(1)
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	_, err := h.ListTree(context.Background(), "o", "r", "main")
	if err == nil {
		t.Fatal("ListTree with floating rev succeeded, want error")
	}
	if called.Load() != 0 {
		t.Errorf("ListTree made %d requests with a floating revision, want 0", called.Load())
	}
}

func TestListTreePagination(t *testing.T) {
	t.Parallel()
	var pages atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := pages.Add(1)
		switch r.URL.Query().Get("cursor") {
		case "":
			w.Header().Set("Link", fmt.Sprintf("<%s/api/models/o/r/tree/%s?recursive=true&cursor=2>; rel=\"next\"", srvURL(r), testCommit))
			_, _ = fmt.Fprint(w, `[{"type":"file","oid":`+fmt.Sprintf("%q", testGitOID)+`,"size":1,"path":"a.gguf"}]`)
		case "2":
			_, _ = fmt.Fprint(w, `[{"type":"file","oid":`+fmt.Sprintf("%q", testGitOID)+`,"size":2,"path":"b.gguf"}]`)
		default:
			t.Errorf("unexpected cursor %q (page %d)", r.URL.Query().Get("cursor"), n)
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	entries, err := h.ListTree(context.Background(), "o", "r", testCommit)
	if err != nil {
		t.Fatalf("ListTree: %v", err)
	}
	if pages.Load() != 2 {
		t.Errorf("tree pages fetched = %d, want 2", pages.Load())
	}
	if len(entries) != 2 || entries[0].Path != "a.gguf" || entries[1].Path != "b.gguf" {
		t.Errorf("entries = %+v, want a.gguf then b.gguf", entries)
	}
}

// srvURL reconstructs the server origin from the request (the handler
// closure cannot reference srv before it exists).
func srvURL(r *http.Request) string {
	return "http://" + r.Host
}

func TestListTreePaginationCrossOriginRejected(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Link", `<http://evil.example/api/models/o/r/tree/`+testCommit+`?cursor=2>; rel="next"`)
		_, _ = fmt.Fprint(w, `[]`)
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	_, err := h.ListTree(context.Background(), "o", "r", testCommit)
	if err == nil {
		t.Fatal("ListTree followed a cross-origin pagination link, want error")
	}
	if !strings.Contains(err.Error(), "trusted origin") {
		t.Errorf("ListTree error = %v, want a cross-origin rejection", err)
	}
}

func TestHubTokenSentToOriginOnly(t *testing.T) {
	t.Parallel()
	const token = "hf-super-secret-token"
	var originAuth, redirectedAuth string
	var redirected atomic.Int64

	// The redirect target (a DIFFERENT origin) records what it receives.
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		redirectedAuth = r.Header.Get("Authorization")
		redirected.Add(1)
		_, _ = fmt.Fprintf(w, `{"sha":%q}`, testCommit)
	}))
	defer target.Close()

	// The configured origin issues a cross-origin 302.
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		originAuth = r.Header.Get("Authorization")
		http.Redirect(w, r, target.URL+"/api/models/o/r/revision/main", http.StatusFound)
	}))
	defer origin.Close()

	h := newTestHubClient(t, origin, token)
	commit, err := h.ResolveCommit(context.Background(), "o", "r", "main")
	if err != nil {
		t.Fatalf("ResolveCommit through cross-origin redirect: %v", err)
	}
	if commit != testCommit {
		t.Errorf("commit = %q, want %q", commit, testCommit)
	}
	if originAuth != "Bearer "+token {
		t.Errorf("origin Authorization = %q, want %q", originAuth, "Bearer "+token)
	}
	if redirected.Load() != 1 {
		t.Fatalf("redirect target calls = %d, want 1", redirected.Load())
	}
	if strings.Contains(redirectedAuth, token) {
		t.Errorf("bearer token leaked to the cross-origin redirect target (Authorization = %q)", redacted(redirectedAuth))
	}
}

func TestHubTokenSameOriginRedirectKeepsAuth(t *testing.T) {
	t.Parallel()
	const token = "hf-super-secret-token"
	var finalAuth string
	// The origin redirects the revision request once, same-origin; the
	// bearer token must be preserved within the trusted origin.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/models/o/r/revision/main" && r.URL.Query().Get("hop") == "" {
			http.Redirect(w, r, "/api/models/o/r/revision/main?hop=1", http.StatusFound)
			return
		}
		finalAuth = r.Header.Get("Authorization")
		_, _ = fmt.Fprintf(w, `{"sha":%q}`, testCommit)
	}))
	defer srv.Close()

	h := newTestHubClient(t, srv, token)
	commit, err := h.ResolveCommit(context.Background(), "o", "r", "main")
	if err != nil {
		t.Fatalf("ResolveCommit through same-origin redirect: %v", err)
	}
	if commit != testCommit {
		t.Errorf("commit = %q, want %q", commit, testCommit)
	}
	if finalAuth != "Bearer "+token {
		t.Errorf("same-origin redirect Authorization = %q, want it preserved within the trusted origin", redacted(finalAuth))
	}
}

func redacted(s string) string {
	if s == "" {
		return "<empty>"
	}
	return "<set>"
}

func TestListTreeLFSAndGitOIDDistinction(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprintf(w, `[
		  {"type":"file","oid":%q,"size":100,"path":"small.gguf"},
		  {"type":"file","oid":%q,"size":200,"path":"big.gguf","lfs":{"oid":%q,"size":300,"pointerSize":130}},
		  {"type":"directory","oid":%q,"size":0,"path":"Q4_K_M"}
		]`, testGitOID, testGitOID, testLFSOID, testGitOID)
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	entries, err := h.ListTree(context.Background(), "o", "r", testCommit)
	if err != nil {
		t.Fatalf("ListTree: %v", err)
	}
	if len(entries) != 3 {
		t.Fatalf("entries = %+v, want 3", entries)
	}
	// Non-LFS file: LFS metadata absent; the Git OID must never become a SHA-256.
	if entries[0].LFS != nil {
		t.Errorf("small.gguf LFS = %+v, want nil", entries[0].LFS)
	}
	// LFS file: 64-hex SHA-256 in LFS.OID, Git OID kept separately.
	if entries[1].LFS == nil || entries[1].LFS.OID != testLFSOID || entries[1].LFS.Size != 300 {
		t.Errorf("big.gguf LFS = %+v, want OID %q size 300", entries[1].LFS, testLFSOID)
	}
	if entries[1].GitOID != testGitOID {
		t.Errorf("big.gguf GitOID = %q, want %q", entries[1].GitOID, testGitOID)
	}
	if entries[2].Type != TreeTypeDirectory {
		t.Errorf("directory entry type = %q, want directory", entries[2].Type)
	}
}

func TestListTreeRejectsGitOIDInLFSField(t *testing.T) {
	t.Parallel()
	// A 40-hex Git blob OID in the LFS oid field is NOT a SHA-256: fail loudly.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprintf(w, `[{"type":"file","oid":%q,"size":1,"path":"x.gguf","lfs":{"oid":%q,"size":2}}]`, testGitOID, testGitOID)
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	_, err := h.ListTree(context.Background(), "o", "r", testCommit)
	if err == nil {
		t.Fatal("ListTree accepted a Git OID as an LFS SHA-256, want error")
	}
	if !strings.Contains(err.Error(), "not 64-char lowercase hex") {
		t.Errorf("ListTree error = %v, want the 64-hex validation failure", err)
	}
}

func TestListTreeRejectsMaliciousPaths(t *testing.T) {
	t.Parallel()
	badPaths := []string{
		"../evil.gguf",
		"dir/../../evil.gguf",
		"/absolute.gguf",
		`back\slash.gguf`,
		"nul\x00byte.gguf",
		"a//b.gguf",
		"./rel.gguf",
		"trailing/",
	}
	for _, bad := range badPaths {
		pathJSON, err := json.Marshal(bad)
		if err != nil {
			t.Fatalf("marshal %q: %v", bad, err)
		}
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = fmt.Fprintf(w, `[{"type":"file","oid":%q,"size":1,"path":%s}]`, testGitOID, pathJSON)
		}))
		h := newTestHubClient(t, srv, "")
		_, err = h.ListTree(context.Background(), "o", "r", testCommit)
		srv.Close()
		if err == nil {
			t.Fatalf("ListTree accepted malicious path %q, want error", bad)
		}
		if !errors.Is(err, ErrInvalidTreePath) {
			t.Errorf("ListTree path %q error = %v, want ErrInvalidTreePath", bad, err)
		}
	}
}

func TestListTreeRejectsUnknownType(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprint(w, `[{"type":"weird","oid":`+fmt.Sprintf("%q", testGitOID)+`,"size":1,"path":"x.gguf"}]`)
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	_, err := h.ListTree(context.Background(), "o", "r", testCommit)
	if err == nil {
		t.Fatal("ListTree accepted an unknown entry type, want error")
	}
}

func TestListTreeRejectsOversizedResponse(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// 17 MiB of padding exceeds the 16 MiB bound.
		chunk := strings.Repeat("x", 1<<20)
		w.Header().Set("Content-Type", "application/json")
		for i := 0; i < 17; i++ {
			if _, err := w.Write([]byte(chunk)); err != nil {
				return // client stopped reading (bound hit)
			}
		}
	}))
	defer srv.Close()
	h := newTestHubClient(t, srv, "")
	_, err := h.ListTree(context.Background(), "o", "r", testCommit)
	if err == nil {
		t.Fatal("ListTree accepted an oversized response, want error")
	}
	if !strings.Contains(err.Error(), "exceeds") {
		t.Errorf("ListTree error = %v, want the size-bound failure", err)
	}
}

func TestNewHubClientValidation(t *testing.T) {
	t.Parallel()
	tests := []struct {
		in      string
		want    string
		wantErr bool
	}{
		{in: "", want: DefaultHubBaseURL},
		{in: "https://huggingface.co", want: "https://huggingface.co"},
		{in: "https://hf.example/", want: "https://hf.example"}, // trailing slash trimmed
		{in: "http://127.0.0.1:8080", want: "http://127.0.0.1:8080"},
		{in: "ftp://hf.example", wantErr: true},
		{in: "https://", wantErr: true},
		{in: "https://user:pass@hf.example", wantErr: true},
		{in: "https://hf.example/x?y=1", wantErr: true},
		{in: "https://hf.example/#frag", wantErr: true},
	}
	for _, tc := range tests {
		got, err := NewHubClient(tc.in, "")
		if tc.wantErr {
			if err == nil {
				t.Errorf("NewHubClient(%q) succeeded, want error", tc.in)
			}
			continue
		}
		if err != nil {
			t.Errorf("NewHubClient(%q): %v", tc.in, err)
			continue
		}
		if got.BaseURL != tc.want {
			t.Errorf("NewHubClient(%q).BaseURL = %q, want %q", tc.in, got.BaseURL, tc.want)
		}
	}
}

func TestHubClientRejectsInvalidEnvironmentMirror(t *testing.T) {
	for _, raw := range []string{"http://mirror.example", "https://private@mirror.example", "https://mirror.example/?private", "://private"} {
		t.Setenv(EnvHFEndpoint, raw)
		_, err := NewHubClient("", "secret")
		if err == nil || !strings.Contains(err.Error(), EnvHFEndpoint) || strings.Contains(err.Error(), "private") {
			t.Fatalf("expected a redacted mirror error, got %v", err)
		}
	}
}

func TestHubBaseURLPrecedence(t *testing.T) {
	// t.Setenv forbids t.Parallel.
	t.Setenv(EnvHFEndpoint, "https://mirror.example")
	if got := HubBaseURL("https://explicit.example"); got != "https://explicit.example" {
		t.Errorf("HubBaseURL(explicit) = %q, want the explicit value", got)
	}
	if got := HubBaseURL(""); got != "https://mirror.example" {
		t.Errorf("HubBaseURL(\"\") = %q, want HF_ENDPOINT", got)
	}
	t.Setenv(EnvHFEndpoint, "")
	if got := HubBaseURL(""); got != DefaultHubBaseURL {
		t.Errorf("HubBaseURL(\"\") without HF_ENDPOINT = %q, want %q", got, DefaultHubBaseURL)
	}
}

func TestParseNextLink(t *testing.T) {
	t.Parallel()
	tests := []struct {
		header string
		want   string
		ok     bool
	}{
		{header: "", ok: false},
		{header: `<https://hf.example/next>; rel="next"`, want: "https://hf.example/next", ok: true},
		{header: `<https://hf.example/last>; rel="last"`, ok: false},
		{header: `<https://hf.example/next>; rel="next", <https://hf.example/last>; rel="last"`, want: "https://hf.example/next", ok: true},
		{header: `<https://hf.example/next>; rel=next`, want: "https://hf.example/next", ok: true},
		{header: `garbage`, ok: false},
	}
	for _, tc := range tests {
		got, ok := parseNextLink(tc.header)
		if ok != tc.ok || got != tc.want {
			t.Errorf("parseNextLink(%q) = (%q, %v), want (%q, %v)", tc.header, got, ok, tc.want, tc.ok)
		}
	}
}
