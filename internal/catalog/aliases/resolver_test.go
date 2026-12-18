package aliases

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/llm-manager/llm-manager/internal/config"
)

// newTestResolverHub stands up a fake Hub serving the revision + tree
// endpoints for TestOrg/TestRepo and returns it with call counters.
func newTestResolverHub(t *testing.T, treeJSON string) (*HubClient, *atomic.Int64, *atomic.Int64) {
	t.Helper()
	var revisionCalls, treeCalls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/TestOrg/TestRepo/revision/main":
			revisionCalls.Add(1)
			_, _ = fmt.Fprintf(w, `{"sha":%q}`, testCommit)
		case "/api/models/TestOrg/TestRepo/tree/" + testCommit:
			treeCalls.Add(1)
			_, _ = fmt.Fprint(w, treeJSON)
		default:
			t.Errorf("unexpected request path %q", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	h, err := NewHubClient(srv.URL, "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	return h, &revisionCalls, &treeCalls
}

func TestResolverEndToEnd(t *testing.T) {
	t.Parallel()
	treeJSON := `[
	  {"type":"directory","oid":"` + testGitOID + `","size":0,"path":"Q4_K_M"},
	  {"type":"file","oid":"` + testGitOID + `","size":100,"path":"Q4_K_M/model-00001-of-00002.gguf","lfs":{"oid":"` + testLFSOID + `","size":100}},
	  {"type":"file","oid":"` + testGitOID + `","size":200,"path":"Q4_K_M/model-00002-of-00002.gguf","lfs":{"oid":"` + testLFSOID2 + `","size":200}},
	  {"type":"file","oid":"` + testGitOID + `","size":50,"path":"mmproj-model-f16.gguf","lfs":{"oid":"` + testLFSOID + `","size":50}}
	]`
	hub, revisionCalls, treeCalls := newTestResolverHub(t, treeJSON)

	aliases := &config.Aliases{
		Schema: config.SchemaVersion,
		Entries: map[string]config.AliasEntry{
			"qwen3:8b": {HFRef: "hf:TestOrg/TestRepo", Quant: "q4_k_m"},
		},
	}
	r := NewResolver(aliases, hub)

	plan, err := r.Resolve(context.Background(), "qwen3:8b", "", PlanOptions{IncludeVision: true})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}

	// Input spelling preserved separately from the canonical reference.
	if plan.InputSpelling != "qwen3:8b" {
		t.Errorf("InputSpelling = %q, want qwen3:8b", plan.InputSpelling)
	}
	if plan.CanonicalRef != "hf:TestOrg/TestRepo:Q4_K_M@main" {
		t.Errorf("CanonicalRef = %q", plan.CanonicalRef)
	}
	if plan.ResolvedCommit != testCommit {
		t.Errorf("ResolvedCommit = %q, want %q", plan.ResolvedCommit, testCommit)
	}
	if plan.Quant != "Q4_K_M" {
		t.Errorf("Quant = %q, want Q4_K_M", plan.Quant)
	}
	if plan.Format != "gguf" {
		t.Errorf("Format = %q", plan.Format)
	}

	// Members: 2 weight shards + 1 mmproj, in order.
	if len(plan.Members) != 3 {
		t.Fatalf("Members = %+v, want 3", plan.Members)
	}
	if plan.Members[0].Role != "model" || plan.Members[0].RelativePath != "Q4_K_M/model-00001-of-00002.gguf" {
		t.Errorf("Members[0] = %+v", plan.Members[0])
	}
	if plan.Members[1].Role != "model" || plan.Members[1].RelativePath != "Q4_K_M/model-00002-of-00002.gguf" {
		t.Errorf("Members[1] = %+v", plan.Members[1])
	}
	if plan.Members[2].Role != "mmproj" || plan.Members[2].RelativePath != "mmproj-model-f16.gguf" {
		t.Errorf("Members[2] = %+v", plan.Members[2])
	}
	if plan.Members[0].ExpectedSHA256 != testLFSOID {
		t.Errorf("Members[0].ExpectedSHA256 = %q, want the LFS OID", plan.Members[0].ExpectedSHA256)
	}
	// ResolveURLs are pinned to the resolved commit.
	for _, m := range plan.Members {
		want := hub.BaseURL + "/TestOrg/TestRepo/resolve/" + testCommit + "/" + m.RelativePath
		if m.ResolveURL != want {
			t.Errorf("ResolveURL = %q, want %q", m.ResolveURL, want)
		}
	}

	// The floating revision was pinned exactly once; the tree was listed at
	// the pinned SHA.
	if revisionCalls.Load() != 1 {
		t.Errorf("revision calls = %d, want 1", revisionCalls.Load())
	}
	if treeCalls.Load() != 1 {
		t.Errorf("tree calls = %d, want 1", treeCalls.Load())
	}
}

func TestResolverPinnedRevisionShortCircuits(t *testing.T) {
	t.Parallel()
	treeJSON := `[{"type":"file","oid":"` + testGitOID + `","size":10,"path":"model.gguf","lfs":{"oid":"` + testLFSOID + `","size":10}}]`
	hub, revisionCalls, treeCalls := newTestResolverHub(t, treeJSON)
	r := NewResolver(nil, hub)

	plan, err := r.Resolve(context.Background(), "hf:TestOrg/TestRepo@"+testCommit, "", PlanOptions{})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if plan.ResolvedCommit != testCommit {
		t.Errorf("ResolvedCommit = %q", plan.ResolvedCommit)
	}
	// A pinned SHA never hits the revision endpoint.
	if revisionCalls.Load() != 0 {
		t.Errorf("revision calls = %d, want 0 for an already-pinned rev", revisionCalls.Load())
	}
	if treeCalls.Load() != 1 {
		t.Errorf("tree calls = %d, want 1", treeCalls.Load())
	}
}

func TestResolverCLIQuantMerge(t *testing.T) {
	t.Parallel()
	treeJSON := `[
	  {"type":"file","oid":"` + testGitOID + `","size":10,"path":"repo-Q4_K_M.gguf","lfs":{"oid":"` + testLFSOID + `","size":10}},
	  {"type":"file","oid":"` + testGitOID + `","size":20,"path":"repo-Q8_0.gguf","lfs":{"oid":"` + testLFSOID2 + `","size":20}}
	]`
	hub, _, _ := newTestResolverHub(t, treeJSON)
	r := NewResolver(nil, hub)

	// CLI quant selects the matching set.
	plan, err := r.Resolve(context.Background(), "hf:TestOrg/TestRepo", "q8_0", PlanOptions{})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if plan.Quant != "Q8_0" || len(plan.Members) != 1 || plan.Members[0].RelativePath != "repo-Q8_0.gguf" {
		t.Errorf("plan = %+v", plan)
	}

	// Conflicting CLI quant fails loudly without any network access.
	_, err = r.Resolve(context.Background(), "hf:TestOrg/TestRepo:Q4_K_M", "q8_0", PlanOptions{})
	if !errors.Is(err, ErrConflictingQuant) {
		t.Errorf("conflicting quant error = %v, want ErrConflictingQuant", err)
	}
}

func TestResolverUnknownAliasNoNetwork(t *testing.T) {
	t.Parallel()
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
	}))
	defer srv.Close()
	hub, err := NewHubClient(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	r := NewResolver(nil, hub)
	_, err = r.Resolve(context.Background(), "nope", "", PlanOptions{})
	if !errors.Is(err, ErrUnknownAlias) {
		t.Errorf("error = %v, want ErrUnknownAlias", err)
	}
	if calls.Load() != 0 {
		t.Errorf("unknown alias made %d HTTP calls, want 0", calls.Load())
	}
}

func TestResolverNilHub(t *testing.T) {
	t.Parallel()
	r := NewResolver(nil, nil)
	_, err := r.Resolve(context.Background(), "hf:o/r", "", PlanOptions{})
	if err == nil {
		t.Fatal("Resolve with nil hub succeeded, want error")
	}
}

func TestResolverAliasCycle(t *testing.T) {
	t.Parallel()
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
	}))
	defer srv.Close()
	hub, err := NewHubClient(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	aliases := &config.Aliases{
		Schema: config.SchemaVersion,
		Entries: map[string]config.AliasEntry{
			"a": {HFRef: "hf:b"},
			"b": {HFRef: "hf:a"},
		},
	}
	r := NewResolver(aliases, hub)
	_, err = r.Resolve(context.Background(), "a", "", PlanOptions{})
	if !errors.Is(err, ErrAliasCycle) {
		t.Errorf("error = %v, want ErrAliasCycle", err)
	}
	if calls.Load() != 0 {
		t.Errorf("alias cycle made %d HTTP calls, want 0", calls.Load())
	}
}

func TestResolverTreePlanningError(t *testing.T) {
	t.Parallel()
	// A tree with no matching quant surfaces the typed planning error.
	treeJSON := `[{"type":"file","oid":"` + testGitOID + `","size":10,"path":"repo-Q8_0.gguf","lfs":{"oid":"` + testLFSOID + `","size":10}}]`
	hub, _, _ := newTestResolverHub(t, treeJSON)
	r := NewResolver(nil, hub)
	_, err := r.Resolve(context.Background(), "hf:TestOrg/TestRepo:Q4_K_M", "", PlanOptions{})
	if !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("error = %v, want ErrNoMatchingQuant", err)
	}
}
