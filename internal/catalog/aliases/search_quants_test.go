package aliases

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
)

// ---------------------------------------------------------------------------
// SearchModels (Hugging Face model search).
// ---------------------------------------------------------------------------

// newSearchTestHub stands up a fake Hub listing endpoint that records the
// last request query and serves the given JSON body.
func newSearchTestHub(t *testing.T, body string) (*HubClient, *atomic.Int64, func() url.Values) {
	t.Helper()
	var calls atomic.Int64
	var lastQuery url.Values
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		lastQuery = r.URL.Query()
		if r.URL.Path != "/api/models" {
			t.Errorf("unexpected request path %q, want /api/models", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		_, _ = fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	h, err := NewHubClient(srv.URL, "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	return h, &calls, func() url.Values { return lastQuery }
}

func TestSearchModelsQueryParams(t *testing.T) {
	t.Parallel()
	body := `[{"id":"TestOrg/TestRepo","downloads":7,"likes":3,"tags":["gguf"]}]`

	tests := []struct {
		name     string
		opts     SearchOptions
		wantSort string
		wantFmt  string // "" = no filter parameter expected
	}{
		{name: "gguf default", opts: SearchOptions{Query: "qwen"}, wantSort: "downloads", wantFmt: "gguf"},
		{name: "explicit gguf", opts: SearchOptions{Query: "qwen", Format: SearchFormatGGUF}, wantSort: "downloads", wantFmt: "gguf"},
		{name: "safetensors", opts: SearchOptions{Query: "qwen", Format: SearchFormatSafetensors}, wantSort: "downloads", wantFmt: "safetensors"},
		{name: "all has no filter", opts: SearchOptions{Query: "qwen", Format: SearchFormatAll}, wantSort: "downloads", wantFmt: ""},
		{name: "likes", opts: SearchOptions{Query: "qwen", Sort: SearchSortLikes}, wantSort: "likes", wantFmt: "gguf"},
		{name: "trending maps to trendingScore", opts: SearchOptions{Query: "qwen", Sort: SearchSortTrending}, wantSort: "trendingScore", wantFmt: "gguf"},
		{name: "lastModified", opts: SearchOptions{Query: "qwen", Sort: SearchSortLastModified}, wantSort: "lastModified", wantFmt: "gguf"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h, calls, lastQuery := newSearchTestHub(t, body)
			results, err := h.SearchModels(context.Background(), tc.opts)
			if err != nil {
				t.Fatalf("SearchModels: %v", err)
			}
			if calls.Load() != 1 {
				t.Errorf("listing endpoint calls = %d, want 1", calls.Load())
			}
			q := lastQuery()
			if got := q.Get("search"); got != "qwen" {
				t.Errorf("search = %q, want %q", got, "qwen")
			}
			if got := q.Get("sort"); got != tc.wantSort {
				t.Errorf("sort = %q, want %q", got, tc.wantSort)
			}
			if got := q.Get("direction"); got != "-1" {
				t.Errorf("direction = %q, want -1", got)
			}
			if got := q.Get("limit"); got != "15" {
				t.Errorf("limit = %q, want the default 15", got)
			}
			if got := q.Get("filter"); got != tc.wantFmt {
				t.Errorf("filter = %q, want %q", got, tc.wantFmt)
			}
			if len(results) != 1 || results[0].ID != "TestOrg/TestRepo" {
				t.Errorf("results = %+v, want one TestOrg/TestRepo", results)
			}
		})
	}
}

func TestSearchModelsLimitAndEscaping(t *testing.T) {
	t.Parallel()
	h, _, lastQuery := newSearchTestHub(t, `[]`)
	if _, err := h.SearchModels(context.Background(), SearchOptions{Query: "qwen 3&more", Limit: 42}); err != nil {
		t.Fatalf("SearchModels: %v", err)
	}
	q := lastQuery()
	if got := q.Get("limit"); got != "42" {
		t.Errorf("limit = %q, want 42", got)
	}
	if got := q.Get("search"); got != "qwen 3&more" {
		t.Errorf("search = %q, want the verbatim query (escaped on the wire)", got)
	}
}

func TestSearchModelsPolymorphicGated(t *testing.T) {
	t.Parallel()
	// The Hub "gated" field is polymorphic: false / true / "auto" /
	// "manual" / absent. All must decode cleanly.
	body := `[
	  {"id":"o/plain","gated":false},
	  {"id":"o/truegated","gated":true},
	  {"id":"o/autogated","gated":"auto"},
	  {"id":"o/manualgated","gated":"manual"},
	  {"id":"o/absent"}
	]`
	h, _, _ := newSearchTestHub(t, body)
	results, err := h.SearchModels(context.Background(), SearchOptions{Query: "x"})
	if err != nil {
		t.Fatalf("SearchModels: %v", err)
	}
	if len(results) != 5 {
		t.Fatalf("results = %+v, want 5", results)
	}
	checks := []struct {
		id        string
		gated     bool
		gatedMode string
	}{
		{"o/plain", false, ""},
		{"o/truegated", true, ""},
		{"o/autogated", true, "auto"},
		{"o/manualgated", true, "manual"},
		{"o/absent", false, ""},
	}
	for i, c := range checks {
		got := results[i]
		if got.ID != c.id || got.Gated != c.gated || got.GatedMode != c.gatedMode {
			t.Errorf("results[%d] = %+v, want id=%q gated=%v mode=%q", i, got, c.id, c.gated, c.gatedMode)
		}
	}
}

func TestSearchModelsRejectsBadGatedValue(t *testing.T) {
	t.Parallel()
	h, _, _ := newSearchTestHub(t, `[{"id":"o/r","gated":"sometimes"}]`)
	_, err := h.SearchModels(context.Background(), SearchOptions{Query: "x"})
	if err == nil {
		t.Fatal("SearchModels accepted an unrecognized gated value, want error")
	}
	if !strings.Contains(err.Error(), "gated") {
		t.Errorf("error = %v, want it to name the gated field", err)
	}
}

func TestSearchModelsTokenSentToOriginOnly(t *testing.T) {
	t.Parallel()
	const token = "hf-super-secret-search-token"
	var originAuth string
	var redirected atomic.Int64
	var targetAuth string

	// The redirect target (a DIFFERENT origin) records what it receives.
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetAuth = r.Header.Get("Authorization")
		redirected.Add(1)
		_, _ = fmt.Fprint(w, `[]`)
	}))
	defer target.Close()

	// The configured origin issues a cross-origin 302.
	origin := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		originAuth = r.Header.Get("Authorization")
		http.Redirect(w, r, target.URL+"/api/models?search=x", http.StatusFound)
	}))
	defer origin.Close()

	h, err := NewHubClient(origin.URL, token)
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	if _, err := h.SearchModels(context.Background(), SearchOptions{Query: "x"}); err != nil {
		t.Fatalf("SearchModels through cross-origin redirect: %v", err)
	}
	if originAuth != "Bearer "+token {
		t.Errorf("origin Authorization = %q, want the bearer token", redacted(originAuth))
	}
	if redirected.Load() != 1 {
		t.Fatalf("redirect target calls = %d, want 1", redirected.Load())
	}
	if strings.Contains(targetAuth, token) {
		t.Errorf("bearer token leaked to the cross-origin redirect target (Authorization = %q)", redacted(targetAuth))
	}
}

func TestSearchModelsRejectsInvalidOptions(t *testing.T) {
	t.Parallel()
	// No server may be contacted for invalid options.
	var calls atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()
	h, err := NewHubClient(srv.URL, "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}

	bad := []SearchOptions{
		{Query: "", Format: "gguf"},
		{Query: "   ", Format: "gguf"},
		{Query: "q", Format: "onnx"},
		{Query: "q", Limit: -1},
		{Query: "q", Limit: SearchMaxLimit + 1},
		{Query: "q", Sort: "popularity"},
	}
	for _, opts := range bad {
		_, err := h.SearchModels(context.Background(), opts)
		if err == nil {
			t.Fatalf("SearchModels(%+v) succeeded, want error", opts)
		}
		if !errors.Is(err, ErrInvalidSearchOptions) {
			t.Errorf("SearchModels(%+v) error = %v, want ErrInvalidSearchOptions", opts, err)
		}
	}
	if calls.Load() != 0 {
		t.Errorf("invalid options made %d HTTP requests, want 0", calls.Load())
	}
}

func TestSearchModelsFormatDetectionAndCanonicalRef(t *testing.T) {
	t.Parallel()
	body := `[
	  {"id":"o/gguf-only","tags":["gguf","qwen"]},
	  {"id":"o/st-only","tags":["safetensors","transformers"]},
	  {"id":"o/both","tags":["gguf","safetensors"]},
	  {"id":"o/neither","tags":["transformers"]}
	]`
	h, _, _ := newSearchTestHub(t, body)
	results, err := h.SearchModels(context.Background(), SearchOptions{Query: "x"})
	if err != nil {
		t.Fatalf("SearchModels: %v", err)
	}
	wantFormats := []string{SearchFormatGGUF, SearchFormatSafetensors, SearchFormatMixed, SearchFormatUnknown}
	for i, want := range wantFormats {
		if results[i].Format != want {
			t.Errorf("results[%d].Format = %q, want %q", i, results[i].Format, want)
		}
		if results[i].CanonicalRef != "hf:"+results[i].ID {
			t.Errorf("results[%d].CanonicalRef = %q, want %q", i, results[i].CanonicalRef, "hf:"+results[i].ID)
		}
	}
}

func TestSearchModelsRejectsMalformedIDs(t *testing.T) {
	t.Parallel()
	for _, badID := range []string{"", "norepo", "a/b/c", "/repo", "org/"} {
		idJSON, err := json.Marshal(badID)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		h, _, _ := newSearchTestHub(t, `[{"id":`+string(idJSON)+`}]`)
		_, err = h.SearchModels(context.Background(), SearchOptions{Query: "x"})
		if err == nil {
			t.Fatalf("SearchModels accepted malformed id %q, want error", badID)
		}
	}
}

// ---------------------------------------------------------------------------
// SummarizeRepoQuants (pinned repo quant & projector inventory).
// ---------------------------------------------------------------------------

func testRef() Ref {
	return Ref{Org: "TestOrg", Repo: "TestRepo", Rev: DefaultRev}
}

func TestSummarizeRepoQuantsGGUFGroupingAndBytes(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		// Single-file set.
		{Path: "Q2_K.gguf", Type: TreeTypeFile, Size: 500, GitOID: testGitOID},
		// Split-shard set: LFS.Size (> 0) wins over the entry Size.
		{Path: "test-Q4_K_M-00001-of-00002.gguf", Type: TreeTypeFile, Size: 100, GitOID: testGitOID,
			LFS: &TreeLFS{OID: testLFSOID, Size: 250}},
		{Path: "test-Q4_K_M-00002-of-00002.gguf", Type: TreeTypeFile, Size: 200, GitOID: testGitOID,
			LFS: &TreeLFS{OID: testLFSOID2, Size: 250}},
		// Larger single-file set.
		{Path: "Q6_K.gguf", Type: TreeTypeFile, Size: 900, GitOID: testGitOID},
		// Vision projector: separated from the weights.
		{Path: "mmproj-F16.gguf", Type: TreeTypeFile, Size: 50, GitOID: testGitOID},
		// Non-weight noise.
		{Path: "README.md", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
		{Path: "Q4_K_M", Type: TreeTypeDirectory, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	if report.Format != FormatGGUF {
		t.Errorf("Format = %q, want gguf", report.Format)
	}
	if report.Org != "TestOrg" || report.Repo != "TestRepo" {
		t.Errorf("Org/Repo = %q/%q", report.Org, report.Repo)
	}
	if report.RequestedRev != DefaultRev || report.ResolvedCommit != testCommit {
		t.Errorf("rev/commit = %q/%q", report.RequestedRev, report.ResolvedCommit)
	}
	if report.CanonicalRef != "hf:TestOrg/TestRepo@main" {
		t.Errorf("CanonicalRef = %q", report.CanonicalRef)
	}
	// Sorted by TotalBytes asc, then Quant asc: Q2_K(500), Q4_K_M(500), Q6_K(900).
	if len(report.Quants) != 3 {
		t.Fatalf("Quants = %+v, want 3 sets", report.Quants)
	}
	q2 := report.Quants[0]
	if q2.Quant != "Q2_K" || q2.ShardCount != 1 || q2.TotalBytes != 500 {
		t.Errorf("Quants[0] = %+v, want Q2_K/1/500", q2)
	}
	if q2.PullRef != "hf:TestOrg/TestRepo:Q2_K" || q2.Format != FormatGGUF {
		t.Errorf("Quants[0] pull/format = %q/%q", q2.PullRef, q2.Format)
	}
	q4 := report.Quants[1]
	if q4.Quant != "Q4_K_M" || q4.ShardCount != 2 || q4.TotalBytes != 500 {
		t.Errorf("Quants[1] = %+v, want Q4_K_M/2/500 (LFS sizes 250+250, not 100+200)", q4)
	}
	if len(q4.Files) != 2 || q4.Files[0] != "test-Q4_K_M-00001-of-00002.gguf" || q4.Files[1] != "test-Q4_K_M-00002-of-00002.gguf" {
		t.Errorf("Quants[1].Files = %+v", q4.Files)
	}
	if report.Quants[2].Quant != "Q6_K" || report.Quants[2].TotalBytes != 900 {
		t.Errorf("Quants[2] = %+v, want Q6_K/900", report.Quants[2])
	}
	// Projector separated and reported.
	if len(report.Projectors) != 1 {
		t.Fatalf("Projectors = %+v, want 1", report.Projectors)
	}
	p := report.Projectors[0]
	if p.Filename != "mmproj-F16.gguf" || p.RelativePath != "mmproj-F16.gguf" || p.Size != 50 {
		t.Errorf("Projectors[0] = %+v", p)
	}
}

func TestSummarizeRepoQuantsNoQuantTokenPullRef(t *testing.T) {
	t.Parallel()
	// A shard set without any quant token keeps a clean pull ref (no ":").
	entries := []TreeEntry{
		{Path: "model-00001-of-00002.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
		{Path: "model-00002-of-00002.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	if len(report.Quants) != 1 {
		t.Fatalf("Quants = %+v, want 1", report.Quants)
	}
	if report.Quants[0].Quant != "" || report.Quants[0].PullRef != "hf:TestOrg/TestRepo" {
		t.Errorf("quant/pull = %q/%q, want \"\"/hf:TestOrg/TestRepo", report.Quants[0].Quant, report.Quants[0].PullRef)
	}
}

func TestSummarizeRepoQuantsIncompleteShardsExcludedWithNote(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		{Path: "a-Q8_0.gguf", Type: TreeTypeFile, Size: 100, GitOID: testGitOID},
		// Partial shard set: part 2 of 3 is missing.
		{Path: "b-Q5_K_M-00001-of-00003.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
		{Path: "b-Q5_K_M-00003-of-00003.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	if len(report.Quants) != 1 || report.Quants[0].Quant != "Q8_0" {
		t.Fatalf("Quants = %+v, want only the complete Q8_0 set", report.Quants)
	}
	if len(report.Notes) == 0 {
		t.Fatal("no note recorded for the excluded incomplete shard set")
	}
	if !strings.Contains(report.Notes[0], "excluded incomplete shard set") {
		t.Errorf("note = %q, want an exclusion note", report.Notes[0])
	}
}

func TestSummarizeRepoQuantsOnlyIncompleteSetsFails(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		{Path: "b-Q5_K_M-00001-of-00003.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
		{Path: "b-Q5_K_M-00003-of-00003.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
	}
	_, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if !errors.Is(err, ErrNoRepoWeights) {
		t.Fatalf("error = %v, want ErrNoRepoWeights", err)
	}
}

func TestSummarizeRepoQuantsSafetensorsSnapshot(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		{Path: "config.json", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
		{Path: "tokenizer.json", Type: TreeTypeFile, Size: 5, GitOID: testGitOID},
		{Path: "model.safetensors", Type: TreeTypeFile, Size: 1000, GitOID: testGitOID,
			LFS: &TreeLFS{OID: testLFSOID, Size: 1234}},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	if report.Format != FormatSafetensors {
		t.Errorf("Format = %q, want safetensors", report.Format)
	}
	if len(report.Quants) != 1 {
		t.Fatalf("Quants = %+v, want 1 snapshot summary", report.Quants)
	}
	q := report.Quants[0]
	if q.Quant != FormatSafetensors || q.Format != FormatSafetensors || q.ShardCount != 1 {
		t.Errorf("Quants[0] = %+v, want the safetensors snapshot summary", q)
	}
	if q.TotalBytes != 1234 {
		t.Errorf("TotalBytes = %d, want the LFS size 1234", q.TotalBytes)
	}
	if q.PullRef != "hf:TestOrg/TestRepo" {
		t.Errorf("PullRef = %q, want hf:TestOrg/TestRepo (no quant suffix)", q.PullRef)
	}
	if len(q.Files) != 1 || q.Files[0] != "model.safetensors" {
		t.Errorf("Files = %+v, want only the weight file", q.Files)
	}
}

func TestSummarizeRepoQuantsShardedSafetensorsSnapshot(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		{Path: "config.json", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
		{Path: "model.safetensors.index.json", Type: TreeTypeFile, Size: 20, GitOID: testGitOID},
		{Path: "model-00001-of-00002.safetensors", Type: TreeTypeFile, Size: 100, GitOID: testGitOID},
		{Path: "model-00002-of-00002.safetensors", Type: TreeTypeFile, Size: 200, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	if len(report.Quants) != 1 || report.Quants[0].ShardCount != 2 || report.Quants[0].TotalBytes != 300 {
		t.Fatalf("Quants = %+v, want one 2-shard snapshot of 300 bytes", report.Quants)
	}
}

func TestSummarizeRepoQuantsEmptyRepo(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		{Path: "README.md", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
	}
	_, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if !errors.Is(err, ErrNoRepoWeights) {
		t.Fatalf("error = %v, want ErrNoRepoWeights for a model-less repository", err)
	}
}

func TestSummarizeRepoQuantsValidation(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{{Path: "m.gguf", Type: TreeTypeFile, Size: 1, GitOID: testGitOID}}
	bad := []struct {
		name   string
		ref    Ref
		commit string
	}{
		{name: "unpinned commit", ref: testRef(), commit: "main"},
		{name: "empty org", ref: Ref{Repo: "R", Rev: DefaultRev}, commit: testCommit},
		{name: "unnormalized quant", ref: Ref{Org: "O", Repo: "R", Quant: "q4_k_m", Rev: DefaultRev}, commit: testCommit},
		{name: "bad rev", ref: Ref{Org: "O", Repo: "R", Rev: "../escape"}, commit: testCommit},
	}
	for _, tc := range bad {
		_, err := SummarizeRepoQuants(tc.ref, tc.commit, entries)
		if err == nil {
			t.Errorf("SummarizeRepoQuants(%s) succeeded, want error", tc.name)
		}
	}
	// Duplicate tree paths are rejected (plan.go rules).
	dup := []TreeEntry{
		{Path: "m.gguf", Type: TreeTypeFile, Size: 1, GitOID: testGitOID},
		{Path: "m.gguf", Type: TreeTypeFile, Size: 1, GitOID: testGitOID},
	}
	if _, err := SummarizeRepoQuants(testRef(), testCommit, dup); !errors.Is(err, ErrInvalidTreePath) {
		t.Errorf("duplicate path error = %v, want ErrInvalidTreePath", err)
	}
}

func TestSummarizeRepoQuantsExplicitQuantNote(t *testing.T) {
	t.Parallel()
	ref := Ref{Org: "TestOrg", Repo: "TestRepo", Quant: "Q4_K_M", Rev: DefaultRev}
	entries := []TreeEntry{
		{Path: "test-Q4_K_M.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID},
		{Path: "test-Q8_0.gguf", Type: TreeTypeFile, Size: 20, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(ref, testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	// Every quant is listed even though the reference selects one.
	if len(report.Quants) != 2 {
		t.Errorf("Quants = %+v, want both quants listed", report.Quants)
	}
	found := false
	for _, n := range report.Notes {
		if strings.Contains(n, "Q4_K_M") && strings.Contains(n, "every quant") {
			found = true
		}
	}
	if !found {
		t.Errorf("Notes = %+v, want an explicit-quant listing note", report.Notes)
	}
}

// ---------------------------------------------------------------------------
// Resolver.ListRepoQuants (alias expansion + pin-once + tree listing).
// ---------------------------------------------------------------------------

func TestListRepoQuantsAliasExpansionAndPinOnce(t *testing.T) {
	t.Parallel()
	treeJSON := `[
	  {"type":"file","oid":"` + testGitOID + `","size":100,"path":"Q4_K_M/model-00001-of-00002.gguf","lfs":{"oid":"` + testLFSOID + `","size":100}},
	  {"type":"file","oid":"` + testGitOID + `","size":200,"path":"Q4_K_M/model-00002-of-00002.gguf","lfs":{"oid":"` + testLFSOID2 + `","size":200}},
	  {"type":"file","oid":"` + testGitOID + `","size":50,"path":"mmproj-model-f16.gguf"}
	]`
	hub, revisionCalls, treeCalls := newTestResolverHub(t, treeJSON)
	al := &config.Aliases{
		Schema: config.SchemaVersion,
		Entries: map[string]config.AliasEntry{
			"tiny": {HFRef: "hf:TestOrg/TestRepo"},
		},
	}
	r := NewResolver(al, hub)

	report, err := r.ListRepoQuants(context.Background(), "tiny")
	if err != nil {
		t.Fatalf("ListRepoQuants: %v", err)
	}
	if report.InputSpelling != "tiny" {
		t.Errorf("InputSpelling = %q, want the alias spelling", report.InputSpelling)
	}
	if report.Org != "TestOrg" || report.Repo != "TestRepo" {
		t.Errorf("Org/Repo = %q/%q", report.Org, report.Repo)
	}
	if report.ResolvedCommit != testCommit {
		t.Errorf("ResolvedCommit = %q, want the pinned commit", report.ResolvedCommit)
	}
	if revisionCalls.Load() != 1 || treeCalls.Load() != 1 {
		t.Errorf("revision/tree calls = %d/%d, want 1/1 (pin exactly once)", revisionCalls.Load(), treeCalls.Load())
	}
	if len(report.Quants) != 1 || report.Quants[0].Quant != "Q4_K_M" || report.Quants[0].TotalBytes != 300 {
		t.Errorf("Quants = %+v, want the Q4_K_M set of 300 bytes", report.Quants)
	}
	if report.Quants[0].PullRef != "hf:TestOrg/TestRepo:Q4_K_M" {
		t.Errorf("PullRef = %q", report.Quants[0].PullRef)
	}
	if len(report.Projectors) != 1 || report.Projectors[0].Filename != "mmproj-model-f16.gguf" {
		t.Errorf("Projectors = %+v, want the mmproj file", report.Projectors)
	}
}

func TestListRepoQuantsExplicitQuantStillListsAll(t *testing.T) {
	t.Parallel()
	treeJSON := `[
	  {"type":"file","oid":"` + testGitOID + `","size":100,"path":"test-Q4_K_M.gguf"},
	  {"type":"file","oid":"` + testGitOID + `","size":200,"path":"test-Q8_0.gguf"}
	]`
	hub, _, _ := newTestResolverHub(t, treeJSON)
	r := NewResolver(nil, hub)

	report, err := r.ListRepoQuants(context.Background(), "hf:TestOrg/TestRepo:Q4_K_M")
	if err != nil {
		t.Fatalf("ListRepoQuants: %v", err)
	}
	if len(report.Quants) != 2 {
		t.Errorf("Quants = %+v, want every quant of the repository listed", report.Quants)
	}
	if report.CanonicalRef != "hf:TestOrg/TestRepo:Q4_K_M@main" {
		t.Errorf("CanonicalRef = %q", report.CanonicalRef)
	}
	found := false
	for _, n := range report.Notes {
		if strings.Contains(n, "every quant") {
			found = true
		}
	}
	if !found {
		t.Errorf("Notes = %+v, want the explicit-quant note", report.Notes)
	}
}

func TestListRepoQuantsUnknownAlias(t *testing.T) {
	t.Parallel()
	hub, revisionCalls, _ := newTestResolverHub(t, `[]`)
	r := NewResolver(nil, hub)
	_, err := r.ListRepoQuants(context.Background(), "nope")
	if !errors.Is(err, ErrUnknownAlias) {
		t.Fatalf("error = %v, want ErrUnknownAlias", err)
	}
	if revisionCalls.Load() != 0 {
		t.Errorf("unknown alias made %d revision calls, want 0", revisionCalls.Load())
	}
}

func TestListRepoQuantsNilHub(t *testing.T) {
	t.Parallel()
	r := NewResolver(nil, nil)
	_, err := r.ListRepoQuants(context.Background(), "hf:TestOrg/TestRepo")
	if err == nil || !strings.Contains(err.Error(), "nil hub client") {
		t.Fatalf("error = %v, want a nil hub client failure", err)
	}
}

func TestPLETableGuidance(t *testing.T) {
	tree := []TreeEntry{{Type: TreeTypeFile, Path: "Qwen4-35B-A3B-PLE-Q4.gguf"}, {Type: TreeTypeFile, Path: "Qwen4-35B-A3B-PLE-Q8_0.gguf"}, {Type: TreeTypeFile, Path: "Qwen4-35B-A3B-Balanced.strata"}}
	ref := Ref{Org: "org", Repo: "repo"}
	rev := strings.Repeat("c", 40)
	report, err := SummarizeRepoQuants(ref, rev, tree)
	if err != nil || len(report.Notes) != 2 || !strings.Contains(report.Notes[0], PLETableWarning) {
		t.Fatalf("expected PLE guidance, got %+v %v", report, err)
	}
	req := PlanRequest{InputSpelling: ref.String(), Ref: ref, ResolvedCommit: rev, BaseURL: "https://example.org"}
	if _, err := BuildMemberPlan(req, tree); !errors.Is(err, ErrAmbiguousQuant) {
		t.Fatalf("expected ambiguous unqualified pull: %v", err)
	}
	req.Ref.Quant = "Q8_0"
	plan, err := BuildMemberPlan(req, tree)
	if err != nil || len(plan.Members) != 1 || plan.Members[0].RelativePath != tree[1].Path {
		t.Fatalf("expected selected PLE member: %+v %v", plan, err)
	}
	if IsPLETable("Qwen4-35B-A3B-Q8_0.gguf") {
		t.Error("ordinary weights marked PLE")
	}
}
