package aliases

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/llm-manager/llm-manager/internal/safetensors"
)

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

func stFile(p string, size int64, lfsOID string) TreeEntry {
	e := TreeEntry{Path: p, Type: TreeTypeFile, Size: size, GitOID: testGitOID}
	if lfsOID != "" {
		e.LFS = &TreeLFS{OID: lfsOID, Size: size}
	}
	return e
}

func mustRef(t *testing.T, input string) Ref {
	t.Helper()
	ref, err := ParseRef(input)
	if err != nil {
		t.Fatalf("ParseRef(%q): %v", input, err)
	}
	return ref
}

func twoShardIndex(t *testing.T) *safetensors.ShardIndex {
	t.Helper()
	doc := `{"metadata":{"total_size":300},"weight_map":{
	  "model.layers.0.weight": "model-00001-of-00002.safetensors",
	  "model.layers.1.weight": "model-00002-of-00002.safetensors",
	  "lm_head.weight": "model-00002-of-00002.safetensors"
	}}`
	idx, err := safetensors.ParseShardIndex(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseShardIndex: %v", err)
	}
	return &idx
}

// ---------------------------------------------------------------------------
// BuildSafetensorsPlan.
// ---------------------------------------------------------------------------

func TestBuildSafetensorsPlanSingleFile(t *testing.T) {
	t.Parallel()
	ref := mustRef(t, "hf:TestOrg/STRepo")
	tree := []TreeEntry{
		stFile("config.json", 500, testLFSOID),
		stFile("tokenizer.json", 900, testLFSOID),
		stFile("model.safetensors", 4096, testLFSOID2),
	}
	plan, err := BuildSafetensorsPlan(ref, testCommit, "https://hub.example", tree, nil)
	if err != nil {
		t.Fatalf("BuildSafetensorsPlan: %v", err)
	}
	if plan.Format != FormatSafetensors {
		t.Errorf("Format = %q, want safetensors", plan.Format)
	}
	if plan.Quant != "safetensors" {
		t.Errorf("Quant = %q, want safetensors (no quant in ref)", plan.Quant)
	}
	if plan.Org != "TestOrg" || plan.Repo != "STRepo" || plan.ResolvedCommit != testCommit {
		t.Errorf("identity = %s/%s@%s", plan.Org, plan.Repo, plan.ResolvedCommit)
	}
	if plan.CanonicalRef != "hf:TestOrg/STRepo@main" {
		t.Errorf("CanonicalRef = %q", plan.CanonicalRef)
	}
	// Weights first, then config, then tokenizer.
	if len(plan.Members) != 3 {
		t.Fatalf("Members = %+v, want 3", plan.Members)
	}
	if plan.Members[0].Role != RoleModel || plan.Members[0].RelativePath != "model.safetensors" {
		t.Errorf("Members[0] = %+v, want model/model.safetensors", plan.Members[0])
	}
	if plan.Members[0].ExpectedSHA256 != testLFSOID2 {
		t.Errorf("Members[0].ExpectedSHA256 = %q, want the LFS OID", plan.Members[0].ExpectedSHA256)
	}
	if plan.Members[1].Role != RoleConfig || plan.Members[1].RelativePath != "config.json" {
		t.Errorf("Members[1] = %+v, want config/config.json", plan.Members[1])
	}
	if plan.Members[2].Role != RoleTokenizer || plan.Members[2].RelativePath != "tokenizer.json" {
		t.Errorf("Members[2] = %+v, want tokenizer/tokenizer.json", plan.Members[2])
	}
	for _, m := range plan.Members {
		want := "https://hub.example/TestOrg/STRepo/resolve/" + testCommit + "/" + m.RelativePath
		if m.ResolveURL != want {
			t.Errorf("ResolveURL = %q, want %q", m.ResolveURL, want)
		}
	}
}

func TestBuildSafetensorsPlanSharded(t *testing.T) {
	t.Parallel()
	ref := mustRef(t, "hf:TestOrg/STRepo")
	tree := []TreeEntry{
		stFile("config.json", 500, ""),
		stFile("generation_config.json", 100, ""),
		stFile("tokenizer_config.json", 200, ""),
		stFile("merges.txt", 300, ""),
		stFile(ShardIndexFileName, 800, ""),
		stFile("model-00001-of-00002.safetensors", 4096, testLFSOID),
		stFile("model-00002-of-00002.safetensors", 4096, testLFSOID2),
	}
	plan, err := BuildSafetensorsPlan(ref, testCommit, "https://hub.example", tree, twoShardIndex(t))
	if err != nil {
		t.Fatalf("BuildSafetensorsPlan: %v", err)
	}
	if len(plan.Members) != 7 {
		t.Fatalf("Members = %+v, want 7", plan.Members)
	}
	// Two weight shards first (index order).
	if plan.Members[0].Role != RoleModel || plan.Members[0].RelativePath != "model-00001-of-00002.safetensors" {
		t.Errorf("Members[0] = %+v", plan.Members[0])
	}
	if plan.Members[1].Role != RoleModel || plan.Members[1].RelativePath != "model-00002-of-00002.safetensors" {
		t.Errorf("Members[1] = %+v", plan.Members[1])
	}
	// Then config.json, generation_config.json, the shard index, tokenizers.
	roles := []string{}
	for _, m := range plan.Members[2:] {
		roles = append(roles, m.Role+":"+m.RelativePath)
	}
	want := []string{
		"config:config.json",
		"config:generation_config.json",
		"config:" + ShardIndexFileName,
		"tokenizer:merges.txt",
		"tokenizer:tokenizer_config.json",
	}
	if strings.Join(roles, ",") != strings.Join(want, ",") {
		t.Errorf("tail members = %v, want %v", roles, want)
	}
}

func TestBuildSafetensorsPlanShardedMissingShard(t *testing.T) {
	t.Parallel()
	ref := mustRef(t, "hf:TestOrg/STRepo")
	// The index lists two shards but the tree only carries one.
	tree := []TreeEntry{
		stFile("config.json", 500, ""),
		stFile("tokenizer.json", 900, ""),
		stFile(ShardIndexFileName, 800, ""),
		stFile("model-00001-of-00002.safetensors", 4096, testLFSOID),
	}
	_, err := BuildSafetensorsPlan(ref, testCommit, "https://hub.example", tree, twoShardIndex(t))
	if !errors.Is(err, ErrIncompleteShards) {
		t.Fatalf("BuildSafetensorsPlan = %v, want ErrIncompleteShards", err)
	}
	if !strings.Contains(err.Error(), "model-00002-of-00002.safetensors") {
		t.Errorf("error = %v, want it to list the missing shard", err)
	}
}

func TestBuildSafetensorsPlanShardedWithoutIndex(t *testing.T) {
	t.Parallel()
	ref := mustRef(t, "hf:TestOrg/STRepo")
	tree := []TreeEntry{
		stFile("config.json", 500, ""),
		stFile("tokenizer.json", 900, ""),
		stFile(ShardIndexFileName, 800, ""),
	}
	_, err := BuildSafetensorsPlan(ref, testCommit, "https://hub.example", tree, nil)
	if !errors.Is(err, ErrIncompleteShards) {
		t.Fatalf("BuildSafetensorsPlan(nil index) = %v, want ErrIncompleteShards", err)
	}
}

func TestBuildSafetensorsPlanIncompleteSnapshot(t *testing.T) {
	t.Parallel()
	ref := mustRef(t, "hf:TestOrg/STRepo")
	cases := map[string][]TreeEntry{
		"missing config.json": {
			stFile("tokenizer.json", 900, ""),
			stFile("model.safetensors", 4096, testLFSOID),
		},
		"missing tokenizer": {
			stFile("config.json", 500, ""),
			stFile("model.safetensors", 4096, testLFSOID),
		},
		"no weights at all": {
			stFile("config.json", 500, ""),
			stFile("tokenizer.json", 900, ""),
		},
	}
	for name, tree := range cases {
		_, err := BuildSafetensorsPlan(ref, testCommit, "https://hub.example", tree, nil)
		if !errors.Is(err, ErrIncompleteSnapshot) {
			t.Errorf("BuildSafetensorsPlan(%s) = %v, want ErrIncompleteSnapshot", name, err)
		}
	}
}

func TestBuildSafetensorsPlanRejectsUnsafeTree(t *testing.T) {
	t.Parallel()
	ref := mustRef(t, "hf:TestOrg/STRepo")
	tree := []TreeEntry{
		stFile("config.json", 500, ""),
		stFile("tokenizer.json", 900, ""),
		stFile("model.safetensors", 4096, testLFSOID),
		stFile("../escape.safetensors", 10, testLFSOID),
	}
	if _, err := BuildSafetensorsPlan(ref, testCommit, "https://hub.example", tree, nil); !errors.Is(err, ErrInvalidTreePath) {
		t.Fatalf("BuildSafetensorsPlan(traversal) = %v, want ErrInvalidTreePath", err)
	}
}

// ---------------------------------------------------------------------------
// BuildMemberPlan format selection.
// ---------------------------------------------------------------------------

func TestBuildMemberPlanAutoSelectsSafetensors(t *testing.T) {
	t.Parallel()
	req := PlanRequest{
		InputSpelling:  "hf:TestOrg/STRepo",
		Ref:            mustRef(t, "hf:TestOrg/STRepo"),
		ResolvedCommit: testCommit,
		BaseURL:        "https://hub.example",
	}
	// No .gguf files + snapshot marker → safetensors (single-file repo).
	tree := []TreeEntry{
		stFile("config.json", 500, ""),
		stFile("tokenizer.json", 900, ""),
		stFile("model.safetensors", 4096, testLFSOID),
	}
	plan, err := BuildMemberPlan(req, tree)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.Format != FormatSafetensors {
		t.Errorf("Format = %q, want safetensors", plan.Format)
	}
	if plan.InputSpelling != "hf:TestOrg/STRepo" {
		t.Errorf("InputSpelling = %q", plan.InputSpelling)
	}
}

func TestBuildMemberPlanGGUFUnchanged(t *testing.T) {
	t.Parallel()
	req := PlanRequest{
		InputSpelling:  "hf:TestOrg/GGUFRepo",
		Ref:            mustRef(t, "hf:TestOrg/GGUFRepo"),
		ResolvedCommit: testCommit,
		BaseURL:        "https://hub.example",
	}
	tree := []TreeEntry{stFile("repo-Q4_K_M.gguf", 100, testLFSOID)}
	plan, err := BuildMemberPlan(req, tree)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.Format != FormatGGUF {
		t.Errorf("Format = %q, want gguf", plan.Format)
	}
	if len(plan.Members) != 1 || plan.Members[0].Role != RoleModel {
		t.Errorf("Members = %+v", plan.Members)
	}
}

func TestBuildMemberPlanExplicitFormat(t *testing.T) {
	t.Parallel()
	snapshotTree := []TreeEntry{
		stFile("config.json", 500, ""),
		stFile("tokenizer.json", 900, ""),
		stFile("model.safetensors", 4096, testLFSOID),
	}
	ggufTree := []TreeEntry{stFile("repo-Q4_K_M.gguf", 100, testLFSOID)}

	// Explicit "gguf" on a safetensors repo keeps the v1 GGUF behavior:
	// ErrNoMatchingQuant.
	req := PlanRequest{
		InputSpelling:  "hf:TestOrg/STRepo",
		Ref:            mustRef(t, "hf:TestOrg/STRepo"),
		ResolvedCommit: testCommit,
		BaseURL:        "https://hub.example",
		Options:        PlanOptions{Format: FormatGGUF},
	}
	if _, err := BuildMemberPlan(req, snapshotTree); !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("BuildMemberPlan(gguf on safetensors repo) = %v, want ErrNoMatchingQuant", err)
	}

	// Explicit "safetensors" on a GGUF repo plans the snapshot.
	req.Ref = mustRef(t, "hf:TestOrg/GGUFRepo")
	req.InputSpelling = "hf:TestOrg/GGUFRepo"
	req.Options = PlanOptions{Format: FormatSafetensors}
	if _, err := BuildMemberPlan(req, ggufTree); !errors.Is(err, ErrIncompleteSnapshot) {
		t.Errorf("BuildMemberPlan(safetensors on gguf repo) = %v, want ErrIncompleteSnapshot", err)
	}

	// Unknown format is rejected.
	req.Options = PlanOptions{Format: "onnx"}
	if _, err := BuildMemberPlan(req, ggufTree); err == nil {
		t.Error("BuildMemberPlan(format onnx) succeeded, want error")
	}
}

// ---------------------------------------------------------------------------
// Resolver end-to-end over httptest.
// ---------------------------------------------------------------------------

// stMockHub serves the revision + tree endpoints for TestOrg/TestRepo plus
// /resolve/<commit>/<path> content, counting resolve fetches.
type stMockHub struct {
	mu       sync.Mutex
	treeJSON string
	files    map[string][]byte
	// indexFetches counts GETs of the shard index at the pinned commit.
	indexFetches int
	lastIndexURL string
}

func newSTMockHub(t *testing.T, treeJSON string, files map[string][]byte) (*HubClient, *stMockHub) {
	t.Helper()
	h := &stMockHub{treeJSON: treeJSON, files: files}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/TestOrg/TestRepo/revision/main":
			_, _ = fmt.Fprintf(w, `{"sha":%q}`, testCommit)
		case "/api/models/TestOrg/TestRepo/tree/" + testCommit:
			_, _ = fmt.Fprint(w, h.treeJSON)
		case "/TestOrg/TestRepo/resolve/" + testCommit + "/" + ShardIndexFileName:
			h.mu.Lock()
			h.indexFetches++
			h.lastIndexURL = r.URL.Path
			content, ok := h.files[ShardIndexFileName]
			h.mu.Unlock()
			if !ok {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(content)
		default:
			t.Errorf("unexpected request path %q", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	hub, err := NewHubClient(srv.URL, "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	return hub, h
}

func treeEntryJSON(p string, size int64, lfsOID string) string {
	lfs := ""
	if lfsOID != "" {
		lfs = fmt.Sprintf(`,"lfs":{"oid":%q,"size":%d}`, lfsOID, size)
	}
	return fmt.Sprintf(`{"type":"file","oid":%q,"size":%d,"path":%q%s}`, testGitOID, size, p, lfs)
}

func TestResolverSafetensorsSingleFileAutoSelect(t *testing.T) {
	t.Parallel()
	treeJSON := "[" + strings.Join([]string{
		treeEntryJSON("config.json", 500, ""),
		treeEntryJSON("tokenizer.json", 900, testLFSOID),
		treeEntryJSON("model.safetensors", 4096, testLFSOID2),
	}, ",") + "]"
	hub, mock := newSTMockHub(t, treeJSON, nil)
	r := NewResolver(nil, hub)

	plan, err := r.Resolve(context.Background(), "hf:TestOrg/TestRepo", "", PlanOptions{})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if plan.Format != FormatSafetensors {
		t.Errorf("Format = %q, want safetensors", plan.Format)
	}
	if plan.Quant != "safetensors" {
		t.Errorf("Quant = %q", plan.Quant)
	}
	if plan.InputSpelling != "hf:TestOrg/TestRepo" {
		t.Errorf("InputSpelling = %q", plan.InputSpelling)
	}
	if len(plan.Members) != 3 {
		t.Fatalf("Members = %+v, want 3", plan.Members)
	}
	if mock.indexFetches != 0 {
		t.Errorf("single-file repo fetched the shard index %d times, want 0", mock.indexFetches)
	}
}

func TestResolverSafetensorsShardedFetchesIndex(t *testing.T) {
	t.Parallel()
	indexDoc := map[string]any{
		"metadata": map[string]any{"total_size": 8192},
		"weight_map": map[string]string{
			"model.layers.0.weight": "model-00001-of-00002.safetensors",
			"model.layers.1.weight": "model-00002-of-00002.safetensors",
		},
	}
	indexBytes, err := json.Marshal(indexDoc)
	if err != nil {
		t.Fatalf("marshal index: %v", err)
	}
	treeJSON := "[" + strings.Join([]string{
		treeEntryJSON("config.json", 500, ""),
		treeEntryJSON("tokenizer.json", 900, ""),
		treeEntryJSON(ShardIndexFileName, int64(len(indexBytes)), ""),
		treeEntryJSON("model-00001-of-00002.safetensors", 4096, testLFSOID),
		treeEntryJSON("model-00002-of-00002.safetensors", 4096, testLFSOID2),
	}, ",") + "]"
	hub, mock := newSTMockHub(t, treeJSON, map[string][]byte{ShardIndexFileName: indexBytes})
	r := NewResolver(nil, hub)

	plan, err := r.Resolve(context.Background(), "hf:TestOrg/TestRepo", "", PlanOptions{})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if plan.Format != FormatSafetensors {
		t.Errorf("Format = %q, want safetensors", plan.Format)
	}
	// The shard index was fetched exactly once at the pinned commit.
	if mock.indexFetches != 1 {
		t.Fatalf("index fetches = %d, want 1", mock.indexFetches)
	}
	wantURL := "/TestOrg/TestRepo/resolve/" + testCommit + "/" + ShardIndexFileName
	if mock.lastIndexURL != wantURL {
		t.Errorf("index URL = %q, want %q", mock.lastIndexURL, wantURL)
	}
	// Members: 2 shards + config.json + index + tokenizer.
	if len(plan.Members) != 5 {
		t.Fatalf("Members = %+v, want 5", plan.Members)
	}
	if plan.Members[0].Role != RoleModel || plan.Members[0].RelativePath != "model-00001-of-00002.safetensors" {
		t.Errorf("Members[0] = %+v", plan.Members[0])
	}
	if plan.Members[1].Role != RoleModel || plan.Members[1].RelativePath != "model-00002-of-00002.safetensors" {
		t.Errorf("Members[1] = %+v", plan.Members[1])
	}
	var sawIndex bool
	for _, m := range plan.Members[2:] {
		if m.Role == RoleConfig && m.RelativePath == ShardIndexFileName {
			sawIndex = true
		}
	}
	if !sawIndex {
		t.Error("plan does not include the shard index as a config member")
	}
}

func TestResolverSafetensorsMissingShard(t *testing.T) {
	t.Parallel()
	indexDoc := `{"weight_map":{"w":"model-00001-of-00002.safetensors","w2":"model-00002-of-00002.safetensors"}}`
	treeJSON := "[" + strings.Join([]string{
		treeEntryJSON("config.json", 500, ""),
		treeEntryJSON("tokenizer.json", 900, ""),
		treeEntryJSON(ShardIndexFileName, int64(len(indexDoc)), ""),
		treeEntryJSON("model-00001-of-00002.safetensors", 4096, testLFSOID),
		// model-00002-of-00002.safetensors is MISSING.
	}, ",") + "]"
	hub, _ := newSTMockHub(t, treeJSON, map[string][]byte{ShardIndexFileName: []byte(indexDoc)})
	r := NewResolver(nil, hub)
	_, err := r.Resolve(context.Background(), "hf:TestOrg/TestRepo", "", PlanOptions{})
	if !errors.Is(err, ErrIncompleteShards) {
		t.Fatalf("Resolve = %v, want ErrIncompleteShards", err)
	}
}

func TestResolverGGUFRepoUnchanged(t *testing.T) {
	t.Parallel()
	// A repository WITH .gguf files still resolves as GGUF even when it
	// also carries snapshot markers (GGUF wins under auto-selection).
	treeJSON := "[" + strings.Join([]string{
		treeEntryJSON("repo-Q4_K_M.gguf", 100, testLFSOID),
		treeEntryJSON("config.json", 500, ""),
		treeEntryJSON("tokenizer.json", 900, ""),
	}, ",") + "]"
	hub, _ := newSTMockHub(t, treeJSON, nil)
	r := NewResolver(nil, hub)
	plan, err := r.Resolve(context.Background(), "hf:TestOrg/TestRepo", "", PlanOptions{})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if plan.Format != FormatGGUF {
		t.Errorf("Format = %q, want gguf", plan.Format)
	}
	if len(plan.Members) != 1 || plan.Members[0].RelativePath != "repo-Q4_K_M.gguf" {
		t.Errorf("Members = %+v", plan.Members)
	}
}
