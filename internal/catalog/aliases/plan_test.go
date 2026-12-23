package aliases

import (
	"errors"
	"fmt"
	"strings"
	"testing"
)

const testPinnedCommit = "0123456789abcdef0123456789abcdef01234567"

// planReq builds a valid PlanRequest for tests.
func planReq(quant string) PlanRequest {
	ref := Ref{Org: "TestOrg", Repo: "TestRepo", Quant: quant, Rev: "main"}
	if quant != "" {
		ref.Quant = NormalizeQuant(quant)
	}
	return PlanRequest{
		InputSpelling:  "hf:TestOrg/TestRepo" + quantSuffix(quant) + "@main",
		Ref:            ref,
		ResolvedCommit: testPinnedCommit,
		BaseURL:        "https://huggingface.co",
	}
}

func quantSuffix(q string) string {
	if q == "" {
		return ""
	}
	return ":" + q
}

// ggufFile builds a file tree entry with LFS metadata.
func ggufFile(p string, size int64, lfsOID string) TreeEntry {
	e := TreeEntry{Path: p, Type: TreeTypeFile, Size: size, GitOID: testGitOID}
	if lfsOID != "" {
		e.LFS = &TreeLFS{OID: lfsOID, Size: size}
	}
	return e
}

func dirEntry(p string) TreeEntry {
	return TreeEntry{Path: p, Type: TreeTypeDirectory}
}

func TestBuildMemberPlanSingleGGUF(t *testing.T) {
	t.Parallel()
	req := planReq("Q4_K_M")
	entries := []TreeEntry{
		dirEntry("Q4_K_M"),
		ggufFile("Qwen3-8B-Q4_K_M.gguf", 5000, testLFSOID),
	}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.InputSpelling != req.InputSpelling {
		t.Errorf("InputSpelling = %q, want %q", plan.InputSpelling, req.InputSpelling)
	}
	if plan.CanonicalRef != "hf:TestOrg/TestRepo:Q4_K_M@main" {
		t.Errorf("CanonicalRef = %q", plan.CanonicalRef)
	}
	if plan.Org != "TestOrg" || plan.Repo != "TestRepo" {
		t.Errorf("Org/Repo = %q/%q", plan.Org, plan.Repo)
	}
	if plan.RequestedRev != "main" || plan.ResolvedCommit != testPinnedCommit {
		t.Errorf("revs = %q/%q", plan.RequestedRev, plan.ResolvedCommit)
	}
	if plan.Quant != "Q4_K_M" {
		t.Errorf("Quant = %q, want Q4_K_M", plan.Quant)
	}
	if plan.Format != "gguf" {
		t.Errorf("Format = %q, want gguf", plan.Format)
	}
	if len(plan.Members) != 1 {
		t.Fatalf("Members = %+v, want 1", plan.Members)
	}
	m := plan.Members[0]
	if m.Role != "model" {
		t.Errorf("Role = %q, want model", m.Role)
	}
	if m.RelativePath != "Qwen3-8B-Q4_K_M.gguf" {
		t.Errorf("RelativePath = %q", m.RelativePath)
	}
	if m.ExpectedSize != 5000 {
		t.Errorf("ExpectedSize = %d, want 5000", m.ExpectedSize)
	}
	if m.ExpectedSHA256 != testLFSOID {
		t.Errorf("ExpectedSHA256 = %q, want the LFS SHA-256", m.ExpectedSHA256)
	}
	wantURL := "https://huggingface.co/TestOrg/TestRepo/resolve/" + testPinnedCommit + "/Qwen3-8B-Q4_K_M.gguf"
	if m.ResolveURL != wantURL {
		t.Errorf("ResolveURL = %q, want %q", m.ResolveURL, wantURL)
	}
}

func TestBuildMemberPlanSplitShards(t *testing.T) {
	t.Parallel()
	// Shards returned out of order must be planned in index order.
	req := planReq("Q4_K_M")
	entries := []TreeEntry{
		ggufFile("Qwen3-8B-Q4_K_M-00003-of-00003.gguf", 300, testLFSOID),
		ggufFile("Qwen3-8B-Q4_K_M-00001-of-00003.gguf", 100, testLFSOID2),
		ggufFile("Qwen3-8B-Q4_K_M-00002-of-00003.gguf", 200, testLFSOID),
	}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if len(plan.Members) != 3 {
		t.Fatalf("Members = %+v, want 3", plan.Members)
	}
	wantPaths := []string{
		"Qwen3-8B-Q4_K_M-00001-of-00003.gguf",
		"Qwen3-8B-Q4_K_M-00002-of-00003.gguf",
		"Qwen3-8B-Q4_K_M-00003-of-00003.gguf",
	}
	for i, want := range wantPaths {
		if plan.Members[i].RelativePath != want {
			t.Errorf("Members[%d] = %q, want %q (index order)", i, plan.Members[i].RelativePath, want)
		}
		if plan.Members[i].Role != "model" {
			t.Errorf("Members[%d].Role = %q, want model", i, plan.Members[i].Role)
		}
	}
}

func TestBuildMemberPlanDirectoryGroupedShards(t *testing.T) {
	t.Parallel()
	req := planReq("Q4_K_M")
	entries := []TreeEntry{
		dirEntry("Q4_K_M"),
		ggufFile("Q4_K_M/model-00001-of-00002.gguf", 100, testLFSOID),
		ggufFile("Q4_K_M/model-00002-of-00002.gguf", 200, testLFSOID2),
	}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if len(plan.Members) != 2 {
		t.Fatalf("Members = %+v, want 2", plan.Members)
	}
	if plan.Members[0].RelativePath != "Q4_K_M/model-00001-of-00002.gguf" {
		t.Errorf("Members[0] = %q", plan.Members[0].RelativePath)
	}
	wantURL := "https://huggingface.co/TestOrg/TestRepo/resolve/" + testPinnedCommit + "/Q4_K_M/model-00001-of-00002.gguf"
	if plan.Members[0].ResolveURL != wantURL {
		t.Errorf("ResolveURL = %q, want %q", plan.Members[0].ResolveURL, wantURL)
	}
}

func TestBuildMemberPlanShardFailures(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		paths   []string
		wantErr error
		wantMsg string
	}{
		{
			name:    "missing part",
			paths:   []string{"m-00001-of-00003.gguf", "m-00002-of-00003.gguf"},
			wantErr: ErrIncompleteShards,
			wantMsg: "missing part 00003",
		},
		{
			name:    "non-contiguous indices",
			paths:   []string{"m-00001-of-00003.gguf", "m-00003-of-00003.gguf"},
			wantErr: ErrIncompleteShards,
			wantMsg: "missing part 00002",
		},
		{
			name:    "inconsistent totals",
			paths:   []string{"m-00001-of-00002.gguf", "m-00002-of-00004.gguf"},
			wantErr: ErrIncompleteShards,
			wantMsg: "inconsistent totals",
		},
		{
			name:    "total below 2",
			paths:   []string{"m-00001-of-00001.gguf"},
			wantErr: ErrIncompleteShards,
			wantMsg: "must be >= 2",
		},
		{
			name: "duplicate part (case-variant extension)",
			paths: []string{
				"m-00001-of-00003.gguf",
				"m-00001-of-00003.GGUF",
				"m-00002-of-00003.gguf",
				"m-00003-of-00003.gguf",
			},
			wantErr: ErrIncompleteShards,
			wantMsg: "duplicate part 1",
		},
		{
			name:    "first shard missing",
			paths:   []string{"m-00002-of-00003.gguf", "m-00003-of-00003.gguf"},
			wantErr: ErrIncompleteShards,
			wantMsg: "missing part 00001",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			req := planReq("Q4_K_M")
			// Place every shard under a quant directory so selection reaches
			// shard-completeness validation.
			var entries []TreeEntry
			for _, p := range tc.paths {
				entries = append(entries, ggufFile("Q4_K_M/"+p, 10, testLFSOID))
			}
			_, err := BuildMemberPlan(req, entries)
			if err == nil {
				t.Fatalf("BuildMemberPlan(%v) succeeded, want %v", tc.paths, tc.wantErr)
			}
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("error = %v, want %v", err, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantMsg) {
				t.Errorf("error = %v, want message containing %q", err, tc.wantMsg)
			}
		})
	}
}

func TestBuildMemberPlanQuantBoundaries(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		ggufFile("repo-Q4_K.gguf", 100, testLFSOID),
		ggufFile("repo-Q4_K_M.gguf", 200, testLFSOID2),
		ggufFile("repo-Q4_K_S.gguf", 300, testLFSOID),
	}
	for _, q := range []string{"Q4_K", "Q4_K_M", "Q4_K_S"} {
		plan, err := BuildMemberPlan(planReq(q), entries)
		if err != nil {
			t.Fatalf("quant %q: BuildMemberPlan: %v", q, err)
		}
		if len(plan.Members) != 1 {
			t.Fatalf("quant %q: Members = %+v, want 1", q, plan.Members)
		}
		want := "repo-" + q + ".gguf"
		if plan.Members[0].RelativePath != want {
			t.Errorf("quant %q: selected %q, want %q (exact token boundary)", q, plan.Members[0].RelativePath, want)
		}
		if plan.Quant != q {
			t.Errorf("quant %q: plan.Quant = %q", q, plan.Quant)
		}
	}
	// A shorter token must NOT match longer quants.
	_, err := BuildMemberPlan(planReq("Q4"), entries)
	if !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("quant Q4 error = %v, want ErrNoMatchingQuant", err)
	}
	// Lowercase request matches case-insensitively.
	plan, err := BuildMemberPlan(planReq("q4_k_m"), entries)
	if err != nil {
		t.Fatalf("quant q4_k_m: %v", err)
	}
	if plan.Members[0].RelativePath != "repo-Q4_K_M.gguf" {
		t.Errorf("quant q4_k_m selected %q", plan.Members[0].RelativePath)
	}
}

func TestBuildMemberPlanQuantInDottedName(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{ggufFile("qwen3-8b.Q4_K_M.gguf", 100, testLFSOID)}
	plan, err := BuildMemberPlan(planReq("Q4_K_M"), entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.Members[0].RelativePath != "qwen3-8b.Q4_K_M.gguf" {
		t.Errorf("selected %q", plan.Members[0].RelativePath)
	}
}

func TestBuildMemberPlanAmbiguousQuant(t *testing.T) {
	t.Parallel()
	// Two distinct complete sets both carrying the Q4_K_M token.
	entries := []TreeEntry{
		ggufFile("A-Q4_K_M-00001-of-00002.gguf", 100, testLFSOID),
		ggufFile("A-Q4_K_M-00002-of-00002.gguf", 100, testLFSOID),
		ggufFile("B-Q4_K_M.gguf", 999, testLFSOID2),
	}
	_, err := BuildMemberPlan(planReq("Q4_K_M"), entries)
	if !errors.Is(err, ErrAmbiguousQuant) {
		t.Fatalf("error = %v, want ErrAmbiguousQuant", err)
	}
	msg := err.Error()
	for _, want := range []string{"A-Q4_K_M-00001-of-00002.gguf", "B-Q4_K_M.gguf"} {
		if !strings.Contains(msg, want) {
			t.Errorf("ambiguous error %q does not list candidate %q", msg, want)
		}
	}
}

func TestExactGGUFSelection(t *testing.T) {
	entries := []TreeEntry{
		ggufFile("old-BF16.gguf", 100, testLFSOID),
		ggufFile("v2/new-BF16-00001-of-00002.gguf", 50, testLFSOID2),
		ggufFile("v2/new-BF16-00002-of-00002.gguf", 50, testLFSOID),
		ggufFile("mmproj-BF16.gguf", 100, testLFSOID),
		ggufFile("other-Q8_0.gguf", 100, testLFSOID),
	}
	req := planReq("BF16")
	req.Options.GGUFFile = entries[2].Path
	plan, err := BuildMemberPlan(req, entries)
	if err != nil || len(plan.Members) != 2 || plan.Members[0].RelativePath != entries[1].Path {
		t.Fatalf("exact selection must preserve the complete shard group: %+v %v", plan, err)
	}
	for _, file := range []string{entries[3].Path, entries[4].Path, "missing.gguf", "../old-BF16.gguf"} {
		req.Options.GGUFFile = file
		if _, err := BuildMemberPlan(req, entries); !errors.Is(err, ErrNoMatchingQuant) {
			t.Errorf("accepted %q or wrong error: %v", file, err)
		}
	}
}

func TestBuildMemberPlanNoMatchingQuant(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		ggufFile("repo-Q4_K_M.gguf", 100, testLFSOID),
		ggufFile("repo-Q8_0.gguf", 200, testLFSOID2),
	}
	_, err := BuildMemberPlan(planReq("IQ4_XS"), entries)
	if !errors.Is(err, ErrNoMatchingQuant) {
		t.Fatalf("error = %v, want ErrNoMatchingQuant", err)
	}
	msg := err.Error()
	for _, want := range []string{"repo-Q4_K_M.gguf", "repo-Q8_0.gguf"} {
		if !strings.Contains(msg, want) {
			t.Errorf("no-match error %q does not list candidate %q", msg, want)
		}
	}
}

func TestBuildMemberPlanEmptyQuantSelection(t *testing.T) {
	t.Parallel()
	// Exactly one GGUF set, no quant requested: select it and record the
	// detected quant identity.
	single := []TreeEntry{ggufFile("Qwen3-8B-Q4_K_M.gguf", 100, testLFSOID)}
	plan, err := BuildMemberPlan(planReq(""), single)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.Quant != "Q4_K_M" {
		t.Errorf("Quant = %q, want detected Q4_K_M", plan.Quant)
	}
	if plan.CanonicalRef != "hf:TestOrg/TestRepo@main" {
		t.Errorf("CanonicalRef = %q", plan.CanonicalRef)
	}

	// Multi-quant repo without a quant request: refuse to guess.
	multi := []TreeEntry{
		ggufFile("repo-Q4_K_M.gguf", 100, testLFSOID),
		ggufFile("repo-Q8_0.gguf", 200, testLFSOID2),
	}
	_, err = BuildMemberPlan(planReq(""), multi)
	if !errors.Is(err, ErrAmbiguousQuant) {
		t.Fatalf("multi-quant error = %v, want ErrAmbiguousQuant", err)
	}
	msg := err.Error()
	if !strings.Contains(msg, "repo-Q4_K_M.gguf") || !strings.Contains(msg, "repo-Q8_0.gguf") {
		t.Errorf("ambiguous error %q does not list all quants", msg)
	}

	// No weight files at all.
	_, err = BuildMemberPlan(planReq(""), []TreeEntry{ggufFile("README.md", 10, "")})
	if !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("empty repo error = %v, want ErrNoMatchingQuant", err)
	}
	_, err = BuildMemberPlan(planReq(""), nil)
	if !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("nil tree error = %v, want ErrNoMatchingQuant", err)
	}
}

func TestBuildMemberPlanNoQuantTokenSet(t *testing.T) {
	t.Parallel()
	// A single set without any quant token: selectable, Quant stays "".
	entries := []TreeEntry{ggufFile("model.gguf", 100, testLFSOID)}
	plan, err := BuildMemberPlan(planReq(""), entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.Quant != "" {
		t.Errorf("Quant = %q, want empty (no quant token)", plan.Quant)
	}
}

func TestBuildMemberPlanNonGGUFAndDirsIgnored(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{
		dirEntry("Q4_K_M"),
		ggufFile("README.md", 10, ""),
		ggufFile(".gitattributes", 1, ""),
		ggufFile("Q4_K_M/model.gguf", 100, testLFSOID),
	}
	plan, err := BuildMemberPlan(planReq("Q4_K_M"), entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if len(plan.Members) != 1 || plan.Members[0].RelativePath != "Q4_K_M/model.gguf" {
		t.Errorf("Members = %+v, want only Q4_K_M/model.gguf", plan.Members)
	}
}

func TestBuildMemberPlanSymlinksNotMembers(t *testing.T) {
	t.Parallel()
	// A symlink entry is never selected as a member, even when named like
	// the requested quant file.
	entries := []TreeEntry{
		{Path: "Q4_K_M.gguf", Type: TreeTypeSymlink, Size: 10, GitOID: testGitOID},
	}
	_, err := BuildMemberPlan(planReq("Q4_K_M"), entries)
	if !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("symlink-only repo error = %v, want ErrNoMatchingQuant", err)
	}
}

func TestProjectorByRelativePath(t *testing.T) {
	entries := []TreeEntry{{Path: "mmproj-f16.gguf"}, {Path: "vision/mmproj-f16.gguf"}}
	for _, want := range []string{"mmproj-f16.gguf", "vision/mmproj-f16.gguf"} {
		got, err := selectMMProj(entries, PlanOptions{IncludeVision: true, MMProjSelector: want})
		if err != nil || got == nil || got.Path != want {
			t.Fatalf("select %q: got %v, %v", want, got, err)
		}
	}
}

func TestBuildMemberPlanMMProj(t *testing.T) {
	t.Parallel()
	weight := ggufFile("repo-Q4_K_M.gguf", 100, testLFSOID)
	mmproj := ggufFile("mmproj-model-f16.gguf", 50, testLFSOID2)

	tests := []struct {
		name    string
		opts    PlanOptions
		entries []TreeEntry
		wantMM  bool
		wantErr error
	}{
		{
			name:    "vision requested, unique projector attached",
			opts:    PlanOptions{IncludeVision: true},
			entries: []TreeEntry{weight, mmproj},
			wantMM:  true,
		},
		{
			name:    "vision not requested, projectors ignored",
			opts:    PlanOptions{},
			entries: []TreeEntry{weight, mmproj},
			wantMM:  false,
		},
		{
			name:    "vision requested, no projectors",
			opts:    PlanOptions{IncludeVision: true},
			entries: []TreeEntry{weight},
			wantErr: ErrNoMatchingMMProj,
		},
		{
			name:    "vision requested, multiple projectors, no selector",
			opts:    PlanOptions{IncludeVision: true},
			entries: []TreeEntry{weight, mmproj, ggufFile("mmproj-other.gguf", 60, testLFSOID)},
			wantErr: ErrAmbiguousMMProj,
		},
		{
			name:    "vision requested, multiple projectors, selector matches one",
			opts:    PlanOptions{IncludeVision: true, MMProjSelector: "f16"},
			entries: []TreeEntry{weight, mmproj, ggufFile("mmproj-other.gguf", 60, testLFSOID)},
			wantMM:  true,
		},
		{
			name:    "vision requested, multiple projectors, selector matches none",
			opts:    PlanOptions{IncludeVision: true, MMProjSelector: "nonexistent"},
			entries: []TreeEntry{weight, mmproj, ggufFile("mmproj-other.gguf", 60, testLFSOID)},
			wantErr: ErrAmbiguousMMProj,
		},
		{
			name:    "vision requested, multiple projectors, selector matches many",
			opts:    PlanOptions{IncludeVision: true, MMProjSelector: "mmproj"},
			entries: []TreeEntry{weight, mmproj, ggufFile("mmproj-other.gguf", 60, testLFSOID)},
			wantErr: ErrAmbiguousMMProj,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			req := planReq("Q4_K_M")
			req.Options = tc.opts
			plan, err := BuildMemberPlan(req, tc.entries)
			if tc.wantErr != nil {
				if err == nil {
					t.Fatalf("BuildMemberPlan succeeded, want %v", tc.wantErr)
				}
				if !errors.Is(err, tc.wantErr) {
					t.Errorf("error = %v, want %v", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("BuildMemberPlan: %v", err)
			}
			mms := 0
			for _, m := range plan.Members {
				if m.Role == "mmproj" {
					mms++
					if m.RelativePath != "mmproj-model-f16.gguf" {
						t.Errorf("mmproj member = %q, want mmproj-model-f16.gguf", m.RelativePath)
					}
				}
			}
			if tc.wantMM && mms != 1 {
				t.Errorf("mmproj members = %d, want 1", mms)
			}
			if !tc.wantMM && mms != 0 {
				t.Errorf("mmproj members = %d, want 0", mms)
			}
			// Weight member always present and first.
			if len(plan.Members) == 0 || plan.Members[0].Role != "model" {
				t.Errorf("first member = %+v, want the model member", plan.Members[0])
			}
		})
	}
}

func TestBuildMemberPlanMMProjOrdering(t *testing.T) {
	t.Parallel()
	req := planReq("Q4_K_M")
	req.Options = PlanOptions{IncludeVision: true}
	entries := []TreeEntry{
		ggufFile("mmproj-model-f16.gguf", 50, testLFSOID2),
		ggufFile("repo-Q4_K_M-00001-of-00002.gguf", 100, testLFSOID),
		ggufFile("repo-Q4_K_M-00002-of-00002.gguf", 100, testLFSOID2),
	}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if len(plan.Members) != 3 {
		t.Fatalf("Members = %+v, want 3", plan.Members)
	}
	if plan.Members[2].Role != "mmproj" {
		t.Errorf("last member role = %q, want mmproj (projectors come after weights)", plan.Members[2].Role)
	}
	if plan.Members[2].RelativePath != "mmproj-model-f16.gguf" {
		t.Errorf("mmproj member = %q", plan.Members[2].RelativePath)
	}
}

func TestBuildMemberPlanPathValidation(t *testing.T) {
	t.Parallel()
	bad := []string{
		"../evil.gguf",
		"dir/../../evil.gguf",
		"/absolute.gguf",
		`back\slash.gguf`,
		"nul\x00byte.gguf",
		"a//b.gguf",
		"dir/./x.gguf",
		"trailing/",
		"tab\tchar.gguf",
	}
	for _, p := range bad {
		entries := []TreeEntry{ggufFile(p, 10, testLFSOID)}
		_, err := BuildMemberPlan(planReq("Q4_K_M"), entries)
		if err == nil {
			t.Fatalf("BuildMemberPlan accepted malicious path %q, want error", p)
		}
		if !errors.Is(err, ErrInvalidTreePath) {
			t.Errorf("path %q error = %v, want ErrInvalidTreePath", p, err)
		}
	}
	// Duplicate paths are rejected even when otherwise valid.
	dup := []TreeEntry{
		ggufFile("Q4_K_M/model.gguf", 10, testLFSOID),
		ggufFile("Q4_K_M/model.gguf", 10, testLFSOID),
	}
	_, err := BuildMemberPlan(planReq("Q4_K_M"), dup)
	if !errors.Is(err, ErrInvalidTreePath) {
		t.Errorf("duplicate path error = %v, want ErrInvalidTreePath", err)
	}
}

func TestBuildMemberPlanResolveURLEscaping(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{ggufFile("Q4_K_M/we#ird.gguf", 10, testLFSOID)}
	plan, err := BuildMemberPlan(planReq("Q4_K_M"), entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	want := "https://huggingface.co/TestOrg/TestRepo/resolve/" + testPinnedCommit + "/Q4_K_M/we%23ird.gguf"
	if plan.Members[0].ResolveURL != want {
		t.Errorf("ResolveURL = %q, want %q", plan.Members[0].ResolveURL, want)
	}
}

func TestBuildMemberPlanNonLFSSHAUnknown(t *testing.T) {
	t.Parallel()
	// A non-LFS file has no trusted SHA-256: ExpectedSHA256 stays empty and
	// the 40-hex Git OID is never used as a digest.
	entries := []TreeEntry{{Path: "model.gguf", Type: TreeTypeFile, Size: 10, GitOID: testGitOID}}
	plan, err := BuildMemberPlan(planReq(""), entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.Members[0].ExpectedSHA256 != "" {
		t.Errorf("ExpectedSHA256 = %q, want empty (Git OID %q must never be used)", plan.Members[0].ExpectedSHA256, testGitOID)
	}
}

func TestBuildMemberPlanRequestValidation(t *testing.T) {
	t.Parallel()
	entries := []TreeEntry{ggufFile("model.gguf", 10, testLFSOID)}

	bad := []struct {
		name   string
		mutate func(*PlanRequest)
	}{
		{"empty input spelling", func(r *PlanRequest) { r.InputSpelling = "" }},
		{"unpinned commit", func(r *PlanRequest) { r.ResolvedCommit = "main" }},
		{"short commit", func(r *PlanRequest) { r.ResolvedCommit = strings.Repeat("a", 39) }},
		{"empty org", func(r *PlanRequest) { r.Ref.Org = "" }},
		{"empty repo", func(r *PlanRequest) { r.Ref.Repo = "" }},
		{"unnormalized quant", func(r *PlanRequest) { r.Ref.Quant = "q4_k_m" }},
		{"invalid base URL", func(r *PlanRequest) { r.BaseURL = "ftp://example.com" }},
		{"traversal org", func(r *PlanRequest) { r.Ref.Org = ".." }},
		{"bad rev", func(r *PlanRequest) { r.Ref.Rev = "../main" }},
	}
	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			req := planReq("")
			tc.mutate(&req)
			_, err := BuildMemberPlan(req, entries)
			if err == nil {
				t.Fatalf("BuildMemberPlan with %s succeeded, want error", tc.name)
			}
		})
	}
}

func TestBuildMemberPlanRevDefaults(t *testing.T) {
	t.Parallel()
	req := planReq("Q4_K_M")
	req.Ref.Rev = "" // manually constructed request without a revision
	entries := []TreeEntry{ggufFile("repo-Q4_K_M.gguf", 10, testLFSOID)}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.RequestedRev != "main" {
		t.Errorf("RequestedRev = %q, want defaulted main", plan.RequestedRev)
	}
	if plan.CanonicalRef != "hf:TestOrg/TestRepo:Q4_K_M@main" {
		t.Errorf("CanonicalRef = %q", plan.CanonicalRef)
	}
}

func TestBuildMemberPlanShardsGroupedBeforeQuantMatching(t *testing.T) {
	t.Parallel()
	// The quant token lives in the shard-group prefix; grouping must happen
	// before quant matching so the whole group is one candidate set.
	entries := []TreeEntry{
		ggufFile("X-Q4_K_M-00001-of-00004.gguf", 100, testLFSOID),
		ggufFile("X-Q4_K_M-00002-of-00004.gguf", 100, testLFSOID),
		ggufFile("X-Q4_K_M-00003-of-00004.gguf", 100, testLFSOID),
		ggufFile("X-Q4_K_M-00004-of-00004.gguf", 100, testLFSOID),
	}
	plan, err := BuildMemberPlan(planReq("Q4_K_M"), entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if len(plan.Members) != 4 {
		t.Fatalf("Members = %d, want 4 shards", len(plan.Members))
	}
	for i, m := range plan.Members {
		want := fmt.Sprintf("X-Q4_K_M-%05d-of-00004.gguf", i+1)
		if m.RelativePath != want {
			t.Errorf("Members[%d] = %q, want %q", i, m.RelativePath, want)
		}
	}
}

func TestQuantCandidateListString(t *testing.T) {
	t.Parallel()
	l := QuantCandidateList{
		{Quant: "Q8_0", Paths: []string{"b.gguf"}},
		{Quant: "", Paths: []string{"a.gguf", "c.gguf"}},
	}
	s := l.String()
	if !strings.Contains(s, "Q8_0 [b.gguf]") {
		t.Errorf("QuantCandidateList.String() = %q, missing Q8_0 entry", s)
	}
	if !strings.Contains(s, "(no quant token) [a.gguf, c.gguf]") {
		t.Errorf("QuantCandidateList.String() = %q, missing unlabeled entry", s)
	}
}
