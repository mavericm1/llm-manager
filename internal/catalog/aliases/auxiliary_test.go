package aliases

import (
	"errors"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// Auxiliary GGUF classification (Muse Glimmer 1.5 support): speculative-
// decoding drafters (DFlash-2 / MTP), calibration imatrix data and LoRA
// adapters are never standalone weight-set candidates. Shared by
// BuildMemberPlan and SummarizeRepoQuants.
// ---------------------------------------------------------------------------

func TestClassifyAuxiliaryGGUF(t *testing.T) {
	t.Parallel()
	tests := []struct {
		path string
		want string // "" = standalone weight file
	}{
		// Speculative-decoding drafters (DFlash-2, Muse Glimmer 1.5).
		{"dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", auxKindDrafter},
		{"DFLASH-muse-glimmer.gguf", auxKindDrafter},
		{"dflash/model-Q4_K.gguf", auxKindDrafter},
		{"quants/dflash-v2.gguf", auxKindDrafter},
		// MTP draft heads (basename token boundaries).
		{"mtp-head.gguf", auxKindDrafter},
		{"model-mtp.gguf", auxKindDrafter},
		{"model.mtp.gguf", auxKindDrafter},
		{"model_mtp.gguf", auxKindDrafter},
		// Calibration imatrix data.
		{"Muse-Glimmer-1.5-imatrix.gguf", auxKindImatrix},
		{"imatrix-data.gguf", auxKindImatrix},
		// LoRA adapters (token boundaries on the stem).
		{"Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", auxKindLoRA},
		{"model.lora.gguf", auxKindLoRA},
		{"model_lora.gguf", auxKindLoRA},
		{"lora.gguf", auxKindLoRA},
		// Standalone weights stay "".
		{"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", ""},
		{"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", ""},
		{"mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", ""},
		// Substring lookalikes are NOT auxiliary.
		{"flora-8B-Q4_K_M.gguf", ""},         // "lora" without a boundary
		{"mylora-free-model.gguf", ""},       // "lora" glued to a word
		{"dflashy-not.gguf", auxKindDrafter}, // contains "dflash" (accepted)
		{"model-mtpx.gguf", ""},              // "mtp" needs a [-_.] boundary
	}
	for _, tc := range tests {
		if got := classifyAuxiliaryGGUF(tc.path); got != tc.want {
			t.Errorf("classifyAuxiliaryGGUF(%q) = %q, want %q", tc.path, got, tc.want)
		}
	}
}

func TestBuildMemberPlanAuxiliaryExcluded(t *testing.T) {
	t.Parallel()
	// A Muse Glimmer 1.5 repo tree: main weights + vision projector +
	// DFlash-2 drafter + MTP head + LoRA adapter + imatrix data. Only the
	// main weights are a candidate set.
	entries := []TreeEntry{
		ggufFile("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 16000, testLFSOID),
		ggufFile("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 800, testLFSOID),
		ggufFile("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 400, testLFSOID),
		ggufFile("mtp-head.gguf", 300, testLFSOID),
		ggufFile("Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", 200, testLFSOID),
		ggufFile("Muse-Glimmer-1.5-imatrix.gguf", 100, testLFSOID),
	}
	// An empty quant request would be ambiguous if the auxiliary files
	// counted as candidates; they must not.
	req := planReq("")
	plan, err := BuildMemberPlan(req, entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan: %v", err)
	}
	if plan.Quant != "Q4_K" {
		t.Errorf("Quant = %q, want Q4_K (only the main weights are a candidate)", plan.Quant)
	}
	if len(plan.Members) != 1 || plan.Members[0].RelativePath != "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" {
		t.Errorf("Members = %+v, want only the main weights", plan.Members)
	}

	// A quant request that only auxiliary files carry must not match.
	req = planReq("Q4_0")
	if _, err := BuildMemberPlan(req, entries); !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("error = %v, want ErrNoMatchingQuant (auxiliary files are not candidates)", err)
	}

	// A repo with only auxiliary GGUF files has no weight sets at all.
	onlyAux := []TreeEntry{
		ggufFile("dflash-Muse-Glimmer-1.5-30B.gguf", 400, testLFSOID),
		ggufFile("Muse-Glimmer-1.5-LoRA.gguf", 200, testLFSOID),
	}
	if _, err := BuildMemberPlan(planReq(""), onlyAux); !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("error = %v, want ErrNoMatchingQuant for an auxiliary-only tree", err)
	}
}

func TestBuildMemberPlanCompoundUDQuants(t *testing.T) {
	t.Parallel()
	// Unsloth Dynamic compound quants: ":UD-Q4_K_XL" and ":UD-IQ2_M" match
	// files whose stems carry "UD-<quant>", while strict token boundaries
	// still hold ("Q4_K" never matches "Q4_K_XL").
	entries := []TreeEntry{
		ggufFile("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", 16000, testLFSOID),
		ggufFile("muse-glimmer-1.5-30b-ud-iq2_m.gguf", 9000, testLFSOID),
	}
	for _, quant := range []string{"UD-Q4_K_XL", "UD-IQ2_M", "ud-iq2_m"} {
		req := planReq(quant)
		plan, err := BuildMemberPlan(req, entries)
		if err != nil {
			t.Fatalf("BuildMemberPlan(%q): %v", quant, err)
		}
		if len(plan.Members) != 1 {
			t.Fatalf("BuildMemberPlan(%q): members = %+v, want 1", quant, plan.Members)
		}
	}
	// Strict boundary: Q4_K must not match the UD-Q4_K_XL file.
	if _, err := BuildMemberPlan(planReq("Q4_K"), entries); !errors.Is(err, ErrNoMatchingQuant) {
		t.Errorf("error = %v, want ErrNoMatchingQuant for Q4_K vs UD-Q4_K_XL", err)
	}
	// The plain quant token of a compound still matches (token splitting is
	// unchanged): Q4_K_XL resolves to the UD file.
	plan, err := BuildMemberPlan(planReq("Q4_K_XL"), entries)
	if err != nil {
		t.Fatalf("BuildMemberPlan(Q4_K_XL): %v", err)
	}
	if len(plan.Members) != 1 || !strings.HasSuffix(plan.Members[0].RelativePath, "UD-Q4_K_XL.gguf") {
		t.Errorf("Members = %+v, want the UD-Q4_K_XL file", plan.Members)
	}
}

func TestSummarizeRepoQuantsAuxiliaryExcludedWithNotes(t *testing.T) {
	t.Parallel()
	// meta-models-style Muse Glimmer 1.5 tree: main weights + mmproj +
	// DFlash-2 drafter + imatrix data. The drafter and imatrix files are
	// excluded with advisory notes.
	entries := []TreeEntry{
		{Path: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", Type: TreeTypeFile, Size: 16000, GitOID: testGitOID},
		{Path: "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", Type: TreeTypeFile, Size: 800, GitOID: testGitOID},
		{Path: "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", Type: TreeTypeFile, Size: 400, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-imatrix.gguf", Type: TreeTypeFile, Size: 100, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	if len(report.Quants) != 1 {
		t.Fatalf("Quants = %+v, want only the main weights set", report.Quants)
	}
	if report.Quants[0].Quant != "Q4_K" {
		t.Errorf("Quant = %q, want Q4_K", report.Quants[0].Quant)
	}
	if len(report.Projectors) != 1 || report.Projectors[0].Filename != "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" {
		t.Errorf("Projectors = %+v, want the mmproj", report.Projectors)
	}
	joined := strings.Join(report.Notes, "\n")
	if !strings.Contains(joined, "speculative-decoding drafter: dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf") {
		t.Errorf("notes = %q, want a drafter exclusion note", joined)
	}
	if !strings.Contains(joined, "calibration imatrix data: Muse-Glimmer-1.5-imatrix.gguf") {
		t.Errorf("notes = %q, want an imatrix exclusion note", joined)
	}
}

func TestSummarizeRepoQuantsUnslothTreeWithLoRAAndUD(t *testing.T) {
	t.Parallel()
	// unsloth-style tree: UD compound quants + a LoRA adapter. The LoRA
	// file is excluded with a note; the UD files are quant sets.
	entries := []TreeEntry{
		{Path: "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", Type: TreeTypeFile, Size: 16000, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf", Type: TreeTypeFile, Size: 9000, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", Type: TreeTypeFile, Size: 200, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	if len(report.Quants) != 2 {
		t.Fatalf("Quants = %+v, want the two UD sets only", report.Quants)
	}
	// Sorted by TotalBytes asc, then Quant asc: IQ2_M(9000), Q4_K_XL(16000).
	if report.Quants[0].Quant != "IQ2_M" || report.Quants[1].Quant != "Q4_K_XL" {
		t.Errorf("quants = %q/%q, want IQ2_M/Q4_K_XL", report.Quants[0].Quant, report.Quants[1].Quant)
	}
	if report.Quants[0].PullRef != "hf:TestOrg/TestRepo:IQ2_M" {
		t.Errorf("PullRef = %q", report.Quants[0].PullRef)
	}
	joined := strings.Join(report.Notes, "\n")
	if !strings.Contains(joined, "LoRA adapter: Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf") {
		t.Errorf("notes = %q, want a LoRA exclusion note", joined)
	}
}

func TestSummarizeRepoQuantsNewQuantLabels(t *testing.T) {
	t.Parallel()
	// Muse Glimmer 1.5-era quant labels are recognized by the set labeler:
	// NVFP4, MXFP4_MOE, TQ1_0, TQ2_0, F8_E4M3, PTQ1_0.
	entries := []TreeEntry{
		{Path: "Muse-Glimmer-1.5-30B-NVFP4.gguf", Type: TreeTypeFile, Size: 16000, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-30B-MXFP4_MOE.gguf", Type: TreeTypeFile, Size: 15000, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-30B-TQ1_0.gguf", Type: TreeTypeFile, Size: 14000, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-30B-TQ2_0.gguf", Type: TreeTypeFile, Size: 13000, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-30B-F8_E4M3.gguf", Type: TreeTypeFile, Size: 12000, GitOID: testGitOID},
		{Path: "Muse-Glimmer-1.5-30B-PTQ1_0.gguf", Type: TreeTypeFile, Size: 11000, GitOID: testGitOID},
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil {
		t.Fatalf("SummarizeRepoQuants: %v", err)
	}
	// Sorted by TotalBytes asc: PTQ1_0(11000), F8_E4M3(12000), TQ2_0(13000),
	// TQ1_0(14000), MXFP4_MOE(15000), NVFP4(16000).
	names := []string{"PTQ1_0", "F8_E4M3", "TQ2_0", "TQ1_0", "MXFP4_MOE", "NVFP4"}
	if len(report.Quants) != len(names) {
		t.Fatalf("Quants = %+v, want %d sets", report.Quants, len(names))
	}
	for i, name := range names {
		if report.Quants[i].Quant != name {
			t.Errorf("Quants[%d].Quant = %q, want %q", i, report.Quants[i].Quant, name)
		}
	}
}

func TestAllCompanionsKeepsWeightSelection(t *testing.T) {
	entries := []TreeEntry{}
	for _, name := range []string{"model-Q4_K_M.gguf", "model-Q8_0.gguf", "mmproj-F16.gguf", "dflash/a.gguf", "dflash/b.gguf", "mtp-head.gguf", "config.json", "params", "template", "README.md", "notebook.ipynb"} {
		entries = append(entries, ggufFile(name, 100, testLFSOID))
	}
	req := planReq("Q4_K_M")
	req.Options.Companions = []string{"all"}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil || len(plan.Members) != 7 || plan.Members[0].RelativePath != "model-Q4_K_M.gguf" {
		t.Fatalf("members %v, err %v", plan.Members, err)
	}
	want := []string{"config.json", "dflash/a.gguf", "dflash/b.gguf", "mtp-head.gguf", "params", "template"}
	for i, m := range plan.Members[1:] {
		if m.Role != RoleCompanion || m.RelativePath != want[i] {
			t.Errorf("unexpected companion[%d] %v, want %s", i, m, want[i])
		}
	}
	// Duplicate / overlapping selectors must deduplicate cleanly.
	req.Options.Companions = []string{"mtp", "mtp-head.gguf", "template", "template"}
	plan, err = BuildMemberPlan(req, entries)
	if err != nil || len(plan.Members) != 3 {
		t.Fatalf("dedup members %v, err %v", plan.Members, err)
	}
	// --companion all on a weight-only repo with zero companions must fail.
	weightOnly := []TreeEntry{ggufFile("model-Q4_K_M.gguf", 100, testLFSOID)}
	req.Options.Companions = []string{"all"}
	if _, err := BuildMemberPlan(req, weightOnly); err == nil {
		t.Fatal("--companion all succeeded on repository with no companions")
	}
}

func TestGGUFSupportFiles(t *testing.T) {
	var entries []TreeEntry
	for _, name := range []string{"config.json", "params", "template", "README.md", "notebook.ipynb", "gpt-oss-20b-Q4_K_M.gguf"} {
		entries = append(entries, ggufFile(name, 100, testLFSOID))
	}
	report, err := SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil || len(report.Companions) != 3 || len(report.Quants) != 1 {
		t.Fatalf("unexpected listing %+v: %v", report, err)
	}
	req := planReq("Q4_K_M")
	req.Options.Companions = []string{"template", "config.json"}
	plan, err := BuildMemberPlan(req, entries)
	if err != nil || len(plan.Members) != 3 || plan.Members[1].RelativePath != "template" || plan.Members[2].RelativePath != "config.json" {
		t.Fatalf("selected files %+v: %v", plan, err)
	}
	entries[len(entries)-1].Path = "model.safetensors"
	report, err = SummarizeRepoQuants(testRef(), testCommit, entries)
	if err != nil || len(report.Companions) != 0 {
		t.Fatalf("snapshot listing %+v: %v", report, err)
	}
}

func TestSupportFileDigest(t *testing.T) {
	entry := TreeEntry{Path: "template", Size: 6, GitOID: "ce013625030ba8dba906f756967f9e9ca394464a"}
	if digest, err := verifiedSupportDigest(entry, []byte("hello\n")); err != nil || digest != "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03" {
		t.Fatalf("%s: %v", digest, err)
	}
	if _, err := verifiedSupportDigest(entry, []byte("other\n")); err == nil {
		t.Fatal("accepted different content of the same size")
	}
}
