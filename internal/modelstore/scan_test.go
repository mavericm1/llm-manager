package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/store"
)

// writeFile writes content to path (creating parent directories).
func writeFile(t *testing.T, path string, content []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// buildLLaMaGGUF builds a minimal valid llama GGUF declaring
// general.file_type (fileType 0 = no file_type key).
func buildLLaMaGGUF(t *testing.T, fileType uint32) []byte {
	t.Helper()
	return buildSyntheticGGUF(t, "llama", 8, func(b *ggufBuilder) {
		if fileType != 0 {
			b.kvUint("general.file_type", 4, uint64(fileType))
		}
		b.kvUint("llama.block_count", 4, 2)
	})
}

// ---------------------------------------------------------------------------
// Split GGUF sibling discovery in Import.
// ---------------------------------------------------------------------------

// TestImportSplitShardsSymlink verifies that importing ANY shard of a split
// GGUF set auto-discovers and materializes ALL sibling shards (symlink
// mode): both shards become "model" members and ResolveMembers maps them
// to weights-shard.
func TestImportSplitShardsSymlink(t *testing.T) {
	dir := t.TempDir()
	s1 := filepath.Join(dir, "Model-Q4_K_M-00001-of-00002.gguf")
	s2 := filepath.Join(dir, "Model-Q4_K_M-00002-of-00002.gguf")
	writeFile(t, s1, buildShardGGUF(t, 0, 2, 4))
	writeFile(t, s2, buildShardGGUF(t, 1, 2, 4))

	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()

	set, err := ms.Import(ctx, s1, ImportOptions{Quant: "q4_k_m"})
	if err != nil {
		t.Fatalf("Import(shard 1): %v", err)
	}
	if len(set.Members) != 2 {
		t.Fatalf("Members = %d, want 2 (both shards)", len(set.Members))
	}
	for i, mem := range set.Members {
		if mem.Role != "model" {
			t.Errorf("member %d role = %q, want model", i, mem.Role)
		}
		wantBase := []string{filepath.Base(s1), filepath.Base(s2)}[i]
		if mem.RelativePath != wantBase {
			t.Errorf("member %d path = %q, want %q", i, mem.RelativePath, wantBase)
		}
		if mem.SymlinkTarget == "" {
			t.Errorf("member %d has no symlink target", i)
		}
	}
	// Repo derives from the shard prefix (no -00001-of-00002 suffix).
	if set.Repo != "model-q4_k_m" {
		t.Errorf("Repo = %q, want model-q4_k_m", set.Repo)
	}

	// ResolveMembers maps multiple "model" members to weights-shard.
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers: %v", err)
	}
	if len(resolved) != 2 {
		t.Fatalf("resolved = %d, want 2", len(resolved))
	}
	for i, r := range resolved {
		if r.Role != "weights-shard" {
			t.Errorf("resolved %d role = %q, want weights-shard", i, r.Role)
		}
	}

	// Both managed paths are symlinks to the canonical shard targets.
	for i, mem := range set.Members {
		managed := filepath.Join(paths.DataHome(), set.BaseDir, mem.RelativePath)
		li, lerr := os.Lstat(managed)
		if lerr != nil {
			t.Fatalf("lstat managed shard %d: %v", i, lerr)
		}
		if li.Mode()&os.ModeSymlink == 0 {
			t.Errorf("managed shard %d is not a symlink", i)
		}
		target, rerr := os.Readlink(managed)
		if rerr != nil || target != mem.SymlinkTarget {
			t.Errorf("managed shard %d target = %q (%v), want %q", i, target, rerr, mem.SymlinkTarget)
		}
	}

	// Importing the OTHER shard yields the identical published set.
	set2, err := ms.Import(ctx, s2, ImportOptions{Quant: "q4_k_m"})
	if err != nil {
		t.Fatalf("Import(shard 2): %v", err)
	}
	if set2.SetDigest != set.SetDigest {
		t.Errorf("re-import digest = %q, want %q", set2.SetDigest, set.SetDigest)
	}
}

// TestImportSplitShardsCopy verifies copy mode materializes every shard as
// a regular file with the exact content.
func TestImportSplitShardsCopy(t *testing.T) {
	dir := t.TempDir()
	s1 := filepath.Join(dir, "Big-Model-IQ4_XS-00001-of-00002.gguf")
	s2 := filepath.Join(dir, "Big-Model-IQ4_XS-00002-of-00002.gguf")
	c1, c2 := buildShardGGUF(t, 0, 2, 4), buildShardGGUF(t, 1, 2, 4)
	writeFile(t, s1, c1)
	writeFile(t, s2, c2)

	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, s1, ImportOptions{Copy: true, Quant: "iq4_xs"})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if set.Origin != store.OriginImportCopy {
		t.Errorf("Origin = %q, want import-copy", set.Origin)
	}
	if len(set.Members) != 2 {
		t.Fatalf("Members = %d, want 2", len(set.Members))
	}
	for i, want := range [][]byte{c1, c2} {
		p := filepath.Join(paths.DataHome(), set.BaseDir, set.Members[i].RelativePath)
		data, rerr := os.ReadFile(p)
		if rerr != nil {
			t.Fatalf("read managed shard %d: %v", i, rerr)
		}
		if sha256Hex(data) != sha256Hex(want) {
			t.Errorf("managed shard %d content mismatch", i)
		}
		li, lerr := os.Lstat(p)
		if lerr != nil || li.Mode()&os.ModeSymlink != 0 {
			t.Errorf("managed shard %d is not a regular file", i)
		}
	}
}

// TestImportSplitShardMissingFails verifies a missing sibling shard fails
// the import loudly (a split set is never partially imported).
func TestImportSplitShardMissingFails(t *testing.T) {
	dir := t.TempDir()
	s1 := filepath.Join(dir, "Model-00001-of-00002.gguf")
	writeFile(t, s1, buildShardGGUF(t, 0, 2, 4))
	// The sibling "Model-00002-of-00002.gguf" is deliberately absent.

	ms, _ := newTestManager(t, "", nil)
	_, err := ms.Import(context.Background(), s1, ImportOptions{})
	if err == nil {
		t.Fatal("Import with a missing sibling shard succeeded, want error")
	}
	if !strings.Contains(err.Error(), "incomplete") && !strings.Contains(err.Error(), "missing") {
		t.Errorf("error = %v, want it to report the missing shard", err)
	}
	doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
	if rerr != nil {
		t.Fatalf("read inventory: %v", rerr)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("inventory has %d sets, want 0 (nothing published)", len(doc.Sets))
	}
}

// ---------------------------------------------------------------------------
// ScanDirectory.
// ---------------------------------------------------------------------------

// TestScanDirectory exercises the full discovery pipeline: standalone and
// split GGUFs, auto-paired mmproj, skipped auxiliary files, hidden
// directories, alias-collision disambiguation and safetensors snapshots.
func TestScanDirectory(t *testing.T) {
	root := realTempDir(t)

	// 1. Standalone GGUF with a header file_type (Q4_K_M = 15).
	writeFile(t, filepath.Join(root, "single.gguf"), buildLLaMaGGUF(t, 15))

	// 2. Vision model + exactly one mmproj in its directory.
	writeFile(t, filepath.Join(root, "vision", "qwen2vl.gguf"), buildLLaMaGGUF(t, 1))
	writeFile(t, filepath.Join(root, "vision", "mmproj-f16.gguf"), buildMMProjGGUF(t))

	// 3. Split 2-shard GGUF + companion mmproj in its directory.
	writeFile(t, filepath.Join(root, "split", "Qwen4-35B-A3B-AD-Q4_K_M-00001-of-00002.gguf"), buildShardGGUF(t, 0, 2, 4))
	writeFile(t, filepath.Join(root, "split", "Qwen4-35B-A3B-AD-Q4_K_M-00002-of-00002.gguf"), buildShardGGUF(t, 1, 2, 4))
	writeFile(t, filepath.Join(root, "split", "mmproj-F16.gguf"), buildMMProjGGUF(t))

	// 4. Auxiliary files that must be skipped, never candidates.
	writeFile(t, filepath.Join(root, "junk", "imatrix.gguf"), []byte("calibration data"))
	writeFile(t, filepath.Join(root, "junk", "mtp-draft.gguf"), []byte("draft head"))
	writeFile(t, filepath.Join(root, "junk", "Model-Dflash.gguf"), []byte("draft head"))

	// 5. Hidden directories are never scanned.
	writeFile(t, filepath.Join(root, ".cache", "hidden.gguf"), buildLLaMaGGUF(t, 15))

	// 6. Alias collision across two folders (same filename stem).
	writeFile(t, filepath.Join(root, "collide", "same.gguf"), buildLLaMaGGUF(t, 1))
	writeFile(t, filepath.Join(root, "other", "same.gguf"), buildLLaMaGGUF(t, 1))

	// 7. Safetensors snapshot directory.
	st := filepath.Join(root, "stsnap")
	writeFile(t, filepath.Join(st, "config.json"), []byte(`{"model_type":"llama"}`))
	writeFile(t, filepath.Join(st, "tokenizer.json"), []byte(`{"version":"1.0"}`))
	writeFile(t, filepath.Join(st, "model.safetensors"), []byte("weights"))

	// 8. Incomplete split set: only shard 1 exists.
	writeFile(t, filepath.Join(root, "inc", "Broken-00001-of-00002.gguf"), buildShardGGUF(t, 0, 2, 4))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}

	byAlias := map[string]ScannedCandidate{}
	for _, c := range res.Candidates {
		byAlias[c.Alias] = c
	}
	if len(res.Candidates) != 6 {
		t.Fatalf("candidates = %d (%v), want 6", len(res.Candidates), candidateAliases(res))
	}

	// Standalone GGUF: quant from the header file_type.
	single := byAlias["single"]
	if single.Format != "gguf" || single.Quant != "Q4_K_M" || len(single.ShardPaths) != 1 {
		t.Errorf("single candidate = %+v", single)
	}

	// Vision model with the auto-paired mmproj.
	vision := byAlias["qwen2vl"]
	if vision.MMProjPath != filepath.Join(root, "vision", "mmproj-f16.gguf") {
		t.Errorf("qwen2vl mmproj = %q, want the paired projector", vision.MMProjPath)
	}

	// Split group: both shards, prefix-derived alias, paired mmproj.
	splitAlias := "qwen4-35b-a3b-ad-q4_k_m"
	split := byAlias[splitAlias]
	if len(split.ShardPaths) != 2 {
		t.Fatalf("split shards = %d, want 2", len(split.ShardPaths))
	}
	if split.Quant != "Q4_K_M" {
		t.Errorf("split quant = %q, want Q4_K_M", split.Quant)
	}
	if split.MMProjPath != filepath.Join(root, "split", "mmproj-F16.gguf") {
		t.Errorf("split mmproj = %q, want the paired projector", split.MMProjPath)
	}
	if !strings.HasPrefix(split.ShardPaths[0], filepath.Join(root, "split")) ||
		!strings.HasSuffix(split.ShardPaths[0], "00001-of-00002.gguf") {
		t.Errorf("split primary = %q", split.ShardPaths[0])
	}

	// Alias collision: both disambiguated by their parent directory.
	if _, ok := byAlias["collide-same"]; !ok {
		t.Errorf("missing disambiguated alias collide-same (aliases: %v)", candidateAliases(res))
	}
	if _, ok := byAlias["other-same"]; !ok {
		t.Errorf("missing disambiguated alias other-same (aliases: %v)", candidateAliases(res))
	}
	if _, ok := byAlias["same"]; ok {
		t.Error("bare colliding alias 'same' survived disambiguation")
	}

	// Safetensors snapshot candidate.
	stCand := byAlias["stsnap"]
	if stCand.Format != "safetensors" || stCand.Quant != "safetensors" {
		t.Errorf("safetensors candidate = %+v", stCand)
	}

	// Skipped: auxiliary files, incomplete shards — and NOT .cache.
	skipReason := map[string]string{}
	for _, s := range res.Skipped {
		skipReason[s.Path] = s.Reason
	}
	if r, ok := skipReason[filepath.Join(root, "junk", "imatrix.gguf")]; !ok || !strings.Contains(r, "imatrix") {
		t.Errorf("imatrix skip = %q, want an imatrix reason", r)
	}
	if r, ok := skipReason[filepath.Join(root, "junk", "mtp-draft.gguf")]; !ok || !strings.Contains(r, "MTP") {
		t.Errorf("mtp skip = %q, want an MTP reason", r)
	}
	if r, ok := skipReason[filepath.Join(root, "junk", "Model-Dflash.gguf")]; !ok || !strings.Contains(strings.ToLower(r), "draft") {
		t.Errorf("dflash skip = %q, want a draft-head reason", r)
	}
	if r, ok := skipReason[filepath.Join(root, "inc", "Broken-00001-of-00002.gguf")]; !ok || !strings.Contains(r, "incomplete split GGUF shards") {
		t.Errorf("incomplete shard skip = %q, want 'incomplete split GGUF shards'", r)
	}
	for _, s := range res.Skipped {
		if strings.Contains(s.Path, string(os.PathSeparator)+".cache") {
			t.Errorf("hidden .cache content leaked into Skipped: %s", s.Path)
		}
		if strings.Contains(s.Path, string(os.PathSeparator)+".cache") {
			t.Errorf("hidden .cache content scanned: %s", s.Path)
		}
	}
	for _, c := range res.Candidates {
		for _, p := range c.ShardPaths {
			if strings.Contains(p, ".cache") {
				t.Errorf("hidden .cache content became a candidate: %s", p)
			}
		}
	}
}

// TestScanDirectoryFollowsRootSymlink verifies the top-level root symlink
// is followed.
func TestScanDirectoryFollowsRootSymlink(t *testing.T) {
	real := t.TempDir()
	writeFile(t, filepath.Join(real, "model.gguf"), buildLLaMaGGUF(t, 15))
	link := filepath.Join(t.TempDir(), "rootlink")
	if err := os.Symlink(real, link); err != nil {
		t.Fatalf("symlink: %v", err)
	}
	res, err := ScanDirectory(link)
	if err != nil {
		t.Fatalf("ScanDirectory(symlink root): %v", err)
	}
	if len(res.Candidates) != 1 || res.Candidates[0].Alias != "model" {
		t.Errorf("candidates = %v, want the single model through the symlink", candidateAliases(res))
	}
}

// TestScanDirectoryRejectsFile verifies a non-directory root fails.
func TestScanDirectoryRejectsFile(t *testing.T) {
	f := filepath.Join(t.TempDir(), "file.gguf")
	writeFile(t, f, buildLLaMaGGUF(t, 15))
	if _, err := ScanDirectory(f); err == nil {
		t.Fatal("ScanDirectory(file) succeeded, want error")
	}
}

// TestScanDirectoryProjectorHeaderSkip verifies a GGUF whose header
// declares a projector architecture (clip) is skipped even when its
// filename does not contain "mmproj".
func TestScanDirectoryProjectorHeaderSkip(t *testing.T) {
	dir := t.TempDir()
	writeFile(t, filepath.Join(dir, "vision-tower.gguf"), buildMMProjGGUF(t))
	res, err := ScanDirectory(dir)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 0 {
		t.Errorf("candidates = %v, want none", candidateAliases(res))
	}
	if len(res.Skipped) != 1 || !strings.Contains(res.Skipped[0].Reason, "projector") {
		t.Errorf("skipped = %+v, want a projector skip", res.Skipped)
	}
}

// TestScanDirectoryOrgPrefixDisambiguation verifies the Hugging Face
// "<org>/<repo>-GGUF/<repo>.gguf" collision shape: when the immediate
// parent folder merely repeats the repo name, the colliding alias walks up
// one more segment to the distinct org prefix instead of repeating the
// repo name twice.
func TestScanDirectoryOrgPrefixDisambiguation(t *testing.T) {
	root := t.TempDir()

	// Real-world shape: jakeatx/Qwen4-...-GGUF/Qwen4-....gguf vs
	// qwen4/Qwen4-....gguf (plus a bare-stem pair in the same orgs).
	writeFile(t, filepath.Join(root, "jakeatx", "Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF", "Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf"), buildLLaMaGGUF(t, 15))
	writeFile(t, filepath.Join(root, "jakeatx", "foo-GGUF", "foo.gguf"), buildLLaMaGGUF(t, 1))
	writeFile(t, filepath.Join(root, "qwen4", "Qwen4-35B-A3B-ATX-24GB-4.6bpw.gguf"), buildLLaMaGGUF(t, 15))
	writeFile(t, filepath.Join(root, "qwen4", "foo.gguf"), buildLLaMaGGUF(t, 1))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 4 {
		t.Fatalf("candidates = %d (%v), want 4", len(res.Candidates), candidateAliases(res))
	}
	byAlias := map[string]ScannedCandidate{}
	for _, c := range res.Candidates {
		byAlias[c.Alias] = c
	}

	// The "<repo>-GGUF" wrapper folder walks up to the org segment.
	wantJakeatxQwen4 := "jakeatx-qwen4-35b-a3b-atx-24gb-4.6bpw"
	if _, ok := byAlias[wantJakeatxQwen4]; !ok {
		t.Errorf("missing org-prefixed alias %q (aliases: %v)", wantJakeatxQwen4, candidateAliases(res))
	}
	if _, ok := byAlias["jakeatx-foo"]; !ok {
		t.Errorf("missing alias jakeatx-foo (aliases: %v)", candidateAliases(res))
	}
	// The org-folder copies keep their plain "<org>-<alias>" form.
	if _, ok := byAlias["qwen4-qwen4-35b-a3b-atx-24gb-4.6bpw"]; !ok {
		t.Errorf("missing alias qwen4-qwen4-35b-a3b-atx-24gb-4.6bpw (aliases: %v)", candidateAliases(res))
	}
	if _, ok := byAlias["qwen4-foo"]; !ok {
		t.Errorf("missing alias qwen4-foo (aliases: %v)", candidateAliases(res))
	}
	// No bare or repo-name-doubled aliases survive.
	for _, bad := range []string{"foo", "qwen4-35b-a3b-atx-24gb-4.6bpw", "qwen4-35b-a3b-atx-24gb-4.6bpw-gguf-qwen4-35b-a3b-atx-24gb-4.6bpw"} {
		if _, ok := byAlias[bad]; ok {
			t.Errorf("alias %q should not survive disambiguation", bad)
		}
	}
	// Every alias is globally unique.
	seen := map[string]bool{}
	for _, c := range res.Candidates {
		if seen[c.Alias] {
			t.Errorf("duplicate alias %q", c.Alias)
		}
		seen[c.Alias] = true
	}
}

// TestScanDirectoryOrgWalkStopsBelowRoot verifies the org-prefix walk-up
// never crosses above the scan root: a "<repo>-GGUF" folder directly in
// the root falls back to the plain "<parent>-<alias>" form.
func TestScanDirectoryOrgWalkStopsBelowRoot(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "models")

	writeFile(t, filepath.Join(root, "foo-GGUF", "foo.gguf"), buildLLaMaGGUF(t, 1))
	writeFile(t, filepath.Join(root, "foo.gguf"), buildLLaMaGGUF(t, 1))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 2 {
		t.Fatalf("candidates = %d (%v), want 2", len(res.Candidates), candidateAliases(res))
	}
	byAlias := map[string]ScannedCandidate{}
	for _, c := range res.Candidates {
		byAlias[c.Alias] = c
	}
	// The wrapper folder's alias keeps the parent form (the walk-up would
	// escape the root); the bare file gets the root directory's name.
	if _, ok := byAlias["foo-gguf-foo"]; !ok {
		t.Errorf("missing alias foo-gguf-foo (aliases: %v)", candidateAliases(res))
	}
	if _, ok := byAlias["models-foo"]; !ok {
		t.Errorf("missing alias models-foo (aliases: %v)", candidateAliases(res))
	}
}

// TestScanDirectoryNestedQuantSubdirMMProj verifies the Hugging Face pull
// layout of the bug report: a pinned revision directory holding
// mmproj-F32.gguf at its root plus a quantization subdirectory with a
// complete split-shard set. The ancestor projector pairs with the shard
// set below it, the shards form ONE candidate (never duplicated per
// shard) and the projector is never reported as skipped.
func TestScanDirectoryNestedQuantSubdirMMProj(t *testing.T) {
	root := realTempDir(t)
	revDir := filepath.Join(root, "unsloth", "Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad")
	mm := filepath.Join(revDir, "mmproj-F32.gguf")
	s1 := filepath.Join(revDir, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
	s2 := filepath.Join(revDir, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
	writeFile(t, mm, buildMMProjGGUF(t))
	writeFile(t, s1, buildShardGGUF(t, 0, 2, 4))
	writeFile(t, s2, buildShardGGUF(t, 1, 2, 4))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 1 {
		t.Fatalf("candidates = %d (%v), want exactly 1 (the shard set is ONE model)", len(res.Candidates), candidateAliases(res))
	}
	c := res.Candidates[0]
	if c.Alias != "qwen4-35b-a3b-ud-q4_k_xl" {
		t.Errorf("alias = %q, want qwen4-35b-a3b-ud-q4_k_xl", c.Alias)
	}
	if c.Quant != "Q4_K_XL" {
		t.Errorf("quant = %q, want Q4_K_XL", c.Quant)
	}
	if len(c.ShardPaths) != 2 || c.ShardPaths[0] != s1 || c.ShardPaths[1] != s2 {
		t.Errorf("shards = %v, want [%s %s] in index order", c.ShardPaths, s1, s2)
	}
	if c.MMProjPath != mm {
		t.Errorf("mmproj = %q, want the ancestor projector %q", c.MMProjPath, mm)
	}
	// TotalBytes covers every shard PLUS the paired ancestor projector.
	var want int64
	for _, p := range []string{s1, s2, mm} {
		fi, serr := os.Stat(p)
		if serr != nil {
			t.Fatalf("stat %s: %v", p, serr)
		}
		want += fi.Size()
	}
	if c.TotalBytes != want {
		t.Errorf("TotalBytes = %d, want %d (shards + mmproj)", c.TotalBytes, want)
	}
	// The paired projector is never a skipped file.
	for _, s := range res.Skipped {
		if s.Path == mm {
			t.Errorf("paired projector reported as skipped: %s", s.Reason)
		}
	}
	if len(res.Skipped) != 0 {
		t.Errorf("skipped = %+v, want none for this layout", res.Skipped)
	}
}

// TestScanDirectoryAncestorMMProjAmbiguous verifies that an ancestor
// projector with SEVERAL unpaired weight groups below it and no stem
// match is skipped — a wrong projector is NEVER attached.
func TestScanDirectoryAncestorMMProjAmbiguous(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "repo", "mmproj-F32.gguf"), buildMMProjGGUF(t))
	writeFile(t, filepath.Join(root, "repo", "q4", "Alpha-Model-Q4_K_M.gguf"), buildLLaMaGGUF(t, 15))
	writeFile(t, filepath.Join(root, "repo", "q8", "Beta-Model-Q8_0.gguf"), buildLLaMaGGUF(t, 8))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 2 {
		t.Fatalf("candidates = %d (%v), want 2", len(res.Candidates), candidateAliases(res))
	}
	for _, c := range res.Candidates {
		if c.MMProjPath != "" {
			t.Errorf("candidate %s got projector %q, want none (ambiguous)", c.Alias, c.MMProjPath)
		}
	}
	found := false
	for _, s := range res.Skipped {
		if strings.Contains(s.Reason, "vision projector") && strings.Contains(s.Reason, "unambiguous") {
			found = true
		}
	}
	if !found {
		t.Errorf("skipped = %+v, want an ambiguous-projector skip", res.Skipped)
	}
}

// TestScanDirectoryAncestorMMProjStemMatch verifies that an ancestor
// projector with several unpaired weight groups below it pairs with the
// exactly-one group whose stem prefixes match.
func TestScanDirectoryAncestorMMProjStemMatch(t *testing.T) {
	root := realTempDir(t)
	writeFile(t, filepath.Join(root, "repo", "mmproj-VL-Model-F16.gguf"), buildMMProjGGUF(t))
	writeFile(t, filepath.Join(root, "repo", "q4", "VL-Model-Q4_K_M.gguf"), buildLLaMaGGUF(t, 15))
	writeFile(t, filepath.Join(root, "repo", "q8", "Other-Model-Q8_0.gguf"), buildLLaMaGGUF(t, 8))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	byAlias := map[string]ScannedCandidate{}
	for _, c := range res.Candidates {
		byAlias[c.Alias] = c
	}
	vl := byAlias["vl-model-q4_k_m"]
	if vl.MMProjPath != filepath.Join(root, "repo", "mmproj-VL-Model-F16.gguf") {
		t.Errorf("vl candidate mmproj = %q, want the stem-matched ancestor projector", vl.MMProjPath)
	}
	if other := byAlias["other-model-q8_0"]; other.MMProjPath != "" {
		t.Errorf("other candidate mmproj = %q, want none", other.MMProjPath)
	}
}

// TestScanDirectoryAncestorMMProjDeepestWins verifies that when several
// deferred projectors could claim the same weight group below them, the
// DEEPEST (closest) projector wins and the ancestor stays skipped.
func TestScanDirectoryAncestorMMProjDeepestWins(t *testing.T) {
	root := realTempDir(t)
	outer := filepath.Join(root, "repo", "mmproj-Outer.gguf")
	inner := filepath.Join(root, "repo", "sub", "mmproj-Inner.gguf")
	model := filepath.Join(root, "repo", "sub", "deep", "Model.gguf")
	writeFile(t, outer, buildMMProjGGUF(t))
	writeFile(t, inner, buildMMProjGGUF(t))
	writeFile(t, model, buildLLaMaGGUF(t, 15))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 1 {
		t.Fatalf("candidates = %d (%v), want 1", len(res.Candidates), candidateAliases(res))
	}
	if got := res.Candidates[0].MMProjPath; got != inner {
		t.Errorf("mmproj = %q, want the deepest projector %q", got, inner)
	}
	skippedOuter := false
	for _, s := range res.Skipped {
		if s.Path == outer {
			skippedOuter = true
		}
	}
	if !skippedOuter {
		t.Errorf("ancestor projector %s should be skipped once the closest projector claimed the model", outer)
	}
}

// TestScanDirectoryAncestorMMProjNeverLateral verifies a projector only
// ever pairs DOWNWARD: a projector in one directory never claims a weight
// group in a sibling directory.
func TestScanDirectoryAncestorMMProjNeverLateral(t *testing.T) {
	root := t.TempDir()
	writeFile(t, filepath.Join(root, "a", "Model.gguf"), buildLLaMaGGUF(t, 15))
	writeFile(t, filepath.Join(root, "b", "mmproj-F16.gguf"), buildMMProjGGUF(t))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 1 {
		t.Fatalf("candidates = %d (%v), want 1", len(res.Candidates), candidateAliases(res))
	}
	if res.Candidates[0].MMProjPath != "" {
		t.Errorf("lateral pairing happened: %s claimed %q", "b/mmproj-F16.gguf", res.Candidates[0].MMProjPath)
	}
	found := false
	for _, s := range res.Skipped {
		if strings.Contains(s.Reason, "vision projector without a weight model") {
			found = true
		}
	}
	if !found {
		t.Errorf("skipped = %+v, want the lone projector skipped", res.Skipped)
	}
}

// TestImportSplitShardsWithMMProj verifies a split shard set imports
// together with its companion mmproj (roles model+mmproj, ResolveMembers
// maps shards to weights-shard and mmproj to mmproj).
func TestImportSplitShardsWithMMProj(t *testing.T) {
	dir := t.TempDir()
	s1 := filepath.Join(dir, "VL-Model-Q4_K_M-00001-of-00002.gguf")
	s2 := filepath.Join(dir, "VL-Model-Q4_K_M-00002-of-00002.gguf")
	mm := filepath.Join(dir, "mmproj-f16.gguf")
	writeFile(t, s1, buildShardGGUF(t, 0, 2, 4))
	writeFile(t, s2, buildShardGGUF(t, 1, 2, 4))
	writeFile(t, mm, buildMMProjGGUF(t))

	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, s1, ImportOptions{MMProjPath: mm, Copy: true})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if len(set.Members) != 3 {
		t.Fatalf("Members = %d, want 3 (2 shards + mmproj)", len(set.Members))
	}
	roles := []string{}
	for _, m := range set.Members {
		roles = append(roles, m.Role)
	}
	if roles[0] != "model" || roles[1] != "model" || roles[2] != "mmproj" {
		t.Errorf("roles = %v, want [model model mmproj]", roles)
	}
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers: %v", err)
	}
	got := map[string]int{}
	for _, r := range resolved {
		got[r.Role]++
	}
	if got["weights-shard"] != 2 || got["mmproj"] != 1 {
		t.Errorf("resolved roles = %v, want 2 weights-shard + 1 mmproj", got)
	}
	// The mmproj symlink/copy target is the projector itself, never the
	// main model (each member records its OWN canonical source).
	if set.Origin == store.OriginImportSymlink {
		for _, m := range set.Members {
			if m.Role == "mmproj" && m.SymlinkTarget != mm {
				t.Errorf("mmproj symlink target = %q, want %q", m.SymlinkTarget, mm)
			}
		}
	}
}

// TestImportSymlinkTargetBrokenReportsBothErrors verifies a broken symlink
// target satisfies both ErrSymlinkTargetChanged (the historical contract)
// and ErrMemberMissing (the member is not on disk).
func TestImportSymlinkTargetBrokenReportsBothErrors(t *testing.T) {
	fixture := readFixture(t)
	src := filepath.Join(t.TempDir(), "gone.gguf")
	writeFile(t, src, fixture)
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	set, err := ms.Import(ctx, src, ImportOptions{})
	if err != nil {
		t.Fatalf("Import: %v", err)
	}
	if err := os.Remove(src); err != nil {
		t.Fatalf("remove target: %v", err)
	}
	_, err = ms.ResolveMembers(ctx, set)
	if !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("ResolveMembers(broken) = %v, want ErrSymlinkTargetChanged", err)
	}
	if !errors.Is(err, ErrMemberMissing) {
		t.Fatalf("ResolveMembers(broken) = %v, want ErrMemberMissing too", err)
	}
}

// TestScanDirectoryMuseGlimmerAuxiliarySkips verifies the Muse Glimmer 1.5
// auxiliary-file rules: LoRA adapters are skipped by name, and GGUF files
// whose HEADER declares the dflash drafter architecture are skipped even
// when their filename says nothing about drafters — standalone and split
// shard sets alike.
func TestScanDirectoryMuseGlimmerAuxiliarySkips(t *testing.T) {
	root := realTempDir(t)

	// 1. LoRA adapter (name-based skip, valid GGUF or not).
	writeFile(t, filepath.Join(root, "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"), buildLLaMaGGUF(t, 15))

	// 2. Standalone drafter whose filename is neutral: the header carries
	// general.architecture "dflash".
	writeFile(t, filepath.Join(root, "Muse-Glimmer-Draft.gguf"), buildSyntheticGGUF(t, "dflash", 4, nil))

	// 3. Split drafter shard set with neutral shard filenames.
	writeFile(t, filepath.Join(root, "split", "Muse-00001-of-00002.gguf"), buildSyntheticGGUF(t, "dflash", 4, func(b *ggufBuilder) {
		b.kvUint("split.no", 4, 0)
		b.kvUint("split.count", 4, 2)
		b.kvUint("split.tensors.count", 10, 0)
	}))
	writeFile(t, filepath.Join(root, "split", "Muse-00002-of-00002.gguf"), buildSyntheticGGUF(t, "dflash", 4, func(b *ggufBuilder) {
		b.kvUint("split.no", 4, 1)
		b.kvUint("split.count", 4, 2)
		b.kvUint("split.tensors.count", 10, 0)
	}))

	// 4. A realistic Muse Glimmer 1.5 download directory: main weights +
	// mmproj vision projector (auto-paired) + named DFlash-2 drafter (skipped).
	writeFile(t, filepath.Join(root, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), buildLLaMaGGUF(t, 14))
	writeFile(t, filepath.Join(root, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"), buildSyntheticGGUF(t, "clip", 3, nil))
	writeFile(t, filepath.Join(root, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), buildSyntheticGGUF(t, "dflash", 15, nil))

	res, err := ScanDirectory(root)
	if err != nil {
		t.Fatalf("ScanDirectory: %v", err)
	}
	if len(res.Candidates) != 1 || res.Candidates[0].Alias != "muse-glimmer-1.5-30b-int4-q4_k" {
		t.Fatalf("candidates = %v, want only the main weights", candidateAliases(res))
	}
	if filepath.Base(res.Candidates[0].MMProjPath) != "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" {
		t.Errorf("MMProjPath = %q, want auto-paired mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", res.Candidates[0].MMProjPath)
	}

	skipReason := map[string]string{}
	for _, s := range res.Skipped {
		skipReason[filepath.Base(s.Path)] = s.Reason
	}
	if r, ok := skipReason["Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"]; !ok || r != "LoRA adapter (not standalone weights)" {
		t.Errorf("LoRA skip = %q (ok=%v), want \"LoRA adapter (not standalone weights)\"", r, ok)
	}
	if r, ok := skipReason["dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"]; !ok || !strings.Contains(r, "draft") {
		t.Errorf("dflash skip = %q (ok=%v), want draft-head skip reason", r, ok)
	}
	const drafterReason = "speculative-decoding draft model (GGUF header IsDrafter)"
	for _, name := range []string{"Muse-Glimmer-Draft.gguf", "Muse-00001-of-00002.gguf", "Muse-00002-of-00002.gguf"} {
		if r, ok := skipReason[name]; !ok || r != drafterReason {
			t.Errorf("skip[%s] = %q (ok=%v), want %q", name, r, ok, drafterReason)
		}
	}
}

// TestDetectQuantMuseGlimmerTokens verifies the extended quant-token
// pattern recognizes the Muse Glimmer 1.5-era quant labels in filenames
// while keeping strict boundaries.
func TestDetectQuantMuseGlimmerTokens(t *testing.T) {
	tests := []struct {
		fileName string
		want     string
	}{
		{"Muse-Glimmer-1.5-30B-NVFP4.gguf", "NVFP4"},
		{"Muse-Glimmer-1.5-30B-MXFP4_MOE.gguf", "MXFP4_MOE"},
		{"Muse-Glimmer-1.5-30B-MXFP4.gguf", "MXFP4"},
		{"Muse-Glimmer-1.5-30B-TQ1_0.gguf", "TQ1_0"},
		{"Muse-Glimmer-1.5-30B-TQ2_0.gguf", "TQ2_0"},
		{"Muse-Glimmer-1.5-30B-F8_E4M3.gguf", "F8_E4M3"},
		{"Muse-Glimmer-1.5-30B-PTQ1_0.gguf", "PTQ1_0"},
		{"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "Q4_K_XL"},
		// Strict boundaries: Q4_K never matches Q4_K_M/S/XL tokens.
		{"Muse-Glimmer-1.5-30B-Q4_K.gguf", "Q4_K"},
		// No quant token and no file_type: empty.
		{"Muse-Glimmer-1.5-30B.gguf", ""},
	}
	for _, tc := range tests {
		got := detectQuant(tc.fileName, gguf.Info{})
		if got != tc.want {
			t.Errorf("detectQuant(%q) = %q, want %q", tc.fileName, got, tc.want)
		}
	}
	// The header file_type remains the fallback when no token matches.
	got := detectQuant("Muse-Glimmer.gguf", gguf.Info{HasFileType: true, FileType: 39, QuantType: "NVFP4"})
	if got != "NVFP4" {
		t.Errorf("detectQuant fallback = %q, want NVFP4 (file_type 39)", got)
	}
}

// candidateAliases renders the candidate aliases for diagnostics.
func candidateAliases(res ScanResult) []string {
	out := make([]string, 0, len(res.Candidates))
	for _, c := range res.Candidates {
		out = append(out, c.Alias)
	}
	return out
}