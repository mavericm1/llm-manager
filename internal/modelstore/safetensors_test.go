package modelstore

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/catalog/aliases"
	"github.com/llm-manager/llm-manager/internal/safetensors"
	"github.com/llm-manager/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Synthetic safetensors builder (test-local).
// ---------------------------------------------------------------------------

// buildSyntheticSafetensorsFile builds one valid synthetic safetensors file:
// an 8-byte LE header length, a JSON header with a single F32 tensor of
// tensorBytes payload and the raw payload bytes.
func buildSyntheticSafetensorsFile(t *testing.T, tensorBytes int64) []byte {
	t.Helper()
	header := map[string]any{
		"model.layers.0.weight": map[string]any{
			"dtype":        "F32",
			"shape":        []int{int(tensorBytes / 4)},
			"data_offsets": []int{0, int(tensorBytes)},
		},
	}
	headerJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	var out bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
	out.Write(lenBuf[:])
	out.Write(headerJSON)
	out.Write(make([]byte, tensorBytes))
	return out.Bytes()
}

// stConfigDoc is the config.json served by the safetensors test snapshots
// (llama GQA: 32 attention heads, 8 KV heads).
const stConfigDoc = `{
  "model_type": "llama",
  "max_position_embeddings": 4096,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "hidden_size": 4096,
  "torch_dtype": "bfloat16"
}`

// stIndexDoc maps weights onto the two test shards.
const stIndexDoc = `{
  "metadata": {"total_size": 2048},
  "weight_map": {
    "model.layers.0.weight": "model-00001-of-00002.safetensors",
    "model.layers.1.weight": "model-00002-of-00002.safetensors"
  }
}`

// writeSnapshotDir writes a complete 2-shard safetensors snapshot directory
// and returns its path.
func writeSnapshotDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string][]byte{
		aliases.ConfigFileName:             []byte(stConfigDoc),
		"tokenizer.json":                   []byte(`{"version":"1.0"}`),
		aliases.ShardIndexFileName:         []byte(stIndexDoc),
		"model-00001-of-00002.safetensors": buildSyntheticSafetensorsFile(t, 1024),
		"model-00002-of-00002.safetensors": buildSyntheticSafetensorsFile(t, 1024),
	}
	for rel, content := range files {
		if err := os.WriteFile(filepath.Join(dir, rel), content, 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}
	return dir
}

// ---------------------------------------------------------------------------
// Pull: end-to-end safetensors snapshot over httptest.
// ---------------------------------------------------------------------------

// TestPullSafetensorsEndToEnd pulls a 2-shard safetensors snapshot where the
// weights are LFS-backed and the config/tokenizer/index files are plain Git
// blobs (no trusted SHA-256 anywhere): the set validates, publishes with the
// config.json metadata and the plain blobs record their actual SHA-256.
func TestPullSafetensorsEndToEnd(t *testing.T) {
	shard0 := buildSyntheticSafetensorsFile(t, 1024)
	shard1 := buildSyntheticSafetensorsFile(t, 1024)

	hub, srv := newMockHub(t)
	hub.addFile("model-00001-of-00002.safetensors", shard0) // LFS: trusted SHA-256
	hub.addFile("model-00002-of-00002.safetensors", shard1)
	hub.addPlainFile(aliases.ConfigFileName, []byte(stConfigDoc)) // plain blob
	hub.addPlainFile("tokenizer.json", []byte(`{"version":"1.0"}`))
	hub.addPlainFile(aliases.ShardIndexFileName, []byte(stIndexDoc))

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := context.Background()

	set, err := ms.Pull(ctx, "hf:TestOrg/STRepo", PullOptions{})
	if err != nil {
		t.Fatalf("Pull: %v", err)
	}

	// Set identity and format.
	if set.Format != aliases.FormatSafetensors {
		t.Errorf("Format = %q, want safetensors", set.Format)
	}
	if set.Quant != aliases.FormatSafetensors {
		t.Errorf("Quant = %q, want safetensors (no quant in ref)", set.Quant)
	}
	if set.Org != "TestOrg" || set.Repo != "STRepo" || set.Revision != hub.commit {
		t.Errorf("identity = %s/%s@%s", set.Org, set.Repo, set.Revision)
	}
	if set.Origin != store.OriginHub || set.VerifiedOrigin != VerifiedOriginHubAPI {
		t.Errorf("Origin/VerifiedOrigin = %q/%q", set.Origin, set.VerifiedOrigin)
	}

	// Member roles: 2 weights, config.json + shard index, 1 tokenizer.
	roles := map[string]int{}
	byPath := map[string]store.FileMember{}
	for _, m := range set.Members {
		roles[m.Role]++
		byPath[m.RelativePath] = m
	}
	if roles["model"] != 2 || roles["config"] != 2 || roles["tokenizer"] != 1 {
		t.Errorf("member roles = %v, want model:2 config:2 tokenizer:1", roles)
	}

	// Weights carry the trusted LFS SHA-256; plain blobs record the ACTUAL
	// computed SHA-256 (not the generic ETag).
	if mem, ok := byPath["model-00001-of-00002.safetensors"]; !ok {
		t.Error("shard 00001 missing from members")
	} else if mem.SHA256 != sha256Hex(shard0) || mem.Size != int64(len(shard0)) {
		t.Errorf("shard 00001 identity = %s/%d", mem.SHA256, mem.Size)
	}
	if mem, ok := byPath[aliases.ConfigFileName]; !ok {
		t.Error("config.json missing from members")
	} else if mem.SHA256 != sha256Hex([]byte(stConfigDoc)) {
		t.Errorf("config.json SHA256 = %s, want the actual computed digest", mem.SHA256)
	}

	// config.json metadata flows into the frozen store.GGUFMetadata shape.
	md := set.Metadata
	if md.Architecture != "llama" {
		t.Errorf("Architecture = %q, want llama", md.Architecture)
	}
	if md.ContextLength != 4096 || md.LayerCount != 32 {
		t.Errorf("ContextLength/LayerCount = %d/%d, want 4096/32", md.ContextLength, md.LayerCount)
	}
	if md.KVHeads != 8 || md.HeadDim != 128 {
		t.Errorf("KVHeads/HeadDim = %d/%d, want 8/128", md.KVHeads, md.HeadDim)
	}
	if md.QuantType != "bfloat16" {
		t.Errorf("QuantType = %q, want torch dtype bfloat16", md.QuantType)
	}

	// On-disk layout: every member exists under the model dir.
	modelDir, derr := paths.ModelDir("TestOrg", "STRepo", hub.commit)
	if derr != nil {
		t.Fatalf("ModelDir: %v", derr)
	}
	for rel := range byPath {
		if _, serr := os.Stat(filepath.Join(modelDir, rel)); serr != nil {
			t.Errorf("member %s missing on disk: %v", rel, serr)
		}
	}

	// ResolveMembers role mapping: shards → weights-shard, config/tokenizer
	// map onto the frozen adapter roles (workstream 3A).
	resolved, rerr := ms.ResolveMembers(ctx, set)
	if rerr != nil {
		t.Fatalf("ResolveMembers: %v", rerr)
	}
	got := map[string]int{}
	for _, r := range resolved {
		got[r.Role]++
	}
	if got["weights-shard"] != 2 || got["config"] != 2 || got["tokenizer"] != 1 {
		t.Errorf("resolved roles = %v, want weights-shard:2 config:2 tokenizer:1", got)
	}

	// Idempotent re-pull: ZERO additional member downloads (weights reuse
	// via trusted digest, plain blobs reuse via size + step-5 revalidation).
	// The ONLY permitted GET is the resolver's pinned shard-index fetch at
	// plan time (which the mock counts like any other resolve GET).
	getBefore := hub.snapshotGetPaths()
	set2 := mustPull(t, ms, "hf:TestOrg/STRepo", PullOptions{})
	getDiff := hub.getPathsAfter(getBefore)
	if len(getDiff) != 1 || getDiff[0] != aliases.ShardIndexFileName {
		t.Errorf("second pull GETs = %v, want exactly [the resolver's pinned index fetch]", getDiff)
	}
	if set2.SetDigest != set.SetDigest {
		t.Errorf("second pull digest = %q, want %q", set2.SetDigest, set.SetDigest)
	}

	// Remove cleans up every member file.
	result, rmErr := ms.Remove(ctx, set.SetDigest)
	if rmErr != nil {
		t.Fatalf("Remove: %v", rmErr)
	}
	if len(result.RemovedFiles) != len(set.Members) {
		t.Errorf("RemovedFiles = %d, want %d", len(result.RemovedFiles), len(set.Members))
	}
	for _, f := range result.RemovedFiles {
		if _, serr := os.Stat(f); !errors.Is(serr, os.ErrNotExist) {
			t.Errorf("removed member file still exists: %s", f)
		}
	}
}

// TestPullSafetensorsMissingTrustedWeightDigest verifies the hard invariant:
// a safetensors WEIGHT without a trusted 64-hex SHA-256 fails with
// ErrMissingTrustedDigest BEFORE any download — even when the
// config/tokenizer plain-blob relaxation applies to the other members.
func TestPullSafetensorsMissingTrustedWeightDigest(t *testing.T) {
	hub, srv := newMockHub(t)
	// Everything plain: weights have NO trusted SHA-256.
	hub.addPlainFile("model.safetensors", buildSyntheticSafetensorsFile(t, 512))
	hub.addPlainFile(aliases.ConfigFileName, []byte(stConfigDoc))
	hub.addPlainFile("tokenizer.json", []byte(`{"version":"1.0"}`))

	ms, _ := newTestManager(t, srv.URL, nil)
	_, err := ms.Pull(context.Background(), "hf:TestOrg/STRepo", PullOptions{})
	if !errors.Is(err, ErrMissingTrustedDigest) {
		t.Fatalf("Pull = %v, want ErrMissingTrustedDigest", err)
	}
	if downloads, _, _ := hub.counts(); downloads != 0 {
		t.Errorf("downloads = %d, want 0 (digest gate must fire before download)", downloads)
	}
	doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
	if rerr != nil {
		t.Fatalf("read inventory: %v", rerr)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("inventory has %d sets, want 0", len(doc.Sets))
	}
}

// TestPullSafetensorsCorruptHeader verifies a weight whose digest matches but
// whose safetensors header is corrupt fails the step-5 validation and leaves
// modelInventory.json clean.
func TestPullSafetensorsCorruptHeader(t *testing.T) {
	corrupt := []byte("this is definitely not a safetensors file, but its digest is trusted")
	hub, srv := newMockHub(t)
	hub.addFile("model.safetensors", corrupt) // LFS OID = SHA-256 of the corrupt bytes
	hub.addPlainFile(aliases.ConfigFileName, []byte(stConfigDoc))
	hub.addPlainFile("tokenizer.json", []byte(`{"version":"1.0"}`))

	ms, _ := newTestManager(t, srv.URL, nil)
	_, err := ms.Pull(context.Background(), "hf:TestOrg/STRepo", PullOptions{})
	if err == nil {
		t.Fatal("Pull(corrupt safetensors) succeeded, want header validation failure")
	}
	if !strings.Contains(err.Error(), "safetensors") {
		t.Errorf("error = %v, want a safetensors verification failure", err)
	}
	doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
	if rerr != nil {
		t.Fatalf("read inventory: %v", rerr)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("inventory has %d sets, want 0 (step 5 must fail before publication)", len(doc.Sets))
	}
}

// TestPullSafetensorsIncompleteSnapshot verifies a repository without a
// tokenizer file is rejected by the planner before any download.
func TestPullSafetensorsIncompleteSnapshot(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("model.safetensors", buildSyntheticSafetensorsFile(t, 512))
	hub.addPlainFile(aliases.ConfigFileName, []byte(stConfigDoc))
	// No tokenizer file.

	ms, _ := newTestManager(t, srv.URL, nil)
	_, err := ms.Pull(context.Background(), "hf:TestOrg/STRepo", PullOptions{})
	if !errors.Is(err, aliases.ErrIncompleteSnapshot) {
		t.Fatalf("Pull = %v, want ErrIncompleteSnapshot", err)
	}
	if downloads, _, _ := hub.counts(); downloads != 0 {
		t.Errorf("downloads = %d, want 0", downloads)
	}
}

// TestPullSafetensorsGGUFRepoUnchanged verifies that a repository WITH .gguf
// files still pulls through the untouched v1 GGUF pipeline.
func TestPullSafetensorsGGUFRepoUnchanged(t *testing.T) {
	fixture := readFixture(t)
	hub, srv := newMockHub(t)
	hub.addFile("stories260K-f32.gguf", fixture)

	ms, _ := newTestManager(t, srv.URL, nil)
	set := mustPull(t, ms, "hf:TestOrg/TinyRepo", PullOptions{})
	if set.Format != aliases.FormatGGUF {
		t.Errorf("Format = %q, want gguf", set.Format)
	}
	if len(set.Members) != 1 || set.Members[0].Role != aliases.RoleModel {
		t.Errorf("Members = %+v, want one model member", set.Members)
	}
}

// ---------------------------------------------------------------------------
// ImportSnapshotDir.
// ---------------------------------------------------------------------------

// TestImportSnapshotDirCopyMode imports a 2-shard snapshot in managed-copy
// mode: relative layout preserved, content-based revision, deleting the
// source directory leaves the import fully valid.
func TestImportSnapshotDirCopyMode(t *testing.T) {
	dir := writeSnapshotDir(t)
	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()

	set, err := ms.ImportSnapshotDir(ctx, dir, ImportOptions{Name: "My Snapshot", Copy: true})
	if err != nil {
		t.Fatalf("ImportSnapshotDir: %v", err)
	}

	// Reserved local namespace + content-based revision.
	if set.Origin != store.OriginImportCopy {
		t.Errorf("Origin = %q, want import-copy", set.Origin)
	}
	if set.Org != LocalOrg || set.Repo != "my-snapshot" {
		t.Errorf("Org/Repo = %q/%q, want local/my-snapshot", set.Org, set.Repo)
	}
	if set.Format != aliases.FormatSafetensors {
		t.Errorf("Format = %q, want safetensors", set.Format)
	}
	if set.Quant != aliases.FormatSafetensors {
		t.Errorf("Quant = %q, want safetensors default", set.Quant)
	}
	wantRev := "sha256-" + set.SetDigest[:12]
	if set.Revision != wantRev {
		t.Errorf("Revision = %q, want content-based %q", set.Revision, wantRev)
	}
	if set.VerifiedOrigin != VerifiedOriginLocalImport {
		t.Errorf("VerifiedOrigin = %q, want %q", set.VerifiedOrigin, VerifiedOriginLocalImport)
	}
	wantDigest, derr := store.ComputeSetDigest(set.Members)
	if derr != nil || set.SetDigest != wantDigest {
		t.Errorf("SetDigest = %q, want %q", set.SetDigest, wantDigest)
	}

	// Roles: 2 model shards, config.json + index, 1 tokenizer.
	roles := map[string]int{}
	for _, m := range set.Members {
		roles[m.Role]++
	}
	if roles["model"] != 2 || roles["config"] != 2 || roles["tokenizer"] != 1 {
		t.Errorf("member roles = %v, want model:2 config:2 tokenizer:1", roles)
	}

	// Metadata from config.json.
	if set.Metadata.Architecture != "llama" || set.Metadata.KVHeads != 8 {
		t.Errorf("Metadata = %+v, want llama/8 KV heads", set.Metadata)
	}

	// On disk: managed regular files preserving the relative layout.
	baseAbs := filepath.Join(paths.ModelsDir(), "local", "my-snapshot", wantRev)
	for _, rel := range []string{
		"model-00001-of-00002.safetensors",
		"model-00002-of-00002.safetensors",
		aliases.ConfigFileName,
		aliases.ShardIndexFileName,
		"tokenizer.json",
	} {
		p := filepath.Join(baseAbs, rel)
		fi, serr := os.Lstat(p)
		if serr != nil {
			t.Errorf("managed file %s missing: %v", rel, serr)
			continue
		}
		if !fi.Mode().IsRegular() {
			t.Errorf("managed %s is not a regular file (copy mode)", rel)
		}
	}

	// Deleting the source directory leaves the import fully valid.
	if err := os.RemoveAll(dir); err != nil {
		t.Fatalf("remove source: %v", err)
	}
	resolved, rerr := ms.ResolveMembers(ctx, set)
	if rerr != nil {
		t.Fatalf("ResolveMembers after source deleted: %v", rerr)
	}
	got := map[string]int{}
	for _, r := range resolved {
		got[r.Role]++
	}
	if got["weights-shard"] != 2 || got["config"] != 2 || got["tokenizer"] != 1 {
		t.Errorf("resolved roles = %v, want weights-shard:2 config:2 tokenizer:1", got)
	}
}

// TestImportSnapshotDirSymlinkMode imports a snapshot in managed-symlink
// mode: managed links record the canonical targets, a mutated source is
// caught with ErrSymlinkTargetChanged and Remove unlinks only the links.
func TestImportSnapshotDirSymlinkMode(t *testing.T) {
	dir := writeSnapshotDir(t)
	ms, paths := newTestManager(t, "", nil)
	ctx := context.Background()

	set, err := ms.ImportSnapshotDir(ctx, dir, ImportOptions{})
	if err != nil {
		t.Fatalf("ImportSnapshotDir: %v", err)
	}
	if set.Origin != store.OriginImportSymlink {
		t.Errorf("Origin = %q, want import-symlink", set.Origin)
	}
	for _, m := range set.Members {
		if m.SymlinkTarget == "" {
			t.Errorf("member %s has no recorded symlink target", m.RelativePath)
		}
	}

	// Managed paths are symlinks to the canonical absolute source files.
	baseAbs := filepath.Join(paths.DataHome(), set.BaseDir)
	for _, m := range set.Members {
		managed := filepath.Join(baseAbs, filepath.FromSlash(m.RelativePath))
		li, lerr := os.Lstat(managed)
		if lerr != nil {
			t.Errorf("managed %s: %v", m.RelativePath, lerr)
			continue
		}
		if li.Mode()&os.ModeSymlink == 0 {
			t.Errorf("managed %s is not a symlink (symlink mode)", m.RelativePath)
			continue
		}
		target, rerr := os.Readlink(managed)
		if rerr != nil || target != m.SymlinkTarget {
			t.Errorf("readlink %s = %q (%v), want %q", m.RelativePath, target, rerr, m.SymlinkTarget)
		}
	}

	// Resolution works while the sources are intact.
	resolved, rerr := ms.ResolveMembers(ctx, set)
	if rerr != nil {
		t.Fatalf("ResolveMembers: %v", rerr)
	}
	if len(resolved) != len(set.Members) {
		t.Fatalf("resolved %d members, want %d", len(resolved), len(set.Members))
	}

	// Mutating one source shard is caught before use.
	shardSrc := filepath.Join(dir, "model-00001-of-00002.safetensors")
	if err := os.Truncate(shardSrc, 512); err != nil {
		t.Fatalf("truncate source shard: %v", err)
	}
	if _, err := ms.ResolveMembers(ctx, set); !errors.Is(err, ErrSymlinkTargetChanged) {
		t.Fatalf("ResolveMembers(mutated source) = %v, want ErrSymlinkTargetChanged", err)
	}

	// Remove unlinks ONLY the managed symlinks: the user's source files are
	// preserved.
	result, rmErr := ms.Remove(ctx, set.SetDigest)
	if rmErr != nil {
		t.Fatalf("Remove: %v", rmErr)
	}
	if len(result.RemovedFiles) != len(set.Members) {
		t.Errorf("RemovedFiles = %d, want %d", len(result.RemovedFiles), len(set.Members))
	}
	for _, m := range set.Members {
		managed := filepath.Join(baseAbs, filepath.FromSlash(m.RelativePath))
		if _, serr := os.Lstat(managed); !errors.Is(serr, os.ErrNotExist) {
			t.Errorf("managed link %s still exists: %v", m.RelativePath, serr)
		}
	}
	if _, serr := os.Stat(shardSrc); serr != nil {
		t.Errorf("user source file was deleted!: %v", serr)
	}
	if _, err := ms.Lookup(ctx, set.SetDigest); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("Lookup after remove = %v, want ErrModelNotFound", err)
	}
}

// TestImportSnapshotDirIdempotent verifies re-importing the identical
// snapshot returns the already-published set without touching the managed
// files.
func TestImportSnapshotDirIdempotent(t *testing.T) {
	dir := writeSnapshotDir(t)
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()

	set, err := ms.ImportSnapshotDir(ctx, dir, ImportOptions{Copy: true})
	if err != nil {
		t.Fatalf("ImportSnapshotDir: %v", err)
	}
	set2, err := ms.ImportSnapshotDir(ctx, dir, ImportOptions{Copy: true})
	if err != nil {
		t.Fatalf("re-import: %v", err)
	}
	if set2.SetDigest != set.SetDigest {
		t.Errorf("re-import digest = %q, want %q", set2.SetDigest, set.SetDigest)
	}
}

// TestImportSnapshotDirRejectsIncomplete verifies the snapshot completeness
// gates: missing config.json, missing tokenizer and missing shards are all
// rejected BEFORE anything is published.
func TestImportSnapshotDirRejectsIncomplete(t *testing.T) {
	base := buildSyntheticSafetensorsFile(t, 1024)
	cases := map[string]func(t *testing.T, dir string) error{
		"missing config.json": func(t *testing.T, dir string) error {
			writeTestFile(t, dir, "tokenizer.json", []byte(`{}`))
			writeTestFile(t, dir, aliases.SingleWeightsFileName, base)
			return nil
		},
		"missing tokenizer": func(t *testing.T, dir string) error {
			writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
			writeTestFile(t, dir, aliases.SingleWeightsFileName, base)
			return nil
		},
		"missing shard": func(t *testing.T, dir string) error {
			writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
			writeTestFile(t, dir, "tokenizer.json", []byte(`{}`))
			writeTestFile(t, dir, aliases.ShardIndexFileName, []byte(stIndexDoc))
			writeTestFile(t, dir, "model-00001-of-00002.safetensors", base)
			// 00002 missing.
			return nil
		},
		"no weights at all": func(t *testing.T, dir string) error {
			writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
			writeTestFile(t, dir, "tokenizer.json", []byte(`{}`))
			return nil
		},
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			if err := mutate(t, dir); err != nil {
				t.Fatalf("mutate: %v", err)
			}
			ms, _ := newTestManager(t, "", nil)
			_, err := ms.ImportSnapshotDir(context.Background(), dir, ImportOptions{})
			if err == nil {
				t.Fatal("ImportSnapshotDir succeeded, want completeness rejection")
			}
			if !errors.Is(err, aliases.ErrIncompleteSnapshot) && !errors.Is(err, aliases.ErrIncompleteShards) {
				t.Errorf("error = %v, want ErrIncompleteSnapshot or ErrIncompleteShards", err)
			}
			doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
			if rerr != nil {
				t.Fatalf("read inventory: %v", rerr)
			}
			if len(doc.Sets) != 0 {
				t.Errorf("inventory has %d sets, want 0 (rejection must precede publication)", len(doc.Sets))
			}
		})
	}
}

// TestImportSnapshotDirRejectsCorruptHeader verifies a snapshot whose weight
// header is corrupt is rejected before publication.
func TestImportSnapshotDirRejectsCorruptHeader(t *testing.T) {
	dir := t.TempDir()
	writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
	writeTestFile(t, dir, "tokenizer.json", []byte(`{}`))
	writeTestFile(t, dir, aliases.SingleWeightsFileName, []byte("not safetensors at all"))

	ms, _ := newTestManager(t, "", nil)
	_, err := ms.ImportSnapshotDir(context.Background(), dir, ImportOptions{})
	if err == nil {
		t.Fatal("ImportSnapshotDir(corrupt header) succeeded, want rejection")
	}
	if !strings.Contains(err.Error(), "safetensors") {
		t.Errorf("error = %v, want a safetensors validation failure", err)
	}
	doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
	if rerr != nil {
		t.Fatalf("read inventory: %v", rerr)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("inventory has %d sets, want 0", len(doc.Sets))
	}
}

// TestImportSnapshotDirNestedShard verifies a shard referenced at a nested
// relative path is preserved in the managed layout.
func TestImportSnapshotDirNestedShard(t *testing.T) {
	dir := t.TempDir()
	writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
	writeTestFile(t, dir, "tokenizer.json", []byte(`{}`))
	writeTestFile(t, dir, aliases.ShardIndexFileName,
		[]byte(`{"weight_map":{"w":"weights/part-00001.safetensors"}}`))
	writeTestFile(t, dir, filepath.Join("weights", "part-00001.safetensors"),
		buildSyntheticSafetensorsFile(t, 1024))

	ms, paths := newTestManager(t, "", nil)
	set, err := ms.ImportSnapshotDir(context.Background(), dir, ImportOptions{Copy: true})
	if err != nil {
		t.Fatalf("ImportSnapshotDir: %v", err)
	}
	var found bool
	for _, m := range set.Members {
		if m.Role == aliases.RoleModel && m.RelativePath == "weights/part-00001.safetensors" {
			found = true
		}
	}
	if !found {
		t.Errorf("nested shard member missing: %+v", set.Members)
	}
	// Managed copy lives at models/local/<repo>/<rev>/<basename> under the
	// data home; verify the nested shard materialized with its layout.
	baseAbs := filepath.Join(paths.DataHome(), set.BaseDir)
	if _, serr := os.Stat(filepath.Join(baseAbs, "weights", "part-00001.safetensors")); serr != nil {
		t.Errorf("nested shard not materialized on disk: %v", serr)
	}
}

func writeTestFile(t *testing.T, dir, rel string, content []byte) {
	t.Helper()
	path := filepath.Join(dir, rel)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir for %s: %v", rel, err)
	}
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatalf("write %s: %v", rel, err)
	}
}

// TestPlainBlobMemberGuards is a focused unit test of the plain-blob
// relaxation guards: weights and oversized/large members never relax the
// trusted-digest requirement.
func TestPlainBlobMemberGuards(t *testing.T) {
	stPlan := aliases.MemberPlan{Format: aliases.FormatSafetensors}
	ggufPlan := aliases.MemberPlan{Format: aliases.FormatGGUF}

	if plainBlobMember(stPlan, aliases.PlannedMember{Role: aliases.RoleModel}) {
		t.Error("weight member relaxed, want none")
	}
	if plainBlobMember(stPlan, aliases.PlannedMember{Role: aliases.RoleMMProj}) {
		t.Error("mmproj member relaxed, want none")
	}
	if plainBlobMember(ggufPlan, aliases.PlannedMember{Role: aliases.RoleConfig}) {
		t.Error("GGUF-plan config member relaxed, want none")
	}
	if plainBlobMember(stPlan, aliases.PlannedMember{Role: aliases.RoleConfig, ExpectedSHA256: strings.Repeat("ab", 32)}) {
		t.Error("member WITH a trusted digest relaxed, want none")
	}
	if plainBlobMember(stPlan, aliases.PlannedMember{Role: aliases.RoleConfig, ExpectedSize: 16 << 20}) {
		t.Error("member at the 16 MiB bound relaxed, want none")
	}
	if plainBlobMember(stPlan, aliases.PlannedMember{Role: aliases.RoleConfig, ExpectedSize: -1}) {
		t.Error("member with unknown size relaxed, want none")
	}
	if !plainBlobMember(stPlan, aliases.PlannedMember{Role: aliases.RoleConfig, ExpectedSize: 1024}) {
		t.Error("small plain config member not relaxed, want relaxed")
	}
	if !plainBlobMember(stPlan, aliases.PlannedMember{Role: aliases.RoleTokenizer, ExpectedSize: 1024}) {
		t.Error("small plain tokenizer member not relaxed, want relaxed")
	}
}

// TestValidateSafetensorsSetIndexCrossCheck verifies the pull step-5 shard
// index cross-check catches an index referencing a shard that is not planned.
func TestValidateSafetensorsSetIndexCrossCheck(t *testing.T) {
	dir := t.TempDir()
	writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
	idxPath := filepath.Join(dir, aliases.ShardIndexFileName)
	if err := os.WriteFile(idxPath, []byte(`{"weight_map":{"w":"model-99999-of-99999.safetensors"}}`), 0o644); err != nil {
		t.Fatalf("write index: %v", err)
	}

	ms, _ := newTestManager(t, "", nil)
	plan := aliases.MemberPlan{
		Org:  "TestOrg",
		Repo: "STRepo",
		Members: []aliases.PlannedMember{
			{Role: aliases.RoleConfig, RelativePath: aliases.ConfigFileName},
			{Role: aliases.RoleConfig, RelativePath: aliases.ShardIndexFileName},
		},
	}
	dests := []string{
		filepath.Join(dir, aliases.ConfigFileName),
		idxPath,
	}
	if _, err := ms.validateSafetensorsSet("hf:TestOrg/STRepo", plan, dests); err == nil {
		t.Fatal("validateSafetensorsSet succeeded, want shard cross-check failure")
	} else if !strings.Contains(err.Error(), "not a planned member") {
		t.Errorf("error = %v, want an unplanned-shard failure", err)
	}
}

// TestValidateSafetensorsSetValid runs the full step-5 validation on a valid
// snapshot and returns the parsed metadata.
func TestValidateSafetensorsSetValid(t *testing.T) {
	dir := t.TempDir()
	writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
	writeTestFile(t, dir, aliases.ShardIndexFileName, []byte(stIndexDoc))
	writeTestFile(t, dir, "model-00001-of-00002.safetensors", buildSyntheticSafetensorsFile(t, 1024))
	writeTestFile(t, dir, "model-00002-of-00002.safetensors", buildSyntheticSafetensorsFile(t, 1024))

	ms, _ := newTestManager(t, "", nil)
	plan := aliases.MemberPlan{
		Org:  "TestOrg",
		Repo: "STRepo",
		Members: []aliases.PlannedMember{
			{Role: aliases.RoleModel, RelativePath: "model-00001-of-00002.safetensors"},
			{Role: aliases.RoleModel, RelativePath: "model-00002-of-00002.safetensors"},
			{Role: aliases.RoleConfig, RelativePath: aliases.ConfigFileName},
			{Role: aliases.RoleConfig, RelativePath: aliases.ShardIndexFileName},
		},
	}
	dests := []string{
		filepath.Join(dir, "model-00001-of-00002.safetensors"),
		filepath.Join(dir, "model-00002-of-00002.safetensors"),
		filepath.Join(dir, aliases.ConfigFileName),
		filepath.Join(dir, aliases.ShardIndexFileName),
	}
	md, err := ms.validateSafetensorsSet("hf:TestOrg/STRepo", plan, dests)
	if err != nil {
		t.Fatalf("validateSafetensorsSet: %v", err)
	}
	if md.Architecture != "llama" || md.KVHeads != 8 || md.HeadDim != 128 {
		t.Errorf("Metadata = %+v, want llama/8/128", md)
	}
}

// TestParseConfigFileRoundTrip is a smoke check that the modelstore-side
// config parsing matches the standalone package (defensive against future
// refactors of the import path).
func TestParseConfigFileRoundTrip(t *testing.T) {
	dir := t.TempDir()
	writeTestFile(t, dir, aliases.ConfigFileName, []byte(stConfigDoc))
	info, err := safetensors.ParseConfigFile(filepath.Join(dir, aliases.ConfigFileName))
	if err != nil {
		t.Fatalf("ParseConfigFile: %v", err)
	}
	if info.NumKeyValueHeads != 8 || info.HeadDim != 128 {
		t.Errorf("info = %+v, want 8 KV heads / 128 head_dim", info)
	}
}
