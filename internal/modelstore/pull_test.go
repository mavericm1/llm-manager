package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/store"
)

// TestPullEndToEnd exercises the full 6-step pull transaction against a mock
// Hub serving the real tiny GGUF fixture: parsed GGUF metadata, canonical
// set digest, on-disk layout, Lookup/List/Inspect/ResolveMembers, idempotent
// re-pull (0 HTTP downloads) and interrupted-pull recovery.
func TestPullEndToEnd(t *testing.T) {
	fixture := readFixture(t)
	hub, srv := newMockHub(t)
	hub.addFile("stories260K-f32.gguf", fixture)

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := context.Background()

	var events []PullProgress
	set, err := ms.Pull(ctx, "hf:TestOrg/TinyRepo", PullOptions{
		OnProgress: func(p PullProgress) { events = append(events, p) },
	})
	if err != nil {
		t.Fatalf("Pull: %v", err)
	}

	// Set identity (step 6).
	if set.Origin != store.OriginHub {
		t.Errorf("Origin = %q, want hub", set.Origin)
	}
	if set.Org != "TestOrg" || set.Repo != "TinyRepo" {
		t.Errorf("Org/Repo = %q/%q, want TestOrg/TinyRepo", set.Org, set.Repo)
	}
	if set.Revision != hub.commit {
		t.Errorf("Revision = %q, want pinned commit %q", set.Revision, hub.commit)
	}
	if set.Quant != "F32" {
		t.Errorf("Quant = %q, want auto-detected F32", set.Quant)
	}
	if set.Format != "gguf" {
		t.Errorf("Format = %q, want gguf", set.Format)
	}
	if set.Source != "hf:TestOrg/TinyRepo@main" {
		t.Errorf("Source = %q, want hf:TestOrg/TinyRepo@main", set.Source)
	}
	if set.VerifiedOrigin != VerifiedOriginHubAPI {
		t.Errorf("VerifiedOrigin = %q, want %q", set.VerifiedOrigin, VerifiedOriginHubAPI)
	}
	if set.CreatedAt == "" || set.LastUsedAt == "" {
		t.Errorf("timestamps not recorded: created=%q last_used=%q", set.CreatedAt, set.LastUsedAt)
	}

	// Canonical set digest: recomputed with 1A ComputeSetDigest over the
	// canonical members (never re-derived by hand).
	wantDigest, err := store.ComputeSetDigest(set.Members)
	if err != nil {
		t.Fatalf("ComputeSetDigest: %v", err)
	}
	if set.SetDigest != wantDigest {
		t.Errorf("SetDigest = %q, want %q", set.SetDigest, wantDigest)
	}
	if len(set.Members) != 1 {
		t.Fatalf("Members = %d, want 1", len(set.Members))
	}
	mem := set.Members[0]
	if mem.Role != "model" || mem.RelativePath != "stories260K-f32.gguf" {
		t.Errorf("member = %+v, want model/stories260K-f32.gguf", mem)
	}
	if mem.SHA256 != sha256Hex(fixture) || mem.Size != int64(len(fixture)) {
		t.Errorf("member identity = %s/%d, want %s/%d", mem.SHA256, mem.Size, sha256Hex(fixture), len(fixture))
	}

	// Parsed GGUF metadata (fixture: llama, 5 layers, 8 heads, 4 KV heads,
	// F32).
	md := set.Metadata
	if md.Architecture != "llama" {
		t.Errorf("Architecture = %q, want llama", md.Architecture)
	}
	if md.LayerCount != 5 {
		t.Errorf("LayerCount = %d, want 5", md.LayerCount)
	}
	if md.KVHeads != 4 {
		t.Errorf("KVHeads = %d, want 4", md.KVHeads)
	}
	if md.QuantType != "F32" {
		t.Errorf("QuantType = %q, want F32", md.QuantType)
	}
	if md.FileType != "0" {
		t.Errorf("FileType = %q, want \"0\"", md.FileType)
	}

	// On-disk layout: models/<org>/<repo>/<rev>/<file>.
	wantDir, err := paths.ModelDir("TestOrg", "TinyRepo", hub.commit)
	if err != nil {
		t.Fatalf("ModelDir: %v", err)
	}
	onDisk := filepath.Join(wantDir, "stories260K-f32.gguf")
	data, rerr := os.ReadFile(onDisk)
	if rerr != nil {
		t.Fatalf("read pulled file: %v", rerr)
	}
	if sha256Hex(data) != sha256Hex(fixture) {
		t.Error("pulled file content does not match fixture")
	}
	if set.BaseDir != filepath.Join("models", "TestOrg", "TinyRepo", hub.commit) {
		t.Errorf("BaseDir = %q", set.BaseDir)
	}

	// Progress events: complete observed, at least one reused/download cycle.
	sawComplete := false
	for _, ev := range events {
		if ev.Phase == PullPhaseComplete && ev.MembersDone == ev.MembersTotal {
			sawComplete = true
		}
	}
	if !sawComplete {
		t.Error("no aggregate complete progress event observed")
	}

	// Lookup by exact digest, digest prefix and canonical ref.
	byDigest, err := ms.Lookup(ctx, set.SetDigest)
	if err != nil || byDigest.SetDigest != set.SetDigest {
		t.Fatalf("Lookup(digest): %v", err)
	}
	byPrefix, err := ms.Lookup(ctx, set.SetDigest[:12])
	if err != nil || byPrefix.SetDigest != set.SetDigest {
		t.Fatalf("Lookup(prefix): %v", err)
	}
	byRef, err := ms.Lookup(ctx, "hf:TestOrg/TinyRepo")
	if err != nil || byRef.SetDigest != set.SetDigest {
		t.Fatalf("Lookup(canonical ref): %v", err)
	}
	byRefRev, err := ms.Lookup(ctx, "hf:TestOrg/TinyRepo@"+hub.commit)
	if err != nil || byRefRev.SetDigest != set.SetDigest {
		t.Fatalf("Lookup(canonical ref@rev): %v", err)
	}
	if _, err := ms.Lookup(ctx, "hf:TestOrg/Nope"); !errors.Is(err, ErrModelNotFound) {
		t.Errorf("Lookup(missing) = %v, want ErrModelNotFound", err)
	}

	// List: exactly one set.
	sets, err := ms.List(ctx)
	if err != nil || len(sets) != 1 {
		t.Fatalf("List = %d sets, %v", len(sets), err)
	}

	// Inspect: member present, status ok, no active lease.
	report, err := ms.Inspect(ctx, set.SetDigest)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	if report.ActiveLease {
		t.Error("Inspect reports an active lease, want none")
	}
	if len(report.Members) != 1 || report.Members[0].Status != InspectStatusOK || !report.Members[0].Exists {
		t.Errorf("Inspect members = %+v, want one ok member", report.Members)
	}
	if report.Members[0].AbsPath != onDisk {
		t.Errorf("Inspect AbsPath = %q, want %q", report.Members[0].AbsPath, onDisk)
	}

	// ResolveMembers: single model member maps to adapter role "weights".
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers: %v", err)
	}
	if len(resolved) != 1 || resolved[0].Role != "weights" || resolved[0].AbsPath != onDisk {
		t.Errorf("ResolveMembers = %+v, want one weights member at %s", resolved, onDisk)
	}

	// TouchLastUsed updates last_used_at atomically in modelInventory.json.
	sentinel := "2001-02-03T04:05:06Z"
	if err := ms.Stores().ModelInventory().Update(ctx, func(doc *store.ModelInventoryDoc) error {
		s := doc.Sets[set.SetDigest]
		s.LastUsedAt = sentinel
		doc.Sets[set.SetDigest] = s
		return nil
	}); err != nil {
		t.Fatalf("seed sentinel: %v", err)
	}
	if err := ms.TouchLastUsed(ctx, set.SetDigest); err != nil {
		t.Fatalf("TouchLastUsed: %v", err)
	}
	touched, err := ms.Lookup(ctx, set.SetDigest)
	if err != nil {
		t.Fatalf("Lookup after touch: %v", err)
	}
	if touched.LastUsedAt == sentinel {
		t.Error("TouchLastUsed did not update last_used_at")
	}
	if touched.CreatedAt != set.CreatedAt {
		t.Error("TouchLastUsed clobbered created_at")
	}
	if err := ms.TouchLastUsed(ctx, strings.Repeat("ab", 32)); err == nil {
		t.Error("TouchLastUsed(nonexistent) succeeded, want ErrModelNotFound")
	} else if !errors.Is(err, ErrModelNotFound) {
		t.Errorf("TouchLastUsed(nonexistent) = %v, want ErrModelNotFound", err)
	}

	// Idempotent second pull: the existing valid member is reused — ZERO
	// additional HTTP content downloads.
	downloadsBefore, _, _ := hub.counts()
	set2 := mustPull(t, ms, "hf:TestOrg/TinyRepo", PullOptions{})
	downloadsAfter, _, _ := hub.counts()
	if downloadsAfter != downloadsBefore {
		t.Errorf("second pull performed %d additional downloads, want 0", downloadsAfter-downloadsBefore)
	}
	if set2.SetDigest != set.SetDigest {
		t.Errorf("second pull digest = %q, want %q", set2.SetDigest, set.SetDigest)
	}

	// Offline pinned-commit reuse: no Hub API calls at all.
	_, _, apiBefore := hub.counts()
	pinned := "hf:TestOrg/TinyRepo@" + hub.commit
	set3, err := ms.Pull(ctx, pinned, PullOptions{})
	if err != nil {
		t.Fatalf("Pull(pinned): %v", err)
	}
	if set3.SetDigest != set.SetDigest {
		t.Errorf("pinned pull digest = %q, want %q", set3.SetDigest, set.SetDigest)
	}
	if _, _, apiAfter := hub.counts(); apiAfter != apiBefore {
		t.Errorf("pinned pull made %d Hub API calls, want 0 (offline reuse)", apiAfter-apiBefore)
	}

	// Refresh forces the full pipeline even for a pinned reference.
	set4, err := ms.Pull(ctx, pinned, PullOptions{Refresh: true})
	if err != nil {
		t.Fatalf("Pull(pinned, Refresh): %v", err)
	}
	if set4.SetDigest != set.SetDigest {
		t.Errorf("refresh pull digest = %q, want %q", set4.SetDigest, set.SetDigest)
	}

	// Interrupted-pull recovery: a deleted member is re-downloaded.
	if err := os.Remove(onDisk); err != nil {
		t.Fatalf("remove member: %v", err)
	}
	set5 := mustPull(t, ms, "hf:TestOrg/TinyRepo", PullOptions{})
	if set5.SetDigest != set.SetDigest {
		t.Errorf("recovery pull digest = %q, want %q", set5.SetDigest, set.SetDigest)
	}
	if data, rerr := os.ReadFile(onDisk); rerr != nil || sha256Hex(data) != sha256Hex(fixture) {
		t.Fatalf("recovery did not restore the member: %v", rerr)
	}

	// Corrupt pre-existing member: hash mismatch → removed and re-downloaded.
	if err := os.WriteFile(onDisk, []byte("corrupted"), 0o644); err != nil {
		t.Fatalf("corrupt member: %v", err)
	}
	set6 := mustPull(t, ms, "hf:TestOrg/TinyRepo", PullOptions{})
	if set6.SetDigest != set.SetDigest {
		t.Errorf("corrupt-recovery pull digest = %q, want %q", set6.SetDigest, set.SetDigest)
	}
	if data, rerr := os.ReadFile(onDisk); rerr != nil || sha256Hex(data) != sha256Hex(fixture) {
		t.Fatalf("corrupt member was not re-downloaded: %v", rerr)
	}
}

// TestPullAliasRecordsInputSpelling verifies that an alias-driven pull records
// the input spelling for later lookup.
func TestPullAliasRecordsInputSpelling(t *testing.T) {
	fixture := readFixture(t)
	hub, srv := newMockHub(t)
	hub.addFile("stories260K-f32.gguf", fixture)

	al := &config.Aliases{
		Schema: config.SchemaVersion,
		Entries: map[string]config.AliasEntry{
			"tiny": {HFRef: "hf:TestOrg/TinyRepo"},
		},
	}
	ms, _ := newTestManager(t, srv.URL, al)
	ctx := context.Background()

	set := mustPull(t, ms, "tiny", PullOptions{})
	if len(set.Aliases) != 1 || set.Aliases[0] != "tiny" {
		t.Errorf("Aliases = %v, want [tiny]", set.Aliases)
	}
	if set.Source != "hf:TestOrg/TinyRepo@main" {
		t.Errorf("Source = %q, want the expanded canonical ref", set.Source)
	}
	byAlias, err := ms.Lookup(ctx, "tiny")
	if err != nil || byAlias.SetDigest != set.SetDigest {
		t.Fatalf("Lookup(alias): %v", err)
	}
}

// TestPullSplitShardsAndMMProj pulls a synthetic 2-shard split GGUF plus a
// vision mmproj and verifies shard consistency, GGUF metadata and the
// ResolveMembers role mapping (weights-shard / mmproj).
func TestPullSplitShardsAndMMProj(t *testing.T) {
	shard0 := buildShardGGUF(t, 0, 2, 3)
	shard1 := buildShardGGUF(t, 1, 2, 4)
	mmproj := buildMMProjGGUF(t)

	hub, srv := newMockHub(t)
	hub.addFile("shards/model-Q4_K_M-00001-of-00002.gguf", shard0)
	hub.addFile("shards/model-Q4_K_M-00002-of-00002.gguf", shard1)
	hub.addFile("mmproj-model-f16.gguf", mmproj)

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := context.Background()

	total := int64(len(shard0) + len(shard1) + len(mmproj))
	var last int64
	set := mustPull(t, ms, "hf:TestOrg/BigRepo:Q4_K_M", PullOptions{IncludeVision: true, OnProgress: func(p PullProgress) {
		if p.MembersTotal == 0 {
			return
		}
		records, err := download.ListActivityRecords(download.ActivityDir(paths.CacheHome()))
		if err != nil || len(records) != 1 {
			t.Errorf("activity records = %d, error = %v", len(records), err)
			return
		}
		r := records[0]
		if p.Phase == PullPhaseComplete && p.RelativePath != "" && r.Downloaded[p.DestPath].Size != p.TotalBytes {
			t.Errorf("missing completed file in journal: %s", p.RelativePath)
		}
		if r.MMProj != "mmproj-model-f16.gguf" {
			t.Errorf("journal projector = %q before all members finish", r.MMProj)
		}
		if r.TotalBytes != total || r.BytesDone < last || r.BytesDone > total {
			t.Errorf("%s: Downloads shows %d/%d after %d bytes, want total %d", p.Phase, r.BytesDone, r.TotalBytes, last, total)
		}
		last = r.BytesDone
	}})
	if last != total {
		t.Errorf("final bytes = %d, want %d", last, total)
	}
	if len(set.Members) != 3 {
		t.Fatalf("Members = %d, want 3", len(set.Members))
	}
	roles := map[string]int{}
	for _, m := range set.Members {
		roles[m.Role]++
	}
	if roles["model"] != 2 || roles["mmproj"] != 1 {
		t.Errorf("member roles = %v, want model:2 mmproj:1", roles)
	}
	if set.Metadata.Architecture != "llama" {
		t.Errorf("Architecture = %q, want llama (shard primary)", set.Metadata.Architecture)
	}

	// Files live under the model dir with directory names preserved.
	modelDir, err := paths.ModelDir("TestOrg", "BigRepo", hub.commit)
	if err != nil {
		t.Fatalf("ModelDir: %v", err)
	}
	for _, rel := range []string{
		filepath.Join("shards", "model-Q4_K_M-00001-of-00002.gguf"),
		filepath.Join("shards", "model-Q4_K_M-00002-of-00002.gguf"),
		"mmproj-model-f16.gguf",
	} {
		if _, err := os.Stat(filepath.Join(modelDir, rel)); err != nil {
			t.Errorf("member %s missing on disk: %v", rel, err)
		}
	}

	// Role mapping: 2 model members → weights-shard; mmproj → mmproj.
	resolved, err := ms.ResolveMembers(ctx, set)
	if err != nil {
		t.Fatalf("ResolveMembers: %v", err)
	}
	got := map[string]int{}
	for _, r := range resolved {
		got[r.Role]++
	}
	if got["weights-shard"] != 2 || got["mmproj"] != 1 {
		t.Errorf("resolved roles = %v, want weights-shard:2 mmproj:1", got)
	}
}

// TestPullMissingTrustedDigest verifies that a remote member with only a
// 40-hex Git OID (no LFS metadata, no X-Linked-Etag) fails with the typed
// ErrMissingTrustedDigest and leaves modelInventory.json untouched.
func TestPullMissingTrustedDigest(t *testing.T) {
	fixture := readFixture(t)
	hub, srv := newMockHub(t)
	hub.addFileNoLFS("stories260K-f32.gguf", fixture)

	ms, paths := newTestManager(t, srv.URL, nil)
	_, err := ms.Pull(context.Background(), "hf:TestOrg/TinyRepo", PullOptions{})
	if !errors.Is(err, ErrMissingTrustedDigest) {
		t.Fatalf("Pull = %v, want ErrMissingTrustedDigest", err)
	}
	// The inventory must not exist (or must be empty): nothing published.
	doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
	if rerr != nil {
		t.Fatalf("read inventory: %v", rerr)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("inventory has %d sets, want 0", len(doc.Sets))
	}
	// No downloads were performed either: the digest gate fires first.
	if downloads, _, _ := hub.counts(); downloads != 0 {
		t.Errorf("downloads = %d, want 0 (digest gate must fire before download)", downloads)
	}
	// And no model directory content was published.
	if _, serr := os.Stat(paths.ModelsDir()); serr == nil {
		// The models dir may exist but must hold no pulled files.
		entries, _ := os.ReadDir(filepath.Join(paths.ModelsDir(), "TestOrg"))
		if len(entries) > 0 {
			t.Errorf("model dir unexpectedly populated: %d entries", len(entries))
		}
	}
}

// TestPullCorruptGGUF verifies that a member whose SHA-256 matches but whose
// content is not a valid GGUF fails the step-5 GGUF check and leaves
// modelInventory.json clean.
func TestPullCorruptGGUF(t *testing.T) {
	corrupt := []byte("this is definitely not a GGUF file, but its digest is trusted")
	hub, srv := newMockHub(t)
	hub.addFile("fake.gguf", corrupt) // LFS OID = SHA-256 of the corrupt bytes

	ms, _ := newTestManager(t, srv.URL, nil)
	_, err := ms.Pull(context.Background(), "hf:TestOrg/FakeRepo", PullOptions{})
	if err == nil {
		t.Fatal("Pull(corrupt GGUF) succeeded, want GGUF verification failure")
	}
	if !strings.Contains(err.Error(), "GGUF") {
		t.Errorf("error = %v, want a GGUF verification failure", err)
	}
	doc, rerr := ms.Stores().ModelInventory().Read(context.Background())
	if rerr != nil {
		t.Fatalf("read inventory: %v", rerr)
	}
	if len(doc.Sets) != 0 {
		t.Errorf("inventory has %d sets, want 0 (step 5 must fail before publication)", len(doc.Sets))
	}
}

// TestPullIncompleteShards verifies that an incomplete split set (missing
// shard) is rejected by the 1C planner before anything is downloaded.
func TestPullIncompleteShards(t *testing.T) {
	shard0 := buildShardGGUF(t, 0, 2, 3)
	hub, srv := newMockHub(t)
	hub.addFile("model-00001-of-00002.gguf", shard0) // 00002 missing

	ms, _ := newTestManager(t, srv.URL, nil)
	_, err := ms.Pull(context.Background(), "hf:TestOrg/BigRepo", PullOptions{})
	if err == nil {
		t.Fatal("Pull(incomplete shards) succeeded, want planner rejection")
	}
	if downloads, _, _ := hub.counts(); downloads != 0 {
		t.Errorf("downloads = %d, want 0", downloads)
	}
}

// TestPullRequiresClients verifies the offline-only manager refuses Pull
// with a clear error instead of panicking.
func TestPullRequiresClients(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	offline := NewManager(paths, store.NewManager(paths), nil, nil)
	if _, err := offline.Pull(context.Background(), "hf:TestOrg/TinyRepo", PullOptions{}); err == nil {
		t.Fatal("offline Pull succeeded, want configuration error")
	}
}

// TestPullNestedQuantLayoutCatalogResolution reproduces the bug-report
// flow end to end: pull the nested Hugging Face layout
//
//	<org>/<repo>/<commit>/mmproj-F32.gguf
//	<org>/<repo>/<commit>/UD-Q4_K_XL/<prefix>-0000{1,2}-of-00002.gguf
//
// then "add the model from the model list to the catalog" (the entry
// records the set's canonical source reference, the quant lowercased) and
// resolve that catalog entry exactly the way serve/the TUI resolve it
// (catalogModelRef → Lookup → ResolveMembers). Before the fix the
// floating "@main" revision in the source reference never matched the
// pinned-commit Revision and the lookup failed with ErrModelNotFound.
func TestPullNestedQuantLayoutCatalogResolution(t *testing.T) {
	hub, srv := newMockHub(t)
	s1 := buildShardGGUF(t, 0, 2, 4)
	s2 := buildShardGGUF(t, 1, 2, 4)
	mm := buildMMProjGGUF(t)
	hub.addFile("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", s1)
	hub.addFile("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", s2)
	hub.addFile("mmproj-F32.gguf", mm)

	ms, paths := newTestManager(t, srv.URL, nil)
	ctx := context.Background()

	set := mustPull(t, ms, "hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL", PullOptions{IncludeVision: true})

	// The pull preserves the repository layout under the pinned revision
	// directory (the on-disk tree from the bug report).
	if set.Source != "hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL@main" {
		t.Errorf("Source = %q, want hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL@main", set.Source)
	}
	if set.Revision != hub.commit {
		t.Errorf("Revision = %q, want pinned commit %q", set.Revision, hub.commit)
	}
	base := filepath.Join(paths.DataHome(), "models", "unsloth", "Qwen4-35B-A3B-GGUF", hub.commit)
	for _, rel := range []string{
		filepath.Join("UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
		filepath.Join("UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
		"mmproj-F32.gguf",
	} {
		if _, err := os.Stat(filepath.Join(base, rel)); err != nil {
			t.Errorf("expected on-disk member %s: %v", rel, err)
		}
	}
	if len(set.Members) != 3 {
		t.Fatalf("Members = %d, want 3 (2 shards + mmproj)", len(set.Members))
	}

	// "Add from the model list to the catalog": the entry records the
	// set's canonical source (TUI catalogPrefillFromSet / CLI catalog add
	// resolution), quant lowercased, no separate revision.
	entry := store.DownloadableModel{
		ID:            "unsloth/Qwen4-35B-A3B-GGUF:ud-q4_k_xl",
		HFRef:         set.Source,
		Quant:         strings.ToLower(set.Quant),
		EnginePolicy:  "auto",
		RouterExposed: true,
	}
	// The catalog query construction (cmd_serve.go catalogModelRef /
	// internal/tui workload.go CatalogModelRef): the ref already carries
	// the quant and the "@main" revision, so it passes through verbatim.
	query := entry.HFRef
	got, err := ms.Lookup(ctx, query)
	if err != nil {
		t.Fatalf("Lookup(%q) after catalog add: %v", query, err)
	}
	if got.SetDigest != set.SetDigest {
		t.Errorf("Lookup resolved %q, want the pulled set %s", got.SetDigest, set.SetDigest)
	}

	// The resolved set materializes for the runtime adapter: 2 weights
	// shards + 1 mmproj, every member path on disk.
	resolved, rerr := ms.ResolveMembers(ctx, got)
	if rerr != nil {
		t.Fatalf("ResolveMembers: %v", rerr)
	}
	shards, projs := 0, 0
	for _, r := range resolved {
		switch r.Role {
		case "weights-shard":
			shards++
		case "mmproj":
			projs++
		}
		if _, serr := os.Stat(r.AbsPath); serr != nil {
			t.Errorf("resolved member %s missing on disk: %v", r.RelativePath, serr)
		}
	}
	if shards != 2 || projs != 1 {
		t.Errorf("resolved roles = %d weights-shard + %d mmproj, want 2 + 1", shards, projs)
	}
}

func TestPinnedReuseHonorsSelection(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("model-Q4_K_M.gguf", buildSyntheticGGUF(t, "llama", 3, func(b *ggufBuilder) { b.kvUint("llama.block_count", 4, 2) }))
	hub.addFile("model-Q8_0.gguf", buildSyntheticGGUF(t, "llama", 4, func(b *ggufBuilder) { b.kvUint("llama.block_count", 4, 3) }))
	hub.addFile("mmproj-model-f16.gguf", buildMMProjGGUF(t))
	hub.addFile("vision/mmproj-model-f32.gguf", buildMMProjGGUF(t))
	ms, _ := newTestManager(t, srv.URL, nil)
	ref := "hf:TestOrg/SharedRepo"
	pin := "@" + hub.commit
	first := mustPull(t, ms, ref+":Q4_K_M"+pin, PullOptions{})
	second := mustPull(t, ms, ref+":Q8_0"+pin, PullOptions{})
	if first.SetDigest == second.SetDigest || second.Quant != "Q8_0" {
		t.Fatalf("wrong pinned quant: %s", second.Quant)
	}
	for _, sel := range []string{"f16", "f32"} {
		set := mustPull(t, ms, ref+pin, PullOptions{Quant: "q4_k_m", IncludeVision: true, MMProjSelector: sel})
		if len(set.Members) != 2 || !strings.Contains(set.Members[1].RelativePath, sel) {
			t.Fatalf("wrong projector: %+v", set.Members)
		}
	}
	srv.Close()
	mustPull(t, ms, ref+pin, PullOptions{Quant: "q4_k_m", IncludeVision: true, MMProjSelector: "vision/mmproj-model-f32.gguf"})
	if set := mustPull(t, ms, ref+pin, PullOptions{Quant: "q4_k_m"}); set.SetDigest != first.SetDigest {
		t.Error("offline lookup changed selection")
	}
}

func TestSetProgressInterleavedOffsets(t *testing.T) {
	members := []aliases.PlannedMember{
		{RelativePath: "a", ExpectedSize: 100},
		{RelativePath: "b", ExpectedSize: 200},
		{RelativePath: "cached", ExpectedSize: 50},
	}
	var got PullProgress
	emit := withSetProgress(members, func(p PullProgress) { got = p })
	for _, step := range []struct {
		event PullProgress
		want  int64
	}{
		{PullProgress{RelativePath: "cached", Phase: PullPhaseReused, BytesTransferred: 50}, 50},
		{PullProgress{RelativePath: "a", Phase: PullPhaseProbing, ResumedFrom: 40}, 90},
		{PullProgress{RelativePath: "b", Phase: PullPhaseDownloading, BytesTransferred: 10}, 100},
		{PullProgress{RelativePath: "a", Phase: PullPhaseDownloading, BytesTransferred: 100}, 160},
		{PullProgress{RelativePath: "a", Phase: PullPhaseComplete, BytesTransferred: 100}, 160},
		{PullProgress{RelativePath: "b", Phase: PullPhaseVerifying, BytesTransferred: 200}, 350},
		{PullProgress{Phase: PullPhaseCommitting}, 350},
	} {
		emit(step.event)
		if got.SetBytesTransferred != step.want || got.SetTotalBytes != 350 || got.BytesTransferred != step.event.BytesTransferred {
			t.Fatalf("%s: got %+v, want %d/350 with original file offset", step.event.Phase, got, step.want)
		}
	}
}

func TestPullCompanions(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("base-Q4_K_M.gguf", readFixture(t))
	hub.addFile("dflash/a.gguf", buildSyntheticGGUF(t, "dflash", 1, nil))
	hub.addFile("dflash/b.gguf", buildSyntheticGGUF(t, "dflash", 2, nil))
	hub.addFile("mtp/head.gguf", buildSyntheticGGUF(t, "llama", 2, nil))
	ms, paths := newTestManager(t, srv.URL, nil)
	ref := "hf:TestOrg/SharedRepo:Q4_K_M@" + hub.commit
	plain := mustPull(t, ms, ref, PullOptions{})
	dir, err := paths.ModelDir("TestOrg", "SharedRepo", hub.commit)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "dflash/a.gguf")); !os.IsNotExist(err) {
		t.Fatal("unexpected default companion")
	}
	for _, sel := range []string{"dflash", "missing.gguf", "../a.gguf", "base-Q4_K_M.gguf"} {
		if _, err := ms.Pull(context.Background(), ref, PullOptions{Companions: []string{sel}}); err == nil {
			t.Errorf("accepted %s", sel)
		}
	}
	opts := PullOptions{Companions: []string{"dflash/a.gguf", "mtp"}}
	got := mustPull(t, ms, ref, opts)
	if got.SetDigest != plain.SetDigest || len(got.Members) != 1 {
		t.Fatalf("changed model identity: %+v", got)
	}
	for _, name := range []string{"dflash/a.gguf", "mtp/head.gguf"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	scan, err := ScanDirectory(dir)
	if err != nil || len(scan.Candidates) != 1 || len(scan.Skipped) != 2 {
		t.Fatalf("scan of downloaded companions: %+v %v", scan, err)
	}
	if n, _, _ := hub.counts(); n != 3 {
		t.Fatalf("downloads=%d, want 3", n)
	}
	mustPull(t, ms, ref, opts)
	if n, _, _ := hub.counts(); n != 3 {
		t.Fatal("downloaded verified files again")
	}
}

func TestCompanionsOnly(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("target-DFlash2-Q4.gguf", buildSyntheticGGUF(t, "dflash", 1, nil))
	ms, paths := newTestManager(t, srv.URL, nil)
	set := mustPull(t, ms, "hf:TestOrg/Draft", PullOptions{CompanionsOnly: true, Companions: []string{"dflash"}})
	sets, err := ms.List(context.Background())
	if err != nil || len(sets) != 0 || set.SetDigest != "" {
		t.Fatalf("unexpected registration %v, %v", sets, err)
	}
	records, err := download.ListActivityRecords(download.ActivityDir(paths.CacheHome()))
	if err != nil || len(records) != 1 || !records[0].CompanionsOnly || strings.Join(records[0].Companions, ",") != "dflash" {
		t.Fatalf("journal: %+v, %v", records, err)
	}
}

func TestPreviewPullReusesPinnedTree(t *testing.T) {
	for _, choose := range []bool{false, true} {
		hub, srv := newMockHub(t)
		hub.addFile("base-Q4_K_M.gguf", readFixture(t))
		hub.addFile("dflash/head.gguf", buildSyntheticGGUF(t, "dflash", 1, nil))
		ms, _ := newTestManager(t, srv.URL, nil)
		ref := "hf:TestOrg/Model:Q4_K_M"
		ctx := context.Background()
		preview, err := ms.PreviewPull(ctx, ref, PullOptions{})
		if err != nil || len(preview.Companions) != 1 {
			t.Fatalf("preview: %v %v", preview, err)
		}
		n, _, queries := hub.counts()
		if n != 0 {
			t.Fatal("download started before selection")
		}
		opts := PullOptions{Preview: preview}
		if _, err := ms.Pull(ctx, "hf:TestOrg/Other", opts); err == nil {
			t.Fatal("accepted mismatched preview")
		}
		want := 1
		if choose {
			opts.Companions = []string{preview.Companions[0].RelativePath}
			want++
		}
		mustPull(t, ms, ref, opts)
		if got, _, after := hub.counts(); got != want || after != queries {
			t.Fatalf("downloads %d want %d, API calls %d -> %d", got, want, queries, after)
		}
	}
}

func TestPinnedReuseRejectsRedirectedMember(t *testing.T) {
	hub, srv := newMockHub(t)
	hub.addFile("model.gguf", readFixture(t))
	ms, _ := newTestManager(t, srv.URL, nil)
	ref := "hf:TestOrg/Pinned@" + hub.commit
	set := mustPull(t, ms, ref, PullOptions{})
	base, err := ms.baseDirFor(set)
	if err != nil {
		t.Fatal(err)
	}
	src := filepath.Join(base, set.Members[0].RelativePath)
	moved := filepath.Join(t.TempDir(), "moved.gguf")
	if err := os.Rename(src, moved); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(moved, src); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := ms.reusePinnedSet(t.Context(), ref, PullOptions{}); ok || !errors.Is(err, config.ErrPathEscape) {
		t.Fatalf("reuse=%v err=%v", ok, err)
	}
}

func TestManagedReadsRejectInTreeRedirection(t *testing.T) {
	for _, kind := range []string{"file", "directory"} {
		t.Run(kind, func(t *testing.T) {
			hub, srv := newMockHub(t)
			hub.addFile("nested/model.gguf", readFixture(t))
			ms, _ := newTestManager(t, srv.URL, nil)
			ref := "hf:TestOrg/Pinned@" + hub.commit
			set := mustPull(t, ms, ref, PullOptions{})
			base, err := ms.baseDirFor(set)
			if err != nil {
				t.Fatal(err)
			}
			src := filepath.Join(base, "nested")
			if kind == "file" {
				src = filepath.Join(src, "model.gguf")
			}
			if err := os.Rename(src, src+".other"); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(src+".other", src); err != nil {
				t.Fatal(err)
			}
			if _, ok, err := ms.reusePinnedSet(t.Context(), ref, PullOptions{}); ok || !errors.Is(err, config.ErrPathEscape) {
				t.Errorf("pinned reuse=%v err=%v", ok, err)
			}
			if _, err := ms.ResolveMembers(t.Context(), set); !errors.Is(err, config.ErrPathEscape) {
				t.Errorf("launch: %v", err)
			}
			if _, _, err := ms.InspectMembers(set); !errors.Is(err, config.ErrPathEscape) {
				t.Errorf("inspect: %v", err)
			}
		})
	}
}
