package modelstore

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

// seedSetForAliasesTest publishes one synthetic set directly into the
// inventory store (no network, no GGUF parsing) and returns it.
func seedSetForAliasesTest(t *testing.T, ms *Manager, repo string) store.ModelSet {
	t.Helper()
	content := buildSyntheticGGUF(t, "llama", 0, nil)
	members := []store.FileMember{{
		Role:         "model",
		RelativePath: repo + ".gguf",
		Size:         int64(len(content)),
		SHA256:       sha256Hex(content),
	}}
	digest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("compute digest: %v", err)
	}
	set := store.ModelSet{
		SetDigest: digest,
		Source:    "local:" + repo,
		Org:       "local",
		Repo:      repo,
		Revision:  digest[:12],
		Format:    "gguf",
		Origin:    store.OriginImportCopy,
		BaseDir:   filepath.Join("models", "local", repo, digest[:12]),
		Members:   members,
	}
	if err := ms.Stores().ModelInventory().Update(context.Background(), func(d *store.ModelInventoryDoc) error {
		d.Sets[digest] = set
		return nil
	}); err != nil {
		t.Fatalf("seed set: %v", err)
	}
	return set
}

func TestSetAliasesReplaceDedupeAndPersist(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	set := seedSetForAliasesTest(t, ms, "aliasy")

	got, err := ms.SetAliases(ctx, set.SetDigest, []string{" alpha ", "beta", "alpha", ""})
	if err != nil {
		t.Fatalf("SetAliases: %v", err)
	}
	want := []string{"alpha", "beta"}
	if len(got.Aliases) != len(want) {
		t.Fatalf("aliases = %v, want %v", got.Aliases, want)
	}
	for i := range want {
		if got.Aliases[i] != want[i] {
			t.Fatalf("aliases = %v, want %v", got.Aliases, want)
		}
	}

	// The update is durable: a fresh read sees the same aliases.
	doc, err := ms.Stores().ModelInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read inventory: %v", err)
	}
	persisted := doc.Sets[set.SetDigest]
	if len(persisted.Aliases) != 2 || persisted.Aliases[0] != "alpha" || persisted.Aliases[1] != "beta" {
		t.Errorf("persisted aliases = %v, want [alpha beta]", persisted.Aliases)
	}
}

func TestSetAliasesClear(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	set := seedSetForAliasesTest(t, ms, "clearable")

	if _, err := ms.SetAliases(ctx, set.SetDigest, []string{"one"}); err != nil {
		t.Fatalf("SetAliases: %v", err)
	}
	got, err := ms.SetAliases(ctx, set.SetDigest, nil)
	if err != nil {
		t.Fatalf("SetAliases(clear): %v", err)
	}
	if len(got.Aliases) != 0 {
		t.Errorf("aliases after clear = %v, want empty", got.Aliases)
	}
}

func TestSetAliasesValidation(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	set := seedSetForAliasesTest(t, ms, "validate")

	// Not a 64-hex digest.
	if _, err := ms.SetAliases(ctx, "nope", []string{"x"}); err == nil {
		t.Fatal("SetAliases accepted a malformed digest")
	}
	// Invalid alias segments (traversal, whitespace, empty-after-trim only
	// is fine — clears nothing).
	for _, bad := range []string{"has space", "../escape", "a/b"} {
		if _, err := ms.SetAliases(ctx, set.SetDigest, []string{bad}); err == nil {
			t.Errorf("SetAliases accepted invalid alias %q", bad)
		}
	}
	// Unknown set digest fails with ErrModelNotFound.
	unknown := strings.Repeat("ab", 32)
	_, err := ms.SetAliases(ctx, unknown, []string{"x"})
	if !errors.Is(err, ErrModelNotFound) {
		t.Fatalf("SetAliases(unknown) error = %v, want ErrModelNotFound", err)
	}
}

func TestSetAliasesKeepsOtherSets(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()
	a := seedSetForAliasesTest(t, ms, "aaa")
	b := seedSetForAliasesTest(t, ms, "bbb")

	if _, err := ms.SetAliases(ctx, a.SetDigest, []string{"only-a"}); err != nil {
		t.Fatalf("SetAliases: %v", err)
	}
	doc, err := ms.Stores().ModelInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read inventory: %v", err)
	}
	if len(doc.Sets[b.SetDigest].Aliases) != 0 {
		t.Errorf("set b aliases were modified: %v", doc.Sets[b.SetDigest].Aliases)
	}
}