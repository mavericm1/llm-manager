package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/llm-manager/llm-manager/internal/store"
)

// importLocalGGUF imports one content blob as a local set under the given
// repo name and quant, returning the published set.
func importLocalGGUF(t *testing.T, ms *Manager, repo, quant string, content []byte) store.ModelSet {
	t.Helper()
	dir := t.TempDir()
	src := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(src, content, 0o644); err != nil {
		t.Fatalf("write source: %v", err)
	}
	set, err := ms.Import(context.Background(), src, ImportOptions{Name: repo, Quant: quant, Copy: true})
	if err != nil {
		t.Fatalf("Import(%q): %v", repo, err)
	}
	return set
}

// seedHubSetDirectly publishes one Hub-origin set directly into the
// inventory (no network) so local/Hub namespace separation can be tested.
func seedHubSetDirectly(t *testing.T, ms *Manager, org, repo, rev, quant string) store.ModelSet {
	t.Helper()
	content := buildSyntheticGGUF(t, "llama", 0, nil)
	members := []store.FileMember{{
		Role:         "model",
		RelativePath: "hub.gguf",
		Size:         int64(len(content)),
		SHA256:       sha256Hex(content),
	}}
	digest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("compute digest: %v", err)
	}
	set := store.ModelSet{
		SetDigest: digest,
		Source:    "hf:" + org + "/" + repo,
		Org:       org,
		Repo:      repo,
		Revision:  rev,
		Quant:     quant,
		Format:    "gguf",
		Origin:    store.OriginHub,
		BaseDir:   filepath.Join("models", org, repo, rev),
		Members:   members,
	}
	if err := ms.Stores().ModelInventory().Update(context.Background(), func(d *store.ModelInventoryDoc) error {
		d.Sets[digest] = set
		return nil
	}); err != nil {
		t.Fatalf("seed hub set: %v", err)
	}
	return set
}

// TestLookupLocalAndSHA256Refs exercises the local: and sha256: lookup
// forms: bare repo, @<rev>, case-insensitive :<quant>, exact digest,
// not-found and malformed-digest fallthrough.
func TestLookupLocalAndSHA256Refs(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()

	set := importLocalGGUF(t, ms, "solo", "f32", readFixture(t))

	t.Run("bare local ref", func(t *testing.T) {
		got, err := ms.Lookup(ctx, "local:solo")
		if err != nil {
			t.Fatalf("Lookup(local:solo): %v", err)
		}
		if got.SetDigest != set.SetDigest {
			t.Errorf("digest = %q, want %q", got.SetDigest, set.SetDigest)
		}
	})

	t.Run("local ref with revision", func(t *testing.T) {
		got, err := ms.Lookup(ctx, "local:solo@"+set.Revision)
		if err != nil {
			t.Fatalf("Lookup(local:solo@rev): %v", err)
		}
		if got.SetDigest != set.SetDigest {
			t.Errorf("digest = %q, want %q", got.SetDigest, set.SetDigest)
		}
	})

	t.Run("local ref with wrong revision is not found", func(t *testing.T) {
		if _, err := ms.Lookup(ctx, "local:solo@sha256-000000000000"); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Lookup(local:solo@wrongrev) = %v, want ErrModelNotFound", err)
		}
	})

	t.Run("local ref quant compares case-insensitively", func(t *testing.T) {
		for _, q := range []string{"f32", "F32"} {
			got, err := ms.Lookup(ctx, "local:solo:"+q)
			if err != nil {
				t.Fatalf("Lookup(local:solo:%s): %v", q, err)
			}
			if got.SetDigest != set.SetDigest {
				t.Errorf("digest = %q, want %q", got.SetDigest, set.SetDigest)
			}
		}
	})

	t.Run("local ref with non-matching quant is not found", func(t *testing.T) {
		if _, err := ms.Lookup(ctx, "local:solo:q4_k_m"); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Lookup(local:solo:q4_k_m) = %v, want ErrModelNotFound", err)
		}
	})

	t.Run("explicit sha256 digest ref", func(t *testing.T) {
		got, err := ms.Lookup(ctx, "sha256:"+set.SetDigest)
		if err != nil {
			t.Fatalf("Lookup(sha256:<digest>): %v", err)
		}
		if got.SetDigest != set.SetDigest {
			t.Errorf("digest = %q, want %q", got.SetDigest, set.SetDigest)
		}
	})

	t.Run("unknown sha256 digest ref is not found", func(t *testing.T) {
		unknown := "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
		if _, err := ms.Lookup(ctx, "sha256:"+unknown); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Lookup(sha256:<unknown>) = %v, want ErrModelNotFound", err)
		}
	})

	t.Run("missing local repo is not found", func(t *testing.T) {
		if _, err := ms.Lookup(ctx, "local:does-not-exist"); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Lookup(local:missing) = %v, want ErrModelNotFound", err)
		}
	})
}

// TestLookupLocalRefAmbiguousAndNamespaces proves:
//   - two sets under the same local repo make a bare "local:<repo>" query
//     ambiguous (ErrAmbiguousModel), while "@<rev>" and ":<quant>" narrow
//     it to the unique set, and
//   - the local: and hf: namespaces never cross-match (a local import is
//     invisible to hf: refs; a Hub set is invisible to local: refs).
func TestLookupLocalRefAmbiguousAndNamespaces(t *testing.T) {
	ms, _ := newTestManager(t, "", nil)
	ctx := context.Background()

	setA := importLocalGGUF(t, ms, "tiny", "f32", readFixture(t))
	setB := importLocalGGUF(t, ms, "tiny", "q8_0", buildSyntheticGGUF(t, "llama", 0, nil))
	hub := seedHubSetDirectly(t, ms, "testorg", "stories", "abc123", "f32")

	t.Run("bare local repo with two sets is ambiguous", func(t *testing.T) {
		if _, err := ms.Lookup(ctx, "local:tiny"); !errors.Is(err, ErrAmbiguousModel) {
			t.Errorf("Lookup(local:tiny) = %v, want ErrAmbiguousModel", err)
		}
	})

	t.Run("revision narrows to the unique set", func(t *testing.T) {
		got, err := ms.Lookup(ctx, "local:tiny@"+setB.Revision)
		if err != nil {
			t.Fatalf("Lookup(local:tiny@rev): %v", err)
		}
		if got.SetDigest != setB.SetDigest {
			t.Errorf("digest = %q, want %q", got.SetDigest, setB.SetDigest)
		}
	})

	t.Run("quant narrows to the unique set", func(t *testing.T) {
		got, err := ms.Lookup(ctx, "local:tiny:q8_0")
		if err != nil {
			t.Fatalf("Lookup(local:tiny:q8_0): %v", err)
		}
		if got.SetDigest != setB.SetDigest {
			t.Errorf("digest = %q, want %q", got.SetDigest, setB.SetDigest)
		}
		got, err = ms.Lookup(ctx, "local:tiny:f32")
		if err != nil {
			t.Fatalf("Lookup(local:tiny:f32): %v", err)
		}
		if got.SetDigest != setA.SetDigest {
			t.Errorf("digest = %q, want %q", got.SetDigest, setA.SetDigest)
		}
	})

	t.Run("local imports are invisible to hf: refs", func(t *testing.T) {
		if _, err := ms.Lookup(ctx, "hf:local/tiny"); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Lookup(hf:local/tiny) = %v, want ErrModelNotFound", err)
		}
	})

	t.Run("Hub sets are invisible to local: refs", func(t *testing.T) {
		if _, err := ms.Lookup(ctx, "local:testorg"); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Lookup(local:testorg) = %v, want ErrModelNotFound", err)
		}
		if _, err := ms.Lookup(ctx, "local:stories"); !errors.Is(err, ErrModelNotFound) {
			t.Errorf("Lookup(local:stories) = %v, want ErrModelNotFound", err)
		}
	})

	t.Run("Hub refs still resolve Hub sets", func(t *testing.T) {
		got, err := ms.Lookup(ctx, "hf:testorg/stories")
		if err != nil {
			t.Fatalf("Lookup(hf:testorg/stories): %v", err)
		}
		if got.SetDigest != hub.SetDigest {
			t.Errorf("digest = %q, want %q", got.SetDigest, hub.SetDigest)
		}
	})
}
