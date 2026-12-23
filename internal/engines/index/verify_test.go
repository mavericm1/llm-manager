package index

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

// frozenNow is the deterministic "current time" used by the fixture tests
// (mirrors the validator suite's fixed clock; the valid fixtures are
// published 2026-12-17 and expire 2027-01-17).
func frozenNow() time.Time {
	return time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)
}

// expiredNow is the --now the 0B validator suite uses for the
// expired-snapshot fixture: exactly its expiry instant, so now < expires
// is false and the snapshot is expired.
func expiredNow() time.Time {
	return time.Date(2026, 12, 17, 0, 0, 0, 0, time.UTC)
}

// fixtureDigest reproduces the synthetic digests of the 0B fixture
// generator: sha256(label) for labels like "0b-fixture:s1:a1:archive".
func fixtureDigest(t *testing.T, label string) string {
	t.Helper()
	sum := sha256.Sum256([]byte(label))
	return hex.EncodeToString(sum[:])
}

// loadPriorState decodes a validator-style prior state document
// ({"schema": 1, "channels": {...}}) and returns the named channel state.
// The shape is identical to store.EngineListDoc.
func loadPriorState(t *testing.T, path, channel string) *store.ChannelState {
	t.Helper()
	data := readFixture(t, path)
	var doc store.EngineListDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("decode prior state %s: %v", path, err)
	}
	if doc.Schema != 1 {
		t.Fatalf("prior state %s: schema = %d, want 1", path, doc.Schema)
	}
	ch, ok := doc.Channels[channel]
	if !ok {
		return nil
	}
	return &ch
}

// verifyFixture runs VerifySnapshot against a fixture with the trusted key
// set, the given expected channel and a fixed clock.
func verifyFixture(t *testing.T, index, sig string, keys []PublicKey, channel string, now time.Time, prior *store.ChannelState) (VerifiedResult, error) {
	t.Helper()
	return VerifySnapshot(keys, readFixture(t, index), readFixture(t, sig), VerifyOptions{
		Channel: channel,
		Prior:   prior,
		Now:     now,
	})
}

func TestSnapshot1NoState(t *testing.T) {
	result, err := verifyFixture(t, snapshot1Path, snapshot1SigPath, loadTrustedKeys(t), "", frozenNow(), nil)
	if err != nil {
		t.Fatalf("VerifySnapshot: %v", err)
	}
	if result.Channel != "stable" || result.Snapshot != 1 {
		t.Errorf("channel/snapshot = %q/%d, want stable/1", result.Channel, result.Snapshot)
	}
	if result.PublishedAt != "2026-12-17T00:00:00Z" || result.Expires != "2027-01-17T00:00:00Z" {
		t.Errorf("published/expires = %s/%s", result.PublishedAt, result.Expires)
	}
	wantSHA := sha256.Sum256(readFixture(t, snapshot1Path))
	if result.SHA256 != hex.EncodeToString(wantSHA[:]) {
		t.Errorf("snapshot sha256 = %s, want %x", result.SHA256, wantSHA)
	}
	if result.ArtifactCount != 4 || len(result.ActiveArtifacts) != 4 || len(result.RevokedArtifacts) != 0 {
		t.Errorf("artifacts = %d (active %d, revoked %d), want 4/4/0", result.ArtifactCount, len(result.ActiveArtifacts), len(result.RevokedArtifacts))
	}
	if len(result.MergedRevokedSHA256) != 0 {
		t.Errorf("merged revocations = %v, want empty", result.MergedRevokedSHA256)
	}
}

func TestSnapshot1WithExpectedChannel(t *testing.T) {
	if _, err := verifyFixture(t, snapshot1Path, snapshot1SigPath, loadTrustedKeys(t), "stable", frozenNow(), nil); err != nil {
		t.Fatalf("VerifySnapshot with --channel stable: %v", err)
	}
}

func TestSnapshot2MonotonicBumpWithPriorState(t *testing.T) {
	prior := loadPriorState(t, priorState1Path, "stable")
	if prior == nil {
		t.Fatal("prior-state-1 has no stable channel entry")
	}
	result, err := verifyFixture(t, validDir+"/stable-snapshot-2.json", validDir+"/stable-snapshot-2.json.minisig", loadTrustedKeys(t), "", frozenNow(), prior)
	if err != nil {
		t.Fatalf("VerifySnapshot: %v", err)
	}
	if result.Snapshot != 2 {
		t.Errorf("snapshot = %d, want 2", result.Snapshot)
	}
	// B1 (cpu-generic) is revoked by its own archive sha256, B3 (cuda12)
	// by its executable_sha256, and B4 (mistral.rs prebuilt) by the
	// persisted known revocation. Only B2 (cpu-avx2 rev 2) stays active.
	if len(result.ActiveArtifacts) != 1 {
		t.Errorf("active artifacts = %d, want 1: %v", len(result.ActiveArtifacts), result.ActiveArtifacts)
	}
	revoked := make(map[string]bool, len(result.RevokedArtifacts))
	for _, a := range result.RevokedArtifacts {
		revoked[a.Name+"/"+a.Variant] = true
	}
	wantRevoked := map[string]bool{
		"llama.cpp/cpu-generic":  true,
		"llama.cpp/cuda12":       true,
		"mistral.rs/cpu-generic": true,
	}
	for name := range wantRevoked {
		if !revoked[name] {
			t.Errorf("revoked set missing %s (got %v)", name, revoked)
		}
	}
	if len(revoked) != len(wantRevoked) {
		t.Errorf("revoked set = %v, want %v", revoked, wantRevoked)
	}
	merged := make(map[string]bool, len(result.MergedRevokedSHA256))
	for _, d := range result.MergedRevokedSHA256 {
		merged[d] = true
	}
	wantMerged := []string{
		fixtureDigest(t, "0b-fixture:s1:a2:archive"), // snapshot-1 cpu-avx2 archive (cross-snapshot)
		fixtureDigest(t, "0b-fixture:s2:b1:archive"), // snapshot-2 cpu-generic archive
		fixtureDigest(t, "0b-fixture:s1:a3:exec"),    // cuda12 executable
		fixtureDigest(t, "0b-fixture:s1:a4:exec"),    // persisted known revocation
	}
	if len(merged) != len(wantMerged) {
		t.Errorf("merged revocations = %v, want %d entries", result.MergedRevokedSHA256, len(wantMerged))
	}
	for _, d := range wantMerged {
		if !merged[d] {
			t.Errorf("merged revocations missing %s", d)
		}
	}
	// Sorted, deduplicated canonical order.
	sorted := make([]string, len(result.MergedRevokedSHA256))
	copy(sorted, result.MergedRevokedSHA256)
	for i := 1; i < len(sorted); i++ {
		if sorted[i-1] >= sorted[i] {
			t.Errorf("merged revocations not sorted/deduplicated: %v", result.MergedRevokedSHA256)
			break
		}
	}
}

func TestSnapshot2WithoutStateFiltersOwnRevocations(t *testing.T) {
	result, err := verifyFixture(t, validDir+"/stable-snapshot-2.json", validDir+"/stable-snapshot-2.json.minisig", loadTrustedKeys(t), "", frozenNow(), nil)
	if err != nil {
		t.Fatalf("VerifySnapshot: %v", err)
	}
	// Without the persisted known revocation, B4 stays active; B1 (by
	// archive sha256) and B3 (by executable_sha256) are filtered.
	if len(result.ActiveArtifacts) != 2 {
		t.Errorf("active artifacts = %d, want 2", len(result.ActiveArtifacts))
	}
	revoked := make(map[string]bool, len(result.RevokedArtifacts))
	for _, a := range result.RevokedArtifacts {
		revoked[a.Name+"/"+a.Variant] = true
	}
	if !revoked["llama.cpp/cpu-generic"] || !revoked["llama.cpp/cuda12"] || revoked["mistral.rs/cpu-generic"] {
		t.Errorf("revoked set = %v", revoked)
	}
}

func TestIdempotentReverification(t *testing.T) {
	// Re-verifying the exact same accepted snapshot (same number, same
	// bytes) against the persisted state must succeed: no equivocation.
	prior := loadPriorState(t, priorState1Path, "stable")
	result, err := verifyFixture(t, snapshot1Path, snapshot1SigPath, loadTrustedKeys(t), "", frozenNow(), prior)
	if err != nil {
		t.Fatalf("VerifySnapshot idempotent: %v", err)
	}
	if result.Snapshot != 1 {
		t.Errorf("snapshot = %d, want 1", result.Snapshot)
	}
	// The persisted known revocation (prebuilt binary) still applies.
	if len(result.ActiveArtifacts) != 3 {
		t.Errorf("active artifacts = %d, want 3", len(result.ActiveArtifacts))
	}
	want := fixtureDigest(t, "0b-fixture:s1:a4:exec")
	if len(result.MergedRevokedSHA256) != 1 || result.MergedRevokedSHA256[0] != want {
		t.Errorf("merged revocations = %v, want [%s]", result.MergedRevokedSHA256, want)
	}
	if len(result.RevokedArtifacts) != 1 ||
		result.RevokedArtifacts[0].Name != "mistral.rs" ||
		result.RevokedArtifacts[0].Variant != "cpu-generic" {
		t.Errorf("revoked artifacts = %v, want [mistral.rs/cpu-generic]", result.RevokedArtifacts)
	}
}

func TestExperimentalSnapshotWithChannelFlag(t *testing.T) {
	result, err := verifyFixture(t, experimentalPath, experimentalSig, loadTrustedKeys(t), "experimental", frozenNow(), nil)
	if err != nil {
		t.Fatalf("VerifySnapshot: %v", err)
	}
	if result.Channel != "experimental" || result.ArtifactCount != 1 || len(result.ActiveArtifacts) != 1 {
		t.Errorf("channel=%q artifacts=%d active=%d, want experimental/1/1", result.Channel, result.ArtifactCount, len(result.ActiveArtifacts))
	}
}

func TestExperimentalSnapshotWithoutChannelFlag(t *testing.T) {
	if _, err := verifyFixture(t, experimentalPath, experimentalSig, loadTrustedKeys(t), "", frozenNow(), nil); err != nil {
		t.Fatalf("VerifySnapshot without channel flag: %v", err)
	}
}

func TestStateWithoutChannelEntryIsFirstSnapshot(t *testing.T) {
	// prior-state-1 only carries "stable"; an "experimental" snapshot
	// verified against it starts with no history.
	prior := loadPriorState(t, priorState1Path, "experimental")
	if prior != nil {
		t.Fatal("expected no experimental channel entry")
	}
	result, err := verifyFixture(t, experimentalPath, experimentalSig, loadTrustedKeys(t), "", frozenNow(), prior)
	if err != nil {
		t.Fatalf("VerifySnapshot: %v", err)
	}
	if len(result.MergedRevokedSHA256) != 0 {
		t.Errorf("merged revocations = %v, want empty", result.MergedRevokedSHA256)
	}
}

func TestKeyRotationFixtures(t *testing.T) {
	dir := invalidDir + "/untrusted-key"
	index, sig := dir+"/snapshot.json", dir+"/snapshot.json.minisig"

	// Only the trusted key: the untrusted key's signature is rejected.
	if _, err := verifyFixture(t, index, sig, loadTrustedKeys(t), "", frozenNow(), nil); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("untrusted-key error = %v, want ErrSignatureInvalid", err)
	}
	// Overlapping rotation: adding the second trusted key accepts either
	// key (registry-schema.md §10).
	both := loadAllTestKeys(t)
	if _, err := verifyFixture(t, index, sig, both, "", frozenNow(), nil); err != nil {
		t.Errorf("overlapping rotation error = %v, want nil", err)
	}
	// The signature also verifies against its own key alone.
	only := []PublicKey{loadPublicKey(t, untrustedPubPath)}
	if _, err := verifyFixture(t, index, sig, only, "", frozenNow(), nil); err != nil {
		t.Errorf("own-key error = %v, want nil", err)
	}
}

func TestSizeBoundsFixtures(t *testing.T) {
	trusted := loadTrustedKeys(t)
	now := frozenNow()

	t.Run("index over 4 MiB", func(t *testing.T) {
		big := make([]byte, MaxSnapshotBytes+1)
		_, err := VerifySnapshot(trusted, big, readFixture(t, snapshot1SigPath), VerifyOptions{Now: now})
		if !errors.Is(err, ErrSizeExceeded) {
			t.Errorf("oversize index error = %v, want ErrSizeExceeded", err)
		}
	})
	t.Run("signature over 4 KiB", func(t *testing.T) {
		bigSig := make([]byte, MaxSignatureBytes+1)
		_, err := VerifySnapshot(trusted, readFixture(t, snapshot1Path), bigSig, VerifyOptions{Now: now})
		if !errors.Is(err, ErrSizeExceeded) {
			t.Errorf("oversize signature error = %v, want ErrSizeExceeded", err)
		}
	})
	t.Run("index exactly at bound is not size rejected", func(t *testing.T) {
		// A 4 MiB file passes the size bound (then fails signature).
		atBound := make([]byte, MaxSnapshotBytes)
		for i := range atBound {
			atBound[i] = ' '
		}
		_, err := VerifySnapshot(trusted, atBound, readFixture(t, snapshot1SigPath), VerifyOptions{Now: now})
		if errors.Is(err, ErrSizeExceeded) {
			t.Errorf("at-bound index must not report ErrSizeExceeded, got %v", err)
		}
	})
	t.Run("missing signature", func(t *testing.T) {
		_, err := VerifySnapshot(trusted, readFixture(t, snapshot1Path), nil, VerifyOptions{Now: now})
		if !errors.Is(err, ErrSignatureMissing) {
			t.Errorf("missing-signature error = %v, want ErrSignatureMissing", err)
		}
	})
}

// invalidCases mirrors the frozen 0B validator table: every invalid fixture
// must be rejected with its exact typed error (plus any CLI-equivalent
// options the validator suite passes).
func invalidCases() map[string]struct {
	err     error
	channel string
	now     time.Time
	prior   *store.ChannelState
} {
	return map[string]struct {
		err     error
		channel string
		now     time.Time
		prior   *store.ChannelState
	}{
		"tampered-body":                  {err: ErrSignatureInvalid, now: frozenNow()},
		"missing-signature":              {err: ErrSignatureMissing, now: frozenNow()},
		"untrusted-key":                  {err: ErrSignatureInvalid, now: frozenNow()},
		"expired-snapshot":               {err: ErrSnapshotExpired, now: expiredNow()},
		"rollback":                       {err: ErrRollback, now: frozenNow()},
		"equivocation":                   {err: ErrEquivocation, now: frozenNow()},
		"wrong-schema":                   {err: ErrSchemaInvalid, now: frozenNow()},
		"channel-mismatch":               {err: ErrChannelMismatch, channel: "stable", now: frozenNow()},
		"non-https-url":                  {err: ErrSchemaInvalid, now: frozenNow()},
		"driver-dependent-missing-glibc": {err: ErrSchemaInvalid, now: frozenNow()},
		"fully-static-with-cuda":         {err: ErrSchemaInvalid, now: frozenNow()},
		"bad-sha256":                     {err: ErrSchemaInvalid, now: frozenNow()},
		"unknown-field":                  {err: ErrSchemaInvalid, now: frozenNow()},
		"raw-executable-path-mismatch":   {err: ErrSchemaInvalid, now: frozenNow()},
	}
}

func TestInvalidFixtures(t *testing.T) {
	cases := invalidCases()
	if len(cases) < 12 {
		t.Fatalf("expected at least 12 invalid fixtures, got %d", len(cases))
	}
	trusted := loadTrustedKeys(t)
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			dir := invalidDir + "/" + name
			index := dir + "/snapshot.json"
			sig := dir + "/snapshot.json.minisig"
			var rawSig []byte
			if name == "missing-signature" {
				// The fixture deliberately ships no signature file.
				if _, err := os.Stat(sig); !os.IsNotExist(err) {
					t.Fatalf("missing-signature fixture unexpectedly has %s", sig)
				}
			} else {
				rawSig = readFixture(t, sig)
			}
			prior := tc.prior
			if name == "rollback" || name == "equivocation" {
				prior = loadPriorState(t, dir+"/prior-state-2.json", "stable")
				if prior == nil {
					t.Fatal("prior-state-2 has no stable channel entry")
				}
			}
			_, err := VerifySnapshot(trusted, readFixture(t, index), rawSig, VerifyOptions{
				Channel: tc.channel,
				Prior:   prior,
				Now:     tc.now,
			})
			if err == nil {
				t.Fatalf("%s: expected error %v, got nil", name, tc.err)
			}
			if !errors.Is(err, tc.err) {
				t.Errorf("%s: error = %v, want %v", name, err, tc.err)
			}
		})
	}
}

// TestStrictJSONRejections covers parser-level rejections that the fixture
// set does not ship (duplicate keys, non-UTF-8, trailing data).
func TestStrictJSONRejections(t *testing.T) {
	trusted := loadTrustedKeys(t)
	now := frozenNow()
	// Build a snapshot whose signature is valid over its raw bytes: the
	// rejection must come from the strict parser, not the signature.
	sign := func(t *testing.T, raw []byte) []byte {
		t.Helper()
		priv, key := testKeypair(t)
		sigData := signWithTestKey(t, priv, key, raw, "timestamp:1\tfile:test", false)
		trusted = append(trusted, key)
		return sigData
	}

	t.Run("duplicate top-level key", func(t *testing.T) {
		raw := []byte(`{"schema": 1, "schema": 1, "channel": "stable", "snapshot": 1, "published_at": "2026-12-17T00:00:00Z", "expires": "2027-01-17T00:00:00Z", "revoked_sha256": [], "artifacts": []}`)
		if _, err := VerifySnapshot(trusted, raw, sign(t, raw), VerifyOptions{Now: now}); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("duplicate-key error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("duplicate nested key", func(t *testing.T) {
		// Reuse the valid snapshot but inject a duplicate key inside the
		// first artifact object; re-signing is not needed because the
		// duplicate-key walker rejects before the signature check matters
		// — here we verify the walker directly for nesting depth.
		valid := readFixture(t, snapshot1Path)
		patched := []byte(`{"a": {"x": 1, "x": 2}}`)
		if err := rejectDuplicateObjectKeys(patched); err == nil {
			t.Error("nested duplicate key not rejected")
		}
		if err := rejectDuplicateObjectKeys(valid); err != nil {
			t.Errorf("valid fixture rejected: %v", err)
		}
	})
	t.Run("invalid UTF-8", func(t *testing.T) {
		// Sign the invalid bytes so the signature check passes and the
		// strict parser performs the UTF-8 rejection (step order: the
		// signature always precedes parsing).
		raw := []byte(`{"schema": 1, "channel": "stab`)
		raw = append(raw, 0xff, '"', ':', 1, '}')
		if _, err := VerifySnapshot(trusted, raw, sign(t, raw), VerifyOptions{Now: now}); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("non-UTF-8 error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("trailing data", func(t *testing.T) {
		// The signature covers the EXACT raw bytes including trailing
		// data; the strict parser must reject the trailing document.
		raw := append(append([]byte{}, readFixture(t, snapshot1Path)...), '\n', '{', '}')
		if _, err := VerifySnapshot(trusted, raw, sign(t, raw), VerifyOptions{Now: now}); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("trailing-data error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("schema 1.0 is not the integer 1", func(t *testing.T) {
		raw := []byte(`{"schema": 1.0, "channel": "stable", "snapshot": 1, "published_at": "2026-12-17T00:00:00Z", "expires": "2027-01-17T00:00:00Z", "revoked_sha256": [], "artifacts": []}`)
		if _, err := VerifySnapshot(trusted, raw, sign(t, raw), VerifyOptions{Now: now}); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("schema=1.0 error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("snapshot 0 rejected", func(t *testing.T) {
		raw := []byte(`{"schema": 1, "channel": "stable", "snapshot": 0, "published_at": "2026-12-17T00:00:00Z", "expires": "2027-01-17T00:00:00Z", "revoked_sha256": [], "artifacts": []}`)
		if _, err := VerifySnapshot(trusted, raw, sign(t, raw), VerifyOptions{Now: now}); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("snapshot=0 error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("expires not after published_at", func(t *testing.T) {
		raw := []byte(`{"schema": 1, "channel": "stable", "snapshot": 1, "published_at": "2027-01-17T00:00:00Z", "expires": "2027-01-17T00:00:00Z", "revoked_sha256": [], "artifacts": []}`)
		if _, err := VerifySnapshot(trusted, raw, sign(t, raw), VerifyOptions{Now: now}); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("expires==published error = %v, want ErrSchemaInvalid", err)
		}
	})
}

// TestBackendVocabularySYCLROCMArtifacts pins the index validator's
// handling of the sycl/rocm backend vocabulary: a well-formed sycl or rocm
// artifact verifies, and each conditional-key violation is rejected with
// ErrSchemaInvalid. Artifacts are patched from the valid cuda fixture and
// re-signed with a test key so the signature never masks schema failures.
func TestBackendVocabularySYCLROCMArtifacts(t *testing.T) {
	trusted := loadTrustedKeys(t)
	now := frozenNow()
	sign := func(t *testing.T, raw []byte) []byte {
		t.Helper()
		priv, key := testKeypair(t)
		sigData := signWithTestKey(t, priv, key, raw, "timestamp:1\tfile:test", false)
		trusted = append(trusted, key)
		return sigData
	}

	// patchCudaArtifact returns the valid fixture with its first cuda
	// artifact replaced by mutate's result. mutate receives a deep-ish
	// copy of the cuda artifact map and may add/delete keys.
	patchCudaArtifact := func(t *testing.T, mutate func(art map[string]any)) []byte {
		t.Helper()
		var doc map[string]any
		if err := json.Unmarshal(readFixture(t, snapshot1Path), &doc); err != nil {
			t.Fatalf("unmarshal fixture: %v", err)
		}
		arts, ok := doc["artifacts"].([]any)
		if !ok || len(arts) == 0 {
			t.Fatal("fixture has no artifacts")
		}
		for i, raw := range arts {
			art, ok := raw.(map[string]any)
			if !ok || art["backend"] != "cuda" {
				continue
			}
			mutate(art)
			arts[i] = art
			break
		}
		raw, err := json.Marshal(doc)
		if err != nil {
			t.Fatalf("marshal patched doc: %v", err)
		}
		return raw
	}

	verify := func(t *testing.T, raw []byte) error {
		t.Helper()
		_, err := VerifySnapshot(trusted, raw, sign(t, raw), VerifyOptions{Now: now})
		return err
	}

	t.Run("sycl artifact accepted", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["backend"] = "sycl"
			art["mode"] = "prebuilt"
			art["linkage"] = "prebuilt-upstream"
			delete(art["provenance"].(map[string]any), "flake_lock_sha256")
			delete(art, "cuda")
			art["sycl"] = map[string]any{"runtime_version": "2026.2", "loader_discovery": "linked"}
		})
		if err := verify(t, raw); err != nil {
			t.Errorf("valid sycl artifact rejected: %v", err)
		}
	})
	t.Run("rocm artifact accepted", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["backend"] = "rocm"
			delete(art, "cuda")
			art["rocm"] = map[string]any{"runtime_version": "6.4.4"}
		})
		if err := verify(t, raw); err != nil {
			t.Errorf("valid rocm artifact rejected: %v", err)
		}
	})
	t.Run("sycl backend without sycl object", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["backend"] = "sycl"
			art["mode"] = "prebuilt"
			art["linkage"] = "prebuilt-upstream"
			delete(art["provenance"].(map[string]any), "flake_lock_sha256")
			delete(art, "cuda")
		})
		if err := verify(t, raw); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("rocm backend without rocm object", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["backend"] = "rocm"
			delete(art, "cuda")
		})
		if err := verify(t, raw); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("sycl on non-sycl backend", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["sycl"] = map[string]any{"runtime_version": "2026.2", "loader_discovery": "linked"}
		})
		if err := verify(t, raw); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("rocm on non-rocm backend", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["rocm"] = map[string]any{"runtime_version": "6.4.4"}
		})
		if err := verify(t, raw); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("sycl loader_discovery must be linked", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["backend"] = "sycl"
			art["mode"] = "prebuilt"
			art["linkage"] = "prebuilt-upstream"
			delete(art["provenance"].(map[string]any), "flake_lock_sha256")
			delete(art, "cuda")
			art["sycl"] = map[string]any{"runtime_version": "2026.2", "loader_discovery": "dlopen"}
		})
		if err := verify(t, raw); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("rocm runtime_version required", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["backend"] = "rocm"
			delete(art, "cuda")
			art["rocm"] = map[string]any{"runtime_version": ""}
		})
		if err := verify(t, raw); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("error = %v, want ErrSchemaInvalid", err)
		}
	})
	t.Run("unknown backend rejected", func(t *testing.T) {
		raw := patchCudaArtifact(t, func(art map[string]any) {
			art["backend"] = "opencl"
			delete(art, "cuda")
		})
		if err := verify(t, raw); !errors.Is(err, ErrSchemaInvalid) {
			t.Errorf("error = %v, want ErrSchemaInvalid", err)
		}
	})
}

// TestDigestMergeOrder pins the sorted/deduplicated union semantics.
func TestDigestMergeOrder(t *testing.T) {
	got := mergeDigests([]string{"c", "a", "a"}, []string{"b", "a"})
	want := []string{"a", "b", "c"}
	if len(got) != len(want) {
		t.Fatalf("mergeDigests = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("mergeDigests = %v, want %v", got, want)
		}
	}
}
