package index

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

// newTestClient builds a client over an isolated root with the trusted
// fixture key and the frozen clock.
func newTestClient(t *testing.T) (*Client, config.Paths) {
	t.Helper()
	root := t.TempDir()
	paths := config.PathsFromRoot(root)
	client := &Client{
		Paths:       paths,
		Stores:      store.NewManager(paths),
		TrustedKeys: loadTrustedKeys(t),
		Clock:       func() time.Time { return frozenNow() },
	}
	return client, paths
}

// seedChannel writes a channel state directly through the store manager
// (simulating previously persisted history).
func seedChannel(t *testing.T, client *Client, channel string, state store.ChannelState) {
	t.Helper()
	err := client.Stores.EngineList().Update(context.Background(), func(doc *store.EngineListDoc) error {
		if doc.Channels == nil {
			doc.Channels = map[string]store.ChannelState{}
		}
		doc.Channels[channel] = state
		return nil
	})
	if err != nil {
		t.Fatalf("seed channel %s: %v", channel, err)
	}
}

func readChannelState(t *testing.T, client *Client, channel string) store.ChannelState {
	t.Helper()
	doc, err := client.Stores.EngineList().Read(context.Background())
	if err != nil {
		t.Fatalf("read engineList: %v", err)
	}
	return doc.Channels[channel]
}

func TestVerifyAndCommitPersistsState(t *testing.T) {
	client, paths := newTestClient(t)
	ctx := context.Background()
	result, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, snapshot1Path), readFixture(t, snapshot1SigPath))
	if err != nil {
		t.Fatalf("VerifyAndCommit: %v", err)
	}
	ch := readChannelState(t, client, "stable")
	if ch.LastSnapshot != result.Snapshot || ch.LastSnapshot != 1 {
		t.Errorf("last_snapshot = %d, want 1", ch.LastSnapshot)
	}
	if ch.LastSHA256 != result.SHA256 || ch.LastSHA256 == "" {
		t.Errorf("last_sha256 = %q, want %q", ch.LastSHA256, result.SHA256)
	}
	if ch.Expires != "2027-01-17T00:00:00Z" || ch.PublishedAt != "2026-12-17T00:00:00Z" {
		t.Errorf("expires/published = %s/%s", ch.Expires, ch.PublishedAt)
	}
	if ch.SnapshotVerifiedAt == "" {
		t.Error("snapshot_verified_at is empty")
	}
	if len(ch.Artifacts) != 4 {
		t.Errorf("persisted artifacts = %d, want 4", len(ch.Artifacts))
	}
	// The verified raw bytes are cached under <cache>/indexes/<channel>/.
	if _, err := os.Stat(filepath.Join(paths.IndexesCacheDir(), "stable", "snapshot.json")); err != nil {
		t.Errorf("cached snapshot missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(paths.IndexesCacheDir(), "stable", "snapshot.json.minisig")); err != nil {
		t.Errorf("cached signature missing: %v", err)
	}
	// The persisted document round-trips through the strict store reader.
	doc, err := client.Stores.EngineList().Read(ctx)
	if err != nil {
		t.Fatalf("re-read engineList: %v", err)
	}
	if doc.Schema != 1 {
		t.Errorf("persisted schema = %d, want 1", doc.Schema)
	}
}

func TestVerifyAndCommitFailureLeavesStateUntouched(t *testing.T) {
	client, _ := newTestClient(t)
	ctx := context.Background()
	if _, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, snapshot1Path), readFixture(t, snapshot1SigPath)); err != nil {
		t.Fatalf("initial commit: %v", err)
	}
	before := readChannelState(t, client, "stable")

	// A tampered body must fail with ErrSignatureInvalid and leave the
	// persisted state byte-for-byte intact.
	tampered := readFixture(t, snapshot1Path)
	tampered[len(tampered)-2] ^= 0x01
	if _, err := client.VerifyAndCommit(ctx, "stable", tampered, readFixture(t, snapshot1SigPath)); !errors.Is(err, ErrSignatureInvalid) {
		t.Fatalf("tampered commit error = %v, want ErrSignatureInvalid", err)
	}
	after := readChannelState(t, client, "stable")
	// Compare the canonical JSON encodings: pointer addresses inside
	// nested CUDA/Vulkan blocks differ between reads by construction.
	beforeJSON, err := json.Marshal(before)
	if err != nil {
		t.Fatal(err)
	}
	afterJSON, err := json.Marshal(after)
	if err != nil {
		t.Fatal(err)
	}
	if string(beforeJSON) != string(afterJSON) {
		t.Errorf("state changed after failed commit:\nbefore %s\nafter  %s", beforeJSON, afterJSON)
	}

	// An expired snapshot (fixed clock at the expiry instant) also leaves
	// state untouched.
	expiredClient := *client // value copy: isolates the clock override
	expiredClient.Clock = func() time.Time { return expiredNow() }
	if _, err := expiredClient.VerifyAndCommit(ctx, "stable", readFixture(t, invalidDir+"/expired-snapshot/snapshot.json"), readFixture(t, invalidDir+"/expired-snapshot/snapshot.json.minisig")); !errors.Is(err, ErrSnapshotExpired) {
		t.Fatalf("expired commit error = %v, want ErrSnapshotExpired", err)
	}
	// Channel mismatch likewise.
	if _, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, validDir+"/experimental-snapshot-1.json"), readFixture(t, validDir+"/experimental-snapshot-1.json.minisig")); !errors.Is(err, ErrChannelMismatch) {
		t.Fatalf("mismatched commit error = %v, want ErrChannelMismatch", err)
	}
}

func TestVerifyAndCommitChecksHistoryAtCommit(t *testing.T) {
	client, _ := newTestClient(t)
	ctx := t.Context()
	// Complete a second refresh while the first is in progress. The
	// verification clock gives a deterministic interleaving without sleeps.
	older := *client
	older.Clock = func() time.Time {
		older.Clock = client.Clock
		if _, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, validDir+"/stable-snapshot-2.json"), readFixture(t, validDir+"/stable-snapshot-2.json.minisig")); err != nil {
			t.Fatal(err)
		}
		return frozenNow()
	}
	if _, err := older.VerifyAndCommit(ctx, "stable", readFixture(t, snapshot1Path), readFixture(t, snapshot1SigPath)); !errors.Is(err, ErrRollback) {
		t.Fatalf("late commit did not reject snapshot 1: %v", err)
	}
	if ch := readChannelState(t, client, "stable"); ch.LastSnapshot != 2 || len(ch.KnownRevokedSHA256) == 0 {
		t.Fatalf("late commit lost newer trust history: %+v", ch)
	}
}

func TestChannelArtifactsRetainsOnlyRevokedCompanions(t *testing.T) {
	const library = "revoked-library"
	affected := store.RegistryArtifact{SHA256: "archive", Companions: []store.CompanionArchive{{SHA256: library}}}
	other := store.RegistryArtifact{SHA256: "retired", Companions: []store.CompanionArchive{{SHA256: "safe"}}}
	doc := &store.EngineListDoc{Channels: map[string]store.ChannelState{
		store.ChannelStable: {Artifacts: []store.RegistryArtifact{affected, other}},
	}}
	// The revoking snapshot also drops both packages. Only the affected
	// archive needs to survive, and only for the legacy revocation check.
	next := VerifiedResult{Channel: store.ChannelStable, MergedRevokedSHA256: []string{library}}
	for range 2 {
		got := channelArtifacts(doc, next)
		if len(got) != 1 || got[0].SHA256 != affected.SHA256 {
			t.Fatalf("retained the wrong listings: %+v", got)
		}
		doc.Channels[store.ChannelStable] = store.ChannelState{Artifacts: got, KnownRevokedSHA256: next.MergedRevokedSHA256}
		next.RevokedArtifacts = []store.RegistryArtifact{affected}
	}
}

func TestVerifyAndCommitRollbackAndEquivocation(t *testing.T) {
	client, _ := newTestClient(t)
	ctx := context.Background()

	// Persist snapshot 2 first (valid monotonic bump from snapshot 1).
	if _, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, validDir+"/stable-snapshot-2.json"), readFixture(t, validDir+"/stable-snapshot-2.json.minisig")); err != nil {
		t.Fatalf("commit snapshot 2: %v", err)
	}
	before := readChannelState(t, client, "stable")
	if before.LastSnapshot != 2 {
		t.Fatalf("last_snapshot = %d, want 2", before.LastSnapshot)
	}

	// Snapshot 1 against persisted history 2: rollback.
	if _, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, snapshot1Path), readFixture(t, snapshot1SigPath)); !errors.Is(err, ErrRollback) {
		t.Errorf("rollback error = %v, want ErrRollback", err)
	}
	// Re-submitting the SAME snapshot 2 bytes: idempotent accept.
	if _, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, validDir+"/stable-snapshot-2.json"), readFixture(t, validDir+"/stable-snapshot-2.json.minisig")); err != nil {
		t.Errorf("idempotent re-commit error = %v, want nil", err)
	}
	// Equivocation: same snapshot number, different raw bytes.
	// (The tampered snapshot-2 body keeps snapshot number 2.)
	tampered := readFixture(t, validDir+"/stable-snapshot-2.json")
	tampered[len(tampered)-2] ^= 0x01
	if _, err := client.VerifyAndCommit(ctx, "stable", tampered, readFixture(t, validDir+"/stable-snapshot-2.json.minisig")); !errors.Is(err, ErrSignatureInvalid) {
		// Tampered bytes fail the SIGNATURE first (step 2 precedes
		// step 7); the true equivocation class needs a validly signed
		// but different document, which only the fixture's prior-state
		// test exercises below.
		t.Errorf("tampered equivocation error = %v, want ErrSignatureInvalid", err)
	}
	after := readChannelState(t, client, "stable")
	if after.LastSnapshot != 2 || after.LastSHA256 != before.LastSHA256 {
		t.Errorf("state drifted after failures: %+v", after)
	}
}

func TestVerifyAndCommitEquivocationAgainstForeignState(t *testing.T) {
	client, _ := newTestClient(t)
	ctx := context.Background()
	// Persist snapshot 1 with a DIFFERENT last_sha256 than the real
	// snapshot-1 bytes: re-submitting those exact bytes is equivocation.
	seedChannel(t, client, "stable", store.ChannelState{
		LastSnapshot: 1,
		LastSHA256:   "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
	})
	if _, err := client.VerifyAndCommit(ctx, "stable", readFixture(t, snapshot1Path), readFixture(t, snapshot1SigPath)); !errors.Is(err, ErrEquivocation) {
		t.Errorf("equivocation error = %v, want ErrEquivocation", err)
	}
}

func TestVerifyAndCommitInvalidChannelName(t *testing.T) {
	client, _ := newTestClient(t)
	if _, err := client.VerifyAndCommit(context.Background(), "beta", nil, nil); err == nil {
		t.Error("VerifyAndCommit with channel \"beta\": expected error")
	}
	if _, err := client.Refresh(context.Background(), "beta"); err == nil {
		t.Error("Refresh with channel \"beta\": expected error")
	}
	if _, err := client.Candidates(context.Background(), "beta"); err == nil {
		t.Error("Candidates with channel \"beta\": expected error")
	}
	if _, err := client.Bootstrap(context.Background(), "beta"); err == nil {
		t.Error("Bootstrap with channel \"beta\": expected error")
	}
}

func TestRefreshOverHTTP(t *testing.T) {
	index := readFixture(t, snapshot1Path)
	sig := readFixture(t, snapshot1SigPath)
	mux := http.NewServeMux()
	mux.HandleFunc("/stable/snapshot.json", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(index)
	})
	mux.HandleFunc("/stable/snapshot.json.minisig", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(sig)
	})
	server := httptest.NewServer(mux)
	defer server.Close()

	client, paths := newTestClient(t)
	client.RegistryURL = server.URL
	client.AllowInsecureLoopback = true

	result, err := client.Refresh(context.Background(), "stable")
	if err != nil {
		t.Fatalf("Refresh: %v", err)
	}
	if result.Snapshot != 1 || len(result.ActiveArtifacts) != 4 {
		t.Errorf("refresh result = snapshot %d, %d active", result.Snapshot, len(result.ActiveArtifacts))
	}
	ch := readChannelState(t, client, "stable")
	if ch.LastSnapshot != 1 {
		t.Errorf("persisted last_snapshot = %d, want 1", ch.LastSnapshot)
	}
	if _, err := os.Stat(filepath.Join(paths.IndexesCacheDir(), "stable", "snapshot.json")); err != nil {
		t.Errorf("cached snapshot missing: %v", err)
	}
}

func TestRefreshMissingSignature(t *testing.T) {
	index := readFixture(t, snapshot1Path)
	mux := http.NewServeMux()
	mux.HandleFunc("/stable/snapshot.json", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(index)
	})
	// No .minisig route: the mux answers 404 for the signature.
	server := httptest.NewServer(mux)
	defer server.Close()

	client, _ := newTestClient(t)
	client.RegistryURL = server.URL
	client.AllowInsecureLoopback = true
	if _, err := client.Refresh(context.Background(), "stable"); !errors.Is(err, ErrSignatureMissing) {
		t.Errorf("Refresh missing-sig error = %v, want ErrSignatureMissing", err)
	}
}

func TestRefreshOversizedSignatureRejected(t *testing.T) {
	index := readFixture(t, snapshot1Path)
	mux := http.NewServeMux()
	mux.HandleFunc("/stable/snapshot.json", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(index)
	})
	mux.HandleFunc("/stable/snapshot.json.minisig", func(w http.ResponseWriter, r *http.Request) {
		// Well over the 4 KiB signature bound.
		_, _ = w.Write(make([]byte, MaxSignatureBytes+1))
	})
	server := httptest.NewServer(mux)
	defer server.Close()

	client, _ := newTestClient(t)
	client.RegistryURL = server.URL
	client.AllowInsecureLoopback = true
	if _, err := client.Refresh(context.Background(), "stable"); !errors.Is(err, ErrSizeExceeded) {
		t.Errorf("Refresh oversize-sig error = %v, want ErrSizeExceeded", err)
	}
}

func TestRefreshRedirectValidated(t *testing.T) {
	index := readFixture(t, snapshot1Path)
	var targetHits int
	mux := http.NewServeMux()
	mux.HandleFunc("/stable/snapshot.json", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/redirect-target/snapshot.json", http.StatusFound)
	})
	mux.HandleFunc("/redirect-target/snapshot.json", func(w http.ResponseWriter, r *http.Request) {
		targetHits++
		_, _ = w.Write(index)
	})
	mux.HandleFunc("/stable/snapshot.json.minisig", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(readFixture(t, snapshot1SigPath))
	})
	server := httptest.NewServer(mux)
	defer server.Close()

	client, _ := newTestClient(t)
	client.RegistryURL = server.URL
	client.AllowInsecureLoopback = true
	if _, err := client.Refresh(context.Background(), "stable"); err != nil {
		t.Fatalf("Refresh with in-policy redirect: %v", err)
	}
	if targetHits != 1 {
		t.Errorf("redirect target hits = %d, want 1", targetHits)
	}
}

func TestFetchRejectsNonLoopbackPlaintext(t *testing.T) {
	// Plaintext HTTP to a NON-loopback host is always refused, even with
	// AllowInsecureLoopback enabled.
	client, _ := newTestClient(t)
	client.RegistryURL = "http://registry.example.com"
	client.AllowInsecureLoopback = true
	if _, err := client.Refresh(context.Background(), "stable"); err == nil {
		t.Error("Refresh to non-loopback http: expected error")
	}
	// And without the loopback flag, even loopback plaintext is refused.
	client2, _ := newTestClient(t)
	client2.RegistryURL = "http://127.0.0.1:1"
	if _, err := client2.Refresh(context.Background(), "stable"); err == nil {
		t.Error("Refresh to loopback http without flag: expected error")
	}
	// Unsupported schemes are refused.
	client3, _ := newTestClient(t)
	client3.RegistryURL = "ftp://registry.example.com"
	if _, err := client3.Refresh(context.Background(), "stable"); err == nil {
		t.Error("Refresh with ftp:// URL: expected error")
	}
}

func TestBootstrapFirstTime(t *testing.T) {
	client, _ := newTestClient(t)
	client.BootstrapSnapshots = map[string]SignedSnapshot{
		"stable": {Raw: readFixture(t, snapshot1Path), Sig: readFixture(t, snapshot1SigPath)},
	}
	result, err := client.Bootstrap(context.Background(), "stable")
	if err != nil {
		t.Fatalf("Bootstrap: %v", err)
	}
	if result.Snapshot != 1 || len(result.ActiveArtifacts) != 4 {
		t.Errorf("bootstrap result = snapshot %d, %d active", result.Snapshot, len(result.ActiveArtifacts))
	}
	ch := readChannelState(t, client, "stable")
	if ch.LastSnapshot != 1 {
		t.Errorf("persisted last_snapshot = %d, want 1", ch.LastSnapshot)
	}
	// No embedded snapshot for the channel: clean error.
	if _, err := client.Bootstrap(context.Background(), "experimental"); err == nil {
		t.Error("Bootstrap without embedded snapshot: expected error")
	}
}

func TestBootstrapRefusedWithHistory(t *testing.T) {
	client, _ := newTestClient(t)
	client.BootstrapSnapshots = map[string]SignedSnapshot{
		"stable": {Raw: readFixture(t, snapshot1Path), Sig: readFixture(t, snapshot1SigPath)},
	}
	if _, err := client.VerifyAndCommit(context.Background(), "stable", readFixture(t, snapshot1Path), readFixture(t, snapshot1SigPath)); err != nil {
		t.Fatalf("initial commit: %v", err)
	}
	// A channel with persisted history refuses embedded bootstrap
	// snapshots (first-bootstrap-only, registry-schema.md §10).
	if _, err := client.Bootstrap(context.Background(), "stable"); !errors.Is(err, ErrBootstrapRefused) {
		t.Errorf("Bootstrap with history error = %v, want ErrBootstrapRefused", err)
	}
}

func TestBootstrapDoesNotBypassExpiry(t *testing.T) {
	client, _ := newTestClient(t)
	// The expired fixture is a validly signed, schema-valid snapshot whose
	// expiry is in the past relative to the frozen clock.
	client.BootstrapSnapshots = map[string]SignedSnapshot{
		"stable": {
			Raw: readFixture(t, invalidDir+"/expired-snapshot/snapshot.json"),
			Sig: readFixture(t, invalidDir+"/expired-snapshot/snapshot.json.minisig"),
		},
	}
	if _, err := client.Bootstrap(context.Background(), "stable"); !errors.Is(err, ErrSnapshotExpired) {
		t.Errorf("Bootstrap expired error = %v, want ErrSnapshotExpired", err)
	}
	// The refused channel must still have no history.
	if ch := readChannelState(t, client, "stable"); ch.LastSnapshot != 0 || ch.LastSHA256 != "" {
		t.Errorf("failed bootstrap persisted state: %+v", ch)
	}
}

func TestCandidatesEmptyChannel(t *testing.T) {
	client, _ := newTestClient(t)
	view, err := client.Candidates(context.Background(), "stable")
	if err != nil {
		t.Fatalf("Candidates: %v", err)
	}
	if !view.Stale || view.AuthorizesNewInstalls {
		t.Errorf("empty channel view: stale=%v authorizes=%v, want true/false", view.Stale, view.AuthorizesNewInstalls)
	}
	if len(view.Artifacts) != 0 || len(view.KnownRevokedSHA256) != 0 {
		t.Errorf("empty channel view artifacts/revocations = %d/%d, want 0/0", len(view.Artifacts), len(view.KnownRevokedSHA256))
	}
}

func TestCandidatesAfterCommit(t *testing.T) {
	client, _ := newTestClient(t)
	if _, err := client.VerifyAndCommit(context.Background(), "stable", readFixture(t, snapshot1Path), readFixture(t, snapshot1SigPath)); err != nil {
		t.Fatalf("commit: %v", err)
	}
	view, err := client.Candidates(context.Background(), "stable")
	if err != nil {
		t.Fatalf("Candidates: %v", err)
	}
	if view.Stale || !view.AuthorizesNewInstalls {
		t.Errorf("fresh view: stale=%v authorizes=%v, want false/true", view.Stale, view.AuthorizesNewInstalls)
	}
	if len(view.Artifacts) != 4 {
		t.Errorf("view artifacts = %d, want 4", len(view.Artifacts))
	}
	if view.LastSnapshot != 1 || view.Expires != "2027-01-17T00:00:00Z" {
		t.Errorf("view metadata = %d/%s", view.LastSnapshot, view.Expires)
	}
}

func TestCandidatesExpiredStillReportsOfflineState(t *testing.T) {
	client, _ := newTestClient(t)
	// Persist history whose expiry is in the past relative to the frozen
	// clock: an expired index cannot authorize new installations, but the
	// verified local state stays inspectable.
	seedChannel(t, client, "stable", store.ChannelState{
		LastSnapshot:       7,
		LastSHA256:         "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90",
		KnownRevokedSHA256: []string{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
		PublishedAt:        "2026-01-01T00:00:00Z",
		Expires:            "2026-06-01T00:00:00Z",
		SnapshotVerifiedAt: "2026-01-01T00:00:00Z",
		Artifacts: []store.RegistryArtifact{
			{Name: "kept", Variant: "v1", Mode: store.ModePrebuilt, SHA256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
			{Name: "revoked", Variant: "v1", Mode: store.ModePrebuilt, SHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
		},
	})
	view, err := client.Candidates(context.Background(), "stable")
	if err != nil {
		t.Fatalf("Candidates: %v", err)
	}
	if !view.Stale || view.AuthorizesNewInstalls {
		t.Errorf("expired view: stale=%v authorizes=%v, want true/false", view.Stale, view.AuthorizesNewInstalls)
	}
	if len(view.Artifacts) != 1 || view.Artifacts[0].Name != "kept" {
		t.Errorf("expired view artifacts = %+v, want only the non-revoked entry", view.Artifacts)
	}
	if len(view.KnownRevokedSHA256) != 1 {
		t.Errorf("view revocations = %v, want the persisted list preserved", view.KnownRevokedSHA256)
	}
}

func TestIsDigestRevokedAcrossChannels(t *testing.T) {
	client, _ := newTestClient(t)
	ctx := context.Background()
	digest := "ec2641b1fefab367bd37a2a943dc0bfcbd17bde5ad8df0a98dc54e2e991d282f"
	seedChannel(t, client, "stable", store.ChannelState{
		LastSnapshot:       1,
		LastSHA256:         "f9b49722e337e7d97370a1ad2d146967e5f2599f595727e4cf688d6928bb0583",
		KnownRevokedSHA256: []string{digest},
	})
	seedChannel(t, client, "experimental", store.ChannelState{
		LastSnapshot:       1,
		LastSHA256:         "0000000000000000000000000000000000000000000000000000000000000000",
		KnownRevokedSHA256: []string{"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"},
	})
	revoked, err := client.IsDigestRevoked(ctx, digest)
	if err != nil {
		t.Fatalf("IsDigestRevoked: %v", err)
	}
	if !revoked {
		t.Error("IsDigestRevoked(persisted digest) = false, want true")
	}
	revoked, err = client.IsDigestRevoked(ctx, "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff")
	if err != nil {
		t.Fatalf("IsDigestRevoked: %v", err)
	}
	if revoked {
		t.Error("IsDigestRevoked(unknown digest) = true, want false")
	}
}

func TestCandidatesFilterInputsRevokedByOtherChannel(t *testing.T) {
	client, _ := newTestClient(t)
	seedChannel(t, client, store.ChannelStable, store.ChannelState{
		LastSnapshot: 1, Expires: "2027-01-17T00:00:00Z",
		Artifacts: []store.RegistryArtifact{
			{Name: "kept", Variant: "cpu", Mode: store.ModePrebuilt, SHA256: "good"},
			{Name: "archive", Variant: "cpu", Mode: store.ModePrebuilt, SHA256: "archive"},
			{Name: "binary", Variant: "cpu", Mode: store.ModePrebuilt, ExecutableSHA256: "binary"},
			{Name: "companion", Variant: "cpu", Mode: store.ModePrebuilt, SHA256: "main", Companions: []store.CompanionArchive{{SHA256: "runtime"}}},
		},
	})
	seedChannel(t, client, store.ChannelExperimental, store.ChannelState{
		LastSnapshot: 2, Expires: "2020-01-01T00:00:00Z",
		KnownRevokedSHA256: []string{"archive", "binary", "runtime"},
	})
	view, err := client.Candidates(t.Context(), store.ChannelStable)
	if err != nil {
		t.Fatal(err)
	}
	if !view.AuthorizesNewInstalls || len(view.Artifacts) != 1 || view.Artifacts[0].Name != "kept" {
		t.Fatalf("expected just the unrevoked stable artifact, got %+v", view)
	}
	if len(readChannelState(t, client, store.ChannelStable).KnownRevokedSHA256) != 0 {
		t.Fatal("candidate filtering changed persisted channel history")
	}
	if !view.Revocations.RegistryPackages["main"] || view.Revocations.Digests["main"] {
		t.Fatal("revoking a companion must block the installed package without revoking its main archive")
	}
}

type snapshotTransport func(*http.Request) (*http.Response, error)

func (f snapshotTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestDefaultRegistryPrefersCompleteSnapshot(t *testing.T) {
	for _, scenario := range []string{"complete", "absent", "unsigned", "invalid"} {
		t.Run(scenario, func(t *testing.T) {
			c, _ := newTestClient(t)
			c.RegistryURL = config.DefaultRegistryURL
			native := false
			c.HTTPClient = &http.Client{Transport: snapshotTransport(func(r *http.Request) (*http.Response, error) {
				w := httptest.NewRecorder()
				switch filepath.Base(r.URL.Path) {
				case "snapshot-managed.json":
					if scenario == "absent" {
						w.WriteHeader(http.StatusNotFound)
					} else {
						_, _ = w.Write(readFixture(t, snapshot1Path))
					}
				case "snapshot-managed.json.minisig":
					switch scenario {
					case "unsigned":
						w.WriteHeader(http.StatusNotFound)
					case "invalid":
						_, _ = w.Write([]byte("bad"))
					default:
						_, _ = w.Write(readFixture(t, snapshot1SigPath))
					}
				case "snapshot.json":
					native = true
					_, _ = w.Write(readFixture(t, snapshot1Path))
				case "snapshot.json.minisig":
					_, _ = w.Write(readFixture(t, snapshot1SigPath))
				default:
					t.Fatal(r.URL)
				}
				return w.Result(), nil
			})}
			_, err := c.Refresh(t.Context(), "stable")
			if native != (scenario == "absent") || (err != nil) != (scenario == "invalid" || scenario == "unsigned") {
				t.Fatalf("native=%v err=%v", native, err)
			}
		})
	}
}
