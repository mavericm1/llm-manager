package bench

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/index"
)

// This file is the workstream 3H gate for signed community benchmark
// bundles: the Minisign signature is verified BEFORE any JSON parsing, the
// strict schema/expiry/submission validation rejects every malformed
// claim, and the CommunityStore persists verified bundles atomically
// under <dir>/community.json — a rejected import leaves the existing
// cache byte-identical and expired bundles are omitted from ListValid.

// ---------------------------------------------------------------------------
// Ephemeral in-test signing helpers (zero private keys committed: every
// keypair is generated per test run, mirroring the index package's
// signWithTestKey approach).
// ---------------------------------------------------------------------------

// communityTestKeypair generates an ephemeral Ed25519 keypair for
// in-test bundle signing.
func communityTestKeypair(t *testing.T) (ed25519.PrivateKey, index.PublicKey) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate test keypair: %v", err)
	}
	var keyID [8]byte
	if _, err := rand.Read(keyID[:]); err != nil {
		t.Fatalf("generate test key id: %v", err)
	}
	return priv, index.PublicKey{KeyID: keyID, Key: pub}
}

// signCommunityTestKey builds a detached Minisign signature file (legacy
// "Ed" direct format) for message using an ephemeral in-test keypair.
func signCommunityTestKey(t *testing.T, priv ed25519.PrivateKey, key index.PublicKey, message []byte) []byte {
	t.Helper()
	signed := ed25519.Sign(priv, message)
	block := make([]byte, 0, 74)
	block = append(block, "Ed"...)
	block = append(block, key.KeyID[:]...)
	block = append(block, signed...)
	const trusted = "llmmgr community bundle"
	payload := make([]byte, 0, 64+len(trusted))
	payload = append(payload, signed...)
	payload = append(payload, trusted...)
	global := ed25519.Sign(priv, payload)
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "untrusted comment: test community signature\n")
	buf.WriteString(base64.StdEncoding.EncodeToString(block))
	buf.WriteByte('\n')
	fmt.Fprintf(&buf, "trusted comment: %s\n", trusted)
	buf.WriteString(base64.StdEncoding.EncodeToString(global))
	buf.WriteByte('\n')
	return buf.Bytes()
}

var communityTestNow = time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)

// testCommunityBundle builds a valid schema-v1 community bundle.
func testCommunityBundle() CommunityBundle {
	return CommunityBundle{
		Schema:          SchemaVersion,
		PublishedAt:     "2026-01-01T00:00:00Z",
		Expires:         "2027-01-01T00:00:00Z",
		ProtocolVersion: ProtocolVersion,
		Submissions: []CommunitySubmission{{
			ModelSetDigest:      strings.Repeat("a", 64),
			EngineDigest:        strings.Repeat("b", 64),
			ExecutableSHA256:    strings.Repeat("c", 64),
			ProfileFingerprint:  strings.Repeat("d", 64),
			HardwareFingerprint: strings.Repeat("e", 64),
			Method:              MethodServerAPI,
			SampleCount:         3,
			Metrics: Metrics{
				GenTokensPerSec:     42.5,
				PrefillTokensPerSec: 100.0,
				TTFTMs:              12.0,
				EndToEndMs:          900.0,
			},
			VerifiedAt:  "2026-01-02T00:00:00Z",
			SourceLabel: "community@example.invalid/report-1",
		}},
	}
}

// marshalCommunityBundle encodes a bundle as canonical test JSON.
func marshalCommunityBundle(t *testing.T, b CommunityBundle) []byte {
	t.Helper()
	data, err := json.Marshal(b)
	if err != nil {
		t.Fatalf("marshal bundle: %v", err)
	}
	return data
}

// signCommunityBundleFor signs raw bundle bytes with a fresh ephemeral
// keypair and returns the signature file plus the public key.
func signCommunityBundleFor(t *testing.T, raw []byte) ([]byte, index.PublicKey) {
	t.Helper()
	priv, key := communityTestKeypair(t)
	return signCommunityTestKey(t, priv, key, raw), key
}

// ---------------------------------------------------------------------------
// VerifyCommunityBundle.
// ---------------------------------------------------------------------------

func TestVerifyCommunityBundleValid(t *testing.T) {
	b := testCommunityBundle()
	raw := marshalCommunityBundle(t, b)
	rawSig, key := signCommunityBundleFor(t, raw)

	got, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, rawSig, communityTestNow)
	if err != nil {
		t.Fatalf("VerifyCommunityBundle: %v", err)
	}
	if got.Schema != SchemaVersion || got.ProtocolVersion != ProtocolVersion {
		t.Errorf("bundle schema/protocol = %d/%d, want %d/%d", got.Schema, got.ProtocolVersion, SchemaVersion, ProtocolVersion)
	}
	if len(got.Submissions) != 1 {
		t.Fatalf("submissions = %d, want 1", len(got.Submissions))
	}
	if got.Submissions[0].SourceLabel != "community@example.invalid/report-1" {
		t.Errorf("source label = %q", got.Submissions[0].SourceLabel)
	}
	if got.Submissions[0].Metrics.GenTokensPerSec != 42.5 {
		t.Errorf("gen tok/s = %v, want 42.5", got.Submissions[0].Metrics.GenTokensPerSec)
	}

	// The expiry boundary is strict: now == expires is already expired.
	if _, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, rawSig, mustParseTime(t, "2027-01-01T00:00:00Z")); !errors.Is(err, ErrCommunityBundleExpired) {
		t.Errorf("now == expires error = %v, want ErrCommunityBundleExpired", err)
	}
}

func TestVerifyCommunityBundleEmptySubmissions(t *testing.T) {
	b := testCommunityBundle()
	b.Submissions = nil
	raw := marshalCommunityBundle(t, b)
	rawSig, key := signCommunityBundleFor(t, raw)
	if _, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, rawSig, communityTestNow); err != nil {
		t.Errorf("empty-submission bundle: %v, want acceptance (no claims to validate)", err)
	}
}

func TestVerifyCommunityBundleTampered(t *testing.T) {
	b := testCommunityBundle()
	raw := marshalCommunityBundle(t, b)
	rawSig, key := signCommunityBundleFor(t, raw)

	// Flip one byte inside the JSON body: the signature no longer covers
	// the exact bytes, so verification must fail BEFORE parsing.
	tampered := make([]byte, len(raw))
	copy(tampered, raw)
	for i := range tampered {
		if tampered[i] == '"' {
			tampered[i] = 'X'
			break
		}
	}
	if _, err := VerifyCommunityBundle([]index.PublicKey{key}, tampered, rawSig, communityTestNow); !errors.Is(err, index.ErrSignatureInvalid) {
		t.Errorf("tampered bundle error = %v, want index.ErrSignatureInvalid", err)
	}

	// A signature from a DIFFERENT trusted key is also rejected.
	_, otherKey := signCommunityBundleFor(t, []byte("unrelated"))
	if _, err := VerifyCommunityBundle([]index.PublicKey{otherKey}, raw, rawSig, communityTestNow); !errors.Is(err, index.ErrSignatureInvalid) {
		t.Errorf("wrong-key error = %v, want index.ErrSignatureInvalid", err)
	}
}

func TestVerifyCommunityBundleNoKeys(t *testing.T) {
	b := testCommunityBundle()
	raw := marshalCommunityBundle(t, b)
	rawSig, _ := signCommunityBundleFor(t, raw)
	if _, err := VerifyCommunityBundle(nil, raw, rawSig, communityTestNow); !errors.Is(err, index.ErrSignatureInvalid) {
		t.Errorf("no-keys error = %v, want index.ErrSignatureInvalid", err)
	}
}

func TestVerifyCommunityBundleExpired(t *testing.T) {
	b := testCommunityBundle()
	b.Expires = "2026-01-01T00:00:00Z" // also == PublishedAt: not strictly after
	raw := marshalCommunityBundle(t, b)
	rawSig, key := signCommunityBundleFor(t, raw)
	if _, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, rawSig, communityTestNow); !errors.Is(err, ErrCommunityBundleInvalid) {
		t.Errorf("expires == published_at error = %v, want ErrCommunityBundleInvalid", err)
	}

	b = testCommunityBundle()
	b.Expires = "2026-05-01T00:00:00Z" // strictly before now
	raw = marshalCommunityBundle(t, b)
	rawSig, key = signCommunityBundleFor(t, raw)
	if _, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, rawSig, communityTestNow); !errors.Is(err, ErrCommunityBundleExpired) {
		t.Errorf("expired bundle error = %v, want ErrCommunityBundleExpired", err)
	}
}

func TestVerifyCommunityBundleSchemaRejections(t *testing.T) {
	cases := map[string]func(*map[string]any){
		"unknown top-level field": func(m *map[string]any) { (*m)["extra"] = true },
		"unknown submission field": func(m *map[string]any) {
			subs := (*m)["submissions"].([]any)
			sub := subs[0].(map[string]any)
			sub["extra"] = true
		},
		"schema != 1":       func(m *map[string]any) { (*m)["schema"] = 2 },
		"protocol != 1":     func(m *map[string]any) { (*m)["protocol_version"] = 2 },
		"non-UTC timestamp": func(m *map[string]any) { (*m)["published_at"] = "2026-01-01T00:00:00+02:00" },
		"bad timestamp":     func(m *map[string]any) { (*m)["expires"] = "not-a-timestamp" },
		"trailing tokens":   nil, // handled separately
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			var raw []byte
			if mutate == nil {
				b := testCommunityBundle()
				raw = append(marshalCommunityBundle(t, b), []byte(" {}")...)
			} else {
				var m map[string]any
				if err := json.Unmarshal(marshalCommunityBundle(t, testCommunityBundle()), &m); err != nil {
					t.Fatalf("unmarshal: %v", err)
				}
				mutate(&m)
				var err error
				raw, err = json.Marshal(m)
				if err != nil {
					t.Fatalf("marshal: %v", err)
				}
			}
			rawSig, key := signCommunityBundleFor(t, raw)
			if _, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, rawSig, communityTestNow); !errors.Is(err, ErrCommunityBundleInvalid) {
				t.Errorf("error = %v, want ErrCommunityBundleInvalid", err)
			}
		})
	}
}

func TestVerifyCommunityBundleSubmissionRejections(t *testing.T) {
	cases := map[string]func(*CommunitySubmission){
		"short model digest":      func(s *CommunitySubmission) { s.ModelSetDigest = "abcd" },
		"uppercase engine hex":    func(s *CommunitySubmission) { s.EngineDigest = strings.Repeat("B", 64) },
		"empty exe digest":        func(s *CommunitySubmission) { s.ExecutableSHA256 = "" },
		"empty profile fp":        func(s *CommunitySubmission) { s.ProfileFingerprint = "" },
		"empty hardware fp":       func(s *CommunitySubmission) { s.HardwareFingerprint = "" },
		"zero sample count":       func(s *CommunitySubmission) { s.SampleCount = 0 },
		"negative sample count":   func(s *CommunitySubmission) { s.SampleCount = -1 },
		"zero gen throughput":     func(s *CommunitySubmission) { s.Metrics.GenTokensPerSec = 0 },
		"negative gen throughput": func(s *CommunitySubmission) { s.Metrics.GenTokensPerSec = -5 },
		"negative ttft":           func(s *CommunitySubmission) { s.Metrics.TTFTMs = -1 },
		"negative e2e":            func(s *CommunitySubmission) { s.Metrics.EndToEndMs = -1 },
		"negative prefill":        func(s *CommunitySubmission) { s.Metrics.PrefillTokensPerSec = -0.5 },
		"negative cold load":      func(s *CommunitySubmission) { s.Metrics.ColdLoadMs = -2 },
		"invalid method":          func(s *CommunitySubmission) { s.Method = "speedrun" },
		"empty source label":      func(s *CommunitySubmission) { s.SourceLabel = "   " },
		"bad verified_at":         func(s *CommunitySubmission) { s.VerifiedAt = "yesterday" },
		"negative gen tokens":     func(s *CommunitySubmission) { s.Metrics.GenTokensActual = -3 },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			b := testCommunityBundle()
			mutate(&b.Submissions[0])
			raw := marshalCommunityBundle(t, b)
			rawSig, key := signCommunityBundleFor(t, raw)
			if _, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, rawSig, communityTestNow); !errors.Is(err, ErrCommunityBundleInvalid) {
				t.Errorf("error = %v, want ErrCommunityBundleInvalid", err)
			}
		})
	}
}

func TestVerifyCommunityBundleSizeBounds(t *testing.T) {
	b := testCommunityBundle()
	raw := marshalCommunityBundle(t, b)
	rawSig, key := signCommunityBundleFor(t, raw)

	bigBundle := bytes.Repeat([]byte("x"), index.MaxSnapshotBytes+1)
	if _, err := VerifyCommunityBundle([]index.PublicKey{key}, bigBundle, rawSig, communityTestNow); !errors.Is(err, index.ErrSizeExceeded) {
		t.Errorf("oversize bundle error = %v, want index.ErrSizeExceeded", err)
	}
	bigSig := append(append([]byte{}, rawSig...), bytes.Repeat([]byte("x"), index.MaxSignatureBytes+1)...)
	if _, err := VerifyCommunityBundle([]index.PublicKey{key}, raw, bigSig, communityTestNow); !errors.Is(err, index.ErrSizeExceeded) {
		t.Errorf("oversize signature error = %v, want index.ErrSizeExceeded", err)
	}
}

// ---------------------------------------------------------------------------
// CommunityStore.
// ---------------------------------------------------------------------------

func TestCommunityStoreImportAndList(t *testing.T) {
	dir := t.TempDir()
	st := NewCommunityStoreAt(dir)
	ctx := context.Background()

	b := testCommunityBundle()
	raw := marshalCommunityBundle(t, b)
	priv, key := communityTestKeypair(t)
	rawSig := signCommunityTestKey(t, priv, key, raw)

	imported, err := st.ImportVerified(ctx, []index.PublicKey{key}, raw, rawSig, communityTestNow)
	if err != nil {
		t.Fatalf("ImportVerified: %v", err)
	}
	if len(imported.Submissions) != 1 {
		t.Fatalf("imported submissions = %d, want 1", len(imported.Submissions))
	}

	// The document exists with "schema": 1 and the per-file lock file.
	data, err := os.ReadFile(st.Path())
	if err != nil {
		t.Fatalf("read community.json: %v", err)
	}
	if !bytes.Contains(data, []byte(`"schema": 1`)) {
		t.Errorf("community.json lacks \"schema\": 1:\n%s", data)
	}
	if _, err := os.Stat(filepath.Join(dir, "community.lock")); err != nil {
		t.Errorf("community.lock missing: %v", err)
	}

	subs, err := st.ListValid(ctx, communityTestNow)
	if err != nil {
		t.Fatalf("ListValid: %v", err)
	}
	if len(subs) != 1 || subs[0].SourceLabel != "community@example.invalid/report-1" {
		t.Errorf("ListValid = %+v, want the 1 imported submission", subs)
	}
}

func TestCommunityStoreListValidEmptyWhenAbsent(t *testing.T) {
	st := NewCommunityStoreAt(t.TempDir())
	subs, err := st.ListValid(context.Background(), communityTestNow)
	if err != nil {
		t.Fatalf("ListValid on absent cache: %v", err)
	}
	if len(subs) != 0 {
		t.Errorf("ListValid = %+v, want an empty slice", subs)
	}
}

func TestCommunityStoreOmitsExpiredBundles(t *testing.T) {
	dir := t.TempDir()
	st := NewCommunityStoreAt(dir)
	ctx := context.Background()

	b := testCommunityBundle()
	b.Expires = "2026-07-01T00:00:00Z"
	raw := marshalCommunityBundle(t, b)
	priv, key := communityTestKeypair(t)
	rawSig := signCommunityTestKey(t, priv, key, raw)
	if _, err := st.ImportVerified(ctx, []index.PublicKey{key}, raw, rawSig, communityTestNow); err != nil {
		t.Fatalf("ImportVerified: %v", err)
	}

	subs, err := st.ListValid(ctx, time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatalf("ListValid before expiry: %v", err)
	}
	if len(subs) != 1 {
		t.Errorf("ListValid before expiry = %d submissions, want 1", len(subs))
	}
	subs, err = st.ListValid(ctx, time.Date(2026, 7, 1, 0, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatalf("ListValid at expiry: %v", err)
	}
	if len(subs) != 0 {
		t.Errorf("ListValid at/after expiry = %+v, want the expired bundle omitted cleanly", subs)
	}
}

func TestCommunityStoreFailedImportLeavesCacheUntouched(t *testing.T) {
	dir := t.TempDir()
	st := NewCommunityStoreAt(dir)
	ctx := context.Background()

	// A rejected first import must not create the cache at all.
	b := testCommunityBundle()
	raw := marshalCommunityBundle(t, b)
	priv, key := communityTestKeypair(t)
	rawSig := signCommunityTestKey(t, priv, key, raw)
	tampered := make([]byte, len(raw))
	copy(tampered, raw)
	tampered[10] ^= 0x01
	if _, err := st.ImportVerified(ctx, []index.PublicKey{key}, tampered, rawSig, communityTestNow); !errors.Is(err, index.ErrSignatureInvalid) {
		t.Fatalf("tampered import error = %v, want index.ErrSignatureInvalid", err)
	}
	if _, err := os.Stat(st.Path()); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("failed first import created %s: %v", st.Path(), err)
	}

	// A valid import, then a rejected re-import: the cache stays
	// byte-identical and still lists the original submission.
	if _, err := st.ImportVerified(ctx, []index.PublicKey{key}, raw, rawSig, communityTestNow); err != nil {
		t.Fatalf("ImportVerified: %v", err)
	}
	before, err := os.ReadFile(st.Path())
	if err != nil {
		t.Fatalf("read community.json: %v", err)
	}
	expired := testCommunityBundle()
	expired.PublishedAt = "2019-01-01T00:00:00Z"
	expired.Expires = "2020-01-01T00:00:00Z"
	expiredRaw := marshalCommunityBundle(t, expired)
	expiredSig, expiredKey := signCommunityBundleFor(t, expiredRaw)
	if _, err := st.ImportVerified(ctx, []index.PublicKey{expiredKey}, expiredRaw, expiredSig, communityTestNow); !errors.Is(err, ErrCommunityBundleExpired) {
		t.Fatalf("expired import error = %v, want ErrCommunityBundleExpired", err)
	}
	after, err := os.ReadFile(st.Path())
	if err != nil {
		t.Fatalf("read community.json: %v", err)
	}
	if !bytes.Equal(before, after) {
		t.Error("a rejected import modified the cached community document")
	}
	subs, err := st.ListValid(ctx, communityTestNow)
	if err != nil {
		t.Fatalf("ListValid: %v", err)
	}
	if len(subs) != 1 {
		t.Errorf("ListValid = %d submissions, want the untouched original 1", len(subs))
	}
}

func TestCommunityStoreReimportIsIdempotent(t *testing.T) {
	st := NewCommunityStoreAt(t.TempDir())
	ctx := context.Background()

	b := testCommunityBundle()
	raw := marshalCommunityBundle(t, b)
	priv, key := communityTestKeypair(t)
	rawSig := signCommunityTestKey(t, priv, key, raw)
	for range 2 {
		if _, err := st.ImportVerified(ctx, []index.PublicKey{key}, raw, rawSig, communityTestNow); err != nil {
			t.Fatalf("ImportVerified: %v", err)
		}
	}
	subs, err := st.ListValid(ctx, communityTestNow)
	if err != nil {
		t.Fatalf("ListValid: %v", err)
	}
	if len(subs) != 1 {
		t.Errorf("ListValid after double import = %d submissions, want 1 (deduplicated)", len(subs))
	}
}

func TestCommunityStoreUnknownSchemaFailsLoudly(t *testing.T) {
	dir := t.TempDir()
	st := NewCommunityStoreAt(dir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(st.Path(), []byte(`{"schema": 2, "bundles": []}`), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	if _, err := st.ListValid(context.Background(), communityTestNow); err == nil {
		t.Error("ListValid must fail loudly on an unknown schema version")
	}
}

// mustParseTime parses an RFC 3339 timestamp for test boundaries.
func mustParseTime(t *testing.T, s string) time.Time {
	t.Helper()
	ts, err := time.Parse(time.RFC3339, s)
	if err != nil {
		t.Fatalf("parse %q: %v", s, err)
	}
	return ts
}
