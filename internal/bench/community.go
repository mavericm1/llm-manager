package bench

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/engines/index"
	"github.com/llm-manager/llm-manager/internal/store"
)

// Signed community benchmark bundles (workstream 3H, ARCHITECTURE.md §8
// "Later measurement loop": "Phase 3 can add trusted community
// measurements" and §11 Phase 3 task 3H: "Validate comparable benchmark
// submissions → trusted secondary ranking input").
//
// A community bundle is a detached-Minisign-signed JSON document carrying
// benchmark submissions from a trusted community source. Import verifies
// the signature BEFORE any parsing (the same trust sequence as the
// registry index: size bounds → signature → strict JSON → schema →
// expiry → per-submission validation), then persists the verified
// submissions under the XDG cache directory
// (<CacheHome>/benchmarks/community.json — never a sixth JSON file under
// ~/.local/state/llm-manager/, which stays strictly limited to the five
// frozen state files; ARCHITECTURE.md §3).
//
// The resolver consumes verified submissions as SECONDARY ranking
// evidence only: local measurements always outrank comparable trusted
// community results (ARCHITECTURE.md §11 Phase 3 exit criterion), and
// community evidence never bypasses compatibility, feasibility, pins or
// revocations (ARCHITECTURE.md §8 step 3).
//
// The package stays stdlib-only plus the frozen internal contracts
// (config, store, engines/index): zero new dependencies.

// Community bundle error sentinels. Signature and size failures carry the
// frozen index sentinels (index.ErrSignatureInvalid, index.ErrSizeExceeded)
// so callers can react to the specific rejection class.
var (
	// ErrCommunityBundleInvalid marks a community bundle that violates
	// the bundle schema v1 (strict JSON, unknown fields, types, digest
	// shapes, metric bounds, expiry ordering, per-submission rules).
	ErrCommunityBundleInvalid = errors.New("bench: community bundle invalid")
	// ErrCommunityBundleExpired marks a bundle whose Expires is not
	// strictly after now: an expired bundle is no longer trusted
	// evidence and is never imported or listed.
	ErrCommunityBundleExpired = errors.New("bench: community bundle expired")
)

// CommunityBundle is one signed community benchmark bundle ("schema": 1).
// Every submission is a comparable measurement claim keyed by the same
// identity fields as a local BenchmarkKey (model set digest, engine
// digest, executable digest, profile fingerprint, hardware fingerprint)
// so the resolver can match it against eligible candidates.
type CommunityBundle struct {
	// Schema is the bundle document schema version (1).
	Schema int `json:"schema"`
	// PublishedAt is the RFC 3339 UTC publication timestamp.
	PublishedAt string `json:"published_at"`
	// Expires is the RFC 3339 UTC expiry timestamp, strictly after
	// PublishedAt. A bundle at or past its expiry is never trusted.
	Expires string `json:"expires"`
	// ProtocolVersion is the benchmark protocol version (1); a bundle
	// with any other protocol version is rejected (comparability is
	// only defined within one protocol version).
	ProtocolVersion int `json:"protocol_version"`
	// Submissions are the community benchmark claims.
	Submissions []CommunitySubmission `json:"submissions"`
}

// CommunitySubmission is one validated community benchmark claim. All
// identity fields are 64-hex digests/fingerprints; metrics use the same
// Metrics shape as local records so evidence is directly comparable.
type CommunitySubmission struct {
	// ModelSetDigest is the measured model file set digest (64-hex).
	ModelSetDigest string `json:"model_set_digest"`
	// EngineDigest is the measured engine package/install digest (64-hex).
	EngineDigest string `json:"engine_digest"`
	// ExecutableSHA256 is the measured engine executable digest (64-hex).
	ExecutableSHA256 string `json:"executable_sha256"`
	// ProfileFingerprint is the 2A runtime profile fingerprint (64-hex).
	ProfileFingerprint string `json:"profile_fingerprint"`
	// HardwareFingerprint is the measuring host's 2C hardware
	// fingerprint (64-hex).
	HardwareFingerprint string `json:"hardware_fingerprint"`
	// Method is "server-api" or "llama-bench".
	Method string `json:"method"`
	// SampleCount is the number of measured samples behind the metrics
	// (>= 1).
	SampleCount int `json:"sample_count"`
	// Metrics are the claimed median measurements.
	Metrics Metrics `json:"metrics"`
	// VerifiedAt is the RFC 3339 UTC timestamp of the submission's own
	// verification by the publishing community.
	VerifiedAt string `json:"verified_at"`
	// SourceLabel is the non-empty provenance label of the community
	// source (e.g. a repository or report identifier).
	SourceLabel string `json:"source_label"`
}

// ValidateCommunitySubmission checks one submission's shape invariants:
// 64-hex lowercase digests/fingerprints, SampleCount >= 1, a valid
// method, a non-empty source label, an RFC 3339 UTC VerifiedAt and
// finite, physically plausible metrics (finite positive generation
// throughput; non-negative latencies, prefill throughput, cold load and
// observed token counts).
func (s CommunitySubmission) Validate() error {
	fields := []struct{ name, value string }{
		{"model_set_digest", s.ModelSetDigest},
		{"engine_digest", s.EngineDigest},
		{"executable_sha256", s.ExecutableSHA256},
		{"profile_fingerprint", s.ProfileFingerprint},
		{"hardware_fingerprint", s.HardwareFingerprint},
	}
	for _, f := range fields {
		if !isHex64(f.value) {
			return fmt.Errorf("%w: submission %s is not a 64-hex lowercase digest/fingerprint (got %q)", ErrCommunityBundleInvalid, f.name, f.value)
		}
	}
	if s.SampleCount < 1 {
		return fmt.Errorf("%w: submission sample_count %d must be >= 1", ErrCommunityBundleInvalid, s.SampleCount)
	}
	if s.Method != MethodServerAPI && s.Method != MethodLlamaBench {
		return fmt.Errorf("%w: submission method %q must be %q or %q", ErrCommunityBundleInvalid, s.Method, MethodServerAPI, MethodLlamaBench)
	}
	if strings.TrimSpace(s.SourceLabel) == "" {
		return fmt.Errorf("%w: submission source_label must be non-empty", ErrCommunityBundleInvalid)
	}
	if _, err := parseCommunityTimestamp(s.VerifiedAt); err != nil {
		return fmt.Errorf("%w: submission verified_at: %w", ErrCommunityBundleInvalid, err)
	}
	m := s.Metrics
	if !isFiniteFloat(m.GenTokensPerSec) || m.GenTokensPerSec <= 0 {
		return fmt.Errorf("%w: submission gen_tokens_per_sec %v must be finite and > 0", ErrCommunityBundleInvalid, m.GenTokensPerSec)
	}
	for _, f := range []struct {
		name  string
		value float64
	}{
		{"prefill_tokens_per_sec", m.PrefillTokensPerSec},
		{"ttft_ms", m.TTFTMs},
		{"end_to_end_ms", m.EndToEndMs},
		{"cold_load_ms", m.ColdLoadMs},
	} {
		if !isFiniteFloat(f.value) || f.value < 0 {
			return fmt.Errorf("%w: submission %s %v must be finite and >= 0", ErrCommunityBundleInvalid, f.name, f.value)
		}
	}
	if m.PromptTokensActual < 0 || m.GenTokensActual < 0 {
		return fmt.Errorf("%w: submission observed token counts must be >= 0 (got %d/%d)", ErrCommunityBundleInvalid, m.PromptTokensActual, m.GenTokensActual)
	}
	return nil
}

// VerifyCommunityBundle verifies one detached-Minisign-signed community
// benchmark bundle and returns the parsed document. The trust sequence
// mirrors the frozen registry-index sequence (ARCHITECTURE.md §6):
//
//  1. size bounds (<= 4 MiB bundle, <= 4 KiB signature) — index.ErrSizeExceeded;
//  2. detached Minisign Ed25519 signature over the EXACT raw bundle bytes
//     via index.VerifyMinisign, BEFORE any JSON parsing —
//     index.ErrSignatureInvalid;
//  3. strict JSON decode (unknown fields rejected, no trailing tokens);
//  4. literal schema == 1 and protocol_version == 1;
//  5. RFC 3339 UTC PublishedAt/Expires with Expires strictly after
//     PublishedAt, and now strictly before Expires —
//     ErrCommunityBundleExpired otherwise;
//  6. every submission passes CommunitySubmission.Validate.
//
// now is the caller-supplied current time (no hidden clock reads).
func VerifyCommunityBundle(keys []index.PublicKey, rawBundle, rawSig []byte, now time.Time) (CommunityBundle, error) {
	var bundle CommunityBundle
	if len(rawBundle) > index.MaxSnapshotBytes {
		return bundle, fmt.Errorf("%w: community bundle is %d bytes, exceeds the %d-byte bound", index.ErrSizeExceeded, len(rawBundle), index.MaxSnapshotBytes)
	}
	if len(rawSig) > index.MaxSignatureBytes {
		return bundle, fmt.Errorf("%w: signature file is %d bytes, exceeds the %d-byte bound", index.ErrSizeExceeded, len(rawSig), index.MaxSignatureBytes)
	}
	// The signature is verified over the exact raw bytes BEFORE any
	// parsing: unverified bytes never reach the JSON decoder.
	if _, err := index.VerifyMinisign(keys, rawBundle, rawSig); err != nil {
		return bundle, fmt.Errorf("bench: community bundle signature: %w", err)
	}

	dec := json.NewDecoder(bytes.NewReader(rawBundle))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&bundle); err != nil {
		return CommunityBundle{}, fmt.Errorf("%w: decode: %v", ErrCommunityBundleInvalid, err)
	}
	if dec.More() {
		return CommunityBundle{}, fmt.Errorf("%w: trailing tokens after the bundle document", ErrCommunityBundleInvalid)
	}
	if bundle.Schema != SchemaVersion {
		return CommunityBundle{}, fmt.Errorf("%w: schema %d is unsupported (expected %d)", ErrCommunityBundleInvalid, bundle.Schema, SchemaVersion)
	}
	if bundle.ProtocolVersion != ProtocolVersion {
		return CommunityBundle{}, fmt.Errorf("%w: protocol_version %d is unsupported (expected %d)", ErrCommunityBundleInvalid, bundle.ProtocolVersion, ProtocolVersion)
	}
	publishedAt, err := parseCommunityTimestamp(bundle.PublishedAt)
	if err != nil {
		return CommunityBundle{}, fmt.Errorf("%w: published_at: %w", ErrCommunityBundleInvalid, err)
	}
	expires, err := parseCommunityTimestamp(bundle.Expires)
	if err != nil {
		return CommunityBundle{}, fmt.Errorf("%w: expires: %w", ErrCommunityBundleInvalid, err)
	}
	if !expires.After(publishedAt) {
		return CommunityBundle{}, fmt.Errorf("%w: expires %s must be strictly after published_at %s", ErrCommunityBundleInvalid, bundle.Expires, bundle.PublishedAt)
	}
	if !now.Before(expires) {
		return CommunityBundle{}, fmt.Errorf("%w: bundle expired at %s (now %s)", ErrCommunityBundleExpired, bundle.Expires, now.UTC().Format(time.RFC3339))
	}
	for i := range bundle.Submissions {
		if err := bundle.Submissions[i].Validate(); err != nil {
			return CommunityBundle{}, fmt.Errorf("submission %d: %w", i, err)
		}
	}
	return bundle, nil
}

// parseCommunityTimestamp parses an RFC 3339 timestamp that MUST carry the
// UTC designator (a "+02:00"-style offset is rejected: bundles are
// published and compared in UTC only).
func parseCommunityTimestamp(s string) (time.Time, error) {
	t, err := time.Parse(time.RFC3339, strings.TrimSpace(s))
	if err != nil {
		return time.Time{}, fmt.Errorf("timestamp %q is not RFC 3339", s)
	}
	if t.Location() != time.UTC {
		return time.Time{}, fmt.Errorf("timestamp %q must be UTC", s)
	}
	return t, nil
}

// isHex64 reports whether s is exactly 64 lowercase hex characters.
func isHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') {
			continue
		}
		return false
	}
	return true
}

// isFiniteFloat reports whether v is a finite number (no NaN/Inf).
func isFiniteFloat(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// ---------------------------------------------------------------------------
// The community cache store.
// ---------------------------------------------------------------------------

// communityDocumentBundle is one persisted imported bundle: the bundle
// metadata (needed to re-enforce expiry on every read) plus its
// verified submissions.
type communityDocumentBundle struct {
	// PublishedAt is the bundle RFC 3339 UTC publication timestamp.
	PublishedAt string `json:"published_at"`
	// Expires is the bundle RFC 3339 UTC expiry timestamp.
	Expires string `json:"expires"`
	// ProtocolVersion is the bundle protocol version (1).
	ProtocolVersion int `json:"protocol_version"`
	// Submissions are the verified submissions of this bundle.
	Submissions []CommunitySubmission `json:"submissions"`
}

// communityDocument is the persisted community evidence document
// (<CacheHome>/benchmarks/community.json, "schema": 1).
type communityDocument struct {
	// Schema is the document schema version (1).
	Schema int `json:"schema"`
	// Bundles are the imported bundles in import order.
	Bundles []communityDocumentBundle `json:"bundles"`
}

// CommunityStore persists verified community benchmark submissions under
// the XDG cache directory: <CacheHome>/benchmarks/community.json, guarded
// by <CacheHome>/benchmarks/community.lock. Like the local record store
// it holds regenerable disposable data (a rejected or deleted import is
// recoverable by re-importing the signed bundle) and NEVER touches the
// five frozen state files under ~/.local/state/llm-manager/
// (ARCHITECTURE.md §3).
//
// Writes are read-modify-write under an exclusive flock: a sibling temp
// file, fsync, atomic rename and directory fsync (store.WriteJSONAtomic).
// Readers take the shared lock. Unknown schema versions fail loudly.
type CommunityStore struct {
	dir string
}

// NewCommunityStore builds the community store for the app's XDG layout:
// <CacheHome>/benchmarks.
func NewCommunityStore(paths config.Paths) *CommunityStore {
	return &CommunityStore{dir: filepath.Join(paths.CacheHome(), "benchmarks")}
}

// NewCommunityStoreAt builds a community store rooted at an explicit
// directory (tests and future --root overrides).
func NewCommunityStoreAt(dir string) *CommunityStore {
	return &CommunityStore{dir: filepath.Clean(dir)}
}

// Dir is the community store directory.
func (s *CommunityStore) Dir() string { return s.dir }

// Path is <dir>/community.json.
func (s *CommunityStore) Path() string { return filepath.Join(s.dir, "community.json") }

// lockPath is <dir>/community.lock.
func (s *CommunityStore) lockPath() string { return filepath.Join(s.dir, "community.lock") }

// ImportVerified verifies one signed community bundle (VerifyCommunityBundle)
// and atomically persists its submissions into community.json. Verification
// happens BEFORE the store is touched: a rejected bundle (bad signature,
// bad schema, expiry, invalid submission) leaves the existing cache
// byte-identical. Re-importing an identical submission is a no-op
// (deduplicated on the exact submission content), so imports are
// idempotent.
func (s *CommunityStore) ImportVerified(ctx context.Context, keys []index.PublicKey, rawBundle, rawSig []byte, now time.Time) (CommunityBundle, error) {
	bundle, err := VerifyCommunityBundle(keys, rawBundle, rawSig, now)
	if err != nil {
		return CommunityBundle{}, err
	}
	if err := os.MkdirAll(s.dir, 0o755); err != nil {
		return CommunityBundle{}, fmt.Errorf("bench: create community dir %s: %w", s.dir, err)
	}
	f, err := acquireLockFile(ctx, s.lockPath(), true)
	if err != nil {
		return CommunityBundle{}, err
	}
	defer releaseLockFile(f)

	doc, err := s.readDoc()
	if err != nil {
		return CommunityBundle{}, err
	}
	fresh := make([]CommunitySubmission, 0, len(bundle.Submissions))
	for _, sub := range bundle.Submissions {
		if communityHasSubmission(doc, sub) {
			continue
		}
		fresh = append(fresh, sub)
	}
	if len(fresh) > 0 {
		doc.Bundles = append(doc.Bundles, communityDocumentBundle{
			PublishedAt:     bundle.PublishedAt,
			Expires:         bundle.Expires,
			ProtocolVersion: bundle.ProtocolVersion,
			Submissions:     fresh,
		})
		if err := store.WriteJSONAtomic(s.Path(), doc); err != nil {
			return CommunityBundle{}, fmt.Errorf("bench: write %s: %w", s.Path(), err)
		}
	}
	return bundle, nil
}

// ListValid returns the submissions of every cached bundle that is still
// valid at now (now strictly before the bundle's Expires). A cache that
// was never written, or whose bundles all expired, yields an empty slice
// — never an error (expired evidence is silently omitted; callers must
// not fail resolution over stale community data).
func (s *CommunityStore) ListValid(ctx context.Context, now time.Time) ([]CommunitySubmission, error) {
	if _, err := os.Stat(s.Path()); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []CommunitySubmission{}, nil
		}
		return nil, fmt.Errorf("bench: stat %s: %w", s.Path(), err)
	}
	f, err := acquireLockFile(ctx, s.lockPath(), false)
	if err != nil {
		return nil, err
	}
	defer releaseLockFile(f)

	doc, err := s.readDoc()
	if err != nil {
		return nil, err
	}
	out := make([]CommunitySubmission, 0)
	for _, b := range doc.Bundles {
		expires, perr := parseCommunityTimestamp(b.Expires)
		if perr != nil {
			continue // an unparseable expiry never authorizes evidence
		}
		if !now.Before(expires) {
			continue
		}
		out = append(out, b.Submissions...)
	}
	return out, nil
}

// readDoc reads and schema-validates community.json. A missing file
// yields the empty schema-versioned document; an unknown schema version
// fails loudly rather than guessing (ARCHITECTURE.md §3). Callers hold
// the lock.
func (s *CommunityStore) readDoc() (communityDocument, error) {
	data, err := os.ReadFile(s.Path())
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return communityDocument{Schema: SchemaVersion}, nil
		}
		return communityDocument{}, fmt.Errorf("bench: read %s: %w", s.Path(), err)
	}
	var doc communityDocument
	if err := json.Unmarshal(data, &doc); err != nil {
		return communityDocument{}, fmt.Errorf("bench: parse %s: %w", s.Path(), err)
	}
	if doc.Schema != SchemaVersion {
		return communityDocument{}, fmt.Errorf("bench: unknown community document schema %d in %s (expected %d)", doc.Schema, s.Path(), SchemaVersion)
	}
	return doc, nil
}

// communityHasSubmission reports whether the document already carries an
// identical submission (canonical JSON equality), so re-imports are
// idempotent.
func communityHasSubmission(doc communityDocument, sub CommunitySubmission) bool {
	want, err := json.Marshal(sub)
	if err != nil {
		return false
	}
	for _, b := range doc.Bundles {
		for _, existing := range b.Submissions {
			got, gerr := json.Marshal(existing)
			if gerr != nil {
				continue
			}
			if bytes.Equal(want, got) {
				return true
			}
		}
	}
	return false
}
