package index

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/mavericm1/llm-manager/internal/store"
)

// The frozen trust-sequence error family (registry-schema.md §8). Every
// failure of VerifySnapshot carries exactly one of these sentinels so
// callers (1H installer, 1J selection, CLI) can react to the specific
// rejection class.
var (
	// ErrSizeExceeded marks a snapshot or signature over its hard bound
	// (4 MiB / 4 KiB), enforced before any unbounded read or parse.
	ErrSizeExceeded = errors.New("index: size exceeded")
	// ErrSignatureMissing marks a snapshot with no detached signature.
	ErrSignatureMissing = errors.New("index: signature missing")
	// ErrSignatureInvalid marks a snapshot whose Minisign signature does
	// not verify against any trusted public key (or is malformed).
	ErrSignatureInvalid = errors.New("index: signature invalid")
	// ErrSchemaInvalid marks a snapshot that violates the frozen registry
	// schema v1 (strict JSON, unknown fields, types, cross-field rules).
	ErrSchemaInvalid = errors.New("index: schema invalid")
	// ErrChannelMismatch marks a valid snapshot whose channel differs from
	// the expected channel.
	ErrChannelMismatch = errors.New("index: channel mismatch")
	// ErrSnapshotExpired marks a snapshot whose expiry is not after now;
	// an expired index cannot authorize new installations.
	ErrSnapshotExpired = errors.New("index: snapshot expired")
	// ErrRollback marks a snapshot below the persisted channel high-water
	// mark.
	ErrRollback = errors.New("index: rollback rejected")
	// ErrEquivocation marks a snapshot with the persisted snapshot number
	// but different raw bytes.
	ErrEquivocation = errors.New("index: equivocation rejected")
	// ErrBootstrapRefused marks an embedded bootstrap snapshot applied to
	// a channel that already has persisted history (first-bootstrap-only).
	ErrBootstrapRefused = errors.New("index: bootstrap refused")
)

// Verification patterns, frozen-identical to registry-schema.md §3–§5 and
// registry/schema/v1/validate-registry.py.
var (
	reSHA256      = regexp.MustCompile(`^[0-9a-f]{64}$`)
	reCommit      = regexp.MustCompile(`^[0-9a-f]{40}$`)
	reRFC3339UTC  = regexp.MustCompile(`^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$`)
	rePositiveInt = regexp.MustCompile(`^[1-9][0-9]*$`)
	reName        = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
	reVariant     = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*$`)
	reCPUFeature  = regexp.MustCompile(`^[a-z0-9]+(_[a-z0-9]+)*$`)
	reFormat      = regexp.MustCompile(`^[a-z0-9][a-z0-9._+-]*$`)
	reFeatureSlug = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]*$`)
	reModelArch   = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*$`)
	reGlibc       = regexp.MustCompile(`^[0-9]+\.[0-9]+$`)
	reSMTarget    = regexp.MustCompile(`^[0-9]+[a-z]?$`)
	reExecutable  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._+-]*$`)
)

// rfc3339UTCLayout is the strict snapshot timestamp layout: exactly
// YYYY-MM-DDTHH:MM:SSZ, no offsets, no fractional seconds.
const rfc3339UTCLayout = "2006-01-02T15:04:05Z"

// VerifyOptions controls one VerifySnapshot run.
type VerifyOptions struct {
	// Channel pins the expected channel ("stable" or "experimental").
	// Empty accepts either channel (the snapshot's own channel must still
	// be a valid channel value).
	Channel string
	// Prior is the persisted channel history from engineList.json (the
	// registry-schema.md §9 frozen fields last_snapshot / last_sha256 /
	// known_revoked_sha256). Nil or LastSnapshot == 0 means first contact:
	// no monotonicity, equivocation or known-revocation checks apply.
	Prior *store.ChannelState
	// Now is the current time for the expiry check.
	Now time.Time
}

// VerifiedResult is the outcome of a successful snapshot verification —
// the Go equivalent of the validator's canonical summary
// (registry-schema.md §11).
type VerifiedResult struct {
	Channel       string
	Snapshot      int
	PublishedAt   string // RFC 3339 UTC, exactly as published
	Expires       string // RFC 3339 UTC, exactly as published
	SHA256        string // SHA-256 of the exact raw snapshot bytes
	ArtifactCount int
	// ActiveArtifacts are the snapshot artifacts that survived revocation
	// filtering: what engineList.json persists and Candidates exposes.
	ActiveArtifacts []store.RegistryArtifact
	// RevokedArtifacts are the filtered-out artifacts, reported for clean
	// inspection — a revoked entry never fails the snapshot itself.
	RevokedArtifacts []store.RegistryArtifact
	// MergedRevokedSHA256 is the sorted, deduplicated union of the
	// persisted known revocations and the snapshot's revoked_sha256.
	MergedRevokedSHA256 []string
}

// snapshotEnvelope is the strict top-level decode target. schema and
// snapshot stay json.RawMessage so "must be the literal integer 1" and
// "must be an integer >= 1" can be enforced exactly (booleans, floats such
// as 1.0, strings and unknown versions are all rejected). Artifacts stay
// raw so each object can additionally be presence-probed for its
// conditional keys (explicit nulls vs absent keys).
type snapshotEnvelope struct {
	Schema        json.RawMessage   `json:"schema"`
	Channel       string            `json:"channel"`
	Snapshot      json.RawMessage   `json:"snapshot"`
	PublishedAt   string            `json:"published_at"`
	Expires       string            `json:"expires"`
	RevokedSHA256 []string          `json:"revoked_sha256"`
	Artifacts     []json.RawMessage `json:"artifacts"`
}

// artifactConditionalKeys presence-probes the conditional/nullable keys of
// one raw artifact object — including explicit nulls, which a typed struct
// decode cannot distinguish from absent keys. Presence rules
// (registry-schema.md §4.2–§4.4): glibc_min iff linkage == "driver-
// dependent" or "prebuilt-upstream"; cuda iff backend == "cuda"; vulkan iff
// backend == "vulkan"; sycl iff backend == "sycl"; rocm iff backend ==
// "rocm"; companions optional, prebuilt-only;
// supported_architectures optional/nullable.
type artifactConditionalKeys struct {
	SupportedArchitectures json.RawMessage `json:"supported_architectures"`
	GlibcMin               json.RawMessage `json:"glibc_min"`
	CUDA                   json.RawMessage `json:"cuda"`
	Vulkan                 json.RawMessage `json:"vulkan"`
	SYCL                   json.RawMessage `json:"sycl"`
	ROCM                   json.RawMessage `json:"rocm"`
	Companions             json.RawMessage `json:"companions"`
}

// provenanceConditionalKeys presence-probes provenance.flake_lock_sha256
// (required iff mode == "build", forbidden for "prebuilt"),
// provenance.sbom_sha256 (required for "build"; optional — omitted or
// explicit null — for "prebuilt", owner-approved Option 1 amendment) and
// provenance.attestation_url (optional https URL).
type provenanceConditionalKeys struct {
	FlakeLockSHA256 json.RawMessage `json:"flake_lock_sha256"`
	SBOMSHA256      json.RawMessage `json:"sbom_sha256"`
	AttestationURL  json.RawMessage `json:"attestation_url"`
}

// envelopeData carries the validated top-level snapshot fields.
type envelopeData struct {
	Channel     string
	Snapshot    int
	PublishedAt time.Time
	Expires     time.Time
}

// VerifySnapshot runs the exact 8-step trust & verification sequence of
// registry-schema.md §8 against the exact raw snapshot bytes:
//
//  1. size bounds (<= 4 MiB index, <= 4 KiB signature) before any parse
//  2. detached Minisign signature over the exact raw bytes, BEFORE parsing
//     JSON or inspecting any URL/digest (overlapping key rotation)
//  3. strict JSON parse: duplicate object keys, non-UTF-8, non-finite
//     numbers, unknown fields at every level and wrong types rejected; the
//     envelope must carry schema == 1 (literal integer), a valid channel,
//     snapshot >= 1, RFC 3339 UTC published_at/expires with expires
//     strictly after published_at, and revoked_sha256/artifacts arrays
//  4. expected channel match, when pinned
//  5. full artifact & cross-field validation (frozen 0B contract)
//  6. expiry: now < expires authorizes new installations
//  7. monotonicity & anti-equivocation against the persisted channel
//     history (rollback rejected; same number + different bytes rejected;
//     same number + identical bytes is an idempotent accept)
//  8. revocation union & filtering: persisted known revocations unioned
//     with the snapshot's revoked_sha256; any artifact whose sha256 OR
//     executable_sha256 is revoked is filtered out (never a snapshot
//     failure)
func VerifySnapshot(keys []PublicKey, rawIndex, rawSig []byte, opts VerifyOptions) (VerifiedResult, error) {
	// Step 1: size bounds, enforced before any unbounded read or parse.
	if len(rawIndex) > MaxSnapshotBytes {
		return VerifiedResult{}, fmt.Errorf("%w: snapshot is %d bytes, exceeds the %d-byte bound", ErrSizeExceeded, len(rawIndex), MaxSnapshotBytes)
	}
	if len(rawSig) == 0 {
		return VerifiedResult{}, fmt.Errorf("%w: no detached signature provided for the snapshot", ErrSignatureMissing)
	}
	if len(rawSig) > MaxSignatureBytes {
		return VerifiedResult{}, fmt.Errorf("%w: signature is %d bytes, exceeds the %d-byte bound", ErrSizeExceeded, len(rawSig), MaxSignatureBytes)
	}

	// Step 2: verify the detached Minisign signature over the exact raw
	// bytes BEFORE parsing the JSON or inspecting any URL/digest.
	if _, err := VerifyMinisign(keys, rawIndex, rawSig); err != nil {
		return VerifiedResult{}, err
	}

	// Step 3: strict JSON parse + envelope validation.
	env, err := parseSnapshotEnvelope(rawIndex)
	if err != nil {
		return VerifiedResult{}, err
	}
	data, err := validateEnvelope(env)
	if err != nil {
		return VerifiedResult{}, err
	}

	// Step 4: expected channel match, when specified.
	if opts.Channel != "" && data.Channel != opts.Channel {
		return VerifiedResult{}, fmt.Errorf("%w: snapshot channel %q does not match the expected channel %q", ErrChannelMismatch, data.Channel, opts.Channel)
	}

	// Step 5: full artifact & cross-field validation.
	artifacts, err := validateArtifacts(env.Artifacts)
	if err != nil {
		return VerifiedResult{}, err
	}

	// Step 6: expiry — now < expires for authorizing new installations.
	if !opts.Now.Before(data.Expires) {
		return VerifiedResult{}, fmt.Errorf("%w: snapshot expires at %s, which is not after now %s; an expired index cannot authorize new installations",
			ErrSnapshotExpired, env.Expires, opts.Now.UTC().Format(rfc3339UTCLayout))
	}

	rawSHA := sha256.Sum256(rawIndex)
	snapshotSHA := hex.EncodeToString(rawSHA[:])

	// Step 7: monotonicity & anti-equivocation against persisted history.
	var knownRevoked []string
	if opts.Prior != nil && opts.Prior.LastSnapshot > 0 {
		if data.Snapshot < opts.Prior.LastSnapshot {
			return VerifiedResult{}, fmt.Errorf("%w: snapshot %d is below the persisted last_snapshot %d for channel %q; rollback is rejected",
				ErrRollback, data.Snapshot, opts.Prior.LastSnapshot, data.Channel)
		}
		if data.Snapshot == opts.Prior.LastSnapshot && snapshotSHA != opts.Prior.LastSHA256 {
			return VerifiedResult{}, fmt.Errorf("%w: snapshot %d matches the persisted last_snapshot for channel %q but the raw bytes differ (snapshot sha256 %s != last_sha256 %s); equivocation is rejected",
				ErrEquivocation, data.Snapshot, data.Channel, snapshotSHA, opts.Prior.LastSHA256)
		}
		// Snapshot == LastSnapshot with identical bytes: idempotent accept.
		knownRevoked = opts.Prior.KnownRevokedSHA256
	}

	// Step 8: revocation union & filtering.
	merged := mergeDigests(knownRevoked, env.RevokedSHA256)
	revokedSet := make(map[string]bool, len(merged))
	for _, d := range merged {
		revokedSet[d] = true
	}
	result := VerifiedResult{
		Channel:             data.Channel,
		Snapshot:            data.Snapshot,
		PublishedAt:         env.PublishedAt,
		Expires:             env.Expires,
		SHA256:              snapshotSHA,
		ArtifactCount:       len(artifacts),
		ActiveArtifacts:     make([]store.RegistryArtifact, 0, len(artifacts)),
		RevokedArtifacts:    []store.RegistryArtifact{},
		MergedRevokedSHA256: merged,
	}
	for _, a := range artifacts {
		if a.Revoked(revokedSet) {
			result.RevokedArtifacts = append(result.RevokedArtifacts, a)
			continue
		}
		result.ActiveArtifacts = append(result.ActiveArtifacts, a)
	}
	return result, nil
}

// parseSnapshotEnvelope strictly decodes the raw snapshot bytes: UTF-8
// validation, duplicate-object-key rejection, syntax errors, unknown
// fields at every level, trailing data and a non-object top level are all
// rejected with ErrSchemaInvalid.
func parseSnapshotEnvelope(raw []byte) (snapshotEnvelope, error) {
	var env snapshotEnvelope
	if !utf8.Valid(raw) {
		return env, fmt.Errorf("%w: snapshot is not valid UTF-8", ErrSchemaInvalid)
	}
	if err := rejectDuplicateObjectKeys(raw); err != nil {
		return env, fmt.Errorf("%w: %v", ErrSchemaInvalid, err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&env); err != nil {
		return env, fmt.Errorf("%w: invalid snapshot JSON: %v", ErrSchemaInvalid, err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return env, fmt.Errorf("%w: trailing data after the snapshot JSON document", ErrSchemaInvalid)
	}
	return env, nil
}

// validateEnvelope enforces the top-level schema rules
// (registry-schema.md §3).
func validateEnvelope(env snapshotEnvelope) (envelopeData, error) {
	var data envelopeData
	// schema: exactly the literal integer 1 (no booleans, floats such as
	// 1.0, strings or unknown versions).
	schemaText := strings.TrimSpace(string(env.Schema))
	if schemaText != "1" {
		return data, fmt.Errorf("%w: snapshot 'schema' must be the integer 1, got %s", ErrSchemaInvalid, schemaText)
	}
	// channel: "stable" | "experimental".
	switch env.Channel {
	case store.ChannelStable, store.ChannelExperimental:
		data.Channel = env.Channel
	default:
		return data, fmt.Errorf("%w: snapshot 'channel' must be %q or %q, got %q", ErrSchemaInvalid, store.ChannelStable, store.ChannelExperimental, env.Channel)
	}
	// snapshot: integer literal >= 1. (Numbers beyond int64 are rejected:
	// the persisted high-water mark is an int, and failing loudly on an
	// absurd value is correct.)
	snapshotText := strings.TrimSpace(string(env.Snapshot))
	if !rePositiveInt.MatchString(snapshotText) {
		return data, fmt.Errorf("%w: snapshot 'snapshot' must be an integer >= 1, got %s", ErrSchemaInvalid, snapshotText)
	}
	snapshotNum, convErr := strconv.Atoi(snapshotText)
	if convErr != nil {
		return data, fmt.Errorf("%w: snapshot 'snapshot' is out of range: %s", ErrSchemaInvalid, snapshotText)
	}
	data.Snapshot = snapshotNum
	// published_at / expires: strict RFC 3339 UTC, expires strictly after
	// published_at.
	var err error
	data.PublishedAt, err = parseRFC3339UTC(env.PublishedAt, "published_at")
	if err != nil {
		return data, err
	}
	data.Expires, err = parseRFC3339UTC(env.Expires, "expires")
	if err != nil {
		return data, err
	}
	if !data.Expires.After(data.PublishedAt) {
		return data, fmt.Errorf("%w: snapshot 'expires' (%s) must be strictly after 'published_at' (%s)", ErrSchemaInvalid, env.Expires, env.PublishedAt)
	}
	// revoked_sha256: REQUIRED (may be empty), unique 64-hex digests.
	if env.RevokedSHA256 == nil {
		return data, fmt.Errorf("%w: snapshot is missing required key 'revoked_sha256'", ErrSchemaInvalid)
	}
	seen := make(map[string]bool, len(env.RevokedSHA256))
	for i, d := range env.RevokedSHA256 {
		if !reSHA256.MatchString(d) {
			return data, fmt.Errorf("%w: snapshot 'revoked_sha256[%d]' must be a 64-character lowercase hex SHA-256 digest, got %q", ErrSchemaInvalid, i, d)
		}
		if seen[d] {
			return data, fmt.Errorf("%w: snapshot 'revoked_sha256' contains duplicate entry %q", ErrSchemaInvalid, d)
		}
		seen[d] = true
	}
	// artifacts: REQUIRED (may be empty — a revocation-only refresh).
	if env.Artifacts == nil {
		return data, fmt.Errorf("%w: snapshot is missing required key 'artifacts'", ErrSchemaInvalid)
	}
	return data, nil
}

// validateArtifacts decodes and validates every raw artifact object,
// enforcing the full field-level and cross-artifact rules of
// registry-schema.md §4–§6. It returns the typed artifacts in document
// order.
func validateArtifacts(rawArtifacts []json.RawMessage) ([]store.RegistryArtifact, error) {
	artifacts := make([]store.RegistryArtifact, 0, len(rawArtifacts))
	identities := make(map[artifactIdentity]bool, len(rawArtifacts))
	shaSeen := make(map[string]bool, len(rawArtifacts))
	for i, raw := range rawArtifacts {
		a, err := decodeArtifact(raw, i)
		if err != nil {
			return nil, err
		}
		id := artifactIdentity{name: a.Name, variant: a.Variant, commit: a.Commit, recipeRevision: a.RecipeRevision}
		if identities[id] {
			return nil, fmt.Errorf("%w: artifacts[%d]: duplicate artifact identity (name, variant, commit, recipe_revision) = (%s, %s, %s, %d)", ErrSchemaInvalid, i, a.Name, a.Variant, a.Commit, a.RecipeRevision)
		}
		identities[id] = true
		if shaSeen[a.SHA256] {
			return nil, fmt.Errorf("%w: artifacts[%d]: duplicate artifact 'sha256' %q within one snapshot", ErrSchemaInvalid, i, a.SHA256)
		}
		shaSeen[a.SHA256] = true
		artifacts = append(artifacts, a)
	}
	return artifacts, nil
}

type artifactIdentity struct {
	name           string
	variant        string
	commit         string
	recipeRevision int
}

// decodeArtifact strictly decodes one raw artifact object into the frozen
// store.RegistryArtifact shape and validates it (presence-probing its
// conditional keys first).
func decodeArtifact(raw json.RawMessage, index int) (store.RegistryArtifact, error) {
	var a store.RegistryArtifact
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&a); err != nil {
		return a, fmt.Errorf("%w: artifacts[%d]: invalid artifact object: %v", ErrSchemaInvalid, index, err)
	}
	if err := validateArtifact(&a, raw, index); err != nil {
		return a, err
	}
	return a, nil
}

// validateArtifact enforces every field-level and conditional rule for one
// artifact, with exact parity to validate-registry.py (validate_artifact /
// validate_cuda / validate_vulkan / validate_provenance).
func validateArtifact(a *store.RegistryArtifact, raw json.RawMessage, index int) error {
	where := fmt.Sprintf("artifacts[%d]", index)

	// Identity (§4.1).
	if !reName.MatchString(a.Name) {
		return fmt.Errorf("%w: %s: 'name' must match ^[A-Za-z0-9][A-Za-z0-9._-]*$, got %q", ErrSchemaInvalid, where, a.Name)
	}
	if !reVariant.MatchString(a.Variant) {
		return fmt.Errorf("%w: %s: 'variant' must match ^[a-z0-9][a-z0-9._-]*$, got %q", ErrSchemaInvalid, where, a.Variant)
	}
	if a.UpstreamVersion == "" || strings.ContainsFunc(a.UpstreamVersion, isASCIISpace) {
		return fmt.Errorf("%w: %s: 'upstream_version' must be a non-empty string without whitespace, got %q", ErrSchemaInvalid, where, a.UpstreamVersion)
	}
	if !reCommit.MatchString(a.Commit) {
		return fmt.Errorf("%w: %s: 'commit' must be a full 40-character lowercase hex git commit SHA, got %q", ErrSchemaInvalid, where, a.Commit)
	}
	if a.RecipeRevision < 1 {
		return fmt.Errorf("%w: %s: 'recipe_revision' must be an integer >= 1, got %d", ErrSchemaInvalid, where, a.RecipeRevision)
	}
	if a.Mode != store.ModeBuild && a.Mode != store.ModePrebuilt {
		return fmt.Errorf("%w: %s: 'mode' must be %q or %q, got %q", ErrSchemaInvalid, where, store.ModeBuild, store.ModePrebuilt, a.Mode)
	}
	if !reName.MatchString(a.Adapter) {
		return fmt.Errorf("%w: %s: 'adapter' must match ^[A-Za-z0-9][A-Za-z0-9._-]*$, got %q", ErrSchemaInvalid, where, a.Adapter)
	}
	if a.AdapterVersion < 1 {
		return fmt.Errorf("%w: %s: 'adapter_version' must be an integer >= 1, got %d", ErrSchemaInvalid, where, a.AdapterVersion)
	}
	if strings.Contains(a.Executable, "/") || !reExecutable.MatchString(a.Executable) {
		return fmt.Errorf("%w: %s: 'executable' must be a plain file name inside the package, got %q", ErrSchemaInvalid, where, a.Executable)
	}

	// Compatibility (§4.2, frozen-identical vocabulary).
	if a.OS != "linux" && a.OS != "darwin" {
		return fmt.Errorf("%w: %s: 'os' must be %q or %q in schema v1, got %q", ErrSchemaInvalid, where, "linux", "darwin", a.OS)
	}
	if a.Arch != "x86_64" && a.Arch != "aarch64" {
		return fmt.Errorf("%w: %s: 'arch' must be %q or %q, got %q", ErrSchemaInvalid, where, "x86_64", "aarch64", a.Arch)
	}
	switch a.Backend {
	case "cpu", "cuda", "vulkan", "sycl", "rocm", "metal":
	default:
		return fmt.Errorf("%w: %s: 'backend' must be \"cpu\", \"cuda\", \"vulkan\", \"sycl\", \"rocm\" or \"metal\", got %q", ErrSchemaInvalid, where, a.Backend)
	}
	if (a.Backend == "sycl" || a.Backend == "rocm") && (a.OS != "linux" || a.Arch != "x86_64" || (a.Linkage != store.LinkageManagedPython && a.Linkage != store.LinkagePrebuiltUpstream && (a.Backend != "rocm" || a.Linkage != store.LinkageDriverDependent))) {
		return fmt.Errorf("%w: %s: native %s requires Linux x86_64 and supported GPU linkage", ErrSchemaInvalid, where, a.Backend)
	}
	if a.Backend == "metal" && a.OS != "darwin" {
		return fmt.Errorf("%w: %s: backend 'metal' requires os 'darwin', got %q", ErrSchemaInvalid, where, a.OS)
	}
	if err := a.ValidateManagedPython(); err != nil {
		return fmt.Errorf("%w: %s: %w", ErrSchemaInvalid, where, err)
	}
	switch a.Linkage {
	case "fully-static", "driver-dependent", store.LinkageManagedPython:
	case "prebuilt-upstream":
		// Owner-approved Option 1 amendment (ARCHITECTURE.md §5): the
		// "prebuilt-upstream" class classifies a verified official upstream
		// Linux release binary and is only valid with mode == "prebuilt".
		if a.Mode != store.ModePrebuilt {
			return fmt.Errorf("%w: %s: linkage 'prebuilt-upstream' is only valid with mode = \"prebuilt\" (it classifies a verified official upstream release binary; mode = \"build\" artifacts must be 'fully-static' or 'driver-dependent')", ErrSchemaInvalid, where)
		}
	case "external":
		return fmt.Errorf("%w: %s: linkage 'external' is not an official package linkage; published artifacts must declare 'fully-static', 'driver-dependent', 'managed-python' or 'prebuilt-upstream' (ARCHITECTURE.md §5)", ErrSchemaInvalid, where)
	default:
		return fmt.Errorf("%w: %s: 'linkage' must be \"fully-static\", \"driver-dependent\", \"managed-python\" or \"prebuilt-upstream\", got %q", ErrSchemaInvalid, where, a.Linkage)
	}
	if err := validateStringList(a.CPUFeatures, "cpu_features", where, reCPUFeature, false, true); err != nil {
		return err
	}
	if err := validateStringList(a.Formats, "formats", where, reFormat, true, false); err != nil {
		return err
	}
	if err := validateStringList(a.Features, "features", where, reFeatureSlug, false, true); err != nil {
		return err
	}

	// Conditional/nullable keys — presence-probed for exact parity with
	// the frozen validator (explicit nulls and empty strings must never be
	// conflated with absent keys).
	var cond artifactConditionalKeys
	if err := json.Unmarshal(raw, &cond); err != nil {
		return fmt.Errorf("%w: %s: invalid artifact object: %v", ErrSchemaInvalid, where, err)
	}
	// supported_architectures: optional/nullable. Omitted or explicit
	// null = compatibility UNKNOWN; [] = tested, none verified. Entries
	// (when present) are unique lowercase model architecture slugs.
	if cond.SupportedArchitectures != nil && !isJSONNull(cond.SupportedArchitectures) {
		var archs []string
		if err := json.Unmarshal(cond.SupportedArchitectures, &archs); err != nil {
			return fmt.Errorf("%w: %s: 'supported_architectures' must be an array of strings or null", ErrSchemaInvalid, where)
		}
		archSeen := make(map[string]bool, len(archs))
		for i, arch := range archs {
			if !reModelArch.MatchString(arch) {
				return fmt.Errorf("%w: %s: 'supported_architectures[%d]' has an invalid format: %q", ErrSchemaInvalid, where, i, arch)
			}
			if archSeen[arch] {
				return fmt.Errorf("%w: %s: 'supported_architectures' contains duplicate entry %q", ErrSchemaInvalid, where, arch)
			}
			archSeen[arch] = true
		}
	}
	// glibc_min: REQUIRED on Linux iff linkage == "driver-dependent" or
	// "prebuilt-upstream" (both run against the host glibc runtime); MUST
	// BE ABSENT on Darwin or for "fully-static".
	requiresGlibc := a.OS == "linux" && (a.Linkage == "driver-dependent" || a.Linkage == "prebuilt-upstream" || a.Linkage == store.LinkageManagedPython)
	if cond.GlibcMin != nil {
		if a.OS == "darwin" {
			return fmt.Errorf("%w: %s: 'glibc_min' must be omitted for os \"darwin\" (glibc is Linux-only)", ErrSchemaInvalid, where)
		}
		if a.Linkage != "driver-dependent" && a.Linkage != "prebuilt-upstream" && a.Linkage != store.LinkageManagedPython {
			return fmt.Errorf("%w: %s: 'glibc_min' must be omitted for linkage %q (required only for Linux managed-python, driver-dependent and prebuilt-upstream)", ErrSchemaInvalid, where, a.Linkage)
		}
		var glibc string
		if err := json.Unmarshal(cond.GlibcMin, &glibc); err != nil || !reGlibc.MatchString(glibc) {
			return fmt.Errorf("%w: %s: 'glibc_min' must look like \"<major>.<minor>\" (e.g. \"2.28\"), got %s", ErrSchemaInvalid, where, strings.TrimSpace(string(cond.GlibcMin)))
		}
	} else if requiresGlibc {
		return fmt.Errorf("%w: %s: linkage %q on linux requires 'glibc_min' (the minimum host glibc symbol version requirement)", ErrSchemaInvalid, where, a.Linkage)
	}
	// cuda: REQUIRED iff backend == "cuda"; MUST BE ABSENT otherwise.
	if cond.CUDA != nil {
		if a.Backend != "cuda" {
			return fmt.Errorf("%w: %s: 'cuda' must be omitted unless backend == \"cuda\" (backend is %q)", ErrSchemaInvalid, where, a.Backend)
		}
		if isJSONNull(cond.CUDA) {
			return fmt.Errorf("%w: %s: 'cuda' must be an object", ErrSchemaInvalid, where)
		}
		if err := validateCUDA(a.CUDA); err != nil {
			return fmt.Errorf("%w: %s: cuda: %v", ErrSchemaInvalid, where, err)
		}
	} else if a.Backend == "cuda" {
		return fmt.Errorf("%w: %s: backend 'cuda' requires a 'cuda' object { toolkit_version, min_driver_version, sm_targets, ptx_targets }", ErrSchemaInvalid, where)
	}
	// vulkan: REQUIRED iff backend == "vulkan"; MUST BE ABSENT otherwise.
	if cond.Vulkan != nil {
		if a.Backend != "vulkan" {
			return fmt.Errorf("%w: %s: 'vulkan' must be omitted unless backend == \"vulkan\" (backend is %q)", ErrSchemaInvalid, where, a.Backend)
		}
		if isJSONNull(cond.Vulkan) {
			return fmt.Errorf("%w: %s: 'vulkan' must be an object", ErrSchemaInvalid, where)
		}
		if err := validateVulkan(a.Vulkan); err != nil {
			return fmt.Errorf("%w: %s: vulkan: %v", ErrSchemaInvalid, where, err)
		}
	} else if a.Backend == "vulkan" {
		return fmt.Errorf("%w: %s: backend 'vulkan' requires a 'vulkan' object { min_api_version, loader_discovery }", ErrSchemaInvalid, where)
	}
	// sycl: REQUIRED iff backend == "sycl"; MUST BE ABSENT otherwise.
	if cond.SYCL != nil {
		if a.Backend != "sycl" {
			return fmt.Errorf("%w: %s: 'sycl' must be omitted unless backend == \"sycl\" (backend is %q)", ErrSchemaInvalid, where, a.Backend)
		}
		if isJSONNull(cond.SYCL) {
			return fmt.Errorf("%w: %s: 'sycl' must be an object", ErrSchemaInvalid, where)
		}
		if err := validateSYCL(a.SYCL); err != nil {
			return fmt.Errorf("%w: %s: sycl: %v", ErrSchemaInvalid, where, err)
		}
	} else if a.Backend == "sycl" {
		return fmt.Errorf("%w: %s: backend 'sycl' requires a 'sycl' object { runtime_version, loader_discovery }", ErrSchemaInvalid, where)
	}
	// rocm: REQUIRED iff backend == "rocm"; MUST BE ABSENT otherwise.
	if cond.ROCM != nil {
		if a.Backend != "rocm" {
			return fmt.Errorf("%w: %s: 'rocm' must be omitted unless backend == \"rocm\" (backend is %q)", ErrSchemaInvalid, where, a.Backend)
		}
		if isJSONNull(cond.ROCM) {
			return fmt.Errorf("%w: %s: 'rocm' must be an object", ErrSchemaInvalid, where)
		}
		if err := validateROCm(a.ROCM); err != nil {
			return fmt.Errorf("%w: %s: rocm: %v", ErrSchemaInvalid, where, err)
		}
	} else if a.Backend == "rocm" {
		return fmt.Errorf("%w: %s: backend 'rocm' requires a 'rocm' object { runtime_version }", ErrSchemaInvalid, where)
	}

	// Transport & verification (§4.4).
	switch a.ArchiveFormat {
	case "tar", "tar.zst", "tar.gz", "tar.xz", "zip", "raw", "python-lock":
	default:
		return fmt.Errorf("%w: %s: 'archive_format' must be one of \"tar\", \"tar.zst\", \"tar.gz\", \"tar.xz\", \"zip\", \"raw\", \"python-lock\", got %q", ErrSchemaInvalid, where, a.ArchiveFormat)
	}
	if err := validateRelativePath(a.ExecutablePath, where); err != nil {
		return err
	}
	if a.ArchiveFormat == "raw" && a.ExecutablePath != a.Executable {
		return fmt.Errorf("%w: %s: with archive_format 'raw', 'executable_path' must equal 'executable' %q, got %q", ErrSchemaInvalid, where, a.Executable, a.ExecutablePath)
	}
	if !reSHA256.MatchString(a.SHA256) {
		return fmt.Errorf("%w: %s: 'sha256' must be a 64-character lowercase hex SHA-256 digest, got %q", ErrSchemaInvalid, where, a.SHA256)
	}
	if a.Size < 1 {
		return fmt.Errorf("%w: %s: 'size' must be an integer >= 1, got %d", ErrSchemaInvalid, where, a.Size)
	}
	if !reSHA256.MatchString(a.ExecutableSHA256) {
		return fmt.Errorf("%w: %s: 'executable_sha256' must be a 64-character lowercase hex SHA-256 digest, got %q", ErrSchemaInvalid, where, a.ExecutableSHA256)
	}
	// urls: non-empty array of unique https:// URLs without whitespace.
	if len(a.URLs) == 0 {
		return fmt.Errorf("%w: %s: 'urls' must be a non-empty array", ErrSchemaInvalid, where)
	}
	urlSeen := make(map[string]bool, len(a.URLs))
	for i, u := range a.URLs {
		if !strings.HasPrefix(u, "https://") || len(u) <= len("https://") || strings.ContainsFunc(u, unicodeSpace) {
			return fmt.Errorf("%w: %s: 'urls[%d]' must be an https:// URL without whitespace: %q", ErrSchemaInvalid, where, i, u)
		}
		if urlSeen[u] {
			return fmt.Errorf("%w: %s: 'urls' contains duplicate entry %q", ErrSchemaInvalid, where, u)
		}
		urlSeen[u] = true
	}
	// companions: OPTIONAL, only valid when mode == "prebuilt" (owner-
	// approved Option 1 amendment, ARCHITECTURE.md §4): split upstream
	// runtime archives (e.g. llama.cpp's cudart-*.tar.gz bundles) extracted
	// into the SAME immutable install directory as the main asset. Unknown
	// keys inside an entry are rejected by the strict artifact decode.
	if cond.Companions != nil {
		if a.Mode != store.ModePrebuilt {
			return fmt.Errorf("%w: %s: 'companions' is only valid when mode == \"prebuilt\" (split upstream runtime archives; mode \"build\" artifacts are packaged by this project)", ErrSchemaInvalid, where)
		}
		if isJSONNull(cond.Companions) {
			return fmt.Errorf("%w: %s: 'companions' must be an array of objects", ErrSchemaInvalid, where)
		}
		if err := validateCompanions(a.Companions, where); err != nil {
			return err
		}
	}
	// provenance (§5).
	if err := validateProvenance(raw, a, where); err != nil {
		return err
	}
	return nil
}

// validateCompanions enforces the per-entry rules of the optional artifact
// 'companions' array (registry-schema.md §4.4, exact parity to
// validate_companions in validate-registry.py): unique non-empty https URL
// lists, 64-hex sha256, size >= 1 and a real archive format (a companion
// is never "raw").
func validateCompanions(companions []store.CompanionArchive, where string) error {
	for i, comp := range companions {
		cWhere := fmt.Sprintf("%s: companions[%d]", where, i)
		if len(comp.URLs) == 0 {
			return fmt.Errorf("%w: %s: 'urls' must be a non-empty array", ErrSchemaInvalid, cWhere)
		}
		urlSeen := make(map[string]bool, len(comp.URLs))
		for j, u := range comp.URLs {
			if !strings.HasPrefix(u, "https://") || len(u) <= len("https://") || strings.ContainsFunc(u, unicodeSpace) {
				return fmt.Errorf("%w: %s: 'urls[%d]' must be an https:// URL without whitespace: %q", ErrSchemaInvalid, cWhere, j, u)
			}
			if urlSeen[u] {
				return fmt.Errorf("%w: %s: 'urls' contains duplicate entry %q", ErrSchemaInvalid, cWhere, u)
			}
			urlSeen[u] = true
		}
		if !reSHA256.MatchString(comp.SHA256) {
			return fmt.Errorf("%w: %s: 'sha256' must be a 64-character lowercase hex SHA-256 digest, got %q", ErrSchemaInvalid, cWhere, comp.SHA256)
		}
		if comp.Size < 1 {
			return fmt.Errorf("%w: %s: 'size' must be an integer >= 1, got %d", ErrSchemaInvalid, cWhere, comp.Size)
		}
		switch comp.ArchiveFormat {
		case "tar", "tar.gz", "tar.zst", "tar.xz", "zip":
		default:
			return fmt.Errorf("%w: %s: 'archive_format' must be one of \"tar\", \"tar.gz\", \"tar.zst\", \"tar.xz\", \"zip\" (a companion is never a raw executable), got %q", ErrSchemaInvalid, cWhere, comp.ArchiveFormat)
		}
	}
	return nil
}

func validateCUDA(c *store.CudaInfo) error {
	if c == nil {
		return errors.New("must be an object")
	}
	if c.ToolkitVersion == "" {
		return errors.New("'toolkit_version' must be a non-empty string")
	}
	if c.MinDriverVersion == "" {
		return errors.New("'min_driver_version' must be a non-empty string")
	}
	if err := validateStringList(c.SMTargets, "sm_targets", "cuda", reSMTarget, true, true); err != nil {
		return err
	}
	return validateStringList(c.PTXTargets, "ptx_targets", "cuda", reSMTarget, false, true)
}

func validateVulkan(v *store.VulkanInfo) error {
	if v == nil {
		return errors.New("must be an object")
	}
	if v.MinAPIVersion == "" {
		return errors.New("'min_api_version' must be a non-empty string")
	}
	if v.LoaderDiscovery != "volk" && v.LoaderDiscovery != "linked" {
		return fmt.Errorf("'loader_discovery' must be \"volk\" or \"linked\", got %q", v.LoaderDiscovery)
	}
	return nil
}

func validateSYCL(s *store.SYCLInfo) error {
	if s == nil {
		return errors.New("must be an object")
	}
	if s.RuntimeVersion == "" {
		return errors.New("'runtime_version' must be a non-empty string")
	}
	if s.LoaderDiscovery != "linked" {
		return fmt.Errorf("'loader_discovery' must be \"linked\", got %q", s.LoaderDiscovery)
	}
	return nil
}

func validateROCm(r *store.ROCmInfo) error {
	if r == nil {
		return errors.New("must be an object")
	}
	if r.RuntimeVersion == "" {
		return errors.New("'runtime_version' must be a non-empty string")
	}
	return r.ValidateTargets()
}

func validateProvenance(rawArtifact json.RawMessage, a *store.RegistryArtifact, where string) error {
	p := a.Provenance
	provWhere := where + ": provenance"
	if p.RecipeSHA256 == "" || !reSHA256.MatchString(p.RecipeSHA256) {
		return fmt.Errorf("%w: %s: 'recipe_sha256' must be a 64-character lowercase hex SHA-256 digest, got %q", ErrSchemaInvalid, provWhere, p.RecipeSHA256)
	}
	// flake_lock_sha256: REQUIRED iff mode == "build"; MUST BE ABSENT for
	// "prebuilt" (no project build inputs). Presence-probed: an explicit
	// null or empty string counts as present and is rejected.
	var raw struct {
		Provenance json.RawMessage `json:"provenance"`
	}
	if err := json.Unmarshal(rawArtifact, &raw); err != nil {
		return fmt.Errorf("%w: %s: invalid provenance object", ErrSchemaInvalid, provWhere)
	}
	var prov provenanceConditionalKeys
	if raw.Provenance == nil {
		return fmt.Errorf("%w: %s: missing required key 'provenance'", ErrSchemaInvalid, provWhere)
	}
	if isJSONNull(raw.Provenance) {
		return fmt.Errorf("%w: %s: provenance must be an object", ErrSchemaInvalid, provWhere)
	}
	if err := json.Unmarshal(raw.Provenance, &prov); err != nil {
		return fmt.Errorf("%w: %s: provenance must be an object", ErrSchemaInvalid, provWhere)
	}
	// sbom_sha256: REQUIRED for mode == "build" (ARCHITECTURE.md §6:
	// generate and audit the SBOM). OPTIONAL for mode == "prebuilt"
	// (owner-approved Option 1 amendment): omitted or explicit null when
	// the artifact is not re-hosted by this project — the verified upstream
	// binary is consumed directly; a digest may still be recorded when an
	// SBOM auditing the upstream binary is published. Presence-probed: an
	// explicit empty string counts as present and is rejected.
	if prov.SBOMSHA256 != nil {
		if isJSONNull(prov.SBOMSHA256) {
			if a.Mode == store.ModeBuild {
				return fmt.Errorf("%w: %s: mode 'build' requires 'sbom_sha256' (the digest of the published SPDX/CycloneDX SBOM)", ErrSchemaInvalid, provWhere)
			}
			// prebuilt + explicit null: valid (SBOM not published).
		} else {
			var sbom string
			if err := json.Unmarshal(prov.SBOMSHA256, &sbom); err != nil || !reSHA256.MatchString(sbom) {
				return fmt.Errorf("%w: %s: 'sbom_sha256' must be a 64-character lowercase hex SHA-256 digest, got %s", ErrSchemaInvalid, provWhere, strings.TrimSpace(string(prov.SBOMSHA256)))
			}
		}
	} else if a.Mode == store.ModeBuild {
		return fmt.Errorf("%w: %s: mode 'build' requires 'sbom_sha256' (the digest of the published SPDX/CycloneDX SBOM)", ErrSchemaInvalid, provWhere)
	}
	switch a.Mode {
	case store.ModeBuild:
		if prov.FlakeLockSHA256 == nil {
			return fmt.Errorf("%w: %s: mode 'build' requires 'flake_lock_sha256' (Nix flake input digest for reproducible builds)", ErrSchemaInvalid, provWhere)
		}
		if !reSHA256.MatchString(p.FlakeLockSHA256) {
			return fmt.Errorf("%w: %s: 'flake_lock_sha256' must be a 64-character lowercase hex SHA-256 digest, got %q", ErrSchemaInvalid, provWhere, p.FlakeLockSHA256)
		}
	case store.ModePrebuilt:
		if prov.FlakeLockSHA256 != nil {
			return fmt.Errorf("%w: %s: mode 'prebuilt' must NOT specify 'flake_lock_sha256' (no project build inputs)", ErrSchemaInvalid, provWhere)
		}
	}
	// attestation_url: OPTIONAL https URL. Presence-probed: an explicit
	// null is rejected (must be a string when present).
	if prov.AttestationURL != nil {
		if isJSONNull(prov.AttestationURL) {
			return fmt.Errorf("%w: %s: 'attestation_url' must be a string", ErrSchemaInvalid, provWhere)
		}
		var u string
		if err := json.Unmarshal(prov.AttestationURL, &u); err != nil {
			return fmt.Errorf("%w: %s: 'attestation_url' must be a string", ErrSchemaInvalid, provWhere)
		}
		if !strings.HasPrefix(u, "https://") || len(u) <= len("https://") || strings.ContainsFunc(u, unicodeSpace) {
			return fmt.Errorf("%w: %s: 'attestation_url' must be an https:// URL without whitespace: %q", ErrSchemaInvalid, provWhere, u)
		}
	}
	return nil
}

// validateStringList validates an array-of-strings field: non-empty
// entries, pattern match, optional uniqueness, optional non-empty array.
// A nil slice means the key was absent (or JSON null) and is rejected —
// every string-list field in the schema is required.
func validateStringList(items []string, key, where string, pattern *regexp.Regexp, nonempty, dedupe bool) error {
	if items == nil {
		return fmt.Errorf("%w: %s: missing required key %q", ErrSchemaInvalid, where, key)
	}
	if nonempty && len(items) == 0 {
		return fmt.Errorf("%w: %s: %q must be a non-empty array", ErrSchemaInvalid, where, key)
	}
	seen := make(map[string]bool, len(items))
	for i, item := range items {
		if item == "" {
			return fmt.Errorf("%w: %s: %s[%d] must be a non-empty string", ErrSchemaInvalid, where, key, i)
		}
		if !pattern.MatchString(item) {
			return fmt.Errorf("%w: %s: %s[%d] has an invalid format: %q", ErrSchemaInvalid, where, key, i, item)
		}
		if dedupe {
			if seen[item] {
				return fmt.Errorf("%w: %s: %q contains duplicate entry %q", ErrSchemaInvalid, where, key, item)
			}
			seen[item] = true
		}
	}
	return nil
}

// validateRelativePath enforces the safe relative-path rules for
// executable_path: no leading "/", no ".." components, no empty components,
// no trailing "/", no whitespace/NUL, no backslashes, no leading "./".
func validateRelativePath(p, where string) error {
	if p == "" {
		return fmt.Errorf("%w: %s: 'executable_path' must be a non-empty string", ErrSchemaInvalid, where)
	}
	if strings.HasPrefix(p, "/") {
		return fmt.Errorf("%w: %s: 'executable_path' must be a relative path, got absolute %q", ErrSchemaInvalid, where, p)
	}
	if strings.Contains(p, `\`) {
		return fmt.Errorf("%w: %s: 'executable_path' must not contain backslashes: %q", ErrSchemaInvalid, where, p)
	}
	if strings.ContainsFunc(p, func(r rune) bool { return r <= ' ' || r == 0x7f }) {
		return fmt.Errorf("%w: %s: 'executable_path' must not contain whitespace or NUL: %q", ErrSchemaInvalid, where, p)
	}
	parts := strings.Split(p, "/")
	for _, part := range parts {
		if part == ".." {
			return fmt.Errorf("%w: %s: 'executable_path' must not contain path traversal: %q", ErrSchemaInvalid, where, p)
		}
		if part == "" {
			return fmt.Errorf("%w: %s: 'executable_path' has an empty path component: %q", ErrSchemaInvalid, where, p)
		}
	}
	if parts[0] == "." {
		return fmt.Errorf("%w: %s: 'executable_path' must not start with './': %q", ErrSchemaInvalid, where, p)
	}
	return nil
}

// parseRFC3339UTC parses a strict RFC 3339 UTC timestamp of exactly the
// form YYYY-MM-DDTHH:MM:SSZ (real-calendar validated, no offsets, no
// fractional seconds).
func parseRFC3339UTC(value, key string) (time.Time, error) {
	if !reRFC3339UTC.MatchString(value) {
		return time.Time{}, fmt.Errorf("%w: snapshot %q must be an RFC 3339 UTC timestamp (YYYY-MM-DDTHH:MM:SSZ), got %q", ErrSchemaInvalid, key, value)
	}
	t, err := time.Parse(rfc3339UTCLayout, value)
	if err != nil {
		return time.Time{}, fmt.Errorf("%w: snapshot %q is not a real calendar timestamp: %q", ErrSchemaInvalid, key, value)
	}
	return t.UTC(), nil
}

// mergeDigests returns the sorted, deduplicated union of two digest lists.
func mergeDigests(a, b []string) []string {
	seen := make(map[string]bool, len(a)+len(b))
	out := make([]string, 0, len(a)+len(b))
	for _, list := range [][]string{a, b} {
		for _, d := range list {
			if seen[d] {
				continue
			}
			seen[d] = true
			out = append(out, d)
		}
	}
	sort.Strings(out)
	return out
}

func isASCIISpace(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r' || r == '\v' || r == '\f'
}

func unicodeSpace(r rune) bool {
	return r <= ' ' || r == 0x7f
}

func isJSONNull(raw json.RawMessage) bool {
	return string(bytes.TrimSpace(raw)) == "null"
}

// rejectDuplicateObjectKeys walks the JSON token stream and rejects
// duplicate object keys at every nesting level (registry-schema.md §6
// item 1: JSON parsers may silently accept them). It also rejects
// structurally malformed input; type validation happens afterwards in the
// strict decoder.
func rejectDuplicateObjectKeys(data []byte) error {
	type frame struct {
		isObject  bool
		expectKey bool
		keys      map[string]bool
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	var stack []frame
	for {
		tok, err := dec.Token()
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return fmt.Errorf("invalid JSON: %w", err)
		}
		if delim, ok := tok.(json.Delim); ok {
			switch delim {
			case '{':
				stack = append(stack, frame{isObject: true, expectKey: true, keys: map[string]bool{}})
			case '[':
				stack = append(stack, frame{})
			case '}':
				if len(stack) == 0 || !stack[len(stack)-1].isObject {
					return errors.New("unbalanced '}'")
				}
				stack = stack[:len(stack)-1]
				if len(stack) > 0 && stack[len(stack)-1].isObject {
					stack[len(stack)-1].expectKey = true
				}
			case ']':
				if len(stack) == 0 || stack[len(stack)-1].isObject {
					return errors.New("unbalanced ']'")
				}
				stack = stack[:len(stack)-1]
				if len(stack) > 0 && stack[len(stack)-1].isObject {
					stack[len(stack)-1].expectKey = true
				}
			}
			continue
		}
		if len(stack) == 0 {
			return errors.New("JSON document must be an object")
		}
		top := &stack[len(stack)-1]
		if !top.isObject {
			continue // string values inside arrays carry no keys
		}
		if top.expectKey {
			key, _ := tok.(string)
			if top.keys[key] {
				return fmt.Errorf("duplicate JSON object key %q", key)
			}
			top.keys[key] = true
			top.expectKey = false
		} else {
			top.expectKey = true
		}
	}
}
