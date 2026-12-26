package index

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

// maxRegistryRedirects bounds redirect following for registry fetches.
const maxRegistryRedirects = 5

// SignedSnapshot is an embedded (bootstrap) signed snapshot: the exact raw
// snapshot bytes plus their detached Minisign signature. Embedded signed
// indexes are for first bootstrap only (registry-schema.md §10); they are
// subject to the identical signature, schema, expiry and revocation checks
// and must never bypass expiry or downgrade a known registry.
type SignedSnapshot struct {
	Raw []byte
	Sig []byte
}

// Client is the signed registry index client (workstream 1G). It verifies
// channel snapshots against the embedded trusted Minisign public keys,
// enforces the frozen trust sequence (expiry, rollback, equivocation,
// revocations) and persists accepted channel history atomically into
// engineList.json through the 1A store manager.
//
// Zero values are valid except TrustedKeys (at least one key is required
// for any verification): HTTPClient nil selects a default client, Clock nil
// selects time.Now().UTC, and AllowInsecureLoopback false enforces HTTPS
// strictly (the flag exists only so unit tests can drive httptest servers).
type Client struct {
	// Paths is the resolved XDG layout; the verified raw snapshot and its
	// signature are cached under Paths.IndexesCacheDir() (disposable).
	Paths config.Paths
	// Stores is the 1A store manager; engineList.json is the only state
	// this client mutates.
	Stores *store.Manager
	// TrustedKeys are the embedded trusted Minisign Ed25519 public keys
	// (overlapping key rotation: any single key authorizes).
	TrustedKeys []PublicKey
	// RegistryURL is the registry base URL; snapshots are fetched from
	// <RegistryURL>/<channel>/snapshot.json[.minisig].
	RegistryURL string
	// HTTPClient is the underlying HTTP client for registry fetches. The
	// client enforces its own HTTPS-only, bounded-read, bounded-redirect
	// policy on top of it.
	HTTPClient *http.Client
	// AllowInsecureLoopback permits plaintext HTTP for loopback hosts
	// (127.0.0.1, ::1, localhost) so unit tests can run local fixtures. It
	// never permits non-loopback plaintext HTTP.
	AllowInsecureLoopback bool
	// Clock overrides the current time (defaults to time.Now().UTC).
	Clock func() time.Time
	// BootstrapSnapshots maps channel name to the embedded signed snapshot
	// used for first-time bootstrap. Optional.
	BootstrapSnapshots map[string]SignedSnapshot
}

// NewClient builds a registry index client with the documented defaults.
func NewClient(paths config.Paths, stores *store.Manager, registryURL string, trustedKeys []PublicKey) *Client {
	return &Client{
		Paths:       paths,
		Stores:      stores,
		TrustedKeys: trustedKeys,
		RegistryURL: registryURL,
		Clock:       func() time.Time { return time.Now().UTC() },
	}
}

// now returns the client's current time in UTC.
func (c *Client) now() time.Time {
	if c.Clock != nil {
		return c.Clock().UTC()
	}
	return time.Now().UTC()
}

// VerifyAndCommit runs the full 8-step verification sequence against the
// persisted engineList.json channel history for channel, caches the raw
// verified snapshot and its signature under Paths.IndexesCacheDir(), and
// atomically commits the updated channel state (last_snapshot, last_sha256,
// published_at, expires, snapshot_verified_at, merged known_revoked_sha256
// and verified artifact listings).
//
// On ANY verification failure the persisted engineList.json and the known
// revocations remain untouched. The final history checks and update share
// one transaction so concurrent refreshes cannot lose a revocation.
func (c *Client) VerifyAndCommit(ctx context.Context, channel string, rawIndex, rawSig []byte) (VerifiedResult, error) {
	if err := validateChannelName(channel); err != nil {
		return VerifiedResult{}, err
	}
	snapshot, err := verifyContents(c.TrustedKeys, rawIndex, rawSig, channel, c.now())
	if err != nil {
		return VerifiedResult{}, err
	}
	verifiedAt := c.now().Format(time.RFC3339)
	var result VerifiedResult
	err = c.Stores.EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		ch := doc.Channels[channel]
		verified, err := snapshot.withHistory(&ch)
		if err != nil {
			return err
		}
		result = verified
		ch.LastSnapshot = result.Snapshot
		ch.LastSHA256 = result.SHA256
		ch.KnownRevokedSHA256 = result.MergedRevokedSHA256
		ch.PublishedAt = result.PublishedAt
		ch.Expires = result.Expires
		ch.SnapshotVerifiedAt = verifiedAt
		ch.Artifacts = channelArtifacts(doc, result)
		if doc.Channels == nil {
			doc.Channels = map[string]store.ChannelState{}
		}
		doc.Channels[channel] = ch
		return nil
	})
	if err != nil {
		return VerifiedResult{}, fmt.Errorf("index: commit engineList for channel %q: %w", channel, err)
	}
	// The cache is disposable. Only the committed state carries trust history.
	_ = c.cacheSnapshot(channel, rawIndex, rawSig)
	return result, nil
}

// channelArtifacts keeps one signed listing per archive with a revoked
// companion. Older native installs have no other record of their inputs.
// A snapshot may revoke a library while dropping or replacing its package.
// Never retain a retired listing that could pass the Candidates filter.
func channelArtifacts(doc *store.EngineListDoc, result VerifiedResult) []store.RegistryArtifact {
	revoked := revokedDigests(doc)
	for _, d := range result.MergedRevokedSHA256 {
		revoked[d] = true
	}
	artifacts := result.ActiveArtifacts
	if len(revoked) == 0 {
		return artifacts
	}
	retained := make(map[string]bool)
	for _, a := range artifacts {
		if a.Revoked(revoked) {
			retained[a.SHA256] = true // revoked in another channel
		}
	}
	for _, listings := range [][]store.RegistryArtifact{result.RevokedArtifacts, doc.Channels[result.Channel].Artifacts} {
		for _, a := range listings {
			if retained[a.SHA256] || revoked[a.SHA256] || a.Linkage == store.LinkageManagedPython {
				continue
			}
			for _, comp := range a.Companions {
				if revoked[comp.SHA256] {
					artifacts = append(artifacts, a)
					retained[a.SHA256] = true
					break
				}
			}
		}
	}
	return artifacts
}

// Refresh downloads <RegistryURL>/<channel>/snapshot.json and its .minisig
// (enforcing the 4 MiB / 4 KiB read bounds) and runs VerifyAndCommit.
func (c *Client) Refresh(ctx context.Context, channel string) (VerifiedResult, error) {
	if err := validateChannelName(channel); err != nil {
		return VerifiedResult{}, err
	}
	base := strings.TrimRight(c.RegistryURL, "/")
	if base == "" {
		return VerifiedResult{}, errors.New("index: RegistryURL is not configured")
	}
	url := fmt.Sprintf("%s/%s/snapshot.json", base, channel)
	nativeURL := url
	if base == config.DefaultRegistryURL {
		url = fmt.Sprintf("%s/%s/snapshot-managed.json", base, channel)
	}
	rawIndex, err := c.fetch(ctx, url, MaxSnapshotBytes)
	// Before the first dual publication the full snapshot may not exist.
	// Never retry a different document on a signature or verification error.
	if url != nativeURL && errors.Is(err, errNotFound) {
		url = nativeURL
		rawIndex, err = c.fetch(ctx, url, MaxSnapshotBytes)
	}
	if err != nil {
		return VerifiedResult{}, fmt.Errorf("index: refresh %s snapshot: %w", channel, err)
	}
	rawSig, err := c.fetch(ctx, url+".minisig", MaxSignatureBytes)
	if err != nil {
		// A missing signature file is the SIG_MISSING class, not an I/O
		// error (registry-schema.md §8 step 1).
		if errors.Is(err, errNotFound) {
			return VerifiedResult{}, fmt.Errorf("%w: registry has no snapshot.json.minisig for channel %q", ErrSignatureMissing, channel)
		}
		return VerifiedResult{}, fmt.Errorf("index: refresh %s signature: %w", channel, err)
	}
	return c.VerifyAndCommit(ctx, channel, rawIndex, rawSig)
}

// Bootstrap applies the embedded signed snapshot for channel as a
// first-time bootstrap. It works ONLY when the channel has no persisted
// snapshot yet, and runs the exact same signature, schema, expiry and
// revocation checks — it never bypasses expiry and never downgrades or
// contradicts a known registry (persisted state always wins).
func (c *Client) Bootstrap(ctx context.Context, channel string) (VerifiedResult, error) {
	if err := validateChannelName(channel); err != nil {
		return VerifiedResult{}, err
	}
	snap, ok := c.BootstrapSnapshots[channel]
	if !ok {
		return VerifiedResult{}, fmt.Errorf("index: no embedded bootstrap snapshot for channel %q", channel)
	}
	prior, err := c.channelState(ctx, channel)
	if err != nil {
		return VerifiedResult{}, err
	}
	if prior != nil && (prior.LastSnapshot > 0 || prior.LastSHA256 != "") {
		return VerifiedResult{}, fmt.Errorf("%w: channel %q already has persisted registry history (last_snapshot %d); embedded snapshots are for first bootstrap only",
			ErrBootstrapRefused, channel, prior.LastSnapshot)
	}
	return c.VerifyAndCommit(ctx, channel, snap.Raw, snap.Sig)
}

// CandidateView is the trusted candidate list for one channel, computed
// from the persisted engineList.json state (ARCHITECTURE.md §6 step 3: an
// expired index cannot authorize new installations, but existing verified
// local engines remain usable offline subject to known revocations, with
// stale status exposed).
type CandidateView struct {
	Channel      string
	LastSnapshot int
	LastSHA256   string
	PublishedAt  string
	Expires      string
	// Stale is true when the persisted index is expired (or absent):
	// !now.Before(expires).
	Stale bool
	// AuthorizesNewInstalls is false exactly when the view is stale.
	AuthorizesNewInstalls bool
	// Artifacts are this channel's surviving artifacts after applying
	// revocations from every channel to archives, binaries and companions.
	Artifacts []store.RegistryArtifact
	// KnownRevokedSHA256 are the channel's persisted known revocations
	// (preserved across refresh failures).
	KnownRevokedSHA256 []string
	// Include all channels even when the requested channel has no snapshot.
	Revocations Revocations
}

// Revocations distinguishes explicitly revoked digests from registry
// packages containing a revoked input. A direct recipe may use the same
// archive with a different companion and has its own provenance.
type Revocations struct {
	Digests          map[string]bool
	RegistryPackages map[string]bool
}

// Candidates reads the persisted engineList.json channel state and returns
// the trusted candidate view: expired indices report Stale: true and
// AuthorizesNewInstalls: false while still returning their non-revoked
// entries and known revocations for offline status/inspection. A channel
// with no persisted state yields an empty, stale view (no error).
func (c *Client) Candidates(ctx context.Context, channel string) (CandidateView, error) {
	if err := validateChannelName(channel); err != nil {
		return CandidateView{}, err
	}
	doc, err := c.Stores.EngineList().Read(ctx)
	if err != nil {
		return CandidateView{}, fmt.Errorf("index: read engineList for candidates: %w", err)
	}
	ch, ok := doc.Channels[channel]
	view := CandidateView{
		Channel:            channel,
		Artifacts:          []store.RegistryArtifact{},
		KnownRevokedSHA256: []string{},
		Revocations:        revocations(doc),
		Stale:              true,
	}
	if !ok || (ch.LastSnapshot == 0 && ch.LastSHA256 == "") {
		return view, nil
	}
	view.LastSnapshot = ch.LastSnapshot
	view.LastSHA256 = ch.LastSHA256
	view.PublishedAt = ch.PublishedAt
	view.Expires = ch.Expires
	view.KnownRevokedSHA256 = append(view.KnownRevokedSHA256, ch.KnownRevokedSHA256...)
	if expires, err := parseRFC3339UTC(ch.Expires, "expires"); err == nil {
		view.Stale = !c.now().Before(expires)
	}
	view.AuthorizesNewInstalls = !view.Stale
	for _, a := range ch.Artifacts {
		if a.Revoked(view.Revocations.Digests) {
			continue
		}
		view.Artifacts = append(view.Artifacts, a)
	}
	return view, nil
}

// RevokedDigests returns the set of all known_revoked_sha256 digests across
// ALL channels of engineList.json in a single store read.
func (c *Client) RevokedDigests(ctx context.Context) (map[string]bool, error) {
	set, err := c.Revocations(ctx)
	return set.Digests, err
}

// Revocations reads every channel once, including the artifact metadata
// needed to identify inputs of older installed registry packages.
func (c *Client) Revocations(ctx context.Context) (Revocations, error) {
	doc, err := c.Stores.EngineList().Read(ctx)
	if err != nil {
		return Revocations{}, fmt.Errorf("index: read engineList for revocation check: %w", err)
	}
	return revocations(doc), nil
}

func revokedDigests(doc *store.EngineListDoc) map[string]bool {
	digests := make(map[string]bool)
	for _, ch := range doc.Channels {
		for _, d := range ch.KnownRevokedSHA256 {
			if d != "" {
				digests[d] = true
			}
		}
	}
	return digests
}

func revocations(doc *store.EngineListDoc) Revocations {
	set := Revocations{Digests: revokedDigests(doc)}
	if len(set.Digests) > 0 {
		set.RegistryPackages = make(map[string]bool)
		for _, ch := range doc.Channels {
			for _, a := range ch.Artifacts {
				if a.SHA256 != "" && a.Revoked(set.Digests) {
					set.RegistryPackages[a.SHA256] = true
				}
			}
		}
	}
	return set
}

// IsDigestRevoked reports whether digest appears in known_revoked_sha256
// across ALL channels of engineList.json. 1H/1J/1L must consult it before
// selection, installation, rollback, launch and pinned installs — known
// revocations are preserved across refresh failures and keep applying.
func (c *Client) IsDigestRevoked(ctx context.Context, digest string) (bool, error) {
	revoked, err := c.RevokedDigests(ctx)
	if err != nil {
		return false, err
	}
	return revoked[digest], nil
}

// channelState returns the persisted ChannelState for channel, or nil when
// the channel has no history yet. The store read takes a shared flock; no
// lock is held across any network I/O.
func (c *Client) channelState(ctx context.Context, channel string) (*store.ChannelState, error) {
	doc, err := c.Stores.EngineList().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("index: read engineList: %w", err)
	}
	ch, ok := doc.Channels[channel]
	if !ok {
		return nil, nil
	}
	if ch.LastSnapshot == 0 && ch.LastSHA256 == "" && len(ch.KnownRevokedSHA256) == 0 &&
		ch.PublishedAt == "" && ch.Expires == "" && ch.SnapshotVerifiedAt == "" && len(ch.Artifacts) == 0 {
		return nil, nil // empty placeholder: no history yet
	}
	return &ch, nil
}

// cacheSnapshot writes the verified raw snapshot and signature under
// <IndexesCacheDir>/<channel>/ (disposable cache; the persisted channel
// history lives in the state directory instead).
func (c *Client) cacheSnapshot(channel string, rawIndex, rawSig []byte) error {
	dir := filepath.Join(c.Paths.IndexesCacheDir(), channel)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("index: create index cache dir: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "snapshot.json"), rawIndex, 0o644); err != nil {
		return fmt.Errorf("index: write cached snapshot: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "snapshot.json.minisig"), rawSig, 0o644); err != nil {
		return fmt.Errorf("index: write cached signature: %w", err)
	}
	return nil
}

// errNotFound marks a registry fetch that answered 404.
var errNotFound = errors.New("index: not found")

// fetch downloads rawURL with the HTTPS-only policy and a hard size bound
// (the body is read with limit+1 bytes so an oversized response is
// detected without unbounded reads).
func (c *Client) fetch(ctx context.Context, rawURL string, limit int) ([]byte, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("index: invalid registry URL %q", rawURL)
	}
	if err := c.validateURL(u); err != nil {
		return nil, err
	}
	base := c.HTTPClient
	if base == nil {
		base = &http.Client{}
	}
	cc := *base // shallow copy: shares the Transport, isolates CheckRedirect
	cc.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= maxRegistryRedirects {
			return fmt.Errorf("index: too many redirects (> %d) for %s", maxRegistryRedirects, rawURL)
		}
		return c.validateURL(req.URL)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, fmt.Errorf("index: build request for %s: %w", rawURL, err)
	}
	resp, err := cc.Do(req)
	if err != nil {
		return nil, fmt.Errorf("index: fetch %s: %w", rawURL, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode == http.StatusNotFound {
		return nil, fmt.Errorf("%w: %s", errNotFound, rawURL)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("index: fetch %s: unexpected HTTP status %d", rawURL, resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, int64(limit)+1))
	if err != nil {
		return nil, fmt.Errorf("index: read %s: %w", rawURL, err)
	}
	if len(data) > limit {
		return nil, fmt.Errorf("%w: %s exceeds the %d-byte bound", ErrSizeExceeded, rawURL, limit)
	}
	return data, nil
}

// validateURL enforces the registry transport policy: HTTPS only, except
// plaintext HTTP to a loopback host when AllowInsecureLoopback is
// explicitly enabled (test servers only).
func (c *Client) validateURL(u *url.URL) error {
	if u.Host == "" {
		return fmt.Errorf("index: registry URL has no host: %q", u.String())
	}
	switch u.Scheme {
	case "https":
		return nil
	case "http":
		if c.AllowInsecureLoopback && isLoopbackHost(u.Hostname()) {
			return nil
		}
		return fmt.Errorf("index: refusing non-HTTPS registry URL %q (HTTPS is mandatory; AllowInsecureLoopback permits loopback test servers only)", u.String())
	default:
		return fmt.Errorf("index: unsupported registry URL scheme %q in %q", u.Scheme, u.String())
	}
}

// isLoopbackHost reports whether host is a loopback address.
func isLoopbackHost(host string) bool {
	switch host {
	case "127.0.0.1", "::1", "localhost":
		return true
	}
	return false
}

// validateChannelName rejects channels outside the frozen domain.
func validateChannelName(channel string) error {
	switch channel {
	case store.ChannelStable, store.ChannelExperimental:
		return nil
	default:
		return fmt.Errorf("index: invalid channel %q, want %q or %q", channel, store.ChannelStable, store.ChannelExperimental)
	}
}
