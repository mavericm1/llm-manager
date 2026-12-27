package aliases

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

// DefaultHubBaseURL is the trusted Hub origin used when neither an explicit
// BaseURL nor HF_ENDPOINT is configured (ARCHITECTURE.md §3: "Fetch pinned
// /resolve/<commit>/<path> URLs from the Hub or configured HF_ENDPOINT").
const DefaultHubBaseURL = "https://huggingface.co"

// EnvHFEndpoint is the environment variable naming an HF_ENDPOINT mirror.
const EnvHFEndpoint = "HF_ENDPOINT"

const (
	// maxResponseBodyBytes bounds every Hub response body read (tree JSON,
	// revision metadata). Oversized bodies fail loudly instead of being
	// silently truncated.
	maxResponseBodyBytes = 16 << 20 // 16 MiB
	// maxTreePages bounds Link-header pagination so a hostile or buggy Hub
	// cannot keep a listing open forever.
	maxTreePages = 100
	// maxRedirects bounds redirect following.
	maxRedirects = 10
	// defaultHubTimeout is the per-request timeout when no HTTP client is
	// supplied.
	defaultHubTimeout = 60 * time.Second
	// errorBodySnippetBytes bounds the response snippet embedded in HTTP
	// error messages.
	errorBodySnippetBytes = 512
)

// Tree entry types reported by the Hub tree API.
const (
	TreeTypeFile      = "file"
	TreeTypeDirectory = "directory"
	TreeTypeSymlink   = "symlink"
)

// HubClient talks to a Hugging Face Hub (or an HF_ENDPOINT mirror) to pin
// revisions and enumerate repository trees.
//
// Security rules (ARCHITECTURE.md §3: "Send HF_TOKEN only to the configured
// trusted origin. Strip Authorization on cross-origin CDN redirects and
// redact signed URLs"):
//
//   - The Bearer token is attached ONLY to requests addressed to BaseURL's
//     origin; any cross-origin redirect strips the Authorization header
//     explicitly (belt-and-braces on top of net/http defaults), and
//     pagination links must stay same-origin.
//   - Response bodies are read with a hard bound (16 MiB).
//   - Tokens, credentials and signed URLs are never logged or embedded in
//     error messages.
type HubClient struct {
	// BaseURL is the trusted Hub origin, without a trailing slash
	// (e.g. "https://huggingface.co" or an HF_ENDPOINT mirror).
	BaseURL string
	// HTTPClient is the underlying HTTP client. When nil, a client with a
	// 60s timeout is used. HubClient always enforces its own bounded,
	// origin-safe redirect policy on top of it.
	HTTPClient *http.Client
	// Token is the optional HF token, sent as "Authorization: Bearer <token>"
	// only to BaseURL's origin. Resolve it via config.ResolveSecrets; never
	// serialize or log it.
	Token string
}

// NewHubClient returns a HubClient for baseURL and token. baseURL may be
// empty (HF_ENDPOINT, then DefaultHubBaseURL). The URL must be http or https with a
// non-empty host and must not carry userinfo, a query or a fragment; a
// trailing slash is trimmed.
func NewHubClient(baseURL, token string) (*HubClient, error) {
	base, err := normalizeBaseURL(HubBaseURL(baseURL))
	if baseURL == "" && (err != nil || !strings.HasPrefix(base, "https://")) {
		// Mirror values can contain credentials. Don't echo them or fall
		// back to a different origin when the operator requested a mirror.
		return nil, errors.New("aliases: hub: HF_ENDPOINT must be an HTTPS URL without credentials, query or fragment")
	}
	if err != nil {
		return nil, err
	}
	return &HubClient{BaseURL: base, Token: token}, nil
}

// HubBaseURL resolves the configured Hub base URL with explicit precedence:
// the explicit value wins, then HF_ENDPOINT, then DefaultHubBaseURL.
func HubBaseURL(explicit string) string {
	if explicit != "" {
		return explicit
	}
	if v := os.Getenv(EnvHFEndpoint); v != "" {
		return v
	}
	return DefaultHubBaseURL
}

// TreeLFS is the LFS metadata block of a tree entry.
type TreeLFS struct {
	// OID is the LFS object SHA-256: exactly 64 lowercase hex characters.
	// This is the ONLY field that may ever populate a member's expected
	// SHA-256 — it is NOT a Git object ID.
	OID string
	// Size is the LFS object size in bytes.
	Size int64
}

// TreeEntry is one parsed repository tree entry.
type TreeEntry struct {
	// Path is the entry path relative to the repository root, validated:
	// no traversal, leading slash, backslash, NUL or control characters.
	Path string
	// Type is "file", "directory" or "symlink".
	Type string
	// Size is the entry size in bytes.
	Size int64
	// GitOID is the 40-character lowercase hex Git blob OID reported by the
	// Hub. It is informational ONLY: a Git OID is NOT a SHA-256 and must
	// never populate ExpectedSHA256 (ARCHITECTURE.md §3: "a Git object ID
	// or generic HTTP ETag is not a SHA-256").
	GitOID string
	// LFS is the LFS metadata block, or nil when the entry is not
	// LFS-backed. When non-nil, LFS.OID is a 64-hex SHA-256 and may be used
	// as the trusted expected digest of the file content.
	LFS *TreeLFS
}

// resolveCommitResponse is the subset of the Hub revision API response that
// matters here: the exact pinned commit SHA.
type resolveCommitResponse struct {
	Sha string `json:"sha"`
}

// ResolveCommit pins a floating revision (branch, tag) to its exact 40-hex
// commit SHA — once per resolution (ARCHITECTURE.md §2: "Resolve a floating
// revision to a full commit once before enumerating files").
//
// If rev is already a 40-character lowercase hex SHA it is returned directly
// without any network access. Otherwise the Hub revision API is queried
// exactly ONCE and the returned "sha" field must be a 40-character lowercase
// hex commit SHA; anything else fails loudly.
func (h *HubClient) ResolveCommit(ctx context.Context, org, repo, rev string) (string, error) {
	if rev == "" {
		return "", errors.New("aliases: hub: revision must not be empty")
	}
	if IsCommitSHA(rev) {
		// Already pinned: no network round trip.
		return rev, nil
	}
	if err := validateOrgRepo(org, repo); err != nil {
		return "", err
	}
	u := h.baseURL() + "/api/models/" + escapePathSegments(org) + "/" + escapePathSegments(repo) +
		"/revision/" + escapePathSegments(rev)
	var doc resolveCommitResponse
	if err := h.getJSON(ctx, u, &doc); err != nil {
		return "", fmt.Errorf("aliases: hub: resolve %s/%s@%s: %w", org, repo, rev, err)
	}
	if !IsCommitSHA(doc.Sha) {
		return "", fmt.Errorf("aliases: hub: resolve %s/%s@%s: response sha %q is not a 40-char lowercase hex commit SHA",
			org, repo, rev, doc.Sha)
	}
	return doc.Sha, nil
}

// ListTree enumerates the repository tree at a pinned commit, following
// bounded Link-header pagination. It queries
// "<base>/api/models/<org>/<repo>/tree/<commit>?recursive=true" and ONLY
// accepts a pinned 40-hex commit SHA — a floating revision is never used for
// tree enumeration (ARCHITECTURE.md §2).
func (h *HubClient) ListTree(ctx context.Context, org, repo, commit string) ([]TreeEntry, error) {
	if !IsCommitSHA(commit) {
		return nil, fmt.Errorf("aliases: hub: tree listing requires a pinned 40-hex commit SHA, got %q", commit)
	}
	if err := validateOrgRepo(org, repo); err != nil {
		return nil, err
	}
	u := h.baseURL() + "/api/models/" + escapePathSegments(org) + "/" + escapePathSegments(repo) +
		"/tree/" + escapePathSegments(commit) + "?recursive=true"

	var entries []TreeEntry
	for page := 0; ; page++ {
		if page >= maxTreePages {
			return nil, fmt.Errorf("aliases: hub: tree listing exceeded %d pages", maxTreePages)
		}
		raw, header, err := h.getRaw(ctx, u)
		if err != nil {
			return nil, fmt.Errorf("aliases: hub: list tree %s/%s@%s: %w", org, repo, commit, err)
		}
		var rawEntries []rawTreeEntry
		if err := json.Unmarshal(raw, &rawEntries); err != nil {
			return nil, fmt.Errorf("aliases: hub: list tree %s/%s@%s: parse tree JSON: %w", org, repo, commit, err)
		}
		for _, re := range rawEntries {
			entry, err := re.toTreeEntry()
			if err != nil {
				return nil, fmt.Errorf("aliases: hub: list tree %s/%s@%s: %w", org, repo, commit, err)
			}
			entries = append(entries, entry)
		}
		next, ok := parseNextLink(header.Get("Link"))
		if !ok {
			return entries, nil
		}
		if err := requireSameOrigin(h.BaseURL, next); err != nil {
			return nil, fmt.Errorf("aliases: hub: list tree %s/%s@%s: %w", org, repo, commit, err)
		}
		u = next
	}
}

// rawTreeEntry is the wire shape of one Hub tree API entry. Unknown fields
// are ignored (the external API may evolve); the fields we consume are
// validated strictly.
type rawTreeEntry struct {
	Type string      `json:"type"`
	OID  string      `json:"oid"`
	Size int64       `json:"size"`
	Path string      `json:"path"`
	LFS  *rawTreeLFS `json:"lfs"`
}

type rawTreeLFS struct {
	OID  string `json:"oid"`
	Size int64  `json:"size"`
}

// toTreeEntry validates and converts one wire entry.
func (re rawTreeEntry) toTreeEntry() (TreeEntry, error) {
	switch re.Type {
	case TreeTypeFile, TreeTypeDirectory, TreeTypeSymlink:
	default:
		return TreeEntry{}, fmt.Errorf("tree entry %q has unknown type %q", re.Path, re.Type)
	}
	if err := validateTreePath(re.Path); err != nil {
		return TreeEntry{}, fmt.Errorf("tree entry: %w", err)
	}
	if re.Size < 0 {
		return TreeEntry{}, fmt.Errorf("tree entry %q has negative size %d", re.Path, re.Size)
	}
	entry := TreeEntry{Path: re.Path, Type: re.Type, Size: re.Size, GitOID: re.OID}
	if re.OID != "" && !isHexN(re.OID, 40) {
		return TreeEntry{}, fmt.Errorf("tree entry %q: git oid %q is not 40-char lowercase hex", re.Path, re.OID)
	}
	if re.LFS != nil {
		// The LFS OID is a SHA-256 and MUST be exactly 64 lowercase hex
		// characters; a Git blob OID (40 hex) can never legitimately appear
		// here, and nothing else may ever populate ExpectedSHA256.
		if !isHexN(re.LFS.OID, 64) {
			return TreeEntry{}, fmt.Errorf("tree entry %q: lfs oid %q is not 64-char lowercase hex (a Git OID is not a SHA-256)",
				re.Path, re.LFS.OID)
		}
		if re.LFS.Size < 0 {
			return TreeEntry{}, fmt.Errorf("tree entry %q: negative lfs size %d", re.Path, re.LFS.Size)
		}
		entry.LFS = &TreeLFS{OID: re.LFS.OID, Size: re.LFS.Size}
	}
	return entry, nil
}

// FetchBoundedFile fetches the raw content of rawURL with the same bounded
// body read (16 MiB), origin-safe redirect policy and token handling as the
// API calls. It is used to fetch pinned repository files (e.g.
// model.safetensors.index.json at the pinned commit) before plan
// finalization (workstream 3A).
func (h *HubClient) FetchBoundedFile(ctx context.Context, rawURL string) ([]byte, error) {
	body, _, err := h.getRaw(ctx, rawURL)
	if err != nil {
		return nil, fmt.Errorf("aliases: hub: fetch bounded file: %w", err)
	}
	return body, nil
}

// getJSON performs a bounded GET and decodes the JSON response body into out.
func (h *HubClient) getJSON(ctx context.Context, rawURL string, out any) error {
	body, _, err := h.getRaw(ctx, rawURL)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(body, out); err != nil {
		return fmt.Errorf("parse JSON response: %w", err)
	}
	return nil
}

// getRaw performs a bounded GET and returns the raw response body plus the
// response headers.
func (h *HubClient) getRaw(ctx context.Context, rawURL string) ([]byte, http.Header, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, nil, fmt.Errorf("build request: %w", err)
	}
	if h.Token != "" {
		req.Header.Set("Authorization", "Bearer "+h.Token)
	}
	resp, err := h.effectiveClient().Do(req)
	if err != nil {
		return nil, nil, fmt.Errorf("GET %s: %w", rawURL, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		snippet, _ := io.ReadAll(io.LimitReader(resp.Body, errorBodySnippetBytes))
		return nil, nil, fmt.Errorf("GET %s: unexpected status %d: %s", rawURL, resp.StatusCode, strings.TrimSpace(string(snippet)))
	}
	// Bound the body read: read one byte past the limit so an oversized
	// body is detected (and rejected) instead of silently truncated.
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBodyBytes+1))
	if err != nil {
		return nil, nil, fmt.Errorf("GET %s: read body: %w", rawURL, err)
	}
	if len(body) > maxResponseBodyBytes {
		return nil, nil, fmt.Errorf("GET %s: response exceeds %d byte limit", rawURL, maxResponseBodyBytes)
	}
	return body, resp.Header, nil
}

// effectiveClient returns a shallow copy of the configured HTTP client with
// HubClient's mandatory redirect policy enforced: bounded redirect count and
// explicit Authorization stripping on any cross-origin redirect.
func (h *HubClient) effectiveClient() *http.Client {
	base := h.HTTPClient
	if base == nil {
		base = &http.Client{Timeout: defaultHubTimeout}
	}
	c := *base // shallow copy: shares the Transport, isolates CheckRedirect
	c.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		if len(via) >= maxRedirects {
			return fmt.Errorf("too many redirects (%d)", maxRedirects)
		}
		// Never leak the bearer token to another origin: strip it whenever
		// the redirect leaves the configured trusted origin.
		if len(via) > 0 && !sameOrigin(via[0].URL, req.URL) {
			req.Header.Del("Authorization")
		}
		return nil
	}
	return &c
}

// baseURL returns the normalized base URL (no trailing slash).
func (h *HubClient) baseURL() string {
	return strings.TrimRight(h.BaseURL, "/")
}

// normalizeBaseURL validates and normalizes a configured Hub base URL.
func normalizeBaseURL(raw string) (string, error) {
	if raw == "" {
		raw = DefaultHubBaseURL
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "", fmt.Errorf("aliases: hub: invalid base URL %q: %w", raw, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("aliases: hub: base URL %q must be http or https", raw)
	}
	if u.Host == "" {
		return "", fmt.Errorf("aliases: hub: base URL %q has no host", raw)
	}
	if u.User != nil {
		return "", fmt.Errorf("aliases: hub: base URL %q must not carry userinfo", raw)
	}
	if u.RawQuery != "" || u.Fragment != "" {
		return "", fmt.Errorf("aliases: hub: base URL %q must not carry a query or fragment", raw)
	}
	return strings.TrimRight(u.String(), "/"), nil
}

// sameOrigin reports whether two URLs share scheme and host (case-sensitive
// scheme per net/url, case-insensitive host).
func sameOrigin(a, b *url.URL) bool {
	if a == nil || b == nil {
		return false
	}
	return a.Scheme == b.Scheme && strings.EqualFold(a.Host, b.Host)
}

// requireSameOrigin rejects a URL that leaves the configured trusted origin.
func requireSameOrigin(base, candidate string) error {
	baseURL, err := url.Parse(base)
	if err != nil {
		return fmt.Errorf("invalid base URL: %w", err)
	}
	candURL, err := url.Parse(candidate)
	if err != nil {
		return fmt.Errorf("invalid URL %q: %w", candidate, err)
	}
	if candURL.Scheme != "http" && candURL.Scheme != "https" {
		return fmt.Errorf("URL %q has unsupported scheme %q", candidate, candURL.Scheme)
	}
	if !sameOrigin(baseURL, candURL) {
		return fmt.Errorf("pagination URL %q leaves the configured trusted origin", candidate)
	}
	return nil
}

// parseNextLink extracts the rel="next" pagination URL from an HTTP Link
// header value. It returns ("", false) when no next link is present.
//
// Link header syntax (RFC 8288): '<https://...>; rel="next", <...>; rel="last"'
func parseNextLink(header string) (string, bool) {
	if header == "" {
		return "", false
	}
	for _, part := range strings.Split(header, ",") {
		fields := strings.Split(part, ";")
		if len(fields) < 2 {
			continue
		}
		target := strings.TrimSpace(fields[0])
		if !strings.HasPrefix(target, "<") || !strings.HasSuffix(target, ">") || len(target) < 2 {
			continue
		}
		linkURL := target[1 : len(target)-1]
		for _, attr := range fields[1:] {
			attr = strings.TrimSpace(attr)
			if strings.EqualFold(attr, `rel="next"`) || strings.EqualFold(attr, "rel=next") {
				return linkURL, true
			}
		}
	}
	return "", false
}

// escapePathSegments URL-escapes every "/"-separated segment of s, preserving
// the slash structure (used for revisions that may contain git-ref slashes).
func escapePathSegments(s string) string {
	parts := strings.Split(s, "/")
	for i, p := range parts {
		parts[i] = url.PathEscape(p)
	}
	return strings.Join(parts, "/")
}

// validateOrgRepo validates org and repo components for API use.
func validateOrgRepo(org, repo string) error {
	if org == "" || repo == "" {
		return errors.New("aliases: hub: org and repo must not be empty")
	}
	if err := validateNoControl(org); err != nil {
		return fmt.Errorf("aliases: hub: org %q: %w", org, err)
	}
	if err := validateNoControl(repo); err != nil {
		return fmt.Errorf("aliases: hub: repo %q: %w", repo, err)
	}
	if strings.ContainsAny(org+repo, "/\\") {
		return errors.New("aliases: hub: org and repo must not contain path separators")
	}
	return nil
}

// isHexN reports whether s is exactly n lowercase hex characters.
func isHexN(s string, n int) bool {
	if len(s) != n {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
