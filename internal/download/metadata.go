package download

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
)

// RemoteMetadata is the trusted size/digest metadata discovered for one
// remote object (ARCHITECTURE.md §3: "Resolve sizes and expected digests from
// Hub LFS metadata, including X-Linked-Size and X-Linked-Etag where
// available").
type RemoteMetadata struct {
	// SHA256 is a 64-character lowercase hex SHA-256, or "" when no trusted
	// SHA-256 is available. A Git blob OID (40 hex) or a generic HTTP ETag
	// is NOT a SHA-256 and never populates this field — an untrusted value
	// leaves it empty rather than returning a bogus digest.
	SHA256 string
	// Size is the object size in bytes, or -1 when unknown.
	Size int64
}

// ProbeMetadata issues a HEAD request to the pinned origin URL rawURL and
// resolves the remote object's size and, when available, its trusted SHA-256.
//
// It inspects the origin's redirect response headers X-Linked-Size and
// X-Linked-Etag before following a cross-origin redirect (the Hub attaches
// LFS metadata to the 302 it issues for /resolve/ URLs). When the redirect
// already carries both values, no CDN request is made at all. Otherwise the
// redirect is followed manually — with the bearer token attached ONLY to the
// trusted origin and explicitly deleted on any cross-origin hop — and the
// final response's Content-Length and ETag are inspected.
//
// Digest values are normalized (quoted "<hex>" and weak W/"<hex>" forms are
// accepted); a value that is not exactly a 64-character lowercase hex
// SHA-256 is rejected, leaving SHA256 empty.
func (c *Client) ProbeMetadata(ctx context.Context, rawURL string) (RemoteMetadata, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return RemoteMetadata{}, fmt.Errorf("download: invalid URL %s", RedactURL(rawURL))
	}
	if err := c.validateURL(u); err != nil {
		return RemoteMetadata{}, err
	}
	trusted, err := c.trustedOriginFor(u)
	if err != nil {
		return RemoteMetadata{}, err
	}

	base := c.HTTPClient
	if base == nil {
		base = &http.Client{}
	}

	meta := RemoteMetadata{Size: -1}
	var linkedSHA256 string
	var linkedSize int64
	var haveLinkedSize bool
	current := u
	for hop := 0; hop <= maxRedirects; hop++ {
		if err := ctx.Err(); err != nil {
			return RemoteMetadata{}, err
		}
		req, rerr := http.NewRequestWithContext(ctx, http.MethodHead, current.String(), nil)
		if rerr != nil {
			return RemoteMetadata{}, fmt.Errorf("download: build HEAD request: %w", rerr)
		}
		if c.Token != "" && origin(current) == trusted {
			req.Header.Set("Authorization", "Bearer "+c.Token)
		}
		// Never let the transport follow redirects implicitly: inspect each
		// hop's headers ourselves so LFS metadata on the origin's 302 is
		// seen and the token can never leak cross-origin.
		probeClient := *base
		probeClient.CheckRedirect = func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		}
		resp, derr := probeClient.Do(req)
		if derr != nil {
			return RemoteMetadata{}, fmt.Errorf("download: HEAD %s: %w", RedactURL(rawURL), redactURLError(derr))
		}

		linkedETag := normalizeSHA256Value(resp.Header.Get("X-Linked-Etag"))
		size, sizeOK := parseLinkedSize(resp.Header.Get("X-Linked-Size"))
		code := resp.StatusCode

		switch {
		case code >= 300 && code < 400:
			// Inspect the redirect's LFS headers before following it. When
			// both values are already present there is no need to touch the
			// (possibly credential-bearing) CDN origin.
			if linkedETag != "" && sizeOK {
				_ = resp.Body.Close()
				return RemoteMetadata{SHA256: linkedETag, Size: size}, nil
			}
			if linkedETag != "" && linkedSHA256 == "" {
				linkedSHA256 = linkedETag
			}
			if sizeOK && !haveLinkedSize {
				linkedSize, haveLinkedSize = size, true
			}
			loc := resp.Header.Get("Location")
			_ = resp.Body.Close()
			if loc == "" {
				return RemoteMetadata{}, fmt.Errorf("download: probe %s: redirect %d without Location", RedactURL(rawURL), code)
			}
			next, nerr := current.Parse(loc)
			if nerr != nil {
				return RemoteMetadata{}, fmt.Errorf("download: probe %s: invalid Location header", RedactURL(rawURL))
			}
			if verr := c.validateURL(next); verr != nil {
				return RemoteMetadata{}, verr
			}
			current = next
		case code >= 200 && code < 300:
			if linkedETag != "" {
				meta.SHA256 = linkedETag
			} else if linkedSHA256 != "" {
				meta.SHA256 = linkedSHA256
			}
			if sizeOK {
				meta.Size = size
			} else if haveLinkedSize {
				meta.Size = linkedSize
			}
			if meta.Size < 0 && resp.ContentLength > 0 {
				meta.Size = resp.ContentLength
			}
			if meta.SHA256 == "" {
				// A generic ETag is only usable when it is exactly a
				// 64-hex lowercase SHA-256; otherwise it stays empty.
				if d := normalizeSHA256Value(resp.Header.Get("ETag")); d != "" {
					meta.SHA256 = d
				}
			}
			_ = resp.Body.Close()
			return meta, nil
		default:
			_ = resp.Body.Close()
			return RemoteMetadata{}, fmt.Errorf("download: probe %s: unexpected status %d", RedactURL(rawURL), code)
		}
	}
	return RemoteMetadata{}, fmt.Errorf("download: probe %s: too many redirects (> %d)", RedactURL(rawURL), maxRedirects)
}

// normalizeSHA256Value normalizes a quoted or weak ETag-style header value
// ("\"<hex>\"", W/"<hex>\"", or bare "<hex>") and returns it only when it is
// exactly a 64-character lowercase hex SHA-256. Anything else — including a
// 40-character Git blob OID or a generic short ETag — yields "".
func normalizeSHA256Value(v string) string {
	v = strings.TrimSpace(v)
	v = strings.TrimPrefix(v, "W/")
	v = strings.TrimPrefix(v, "w/")
	v = strings.Trim(v, `"`)
	if isHexN(v, 64) {
		return v
	}
	return ""
}

// parseLinkedSize parses an X-Linked-Size header value; ok is false when the
// value is absent, malformed or negative.
func parseLinkedSize(v string) (int64, bool) {
	v = strings.TrimSpace(v)
	if v == "" {
		return 0, false
	}
	n, err := strconv.ParseInt(v, 10, 64)
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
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
