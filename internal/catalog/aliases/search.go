package aliases

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"strconv"
	"strings"
)

// Hugging Face model search (manager-assigned workstream: HF model search &
// quant browser). SearchModels queries the Hub model listing API
// "<base>/api/models" with the same origin-safe token policy and bounded
// body read as every other Hub call (HubClient.getRaw): the HF_TOKEN is
// attached only to the configured trusted origin, cross-origin redirects
// strip the Authorization header, and tokens / signed URLs are never
// embedded in error messages.
//
// This file is stdlib-only: zero new Go dependencies.

// Search format filters accepted by SearchOptions.Format.
const (
	// SearchFormatGGUF restricts the search to GGUF repositories
	// (Hub query "filter=gguf"); it is the default format.
	SearchFormatGGUF = "gguf"
	// SearchFormatSafetensors restricts the search to safetensors
	// repositories (Hub query "filter=safetensors").
	SearchFormatSafetensors = "safetensors"
	// SearchFormatAll applies no format filter.
	SearchFormatAll = "all"
)

// SearchResult.Format values derived from the repository tags: a repository
// tagged "gguf" and/or "safetensors"; "mixed" when both tags are present and
// "unknown" when neither is.
const (
	SearchFormatMixed   = "mixed"
	SearchFormatUnknown = "unknown"
)

// Search sort keys accepted by SearchOptions.Sort, mapped onto the Hub API
// sort parameters ("trending" is the friendly name for "trendingScore").
const (
	SearchSortDownloads    = "downloads"
	SearchSortLikes        = "likes"
	SearchSortTrending     = "trending"
	SearchSortLastModified = "lastModified"
)

// searchSortParams maps the user-facing sort keys onto Hub API sort values.
var searchSortParams = map[string]string{
	SearchSortDownloads:    "downloads",
	SearchSortLikes:        "likes",
	SearchSortTrending:     "trendingScore",
	SearchSortLastModified: "lastModified",
}

const (
	// SearchDefaultLimit is the result count used when SearchOptions.Limit
	// is unset (0).
	SearchDefaultLimit = 15
	// SearchMaxLimit is the largest accepted result count; anything larger
	// is rejected (the Hub listing is bounded, never paginated open-ended).
	SearchMaxLimit = 100
)

// searchExpandFields lists the Hub API "expand[]" fields SearchModels
// requests so gated state and last-modified timestamps are present without
// the full siblings payload of "full=true".
var searchExpandFields = []string{"downloads", "likes", "tags", "gated", "lastModified"}

// ErrInvalidSearchOptions marks a SearchOptions value that is not usable:
// an empty query, an unknown format or sort key, or a limit outside
// [1, SearchMaxLimit] (limit 0 means "unset" and selects SearchDefaultLimit).
var ErrInvalidSearchOptions = errors.New("aliases: invalid search options")

// SearchOptions controls one Hub model search.
type SearchOptions struct {
	// Query is the free-text search term; it must not be empty.
	Query string
	// Format selects the format filter: "gguf" (default), "safetensors"
	// or "all". Any other value is rejected.
	Format string
	// Limit is the maximum result count. 0 selects SearchDefaultLimit (15);
	// values < 1 or > SearchMaxLimit (100) are rejected.
	Limit int
	// Sort selects the ordering: "downloads" (default), "likes", "trending"
	// or "lastModified". Any other value is rejected.
	Sort string
}

// SearchResult is one Hugging Face model repository returned by a search.
type SearchResult struct {
	// ID is the repository identifier "<org>/<repo>".
	ID string `json:"id"`
	// CanonicalRef is the first-class reference form "hf:<org>/<repo>".
	CanonicalRef string `json:"canonical_ref"`
	// Downloads is the Hub-reported download count.
	Downloads int64 `json:"downloads"`
	// Likes is the Hub-reported like count.
	Likes int64 `json:"likes"`
	// Tags is the Hub-reported tag list, verbatim.
	Tags []string `json:"tags"`
	// Format is the detected repository format: "gguf", "safetensors",
	// "mixed" (both tags) or "unknown" (neither tag).
	Format string `json:"format"`
	// Gated reports whether the repository is gated.
	Gated bool `json:"gated"`
	// GatedMode is the gating mode for gated repositories: "" (plain
	// gating), "auto" or "manual".
	GatedMode string `json:"gated_mode,omitempty"`
	// LastModified is the Hub-reported last-modified timestamp, verbatim
	// ("" when the Hub does not report one).
	LastModified string `json:"last_modified,omitempty"`
}

// SearchModels queries the Hub model listing API for repositories matching
// opts.Query and returns the bounded result list.
//
// The request is "<base>/api/models?search=<escaped>&limit=<n>&sort=<sort>
// &direction=-1", adding "filter=gguf" / "filter=safetensors" for the
// matching format filters and "expand[]" fields so the gated state and
// last-modified timestamp are present. "trending" maps to the Hub API sort
// value "trendingScore". The request reuses HubClient's origin-safe token
// handling and 16 MiB bounded body read; the token is never logged and no
// signed URL can appear in an error message.
func (h *HubClient) SearchModels(ctx context.Context, opts SearchOptions) ([]SearchResult, error) {
	query, limit, format, sortParam, err := normalizeSearchOptions(opts)
	if err != nil {
		return nil, err
	}
	params := url.Values{}
	params.Set("search", query)
	params.Set("limit", strconv.Itoa(limit))
	params.Set("sort", sortParam)
	params.Set("direction", "-1")
	if format != SearchFormatAll {
		params.Set("filter", format)
	}
	for _, field := range searchExpandFields {
		params.Add("expand[]", field)
	}
	u := h.baseURL() + "/api/models?" + params.Encode()

	var raw []rawSearchModel
	if err := h.getJSON(ctx, u, &raw); err != nil {
		return nil, fmt.Errorf("aliases: hub: search %q: %w", query, err)
	}
	results := make([]SearchResult, 0, len(raw))
	for _, m := range raw {
		r, err := m.toSearchResult()
		if err != nil {
			return nil, fmt.Errorf("aliases: hub: search %q: %w", query, err)
		}
		results = append(results, r)
	}
	return results, nil
}

// normalizeSearchOptions validates SearchOptions and returns the effective
// (query, limit, format, Hub sort parameter) tuple.
func normalizeSearchOptions(opts SearchOptions) (query string, limit int, format, sortParam string, err error) {
	query = strings.TrimSpace(opts.Query)
	if query == "" {
		return "", 0, "", "", fmt.Errorf("%w: query must not be empty", ErrInvalidSearchOptions)
	}
	format = opts.Format
	if format == "" {
		format = SearchFormatGGUF
	}
	switch format {
	case SearchFormatGGUF, SearchFormatSafetensors, SearchFormatAll:
	default:
		return "", 0, "", "", fmt.Errorf("%w: format %q, want %q, %q or %q",
			ErrInvalidSearchOptions, opts.Format, SearchFormatGGUF, SearchFormatSafetensors, SearchFormatAll)
	}
	limit = opts.Limit
	if limit == 0 {
		limit = SearchDefaultLimit
	}
	if limit < 1 || limit > SearchMaxLimit {
		return "", 0, "", "", fmt.Errorf("%w: limit %d, want 1..%d (0 selects the default %d)",
			ErrInvalidSearchOptions, limit, SearchMaxLimit, SearchDefaultLimit)
	}
	sortKey := opts.Sort
	if sortKey == "" {
		sortKey = SearchSortDownloads
	}
	sortParam, ok := searchSortParams[sortKey]
	if !ok {
		return "", 0, "", "", fmt.Errorf("%w: sort %q, want %q, %q, %q or %q",
			ErrInvalidSearchOptions, opts.Sort,
			SearchSortDownloads, SearchSortLikes, SearchSortTrending, SearchSortLastModified)
	}
	return query, limit, format, sortParam, nil
}

// rawSearchModel is the wire shape of one Hub model listing entry. Unknown
// fields are ignored (the external API may evolve); "gated" is polymorphic
// (false / true / "auto" / "manual" or absent) and decoded by rawGated.
type rawSearchModel struct {
	ID           string   `json:"id"`
	Downloads    int64    `json:"downloads"`
	Likes        int64    `json:"likes"`
	Tags         []string `json:"tags"`
	Gated        rawGated `json:"gated"`
	LastModified string   `json:"lastModified"`
}

// rawGated decodes the Hub's polymorphic "gated" JSON field without ever
// crashing on a real response: false / null → not gated, true → gated
// (plain), "auto" / "manual" → gated with the matching mode. Any other
// value fails loudly instead of being guessed.
type rawGated struct {
	gated bool
	mode  string
}

// UnmarshalJSON implements json.Unmarshaler for the polymorphic gated field.
func (g *rawGated) UnmarshalJSON(data []byte) error {
	switch s := strings.TrimSpace(string(data)); s {
	case "false", "null":
		g.gated, g.mode = false, ""
	case "true":
		g.gated, g.mode = true, ""
	case `"auto"`:
		g.gated, g.mode = true, "auto"
	case `"manual"`:
		g.gated, g.mode = true, "manual"
	default:
		return fmt.Errorf("gated: unrecognized value %s (want false, true, \"auto\" or \"manual\")", s)
	}
	return nil
}

// toSearchResult validates the wire entry and converts it into a
// SearchResult with the canonical reference and the tag-derived format.
func (m rawSearchModel) toSearchResult() (SearchResult, error) {
	i := strings.Index(m.ID, "/")
	if i <= 0 {
		return SearchResult{}, fmt.Errorf("model id %q is not a single \"<org>/<repo>\" segment pair", m.ID)
	}
	org, repo := m.ID[:i], m.ID[i+1:]
	if strings.Contains(repo, "/") {
		return SearchResult{}, fmt.Errorf("model id %q is not a single \"<org>/<repo>\" segment pair", m.ID)
	}
	if err := validateOrgRepo(org, repo); err != nil {
		return SearchResult{}, fmt.Errorf("model id %q: %w", m.ID, err)
	}
	return SearchResult{
		ID:           m.ID,
		CanonicalRef: RefPrefix + m.ID,
		Downloads:    m.Downloads,
		Likes:        m.Likes,
		Tags:         m.Tags,
		Format:       detectResultFormat(m.Tags),
		Gated:        m.Gated.gated,
		GatedMode:    m.Gated.mode,
		LastModified: m.LastModified,
	}, nil
}

// detectResultFormat derives the repository format from its tags: exact
// "gguf" / "safetensors" tags (case-insensitive), "mixed" when both are
// present, "unknown" when neither is.
func detectResultFormat(tags []string) string {
	hasGGUF, hasSafetensors := false, false
	for _, t := range tags {
		switch strings.ToLower(strings.TrimSpace(t)) {
		case SearchFormatGGUF:
			hasGGUF = true
		case SearchFormatSafetensors:
			hasSafetensors = true
		}
	}
	switch {
	case hasGGUF && hasSafetensors:
		return SearchFormatMixed
	case hasGGUF:
		return SearchFormatGGUF
	case hasSafetensors:
		return SearchFormatSafetensors
	default:
		return SearchFormatUnknown
	}
}
