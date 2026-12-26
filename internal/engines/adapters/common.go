package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// ValidateHost rejects empty hosts, whitespace and control characters so a
// host can safely become a single validated argv element (never a shell
// string; ARCHITECTURE.md §7 step 3).
func ValidateHost(host string) error {
	if host == "" {
		return errors.New("host is empty")
	}
	for i := 0; i < len(host); i++ {
		if host[i] <= 0x20 || host[i] == 0x7f {
			return fmt.Errorf("host %q contains whitespace or control characters", host)
		}
	}
	return nil
}

// SanitizedEnv builds the explicit minimal environment for an engine child
// process (ARCHITECTURE.md §7 step 3: "Sanitize inherited environment,
// especially loader overrides and tokens"). Only extra caller-supplied
// KEY=VALUE pairs plus HOME and TMPDIR (when set and non-empty) are included;
// LD_*, HF_TOKEN, bearer keys and all other inherited variables never leak.
func SanitizedEnv(extra ...string) []string {
	env := make([]string, 0, len(extra)+2)
	env = append(env, extra...)
	for _, key := range []string{"HOME", "TMPDIR"} {
		if v, ok := os.LookupEnv(key); ok && v != "" {
			env = append(env, key+"="+v)
		}
	}
	return env
}

const (
	// MaxHealthBodyBytes bounds engine health-probe body reads (64 KiB).
	MaxHealthBodyBytes = 64 << 10
	// MaxStderrTailBytes bounds the stderr tail kept by ParseError.
	MaxStderrTailBytes = 64 << 10
	// MaxMessageBytes bounds body excerpts embedded in HealthResult messages.
	MaxMessageBytes = 256
)

var (
	defaultHTTPClient = &http.Client{Timeout: 5 * time.Second}
	noRedirectPolicy  = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}
	defaultHealthClient = &http.Client{
		Timeout:       5 * time.Second,
		CheckRedirect: noRedirectPolicy,
	}
)

// DefaultHTTPClient returns a 5-second HTTP client for adapter health probes.
func DefaultHTTPClient(client *http.Client) *http.Client {
	if client != nil {
		return client
	}
	return defaultHTTPClient
}

// RegisterAdapter validates non-nil receiver/registry and registers a.
func RegisterAdapter(label string, a Adapter, r *Registry) error {
	if a == nil {
		return fmt.Errorf("%s adapter: cannot register a nil adapter", label)
	}
	if r == nil {
		return fmt.Errorf("%s adapter: cannot register into a nil registry", label)
	}
	return r.Register(a)
}

// ValidatePublicModelID rejects ASCII control characters in public model IDs.
func ValidatePublicModelID(id string) error {
	for i := 0; i < len(id); i++ {
		if id[i] < 0x20 || id[i] == 0x7f {
			return fmt.Errorf("public_model_id %q contains control characters", id)
		}
	}
	return nil
}

// SnapshotDir returns the local safetensors snapshot directory containing
// config.json.
func SnapshotDir(w Workload) (string, error) {
	for _, m := range w.Members {
		if m.Role == RoleConfig && filepath.Base(m.RelativePath) == "config.json" {
			return filepath.Dir(m.AbsPath), nil
		}
	}
	return "", fmt.Errorf("workload %q: safetensors workload has no config.json member", w.ID)
}

// BoundedText truncates s to at most max bytes for one-line diagnostics.
func BoundedText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}

// ErrorPattern is one ordered ParseError classification rule: the first rule
// whose marker occurs in the lowercased stderr tail wins.
type ErrorPattern struct {
	Class   ErrorClass
	Summary string
	Markers []string
}

// ClassifyStderr classifies a bounded stderr tail against ordered patterns.
// Only ErrClassAddressInUse is retryable.
func ClassifyStderr(stderrTail string, patterns []ErrorPattern) ClassifiedError {
	tail := stderrTail
	if len(tail) > MaxStderrTailBytes {
		tail = tail[len(tail)-MaxStderrTailBytes:]
	}
	lower := strings.ToLower(tail)
	for _, p := range patterns {
		for _, marker := range p.Markers {
			if strings.Contains(lower, marker) {
				return ClassifiedError{
					Class:      p.Class,
					Summary:    p.Summary,
					Retryable:  p.Class == ErrClassAddressInUse,
					StderrTail: tail,
				}
			}
		}
	}
	return ClassifiedError{
		Class:      ErrClassUnknown,
		Summary:    "unclassified engine failure",
		StderrTail: tail,
	}
}

// ProbeHealth GETs <endpoint><path> with a bounded body read and no redirects,
// classifying dial errors as HealthLoading, canceled contexts as HealthFailed,
// HTTP 200 via onOK (default: HealthReady), HTTP 503 via onUnavailable
// (default: HealthLoading), and any other status as HealthFailed.
func ProbeHealth(
	ctx context.Context,
	baseClient *http.Client,
	endpoint, path string,
	onOK func(body []byte, text string) HealthResult,
	onUnavailable func(body []byte, text string) HealthResult,
) HealthResult {
	if err := ctx.Err(); err != nil {
		return HealthResult{
			State:   HealthFailed,
			Message: "health probe canceled: " + err.Error(),
			Err:     err,
		}
	}
	url := strings.TrimSuffix(endpoint, "/") + path
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return HealthResult{
			State:   HealthFailed,
			Message: "invalid health endpoint " + strconv.Quote(endpoint) + ": " + err.Error(),
			Err:     err,
		}
	}
	var client *http.Client
	if baseClient == nil || baseClient == defaultHTTPClient {
		client = defaultHealthClient
	} else {
		cp := *baseClient
		cp.CheckRedirect = noRedirectPolicy
		client = &cp
	}
	resp, err := client.Do(req)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return HealthResult{
				State:   HealthFailed,
				Message: "health probe canceled: " + ctxErr.Error(),
				Err:     ctxErr,
			}
		}
		var opErr *net.OpError
		if errors.As(err, &opErr) && opErr.Op == "dial" {
			return HealthResult{
				State:   HealthLoading,
				Message: "engine is still binding its socket: " + err.Error(),
				Err:     err,
			}
		}
		return HealthResult{
			State:   HealthFailed,
			Message: "health probe failed: " + err.Error(),
			Err:     err,
		}
	}
	defer func() { _ = resp.Body.Close() }()

	body, readErr := io.ReadAll(io.LimitReader(resp.Body, MaxHealthBodyBytes))
	text := strings.TrimSpace(string(body))

	switch resp.StatusCode {
	case http.StatusOK:
		if readErr != nil {
			return HealthResult{
				State:      HealthFailed,
				Message:    "health probe: unreadable response body: " + readErr.Error(),
				StatusCode: resp.StatusCode,
				Err:        readErr,
			}
		}
		if onOK != nil {
			return onOK(body, text)
		}
		msg := "engine is ready"
		if text != "" {
			msg = BoundedText(text, MaxMessageBytes)
		}
		return HealthResult{State: HealthReady, Message: msg, StatusCode: resp.StatusCode}
	case http.StatusServiceUnavailable:
		if onUnavailable != nil {
			return onUnavailable(body, text)
		}
		msg := "engine is loading"
		if text != "" {
			msg = BoundedText(text, MaxMessageBytes)
		}
		return HealthResult{State: HealthLoading, Message: msg, StatusCode: resp.StatusCode}
	default:
		return HealthResult{
			State:      HealthFailed,
			Message:    fmt.Sprintf("health probe returned %d: %s", resp.StatusCode, BoundedText(text, MaxMessageBytes)),
			StatusCode: resp.StatusCode,
		}
	}
}

type llamaHealthBody struct {
	Status string `json:"status"`
	Error  *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

// ProbeLlamaHealth probes a llama.cpp-compatible /health JSON endpoint.
// When allowNoSlot is true (ik_llama.cpp), HTTP 200 {"status":"no slot available"}
// maps to HealthReady (busy, not failed).
func ProbeLlamaHealth(ctx context.Context, client *http.Client, endpoint string, allowNoSlot bool) HealthResult {
	onOK := func(body []byte, text string) HealthResult {
		if text == "" {
			return HealthResult{State: HealthReady, Message: "engine is ready", StatusCode: http.StatusOK}
		}
		var hb llamaHealthBody
		if err := json.Unmarshal(body, &hb); err != nil {
			return HealthResult{
				State:      HealthFailed,
				Message:    "malformed health response: " + err.Error() + ": " + BoundedText(text, MaxMessageBytes),
				StatusCode: http.StatusOK,
				Err:        err,
			}
		}
		switch {
		case hb.Status == "ok":
			return HealthResult{State: HealthReady, Message: BoundedText(text, MaxMessageBytes), StatusCode: http.StatusOK}
		case allowNoSlot && hb.Status == "no slot available":
			return HealthResult{
				State:      HealthReady,
				Message:    "engine is ready (all request slots busy): " + BoundedText(text, MaxMessageBytes),
				StatusCode: http.StatusOK,
			}
		default:
			return HealthResult{
				State:      HealthFailed,
				Message:    fmt.Sprintf("unexpected health status %q", BoundedText(hb.Status, 100)),
				StatusCode: http.StatusOK,
			}
		}
	}
	on503 := func(body []byte, text string) HealthResult {
		msg := "engine is loading"
		var hb llamaHealthBody
		switch {
		case json.Unmarshal(body, &hb) == nil:
			switch {
			case hb.Error != nil && hb.Error.Message != "":
				msg = BoundedText(hb.Error.Message, MaxMessageBytes)
			case hb.Status != "":
				msg = BoundedText(hb.Status, MaxMessageBytes)
			}
		case text != "":
			msg = BoundedText(text, MaxMessageBytes)
		}
		return HealthResult{State: HealthLoading, Message: msg, StatusCode: http.StatusServiceUnavailable}
	}
	return ProbeHealth(ctx, client, endpoint, "/health", onOK, on503)
}
