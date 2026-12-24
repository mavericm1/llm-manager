package router

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func TestIsLoopbackHost(t *testing.T) {
	t.Parallel()
	cases := []struct {
		host string
		want bool
	}{
		{"127.0.0.1", true},
		{"127.1.2.3", true}, // 127.0.0.0/8
		{"::1", true},
		{"[::1]", true},
		{"localhost", true},
		{"LOCALHOST", true},
		{"127.0.0.1:8080", true},
		{"0.0.0.0", false},
		{"", false},
		{"192.168.1.10", false},
		{"10.0.0.1", false},
		{"172.16.0.1", false},
		{"8.8.8.8", false},
		{"example.com", false},
		{"::", false},
	}
	for _, c := range cases {
		if got := IsLoopbackHost(c.host); got != c.want {
			t.Errorf("IsLoopbackHost(%q) = %v, want %v", c.host, got, c.want)
		}
	}
}

func TestValidateBindPolicy(t *testing.T) {
	t.Parallel()
	cases := []struct {
		host    string
		apiKey  string
		wantErr bool
	}{
		{"127.0.0.1", "", false},         // loopback without key: OK
		{"localhost", "", false},         // loopback without key: OK
		{"::1", "", false},               // loopback without key: OK
		{"0.0.0.0", "", true},            // non-loopback without key: REJECTED
		{"0.0.0.0", "   ", true},         // blank key counts as missing
		{"0.0.0.0", "secret-key", false}, // non-loopback with key: OK
		{"192.168.1.10", "", true},       // LAN IP without key: REJECTED
		{"192.168.1.10", "secret-key", false},
		{"example.com", "", true},
	}
	for _, c := range cases {
		err := ValidateBindPolicy(c.host, c.apiKey)
		if c.wantErr && err == nil {
			t.Errorf("ValidateBindPolicy(%q, key=%q) = nil, want error", c.host, c.apiKey)
		}
		if !c.wantErr && err != nil {
			t.Errorf("ValidateBindPolicy(%q, key=%q) = %v, want nil", c.host, c.apiKey, err)
		}
		if c.wantErr && !errors.Is(err, ErrBindPolicyRejected) {
			t.Errorf("ValidateBindPolicy(%q) error = %v, want ErrBindPolicyRejected", c.host, err)
		}
	}
}

func TestNewRouterBindPolicy(t *testing.T) {
	t.Parallel()
	catalog, err := NewCatalog(CatalogEntry{PublicID: "m", Workload: newTestWorkload(t, "m", "m")})
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})

	// Non-loopback without a key is rejected.
	if _, err := NewRouter(Config{Host: "0.0.0.0"}, catalog, loader); err == nil {
		t.Error("NewRouter(0.0.0.0, no key) = nil error, want rejection")
	}
	if _, err := NewRouter(Config{Host: "192.168.1.10"}, catalog, loader); err == nil {
		t.Error("NewRouter(LAN IP, no key) = nil error, want rejection")
	}
	// Non-loopback WITH a key is accepted.
	if _, err := NewRouter(Config{Host: "0.0.0.0", APIKey: "k"}, catalog, loader); err != nil {
		t.Errorf("NewRouter(0.0.0.0, key) = %v, want nil", err)
	}
	// Loopback without a key is accepted.
	if _, err := NewRouter(Config{Host: "127.0.0.1"}, catalog, loader); err != nil {
		t.Errorf("NewRouter(127.0.0.1) = %v, want nil", err)
	}
}

func TestBearerAuthMiddleware(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:    "auth-model",
		Workload:    newTestWorkload(t, "auth-model", "auth-model"),
		Provisioned: true,
	}
	_, srv := testRouter(t, Config{APIKey: "sekret"}, loader, entry)

	// /healthz stays open, independent of auth and cold model state.
	resp, err := srv.Client().Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("GET /healthz (no auth) = %d, want 200: %s", resp.StatusCode, body)
	}

	// /v1/models without a token → 401 OpenAI-shaped.
	resp, err = srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("GET /v1/models (no auth) = %d, want 401", resp.StatusCode)
	}
	env := decodeError(t, body)
	if env.Error.Type != errTypeAuth {
		t.Errorf("error type = %q, want %q", env.Error.Type, errTypeAuth)
	}
	if env.Error.Code == nil || *env.Error.Code != "missing_api_key" {
		t.Errorf("error code = %v, want missing_api_key", env.Error.Code)
	}

	// Wrong token → 401.
	req, err := http.NewRequest(http.MethodGet, srv.URL+"/v1/models", nil)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer wrong-token")
	resp, err = srv.Client().Do(req)
	if err != nil {
		t.Fatalf("GET /v1/models (bad token): %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Errorf("GET /v1/models (bad token) = %d, want 401", resp.StatusCode)
	}
	env = decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "invalid_api_key" {
		t.Errorf("error code = %v, want invalid_api_key", env.Error.Code)
	}

	// Correct token → 200.
	req, err = http.NewRequest(http.MethodGet, srv.URL+"/v1/models", nil)
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer sekret")
	resp, err = srv.Client().Do(req)
	if err != nil {
		t.Fatalf("GET /v1/models (good token): %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("GET /v1/models (good token) = %d, want 200: %s", resp.StatusCode, body)
	}

	// Inference routes are protected too.
	resp, err = srv.Client().Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(chatBody("auth-model", false)))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Errorf("POST /v1/chat/completions (no auth) = %d, want 401: %s", resp.StatusCode, body)
	}
}

func TestNoKeyMeansNoAuth(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:    "open-model",
		Workload:    newTestWorkload(t, "open-model", "open-model"),
		Provisioned: true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("GET /v1/models (no key configured) = %d, want 200: %s", resp.StatusCode, body)
	}
}
