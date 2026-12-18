package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

// waitForServeURL polls the captured stdout until serve prints its listening
// address, returning the base URL (e.g. "http://127.0.0.1:54321").
func waitForServeURL(t *testing.T, app *App, timeout time.Duration) string {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		out := app.Stdout.(*safeBuffer).String()
		if i := strings.Index(out, "on http://"); i >= 0 {
			rest := out[i+len("on http://"):]
			if j := strings.IndexAny(rest, " \n"); j >= 0 {
				rest = rest[:j]
			}
			rest = strings.TrimSpace(rest)
			if rest != "" {
				return "http://" + rest
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("serve did not print a listening address within %s; stdout:\n%s", timeout, app.Stdout.(*safeBuffer).String())
	return ""
}

// startServe runs `serve` in a goroutine with a cancellable context and
// returns the base URL plus a cancel function.
func startServe(t *testing.T, app *App, args ...string) (baseURL string, cancel context.CancelFunc) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	app.ctxOverride = ctx
	done := make(chan int, 1)
	go func() {
		done <- dispatchCLI(app, append([]string{"serve"}, args...)...)
	}()
	baseURL = waitForServeURL(t, app, 15*time.Second)
	t.Cleanup(func() {
		cancel()
		select {
		case code := <-done:
			if code != 0 {
				t.Errorf("serve exited with code %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
			}
		case <-time.After(20 * time.Second):
			t.Errorf("serve did not shut down within 20s")
		}
	})
	return baseURL, cancel
}

// TestServeRejectsNonLoopbackWithoutKey verifies the bind policy: a
// non-loopback host without a bearer API key is refused BEFORE binding.
func TestServeRejectsNonLoopbackWithoutKey(t *testing.T) {
	app := newTestApp(t)
	// Ensure no API key is resolvable from the environment.
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	code := dispatchCLI(app, "serve", "--host", "0.0.0.0", "--port", "0")
	if code == 0 {
		t.Fatalf("serve on 0.0.0.0 without an API key = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "bind policy") &&
		!strings.Contains(app.Stderr.(*safeBuffer).String(), "API key") {
		t.Fatalf("expected a bind-policy error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestServeLoopbackWithoutKeyAllowed verifies loopback binds are allowed
// without an API key (the documented default).
func TestServeLoopbackWithoutKeyAllowed(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")

	resp, err := http.Get(baseURL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /healthz = %d, want 200", resp.StatusCode)
	}
}

// TestServeUnprovisionedEntryIs503 verifies a catalog entry whose model is
// not provisioned stays registered (visible on /v1/models) and answers
// inference with an actionable 503 — the router never downloads.
func TestServeUnprovisionedEntryIs503(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	// Register a catalog entry for a model that is NOT present locally.
	if code := dispatchCLI(app, "catalog", "add", "--quant", "q4_k_m", "missing:model", "hf:org/does-not-exist"); code != 0 {
		t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")

	// /v1/models lists the entry (status missing/failed, never downloaded).
	resp, err := http.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d, want 200: %s", resp.StatusCode, body)
	}
	var models struct {
		Data []struct {
			ID     string `json:"id"`
			Status string `json:"status"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &models); err != nil {
		t.Fatalf("parse /v1/models: %v\nbody: %s", err, body)
	}
	found := false
	for _, m := range models.Data {
		if m.ID == "missing:model" {
			found = true
		}
	}
	if !found {
		t.Fatalf("catalog entry missing from /v1/models: %s", body)
	}

	// Inference on the unprovisioned entry answers 503 (never downloads).
	resp2, err := http.Post(baseURL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"missing:model","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("unprovisioned inference = %d, want 503: %s", resp2.StatusCode, body2)
	}
}

// TestServeUnknownModelIs404 verifies an unknown model ID answers 404 with
// zero loader invocation.
func TestServeUnknownModelIs404(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")

	resp, err := http.Post(baseURL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"nope:nope","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("unknown model = %d, want 404: %s", resp.StatusCode, body)
	}
}

// TestServeMaxLoadedAndPlacementPolicyFlags verifies the workstream 3E CLI
// surface: --max-loaded validates (>= 1, negative rejected before anything
// else runs), --placement-policy validates its enum, and a valid multi-model
// configuration (--max-loaded 2 --placement-policy tensor-split) starts
// cleanly with the probed resource ledger wired into the router.
func TestServeMaxLoadedAndPlacementPolicyFlags(t *testing.T) {
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	// Negative --max-loaded is rejected.
	app := newTestApp(t)
	if code := dispatchCLI(app, "serve", "--max-loaded", "-1", "--port", "0"); code == 0 {
		t.Fatalf("serve --max-loaded -1 = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "max-loaded") {
		t.Fatalf("expected a --max-loaded error, got: %s", app.Stderr.(*safeBuffer).String())
	}

	// Unknown placement policies are rejected.
	app2 := newTestApp(t)
	if code := dispatchCLI(app2, "serve", "--placement-policy", "bogus", "--port", "0"); code == 0 {
		t.Fatalf("serve --placement-policy bogus = 0, want non-zero")
	}
	if !strings.Contains(app2.Stderr.(*safeBuffer).String(), "placement-policy") {
		t.Fatalf("expected a --placement-policy error, got: %s", app2.Stderr.(*safeBuffer).String())
	}

	// A valid multi-model configuration starts and serves.
	app3 := newTestApp(t)
	baseURL, _ := startServe(t, app3, "--host", "127.0.0.1", "--port", "0",
		"--max-loaded", "2", "--placement-policy", "tensor-split")
	if !strings.Contains(app3.Stdout.(*safeBuffer).String(), "max-loaded 2") {
		t.Errorf("expected the multi-model residency startup line, got: %s", app3.Stdout.(*safeBuffer).String())
	}
	resp, err := http.Get(baseURL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /healthz = %d, want 200: %s", resp.StatusCode, body)
	}
}
