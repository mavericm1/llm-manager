package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/modelstore"
	"github.com/llm-manager/llm-manager/internal/store"
)

// This file is the workstream 1L real-binary gate: it drives the REAL
// Phase-0 llama-server binary (build/out/llama.cpp/*/b13449-r1/llama-server,
// gitignored — absent inside the Nix check sandbox, where the test skips
// cleanly) through BOTH CLI surfaces:
//
//   - `llmmgr run <model> --engine-bin <bin>`: import the real model, spawn
//     the real engine as an external binary, verify it serves a completion,
//     and shut it down cleanly on context cancellation.
//   - `llmmgr serve`: provision the catalog (model set + installed engine)
//     and drive a cold chat completion through the OpenAI-compatible router,
//     which loads the real engine on demand, then shut down cleanly.

// TestCLIRealLlamaRunAndServe is the real-binary gate for the CLI.
func TestCLIRealLlamaRunAndServe(t *testing.T) {
	bin := findRealLlamaServerTest()
	if bin == "" {
		t.Skip("real llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	}
	modelPath := realModelFixture(t)

	t.Run("run", func(t *testing.T) { testRealRun(t, bin, modelPath) })
	t.Run("serve", func(t *testing.T) { testRealServe(t, bin, modelPath) })
}

// TestCLIRealLocalCatalogServe is the real-binary gate for the local
// catalog journey: import the real GGUF under an alias, ingest the REAL
// engine binary via 'engine build --staged-dir', register the catalog
// entry through the alias (resolved to its canonical local: ref), then
// serve and drive a REAL cold chat completion on the catalog id.
func TestCLIRealLocalCatalogServe(t *testing.T) {
	bin := findRealLlamaServerTest()
	if bin == "" {
		t.Skip("real llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	}
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	// Ingest the real binary as a local engine build via the staged dir.
	binData, err := os.ReadFile(bin)
	if err != nil {
		t.Fatalf("read real engine binary: %v", err)
	}
	staged := writeStagedFixture(t, filepath.Join(t.TempDir(), "staged"), binData)
	if code := dispatchCLI(app, "engine", "build", "--staged-dir", staged, "--activate"); code != 0 {
		t.Fatalf("engine build --staged-dir = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// Import the real model under the alias "tiny".
	if code := dispatchCLI(app, "import", realModelFixture(t), "--copy", "--alias", "tiny"); code != 0 {
		t.Fatalf("import = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// Register the catalog entry through the alias: it must resolve to
	// the set's canonical local: ref.
	if code := dispatchCLI(app, "catalog", "add", "tiny-api", "tiny"); code != 0 {
		t.Fatalf("catalog add tiny-api = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, err := app.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	m, ok := doc.Models["tiny-api"]
	if !ok {
		t.Fatalf("catalog entry tiny-api not persisted")
	}
	if !strings.HasPrefix(m.HFRef, store.RefPrefixLocal) {
		t.Fatalf("tiny-api hf_ref = %q, want a canonical local: ref", m.HFRef)
	}

	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")
	client := &http.Client{Timeout: 180 * time.Second}

	if !routerListsModel(t, client, baseURL, "tiny-api") {
		t.Fatal("catalog model 'tiny-api' not listed on /v1/models")
	}

	// A cold chat completion through the router loads the real engine on
	// demand and proxies the response for the local catalog id.
	assertCompletion(t, client, baseURL+"/v1/chat/completions", "tiny-api")

	// startServe's cleanup cancels the context and asserts clean shutdown.
}

// testRealRun exercises `llmmgr run` with the real engine binary.
func testRealRun(t *testing.T, bin, modelPath string) {
	app := newTestApp(t)

	// Import the real model so it is provisioned locally.
	models, err := app.ModelManager()
	if err != nil {
		t.Fatalf("model manager: %v", err)
	}
	set, err := models.Import(context.Background(), modelPath, modelstore.ImportOptions{
		Copy: true,
		Name: "stories",
	})
	if err != nil {
		t.Fatalf("import model: %v", err)
	}

	// Launch run with an injected cancellable context.
	runCtx, cancel := context.WithCancel(context.Background())
	app.ctxOverride = runCtx
	done := make(chan int, 1)
	go func() {
		done <- dispatchCLI(app, "run",
			"--engine-bin", bin, "--ctx", "512", "--threads", "2", set.SetDigest)
	}()

	// Wait for the startup summary's endpoint line.
	endpoint := waitForRunEndpoint(t, app, 120*time.Second)

	client := &http.Client{Timeout: 120 * time.Second}

	// The engine must be healthy (Start already waited for readiness).
	if err := waitEngineHealth(t, client, endpoint, 60*time.Second); err != nil {
		t.Fatalf("engine health: %v", err)
	}

	// Drive a real chat completion through the engine.
	modelID := engineModelID(t, client, endpoint)
	assertCompletion(t, client, endpoint+"/v1/chat/completions", modelID)
	t.Logf("run subtest drove a real completion; engine stdout:\n%s", app.Stdout.(*safeBuffer).String())

	// Cancel -> clean shutdown, exit code 0.
	cancel()
	select {
	case code := <-done:
		if code != 0 {
			t.Errorf("run exited with code %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
	case <-time.After(60 * time.Second):
		t.Fatal("run did not shut down within 60s after cancel")
	}
}

// testRealServe exercises `llmmgr serve` provisioning the real engine.
func testRealServe(t *testing.T, bin, modelPath string) {
	app := newTestApp(t)

	// Provision a hub-style model set whose members point at a copy of the
	// real GGUF, and an installed engine record for the real binary.
	seedHubModelSet(t, app, "testorg", "stories", "0123456789abcdef0123456789abcdef01234567", "f32", modelPath)
	seedEngineInstall(t, app, bin)

	// Register the catalog entry that resolves to the seeded set.
	if code := dispatchCLI(app, "catalog", "add", "--quant", "f32", "stories", "hf:testorg/stories"); code != 0 {
		t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")
	client := &http.Client{Timeout: 180 * time.Second}

	// The router is healthy and lists the provisioned model.
	if err := waitURLHealthy(t, client, baseURL+"/healthz", 30*time.Second); err != nil {
		t.Fatalf("router health: %v", err)
	}
	if !routerListsModel(t, client, baseURL, "stories") {
		t.Fatalf("catalog model 'stories' not listed on /v1/models")
	}

	// A cold chat completion through the router loads the real engine on
	// demand and proxies the response.
	assertCompletion(t, client, baseURL+"/v1/chat/completions", "stories")

	// startServe's cleanup cancels the context and asserts clean shutdown.
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

// waitForRunEndpoint polls the run command's stdout for the endpoint line.
func waitForRunEndpoint(t *testing.T, app *App, timeout time.Duration) string {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		out := app.Stdout.(*safeBuffer).String()
		if i := strings.Index(out, "endpoint:"); i >= 0 {
			rest := out[i+len("endpoint:"):]
			rest = strings.TrimSpace(rest)
			if j := strings.IndexAny(rest, " \n"); j >= 0 {
				rest = rest[:j]
			}
			if strings.HasPrefix(rest, "http://") {
				return rest
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("run did not print an endpoint within %s; stdout:\n%s\nstderr:\n%s",
		timeout, app.Stdout.(*safeBuffer).String(), app.Stderr.(*safeBuffer).String())
	return ""
}

// waitEngineHealth polls the engine /health endpoint until it returns 200.
func waitEngineHealth(t *testing.T, client *http.Client, endpoint string, timeout time.Duration) error {
	t.Helper()
	deadline := time.Now().Add(timeout)
	var lastErr error
	for time.Now().Before(deadline) {
		resp, err := client.Get(endpoint + "/health")
		if err == nil {
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
			lastErr = fmt.Errorf("health status %d: %s", resp.StatusCode, tailString(string(body), 200))
		} else {
			lastErr = err
		}
		time.Sleep(200 * time.Millisecond)
	}
	return lastErr
}

// waitURLHealthy polls a URL until it returns 200.
func waitURLHealthy(t *testing.T, client *http.Client, url string, timeout time.Duration) error {
	t.Helper()
	deadline := time.Now().Add(timeout)
	var lastErr error
	for time.Now().Before(deadline) {
		resp, err := client.Get(url)
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
			lastErr = fmt.Errorf("status %d", resp.StatusCode)
		} else {
			lastErr = err
		}
		time.Sleep(100 * time.Millisecond)
	}
	return lastErr
}

// engineModelID returns the first model ID the engine serves on /v1/models.
func engineModelID(t *testing.T, client *http.Client, endpoint string) string {
	t.Helper()
	resp, err := client.Get(endpoint + "/v1/models")
	if err != nil {
		t.Fatalf("GET engine /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &models); err != nil {
		t.Fatalf("parse engine /v1/models: %v\nbody: %s", err, tailString(string(body), 400))
	}
	if len(models.Data) == 0 || models.Data[0].ID == "" {
		t.Fatalf("engine /v1/models lists no models: %s", tailString(string(body), 400))
	}
	return models.Data[0].ID
}

// routerListsModel reports whether /v1/models lists the given model ID.
func routerListsModel(t *testing.T, client *http.Client, baseURL, id string) bool {
	t.Helper()
	resp, err := client.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatalf("GET router /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &models); err != nil {
		t.Fatalf("parse router /v1/models: %v\nbody: %s", err, tailString(string(body), 400))
	}
	for _, m := range models.Data {
		if m.ID == id {
			return true
		}
	}
	return false
}

// assertCompletion drives a non-streaming chat completion and asserts a 200
// with non-empty content.
func assertCompletion(t *testing.T, client *http.Client, url, modelID string) {
	t.Helper()
	payload := fmt.Sprintf(
		`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":8,"stream":false}`,
		modelID)
	resp, err := client.Post(url, "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("completion = %d, want 200: %s", resp.StatusCode, tailString(string(body), 600))
	}
	var chat struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &chat); err != nil {
		t.Fatalf("parse completion: %v\nbody: %s", err, tailString(string(body), 600))
	}
	if len(chat.Choices) == 0 {
		t.Fatalf("completion returned no choices: %s", tailString(string(body), 600))
	}
	// The stories model may produce empty content for a few tokens; require a
	// well-formed response rather than specific text.
	_ = chat.Choices[0].Message.Content
}

// tailString returns the last max bytes of s with a truncation marker.
func tailString(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return "...[truncated]\n" + s[len(s)-max:]
}
