package acceptance

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/store"
)

// TestAcceptanceS5ServeSingleFlight drives the router's cold-start
// coalescing: four concurrent requests for one unprovisioned-yet-resident
// catalog model trigger exactly ONE engine child, and cancelling waiter #1
// mid-load does not break waiters #2–#4 (all still answer 200).
func TestAcceptanceS5ServeSingleFlight(t *testing.T) {
	s := newScenarioEnv(t)

	// Engine binary: a fakellama variant with a baked 1.2 s ready delay,
	// so the cold-load window (and therefore the cancellation race) is
	// deterministic on every host. The coalescing/cancellation logic under
	// test is router-level and engine-independent; the real-engine path
	// through serve is covered by S1/S4 (run) and the S6 catalog. (The
	// supervisor sanitizes the engine env to HOME/TMPDIR, so the knob must
	// be compiled in.)
	engine := buildFakellamaVariant(t, "-X main.readyDelayMS=1200")

	seedHubModelSet(t, s.env, "testorg", "tiny", "0123456789abcdef0123456789abcdef01234567", "f32", modelFixture(t))
	seedEngineInstall(t, s.env, engine)
	addCatalogEntry(t, s.env, "tiny", "hf:testorg/tiny", "f32")

	serve := s.env.startCLI("serve", "--host", "127.0.0.1", "--port", "0", "--api-key", "acc-secret")
	baseURL := waitForServeURL(t, s.env, serve, 60*time.Second)
	client := &http.Client{Timeout: 120 * time.Second}
	if err := waitURLHealthy(t, client, baseURL+"/healthz", 30*time.Second); err != nil {
		t.Fatalf("router health: %v", err)
	}

	// Fire four concurrent cold requests; cancel waiter #1 shortly after
	// it joins the load (the engine is still 503-ing through its ready
	// delay). Waiters #2–#4 must all complete with 200.
	var wg sync.WaitGroup
	results := make([]int, 4)
	errs := make([]error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			ctx := context.Background()
			var cancel context.CancelFunc
			if idx == 0 {
				ctx, cancel = context.WithTimeout(context.Background(), 300*time.Millisecond)
				defer cancel()
			}
			results[idx], errs[idx] = postChatCompletion(ctx, client, baseURL, "acc-secret", "tiny")
		}(i)
	}

	// While the cold load is in flight, ps must show at most ONE lease.
	peakLeases := 0
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		n := psLeaseCount(t, s.env)
		if n > peakLeases {
			peakLeases = n
		}
		if n > 1 {
			break
		}
		time.Sleep(75 * time.Millisecond)
	}
	wg.Wait()

	// Waiter #1 was cancelled client-side; #2–#4 all got 200.
	if errs[0] == nil {
		t.Error("waiter #1 completed despite client cancellation at 300ms")
	}
	for i := 1; i < 4; i++ {
		if errs[i] != nil {
			t.Errorf("waiter #%d failed: %v", i+1, errs[i])
			continue
		}
		if results[i] != http.StatusOK {
			t.Errorf("waiter #%d status = %d, want 200", i+1, results[i])
		}
	}

	// Exactly one engine child served everyone: the in-flight polling
	// never saw two leases and the resident lease is singular.
	if peakLeases > 1 {
		t.Errorf("ps showed %d concurrent leases during cold load, want at most 1", peakLeases)
	}
	leases := psLeases(t, s.env)
	if len(leases) != 1 {
		t.Fatalf("ps --json after coalesced load = %d leases, want 1: %+v", len(leases), leases)
	}

	// Clean shutdown: SIGTERM exits 0 and the engine lease is gone.
	if err := serve.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM serve: %v", err)
	}
	code, ok := serve.wait(60 * time.Second)
	if !ok {
		t.Fatal("serve did not exit within 60s after SIGTERM")
	}
	if code != 0 {
		t.Fatalf("serve after SIGTERM = %d, want 0\nstderr: %s", code, serve.stderr.String())
	}
	res := s.env.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json after shutdown = %d\nstderr: %s", res.code, res.stderr)
	}
	if strings.TrimSpace(res.stdout) != "[]" {
		t.Errorf("ps --json after shutdown = %q, want []", res.stdout)
	}
}

// postChatCompletion posts one OpenAI chat completion and returns the
// status code and transport error.
func postChatCompletion(ctx context.Context, client *http.Client, baseURL, apiKey, model string) (int, error) {
	payload := fmt.Sprintf(
		`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":8,"stream":false}`,
		model)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/chat/completions", strings.NewReader(payload))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, nil
}

// psLeases returns the current process leases through `ps --json`.
func psLeases(t *testing.T, e *cliEnv) []store.ProcessLease {
	t.Helper()
	res := e.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json = %d\nstderr: %s", res.code, res.stderr)
	}
	var leases []store.ProcessLease
	if err := json.Unmarshal([]byte(res.stdout), &leases); err != nil {
		t.Fatalf("parse ps --json: %v\noutput: %s", err, res.stdout)
	}
	return leases
}

// psLeaseCount returns the current lease count.
func psLeaseCount(t *testing.T, e *cliEnv) int {
	t.Helper()
	return len(psLeases(t, e))
}
