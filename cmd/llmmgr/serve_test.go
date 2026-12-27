package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/router"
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

type blockedReloadOutput struct {
	started, reloading, release chan struct{}
}

func (w *blockedReloadOutput) Write(p []byte) (int, error) {
	switch {
	case strings.Contains(string(p), " on http://"):
		close(w.started)
	case strings.Contains(string(p), "reloaded catalog:"):
		close(w.reloading)
		<-w.release
	}
	return len(p), nil
}

func TestServeWaitsForReloadOnShutdown(t *testing.T) {
	app := newTestApp(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	app.ctxOverride = ctx
	w := &blockedReloadOutput{make(chan struct{}), make(chan struct{}), make(chan struct{})}
	app.Stdout = w
	done := make(chan int, 1)
	go func() { done <- serveCommand(app, []string{"--host", "127.0.0.1", "--port", "0"}) }()
	select {
	case <-w.started:
	case <-time.After(5 * time.Second):
		t.Fatal("server did not start")
	}
	if err := syscall.Kill(syscall.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatal(err)
	}
	select {
	case <-w.reloading:
	case <-time.After(5 * time.Second):
		close(w.release)
		t.Fatal("reload did not start")
	}
	cancel()
	select {
	case <-done:
		close(w.release)
		t.Fatal("serve returned while the SIGHUP handler was still writing")
	case <-time.After(100 * time.Millisecond):
	}
	close(w.release)
	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("shutdown exit status %d", code)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("server did not shut down")
	}
}

func TestServeFailuresCancelAndJoinVerification(t *testing.T) {
	for _, phase := range []string{"listen", "serve"} {
		t.Run(phase, func(t *testing.T) {
			app := newTestApp(t)
			sup, err := app.Supervisor()
			if err != nil {
				t.Fatal(err)
			}
			entry := router.CatalogEntry{PublicID: "pending", Verifying: true}
			entry.Workload.ID = entry.PublicID
			cat, err := router.NewCatalog(entry)
			if err != nil {
				t.Fatal(err)
			}
			cfg := router.Config{Host: "127.0.0.1"}
			rt, err := router.NewRouter(cfg, cat, sup)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = rt.Close(t.Context()) }()
			started, stopped := make(chan struct{}), make(chan struct{})
			rt.VerifyPending(func(ctx context.Context, _ string) router.CatalogEntry {
				close(started)
				<-ctx.Done()
				close(stopped)
				return entry
			}, nil)
			<-started
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = ln.Close() }()
			listen := func() (net.Listener, error) {
				if phase == "listen" {
					return net.Listen("tcp", ln.Addr().String())
				}
				_ = ln.Close() // force the first Accept to fail
				return ln, nil
			}
			if code := app.serveRouter(t.Context(), rt, sup, &internalapp.PreparedCatalog{Entries: []router.CatalogEntry{entry}}, cfg, listen); code == 0 {
				t.Fatal("server error reported as success")
			}
			select {
			case <-stopped:
			default:
				t.Fatal("serve returned with a live verifier")
			}
		})
	}
}

// TestServeRejectsNonLoopbackWithoutKey verifies the bind policy: a
// non-loopback host without a bearer API key is refused BEFORE binding.
func TestServeRejectsNonLoopbackWithoutKey(t *testing.T) {
	app := newTestApp(t)
	// Ensure no API key is resolvable from the environment.
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")
	t.Setenv("LLMMGR_ROUTER_API_KEY", "")

	code := dispatchCLI(app, "serve", "--host", "0.0.0.0", "--port", "0")
	if code == 0 {
		t.Fatalf("serve on 0.0.0.0 without an API key = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "bind policy") &&
		!strings.Contains(app.Stderr.(*safeBuffer).String(), "API key") {
		t.Fatalf("expected a bind-policy error, got: %s", app.Stderr.(*safeBuffer).String())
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

// TestServeSIGHUPHotReloadsCatalog verifies the SIGHUP catalog hot-reload
// path end to end: a catalog entry registered on disk WHILE serve is
// running becomes visible on GET /v1/models live (after `kill -HUP`),
// without restarting the router. The reload is strictly no-download: the
// unprovisioned entry stays registered (status missing) exactly as at
// startup.
func TestServeSIGHUPHotReloadsCatalog(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")

	// The model is unknown before the reload (exact catalog lookup only).
	resp, err := http.Post(baseURL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"sighup:model","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("pre-reload unknown model = %d, want 404: %s", resp.StatusCode, body)
	}

	// Register a new catalog entry on disk while serve is running.
	if code := dispatchCLI(app, "catalog", "add", "--quant", "q4_k_m", "sighup:model", "hf:org/sighup"); code != 0 {
		t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// SIGHUP triggers the atomic hot-reload (re-reads
	// downloadableModels.json, strictly no-download).
	if err := syscall.Kill(syscall.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatalf("raise SIGHUP: %v", err)
	}

	// Wait for the reload confirmation line on stdout.
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if strings.Contains(app.Stdout.(*safeBuffer).String(), "reloaded catalog: 1 model(s) (0 provisioned)") {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "reloaded catalog: 1 model(s) (0 provisioned)") {
		t.Fatalf("SIGHUP catalog reload did not complete within 15s; stdout:\n%s", out)
	}

	// /v1/models now lists the new entry live — no restart.
	resp2, err := http.Get(baseURL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d, want 200: %s", resp2.StatusCode, body2)
	}
	var models struct {
		Data []struct {
			ID     string `json:"id"`
			Status string `json:"status"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body2, &models); err != nil {
		t.Fatalf("parse /v1/models: %v\nbody: %s", err, body2)
	}
	found := false
	for _, m := range models.Data {
		if m.ID == "sighup:model" {
			found = true
			// The reload never provisions (strictly no-download): the
			// entry stays registered with its actionable provisioning
			// reason, which statusFor maps to "failed".
			if m.Status != "failed" {
				t.Errorf("reloaded entry status = %q, want failed (no-download: never provisioned by the reload)", m.Status)
			}
		}
	}
	if !found {
		t.Fatalf("reloaded catalog entry missing from /v1/models: %s", body2)
	}
}

// TestServeSIGHUPBadReloadKeepsPreviousCatalog verifies the non-fatal error
// path: a SIGHUP whose catalog re-resolution fails leaves the previous
// working catalog fully active and serve keeps running.
func TestServeSIGHUPBadReloadKeepsPreviousCatalog(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	baseURL, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")

	// Corrupt downloadableModels.json on disk so the reload read fails.
	badPath := app.Paths.DownloadableModelsPath()
	if err := os.MkdirAll(filepath.Dir(badPath), 0o755); err != nil {
		t.Fatalf("mkdir state: %v", err)
	}
	if err := os.WriteFile(badPath, []byte("{not json"), 0o644); err != nil {
		t.Fatalf("write corrupt catalog: %v", err)
	}

	if err := syscall.Kill(syscall.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatalf("raise SIGHUP: %v", err)
	}

	// The warning is logged and serve KEEPS RUNNING with the old catalog.
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if strings.Contains(app.Stderr.(*safeBuffer).String(), "catalog reload failed") {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	errOut := app.Stderr.(*safeBuffer).String()
	if !strings.Contains(errOut, "catalog reload failed") {
		t.Fatalf("expected a non-fatal catalog reload warning, got: %s", errOut)
	}
	if !strings.Contains(errOut, "keeping the previous catalog active") {
		t.Errorf("warning does not mention the kept catalog: %s", errOut)
	}
	// The server still answers healthz and the old (empty) catalog is
	// untouched: an unknown model is still a 404.
	resp, err := http.Get(baseURL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz after failed reload: %v", err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /healthz after failed reload = %d, want 200: %s", resp.StatusCode, respBody)
	}
	resp, err = http.Get(baseURL + "/metrics?format=json")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	var snap router.MetricsSnapshot
	if err := json.NewDecoder(resp.Body).Decode(&snap); err != nil {
		t.Fatal(err)
	}
	if snap.CatalogReloadFailuresTotal != 1 || snap.CatalogReloadsTotal != 0 {
		t.Fatalf("reload counters: %d rejected, %d successful", snap.CatalogReloadFailuresTotal, snap.CatalogReloadsTotal)
	}
}

func TestServeClusterMembership(t *testing.T) {
	t.Setenv("LLMMGR_CLUSTER_TOKEN", "cluster-credential")
	master, worker := newTestApp(t), newTestApp(t)
	url, _ := startServe(t, master, "--host", "127.0.0.1", "--port", "0", "--cluster-master")
	startServe(t, worker, "--host", "127.0.0.1", "--port", "0", "--join", url)
	until := time.Now().Add(4 * time.Second)
	for time.Now().Before(until) {
		output := worker.Stderr.(*safeBuffer).String()
		if strings.Contains(output, "cluster-credential") {
			t.Fatal("cluster token in logs")
		}
		if strings.Contains(output, "registered with cluster master") {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("worker did not register: %s", worker.Stderr.(*safeBuffer).String())
}

func TestClusterStatusSavedRoleAndOverride(t *testing.T) {
	t.Setenv("LLMMGR_CLUSTER_TOKEN", "operator-cluster-secret")
	t.Setenv("LLMMGR_API_KEY", "operator-client-secret")
	app := newTestApp(t)
	app.Config.Cluster.Role = "master"
	url, _ := startServe(t, app, "--port", "0")
	client := newTestApp(t)
	addr := strings.TrimPrefix(url, "http://")
	if code := dispatchCLI(client, "cluster", "status", "--address", addr, "--json"); code != 0 {
		t.Fatal(client.Stderr)
	}
	data := client.Stdout.(*safeBuffer).String()
	if !strings.Contains(data, `"role":"master"`) || !strings.Contains(data, `"address":"local"`) || strings.Contains(data, "secret") {
		t.Fatal(data)
	}
	other := newTestApp(t)
	other.Config.Cluster.Role = "master"
	standalone, _ := startServe(t, other, "--port", "0", "--standalone")
	if code := dispatchCLI(client, "cluster", "status", "--address", strings.TrimPrefix(standalone, "http://")); code == 0 {
		t.Fatal("saved master role overrode standalone")
	}
}

func TestClusterMissingCredentialWarnings(t *testing.T) {
	for _, env := range []string{"LLMMGR_API_KEY", "LLMGR_ROUTER_API_KEY", "LLMMGR_ROUTER_API_KEY", "LLMMGR_CLUSTER_TOKEN"} {
		t.Setenv(env, "")
	}
	app := newTestApp(t)
	if code := dispatchCLI(app, "serve", "--host", "0.0.0.0", "--port", "0", "--cluster-master"); code == 0 {
		t.Fatal("missing LAN credentials accepted")
	}
	out := app.Stderr.(*safeBuffer).String()
	for _, want := range []string{"warning", "API key", "cluster token"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %s: %s", want, out)
		}
	}
}

func TestServePrefixWorkerModelsOverride(t *testing.T) {
	for _, env := range []string{"LLMMGR_CLUSTER_TOKEN", "LLMMGR_API_KEY", "LLMMGR_ROUTER_API_KEY", "LLMGR_ROUTER_API_KEY"} {
		t.Setenv(env, "")
	}
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprintf(w, `{"models":{"sample":{"model":{"id":"sample","architecture":{},"status":"unloaded"},"digest":"%s"}}}`, strings.Repeat("a", 64))
	}))
	defer worker.Close()
	heartbeat := fmt.Sprintf(`{"hostname":"gpu","port":%d,"session":"%s"}`, worker.Listener.Addr().(*net.TCPAddr).Port, strings.Repeat("b", 32))
	for _, tc := range []struct {
		name        string
		saved, want bool
		args        []string
	}{
		{"enable", false, true, []string{"--prefix-worker-models"}},
		{"inherit", true, true, []string{"--cluster-master"}},
		{"mesh inherit", true, true, []string{"--mesh", worker.URL}},
		{"mesh disable", true, false, []string{"--mesh", worker.URL, "--prefix-worker-models=false"}},
		{"disable", true, false, []string{"--cluster-master", "--prefix-worker-models=false"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			app := newTestApp(t)
			app.Config.Cluster.Role = "master"
			app.Config.Cluster.PrefixWorkerModels = tc.saved
			base, _ := startServe(t, app, append([]string{"--host", "127.0.0.1", "--port", "0"}, tc.args...)...)
			if tc.args[0] == "--mesh" {
				out := app.Stdout.(*safeBuffer).String()
				want := fmt.Sprintf("cluster mesh (prefix-worker-models=%t, replicate-on-busy=false)", tc.want)
				if !strings.Contains(out, want) || strings.Contains(out, worker.URL) {
					t.Fatalf("unexpected mesh banner: %s", out)
				}
			}
			resp, err := http.Post(base+"/internal/cluster/v1/heartbeat", "application/json", strings.NewReader(heartbeat))
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if resp.StatusCode != 204 {
				t.Fatal(resp.Status)
			}
			resp, err = http.Get(base + "/v1/models")
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = resp.Body.Close() }()
			var list struct{ Data []struct{ ID string } }
			if err := json.NewDecoder(resp.Body).Decode(&list); err != nil || len(list.Data) != 1 {
				t.Fatal(err, list)
			}
			id := list.Data[0].ID
			if tc.want && (!strings.HasPrefix(id, "gpu-") || !strings.HasSuffix(id, "/sample")) || !tc.want && id != "sample" {
				t.Fatal(id)
			}
		})
	}
}

func TestServeReplicateOnBusyOverride(t *testing.T) {
	for _, tc := range []struct {
		name  string
		saved bool
		args  []string
		want  string
	}{
		{"default", false, nil, "false"},
		{"saved", true, nil, "true"},
		{"enable", false, []string{"--replicate-on-busy"}, "true"},
		{"disable", true, []string{"--replicate-on-busy=false"}, "false"},
		{"explicit master", true, []string{"--cluster-master", "--replicate-on-busy=false"}, "false"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			app := newTestApp(t)
			app.Config.Cluster.Role = "master"
			app.Config.Cluster.ReplicateOnBusy = tc.saved
			args := append([]string{"--host", "127.0.0.1", "--port", "0"}, tc.args...)
			_, cancel := startServe(t, app, args...)
			defer cancel()
			out := app.Stdout.(*safeBuffer).String()
			if !strings.Contains(out, "cluster master (replicate-on-busy="+tc.want+")") {
				t.Fatalf("expected replicate-on-busy=%s, got %s", tc.want, out)
			}
		})
	}
}

func largeLinkedFixture(t *testing.T) string {
	t.Helper()
	data, err := os.ReadFile(realModelFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "large.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, 16<<20); err != nil {
		t.Fatal(err)
	}
	return path
}

func serveFixtureCLI(t *testing.T, app *App) func(...string) {
	t.Helper()
	return func(args ...string) {
		t.Helper()
		if code := dispatchCLI(app, args...); code != 0 {
			t.Fatalf("%v returned %d: %s", args, code, app.Stderr.(*safeBuffer).String())
		}
	}
}

func TestServeRechecksLinkedModelBeforeLaunch(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	run := serveFixtureCLI(t, app)
	marker := filepath.Join(t.TempDir(), "spawned")
	script := fmt.Sprintf("#!/bin/sh\n: > %q\nexit 1\n", marker)
	staged := writeStagedFixture(t, filepath.Join(t.TempDir(), "engine"), []byte(script))
	run("engine", "build", "--staged-dir", staged, "--activate")
	path := largeLinkedFixture(t)
	run("import", path, "--alias", "linked")
	run("catalog", "add", "story", "linked")
	base, _ := startServe(t, app, "--host", "127.0.0.1", "--port", "0")
	if !strings.Contains(app.Stdout.(*safeBuffer).String(), "catalog story: provisioned") {
		t.Fatalf("expected a warm catalog: %s", app.Stdout.(*safeBuffer).String())
	}

	// Keep the GGUF header, size and mtime intact. Only the file version
	// changed between catalog resolution and the first inference request.
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = f.WriteAt([]byte{1}, info.Size()-1)
	_ = f.Close()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(base+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"story","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("engine started with changed weights: %v", err)
	}
	if resp.StatusCode != http.StatusServiceUnavailable || !strings.Contains(string(body), "model_unavailable") ||
		!strings.Contains(string(body), "verification") || strings.Contains(string(body), path) {
		t.Fatalf("expected a safe verification failure, got %d: %s", resp.StatusCode, body)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), `"story" failed verification`) {
		t.Fatalf("missing operator diagnostic: %s", app.Stderr.(*safeBuffer).String())
	}
}

func TestServeDefersOnlyColdExposedImports(t *testing.T) {
	app := newTestApp(t)
	run := serveFixtureCLI(t, app)
	staged := writeStagedFixture(t, filepath.Join(t.TempDir(), "engine"), []byte("#!/bin/sh\nexit 0\n"))
	run("engine", "build", "--staged-dir", staged, "--activate")
	path := largeLinkedFixture(t)
	run("import", path, "--alias", "linked")
	run("import", realModelFixture(t), "--alias", "copied", "--copy")
	run("catalog", "add", "cold", "linked")
	run("catalog", "add", "warm", "copied")
	run("catalog", "add", "off", "linked", "--no-router")
	cache := filepath.Join(app.Paths.CacheHome(), "symlink-verify.json")
	if err := os.WriteFile(cache, []byte(`{"schema":1,"entries":{}}`), 0600); err != nil {
		t.Fatal(err)
	}

	snap := app.ExternalEnginesSnapshot()
	plan, err := app.prepareServeCatalog(t.Context(), &snap)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Entries) != 2 || plan.Provisioned != 1 || plan.Resolve == nil || !plan.Entries[0].Verifying || !plan.Entries[1].Provisioned {
		t.Fatalf("incorrect startup catalog: %+v", plan)
	}
	if !strings.Contains(app.Stdout.(*safeBuffer).String(), "cold: temporarily unavailable") {
		t.Fatal("missing startup diagnostic")
	}
	pending := plan.Entries[0].Workload.ModelSet
	if pending.SetDigest == "" || len(pending.Members) == 0 {
		t.Fatal("pending entry lost the inventory identity needed for replica matching")
	}
	if got := plan.Resolve(t.Context(), "cold"); !got.Provisioned || got.Verifying {
		t.Fatalf("cold entry did not become available: %+v", got)
	}
	stderr := app.Stderr.(*safeBuffer).String()
	if !strings.Contains(stderr, "cache schema 1 requires rebuild for schema 2") || !strings.Contains(stderr, "16777216/16777216 bytes") || strings.Contains(stderr, path) {
		t.Fatalf("unexpected progress output: %s", stderr)
	}
	warm, err := app.prepareServeCatalog(t.Context(), &snap)
	if err != nil || warm.Provisioned != 2 || warm.Resolve != nil {
		t.Fatalf("unexpected warm catalog: %+v %v", warm, err)
	}
	if err := os.Remove(cache); err != nil {
		t.Fatal(err)
	}
	plan, err = app.prepareServeCatalog(t.Context(), &snap)
	if err != nil || plan.Resolve == nil {
		t.Fatalf("expected cache miss: %v", err)
	}
	file, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := file.WriteAt([]byte{1}, (16<<20)-1); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	if got := plan.Resolve(t.Context(), "cold"); got.Provisioned || got.Verifying || !strings.Contains(got.ProvisionError, "sha256") {
		t.Fatalf("changed import was accepted: %+v", got)
	} else if got.Workload.ModelSet.SetDigest != pending.SetDigest {
		t.Fatal("failed verification lost the expected model identity")
	}
}

// These helpers expose the same initial snapshot used by serve in tests
// which inspect the selected adapter or the pinned external configuration.
func (a *App) buildServeCatalog(ctx context.Context) ([]router.CatalogEntry, int, error) {
	snap := a.ExternalEnginesSnapshot()
	return a.buildServeCatalogWithExternal(ctx, &snap)
}

func (a *App) buildServeCatalogWithExternal(ctx context.Context, ext *config.ExternalEnginesConfig) ([]router.CatalogEntry, int, error) {
	plan, err := a.prepareServeCatalog(ctx, ext)
	if err != nil {
		return nil, 0, err
	}
	return plan.Entries, plan.Provisioned, nil
}
