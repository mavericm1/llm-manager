package tui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/router"
)

// ---------------------------------------------------------------------------
// Router server control.
// ---------------------------------------------------------------------------

// StartServer validates the bind policy, builds the strict no-download
// serve catalog, creates the router and starts the HTTP server. It never
// logs or displays the API key.
func (r *RuntimeManager) StartServer(ctx context.Context, opts ServerStartOpts) error {
	r.mu.Lock()
	if r.serverRunning {
		r.mu.Unlock()
		return errors.New("tui: the router server is already running")
	}
	r.mu.Unlock()

	cfg := r.svc.GetConfig()
	bindHost, bindPort := splitBind(cfg.Router.Bind)
	if h := strings.TrimSpace(opts.Host); h != "" {
		bindHost = h
	}
	if opts.Port != nil {
		bindPort = *opts.Port
	}
	if bindPort < 0 || bindPort > 65535 {
		return fmt.Errorf("tui: invalid bind port %d", bindPort)
	}
	addr := net.JoinHostPort(bindHost, strconv.Itoa(bindPort))

	key := strings.TrimSpace(opts.APIKey)
	if key == "" {
		key = strings.TrimSpace(os.Getenv("LLMMGR_API_KEY"))
	}
	if key == "" {
		key = r.svc.Secrets().RouterAPIKey
	}

	// Bind policy BEFORE binding (non-loopback binds require auth).
	if err := router.ValidateBindPolicy(bindHost, key); err != nil {
		r.setLastError(err.Error())
		return err
	}

	maxLoaded := cfg.Router.MaxLoaded
	if opts.MaxLoaded > 0 {
		maxLoaded = opts.MaxLoaded
	}
	if maxLoaded < 1 {
		return fmt.Errorf("tui: invalid max-loaded %d: must be >= 1", maxLoaded)
	}
	policyRaw := strings.TrimSpace(opts.PlacementPolicy)
	if policyRaw == "" {
		policyRaw = strings.TrimSpace(cfg.Router.PlacementPolicy)
	}
	policy := router.PlacementPolicy(policyRaw)
	switch policy {
	case "", router.PolicySingleFirst, router.PolicyTensorSplit, router.PolicyCPUOnly:
	default:
		return fmt.Errorf("tui: invalid placement policy %q", policyRaw)
	}

	idleTTL := time.Duration(cfg.Router.IdleTTLSeconds) * time.Second
	if opts.IdleTTL > 0 {
		idleTTL = opts.IdleTTL
	}

	// Resolve optional router timing/queue/body overrides with precedence:
	// explicit serve-form option > config.toml [router] > built-in default.
	resolvedOpts := opts
	if resolvedOpts.LoadTimeout <= 0 && cfg.Router.LoadTimeoutSeconds > 0 {
		resolvedOpts.LoadTimeout = time.Duration(cfg.Router.LoadTimeoutSeconds) * time.Second
	}
	if resolvedOpts.StartupTimeout <= 0 && cfg.Router.StartupTimeoutSeconds > 0 {
		resolvedOpts.StartupTimeout = time.Duration(cfg.Router.StartupTimeoutSeconds) * time.Second
	}
	if resolvedOpts.OrphanLoadGrace == 0 && cfg.Router.OrphanLoadGraceSeconds != 0 {
		resolvedOpts.OrphanLoadGrace = time.Duration(cfg.Router.OrphanLoadGraceSeconds) * time.Second
	}
	if resolvedOpts.MinResidency <= 0 && cfg.Router.MinResidencySeconds > 0 {
		resolvedOpts.MinResidency = time.Duration(cfg.Router.MinResidencySeconds) * time.Second
	}
	if resolvedOpts.MaxQueue <= 0 && cfg.Router.MaxQueue > 0 {
		resolvedOpts.MaxQueue = cfg.Router.MaxQueue
	}
	if resolvedOpts.MaxBodyMB <= 0 && cfg.Router.MaxBodyMB > 0 {
		resolvedOpts.MaxBodyMB = cfg.Router.MaxBodyMB
	}

	// Detached mode (production CLI & detach tests): spawn `llmmgr serve`
	// in its own session so the user can detach and reattach later.
	if selfBin := strings.TrimSpace(r.svc.cfg.SelfBinary); selfBin != "" {
		return r.startDetachedServer(ctx, selfBin, bindHost, bindPort, key, maxLoaded, policy, idleTTL, resolvedOpts)
	}

	// Catalog: strict, no-download resolution of every configured entry.
	entries, err := r.buildServeEntries(ctx)
	if err != nil {
		r.setLastError(err.Error())
		return err
	}
	catalog, err := router.NewCatalog(entries...)
	if err != nil {
		r.setLastError(err.Error())
		return err
	}

	effectiveStartupTimeout := resolvedOpts.StartupTimeout
	if resolvedOpts.LoadTimeout > 0 && (effectiveStartupTimeout == 0 || resolvedOpts.LoadTimeout > effectiveStartupTimeout) {
		if resolvedOpts.LoadTimeout > supervisor.DefaultStartupTimeout || effectiveStartupTimeout > 0 {
			effectiveStartupTimeout = resolvedOpts.LoadTimeout
		}
	}
	var sup *supervisor.Supervisor
	if effectiveStartupTimeout > 0 {
		sup, err = r.svc.NewSupervisorWithTimeout(effectiveStartupTimeout, r.handleStateEvent)
	} else {
		sup, err = r.supervisor()
	}
	if err != nil {
		r.setLastError(err.Error())
		return err
	}

	routerCfg := router.Config{
		MaxLoaded:       maxLoaded,
		IdleTTL:         idleTTL,
		OrphanLoadGrace: resolvedOpts.OrphanLoadGrace,
		APIKey:          key,
		Host:            bindHost,
		PlacementPolicy: policy,
	}
	if resolvedOpts.LoadTimeout > 0 {
		routerCfg.LoadTimeout = resolvedOpts.LoadTimeout
	}
	if resolvedOpts.MinResidency > 0 {
		routerCfg.MinResidency = resolvedOpts.MinResidency
	}
	if resolvedOpts.MaxQueue > 0 {
		routerCfg.MaxQueueDepth = resolvedOpts.MaxQueue
	}
	if resolvedOpts.MaxBodyMB > 0 {
		routerCfg.MaxRequestBodyBytes, routerCfg.MaxConcurrentBodyBytes = serveBodyLimits(resolvedOpts.MaxBodyMB)
	}
	if maxLoaded > 1 {
		snap, derr := r.svc.DetectHardware(ctx)
		if derr != nil {
			r.setLastError(derr.Error())
			return fmt.Errorf("tui: hardware probe for multi-model residency: %w", derr)
		}
		routerCfg.Ledger = router.LedgerFromSnapshot(snap, router.DefaultHeadroomPercent)
	}
	rt, err := router.NewRouter(routerCfg, catalog, sup)
	if err != nil {
		r.setLastError(err.Error())
		return fmt.Errorf("tui: router: %w", err)
	}

	ln, err := net.Listen("tcp", addr)
	if err != nil {
		r.setLastError(err.Error())
		return fmt.Errorf("tui: listen %s: %w", addr, err)
	}

	prov := countProvisioned(entries)
	srv := &http.Server{Handler: rt.Handler(), ReadHeaderTimeout: 30 * time.Second}
	r.mu.Lock()
	r.rt = rt
	r.srv = srv
	r.ln = ln
	r.serverRunning = true
	r.serverAuthEnabled = key != ""
	r.serverAPIKey = key
	r.startedAt = time.Now()
	r.lastError = ""
	r.provisionedCount = prov
	r.catalogCount = len(entries)
	r.mu.Unlock()

	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ln) }()
	go func() {
		err := <-serveErr
		if err == nil || errors.Is(err, http.ErrServerClosed) {
			return
		}
		// The serve loop died unexpectedly: clear the lifecycle state
		// under the lock (generation-checked, so a newer StartServer is
		// never clobbered) — the UI must not show a phantom server.
		r.mu.Lock()
		deadRT := r.rt
		cleared := false
		if r.srv == srv {
			r.rt, r.srv, r.ln = nil, nil, nil
			r.serverRunning = false
			r.serverAuthEnabled = false
			r.serverAPIKey = ""
			cleared = true
		}
		r.lastError = fmt.Sprintf("serve: %v", err)
		r.mu.Unlock()
		if cleared && deadRT != nil {
			closeCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			_ = deadRT.Close(closeCtx)
			cancel()
		}
		r.emit(EventServer, fmt.Sprintf("server error: %v", err), "")
	}()

	r.emit(EventServer, fmt.Sprintf("server started on http://%s (%d catalog model(s), %d provisioned)",
		ln.Addr().String(), len(entries), prov), "")
	return nil
}

// buildServeEntries resolves the strict no-download serve catalog and
// returns the router entries.
func (r *RuntimeManager) buildServeEntries(ctx context.Context) ([]router.CatalogEntry, error) {
	rows, _, err := r.svc.BuildServeCatalog(ctx)
	if err != nil {
		return nil, err
	}
	entries := make([]router.CatalogEntry, 0, len(rows))
	for _, row := range rows {
		entries = append(entries, row.Entry)
	}
	return entries, nil
}

// serveBodyLimits maps the --max-body-mb option onto the router body
// budget with the CLI's serve rule (cmd_serve.go): the per-request limit
// is maxBodyMB MiB and the global concurrent body budget is 4× it.
func serveBodyLimits(maxBodyMB int) (perRequest, concurrent int64) {
	perRequest = int64(maxBodyMB) << 20
	concurrent = 4 * perRequest
	return perRequest, concurrent
}

func countProvisioned(entries []router.CatalogEntry) int {
	n := 0
	for _, e := range entries {
		if e.Provisioned {
			n++
		}
	}
	return n
}

// StopServer gracefully shuts down the HTTP server and closes the router
// (bounded timeout). Direct runs are untouched.
func (r *RuntimeManager) StopServer(ctx context.Context) error {
	r.mu.Lock()
	if !r.serverRunning {
		r.mu.Unlock()
		return errors.New("tui: the router server is not running")
	}
	srv, rt := r.srv, r.rt
	detached := r.detachedServer
	r.srv, r.rt, r.ln = nil, nil, nil
	r.detachedServer = nil
	r.detachedMetrics = router.MetricsSnapshot{}
	r.lastLoadFailures = 0
	r.serverRunning = false
	r.serverAuthEnabled = false
	r.serverAPIKey = ""
	r.mu.Unlock()

	if detached != nil {
		return r.stopDetachedServer(ctx, *detached)
	}

	shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancel()
	var errs []string
	if err := srv.Shutdown(shutdownCtx); err != nil {
		errs = append(errs, fmt.Sprintf("HTTP shutdown: %v", err))
	}
	if err := rt.Close(shutdownCtx); err != nil {
		errs = append(errs, fmt.Sprintf("router close: %v", err))
	}
	r.emit(EventServer, "server stopped", "")
	if len(errs) > 0 {
		msg := strings.Join(errs, "; ")
		r.setLastError(msg)
		return fmt.Errorf("tui: stop server: %s", msg)
	}
	return nil
}

// ReloadServerCatalog rebuilds the serve catalog (strict no-download) and
// hot-swaps it into the running router without dropping active streams.
func (r *RuntimeManager) ReloadServerCatalog(ctx context.Context) (int, int, error) {
	r.mu.Lock()
	rt := r.rt
	var detached *DetachedSession
	if r.detachedServer != nil {
		cp := *r.detachedServer
		detached = &cp
	}
	key := r.serverAPIKey
	r.mu.Unlock()
	if detached != nil {
		return r.reloadDetachedServer(ctx, *detached, key)
	}
	if rt == nil {
		return 0, 0, errors.New("tui: the router server is not running")
	}
	entries, err := r.buildServeEntries(ctx)
	if err != nil {
		return 0, 0, err
	}
	if err := rt.ReloadCatalog(entries...); err != nil {
		return 0, 0, fmt.Errorf("tui: catalog reload rejected: %w", err)
	}
	prov := countProvisioned(entries)
	r.mu.Lock()
	r.provisionedCount = prov
	r.catalogCount = len(entries)
	r.mu.Unlock()
	r.emit(EventServer, fmt.Sprintf("catalog reloaded: %d model(s), %d provisioned", len(entries), prov), "")
	return len(entries), prov, nil
}

// ServerStatus returns the thread-safe server snapshot.
func (r *RuntimeManager) ServerStatus() ServerStatus {
	r.mu.Lock()
	defer r.mu.Unlock()
	st := ServerStatus{
		Running:           r.serverRunning,
		AuthEnabled:       r.serverAuthEnabled,
		ProvisionedCount:  r.provisionedCount,
		TotalCatalogCount: r.catalogCount,
		StartedAt:         r.startedAt,
		LastError:         r.lastError,
	}
	switch {
	case r.detachedServer != nil:
		st.Address = r.detachedServer.Address
		st.Metrics = r.detachedMetrics
	case r.ln != nil:
		st.Address = r.ln.Addr().String()
	}
	if r.rt != nil {
		st.Metrics = r.rt.MetricsSnapshot()
	}
	return st
}

// ProbeEndpoint performs a quick HTTP GET against an engine endpoint's
// /healthz and returns the latency and status summary.
func (r *RuntimeManager) ProbeEndpoint(ctx context.Context, endpoint string) (string, error) {
	endpoint = strings.TrimSpace(endpoint)
	if endpoint == "" {
		return "", errors.New("tui: endpoint is empty")
	}
	url := strings.TrimRight(endpoint, "/") + "/healthz"
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", fmt.Errorf("tui: probe %s: %w", url, err)
	}
	client := &http.Client{Timeout: 5 * time.Second}
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("tui: probe %s: %w", url, err)
	}
	defer func() { _ = resp.Body.Close() }()
	return fmt.Sprintf("HTTP %d in %s", resp.StatusCode, time.Since(start).Round(time.Millisecond)), nil
}

// ProbeServer performs an authenticated GET against a path of the RUNNING
// ServerAPIKey returns the in-memory bearer key of the running router server
// (empty when auth is disabled or the server is stopped). Never logged or
// rendered by the TUI.
func (r *RuntimeManager) ServerAPIKey() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.serverAPIKey
}

// router server ("/healthz" or "/v1/models") and summarizes the result.
// The bearer key is set on the request header only — it is never rendered
// or logged (the response body of /v1/models is summarized to the model ID
// list, never echoed with headers).
func (r *RuntimeManager) ProbeServer(ctx context.Context, path string) (string, error) {
	r.mu.Lock()
	running := r.serverRunning
	addr := ""
	switch {
	case r.detachedServer != nil:
		addr = r.detachedServer.Address
	case r.ln != nil:
		addr = r.ln.Addr().String()
	}
	key := r.serverAPIKey
	r.mu.Unlock()
	if !running {
		return "", errors.New("tui: the router server is not running")
	}
	url := "http://" + addr + path
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", fmt.Errorf("tui: probe %s: %w", url, err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	client := &http.Client{Timeout: 10 * time.Second}
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("tui: probe %s: %w", url, err)
	}
	defer func() { _ = resp.Body.Close() }()
	latency := time.Since(start).Round(time.Millisecond)
	summary := fmt.Sprintf("HTTP %d in %s", resp.StatusCode, latency)
	if path == "/v1/models" && resp.StatusCode == http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		var doc struct {
			Data []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		if json.Unmarshal(body, &doc) == nil {
			ids := make([]string, 0, len(doc.Data))
			for _, d := range doc.Data {
				ids = append(ids, d.ID)
			}
			summary += fmt.Sprintf(" — %d model(s): %s", len(ids), strings.Join(ids, ", "))
		}
	}
	return summary, nil
}

func (r *RuntimeManager) setLastError(msg string) {
	r.mu.Lock()
	r.lastError = msg
	r.mu.Unlock()
}
