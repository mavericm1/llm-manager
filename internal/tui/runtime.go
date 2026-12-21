package tui

// RuntimeManager: the live control plane of the TUI. It owns the in-process
// OpenAI-compatible router server (the `serve` equivalent) and every direct
// model run (the `run` equivalent) started from the interface, on top of a
// supervisor whose state transitions feed a non-blocking event channel.
//
// Invariants:
//
//   - The router server NEVER downloads (strict no-download catalog,
//     AllowAcquire=false) — exactly like `llmmgr serve`.
//   - The API key is never logged, rendered or stored; only its presence
//     (AuthEnabled) is exposed.
//   - External leases are only signalled after verifying PID + process
//     start identity, so a recycled PID can never be killed.
//   - ShutdownAll stops the HTTP server, closes the router and shuts every
//     supervised engine down: zero orphan engine processes survive TUI exit.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// RuntimeEvent kinds delivered on the event channel.
const (
	// EventServer marks a router server lifecycle event.
	EventServer = "server"
	// EventRun marks a direct model run lifecycle event.
	EventRun = "run"
	// EventState marks a supervisor state transition.
	EventState = "state"
)

// RuntimeEvent is one asynchronous runtime notification.
type RuntimeEvent struct {
	// Kind is EventServer, EventRun or EventState.
	Kind string
	// Message is the human-readable event text (never contains secrets).
	Message string
	// InstanceID is the affected instance (runs and state events).
	InstanceID string
	// IsError marks a failure/crash notification that should also surface
	// prominently in the TUI status bar.
	IsError bool
	// At is when the event was emitted.
	At time.Time
}

// ServerStartOpts configures one StartServer call. Zero values fall back
// to the configured defaults (config router.bind, router.max_loaded, ...).
type ServerStartOpts struct {
	// Host overrides the configured bind host.
	Host string
	// Port overrides the configured bind port with tri-state semantics:
	// nil keeps the configured value, a pointer to 0 selects an ephemeral
	// port and a pointer to N binds port N explicitly.
	Port *int
	// APIKey overrides the resolved key (flag → LLMMGR_API_KEY → the
	// configured key env). Empty keeps the resolved key.
	APIKey string
	// MaxLoaded overrides the configured router.max_loaded (0 keeps it).
	MaxLoaded int
	// IdleTTL overrides the configured idle TTL (0 keeps it).
	IdleTTL time.Duration
	// LoadTimeout bounds cold-load waiting per request (0 = default).
	LoadTimeout time.Duration
	// StartupTimeout bounds engine startup readiness (0 = default).
	StartupTimeout time.Duration
	// OrphanLoadGrace keeps an in-flight cold load alive for retries after
	// its last waiter leaves (0 = default 30s; <0 disables).
	OrphanLoadGrace time.Duration
	// MinResidency is the minimum resident time before a switch (0 = default).
	MinResidency time.Duration
	// MaxQueue caps queued waiters (0 = default).
	MaxQueue int
	// MaxBodyMB caps one request body in MiB (0 = default).
	MaxBodyMB int
	// PlacementPolicy is the multi-GPU placement policy ("" = default).
	PlacementPolicy string
}

// ServerStatus is the thread-safe snapshot of the router server state.
type ServerStatus struct {
	// Running reports whether the HTTP server is up.
	Running bool
	// Address is the bound listen address.
	Address string
	// AuthEnabled reports whether a bearer API key is configured (the key
	// value itself is NEVER exposed).
	AuthEnabled bool
	// ProvisionedCount is the number of provisioned catalog entries.
	ProvisionedCount int
	// TotalCatalogCount is the total number of router-exposed catalog
	// entries.
	TotalCatalogCount int
	// Metrics is the router telemetry snapshot (zero when stopped).
	Metrics router.MetricsSnapshot
	// StartedAt is when the server was started.
	StartedAt time.Time
	// LastError is the last server error, if any.
	LastError string
}

// RunModelOpts configures one StartModelRun call.
type RunModelOpts struct {
	// Ref is the model reference (alias or hf:/local:/sha256: form).
	Ref string
	// Quant is the pull fallback quantization override.
	Quant string
	// EngineBin, EngineFamily, Variant, Backend restrict engine selection.
	EngineBin    string
	EngineFamily string
	Variant      string
	Backend      string
	// ProfileName is the named runtime profile (overrides layered on top).
	ProfileName string
	// Options are the explicit runtime option overrides.
	Options adapters.RuntimeOptions
	// PublicModelID overrides the derived router-facing model ID.
	PublicModelID string
	// StartupTimeout bounds engine startup readiness (0 = default).
	StartupTimeout time.Duration
	// AllowPull permits pulling the model when it is not local (the CLI
	// run default). False makes an unknown ref fail instead.
	AllowPull bool
}

// InstanceInfo is one unified instance row: a TUI-run engine, the router
// server itself, or an external leased process.
type InstanceInfo struct {
	// InstanceID is the supervisor instance ID (lease ID).
	InstanceID string
	// LogID is the log file stem under <StateHome>/logs/<LogID>.log (empty
	// falls back to InstanceID).
	LogID string
	// Source is "tui-run", "tui-router" or "external".
	Source string
	// ModelLabel is the model identity.
	ModelLabel string
	// EngineLabel is the engine identity.
	EngineLabel string
	// State is the instance state.
	State string
	// PID is the engine process ID (0 when unknown).
	PID int
	// Endpoint is the engine endpoint URL.
	Endpoint string
	// CreatedAt is the RFC3339 creation time ("" when unknown).
	CreatedAt string
	// Managed reports whether the TUI owns the handle (stoppable).
	Managed bool
	// Lease is the underlying external lease (external source only).
	Lease *store.ProcessLease
}

// runHandle is one TUI-owned direct run.
type runHandle struct {
	info   InstanceInfo
	handle adapters.ProcessHandle
	cancel context.CancelFunc
}

// RuntimeManager owns the live server and every direct run.
type RuntimeManager struct {
	svc *Service

	// events is the non-blocking buffered event channel (the TUI drains
	// it with a tea.Cmd subscription).
	events chan RuntimeEvent

	mu sync.Mutex
	// sup is the shared supervisor (created lazily on first use).
	sup *supervisor.Supervisor
	// rt is the running router (nil when stopped).
	rt *router.Router
	// srv is the running HTTP server (nil when stopped).
	srv *http.Server
	// ln is the running listener (nil when stopped).
	ln net.Listener
	// serverRunning tracks the HTTP server lifecycle.
	serverRunning bool
	// serverAuthEnabled tracks the bearer key PRESENCE without ever
	// exposing the key value.
	serverAuthEnabled bool
	// serverAPIKey is the resolved bearer key of the running server. It
	// lives in memory only: it is used for the /v1 probe request header
	// and is NEVER logged, rendered or persisted by the TUI.
	serverAPIKey string
	startedAt    time.Time
	lastError    string
	// provisionedCount/catalogCount are the catalog counts of the
	// running server.
	provisionedCount int
	catalogCount     int
	// runs are the TUI-owned direct runs by instance ID (in-process mode).
	runs map[string]*runHandle
	// detachedServer / detachedMetrics / detachedRuns hold detached
	// (`Setsid: true`) `llmmgr serve` and `llmmgr run` subprocesses that
	// survive TUI detachment and reattach on the next TUI launch.
	detachedServer   *DetachedSession
	detachedMetrics  router.MetricsSnapshot
	lastLoadFailures uint64
	detachedRuns     map[string]DetachedSession
}

// NewRuntimeManager builds the runtime controller over the service.
func NewRuntimeManager(svc *Service) *RuntimeManager {
	return &RuntimeManager{
		svc:          svc,
		events:       make(chan RuntimeEvent, 64),
		runs:         map[string]*runHandle{},
		detachedRuns: map[string]DetachedSession{},
	}
}

// Events returns the event channel (drained by the TUI with a Cmd
// subscription; sends are non-blocking).
func (r *RuntimeManager) Events() <-chan RuntimeEvent { return r.events }

// emit pushes one event without ever blocking the producer.
func (r *RuntimeManager) emit(kind, message, instanceID string) {
	r.emitEvent(RuntimeEvent{Kind: kind, Message: message, InstanceID: instanceID, At: time.Now()})
}

// emitErr pushes one failure/error event without ever blocking the producer.
func (r *RuntimeManager) emitErr(kind, message, instanceID string) {
	r.emitEvent(RuntimeEvent{Kind: kind, Message: message, InstanceID: instanceID, IsError: true, At: time.Now()})
}

func (r *RuntimeManager) emitEvent(ev RuntimeEvent) {
	select {
	case r.events <- ev:
	default:
		// The channel is full: the TUI is behind; dropping a
		// notification is strictly better than blocking an engine
		// lifecycle callback.
	}
}

// handleStateEvent processes a supervisor state transition, surfacing
// startup failures and unexpected crashes in both lastError and the event
// stream (enriched with the engine log's error line when available).
func (r *RuntimeManager) handleStateEvent(e adapters.StateEvent) {
	if e.State == adapters.StateCrashed {
		detail := strings.TrimSpace(e.Message)
		if logErr := r.engineLogErrorSummary(e.InstanceID); logErr != "" {
			if detail == "" {
				detail = logErr
			} else if !strings.Contains(detail, logErr) {
				detail = detail + " — " + logErr
			}
		}
		if detail == "" {
			detail = "engine exited unexpectedly"
		}
		msg := fmt.Sprintf("engine %s failed to start/crashed: %s (press 7 for Logs)", e.InstanceID, detail)
		r.setLastError(msg)
		r.emitErr(EventState, msg, e.InstanceID)
		return
	}
	r.emit(EventState, fmt.Sprintf("%s → %s: %s", e.InstanceID, e.State, e.Message), e.InstanceID)
}

// supervisor lazily builds the shared supervisor with the state-change
// callback wired to the event channel.
func (r *RuntimeManager) supervisor() (*supervisor.Supervisor, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.sup != nil {
		return r.sup, nil
	}
	sup, err := r.svc.NewSupervisor(r.handleStateEvent)
	if err != nil {
		return nil, fmt.Errorf("tui: supervisor: %w", err)
	}
	r.sup = sup
	return sup, nil
}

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

// ---------------------------------------------------------------------------
// Direct model runs.
// ---------------------------------------------------------------------------

// lookupRunModel resolves the model reference of one run: local lookup,
// with the optional pull fallback (the CLI's run resolution prefix). It
// NEVER installs engines.
func (r *RuntimeManager) lookupRunModel(ctx context.Context, opts RunModelOpts) (store.ModelSet, error) {
	models, err := r.svc.ModelManager()
	if err != nil {
		return store.ModelSet{}, err
	}
	ref := strings.TrimSpace(opts.Ref)
	if ref == "" {
		return store.ModelSet{}, errors.New("tui: model reference is required")
	}
	set, err := models.Lookup(ctx, ref)
	if err != nil {
		if !errors.Is(err, modelstore.ErrModelNotFound) || !opts.AllowPull {
			return store.ModelSet{}, fmt.Errorf("tui: resolve model %s: %w", ref, err)
		}
		set, err = models.Pull(ctx, ref, modelstore.PullOptions{Quant: opts.Quant})
		if err != nil {
			return store.ModelSet{}, fmt.Errorf("tui: pull %s: %w", ref, err)
		}
	}
	return set, nil
}

// resolveRun is the shared prefix of StartModelRun: model lookup (with the
// optional pull fallback), profile merging and the deterministic workload
// resolution (engine acquisition allowed — the CLI's run behaviour).
func (r *RuntimeManager) resolveRun(ctx context.Context, opts RunModelOpts) (store.ModelSet, string, adapters.Workload, error) {
	set, err := r.lookupRunModel(ctx, opts)
	if err != nil {
		return store.ModelSet{}, "", adapters.Workload{}, err
	}
	ref := strings.TrimSpace(opts.Ref)

	publicID := strings.TrimSpace(opts.PublicModelID)
	if publicID == "" {
		publicID = DefaultRunAlias(ref, set)
	}
	options, oerr := r.svc.ResolveProfileOptions(opts.ProfileName, opts.Options)
	if oerr != nil {
		return store.ModelSet{}, "", adapters.Workload{}, oerr
	}
	w, err := r.svc.ResolveWorkload(ctx, WorkloadRequest{
		Set:           set,
		EngineBin:     opts.EngineBin,
		EngineFamily:  opts.EngineFamily,
		Variant:       opts.Variant,
		Backend:       opts.Backend,
		Options:       options,
		AllowAcquire:  true,
		PublicModelID: publicID,
	})
	if err != nil {
		return store.ModelSet{}, "", adapters.Workload{}, err
	}
	return set, publicID, w, nil
}

// ExplainRun returns the deterministic engine-selection explain report for
// one run reference WITHOUT starting or installing anything: the model is
// looked up locally (pulled only when opts.AllowPull), and the workload is
// explained through the read-only resolver path (AllowAcquire=false). The
// CLI's run --explain flow never installs engines either.
func (r *RuntimeManager) ExplainRun(ctx context.Context, opts RunModelOpts) (string, error) {
	set, err := r.lookupRunModel(ctx, opts)
	if err != nil {
		return "", err
	}
	ref := strings.TrimSpace(opts.Ref)
	publicID := strings.TrimSpace(opts.PublicModelID)
	if publicID == "" {
		publicID = DefaultRunAlias(ref, set)
	}
	options, oerr := r.svc.ResolveProfileOptions(opts.ProfileName, opts.Options)
	if oerr != nil {
		return "", oerr
	}
	return r.svc.ExplainWorkload(ctx, WorkloadRequest{
		Set:           set,
		EngineBin:     opts.EngineBin,
		EngineFamily:  opts.EngineFamily,
		Variant:       opts.Variant,
		Backend:       opts.Backend,
		Options:       options,
		AllowAcquire:  false,
		PublicModelID: publicID,
	})
}

// StartModelRun resolves the model (pulling it when absent and allowed),
// resolves the workload through the deterministic resolver and starts it
// under the supervisor. A watcher goroutine records exit/crash events.
func (r *RuntimeManager) StartModelRun(ctx context.Context, opts RunModelOpts) (InstanceInfo, error) {
	if selfBin := strings.TrimSpace(r.svc.cfg.SelfBinary); selfBin != "" {
		return r.startDetachedRun(ctx, selfBin, opts)
	}
	set, _, w, err := r.resolveRun(ctx, opts)
	if err != nil {
		return InstanceInfo{}, err
	}
	models, err := r.svc.ModelManager()
	if err != nil {
		return InstanceInfo{}, err
	}

	var sup *supervisor.Supervisor
	if opts.StartupTimeout > 0 {
		sup, err = r.svc.NewSupervisorWithTimeout(opts.StartupTimeout, r.handleStateEvent)
	} else {
		sup, err = r.supervisor()
	}
	if err != nil {
		return InstanceInfo{}, err
	}
	runCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	handle, err := sup.Start(runCtx, w)
	if err != nil {
		cancel()
		return InstanceInfo{}, fmt.Errorf("tui: start engine: %w", err)
	}

	// Record the access (best effort).
	if terr := models.TouchLastUsed(ctx, set.SetDigest); terr != nil {
		r.svc.warn("warning: update last-used: %v", terr)
	}

	info := InstanceInfo{
		InstanceID:  handle.ID(),
		Source:      "tui-run",
		ModelLabel:  ModelDisplayID(set),
		EngineLabel: fmt.Sprintf("%s %s (%s)", w.Engine.Name, w.Engine.Variant, ShortDigest(w.Engine.Digest)),
		State:       string(handle.State()),
		PID:         handle.PID(),
		Endpoint:    handle.Endpoint(),
		CreatedAt:   nowRFC3339(),
		Managed:     true,
	}
	r.mu.Lock()
	r.runs[info.InstanceID] = &runHandle{info: info, handle: handle, cancel: cancel}
	r.mu.Unlock()

	// Watcher: record exit/crash events and forget the handle.
	go func() {
		res := <-handle.Wait()
		r.mu.Lock()
		rh := r.runs[info.InstanceID]
		delete(r.runs, info.InstanceID)
		r.mu.Unlock()
		if rh != nil {
			rh.cancel()
		}
		if res.Intentional {
			r.emit(EventRun, fmt.Sprintf("instance %s stopped", info.InstanceID), info.InstanceID)
			return
		}
		msg := fmt.Sprintf("instance %s exited: code %d", info.InstanceID, res.ExitCode)
		if res.Signal != "" {
			msg += fmt.Sprintf(", signal %s", res.Signal)
		}
		if res.Classified.Class != adapters.ErrClassNone {
			msg += fmt.Sprintf(" [%s: %s]", res.Classified.Class, res.Classified.Summary)
		}
		r.emit(EventRun, msg, info.InstanceID)
	}()

	r.emit(EventRun, fmt.Sprintf("instance %s started (pid %d, %s)", info.InstanceID, info.PID, info.Endpoint), info.InstanceID)
	return info, nil
}

// StopInstance cleanly stops one TUI-owned run handle (in-process or
// detached/reattached).
func (r *RuntimeManager) StopInstance(ctx context.Context, instanceID string) error {
	r.mu.Lock()
	rh, ok := r.runs[instanceID]
	if ok {
		delete(r.runs, instanceID)
	}
	detached, dok := r.detachedRuns[instanceID]
	if dok {
		delete(r.detachedRuns, instanceID)
	}
	r.mu.Unlock()
	if dok {
		shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		defer cancel()
		err := stopVerifiedProcess(shutdownCtx, detached)
		_ = RemoveSession(r.svc.Paths(), detached.ID)
		if err != nil {
			return fmt.Errorf("tui: stop %s: %w", instanceID, err)
		}
		r.emit(EventRun, fmt.Sprintf("instance %s stopped", instanceID), instanceID)
		return nil
	}
	if !ok {
		return fmt.Errorf("tui: instance %q is not managed by the TUI", instanceID)
	}
	shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancel()
	// handle.Stop blocks until the child was reaped, the lease released
	// and the log file closed (reapDone) — the exit result itself is
	// consumed by the run's watcher goroutine. Reading handle.Wait()
	// here would race the watcher for the single buffered result and
	// could deadlock forever.
	err := rh.handle.Stop(shutdownCtx)
	rh.cancel()
	if err != nil {
		return fmt.Errorf("tui: stop %s: %w", instanceID, err)
	}
	r.emit(EventRun, fmt.Sprintf("instance %s stopped", instanceID), instanceID)
	return nil
}

// StopExternalLease safely stops an external leased process: it verifies
// PID + process start identity FIRST (a recycled PID is NEVER signalled),
// then sends SIGTERM.
func (r *RuntimeManager) StopExternalLease(ctx context.Context, lease store.ProcessLease) error {
	if lease.PID <= 0 {
		return fmt.Errorf("tui: lease %s has no live pid", lease.LeaseID)
	}
	startTime, err := store.ReadProcStartTime(lease.PID)
	if err != nil {
		return fmt.Errorf("tui: lease %s: process %d is gone: %w", lease.LeaseID, lease.PID, err)
	}
	if startTime != lease.ProcStartTime {
		return fmt.Errorf("tui: lease %s: pid %d was recycled (start time mismatch); refusing to signal it", lease.LeaseID, lease.PID)
	}
	proc, err := os.FindProcess(lease.PID)
	if err != nil {
		return fmt.Errorf("tui: lease %s: find process %d: %w", lease.LeaseID, lease.PID, err)
	}
	if err := proc.Signal(syscall.SIGTERM); err != nil {
		return fmt.Errorf("tui: lease %s: signal %d: %w", lease.LeaseID, lease.PID, err)
	}
	r.emit(EventRun, fmt.Sprintf("sent SIGTERM to external lease %s (pid %d)", lease.LeaseID, lease.PID), lease.LeaseID)
	return nil
}

// ListInstances combines the TUI-managed handles (in-process + detached/
// reattached) with the reconciled external leases into unified instance rows.
func (r *RuntimeManager) ListInstances(ctx context.Context) []InstanceInfo {
	r.mu.Lock()
	managed := make(map[string]InstanceInfo, len(r.runs)+len(r.detachedRuns))
	// suppressedLeases deduplicates external engineInventory leases that
	// belong to one of our detached `llmmgr run` sessions.
	suppressedLeases := make(map[string]bool, len(r.runs)+len(r.detachedRuns))
	for id, rh := range r.runs {
		info := rh.info
		info.State = string(rh.handle.State())
		info.PID = rh.handle.PID()
		managed[id] = info
		suppressedLeases[id] = true
	}
	for id, ds := range r.detachedRuns {
		managed[id] = InstanceInfo{
			InstanceID:  ds.ID,
			LogID:       ds.LogID,
			Source:      "tui-run",
			ModelLabel:  ds.ModelLabel,
			EngineLabel: ds.EngineLabel,
			State:       "ready",
			PID:         ds.PID,
			Endpoint:    ds.Address,
			CreatedAt:   ds.StartedAt,
			Managed:     true,
		}
		suppressedLeases[id] = true
		if ds.InstanceID != "" {
			suppressedLeases[ds.InstanceID] = true
		}
	}
	serverRunning := r.serverRunning
	serverAddress := ""
	serverPID := os.Getpid()
	serverLogID := ""
	var serverMetrics router.MetricsSnapshot
	switch {
	case r.detachedServer != nil:
		serverAddress = r.detachedServer.Address
		serverPID = r.detachedServer.PID
		serverLogID = r.detachedServer.LogID
		serverMetrics = r.detachedMetrics
	case r.ln != nil:
		serverAddress = r.ln.Addr().String()
	}
	if r.rt != nil {
		serverMetrics = r.rt.MetricsSnapshot()
	}
	serverStartedAt := r.startedAt
	r.mu.Unlock()

	out := make([]InstanceInfo, 0, len(managed)+4)
	if serverRunning {
		out = append(out, InstanceInfo{
			InstanceID:  "router-server",
			LogID:       serverLogID,
			Source:      "tui-router",
			ModelLabel:  fmt.Sprintf("%d catalog model(s)", serverMetrics.CatalogModelsTotal),
			EngineLabel: fmt.Sprintf("%d resident, %d in-flight", serverMetrics.ActiveResidents, serverMetrics.InFlightRequests),
			State:       "running",
			PID:         serverPID,
			Endpoint:    "http://" + serverAddress,
			CreatedAt:   serverStartedAt.Format(time.RFC3339),
			Managed:     true,
		})
	}
	for _, info := range managed {
		out = append(out, info)
	}

	// External leases: every persisted lease NOT owned by this TUI.
	sup, err := r.supervisor()
	if err == nil {
		if leases, lerr := sup.ListLeases(ctx); lerr == nil {
			// Resolve human-readable model and engine names from local inventories.
			modelByDigest, engineByDigest := r.svc.digestLabels(ctx)

			for i := range leases {
				l := leases[i]
				if suppressedLeases[l.LeaseID] {
					continue
				}
				leaseCopy := l

				modelLabel := ShortDigest(l.ModelSetDigest)
				if name, ok := modelByDigest[l.ModelSetDigest]; ok && name != "" {
					modelLabel = name
				}

				engineLabel := ShortDigest(l.EngineDigest)
				if name, ok := engineByDigest[l.EngineDigest]; ok && name != "" {
					engineLabel = name
				}

				out = append(out, InstanceInfo{
					InstanceID:  l.LeaseID,
					LogID:       l.LeaseID,
					Source:      "external",
					ModelLabel:  modelLabel,
					EngineLabel: engineLabel,
					State:       l.State,
					PID:         l.PID,
					Endpoint:    l.Endpoint,
					CreatedAt:   l.CreatedAt,
					Managed:     false,
					Lease:       &leaseCopy,
				})
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].InstanceID < out[j].InstanceID })
	return out
}

// HasActiveRuntime reports whether the server is running or any direct run
// (in-process or detached/reattached) is active (the quit prompt gate).
func (r *RuntimeManager) HasActiveRuntime() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.serverRunning || len(r.runs) > 0 || len(r.detachedRuns) > 0
}

// ShutdownAll cleanly stops the HTTP server, closes the router, stops every
// TUI-owned run (in-process and detached/reattached) and shuts every
// supervised engine down: zero orphan engine processes survive TUI exit.
func (r *RuntimeManager) ShutdownAll(ctx context.Context) error {
	shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancel()

	var errs []string

	// TUI-owned runs first (so their leases disappear before the
	// supervisor shutdown sweep).
	r.mu.Lock()
	ids := make([]string, 0, len(r.runs)+len(r.detachedRuns))
	for id := range r.runs {
		ids = append(ids, id)
	}
	for id := range r.detachedRuns {
		ids = append(ids, id)
	}
	r.mu.Unlock()
	for _, id := range ids {
		if err := r.StopInstance(shutdownCtx, id); err != nil {
			errs = append(errs, err.Error())
		}
	}

	if r.ServerStatus().Running {
		if err := r.StopServer(shutdownCtx); err != nil {
			errs = append(errs, err.Error())
		}
	}

	r.mu.Lock()
	sup := r.sup
	r.sup = nil
	r.mu.Unlock()
	if sup != nil {
		if err := sup.ShutdownAll(shutdownCtx); err != nil {
			errs = append(errs, fmt.Sprintf("engine shutdown: %v", err))
		}
	}
	if len(errs) > 0 {
		return fmt.Errorf("tui: shutdown: %s", strings.Join(errs, "; "))
	}
	return nil
}

// DefaultRunAlias derives the router-facing public model ID from the user
// query (the CLI's defaultRunAlias).
func DefaultRunAlias(query string, set store.ModelSet) string {
	id := strings.TrimPrefix(query, "hf:")
	id = strings.TrimPrefix(id, "local:")
	id = sanitizeRunAlias(id)
	if id == "" {
		id = sanitizeRunAlias(set.Repo)
	}
	return id
}

func sanitizeRunAlias(id string) string {
	var b strings.Builder
	b.Grow(len(id))
	for i := 0; i < len(id); i++ {
		if c := id[i]; c > 0x20 && c != 0x7f && c != ',' {
			b.WriteByte(c)
		}
	}
	return b.String()
}

// splitBind splits a "host:port" bind string, applying the documented
// default for empty or malformed values.
func splitBind(bind string) (string, int) {
	bind = strings.TrimSpace(bind)
	if bind == "" {
		return "127.0.0.1", 8080
	}
	h, p, err := net.SplitHostPort(bind)
	if err != nil {
		return "127.0.0.1", 8080
	}
	port, err := strconv.Atoi(p)
	if err != nil || port < 0 || port > 65535 {
		return "127.0.0.1", 8080
	}
	return h, port
}
