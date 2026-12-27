package tui

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/router"
)

// ---------------------------------------------------------------------------
// Router server control.
// ---------------------------------------------------------------------------

var errServerTransition = errors.New("tui: the router server is already starting or stopping")

func (r *RuntimeManager) beginServerTransitionLocked() {
	r.serverGeneration++
	r.serverTransition = make(chan struct{})
}

func (r *RuntimeManager) endServerTransition() {
	r.mu.Lock()
	close(r.serverTransition)
	r.serverTransition = nil
	r.mu.Unlock()
}

// Forget all session-specific state together, including metrics observed
// by a previous detached child. The caller owns any remaining shutdown work.
func (r *RuntimeManager) clearServerLocked() {
	r.srv, r.rt, r.serverSup, r.ln = nil, nil, nil, nil
	r.stopWorker = nil
	r.serverRunning = false
	r.serverAuthEnabled = false
	r.serverAPIKey = ""
	r.startedAt = time.Time{}
	r.provisionedCount, r.catalogCount = 0, 0
	r.detachedServer = nil
	r.detachedMetrics = router.MetricsSnapshot{}
	r.metricsUnavailable, r.clusterKnown = false, false
	r.lastLoadFailures = 0
}

// StartServer validates the bind policy, builds the strict no-download
// serve catalog, creates the router and starts the HTTP server. It never
// logs or displays the API key.
func (r *RuntimeManager) StartServer(ctx context.Context, opts ServerStartOpts) error {
	r.mu.Lock()
	if r.serverTransition != nil {
		r.mu.Unlock()
		return errServerTransition
	}
	if r.serverRunning {
		r.mu.Unlock()
		return errors.New("tui: the router server is already running")
	}
	r.beginServerTransitionLocked()
	r.mu.Unlock()
	defer r.endServerTransition()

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

	saved, err := r.svc.Paths().LoadCredentials()
	if err != nil {
		return err
	}
	credentials := saved.Resolve(cfg.Router, opts.APIKey, opts.ClusterToken)
	key := credentials.APIKey
	cluster, err := internalapp.ResolveCluster(cfg.Cluster, opts.Cluster, bindHost, credentials)
	if err != nil {
		r.setLastError(err.Error())
		return err
	}
	if opts.Cluster == nil {
		opts.Cluster = &cfg.Cluster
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

	// Refresh external-engines.toml once into a single immutable snapshot so
	// catalog construction and the supervisor adapter registry never diverge
	// (invalid configs warn non-fatally and keep the last valid snapshot).
	extSnap, extErr := r.svc.ReloadExternalEnginesSnapshot()
	if extErr != nil {
		r.svc.warn("warning: external-engines.toml: %v", extErr)
	}

	// Catalog: strict, no-download resolution of every configured entry against
	// the single validated external-engines snapshot.
	plan, err := r.svc.workloadsWithExternal(&extSnap).PrepareServeCatalog(ctx)
	if err != nil {
		r.setLastError(err.Error())
		return err
	}
	entries := plan.Entries
	catalog, err := router.NewCatalog(entries...)
	if err != nil {
		r.setLastError(err.Error())
		return err
	}

	effectiveStartupTimeout := internalapp.ServeStartupTimeout(resolvedOpts.LoadTimeout, resolvedOpts.StartupTimeout)
	explicitStartupTimeout := resolvedOpts.StartupTimeout > 0
	extReg := r.svc.AdapterRegistryForExternal(extSnap)
	var sup *supervisor.Supervisor
	if effectiveStartupTimeout > 0 {
		var supOpts []supervisor.Option
		if explicitStartupTimeout {
			supOpts = append(supOpts, supervisor.WithExplicitStartupTimeout(effectiveStartupTimeout))
		}
		sup, err = r.svc.newSupervisor(extReg, effectiveStartupTimeout, r.handleStateEvent, supOpts...)
	} else {
		sup, err = r.supervisor()
		if err == nil {
			sup.UpdateRegistry(extReg)
		}
	}
	if err != nil {
		r.setLastError(err.Error())
		return err
	}
	keepDigests := registerExternalCatalogAdapters(sup, entries)
	sup.PruneDigestAdapters(keepDigests)

	routerCfg := router.Config{
		Cluster:         cluster,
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
		ledger := router.LedgerFromSnapshot(snap, router.DefaultHeadroomPercent)
		if untracked := untrackedLedgerBackend(entries, ledger); untracked != "" {
			r.svc.warn("warning: backend %q reports no per-device VRAM capacity; running max-loaded %d with slot-count scheduling", untracked, maxLoaded)
		} else {
			routerCfg.Ledger = ledger
		}
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		r.setLastError(err.Error())
		return fmt.Errorf("tui: listen %s: %w", addr, err)
	}
	rt, err := router.NewRouter(routerCfg, catalog, sup)
	if err != nil {
		_ = ln.Close()
		r.setLastError(err.Error())
		return fmt.Errorf("tui: router: %w", err)
	}

	prov := plan.Provisioned
	srv := &http.Server{Handler: rt.Handler(), ReadHeaderTimeout: 30 * time.Second}
	r.verifyPending(rt, sup, plan)
	r.mu.Lock()
	r.clearServerLocked()
	r.rt = rt
	r.serverSup = sup
	r.srv = srv
	r.ln = ln
	r.serverRunning = true
	r.serverAuthEnabled = key != ""
	r.serverAPIKey = key
	r.startedAt = time.Now()
	r.lastError = ""
	r.provisionedCount = prov
	r.catalogCount = len(entries)
	if cluster.Join != "" || cluster.MeshPeers != "" {
		r.stopWorker = rt.StartWorker(context.Background(), ln.Addr().(*net.TCPAddr).Port, func(ok bool) {
			if ok && cluster.MeshPeers != "" {
				r.emit(EventServer, "registered with all mesh peers", "")
			} else if ok {
				r.emit(EventServer, "registered with cluster master", "")
			} else {
				r.emit(EventServer, "cluster registration failed, retrying", "")
			}
		})
	}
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
		if r.srv != srv {
			r.mu.Unlock()
			return
		}
		stopWorker := r.stopWorker
		r.clearServerLocked()
		r.lastError = fmt.Sprintf("serve: %v", err)
		r.mu.Unlock()
		if stopWorker != nil {
			stopWorker()
		}
		closeCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		_ = rt.Close(closeCtx)
		cancel()
		r.emit(EventServer, fmt.Sprintf("server error: %v", err), "")
	}()

	r.emit(EventServer, fmt.Sprintf("server started · Bind: %s (%d local catalog model(s), %d provisioned)",
		ln.Addr().String(), len(entries), prov), "")
	return nil
}

func (r *RuntimeManager) verifyPending(rt *router.Router, sup *supervisor.Supervisor, plan *internalapp.PreparedCatalog) {
	if plan.Resolve == nil {
		return
	}
	rt.VerifyPending(plan.Resolve, func(entry router.CatalogEntry) {
		registerExternalCatalogAdapters(sup, []router.CatalogEntry{entry})
		if !entry.Provisioned {
			r.emitErr(EventServer, fmt.Sprintf("catalog %s: %s", entry.PublicID, entry.ProvisionError), "")
			return
		}
		r.emit(EventServer, "catalog "+entry.PublicID+" provisioned", "")
	})
}

// registerExternalCatalogAdapters pins each provisioned external catalog
// entry's immutable adapter to its exact engine identity digest on sup so
// concurrent reloads never cross-wire old and new external engine configs.
// It returns the set of active external identity digests for pruning stale
// digest adapters via sup.PruneDigestAdapters.
func registerExternalCatalogAdapters(sup *supervisor.Supervisor, entries []router.CatalogEntry) map[string]struct{} {
	keep := make(map[string]struct{})
	for _, entry := range entries {
		if !entry.Provisioned || entry.Adapter == nil || entry.Workload.Engine.Digest == "" {
			continue
		}
		if entry.Workload.Engine.Origin == adapters.OriginExternal {
			keep[entry.Workload.Engine.Digest] = struct{}{}
			if sup != nil {
				sup.RegisterDigestAdapter(entry.Workload.Engine.Digest, entry.Adapter)
			}
		}
	}
	return keep
}

// untrackedLedgerBackend returns the first provisioned catalog backend that
// needs GPU VRAM reservations but has no device entries in ledger. Entries
// with ExclusiveAll (such as external engines on untracked backends) are
// skipped so global managed-engine ledger accounting remains active.
func untrackedLedgerBackend(entries []router.CatalogEntry, ledger *router.ResourceLedger) string {
	if ledger == nil {
		return ""
	}
	kinds := map[router.DeviceKind]bool{}
	for _, d := range ledger.Snapshot() {
		kinds[d.Kind] = true
	}
	for _, e := range entries {
		if !e.Provisioned || e.ExclusiveAll {
			continue
		}
		b := strings.TrimSpace(e.Workload.Engine.Backend)
		if b == "" || b == "cpu" || b == "metal" {
			continue
		}
		if !kinds[router.DeviceKind(b)] {
			return b
		}
	}
	return ""
}

// serveBodyLimits maps the --max-body-mb option onto the router body
// budget with the CLI's serve rule (cmd_serve.go): the per-request limit
// is maxBodyMB MiB and the global concurrent body budget is 4× it.
func serveBodyLimits(maxBodyMB int) (perRequest, concurrent int64) {
	perRequest = int64(maxBodyMB) << 20
	concurrent = 4 * perRequest
	return perRequest, concurrent
}

// StopServer gracefully shuts down the HTTP server and closes the router
// (bounded timeout). Direct runs are untouched.
func (r *RuntimeManager) StopServer(ctx context.Context) error {
	r.mu.Lock()
	if r.serverTransition != nil {
		r.mu.Unlock()
		return errServerTransition
	}
	if !r.serverRunning {
		r.mu.Unlock()
		return errors.New("tui: the router server is not running")
	}
	r.beginServerTransitionLocked()
	srv, rt, stopWorker := r.srv, r.rt, r.stopWorker
	detached := r.detachedServer
	r.clearServerLocked()
	r.mu.Unlock()
	defer r.endServerTransition()

	if detached != nil {
		if err := RemoveSession(r.svc.Paths(), detached.ID); err != nil {
			r.svc.warn("remove stopping router session: %v", err)
		}
	}
	if stopWorker != nil {
		stopWorker()
	}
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

// ReloadServerCatalog reloads external-engines.toml safely (preserving the
// last valid external configuration on validation failure), rebuilds the serve
// catalog (strict no-download), updates the supervisor's adapter registry and
// digest-pinned external adapters, and hot-swaps the catalog into the running
// router without dropping active streams.
func (r *RuntimeManager) ReloadServerCatalog(ctx context.Context) (int, int, error) {
	// Serialize detached signals too. Each request needs a fresh baseline
	// and must observe its own outcome before the next signal is sent.
	r.catalogMu.Lock()
	defer r.catalogMu.Unlock()
	if err := ctx.Err(); err != nil {
		return 0, 0, err
	}
	r.mu.Lock()
	rt := r.rt
	sup := r.serverSup
	var detached *DetachedSession
	if r.detachedServer != nil {
		cp := *r.detachedServer
		detached = &cp
	}
	key := r.serverAPIKey
	r.mu.Unlock()
	if detached != nil {
		// The child refreshes its own prober. Let the next local display
		// scan retry a failed probe too, retaining successful snapshots.
		r.svc.prober.InvalidateFailedVulkan()
		return r.reloadDetachedServer(ctx, *detached, key)
	}
	if rt == nil {
		return 0, 0, errors.New("tui: the router server is not running")
	}
	extSnap, err := r.svc.ReloadExternalEnginesSnapshot()
	if err != nil {
		rt.RecordCatalogReloadFailure()
		msg := fmt.Sprintf("external-engines.toml reload failed (keeping previous valid config): %v", err)
		r.svc.warn("warning: %s", msg)
		r.emitErr(EventServer, msg, "")
		return 0, 0, fmt.Errorf("tui: %s", msg)
	}
	plan, err := r.svc.workloadsWithExternal(&extSnap).PrepareServeCatalog(ctx)
	if err != nil {
		rt.RecordCatalogReloadFailure()
		return 0, 0, err
	}
	entries := plan.Entries
	var keepDigests map[string]struct{}
	if sup != nil {
		keepDigests = registerExternalCatalogAdapters(sup, entries)
		sup.UpdateRegistry(r.svc.AdapterRegistryForExternal(extSnap))
	}
	if err := rt.ReloadCatalog(entries...); err != nil {
		return 0, 0, fmt.Errorf("tui: catalog reload rejected: %w", err)
	}
	if sup != nil {
		sup.PruneDigestAdapters(keepDigests)
	}
	r.verifyPending(rt, sup, plan)
	prov := plan.Provisioned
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
		st.MetricsUnavailable = r.metricsUnavailable
		st.ClusterPending = !r.metricsUnavailable && !r.clusterKnown && st.Metrics.Cluster == nil
	case r.ln != nil:
		st.Address = r.ln.Addr().String()
	}
	if r.rt != nil {
		st.Metrics = r.rt.MetricsSnapshot()
		st.ProvisionedCount = st.Metrics.CatalogModelsProvisioned
		st.TotalCatalogCount = st.Metrics.CatalogModelsTotal
		st.Metrics.Cluster = r.rt.ClusterStatus()
	}
	return st
}

// ServerAPIKey returns the in-memory bearer key of the running router server
// (empty when auth is disabled or the server is stopped). Never logged or
// rendered by the TUI.
func (r *RuntimeManager) ServerAPIKey() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.serverAPIKey
}

// localRouterTransport dials the managed local/LAN router directly without
// honoring HTTP_PROXY, ensuring saved bearer keys never traverse an ambient
// proxy. Combined with CheckRedirect below, credentials also never follow
// redirects.
var localRouterTransport = &http.Transport{
	DialContext: (&net.Dialer{
		Timeout:   5 * time.Second,
		KeepAlive: 30 * time.Second,
	}).DialContext,
	MaxIdleConns:    16,
	IdleConnTimeout: 30 * time.Second,
}

func localRouterHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout:   timeout,
		Transport: localRouterTransport,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

// ProbeServer issues a GET request against the currently running managed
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
	url := routerEndpoint(addr) + path
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", fmt.Errorf("tui: probe %s: %w", url, err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	client := localRouterHTTPClient(10 * time.Second)
	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("tui: probe %s: %w", url, err)
	}
	defer internalapp.CloseRouterResponse(resp)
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
