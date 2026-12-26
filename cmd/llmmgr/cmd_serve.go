package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
	"github.com/mavericm1/llm-manager/internal/tui"
)

// serveCommand implements `llmmgr serve` (ARCHITECTURE.md §9): the
// OpenAI-compatible router over the downloadableModels.json catalog with
// strict no-download resolution. Entries whose model set or engine is not
// provisioned stay registered (visible on GET /v1/models as missing) and
// answer inference with an actionable 503 — the router never downloads.
//
// The API key is resolved from --api-key, then LLMMGR_API_KEY, then the
// configured router API-key environment variable, then credentials.toml. The bind policy is
// validated BEFORE binding and the key is never printed. SIGHUP hot-reloads
// the catalog from downloadableModels.json (atomic, no-download, never
// interrupting active streams). SIGINT/SIGTERM shut the HTTP server, the
// router and every supervised engine down cleanly.
func serveCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	host := fs.String("host", "", "bind host (default: config router.bind host)")
	port := fs.Int("port", -1, "bind port; 0 selects an ephemeral port (default: config router.bind port)")
	standalone := fs.Bool("standalone", false, "disable saved cluster settings for this launch")
	mesh := fs.String("mesh", "", "advertise local models to comma-separated peer URLs and route across live peers")
	master := fs.Bool("cluster-master", false, "aggregate workers (cluster token from environment or credentials.toml)")
	prefix := fs.Bool("prefix-worker-models", app.Config.Cluster.PrefixWorkerModels, "prefix worker model IDs with hostname and address tag on a master or mesh node")
	replicate := fs.Bool("replicate-on-busy", app.Config.Cluster.ReplicateOnBusy, "load another replica on a free host when model slots are busy (master or mesh)")
	join := fs.String("join", "", "register with a cluster master URL")
	apiKey := fs.String("api-key", "", "bearer API key (else environment, then credentials.toml)")
	idleTTLFlag := fs.Duration("idle-ttl", 0, "unload idle engines after this duration, e.g. 30s, 5m (default: config router.idle_ttl_seconds, else 5m)")
	loadTimeout := fs.Duration("load-timeout", 0, fmt.Sprintf("bound waiting for engine readiness or a free slot per request, 504 on expiry (default: config router.load_timeout_seconds, else %dm)", router.DefaultLoadTimeout/time.Minute))
	startupTimeout := fs.Duration("startup-timeout", 0, "bound engine startup readiness timeout (default: config router.startup_timeout_seconds, else max(5m, --load-timeout))")
	orphanLoadGrace := fs.Duration("orphan-load-grace", 0, "keep an in-flight cold load alive for retries after its last waiter leaves (default: config router.orphan_load_grace_seconds, else 30s; <0 disables)")
	minResidency := fs.Duration("min-residency", 0, "minimum time a resident engine stays before a switch (default: config router.min_residency_seconds, else 10s)")
	maxQueue := fs.Int("max-queue", 0, "maximum queued waiters; 429 beyond (default: config router.max_queue, else 32)")
	maxBodyMB := fs.Int("max-body-mb", 0, "per-request body limit in MiB; 413 beyond (default: config router.max_body_mb, else 16)")
	maxLoaded := fs.Int("max-loaded", 0, "number of concurrently resident models, >= 1 (default: config router.max_loaded, else 1)")
	placementPolicy := fs.String("placement-policy", "", `multi-GPU placement policy: "single-first" (default), "tensor-split" or "cpu-only" (default: config router.placement_policy)`)
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr serve [options]\n\nUse Bearer authentication for protected routes. Anthropic POST routes also\naccept the same key in x-api-key. See llmmgr catalog list --endpoints for POST\npaths and llmmgr catalog list --operations for WebSocket discovery.\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	applyCommonFlagValues(app, registryURL, channel, pubkeys)

	// Multi-model residency (workstream 3E): --max-loaded wins over the
	// configured router.max_loaded (validated >= 1 at config load, default
	// 1); negative values are rejected before anything else runs.
	resolvedMaxLoaded := app.Config.Router.MaxLoaded
	if *maxLoaded != 0 {
		resolvedMaxLoaded = *maxLoaded
	}
	if resolvedMaxLoaded < 1 {
		return fail(app, fmt.Errorf("invalid --max-loaded %d: must be >= 1", resolvedMaxLoaded))
	}
	policyRaw := strings.TrimSpace(*placementPolicy)
	if policyRaw == "" {
		policyRaw = strings.TrimSpace(app.Config.Router.PlacementPolicy)
	}
	policy := router.PlacementPolicy(policyRaw)
	switch policy {
	case "", router.PolicySingleFirst, router.PolicyTensorSplit, router.PolicyCPUOnly:
	default:
		return fail(app, fmt.Errorf("invalid --placement-policy %q: want \"single-first\", \"tensor-split\" or \"cpu-only\"", policyRaw))
	}

	// Bind address: explicit flags win, then the configured bind, then
	// the documented default.
	bindHost, bindPort := splitBind(app.Config.Router.Bind)
	if h := strings.TrimSpace(*host); h != "" {
		bindHost = h
	}
	if *port >= 0 {
		bindPort = *port
	}
	if bindPort < 0 || bindPort > 65535 {
		return fail(app, fmt.Errorf("invalid bind port %d", bindPort))
	}
	addr := net.JoinHostPort(bindHost, strconv.Itoa(bindPort))

	saved, err := app.BasePaths().LoadCredentials()
	if err != nil {
		return fail(app, err)
	}
	credentials := saved.Resolve(app.Config.Router, *apiKey, "")
	key := credentials.APIKey
	var override *config.ClusterConfig
	roles := 0
	meshSet, joinSet := flagExplicitlySet(fs, "mesh"), flagExplicitlySet(fs, "join")
	for _, selected := range []bool{*standalone, *master, meshSet, joinSet} {
		if selected {
			roles++
		}
	}
	if roles > 1 {
		return fail(app, errors.New("choose only one of --standalone, --cluster-master, --mesh or --join"))
	}
	switch {
	case *standalone:
		override = &config.ClusterConfig{Role: config.ClusterRoleStandalone}
	case *master:
		override = &config.ClusterConfig{Role: config.ClusterRoleMaster, PrefixWorkerModels: *prefix, ReplicateOnBusy: *replicate}
	case meshSet:
		override = &config.ClusterConfig{Role: config.ClusterRoleMesh, MeshPeers: *mesh, PrefixWorkerModels: *prefix, ReplicateOnBusy: *replicate}
	case joinSet:
		override = &config.ClusterConfig{Role: config.ClusterRoleWorker, Join: *join}
	}
	savedCluster := app.Config.Cluster
	savedCluster.PrefixWorkerModels = *prefix
	savedCluster.ReplicateOnBusy = *replicate
	cluster, err := internalapp.ResolveCluster(savedCluster, override, bindHost, credentials)
	if err != nil {
		return fail(app, err)
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	// Read and validate external-engines.toml ONCE into a single immutable
	// snapshot so startup catalog resolution and supervisor adapter registry
	// share the exact same configuration even if the file is edited on disk
	// concurrently. An invalid file warns while keeping managed entries serving.
	extSnap, extErr := config.LoadExternalEngines(app.BasePaths().ExternalEnginesFile())
	if extErr != nil {
		app.recordExternalEnginesError(extErr)
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: external-engines.toml load failed (%v); external catalog entries will be unprovisioned\n", extErr)
		extSnap = app.ExternalEnginesSnapshot()
	} else {
		app.setExternalEnginesSnapshot(extSnap)
	}

	// Catalog: strict, no-download resolution of every configured entry using
	// the exact external engine snapshot loaded above.
	plan, err := app.prepareServeCatalog(ctx, &extSnap)
	if err != nil {
		return fail(app, err)
	}
	entries := plan.Entries
	catalog, err := router.NewCatalog(entries...)
	if err != nil {
		return fail(app, err)
	}

	// Resolve optional router timing/queue/body overrides with precedence:
	// explicit CLI flag > config.toml [router] > built-in default.
	explicitStartup := flagExplicitlySet(fs, "startup-timeout") && *startupTimeout > 0
	resolvedLoadTimeout := time.Duration(app.Config.Router.LoadTimeoutSeconds) * time.Second
	if *loadTimeout > 0 {
		resolvedLoadTimeout = *loadTimeout
	}
	resolvedStartupTimeout := time.Duration(app.Config.Router.StartupTimeoutSeconds) * time.Second
	if *startupTimeout > 0 {
		resolvedStartupTimeout = *startupTimeout
	}
	resolvedOrphanLoadGrace := time.Duration(app.Config.Router.OrphanLoadGraceSeconds) * time.Second
	if *orphanLoadGrace != 0 {
		resolvedOrphanLoadGrace = *orphanLoadGrace
	}
	resolvedMinResidency := time.Duration(app.Config.Router.MinResidencySeconds) * time.Second
	if *minResidency > 0 {
		resolvedMinResidency = *minResidency
	}
	resolvedMaxQueue := app.Config.Router.MaxQueue
	if *maxQueue > 0 {
		resolvedMaxQueue = *maxQueue
	}
	resolvedMaxBodyMB := app.Config.Router.MaxBodyMB
	if *maxBodyMB > 0 {
		resolvedMaxBodyMB = *maxBodyMB
	}

	effectiveStartupTimeout := internalapp.ServeStartupTimeout(resolvedLoadTimeout, resolvedStartupTimeout)
	var supOpts []supervisor.Option
	if explicitStartup {
		supOpts = append(supOpts, supervisor.WithExplicitStartupTimeout(effectiveStartupTimeout))
	}
	sup, err := app.SupervisorWithOptions(effectiveStartupTimeout, internalapp.AdapterRegistryWithExternal(extSnap), supOpts...)
	if err != nil {
		return fail(app, err)
	}
	registerCatalogExternalAdapters(sup, entries)

	idleTTL := time.Duration(app.Config.Router.IdleTTLSeconds) * time.Second
	if *idleTTLFlag > 0 {
		idleTTL = *idleTTLFlag
	}
	routerCfg := router.Config{
		Cluster:         cluster,
		MaxLoaded:       resolvedMaxLoaded,
		MaxQueueDepth:   resolvedMaxQueue,
		LoadTimeout:     resolvedLoadTimeout,
		OrphanLoadGrace: resolvedOrphanLoadGrace,
		MinResidency:    resolvedMinResidency,
		IdleTTL:         idleTTL,
		APIKey:          key,
		Host:            bindHost,
		PlacementPolicy: policy,
	}
	// Multi-model residency (workstream 3E): reservation-backed admission
	// needs a per-device capacity ledger — probe the hardware once at
	// startup. max-loaded=1 keeps the exact single-resident scheduling
	// (no ledger). The ledger books the documented 5% safety headroom
	// (router.DefaultHeadroomPercent): UsableBytes is floored to 95% of
	// the observed capacity so serve never books 100.0% of VRAM/RAM.
	//
	// Backends whose VRAM cannot be queried via hwdetect (Vulkan, SYCL,
	// ROCm without reported VRAM) have no ledger device entries (honest
	// absence, never fabricated capacity). When a provisioned catalog entry
	// targets such a backend, fall back to slot-count scheduling with a
	// clear warning rather than failing every inference request with 503.
	if resolvedMaxLoaded > 1 {
		snap, err := app.Prober().Detect(ctx)
		if err != nil {
			return fail(app, fmt.Errorf("hardware probe for multi-model residency (max-loaded %d): %w", resolvedMaxLoaded, err))
		}
		ledger := router.LedgerFromSnapshot(snap, router.DefaultHeadroomPercent)
		if untracked := untrackedLedgerBackend(entries, ledger); untracked != "" {
			_, _ = fmt.Fprintf(app.Stderr,
				"llmmgr: warning: backend %q reports no per-device VRAM capacity; running max-loaded %d with slot-count scheduling instead of VRAM ledger reservations\n",
				untracked, resolvedMaxLoaded)
		} else {
			routerCfg.Ledger = ledger
		}
	}
	// --max-body-mb scales both body bounds at the documented 4:1
	// concurrent:request ratio (router defaults 64 MiB / 16 MiB).
	if resolvedMaxBodyMB > 0 {
		routerCfg.MaxRequestBodyBytes = int64(resolvedMaxBodyMB) << 20
		routerCfg.MaxConcurrentBodyBytes = (4 * int64(resolvedMaxBodyMB)) << 20
	}
	rt, err := router.NewRouter(routerCfg, catalog, sup)
	if err != nil {
		return fail(app, err)
	}

	return app.serveRouter(ctx, rt, sup, plan, routerCfg, func() (net.Listener, error) {
		return net.Listen("tcp", addr)
	})
}

// serveRouter owns the live router from binding through final shutdown.
func (app *App) serveRouter(ctx context.Context, rt *router.Router, sup *supervisor.Supervisor,
	plan *internalapp.PreparedCatalog, routerCfg router.Config, listen func() (net.Listener, error)) (code int) {
	// A failed bind or Accept still owns the router's independent lifetime.
	defer func() {
		closeCtx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		if err := rt.Close(closeCtx); err != nil {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: router close: %v\n", err)
		}
		if err := sup.ShutdownAll(closeCtx); err != nil {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: engine shutdown: %v\n", err)
		}
		if code == 0 {
			_, _ = fmt.Fprintln(app.Stdout, "llmmgr: stopped")
		}
	}()
	cluster, key, resolvedMaxLoaded := routerCfg.Cluster, routerCfg.APIKey, routerCfg.MaxLoaded
	ln, err := listen()
	if err != nil {
		return fail(app, err)
	}

	// Catalog hot-reload on SIGHUP (operator workflow: edit
	// downloadableModels.json and/or external-engines.toml, then
	// `kill -HUP <pid>`). The reload is strictly no-download
	// (prepareServeCatalog), fully validated before the atomic swap (an invalid
	// external-engines.toml or catalog leaves the previous working catalog
	// and external engine configuration active), and never interrupts active
	// streams or resident slots.
	sighupCh := make(chan os.Signal, 1)
	signal.Notify(sighupCh, syscall.SIGHUP)
	defer signal.Stop(sighupCh)
	app.verifyPending(rt, sup, plan)
	reloadCtx, stopReload := context.WithCancel(ctx)
	var reload sync.WaitGroup
	reload.Go(func() { watchCatalogReload(app, reloadCtx, rt, sup, sighupCh) })

	if cluster.MeshPeers != "" {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: cluster mesh (prefix-worker-models=%t, replicate-on-busy=%t)\n", cluster.PrefixWorkerModels, cluster.ReplicateOnBusy)
	} else if routerCfg.Cluster.Master {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: cluster master (replicate-on-busy=%t)\n", routerCfg.Cluster.ReplicateOnBusy)
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: serving %d catalog model(s) (%d provisioned) on http://%s\n",
		len(plan.Entries), plan.Provisioned, ln.Addr().String())
	if resolvedMaxLoaded > 1 {
		if routerCfg.Ledger != nil {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: multi-model residency enabled (max-loaded %d, reservation-backed admission)\n", resolvedMaxLoaded)
		} else {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: multi-model residency enabled (max-loaded %d, slot-count admission)\n", resolvedMaxLoaded)
		}
	}
	if key != "" {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: bearer API key enabled (never printed)")
	} else {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no API key configured; loopback-only bind policy applies")
	}

	reqBaseCtx, cancelRequests := context.WithCancel(context.Background())
	defer cancelRequests()
	srv := &http.Server{
		Handler:           rt.Handler(),
		ReadHeaderTimeout: 30 * time.Second,
		BaseContext:       func(net.Listener) context.Context { return reqBaseCtx },
	}
	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ln) }()

	if cluster.Join != "" || cluster.MeshPeers != "" {
		stopWorker := rt.StartWorker(ctx, ln.Addr().(*net.TCPAddr).Port, func(online bool) {
			if online && cluster.MeshPeers != "" {
				_, _ = fmt.Fprintln(app.Stderr, "llmmgr: registered with all mesh peers")
			} else if online {
				_, _ = fmt.Fprintln(app.Stderr, "llmmgr: registered with cluster master")
			} else {
				_, _ = fmt.Fprintln(app.Stderr, "llmmgr: cluster registration failed, retrying. Check token and two-way connectivity")
			}
		})
		defer stopWorker()
	}

	// Record standalone CLI `llmmgr serve` sessions in tui-sessions.json so
	// `llmmgr tui` automatically reattaches to servers started outside the
	// TUI. TUI-spawned children set LLMMGR_TUI_MANAGED=1 and are recorded
	// with their TUI log file by the parent TUI instead.
	if os.Getenv(tui.EnvTUIManaged) == "" {
		pid := os.Getpid()
		if startTime, stErr := store.ReadProcStartTime(pid); stErr == nil && startTime > 0 {
			sessID := fmt.Sprintf("cli-serve-%d-%d", pid, startTime)
			_ = tui.UpsertSession(app.Paths, tui.DetachedSession{
				ID:            sessID,
				Kind:          tui.SessionKindServe,
				PID:           pid,
				ProcStartTime: startTime,
				Address:       ln.Addr().String(),
				AuthEnabled:   key != "",
				External:      true,
				StartedAt:     time.Now().UTC().Format(time.RFC3339),
			})
			defer func() {
				_ = tui.RemoveSession(app.Paths, sessID)
			}()
		}
	}

	select {
	case err := <-serveErr:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			code = fail(app, fmt.Errorf("serve: %w", err))
		}
	case <-ctx.Done():
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: shutting down")
	}
	stopReload()

	// Clean shutdown: stop accepting new connections and allow active
	// requests a brief grace window before canceling long SSE streams, then
	// close the router and shut down every supervised engine with their own
	// bounded contexts so a slow stream cannot starve engine teardown.
	httpCtx, httpCancel := context.WithTimeout(context.Background(), 10*time.Second)
	if err := srv.Shutdown(httpCtx); err != nil {
		cancelRequests()
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: HTTP shutdown: %v\n", err)
	}
	httpCancel()
	cancelRequests()
	// Prevent a late SIGHUP from publishing work during router teardown.
	reload.Wait()
	return code
}

// untrackedLedgerBackend returns the first provisioned catalog backend that
// needs GPU VRAM reservations but has no device entries in ledger (e.g.,
// Vulkan/SYCL/ROCm when VRAM capacity is unreported). CPU and Metal (which
// books unified memory on host-ram) are always tracked. Entries marked
// ExclusiveAll (such as isolated external engines on untracked backends) are
// skipped so they run exclusively without disabling managed-engine ledger
// accounting globally.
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

// registerCatalogExternalAdapters pins each provisioned external catalog
// entry's immutable adapter instance to its exact engine identity digest on
// sup so concurrent reloads never cross-wire old and new external configs.
func registerCatalogExternalAdapters(sup *supervisor.Supervisor, entries []router.CatalogEntry) {
	if sup == nil {
		return
	}
	for _, e := range entries {
		if !e.Provisioned || e.Adapter == nil || e.Workload.Engine.Digest == "" {
			continue
		}
		if external.IsExternalAdapter(e.Workload.Engine.Adapter) {
			sup.RegisterDigestAdapter(e.Workload.Engine.Digest, e.Adapter)
		}
	}
}

// catalogExternalDigests returns the set of engine identity digests referenced
// by provisioned external entries in entries, used to prune stale historical
// digest-pinned adapters from the supervisor after a catalog swap.
func catalogExternalDigests(entries []router.CatalogEntry) map[string]struct{} {
	keep := make(map[string]struct{})
	for _, e := range entries {
		if !e.Provisioned || e.Workload.Engine.Digest == "" {
			continue
		}
		if external.IsExternalAdapter(e.Workload.Engine.Adapter) {
			keep[e.Workload.Engine.Digest] = struct{}{}
		}
	}
	return keep
}

// watchCatalogReload handles the SIGHUP catalog hot-reload loop until ctx
// is done: every SIGHUP reads and validates external-engines.toml ONCE into an
// immutable snapshot, resolves downloadableModels.json through
// prepareServeCatalog using that exact snapshot (strictly
// no-download: missing model sets or engines keep their entry registered but
// unprovisioned), registers digest-pinned external adapters and updates the
// supervisor's adapter registry, swaps the router catalog atomically via
// rt.ReloadCatalog, commits the snapshot, and prunes stale historical digest
// adapters while keeping active/starting instances safe. A failed read or a
// rejected (invalid) catalog logs a clear NON-FATAL warning and keeps the
// previous working catalog and external engine configuration active — serve
// never crashes on a bad reload.
func watchCatalogReload(app *App, ctx context.Context, rt *router.Router, sup *supervisor.Supervisor, sighupCh <-chan os.Signal) {
	for ctx.Err() == nil {
		select {
		case <-ctx.Done():
			return
		case <-sighupCh:
			snap, err := config.LoadExternalEngines(app.BasePaths().ExternalEnginesFile())
			if err != nil {
				rt.RecordCatalogReloadFailure()
				app.recordExternalEnginesError(err)
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: external-engines.toml reload failed (%v); keeping the previous catalog and external engine configuration active\n", err)
				continue
			}
			plan, err := app.prepareServeCatalog(ctx, &snap)
			if ctx.Err() != nil {
				return
			}
			if err != nil {
				rt.RecordCatalogReloadFailure()
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: catalog reload failed (%v); keeping the previous catalog active\n", err)
				continue
			}
			entries, provisioned := plan.Entries, plan.Provisioned
			prevSnap := app.ExternalEnginesSnapshot()
			if sup != nil {
				registerCatalogExternalAdapters(sup, entries)
				sup.UpdateRegistry(internalapp.AdapterRegistryWithExternal(snap))
			}
			if err := rt.ReloadCatalog(entries...); err != nil {
				if sup != nil {
					sup.UpdateRegistry(internalapp.AdapterRegistryWithExternal(prevSnap))
				}
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: catalog reload rejected (%v); keeping the previous catalog active\n", err)
				continue
			}
			app.setExternalEnginesSnapshot(snap)
			if sup != nil {
				sup.PruneDigestAdapters(catalogExternalDigests(entries))
			}
			app.verifyPending(rt, sup, plan)
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: reloaded catalog: %d model(s) (%d provisioned)\n",
				len(entries), provisioned)
		}
	}
}

func (a *App) prepareServeCatalog(ctx context.Context, ext *config.ExternalEnginesConfig) (*internalapp.PreparedCatalog, error) {
	plan, err := a.workloadsWithExternal(ext).PrepareServeCatalog(ctx)
	if err != nil {
		return nil, err
	}
	for _, entry := range plan.Entries {
		_, _ = fmt.Fprintf(a.Stdout, "llmmgr: catalog %s: %s\n", entry.PublicID, catalogEntryStatus(entry))
	}
	return plan, nil
}

func (a *App) verifyPending(rt *router.Router, sup *supervisor.Supervisor, plan *internalapp.PreparedCatalog) {
	if plan.Resolve == nil {
		return
	}
	rt.VerifyPending(plan.Resolve, func(entry router.CatalogEntry) {
		registerCatalogExternalAdapters(sup, []router.CatalogEntry{entry})
		_, _ = fmt.Fprintf(a.Stdout, "llmmgr: catalog %s: %s\n", entry.PublicID, catalogEntryStatus(entry))
	})
}

// catalogEntryStatus renders the operator-facing provisioning status of
// one catalog entry for the serve startup log.
func catalogEntryStatus(e router.CatalogEntry) string {
	if e.Verifying {
		return "temporarily unavailable (verifying imported files)"
	}
	if e.Provisioned {
		return "provisioned"
	}
	if e.ModelMismatch {
		return "model mismatch: " + e.ProvisionError
	}
	if e.ProvisionError != "" {
		return "missing: " + e.ProvisionError
	}
	return "missing"
}

// splitBind splits a "host:port" bind string into its parts, applying the
// documented default ("127.0.0.1:8080") for empty or malformed values.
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
