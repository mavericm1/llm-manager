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
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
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
// configured router API-key environment variable; the bind policy is
// validated BEFORE binding and the key is never printed. SIGHUP hot-reloads
// the catalog from downloadableModels.json (atomic, no-download, never
// interrupting active streams). SIGINT/SIGTERM shut the HTTP server, the
// router and every supervised engine down cleanly.
func serveCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	host := fs.String("host", "", "bind host (default: config router.bind host)")
	port := fs.Int("port", -1, "bind port; 0 selects an ephemeral port (default: config router.bind port)")
	apiKey := fs.String("api-key", "", "bearer API key (else LLMMGR_API_KEY, else the configured key env)")
	idleTTLFlag := fs.Duration("idle-ttl", 0, "unload idle engines after this duration, e.g. 30s, 5m (default: config router.idle_ttl_seconds, else 5m)")
	loadTimeout := fs.Duration("load-timeout", 0, "bound cold-load waiting per request, 504 on expiry (default: config router.load_timeout_seconds, else 3m)")
	startupTimeout := fs.Duration("startup-timeout", 0, "bound engine startup readiness timeout (default: config router.startup_timeout_seconds, else max(5m, --load-timeout))")
	orphanLoadGrace := fs.Duration("orphan-load-grace", 0, "keep an in-flight cold load alive for retries after its last waiter leaves (default: config router.orphan_load_grace_seconds, else 30s; <0 disables)")
	minResidency := fs.Duration("min-residency", 0, "minimum time a resident engine stays before a switch (default: config router.min_residency_seconds, else 10s)")
	maxQueue := fs.Int("max-queue", 0, "maximum queued waiters; 429 beyond (default: config router.max_queue, else 32)")
	maxBodyMB := fs.Int("max-body-mb", 0, "per-request body limit in MiB; 413 beyond (default: config router.max_body_mb, else 16)")
	maxLoaded := fs.Int("max-loaded", 0, "number of concurrently resident models, >= 1 (default: config router.max_loaded, else 1)")
	placementPolicy := fs.String("placement-policy", "", `multi-GPU placement policy: "single-first" (default), "tensor-split" or "cpu-only" (default: config router.placement_policy)`)
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr serve [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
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

	// API key: flag → LLMMGR_API_KEY → the configured key env var.
	key := *apiKey
	if strings.TrimSpace(key) == "" {
		key = strings.TrimSpace(os.Getenv("LLMMGR_API_KEY"))
	}
	if strings.TrimSpace(key) == "" {
		key = app.Secrets().RouterAPIKey
	}

	// Bind policy BEFORE binding (ARCHITECTURE.md §9: non-loopback binds
	// require authentication). router.NewRouter enforces it again.
	if err := router.ValidateBindPolicy(bindHost, key); err != nil {
		return fail(app, err)
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	// Catalog: strict, no-download resolution of every configured entry.
	entries, provisioned, err := app.buildServeCatalog(ctx)
	if err != nil {
		return fail(app, err)
	}
	catalog, err := router.NewCatalog(entries...)
	if err != nil {
		return fail(app, err)
	}

	// Resolve optional router timing/queue/body overrides with precedence:
	// explicit CLI flag > config.toml [router] > built-in default.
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

	// Ensure the supervisor startup timeout is never shorter than
	// --load-timeout: large models with auto-fit and cold disk reads must
	// not be killed by a shorter hidden supervisor deadline.
	effectiveStartupTimeout := resolvedStartupTimeout
	if resolvedLoadTimeout > 0 && (effectiveStartupTimeout == 0 || resolvedLoadTimeout > effectiveStartupTimeout) {
		if resolvedLoadTimeout > supervisor.DefaultStartupTimeout || effectiveStartupTimeout > 0 {
			effectiveStartupTimeout = resolvedLoadTimeout
		}
	}
	sup, err := app.SupervisorWithTimeout(effectiveStartupTimeout)
	if err != nil {
		return fail(app, err)
	}

	idleTTL := time.Duration(app.Config.Router.IdleTTLSeconds) * time.Second
	if *idleTTLFlag > 0 {
		idleTTL = *idleTTLFlag
	}
	routerCfg := router.Config{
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
	if resolvedMaxLoaded > 1 {
		snap, err := hwdetect.NewProber().Detect(ctx)
		if err != nil {
			return fail(app, fmt.Errorf("hardware probe for multi-model residency (max-loaded %d): %w", resolvedMaxLoaded, err))
		}
		routerCfg.Ledger = router.LedgerFromSnapshot(snap, router.DefaultHeadroomPercent)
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

	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return fail(app, fmt.Errorf("listen %s: %w", addr, err))
	}

	// Catalog hot-reload on SIGHUP (operator workflow: edit
	// downloadableModels.json, then `kill -HUP <pid>`). The reload is
	// strictly no-download (buildServeCatalog), fully validated before the
	// atomic swap (an invalid catalog leaves the previous working catalog
	// active), and never interrupts active streams or resident slots.
	sighupCh := make(chan os.Signal, 1)
	signal.Notify(sighupCh, syscall.SIGHUP)
	defer signal.Stop(sighupCh)
	go watchCatalogReload(app, ctx, rt, sighupCh)

	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: serving %d catalog model(s) (%d provisioned) on http://%s\n",
		len(entries), provisioned, ln.Addr().String())
	if resolvedMaxLoaded > 1 {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: multi-model residency enabled (max-loaded %d, reservation-backed admission)\n", resolvedMaxLoaded)
	}
	if key != "" {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: bearer API key enabled (never printed)")
	} else {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no API key configured; loopback-only bind policy applies")
	}

	srv := &http.Server{Handler: rt.Handler(), ReadHeaderTimeout: 30 * time.Second}
	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.Serve(ln) }()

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
			return fail(app, fmt.Errorf("serve: %w", err))
		}
	case <-ctx.Done():
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: shutting down")
	}

	// Clean shutdown: stop accepting, drain in-flight requests, close the
	// router (which stops the resident engine) and shut every supervised
	// engine down.
	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer shutdownCancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: HTTP shutdown: %v\n", err)
	}
	if err := rt.Close(shutdownCtx); err != nil {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: router close: %v\n", err)
	}
	if err := sup.ShutdownAll(shutdownCtx); err != nil {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: engine shutdown: %v\n", err)
	}
	_, _ = fmt.Fprintln(app.Stdout, "llmmgr: stopped")
	return 0
}

// watchCatalogReload handles the SIGHUP catalog hot-reload loop until ctx
// is done: every SIGHUP re-reads downloadableModels.json through
// buildServeCatalog (strictly no-download: missing model sets or engines
// keep their entry registered but unprovisioned) and swaps the router
// catalog atomically via rt.ReloadCatalog. A failed read or a rejected
// (invalid) catalog logs a clear NON-FATAL warning and keeps the previous
// working catalog active — serve never crashes on a bad reload.
func watchCatalogReload(app *App, ctx context.Context, rt *router.Router, sighupCh <-chan os.Signal) {
	for {
		select {
		case <-ctx.Done():
			return
		case <-sighupCh:
			entries, provisioned, err := app.buildServeCatalog(ctx)
			if err != nil {
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: catalog reload failed (%v); keeping the previous catalog active\n", err)
				continue
			}
			if err := rt.ReloadCatalog(entries...); err != nil {
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: catalog reload rejected (%v); keeping the previous catalog active\n", err)
				continue
			}
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: reloaded catalog: %d model(s) (%d provisioned)\n",
				len(entries), provisioned)
		}
	}
}

// buildServeCatalog resolves every downloadableModels.json entry into a
// router catalog entry with strict no-download resolution: a missing model
// set or engine keeps the entry registered but unprovisioned (GET
// /v1/models shows it; inference answers 503 with the operator-facing
// reason).
func (a *App) buildServeCatalog(ctx context.Context) ([]router.CatalogEntry, int, error) {
	doc, err := a.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		return nil, 0, fmt.Errorf("llmmgr: read downloadableModels: %w", err)
	}
	ids := make([]string, 0, len(doc.Models))
	for id := range doc.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	models, err := a.ModelManager()
	if err != nil {
		return nil, 0, err
	}

	entries := make([]router.CatalogEntry, 0, len(ids))
	provisioned := 0
	for _, id := range ids {
		m := doc.Models[id]
		// RouterExposed filter: 'llmmgr catalog add --no-router' entries
		// stay registered in downloadableModels.json but are NEVER served
		// on the router HTTP API (GET /v1/models and inference).
		if !m.RouterExposed {
			continue
		}
		entry := a.resolveCatalogEntry(ctx, models, m)
		if entry.Provisioned {
			provisioned++
		}
		entries = append(entries, entry)
		_, _ = fmt.Fprintf(a.Stdout, "llmmgr: catalog %s: %s\n", id, catalogEntryStatus(entry))
	}
	return entries, provisioned, nil
}

// catalogModelRef builds the canonical modelstore query for one catalog
// entry. A "sha256:<64-hex>" set-digest ref passes through verbatim (a
// digest never carries quant or revision suffixes). For "hf:" and "local:"
// refs the quant and revision suffixes are appended ONLY when the recorded
// ref does not already carry them, so a ref like "hf:org/repo:f32" with
// Quant "f32" never degenerates into a double ":f32:f32" (which would miss
// the local set), and a pinned "hf:org/repo@rev" is not overwritten with
// another revision.
func catalogModelRef(m store.DownloadableModel) string {
	ref := m.HFRef
	if strings.HasPrefix(ref, store.RefPrefixSetDigest) {
		return ref
	}
	// Split off any "@<rev>" suffix: the quant suffix (if present) lives
	// between the "<prefix><org>/<repo>" body and the revision.
	body, rev := ref, ""
	if i := strings.Index(ref, "@"); i >= 0 {
		body, rev = ref[:i], ref[i:]
	}
	// The quant suffix is present exactly when a ":" follows the
	// "hf:"/"local:" prefix in the ref body.
	if m.Quant != "" && !refCarriesQuantSuffix(body) {
		body += ":" + m.Quant
	}
	if m.Revision != "" && rev == "" {
		rev = "@" + m.Revision
	}
	return body + rev
}

// refCarriesQuantSuffix reports whether a catalog ref (with any "@<rev>"
// already split off) carries a ":<quant>" suffix beyond its "hf:" or
// "local:" prefix.
func refCarriesQuantSuffix(ref string) bool {
	trimmed := strings.TrimPrefix(ref, store.RefPrefixHub)
	trimmed = strings.TrimPrefix(trimmed, store.RefPrefixLocal)
	return strings.Contains(trimmed, ":")
}

// resolveCatalogEntry resolves one catalog entry without ever downloading:
// the model set must already be local and the engine must already be
// installed.
func (a *App) resolveCatalogEntry(ctx context.Context, models *modelstore.Manager, m store.DownloadableModel) router.CatalogEntry {
	unprovisioned := func(reason string) router.CatalogEntry {
		return router.CatalogEntry{
			PublicID: m.ID,
			// The stub workload only needs an identity: the router never
			// loads unprovisioned entries. No adapter is attached (the
			// entry has no resolved engine to translate for).
			Workload:       adapters.Workload{ID: "catalog-" + m.ID, PublicModelID: m.ID},
			Provisioned:    false,
			ProvisionError: reason,
		}
	}

	ref := catalogModelRef(m)
	set, err := models.Lookup(ctx, ref)
	if err != nil {
		if errors.Is(err, modelstore.ErrModelNotFound) {
			// Local imports are never "pulled": point at 'llmmgr import'
			// for local:/sha256: entries instead of the Hub pull flow.
			hint := fmt.Sprintf("run 'llmmgr pull %s'", ref)
			if strings.HasPrefix(m.HFRef, store.RefPrefixLocal) || strings.HasPrefix(m.HFRef, store.RefPrefixSetDigest) {
				hint = "run 'llmmgr import <path>' to provision this local model set"
			}
			return unprovisioned(fmt.Sprintf("model %s is not available locally; %s", m.ID, hint))
		}
		return unprovisioned(fmt.Sprintf("model %s: %v", m.ID, err))
	}

	family, variant := parseEnginePolicy(m.EnginePolicy)
	// Persisted runtime profile (2A): downloadableModels.json carries the
	// normalized options (plus the fingerprint metadata key). A malformed
	// record keeps the entry registered but unprovisioned with an
	// actionable reason — serve never crashes on one bad entry.
	var opts adapters.RuntimeOptions
	if m.RuntimeOptions != nil {
		parsed, perr := profiles.FromMap(m.RuntimeOptions)
		if perr != nil {
			return unprovisioned(fmt.Sprintf("runtime_options for %s: %v", m.ID, perr))
		}
		opts = parsed
	}
	w, err := a.ResolveWorkload(ctx, workloadRequest{
		Set:           set,
		EngineFamily:  family,
		Variant:       variant,
		Options:       opts,
		AllowAcquire:  false, // the router never downloads
		PublicModelID: m.ID,
	})
	if err != nil {
		return unprovisioned(fmt.Sprintf("engine for %s: %v", m.ID, err))
	}
	// Dynamic multi-engine adapter lookup: the entry is driven by the
	// adapter the RESOLVED engine declares (llama-server, ik-llama-server
	// or mistralrs — ARCHITECTURE.md §7: adapters resolve by
	// (name, version)), never a hardcoded one, so every engine family in
	// the catalog gets its real adapter and Capabilities(engine).
	adapter, aerr := a.AdapterRegistry().Lookup(w.Engine.Adapter, w.Engine.AdapterVersion)
	if aerr != nil {
		return unprovisioned(fmt.Sprintf("engine for %s: %v", m.ID, aerr))
	}
	return router.CatalogEntry{
		PublicID:     m.ID,
		Workload:     w,
		Capabilities: adapter.Capabilities(w.Engine),
		Provisioned:  true,
		Adapter:      adapter,
	}
}

// catalogEntryStatus renders the operator-facing provisioning status of
// one catalog entry for the serve startup log.
func catalogEntryStatus(e router.CatalogEntry) string {
	if e.Provisioned {
		return "provisioned"
	}
	if e.ProvisionError != "" {
		return "missing: " + e.ProvisionError
	}
	return "missing"
}

// parseEnginePolicy maps a catalog engine_policy onto the resolver's
// (EngineFamily, Variant) filter:
//   - "" or "auto" -> ("auto", "")
//   - "<family>/<variant>" (e.g. "llama.cpp/prebuilt-cuda12") -> ("<family>", "<variant>")
//   - "<family>" (legacy family-only policy) -> ("<family>", "")
func parseEnginePolicy(policy string) (string, string) {
	p := strings.TrimSpace(policy)
	if p == "" || p == "auto" {
		return "auto", ""
	}
	if family, variant, ok := strings.Cut(p, "/"); ok {
		family = strings.TrimSpace(family)
		variant = strings.TrimSpace(variant)
		if family == "" {
			return "auto", variant
		}
		return family, variant
	}
	return p, ""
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
