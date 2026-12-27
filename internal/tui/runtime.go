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
	"fmt"
	"net"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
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
	Cluster *config.ClusterConfig // nil uses the saved role and join URL
	// Host overrides the configured bind host.
	Host string
	// Port overrides the configured bind port with tri-state semantics:
	// nil keeps the configured value, a pointer to 0 selects an ephemeral
	// port and a pointer to N binds port N explicitly.
	Port *int
	// APIKey overrides the resolved key (flag → LLMMGR_API_KEY → the
	// configured key env). Empty keeps the resolved key.
	APIKey       string
	ClusterToken string
	// MaxLoaded overrides the configured router.max_loaded (0 keeps it).
	MaxLoaded int
	// IdleTTL overrides the configured idle TTL (0 keeps it).
	IdleTTL time.Duration
	// LoadTimeout bounds engine readiness or free slot waiting per request (0 = default).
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
	Metrics            router.MetricsSnapshot
	MetricsUnavailable bool
	// ClusterPending means that counters are available but the next full
	// metrics poll has yet to establish the router's cluster role.
	ClusterPending bool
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
	// ModelSetDigest identifies the exact local model set, independent of aliases.
	ModelSetDigest string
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

func (inst InstanceInfo) ready() bool { return inst.State == string(adapters.StateReady) }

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
	// Serialize the in-process catalog swap and its background verifier.
	catalogMu sync.Mutex
	// serverSup is the supervisor attached to the running router (may differ
	// from sup when an explicit startup timeout was configured).
	serverSup *supervisor.Supervisor
	// rt is the running router (nil when stopped).
	rt *router.Router
	// srv is the running HTTP server (nil when stopped).
	srv *http.Server
	// ln is the running listener (nil when stopped).
	ln net.Listener
	// serverRunning tracks the HTTP server lifecycle.
	serverRunning bool
	// A transition spans the unlocked work of starting or stopping. The
	// generation also invalidates reattach polls that outlive a transition.
	serverTransition      chan struct{}
	serverTransitionState string
	serverGeneration      uint64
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
	runs       map[string]*runHandle
	stopWorker func() // waits for worker deregistration on shutdown
	// detachedServer / detachedMetrics / detachedRuns hold detached
	// (`Setsid: true`) `llmmgr serve` and `llmmgr run` subprocesses that
	// survive TUI detachment and reattach on the next TUI launch.
	metricsUnavailable bool
	clusterKnown       bool
	detachedServer     *DetachedSession
	detachedMetrics    router.MetricsSnapshot
	lastLoadFailures   uint64
	detachedRuns       map[string]DetachedSession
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
		msg := fmt.Sprintf("engine %s failed to start/crashed: %s (press 8 for Logs)", e.InstanceID, detail)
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
	out := make([]InstanceInfo, 0, len(r.runs)+len(r.detachedRuns)+4)
	// A detached run has a session ID distinct from its engine lease ID.
	leaseOwners := make(map[string]int, len(r.runs)+len(r.detachedRuns))
	for id, rh := range r.runs {
		info := rh.info
		info.State = string(rh.handle.State())
		info.PID = rh.handle.PID()
		leaseOwners[id] = len(out)
		out = append(out, info)
	}
	// In-process runs report their own live handle state. Detached runs
	// use the readiness observed at launch until a matching lease is read.
	firstDetached := len(out)
	for id, ds := range r.detachedRuns {
		leaseOwners[id] = len(out)
		if ds.InstanceID != "" {
			leaseOwners[ds.InstanceID] = len(out)
		}
		out = append(out, InstanceInfo{
			InstanceID:  ds.ID,
			LogID:       ds.LogID,
			Source:      "tui-run",
			ModelLabel:  ds.ModelLabel,
			EngineLabel: ds.EngineLabel,
			State:       string(adapters.StateReady),
			PID:         ds.PID,
			Endpoint:    ds.Address,
			CreatedAt:   ds.StartedAt,
			Managed:     true,
		})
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
	unavailable := r.detachedServer != nil && r.metricsUnavailable
	serverStartedAt := r.startedAt
	r.mu.Unlock()

	if serverRunning {
		catalog := fmt.Sprintf("%d local catalog", serverMetrics.CatalogModelsTotal)
		residents := fmt.Sprintf("%d local resident, %d in-flight", serverMetrics.ActiveResidents, serverMetrics.InFlightRequests)
		if unavailable {
			catalog, residents = "local catalog unknown", "metrics unavailable"
		}
		out = append(out, InstanceInfo{
			InstanceID:  "router-server",
			LogID:       serverLogID,
			Source:      "tui-router",
			ModelLabel:  catalog,
			EngineLabel: residents,
			State:       "running",
			PID:         serverPID,
			Endpoint:    routerEndpoint(serverAddress),
			CreatedAt:   serverStartedAt.Format(time.RFC3339),
			Managed:     true,
		})
	}
	// Enrich managed runs and only emit separate rows for external leases.
	sup, err := r.supervisor()
	if err == nil {
		if leases, lerr := sup.ListLeases(ctx); lerr == nil && len(leases) > 0 {
			var modelByDigest, engineByDigest map[string]string
			for _, l := range leases {
				if owner, ok := leaseOwners[l.LeaseID]; ok {
					if out[owner].ModelSetDigest == "" {
						out[owner].ModelSetDigest = l.ModelSetDigest
					}
					if owner >= firstDetached && l.State != "" {
						out[owner].State = l.State
					}
					continue
				}
				if modelByDigest == nil {
					modelByDigest, engineByDigest = r.svc.digestLabels(ctx)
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
					InstanceID:     l.LeaseID,
					LogID:          l.LeaseID,
					Source:         "external",
					ModelLabel:     modelLabel,
					ModelSetDigest: l.ModelSetDigest,
					EngineLabel:    engineLabel,
					State:          l.State,
					PID:            l.PID,
					Endpoint:       l.Endpoint,
					CreatedAt:      l.CreatedAt,
					Managed:        false,
					Lease:          &leaseCopy,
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
	return r.serverRunning || r.serverTransition != nil || len(r.runs) > 0 || len(r.detachedRuns) > 0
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

	r.mu.Lock()
	transition := r.serverTransition
	r.mu.Unlock()
	if transition != nil {
		select {
		case <-transition:
		case <-shutdownCtx.Done():
			errs = append(errs, fmt.Sprintf("router transition: %v", shutdownCtx.Err()))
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
