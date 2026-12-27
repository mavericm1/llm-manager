package tui

// Detached subprocess lifecycle + reattach for `llmmgr serve` and `llmmgr
// run`. When ServiceConfig.SelfBinary is populated (the production CLI path),
// StartServer and StartModelRun spawn the real llmmgr binary in its own
// session (Setsid: true) with output logged to <StateHome>/logs/<logID>.log
// and verified PID+start-time metadata recorded in
// <CacheHome>/tui-sessions.json.
//
// Detaching on TUI exit leaves those processes running; the next `llmmgr
// tui` invocation calls Reattach to pick them back up automatically (live
// /metrics polling, SIGHUP catalog hot-reload, logs and clean SIGTERM stop).

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ReattachSummary describes the background sessions discovered and
// reattached when the TUI starts.
type ReattachSummary struct {
	Server *DetachedSession
	Runs   []DetachedSession
}

// Empty reports whether nothing was reattached.
func (s ReattachSummary) Empty() bool {
	return s.Server == nil && len(s.Runs) == 0
}

// Summary renders a compact single-line summary of the reattached sessions.
func (s ReattachSummary) Summary() string {
	var parts []string
	if s.Server != nil {
		parts = append(parts, fmt.Sprintf("server · Bind: %s (pid %d)", s.Server.Address, s.Server.PID))
	}
	if len(s.Runs) > 0 {
		parts = append(parts, fmt.Sprintf("%d model run(s)", len(s.Runs)))
	}
	return strings.Join(parts, ", ")
}

// Reattach reconciles <CacheHome>/tui-sessions.json and attaches any still-
// live detached `serve` and `run` sessions (PID + process start time
// verified). It never blocks on slow probes.
func (r *RuntimeManager) Reattach(ctx context.Context) ReattachSummary {
	// Read the generation before reading the session file. A slow metrics
	// request can span both a start and a stop, leaving serverRunning false.
	r.mu.Lock()
	generation := r.serverGeneration
	canAttach := !r.serverRunning && r.serverTransition == nil
	r.mu.Unlock()
	sessions, err := ReconcileSessions(r.svc.Paths())
	if err != nil {
		r.svc.warn("reconcile tui sessions: %v", err)
		return ReattachSummary{}
	}
	var summary ReattachSummary
	for _, s := range sessions {
		sess := s
		switch sess.Kind {
		case SessionKindServe:
			if !canAttach {
				continue
			}
			startedAt, _ := time.Parse(time.RFC3339, sess.StartedAt)
			if startedAt.IsZero() {
				startedAt = time.Now()
			}
			// Ambient key (memory-only) enables authenticated /metrics and
			// /v1/models probes; never logged or persisted.
			key := r.svc.Secrets().RouterAPIKey
			metrics, _ := fetchMetricsSnapshot(ctx, sess.Address, key)
			if ctx.Err() != nil || !isSessionAlive(sess) {
				continue
			}
			r.mu.Lock()
			if !r.serverRunning && r.serverTransition == nil && generation == r.serverGeneration {
				r.attachServerLocked(sess, key, startedAt, metrics)
				summary.Server = &sess
			}
			r.mu.Unlock()
			canAttach = false
			if summary.Server != nil {
				r.emit(EventServer, fmt.Sprintf("reattached to router server · Bind: %s (pid %d)", sess.Address, sess.PID), "")
			}

		case SessionKindRun:
			r.mu.Lock()
			_, already := r.detachedRuns[sess.ID]
			if !already {
				r.detachedRuns[sess.ID] = sess
			}
			r.mu.Unlock()
			if !already {
				summary.Runs = append(summary.Runs, sess)
				r.emit(EventRun, fmt.Sprintf("reattached to model run %s (pid %d, %s)", sess.ModelLabel, sess.PID, sess.Address), sess.ID)
			}
		}
	}
	return summary
}

// A new process starts its own counters, regardless of how the preceding
// session ended or whether this TUI started it.
func (r *RuntimeManager) attachServerLocked(sess DetachedSession, key string, startedAt time.Time, metrics router.MetricsSnapshot) {
	r.serverGeneration++
	r.detachedServer = &sess
	r.serverRunning = true
	r.serverAuthEnabled = sess.AuthEnabled
	r.serverAPIKey = key
	r.startedAt = startedAt
	r.lastError = ""
	r.detachedMetrics = metrics
	r.metricsUnavailable = metrics.MaxLoaded == 0
	r.clusterKnown = !r.metricsUnavailable
	r.lastLoadFailures = metrics.LoadFailuresTotal
	r.provisionedCount = metrics.CatalogModelsProvisioned
	r.catalogCount = metrics.CatalogModelsTotal
}

// A delayed poll can finish after a confirmed SIGHUP. Within a single
// successful catalog generation, pending verifications can only finish.
func olderCatalogMetrics(next, current router.MetricsSnapshot) bool {
	return next.CatalogReloadsTotal < current.CatalogReloadsTotal ||
		next.CatalogReloadFailuresTotal < current.CatalogReloadFailuresTotal ||
		(current.MaxLoaded > 0 && next.CatalogReloadsTotal == current.CatalogReloadsTotal &&
			next.CatalogModelsVerifying > current.CatalogModelsVerifying)
}

// Called under r.mu after checking the detached session ID.
func (r *RuntimeManager) acceptDetachedMetricsLocked(snap router.MetricsSnapshot, includeCluster bool) bool {
	if olderCatalogMetrics(snap, r.detachedMetrics) {
		return false
	}
	if !includeCluster {
		// Reload counters and background polls omit topology. Only a
		// full dashboard poll can replace the last reported cluster.
		snap.Cluster = r.detachedMetrics.Cluster
	} else {
		r.clusterKnown = true
	}
	r.detachedMetrics = snap
	r.metricsUnavailable = false
	r.provisionedCount = snap.CatalogModelsProvisioned
	r.catalogCount = snap.CatalogModelsTotal
	return true
}

// RefreshDetached checks liveness of any detached/reattached server and run
// sessions and refreshes the detached router's /metrics?format=json snapshot.
// Safe to call asynchronously from the TUI tick.
func (r *RuntimeManager) RefreshDetached(ctx context.Context) {
	r.refreshDetached(ctx, true)
}

func (r *RuntimeManager) refreshDetached(ctx context.Context, includeCluster bool) {
	r.mu.Lock()
	var srvCopy *DetachedSession
	canAttach := !r.serverRunning && r.serverTransition == nil
	before := r.detachedMetrics
	if r.detachedServer != nil {
		cp := *r.detachedServer
		srvCopy = &cp
	}
	key := r.serverAPIKey
	runs := make([]DetachedSession, 0, len(r.detachedRuns))
	for _, s := range r.detachedRuns {
		runs = append(runs, s)
	}
	r.mu.Unlock()

	if srvCopy == nil && canAttach {
		// Pick up an externally started `llmmgr serve` (e.g. launched from
		// another terminal after the TUI was already open).
		r.Reattach(ctx)
	}

	if srvCopy != nil {
		if !isSessionAlive(*srvCopy) {
			r.mu.Lock()
			cleared := false
			if r.detachedServer != nil && r.detachedServer.ID == srvCopy.ID {
				r.clearServerLocked()
				cleared = true
			}
			r.mu.Unlock()
			if cleared {
				_ = RemoveSession(r.svc.Paths(), srvCopy.ID)
				r.emit(EventServer, fmt.Sprintf("detached router server (pid %d) exited", srvCopy.PID), "")
			}
		} else if snap, ok := fetchDetachedMetrics(ctx, srvCopy.Address, key, includeCluster); ok {
			var newFailureCount uint64
			r.mu.Lock()
			if r.detachedServer != nil && r.detachedServer.ID == srvCopy.ID && r.acceptDetachedMetricsLocked(snap, includeCluster) {
				if snap.LoadFailuresTotal > r.lastLoadFailures {
					r.lastLoadFailures = snap.LoadFailuresTotal
					newFailureCount = snap.LoadFailuresTotal
				}
			}
			r.mu.Unlock()
			if newFailureCount > 0 {
				detail := r.recentEngineFailureSummary(ctx)
				msg := fmt.Sprintf("engine startup failed (%d total) — press 8 for Logs", newFailureCount)
				if detail != "" {
					msg = fmt.Sprintf("engine startup failed (%d total): %s — press 8 for Logs", newFailureCount, detail)
				}
				r.mu.Lock()
				if r.detachedServer != nil && r.detachedServer.ID == srvCopy.ID && r.lastLoadFailures == newFailureCount {
					r.lastError = msg
					r.emitErr(EventServer, msg, "")
				}
				r.mu.Unlock()
			}
		} else {
			r.mu.Lock()
			if r.detachedServer != nil && r.detachedServer.ID == srvCopy.ID && !olderCatalogMetrics(before, r.detachedMetrics) {
				r.metricsUnavailable = true
				r.clusterKnown = false
				r.detachedMetrics.Cluster = nil
			}
			r.mu.Unlock()
		}
	}

	for _, runSess := range runs {
		if !isSessionAlive(runSess) {
			r.mu.Lock()
			_, existed := r.detachedRuns[runSess.ID]
			delete(r.detachedRuns, runSess.ID)
			r.mu.Unlock()
			if existed {
				_ = RemoveSession(r.svc.Paths(), runSess.ID)
				r.emit(EventRun, fmt.Sprintf("detached model run %s (pid %d) exited", runSess.ModelLabel, runSess.PID), runSess.ID)
			}
		}
	}
}

// CanDetach reports whether every active session managed by this
// RuntimeManager is a detached subprocess that can outlive the TUI.
func (r *RuntimeManager) CanDetach() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	hasDetached := r.detachedServer != nil || len(r.detachedRuns) > 0
	hasInProcess := r.srv != nil || len(r.runs) > 0
	return hasDetached && !hasInProcess && r.serverTransition == nil
}

// ActiveSummary returns a concise human-readable description of the active
// server and model runs (used in the quit modal and detach exit message).
func (r *RuntimeManager) ActiveSummary() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var parts []string
	if r.serverRunning {
		switch {
		case r.detachedServer != nil:
			parts = append(parts, fmt.Sprintf("router server · Bind: %s (pid %d)", r.detachedServer.Address, r.detachedServer.PID))
		case r.ln != nil:
			parts = append(parts, fmt.Sprintf("router server · Bind: %s", r.ln.Addr().String()))
		default:
			parts = append(parts, "router server")
		}
	} else if r.serverTransition != nil {
		state := r.serverTransitionState
		if state == "" {
			state = "starting/stopping"
		}
		parts = append(parts, fmt.Sprintf("router server (%s)", state))
	}
	runCount := len(r.runs) + len(r.detachedRuns)
	if runCount > 0 {
		parts = append(parts, fmt.Sprintf("%d model run(s)", runCount))
	}
	if len(parts) == 0 {
		return "no active runtime"
	}
	return strings.Join(parts, ", ")
}

// ---------------------------------------------------------------------------
// Detached serve lifecycle.
// ---------------------------------------------------------------------------

func detachedClusterArgs(c *config.ClusterConfig) []string {
	var args []string
	if c != nil {
		switch c.Role {
		case config.ClusterRoleMaster, config.ClusterRoleMesh:
			if c.Role == config.ClusterRoleMesh {
				args = append(args, "--mesh", c.MeshPeers)
			} else {
				args = append(args, "--cluster-master")
			}
			args = append(args, "--prefix-worker-models="+strconv.FormatBool(c.PrefixWorkerModels),
				"--replicate-on-busy="+strconv.FormatBool(c.ReplicateOnBusy))
		case config.ClusterRoleWorker:
			args = append(args, "--join", c.Join)
		default:
			args = append(args, "--standalone")
		}
	}
	return args
}

func (r *RuntimeManager) startDetachedServer(
	ctx context.Context,
	selfBin, bindHost string,
	bindPort int,
	key string,
	maxLoaded int,
	policy router.PlacementPolicy,
	idleTTL time.Duration,
	opts ServerStartOpts,
) error {
	args := []string{
		"serve",
		"--host", bindHost,
		"--port", strconv.Itoa(bindPort),
		"--max-loaded", strconv.Itoa(maxLoaded),
	}
	args = append(args, detachedClusterArgs(opts.Cluster)...)
	if idleTTL > 0 {
		args = append(args, "--idle-ttl", idleTTL.String())
	}
	if opts.LoadTimeout > 0 {
		args = append(args, "--load-timeout", opts.LoadTimeout.String())
	}
	if opts.StartupTimeout > 0 {
		args = append(args, "--startup-timeout", opts.StartupTimeout.String())
	}
	if opts.OrphanLoadGrace != 0 {
		args = append(args, "--orphan-load-grace", opts.OrphanLoadGrace.String())
	}
	if opts.MinResidency > 0 {
		args = append(args, "--min-residency", opts.MinResidency.String())
	}
	if opts.MaxQueue > 0 {
		args = append(args, "--max-queue", strconv.Itoa(opts.MaxQueue))
	}
	if opts.MaxBodyMB > 0 {
		args = append(args, "--max-body-mb", strconv.Itoa(opts.MaxBodyMB))
	}
	if policy != "" {
		args = append(args, "--placement-policy", string(policy))
	}
	args = append(args, r.registryOverrideArgs()...)

	logID := fmt.Sprintf("tui-serve-%d", time.Now().UnixNano())
	logPath, logFile, err := openDetachedLogFile(r.svc.Paths(), logID)
	if err != nil {
		r.setLastError(err.Error())
		return err
	}

	cmd := exec.Command(selfBin, args...)
	// API key is carried ONLY in the child's environment — NEVER in argv
	// (visible in ps aux) and NEVER persisted to tui-sessions.json.
	cmd.Env = detachedChildEnv(r.svc.Paths(), key, true)
	if opts.ClusterToken != "" {
		cmd.Env = setOrReplaceEnv(cmd.Env, "LLMMGR_CLUSTER_TOKEN", opts.ClusterToken)
	}
	cmd.Stdin = nil
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	configureDetachedCmd(cmd)

	if err := cmd.Start(); err != nil {
		_ = logFile.Close()
		r.setLastError(err.Error())
		return fmt.Errorf("tui: start detached serve: %w", err)
	}
	_ = logFile.Close()

	pid := cmd.Process.Pid
	startTime, stErr := store.ReadProcStartTime(pid)
	waitCh := make(chan error, 1)
	go func() { waitCh <- cmd.Wait() }()

	boundAddr, readyErr := waitDetachedServeReady(ctx, logPath, bindHost, bindPort, waitCh)
	if readyErr != nil {
		// Abort any still-living child process group cleanly (SIGTERM -> SIGKILL).
		if stErr == nil {
			abortCtx, abortCancel := context.WithTimeout(context.Background(), 5*time.Second)
			_ = stopVerifiedProcess(abortCtx, DetachedSession{PID: pid, ProcStartTime: startTime})
			abortCancel()
		}
		r.setLastError(readyErr.Error())
		return readyErr
	}
	if stErr != nil {
		// Re-read once the process has settled (should always succeed).
		startTime, _ = store.ReadProcStartTime(pid)
	}

	sess := DetachedSession{
		ID:            logID,
		Kind:          SessionKindServe,
		PID:           pid,
		ProcStartTime: startTime,
		Address:       boundAddr,
		AuthEnabled:   key != "",
		LogID:         logID,
		StartedAt:     nowRFC3339(),
	}
	if err := UpsertSession(r.svc.Paths(), sess); err != nil {
		r.svc.warn("record detached serve session: %v", err)
	}

	metrics, _ := fetchMetricsSnapshot(ctx, boundAddr, key)
	r.mu.Lock()
	r.attachServerLocked(sess, key, time.Now(), metrics)
	r.mu.Unlock()

	// Watch the child we spawned so an unexpected exit clears UI state right
	// away (while the TUI remains open). If the TUI detaches and exits, the
	// child keeps running in its own session (Setsid: true).
	go func() {
		werr := <-waitCh
		r.mu.Lock()
		cleared := false
		if r.detachedServer != nil && r.detachedServer.ID == sess.ID {
			r.clearServerLocked()
			if werr != nil {
				r.lastError = fmt.Sprintf("serve exited: %v", werr)
			}
			cleared = true
		}
		r.mu.Unlock()
		if cleared {
			_ = RemoveSession(r.svc.Paths(), sess.ID)
			if werr != nil {
				r.emit(EventServer, fmt.Sprintf("server exited: %v", werr), "")
			} else {
				r.emit(EventServer, "server stopped", "")
			}
		}
	}()

	counts := "metrics unavailable"
	if metrics.MaxLoaded != 0 {
		counts = fmt.Sprintf("%d local catalog model(s), %d provisioned", metrics.CatalogModelsTotal, metrics.CatalogModelsProvisioned)
	}
	r.emit(EventServer, fmt.Sprintf("server started · Bind: %s (pid %d; %s)", boundAddr, pid, counts), "")
	return nil
}

func waitDetachedServeReady(ctx context.Context, logPath, bindHost string, bindPort int, waitCh <-chan error) (string, error) {
	deadline := time.NewTimer(20 * time.Second)
	defer deadline.Stop()
	ticker := time.NewTicker(40 * time.Millisecond)
	defer ticker.Stop()

	client := localRouterHTTPClient(1 * time.Second)
	boundAddr := ""
	if bindPort > 0 && bindHost != "" && bindHost != "0.0.0.0" && bindHost != "::" {
		boundAddr = net.JoinHostPort(bindHost, strconv.Itoa(bindPort))
	}

	for {
		select {
		case werr := <-waitCh:
			tail := readTailString(logPath, 2048)
			if tail != "" {
				return "", fmt.Errorf("tui: detached serve exited before ready (%w): %s", werr, strings.TrimSpace(tail))
			}
			return "", fmt.Errorf("tui: detached serve exited before ready: %w", werr)
		case <-ctx.Done():
			return "", fmt.Errorf("tui: detached serve startup canceled: %w", ctx.Err())
		case <-deadline.C:
			tail := readTailString(logPath, 2048)
			if tail != "" {
				return "", fmt.Errorf("tui: detached serve timed out waiting for readiness: %s", strings.TrimSpace(tail))
			}
			return "", errors.New("tui: detached serve timed out waiting for readiness")
		case <-ticker.C:
			if tail := readTailString(logPath, 64*1024); tail != "" {
				if addr := parseServeBoundAddr(tail); addr != "" {
					boundAddr = addr
				}
			}
			if boundAddr != "" {
				req, err := http.NewRequestWithContext(ctx, http.MethodGet, routerEndpoint(boundAddr)+"/healthz", nil)
				if err == nil {
					resp, err := client.Do(req)
					if err == nil {
						internalapp.CloseRouterResponse(resp)
						if resp.StatusCode == http.StatusOK {
							return boundAddr, nil
						}
					}
				}
			}
		}
	}
}

// parseServeBoundAddr extracts "host:port" from `llmmgr serve`'s startup line:
// `llmmgr: serving <N> catalog model(s) (<M> provisioned) on http://<addr>`.
func parseServeBoundAddr(logText string) string {
	for _, line := range strings.Split(logText, "\n") {
		if !strings.Contains(line, "llmmgr: serving ") {
			continue
		}
		const marker = " on http://"
		if idx := strings.Index(line, marker); idx >= 0 {
			addr := strings.TrimSpace(line[idx+len(marker):])
			if fields := strings.Fields(addr); len(fields) > 0 {
				return fields[0]
			}
		}
	}
	return ""
}

func (r *RuntimeManager) stopDetachedServer(ctx context.Context, sess DetachedSession) error {
	if err := stopVerifiedProcess(ctx, sess); err != nil {
		// A live child must still be discoverable if signalling failed.
		if isSessionAlive(sess) {
			if restoreErr := UpsertSession(r.svc.Paths(), sess); restoreErr != nil {
				r.svc.warn("restore router session after failed stop: %v", restoreErr)
			}
		}
		r.setLastError(err.Error())
		return err
	}
	r.emit(EventServer, fmt.Sprintf("server stopped (pid %d)", sess.PID), "")
	return nil
}

// The signal was delivered, but a poll may be the first to observe its
// outcome, even before the job result reaches the UI.
type unconfirmedReload struct {
	cause             error
	reloads, failures uint64
}

func (u *unconfirmedReload) Error() string {
	if u.cause == nil {
		return "Catalog reload signalled but unconfirmed. Check access to /metrics and the server log."
	}
	return fmt.Sprintf("Catalog reload signalled but unconfirmed. Check the server log (%v).", u.cause)
}

func (u *unconfirmedReload) Unwrap() error { return u.cause }

var errReloadRejected = errors.New("catalog reload failed. Previous catalog kept. Check the server log")

func (r *RuntimeManager) reloadDetachedServer(ctx context.Context, sess DetachedSession, key string) (int, int, error) {
	// Read the live counters before signalling. The last dashboard poll can
	// predate a reload by another client, and SIGHUP carries no reply.
	before, available := fetchDetachedMetrics(ctx, sess.Address, key, false)
	if err := ctx.Err(); err != nil {
		return 0, 0, err
	}
	if !isSessionAlive(sess) {
		return 0, 0, fmt.Errorf("tui: detached server pid %d is no longer alive (or was recycled)", sess.PID)
	}
	if err := signalProcess(sess.PID, syscall.SIGHUP); err != nil {
		return 0, 0, fmt.Errorf("tui: reload server (SIGHUP pid %d): %w", sess.PID, err)
	}
	if !available {
		return 0, 0, &unconfirmedReload{}
	}
	snap, err := waitForCatalogReload(ctx, sess, key, before)
	if err != nil && !errors.Is(err, errReloadRejected) {
		return 0, 0, err
	}
	r.mu.Lock()
	if r.detachedServer == nil || r.detachedServer.ID != sess.ID {
		r.mu.Unlock()
		return 0, 0, errors.New("server changed while waiting for the catalog reload")
	}
	if !r.acceptDetachedMetricsLocked(snap, false) {
		snap = r.detachedMetrics
	}
	r.mu.Unlock()
	if err != nil {
		return 0, 0, err
	}
	r.emit(EventServer, fmt.Sprintf("catalog reloaded: %d model(s), %d provisioned",
		snap.CatalogModelsTotal, snap.CatalogModelsProvisioned), "")
	return snap.CatalogModelsTotal, snap.CatalogModelsProvisioned, nil
}

func waitForCatalogReload(ctx context.Context, sess DetachedSession, key string, before router.MetricsSnapshot) (router.MetricsSnapshot, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return router.MetricsSnapshot{}, &unconfirmedReload{
				cause: ctx.Err(), reloads: before.CatalogReloadsTotal, failures: before.CatalogReloadFailuresTotal,
			}
		case <-ticker.C:
			if !isSessionAlive(sess) {
				return router.MetricsSnapshot{}, errors.New("server exited while reloading the catalog")
			}
			snap, ok := fetchDetachedMetrics(ctx, sess.Address, key, false)
			if !ok {
				continue
			}
			if snap.CatalogReloadFailuresTotal > before.CatalogReloadFailuresTotal {
				return snap, errReloadRejected
			}
			if snap.CatalogReloadsTotal > before.CatalogReloadsTotal {
				return snap, nil
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Detached run lifecycle.
// ---------------------------------------------------------------------------

func (r *RuntimeManager) startDetachedRun(ctx context.Context, selfBin string, opts RunModelOpts) (InstanceInfo, error) {
	ref := strings.TrimSpace(opts.Ref)
	if ref == "" {
		return InstanceInfo{}, errors.New("tui: model reference is required")
	}
	if !opts.AllowPull {
		models, err := r.svc.ModelManager()
		if err != nil {
			return InstanceInfo{}, err
		}
		if _, err := models.Lookup(ctx, ref); err != nil {
			return InstanceInfo{}, fmt.Errorf("tui: resolve model %s: %w", ref, err)
		}
	}

	args := buildDetachedRunArgs(ref, opts, r.registryOverrideArgs())
	logID := fmt.Sprintf("tui-run-%d", time.Now().UnixNano())
	logPath, logFile, err := openDetachedLogFile(r.svc.Paths(), logID)
	if err != nil {
		return InstanceInfo{}, err
	}

	cmd := exec.Command(selfBin, args...)
	cmd.Env = detachedChildEnv(r.svc.Paths(), "", false)
	cmd.Stdin = nil
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	configureDetachedCmd(cmd)

	if err := cmd.Start(); err != nil {
		_ = logFile.Close()
		return InstanceInfo{}, fmt.Errorf("tui: start detached run: %w", err)
	}
	_ = logFile.Close()

	pid := cmd.Process.Pid
	startTime, stErr := store.ReadProcStartTime(pid)
	waitCh := make(chan error, 1)
	go func() { waitCh <- cmd.Wait() }()

	waitTimeout := r.detachedRunStartupTimeout(opts)
	parsed, readyErr := waitDetachedRunReady(ctx, logPath, waitTimeout, waitCh)
	if readyErr != nil {
		if stErr == nil {
			abortCtx, abortCancel := context.WithTimeout(context.Background(), 5*time.Second)
			_ = stopVerifiedProcess(abortCtx, DetachedSession{PID: pid, ProcStartTime: startTime})
			abortCancel()
		}
		return InstanceInfo{}, readyErr
	}
	if stErr != nil {
		startTime, _ = store.ReadProcStartTime(pid)
	}

	modelLabel := parsed.model
	if modelLabel == "" {
		modelLabel = ref
	}
	sess := DetachedSession{
		ID:            logID,
		Kind:          SessionKindRun,
		PID:           pid,
		ProcStartTime: startTime,
		Address:       parsed.endpoint,
		ModelLabel:    modelLabel,
		EngineLabel:   parsed.engine,
		InstanceID:    parsed.instance,
		LogID:         logID,
		StartedAt:     nowRFC3339(),
	}
	if err := UpsertSession(r.svc.Paths(), sess); err != nil {
		r.svc.warn("record detached run session: %v", err)
	}
	r.mu.Lock()
	r.detachedRuns[sess.ID] = sess
	r.mu.Unlock()

	go func() {
		werr := <-waitCh
		r.mu.Lock()
		_, existed := r.detachedRuns[sess.ID]
		delete(r.detachedRuns, sess.ID)
		r.mu.Unlock()
		if existed {
			_ = RemoveSession(r.svc.Paths(), sess.ID)
			if werr != nil {
				r.emit(EventRun, fmt.Sprintf("instance %s exited: %v", sess.ID, werr), sess.ID)
			} else {
				r.emit(EventRun, fmt.Sprintf("instance %s stopped", sess.ID), sess.ID)
			}
		}
	}()

	info := InstanceInfo{
		InstanceID:  sess.ID,
		LogID:       sess.LogID,
		Source:      "tui-run",
		ModelLabel:  sess.ModelLabel,
		EngineLabel: sess.EngineLabel,
		State:       "ready",
		PID:         sess.PID,
		Endpoint:    sess.Address,
		CreatedAt:   sess.StartedAt,
		Managed:     true,
	}
	r.emit(EventRun, fmt.Sprintf("instance %s started (pid %d, %s)", info.InstanceID, info.PID, info.Endpoint), info.InstanceID)
	return info, nil
}

func buildDetachedRunArgs(ref string, opts RunModelOpts, registryArgs []string) []string {
	args := []string{"run", ref}
	if v := strings.TrimSpace(opts.EngineFamily); v != "" {
		args = append(args, "--engine", v)
	}
	if v := strings.TrimSpace(opts.Variant); v != "" {
		args = append(args, "--variant", v)
	}
	if v := strings.TrimSpace(opts.Backend); v != "" {
		args = append(args, "--backend", v)
	}
	if v := strings.TrimSpace(opts.EngineBin); v != "" {
		args = append(args, "--engine-bin", v)
	}
	if v := strings.TrimSpace(opts.Quant); v != "" {
		args = append(args, "--quant", v)
	}
	if v := strings.TrimSpace(opts.PublicModelID); v != "" {
		args = append(args, "--alias", v)
	}
	if v := strings.TrimSpace(opts.ProfileName); v != "" {
		args = append(args, "--profile", v)
	}
	if opts.StartupTimeout > 0 {
		args = append(args, "--startup-timeout", opts.StartupTimeout.String())
	}
	ro := opts.Options
	if ro.ContextSize > 0 {
		args = append(args, "--ctx", strconv.Itoa(ro.ContextSize))
	}
	if ro.Threads > 0 {
		args = append(args, "--threads", strconv.Itoa(ro.Threads))
	}
	if ro.GPULayers != nil {
		args = append(args, "--gpu-layers", strconv.Itoa(*ro.GPULayers))
	}
	if ro.FlashAttention != nil {
		args = append(args, fmt.Sprintf("--flash-attention=%t", *ro.FlashAttention))
	}
	if ro.ParallelSlots > 0 {
		args = append(args, "--slots", strconv.Itoa(ro.ParallelSlots))
	}
	if ro.BatchSize > 0 {
		args = append(args, "--batch", strconv.Itoa(ro.BatchSize))
	}
	if v := strings.TrimSpace(ro.KVCacheTypeK); v != "" {
		args = append(args, "--kv-cache-type-k", v)
	}
	if v := strings.TrimSpace(ro.KVCacheTypeV); v != "" {
		args = append(args, "--kv-cache-type-v", v)
	}
	if ro.Embeddings {
		args = append(args, "--embeddings")
	}
	if ro.Vision {
		args = append(args, "--vision")
	}
	for _, ea := range ro.ExtraArgs {
		if strings.TrimSpace(ea) != "" {
			args = append(args, "--extra-arg", ea)
		}
	}
	args = append(args, registryArgs...)
	return args
}

type parsedRunReady struct {
	model    string
	endpoint string
	instance string
	engine   string
}

func parseRunReadyLog(logText string) (parsedRunReady, bool) {
	var out parsedRunReady
	for _, raw := range strings.Split(logText, "\n") {
		line := strings.TrimSpace(raw)
		switch {
		case strings.HasPrefix(line, "llmmgr: serving "):
			out.model = strings.TrimSpace(strings.TrimPrefix(line, "llmmgr: serving "))
		case strings.HasPrefix(line, "endpoint:"):
			out.endpoint = strings.TrimSpace(strings.TrimPrefix(line, "endpoint:"))
		case strings.HasPrefix(line, "instance:"):
			out.instance = strings.TrimSpace(strings.TrimPrefix(line, "instance:"))
		case strings.HasPrefix(line, "engine:"):
			out.engine = strings.TrimSpace(strings.TrimPrefix(line, "engine:"))
		}
	}
	return out, out.endpoint != ""
}

// detachedRunStartupTimeout resolves the readiness wait budget for a detached
// `llmmgr run` subprocess. An explicit opts.StartupTimeout takes precedence;
// otherwise, when opts.EngineFamily selects an external:<name> engine, the
// external adapter's configured health.startup_timeout is used so long
// external cold starts (e.g. 10m) are not killed prematurely.
func (r *RuntimeManager) detachedRunStartupTimeout(opts RunModelOpts) time.Duration {
	if opts.StartupTimeout > 0 {
		return opts.StartupTimeout
	}
	extName, isExt := config.ParseExternalEnginePolicy(opts.EngineFamily)
	if !isExt || r.svc == nil {
		return 0
	}
	extSnap, _ := r.svc.ReloadExternalEnginesSnapshot()
	def, ok := extSnap.Engines[extName]
	if !ok {
		return 0
	}
	extAdapter, err := external.NewAdapter(extName, def, nil)
	if err != nil {
		return 0
	}
	return extAdapter.StartupTimeout(adapters.Workload{})
}

func detachedRunReadinessDeadline(startupTimeout time.Duration) time.Duration {
	wait := supervisor.DefaultStartupTimeout
	if startupTimeout > wait {
		wait = startupTimeout
	}
	return wait + 30*time.Second
}

func waitDetachedRunReady(ctx context.Context, logPath string, startupTimeout time.Duration, waitCh <-chan error) (parsedRunReady, error) {
	deadline := time.NewTimer(detachedRunReadinessDeadline(startupTimeout))
	defer deadline.Stop()
	ticker := time.NewTicker(80 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case werr := <-waitCh:
			tail := readTailString(logPath, 4096)
			if tail != "" {
				return parsedRunReady{}, fmt.Errorf("tui: detached run exited before ready (%w): %s", werr, strings.TrimSpace(tail))
			}
			return parsedRunReady{}, fmt.Errorf("tui: detached run exited before ready: %w", werr)
		case <-ctx.Done():
			return parsedRunReady{}, fmt.Errorf("tui: detached run startup canceled: %w", ctx.Err())
		case <-deadline.C:
			tail := readTailString(logPath, 4096)
			if tail != "" {
				return parsedRunReady{}, fmt.Errorf("tui: detached run timed out waiting for readiness: %s", strings.TrimSpace(tail))
			}
			return parsedRunReady{}, errors.New("tui: detached run timed out waiting for readiness")
		case <-ticker.C:
			if tail := readTailString(logPath, 64*1024); tail != "" {
				if parsed, ok := parseRunReadyLog(tail); ok {
					return parsed, nil
				}
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Shared helpers for detached processes.
// ---------------------------------------------------------------------------

func (r *RuntimeManager) registryOverrideArgs() []string {
	var args []string
	regURL, ch, pks := r.svc.registryOverrides()
	if regURL != "" {
		args = append(args, "--registry-url", regURL)
	}
	if ch != "" {
		args = append(args, "--channel", ch)
	}
	for _, pk := range pks {
		if strings.TrimSpace(pk) != "" {
			args = append(args, "--pubkey", pk)
		}
	}
	return args
}

func openDetachedLogFile(paths config.Paths, logID string) (string, *os.File, error) {
	if err := os.MkdirAll(paths.LogsDir(), 0o755); err != nil {
		return "", nil, fmt.Errorf("tui: create logs dir: %w", err)
	}
	logPath := filepath.Join(paths.LogsDir(), logID+".log")
	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return "", nil, fmt.Errorf("tui: open detached log %s: %w", logPath, err)
	}
	return logPath, f, nil
}

// detachedChildEnv builds the child environment from os.Environ(), setting
// LLMMGR_API_KEY only when requested (never on argv!) and preserving XDG
// overrides whenever paths matches the standard "<base>/llm-manager" layout.
func detachedChildEnv(paths config.Paths, apiKey string, setAPIKey bool) []string {
	env := make([]string, 0, len(os.Environ())+5)
	for _, kv := range os.Environ() {
		if setAPIKey && strings.HasPrefix(kv, "LLMMGR_API_KEY=") {
			continue
		}
		env = append(env, kv)
	}
	if setAPIKey && apiKey != "" {
		env = append(env, "LLMMGR_API_KEY="+apiKey)
	}
	setXDG := func(key, home string) {
		if filepath.Base(home) == config.AppDirName {
			env = setOrReplaceEnv(env, key, filepath.Dir(home))
		}
	}
	setXDG("XDG_CONFIG_HOME", paths.ConfigHome())
	setXDG("XDG_DATA_HOME", paths.DataHome())
	setXDG("XDG_CACHE_HOME", paths.CacheHome())
	setXDG("XDG_STATE_HOME", paths.StateHome())
	env = setOrReplaceEnv(env, EnvTUIManaged, "1")
	return env
}

func setOrReplaceEnv(env []string, key, val string) []string {
	prefix := key + "="
	for i, kv := range env {
		if strings.HasPrefix(kv, prefix) {
			env[i] = prefix + val
			return env
		}
	}
	return append(env, prefix+val)
}

func readTailString(path string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer func() { _ = f.Close() }()
	if info, serr := f.Stat(); serr == nil && info.Size() > int64(maxBytes) {
		_, _ = f.Seek(info.Size()-int64(maxBytes), io.SeekStart)
	}
	data, err := io.ReadAll(io.LimitReader(f, int64(maxBytes)+4096))
	if err != nil {
		return ""
	}
	if len(data) > maxBytes {
		data = data[len(data)-maxBytes:]
	}
	return string(data)
}

// stopVerifiedProcess sends SIGTERM to sess.PID's process group ONLY after
// verifying that ProcStartTime still matches (never signalling a recycled
// PID), waits a bounded grace period (10s), and if the verified process is
// still alive escalates to SIGKILL before returning (ARCHITECTURE.md §7).
func stopVerifiedProcess(ctx context.Context, sess DetachedSession) error {
	if !isSessionAlive(sess) {
		return nil // already exited
	}
	sendSig := signalProcessGroup
	if sess.External {
		// Externally started processes share their caller's process group;
		// signal only the verified PID (llmmgr serve's SIGTERM handler shuts
		// down its own supervised engine children cleanly).
		sendSig = signalProcess
	}
	if err := sendSig(sess.PID, syscall.SIGTERM); err != nil {
		if !isSessionAlive(sess) {
			return nil
		}
		return fmt.Errorf("tui: signal pid %d: %w", sess.PID, err)
	}
	grace := time.NewTimer(10 * time.Second)
	defer grace.Stop()
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()
	for {
		if !isSessionAlive(sess) {
			return nil
		}
		select {
		case <-ctx.Done():
			// Re-verify identity before escalating on context expiry.
			if isSessionAlive(sess) {
				_ = sendSig(sess.PID, syscall.SIGKILL)
			}
			return fmt.Errorf("tui: stop pid %d: %w", sess.PID, ctx.Err())
		case <-grace.C:
			if !isSessionAlive(sess) {
				return nil
			}
			if err := sendSig(sess.PID, syscall.SIGKILL); err != nil && isSessionAlive(sess) {
				return fmt.Errorf("tui: sigkill pid %d: %w", sess.PID, err)
			}
			killWait := time.NewTimer(3 * time.Second)
			defer killWait.Stop()
			for {
				if !isSessionAlive(sess) {
					return nil
				}
				select {
				case <-killWait.C:
					return fmt.Errorf("tui: timed out waiting for pid %d to exit after SIGKILL", sess.PID)
				case <-ticker.C:
				}
			}
		case <-ticker.C:
		}
	}
}

// engineLogErrorSummary reads the tail of one engine instance's log file
// (<LogsDir>/<instanceID>.log) and extracts the most informative error line.
func (r *RuntimeManager) engineLogErrorSummary(instanceID string) string {
	id := strings.TrimSpace(instanceID)
	if id == "" || strings.ContainsAny(id, "/\\") {
		return ""
	}
	logPath := filepath.Join(r.svc.effPaths().LogsDir(), id+".log")
	return extractLogErrorLine(readTailString(logPath, 8192))
}

// recentEngineFailureSummary inspects the most recently modified non-server
// engine log in <LogsDir> and returns a compact "<source>: <error>" summary
// for startup-failure notifications in the TUI.
func (r *RuntimeManager) recentEngineFailureSummary(ctx context.Context) string {
	logsDir := r.svc.effPaths().LogsDir()
	entries, err := os.ReadDir(logsDir)
	if err != nil {
		return ""
	}
	var newestPath, newestID string
	var newestMod time.Time
	for _, de := range entries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".log") {
			continue
		}
		id := strings.TrimSuffix(de.Name(), ".log")
		if strings.HasPrefix(id, "tui-serve-") {
			continue
		}
		info, ierr := de.Info()
		if ierr != nil || info.Size() == 0 {
			continue
		}
		if info.ModTime().After(newestMod) {
			newestMod = info.ModTime()
			newestID = id
			newestPath = filepath.Join(logsDir, de.Name())
		}
	}
	if newestPath == "" {
		return ""
	}
	errLine := extractLogErrorLine(readTailString(newestPath, 8192))
	if errLine == "" {
		return ""
	}
	modelByPrefix, engineByPrefix := r.svc.logDigestLabels(ctx)
	src, _, _ := inferLogSource(newestID, modelByPrefix, engineByPrefix)
	if src != "" {
		return src + ": " + errLine
	}
	return newestID + ": " + errLine
}

// extractLogErrorLine picks the most informative single-line failure reason
// from an engine log tail (preferring lines mentioning invalid arguments,
// out-of-memory, or explicit errors; falling back to the last non-empty line).
func extractLogErrorLine(tail string) string {
	lines := strings.Split(tail, "\n")
	var lastNonEmpty, bestErr string
	for _, raw := range lines {
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		lastNonEmpty = line
		low := strings.ToLower(line)
		switch {
		case strings.Contains(low, "invalid argument"),
			strings.Contains(low, "out of memory"),
			strings.Contains(low, "failed to allocate"),
			strings.Contains(low, "error:"),
			strings.Contains(low, "fatal"),
			strings.Contains(low, "panic:"),
			strings.Contains(low, "failed to load"):
			bestErr = line
		}
	}
	out := bestErr
	if out == "" {
		out = lastNonEmpty
	}
	const maxLen = 140
	if len(out) > maxLen {
		out = out[:maxLen-1] + "…"
	}
	return out
}

// fetchMetricsSnapshot fetches GET http://<addr>/metrics?format=json with a
// short timeout. The bearer key (if any) travels only in the request header.
func fetchMetricsSnapshot(ctx context.Context, addr, apiKey string) (router.MetricsSnapshot, bool) {
	return fetchDetachedMetrics(ctx, addr, apiKey, true)
}

func fetchDetachedMetrics(ctx context.Context, addr, apiKey string, includeCluster bool) (router.MetricsSnapshot, bool) {
	fetch := internalapp.RouterMetricsSummary
	if includeCluster {
		fetch = internalapp.RouterMetrics
	}
	snap, err := fetch(ctx, addr, apiKey)
	if err != nil {
		return router.MetricsSnapshot{}, false
	}
	return snap, true
}
