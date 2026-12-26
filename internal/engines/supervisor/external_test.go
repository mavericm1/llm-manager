package supervisor

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/store"
)

// extHelperEnv activates external-engine helper-process mode in the
// re-executed test binary. Deliberately avoids the LLMMGR_* prefix, which
// external-engines.toml validation forbids in ExternalEngineConfig.Environment.
const extHelperEnv = "EXT_SUPERVISOR_TEST_HELPER"

// TestExternalSupervisorHelperProcess is the pure-Go external-server helper
// spawned through the real *external.Adapter in supervisor tests.
func TestExternalSupervisorHelperProcess(t *testing.T) {
	if os.Getenv(extHelperEnv) != "1" {
		t.Skip("external supervisor helper mode (re-executed with " + extHelperEnv + "=1)")
	}
	args := flag.Args()
	if len(args) == 0 {
		t.Fatal("external helper requires a mode argument")
	}
	mode, args := args[0], args[1:]
	switch mode {
	case "readyz-transitions":
		extHelperReadyzTransitions(args)
	case "always-loading":
		extHelperFixedStatus(args, http.StatusServiceUnavailable, "still loading")
	case "ready-200":
		extHelperFixedStatus(args, http.StatusOK, "ready")
	case "worker-listens":
		worker := exec.Command(helperExePath, append([]string{"-test.run=^TestExternalSupervisorHelperProcess$", "--", "ready-200"}, args...)...)
		worker.Env = []string{extHelperEnv + "=1"}
		// Wait for the group signal to stop the serving worker, then reap it.
		term := make(chan os.Signal, 1)
		signal.Notify(term, syscall.SIGTERM)
		if err := worker.Run(); err != nil {
			t.Fatal(err)
		}
	case "terminal-500":
		_, _ = fmt.Fprintln(os.Stderr, "external-server: fatal: failed to load model weights")
		extHelperFixedStatus(args, http.StatusInternalServerError, "fatal init error")
	case "addr-in-use-once":
		extHelperAddrInUseOnce(args)
	case "fast-crash":
		time.Sleep(15 * time.Millisecond)
		_, _ = fmt.Fprintln(os.Stderr, "torch.cuda.OutOfMemoryError: CUDA out of memory")
		os.Exit(1)
	case "unrelated-bind-warning":
		_, _ = fmt.Fprintln(os.Stderr, "warning: metrics disabled: EADDRINUSE on 127.0.0.1:9100")
		_, _ = fmt.Fprintln(os.Stderr, "torch.cuda.OutOfMemoryError: CUDA out of memory")
		os.Exit(1)
	case "spawn-worker-child":
		extHelperSpawnWorkerChild(args)
	case "worker-sleep":
		if helperFlag(args, "ignore-sigterm", "0") == "1" {
			signal.Ignore(syscall.SIGTERM)
		}
		if readyFile := helperFlag(args, "ready-file", ""); readyFile != "" {
			tmp := readyFile + ".tmp"
			if err := os.WriteFile(tmp, []byte(strconv.Itoa(os.Getpid())), 0o600); err != nil {
				os.Exit(1)
			}
			if err := os.Rename(tmp, readyFile); err != nil {
				os.Exit(1)
			}
		}
		time.Sleep(5 * time.Minute)
		os.Exit(0)
	case "chatty":
		extHelperChatty(args)
	default:
		_, _ = fmt.Fprintf(os.Stderr, "unknown external helper mode %q\n", mode)
		os.Exit(2)
	}
}

func extHelperListen(host string, port int, handler http.Handler) {
	ln, err := net.Listen("tcp", net.JoinHostPort(host, strconv.Itoa(port)))
	if err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "external-helper: bind %s:%d: %v\n", host, port, err)
		os.Exit(1)
	}
	srv := &http.Server{Handler: handler}
	go func() { _ = srv.Serve(ln) }()
}

func extHelperReadyzTransitions(args []string) {
	_, _ = fmt.Fprintln(os.Stderr, "warning: optional metrics disabled: EADDRINUSE on alternate port")
	host := helperFlag(args, "host", "127.0.0.1")
	port := helperIntFlag(args, "port", 0)
	path := helperFlag(args, "path", "/readyz")
	if port <= 0 {
		os.Exit(2)
	}
	var probes atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc(path, func(w http.ResponseWriter, _ *http.Request) {
		switch probes.Add(1) {
		case 1:
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte("warming up"))
		case 2:
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte("loading shards"))
		default:
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ready"}`))
		}
	})
	extHelperListen(host, port, mux)
	helperWaitForSignal()
}

func extHelperFixedStatus(args []string, status int, body string) {
	host := helperFlag(args, "host", "127.0.0.1")
	port := helperIntFlag(args, "port", 0)
	path := helperFlag(args, "path", "/readyz")
	if port <= 0 {
		os.Exit(2)
	}
	mux := http.NewServeMux()
	mux.HandleFunc(path, func(w http.ResponseWriter, _ *http.Request) {
		if length := helperFlag(args, "content-length", ""); length != "" {
			w.Header().Set("Content-Length", length)
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	})
	// Install the signal handler before accepting the first probe. The
	// supervisor can terminate us immediately after it reads the response.
	term := make(chan os.Signal, 1)
	switch helperFlag(args, "sigterm", "trap") {
	case "default":
		signal.Reset(syscall.SIGTERM)
	case "ignore":
		signal.Ignore(syscall.SIGTERM)
	default:
		signal.Notify(term, syscall.SIGTERM)
	}
	extHelperListen(host, port, mux)
	<-term
	os.Exit(helperIntFlag(args, "failure-exit", 0))
}

func extHelperAddrInUseOnce(args []string) {
	host := helperFlag(args, "host", "127.0.0.1")
	port := helperIntFlag(args, "port", 0)
	marker := helperFlag(args, "marker", "")
	if port <= 0 || marker == "" {
		os.Exit(2)
	}
	if _, err := os.Stat(marker); err != nil {
		if werr := os.WriteFile(marker, []byte("1"), 0o600); werr != nil {
			_, _ = fmt.Fprintf(os.Stderr, "external-helper: write marker: %v\n", werr)
			os.Exit(1)
		}
		_, _ = fmt.Fprintf(os.Stderr, "OSError: [Errno 98] Address already in use (%s:%d)\n", host, port)
		os.Exit(1)
	}
	extHelperFixedStatus(args, http.StatusOK, `{"status":"ok"}`)
}

func extHelperSpawnWorkerChild(args []string) {
	host := helperFlag(args, "host", "127.0.0.1")
	port := helperIntFlag(args, "port", 0)
	path := helperFlag(args, "path", "/readyz")
	pidFile := helperFlag(args, "child-pidfile", "")
	ignoreTerm := helperFlag(args, "ignore-sigterm", "0") == "1"
	childIgnoreTerm := ignoreTerm || helperFlag(args, "child-ignore-sigterm", "0") == "1"
	detachStdio := helperFlag(args, "detach-worker-stdio", "0") == "1"
	if port <= 0 || pidFile == "" {
		os.Exit(2)
	}

	if ignoreTerm {
		signal.Ignore(syscall.SIGTERM)
	}

	readyFile := pidFile + ".ready"
	childArgs := []string{"-test.run=^TestExternalSupervisorHelperProcess$", "--", "worker-sleep", "--ready-file", readyFile}
	if childIgnoreTerm {
		childArgs = append(childArgs, "--ignore-sigterm", "1")
	}
	worker := exec.Command(helperExePath, childArgs...)
	worker.Env = []string{extHelperEnv + "=1"}
	if detachStdio {
		devNull, err := os.OpenFile(os.DevNull, os.O_RDWR, 0)
		if err != nil {
			_, _ = fmt.Fprintf(os.Stderr, "external-helper: open /dev/null: %v\n", err)
			os.Exit(1)
		}
		worker.Stdin = devNull
		worker.Stdout = devNull
		worker.Stderr = devNull
	}
	if err := worker.Start(); err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "external-helper: spawn worker: %v\n", err)
		os.Exit(1)
	}

	// Wait until the worker has installed its signal disposition so tests
	// never race Stop() against child Go runtime startup.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(readyFile); err == nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	tmpPid := pidFile + ".tmp"
	if err := os.WriteFile(tmpPid, []byte(strconv.Itoa(worker.Process.Pid)), 0o600); err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "external-helper: write pidfile: %v\n", err)
		os.Exit(1)
	}
	if err := os.Rename(tmpPid, pidFile); err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "external-helper: rename pidfile: %v\n", err)
		os.Exit(1)
	}

	mux := http.NewServeMux()
	mux.HandleFunc(path, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ready"))
	})
	mux.HandleFunc("/exit-clean", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("exiting"))
		go func() {
			time.Sleep(15 * time.Millisecond)
			os.Exit(0)
		}()
	})
	extHelperListen(host, port, mux)

	if ignoreTerm {
		select {} // Wait for SIGKILL from supervisor process-group escalation.
	}
	// Exit cleanly on SIGTERM WITHOUT signaling worker directly, verifying
	// that supervisor's process-group signal terminates the worker too.
	helperWaitForSignal()
}

func extHelperChatty(args []string) {
	port := helperIntFlag(args, "port", 0)
	kib := helperIntFlag(args, "kib", 256)
	if port <= 0 {
		os.Exit(2)
	}
	chunk := bytes.Repeat([]byte("e"), 4096)
	target := kib * 1024
	for written := 0; written < target; {
		n, err := os.Stdout.Write(chunk)
		if err != nil {
			os.Exit(1)
		}
		written += n
		if _, err := os.Stderr.Write(chunk); err != nil {
			os.Exit(1)
		}
	}
	_, _ = fmt.Fprintln(os.Stdout, "ext-chatty: stdout done")
	_, _ = fmt.Fprintln(os.Stderr, "ext-chatty: stderr done")
	extHelperFixedStatus(args, http.StatusOK, "ready")
}

func makeExtConfig(mode string, health config.ExternalHealthConfig, extraArgs ...string) config.ExternalEngineConfig {
	args := []string{
		"-test.run=^TestExternalSupervisorHelperProcess$",
		"--",
		mode,
		"--host", "${HOST}",
		"--port", "${PORT}",
		"--model", "${MODEL_PATH}",
	}
	if health.Path != "" {
		args = append(args, "--path", health.Path)
	}
	args = append(args, extraArgs...)
	return config.ExternalEngineConfig{
		Executable: helperExePath,
		Formats:    []string{"gguf"},
		Backend:    "cpu",
		Args:       args,
		Health:     health,
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
		Environment: map[string]string{
			extHelperEnv: "1",
		},
	}
}

func makeExtAdapterAndWorkload(t *testing.T, name string, cfg config.ExternalEngineConfig, workloadID string) (*external.Adapter, adapters.Workload) {
	t.Helper()
	a, err := external.NewAdapter(name, cfg, nil)
	if err != nil {
		t.Fatalf("external.NewAdapter(%q): %v", name, err)
	}
	execSHA, resolvedExec, err := config.HashExternalExecutable(helperExePath)
	if err != nil {
		t.Fatalf("HashExternalExecutable: %v", err)
	}
	digest := config.CanonicalIdentityDigest(name, cfg, execSHA, resolvedExec)
	w := adapters.Workload{
		ID:            workloadID,
		PublicModelID: "test-model",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/llmmgr-test/models",
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []adapters.ResolvedMember{
			{
				Role:         adapters.RoleWeights,
				RelativePath: "test.gguf",
				AbsPath:      "/llmmgr-test/models/test.gguf",
				Size:         1024,
				SHA256:       strings.Repeat("a", 64),
			},
		},
		Engine: adapters.EngineRef{
			Digest:           digest,
			ExecutableSHA256: execSHA,
			ExecutablePath:   helperExePath,
			Name:             a.Name(),
			Variant:          "external",
			Version:          "external",
			Adapter:          a.Name(),
			AdapterVersion:   a.Version(),
			Backend:          cfg.Backend,
			Linkage:          adapters.LinkageExternal,
			Origin:           adapters.OriginExternal,
		},
	}
	return a, w
}

func TestExternalSupervisorCustomHealthReadyzAndGracefulShutdown(t *testing.T) {
	rec := &stateRecorder{}
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.OnStateChange = rec.record
		c.HealthPollInterval = 15 * time.Millisecond
	})

	cfg := makeExtConfig("readyz-transitions", config.ExternalHealthConfig{
		Path:          "/readyz",
		ReadyStatus:   []int{200},
		LoadingStatus: []int{429, 503},
	})
	adapter, w := makeExtAdapterAndWorkload(t, "custom-readyz", cfg, "ext-readyz")
	mustRegister(t, reg, adapter)

	h, err := sup.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })

	if h.State() != adapters.StateReady {
		t.Fatalf("state = %q, want ready", h.State())
	}
	resp, err := http.Get(h.Endpoint() + "/readyz")
	if err != nil {
		t.Fatalf("GET /readyz: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /readyz status = %d, want 200", resp.StatusCode)
	}

	if lease := findLease(readLeases(t, paths), h.ID()); lease == nil || lease.State != string(adapters.StateReady) {
		t.Fatalf("lease = %+v, want ready lease", lease)
	}

	stopCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := h.Stop(stopCtx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	if h.State() != adapters.StateStopped {
		t.Errorf("state after Stop = %q, want stopped", h.State())
	}
	select {
	case res := <-h.Wait():
		if !res.Intentional || res.ExitCode != 0 {
			t.Errorf("ExitResult = %+v, want intentional exit 0", res)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Wait() timed out after Stop")
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after Stop = %+v, want none", leases)
	}
	wantStates := []adapters.InstanceState{
		adapters.StateStarting, adapters.StateReady,
		adapters.StateStopping, adapters.StateStopped,
	}
	if got := rec.states(); !equalStates(got, wantStates) {
		t.Errorf("state transitions = %v, want %v", got, wantStates)
	}
}

func TestExternalSupervisorPerAdapterStartupTimeout(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.StartupTimeout = 30 * time.Second // Must be overridden by adapter's 1s timeout.
		c.HealthPollInterval = 20 * time.Millisecond
	})

	cfg := makeExtConfig("always-loading", config.ExternalHealthConfig{
		Path:           "/readyz",
		ReadyStatus:    []int{200},
		LoadingStatus:  []int{503},
		StartupTimeout: "1s",
	})
	adapter, w := makeExtAdapterAndWorkload(t, "short-timeout", cfg, "ext-timeout")
	mustRegister(t, reg, adapter)

	start := time.Now()
	h, err := sup.Start(context.Background(), w)
	elapsed := time.Since(start)
	if h != nil {
		stopHandle(t, h)
		t.Fatal("Start returned a handle despite per-adapter startup timeout")
	}
	if !errors.Is(err, ErrStartupTimeout) {
		t.Fatalf("Start error = %v, want ErrStartupTimeout", err)
	}
	if elapsed >= 10*time.Second {
		t.Fatalf("Start took %s; did not honor per-adapter 1s startup_timeout", elapsed)
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after timeout = %+v, want none", leases)
	}
}

func TestExternalSupervisorTerminalHealthFailureAbortsPromptly(t *testing.T) {
	rec := &stateRecorder{}
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.OnStateChange = rec.record
		c.StartupTimeout = 30 * time.Second
		c.HealthPollInterval = 15 * time.Millisecond
	})

	cfg := makeExtConfig("terminal-500", config.ExternalHealthConfig{
		Path:          "/readyz",
		ReadyStatus:   []int{200},
		LoadingStatus: []int{503},
	})
	adapter, w := makeExtAdapterAndWorkload(t, "term-500", cfg, "ext-500")
	mustRegister(t, reg, adapter)

	start := time.Now()
	h, err := sup.Start(context.Background(), w)
	elapsed := time.Since(start)
	if h != nil {
		stopHandle(t, h)
		t.Fatal("Start returned a handle despite HTTP 500 health failure")
	}
	if elapsed >= 5*time.Second {
		t.Fatalf("Start took %s on HTTP 500 terminal health failure (should abort promptly)", elapsed)
	}
	var startErr *StartError
	if !errors.As(err, &startErr) {
		t.Fatalf("Start error = %T (%v), want *StartError", err, err)
	}
	if !strings.Contains(startErr.Classified.Summary, "HTTP 500") {
		t.Errorf("StartError summary = %q, want mention of HTTP 500", startErr.Classified.Summary)
	}
	if startErr.Exit != nil {
		t.Errorf("clean stop after HTTP 500 reported as a crash: %+v", startErr.Exit)
	}
	if got := rec.states(); !equalStates(got, []adapters.InstanceState{adapters.StateStarting, adapters.StateStopping, adapters.StateStopped}) {
		t.Errorf("clean stop after HTTP 500: %v", got)
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after terminal health failure = %+v, want none", leases)
	}
}

func TestTerminalHealthFailureIntentionalShutdown(t *testing.T) {
	for _, tc := range []struct{ disposition, signal string }{
		{"default", "SIGTERM"},
		{"ignore", "SIGKILL"},
	} {
		t.Run(tc.signal, func(t *testing.T) {
			rec := &stateRecorder{}
			sup, reg, paths := newTestSupervisor(t, func(c *Config) {
				c.OnStateChange = rec.record
				c.ShutdownGrace = 200 * time.Millisecond
			})
			cfg := makeExtConfig("ready-200", config.ExternalHealthConfig{Path: "/readyz"},
				"--content-length", "100", "--sigterm", tc.disposition)
			adapter, w := makeExtAdapterAndWorkload(t, "term-signal", cfg, "ext-term-signal")
			mustRegister(t, reg, adapter)
			h, err := sup.Start(t.Context(), w)
			if h != nil {
				stopHandle(t, h)
				t.Fatal("terminal health failure reported as ready")
			}
			var failure *StartError
			if !errors.As(err, &failure) || !errors.Is(err, io.ErrUnexpectedEOF) || failure.Classified.Class == adapters.ErrClassNone {
				t.Fatalf("lost health failure: %v", err)
			}
			exit := failure.Exit
			if exit == nil || exit.Signal != tc.signal || !exit.Intentional || exit.Classified.Class != adapters.ErrClassNone {
				t.Errorf("want intentional %s during cleanup, got %+v", tc.signal, exit)
			}
			var waitErr *exec.ExitError
			if errors.As(err, &waitErr) {
				t.Errorf("cleanup signal surfaced as startup cause: %v", waitErr)
			}
			if got := rec.states(); !equalStates(got, []adapters.InstanceState{adapters.StateStarting, adapters.StateStopping, adapters.StateStopped}) {
				t.Errorf("intentional shutdown: %v", got)
			}
			if leases := readLeases(t, paths); len(leases) != 0 {
				t.Errorf("leaked leases: %+v", leases)
			}
		})
	}
}

func TestTerminalHealthFailurePreservesChildExit(t *testing.T) {
	rec := &stateRecorder{}
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.OnStateChange = rec.record
		c.HealthPollInterval = 15 * time.Millisecond
	})
	// The short body makes the real probe fail before the child reports
	// its own exit. Both errors must remain available to callers.
	cfg := makeExtConfig("ready-200", config.ExternalHealthConfig{Path: "/readyz"}, "--content-length", "100", "--failure-exit", "17")
	adapter, w := makeExtAdapterAndWorkload(t, "term-exit", cfg, "ext-term-exit")
	mustRegister(t, reg, adapter)
	h, err := sup.Start(t.Context(), w)
	if h != nil {
		stopHandle(t, h)
		t.Fatal("terminal health failure reported as ready")
	}
	var failure *StartError
	if !errors.As(err, &failure) || !strings.Contains(failure.Classified.Summary, "read health response") || !errors.Is(failure, io.ErrUnexpectedEOF) {
		t.Fatalf("missing terminal health diagnostic: %v", err)
	}
	if failure.Exit == nil || failure.Exit.ExitCode != 17 || failure.Exit.Intentional {
		t.Fatalf("expected failed child exit 17, got %+v", failure.Exit)
	}
	var waitErr *exec.ExitError
	if !errors.As(failure, &waitErr) || waitErr.ExitCode() != 17 {
		t.Fatalf("missing underlying wait error: %v", failure.Err)
	}
	if got := rec.states(); !equalStates(got, []adapters.InstanceState{adapters.StateStarting, adapters.StateCrashed}) {
		t.Errorf("unexpected exit 17: %v", got)
	}
	if len(readLeases(t, paths)) != 0 {
		t.Error("terminal failure leaked a lease")
	}
}

func TestExternalSupervisorPortCollisionRetry(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "ext-bind-race.marker")
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.HealthPollInterval = 15 * time.Millisecond
	})

	cfg := makeExtConfig("addr-in-use-once", config.ExternalHealthConfig{
		Path: "/health",
	}, "--marker", marker)
	adapter, w := makeExtAdapterAndWorkload(t, "bind-retry", cfg, "ext-bind-retry")
	mustRegister(t, reg, adapter)

	h, err := sup.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("Start with retryable address-in-use: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })

	if h.State() != adapters.StateReady {
		t.Fatalf("state = %q, want ready", h.State())
	}
	logText, err := sup.ReadLogFile(h.ID(), 0)
	if err != nil {
		t.Fatalf("ReadLogFile: %v", err)
	}
	if !strings.Contains(logText, "Address already in use") || !strings.Contains(logText, "retrying") {
		t.Errorf("log missing bind-race retry diagnostics: %q", logText)
	}
	leases := readLeases(t, paths)
	if len(leases) != 1 || leases[0].LeaseID != h.ID() {
		t.Errorf("leases = %+v, want 1 lease for %q", leases, h.ID())
	}
}

func TestExternalSupervisorWorkerOwnsListener(t *testing.T) {
	sup, reg, _ := newTestSupervisor(t, nil)
	cfg := makeExtConfig("worker-listens", config.ExternalHealthConfig{Path: "/health"})
	adapter, w := makeExtAdapterAndWorkload(t, "worker-owner", cfg, "ext-worker-listens")
	mustRegister(t, reg, adapter)
	h, err := sup.Start(t.Context(), w)
	if err != nil {
		t.Fatal(err)
	}
	stopHandle(t, h)
}

type competingListener struct {
	adapters.Adapter
	t        *testing.T
	port     int
	status   int
	untraced bool
}

func (a *competingListener) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	if a.untraced && endpoint == endpointURL(a.port) {
		// A custom transport can report readiness without a GotConn callback.
		return adapters.HealthResult{State: adapters.HealthReady}
	}
	return a.Adapter.HealthCheck(ctx, endpoint)
}

func (a *competingListener) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	spec, err := a.Adapter.BuildCmd(w, host, port)
	if err != nil || a.port != 0 {
		return spec, err
	}
	// The test process wins the bind while the supervised child has yet to
	// start. No stderr diagnostic is needed to identify this listener.
	ln, err := net.Listen("tcp4", net.JoinHostPort(host, strconv.Itoa(port)))
	if err != nil {
		return adapters.CmdSpec{}, err
	}
	a.port = port
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(a.status)
		_, _ = io.WriteString(w, "unrelated listener")
	})}
	go func() { _ = srv.Serve(ln) }()
	a.t.Cleanup(func() { _ = srv.Close() })
	// The launcher is still loading when the unrelated listener responds.
	spec.Args = []string{"-test.run=^TestExternalSupervisorHelperProcess$", "--", "worker-sleep"}
	return spec, nil
}

func TestExternalSupervisorIgnoresUnrelatedBindWarningOnExit(t *testing.T) {
	sup, reg, _ := newTestSupervisor(t, nil)
	cfg := makeExtConfig("unrelated-bind-warning", config.ExternalHealthConfig{Path: "/health"})
	adapter, w := makeExtAdapterAndWorkload(t, "other-port", cfg, "ext-other-port")
	mustRegister(t, reg, adapter)
	h, err := sup.Start(t.Context(), w)
	if h != nil {
		stopHandle(t, h)
		t.Fatal("crashing engine reported ready")
	}
	var failure *StartError
	if !errors.As(err, &failure) || failure.Attempt != 1 || failure.Classified.Class != adapters.ErrClassInsufficientMemory ||
		!strings.Contains(failure.StderrTail, "EADDRINUSE") {
		t.Fatalf("expected original failure without retry, got %v", err)
	}
}

func TestExternalSupervisorProbeBeforeBindExit(t *testing.T) {
	for _, tc := range []struct {
		name               string
		status, attempts   int
		failNext, untraced bool
	}{
		{"failed-probe", 404, 3, false, false},
		{"unrelated-ready", 200, 3, false, false},
		{"unrelated-loading", 503, 3, false, false},
		{"untraced-ready", 200, 3, false, true},
		{"bounded", 404, 1, false, false},
		{"new-error", 404, 3, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sup, reg, paths := newTestSupervisor(t, func(c *Config) {
				c.MaxPortRetries = tc.attempts
				c.HealthPollInterval = 15 * time.Millisecond
			})
			mode := "ready-200"
			if tc.failNext {
				mode = "fast-crash"
			}
			cfg := makeExtConfig(mode, config.ExternalHealthConfig{Path: "/health"})
			adapter, w := makeExtAdapterAndWorkload(t, "bind-probe", cfg, "ext-bind-probe")
			competing := &competingListener{Adapter: adapter, t: t, status: tc.status, untraced: tc.untraced}
			mustRegister(t, reg, competing)
			h, err := sup.Start(t.Context(), w)
			if h != nil {
				t.Cleanup(func() { stopHandle(t, h) })
				if h.Endpoint() == endpointURL(competing.port) {
					t.Fatal("accepted unrelated listener as the engine")
				}
			}
			if tc.attempts == 1 || tc.failNext {
				var failure *StartError
				wantAttempt, wantClass := 1, adapters.ErrClassAddressInUse
				if tc.failNext {
					wantAttempt, wantClass = 2, adapters.ErrClassInsufficientMemory
				}
				if !errors.As(err, &failure) || failure.Attempt != wantAttempt || failure.Classified.Class != wantClass {
					t.Fatalf("want attempt %d and %s: %v", wantAttempt, wantClass, err)
				}
				if len(readLeases(t, paths)) != 0 {
					t.Fatal("failure leaked a lease")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			log, err := sup.ReadLogFile(h.ID(), 0)
			if err != nil || strings.Count(log, "retrying with a fresh ephemeral port") != 1 {
				t.Fatalf("expected one retry: %q %v", log, err)
			}
			if !strings.Contains(log, errForeignListener.Error()) {
				t.Errorf("missing listener ownership diagnostic: %q", log)
			}
			if strings.Contains(log, "unrelated listener") {
				t.Error("copied the unrelated health response into the engine log")
			}
			if leases := readLeases(t, paths); len(leases) != 1 || leases[0].PID != h.PID() {
				t.Fatalf("unexpected leases: %+v", leases)
			}
		})
	}
}

func TestExternalSupervisorFastExitClassifiedImmediately(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.StartupTimeout = 30 * time.Second
	})

	cfg := makeExtConfig("fast-crash", config.ExternalHealthConfig{Path: "/health"})
	adapter, w := makeExtAdapterAndWorkload(t, "fast-crash", cfg, "ext-fast-crash")
	mustRegister(t, reg, adapter)

	start := time.Now()
	h, err := sup.Start(context.Background(), w)
	elapsed := time.Since(start)
	if h != nil {
		stopHandle(t, h)
		t.Fatal("Start returned a handle for fast-crashing external server")
	}
	if elapsed >= 5*time.Second {
		t.Fatalf("Start took %s for a fast crash", elapsed)
	}
	var startErr *StartError
	if !errors.As(err, &startErr) {
		t.Fatalf("Start error = %T (%v), want *StartError", err, err)
	}
	if startErr.Classified.Class != adapters.ErrClassInsufficientMemory {
		t.Errorf("class = %q, want %q", startErr.Classified.Class, adapters.ErrClassInsufficientMemory)
	}
	if startErr.Exit == nil || startErr.Exit.Intentional {
		t.Errorf("Exit = %+v, want non-intentional exit", startErr.Exit)
	}
	if !strings.Contains(startErr.StderrTail, "OutOfMemoryError") {
		t.Errorf("StderrTail = %q, missing OOM marker", startErr.StderrTail)
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after crash = %+v, want none", leases)
	}
}

func TestExternalSupervisorStartupCancellation(t *testing.T) {
	rec := &stateRecorder{}
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.OnStateChange = rec.record
		c.StartupTimeout = 30 * time.Second
		c.HealthPollInterval = 20 * time.Millisecond
	})

	cfg := makeExtConfig("always-loading", config.ExternalHealthConfig{
		Path:          "/readyz",
		ReadyStatus:   []int{200},
		LoadingStatus: []int{503},
	})
	adapter, w := makeExtAdapterAndWorkload(t, "cancel-ext", cfg, "ext-cancel")
	mustRegister(t, reg, adapter)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	type res struct {
		h   adapters.ProcessHandle
		err error
	}
	ch := make(chan res, 1)
	go func() {
		h, err := sup.Start(ctx, w)
		ch <- res{h, err}
	}()

	var childPID int
	if !waitFor(10*time.Second, func() bool {
		for _, lease := range readLeases(t, paths) {
			if lease.WorkloadID == "ext-cancel" {
				childPID = lease.PID
				return true
			}
		}
		return false
	}) {
		t.Fatal("lease never appeared for loading external server")
	}

	cancel()
	select {
	case out := <-ch:
		if got := rec.states(); !equalStates(got, []adapters.InstanceState{adapters.StateStarting, adapters.StateStopping, adapters.StateStopped}) {
			t.Errorf("canceled startup: %v", got)
		}
		if out.h != nil {
			stopHandle(t, out.h)
			t.Fatal("Start returned a handle after cancellation")
		}
		if !errors.Is(out.err, context.Canceled) {
			t.Fatalf("Start error = %v, want context.Canceled", out.err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("Start did not return after context cancellation")
	}

	if !waitFor(5*time.Second, func() bool { return processGone(childPID) }) {
		t.Errorf("external child pid %d survived startup cancellation", childPID)
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after cancellation = %+v, want none", leases)
	}
}

func TestExternalSupervisorChildProcessCleanup(t *testing.T) {
	cases := []struct {
		name          string
		ignoreSIGTERM bool
		shutdownGrace time.Duration
	}{
		{name: "graceful-group-sigterm", ignoreSIGTERM: false, shutdownGrace: 2 * time.Second},
		{name: "stubborn-group-sigkill", ignoreSIGTERM: true, shutdownGrace: 150 * time.Millisecond},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sup, reg, paths := newTestSupervisor(t, func(c *Config) {
				c.ShutdownGrace = tc.shutdownGrace
				c.HealthPollInterval = 15 * time.Millisecond
			})

			pidFile := filepath.Join(t.TempDir(), "grandchild.pid")
			extra := []string{"--child-pidfile", pidFile}
			if tc.ignoreSIGTERM {
				extra = append(extra, "--ignore-sigterm", "1")
			}
			cfg := makeExtConfig("spawn-worker-child", config.ExternalHealthConfig{
				Path: "/readyz",
			}, extra...)
			adapter, w := makeExtAdapterAndWorkload(t, "worker-parent", cfg, "ext-"+tc.name)
			mustRegister(t, reg, adapter)

			h, err := sup.Start(context.Background(), w)
			if err != nil {
				t.Fatalf("Start: %v", err)
			}

			rawPID, err := os.ReadFile(pidFile)
			if err != nil {
				stopHandle(t, h)
				t.Fatalf("read grandchild pidfile: %v", err)
			}
			grandchildPID, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
			if err != nil || grandchildPID <= 0 {
				stopHandle(t, h)
				t.Fatalf("invalid grandchild pid %q: %v", string(rawPID), err)
			}
			t.Cleanup(func() {
				// Safety net so a failing assertion never leaves an orphan process.
				_ = syscall.Kill(grandchildPID, syscall.SIGKILL)
			})

			mainPID := h.PID()
			if !store.ProcessAlive(mainPID) {
				t.Fatalf("main pid %d not alive before Stop", mainPID)
			}
			if !store.ProcessAlive(grandchildPID) {
				t.Fatalf("grandchild pid %d not alive before Stop", grandchildPID)
			}

			stopCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			if err := h.Stop(stopCtx); err != nil {
				t.Fatalf("Stop: %v", err)
			}

			if !waitFor(5*time.Second, func() bool { return processGone(mainPID) }) {
				t.Errorf("main pid %d survived Stop", mainPID)
			}
			if !waitFor(5*time.Second, func() bool { return processGone(grandchildPID) }) {
				t.Errorf("grandchild worker pid %d survived Stop (orphan leaked!)", grandchildPID)
			}
			if leases := readLeases(t, paths); len(leases) != 0 {
				t.Errorf("leases after Stop = %+v, want none", leases)
			}
		})
	}
}

func TestExternalSupervisorBoundedLogsAndDigestRegistryReload(t *testing.T) {
	t.Run("bounded-log-capture", func(t *testing.T) {
		sup, reg, _ := newTestSupervisor(t, func(c *Config) {
			c.HealthPollInterval = 15 * time.Millisecond
		})
		cfg := makeExtConfig("chatty", config.ExternalHealthConfig{Path: "/health"}, "--kib", "256")
		adapter, w := makeExtAdapterAndWorkload(t, "ext-chatty", cfg, "ext-chatty")
		mustRegister(t, reg, adapter)

		h, err := sup.Start(context.Background(), w)
		if err != nil {
			t.Fatalf("Start chatty external server: %v", err)
		}
		t.Cleanup(func() { stopHandle(t, h) })

		tail := h.LogTail(1 << 20)
		if len(tail) == 0 || len(tail) > DefaultRingBytes {
			t.Errorf("LogTail len = %d, want in (0, %d]", len(tail), DefaultRingBytes)
		}
		if err := h.Stop(context.Background()); err != nil {
			t.Fatalf("Stop: %v", err)
		}
		logText, err := sup.ReadLogFile(h.ID(), 0)
		if err != nil {
			t.Fatalf("ReadLogFile: %v", err)
		}
		if len(logText) < 512*1024 {
			t.Errorf("log file len = %d, want >= 512 KiB", len(logText))
		}
		if !strings.Contains(logText, "ext-chatty: stdout done") || !strings.Contains(logText, "ext-chatty: stderr done") {
			t.Error("log file missing stdout/stderr completion markers")
		}
	})

	t.Run("register-digest-adapter-and-update-registry", func(t *testing.T) {
		sup, reg1, _ := newTestSupervisor(t, func(c *Config) {
			c.HealthPollInterval = 15 * time.Millisecond
		})

		// Version 1 of external engine "reload-eng" serves /readyz-v1.
		cfgV1 := makeExtConfig("readyz-transitions", config.ExternalHealthConfig{
			Path:          "/readyz-v1",
			ReadyStatus:   []int{200},
			LoadingStatus: []int{429, 503},
		})
		aV1, wV1 := makeExtAdapterAndWorkload(t, "reload-eng", cfgV1, "reload-v1")
		mustRegister(t, reg1, aV1)
		sup.RegisterDigestAdapter(wV1.Engine.Digest, aV1)

		// Version 2 of the SAME external engine name "reload-eng" serves /readyz-v2.
		cfgV2 := makeExtConfig("readyz-transitions", config.ExternalHealthConfig{
			Path:          "/readyz-v2",
			ReadyStatus:   []int{200},
			LoadingStatus: []int{429, 503},
		})
		aV2, wV2 := makeExtAdapterAndWorkload(t, "reload-eng", cfgV2, "reload-v2")
		if wV1.Engine.Digest == wV2.Engine.Digest {
			t.Fatal("v1 and v2 configs produced identical digests")
		}

		// Hot-reload the registry to reg2 containing only v2, while keeping v1 pinned by digest.
		reg2 := adapters.NewRegistry()
		mustRegister(t, reg2, aV2)
		sup.UpdateRegistry(reg2)
		sup.RegisterDigestAdapter(wV2.Engine.Digest, aV2)

		// Starting wV1 MUST still resolve immutable aV1 (/readyz-v1), NOT reg2's aV2!
		h1, err := sup.Start(context.Background(), wV1)
		if err != nil {
			t.Fatalf("Start wV1 after registry reload: %v", err)
		}
		t.Cleanup(func() { stopHandle(t, h1) })

		resp1, err := http.Get(h1.Endpoint() + "/readyz-v1")
		if err != nil {
			t.Fatalf("GET /readyz-v1: %v", err)
		}
		_ = resp1.Body.Close()
		if resp1.StatusCode != http.StatusOK {
			t.Errorf("v1 endpoint /readyz-v1 status = %d, want 200", resp1.StatusCode)
		}

		// Starting wV2 resolves aV2 (/readyz-v2).
		h2, err := sup.Start(context.Background(), wV2)
		if err != nil {
			t.Fatalf("Start wV2: %v", err)
		}
		t.Cleanup(func() { stopHandle(t, h2) })

		resp2, err := http.Get(h2.Endpoint() + "/readyz-v2")
		if err != nil {
			t.Fatalf("GET /readyz-v2: %v", err)
		}
		_ = resp2.Body.Close()
		if resp2.StatusCode != http.StatusOK {
			t.Errorf("v2 endpoint /readyz-v2 status = %d, want 200", resp2.StatusCode)
		}

		// Starting a workload with an unregistered digest falls back to the updated reg2 (aV2).
		wFallback := wV2
		wFallback.ID = "reload-fallback"
		wFallback.Engine.Digest = strings.Repeat("9", 64)
		h3, err := sup.Start(context.Background(), wFallback)
		if err != nil {
			t.Fatalf("Start fallback workload via UpdateRegistry: %v", err)
		}
		t.Cleanup(func() { stopHandle(t, h3) })

		resp3, err := http.Get(h3.Endpoint() + "/readyz-v2")
		if err != nil {
			t.Fatalf("GET fallback /readyz-v2: %v", err)
		}
		_ = resp3.Body.Close()
		if resp3.StatusCode != http.StatusOK {
			t.Errorf("fallback endpoint /readyz-v2 status = %d, want 200", resp3.StatusCode)
		}
	})
}

func TestExternalSupervisorCooperativeParentStubbornGrandchildStop(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.ShutdownGrace = 150 * time.Millisecond
		c.HealthPollInterval = 15 * time.Millisecond
	})

	pidFile := filepath.Join(t.TempDir(), "stubborn-grandchild.pid")
	cfg := makeExtConfig("spawn-worker-child", config.ExternalHealthConfig{
		Path: "/readyz",
	}, "--child-pidfile", pidFile, "--child-ignore-sigterm", "1", "--detach-worker-stdio", "1")
	adapter, w := makeExtAdapterAndWorkload(t, "coop-parent-stubborn-child", cfg, "ext-coop-stop")
	mustRegister(t, reg, adapter)

	h, err := sup.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}

	rawPID, err := os.ReadFile(pidFile)
	if err != nil {
		stopHandle(t, h)
		t.Fatalf("read grandchild pidfile: %v", err)
	}
	grandchildPID, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
	if err != nil || grandchildPID <= 0 {
		stopHandle(t, h)
		t.Fatalf("invalid grandchild pid %q: %v", string(rawPID), err)
	}
	t.Cleanup(func() {
		_ = syscall.Kill(grandchildPID, syscall.SIGKILL)
	})

	mainPID := h.PID()
	if !store.ProcessAlive(mainPID) {
		t.Fatalf("main pid %d not alive before Stop", mainPID)
	}
	if !store.ProcessAlive(grandchildPID) {
		t.Fatalf("grandchild pid %d not alive before Stop", grandchildPID)
	}

	stopCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err := h.Stop(stopCtx); err != nil {
		t.Fatalf("Stop: %v", err)
	}

	// Grandchild MUST already be dead (ESRCH) BEFORE Stop returns so GPU
	// reservations are never released while a worker still holds VRAM.
	if processGroupAlive(mainPID) {
		t.Errorf("process group -%d still alive immediately after Stop returned", mainPID)
	}
	if err := syscall.Kill(grandchildPID, 0); !errors.Is(err, syscall.ESRCH) {
		t.Errorf("grandchild pid %d still exists immediately after Stop returned: kill(0) err = %v, want ESRCH", grandchildPID, err)
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after Stop = %+v, want none", leases)
	}
}

func TestExternalSupervisorUnpromptedCleanParentExitKillsStubbornGrandchild(t *testing.T) {
	sup, reg, paths := newTestSupervisor(t, func(c *Config) {
		c.ShutdownGrace = 150 * time.Millisecond
		c.HealthPollInterval = 15 * time.Millisecond
	})

	pidFile := filepath.Join(t.TempDir(), "unprompted-grandchild.pid")
	cfg := makeExtConfig("spawn-worker-child", config.ExternalHealthConfig{
		Path: "/readyz",
	}, "--child-pidfile", pidFile, "--child-ignore-sigterm", "1", "--detach-worker-stdio", "1")
	adapter, w := makeExtAdapterAndWorkload(t, "unprompted-clean-exit", cfg, "ext-unprompted-exit")
	mustRegister(t, reg, adapter)

	h, err := sup.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })

	rawPID, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatalf("read grandchild pidfile: %v", err)
	}
	grandchildPID, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
	if err != nil || grandchildPID <= 0 {
		t.Fatalf("invalid grandchild pid %q: %v", string(rawPID), err)
	}
	t.Cleanup(func() {
		_ = syscall.Kill(grandchildPID, syscall.SIGKILL)
	})

	mainPID := h.PID()
	if !store.ProcessAlive(mainPID) || !store.ProcessAlive(grandchildPID) {
		t.Fatalf("expected both main=%d and grandchild=%d alive before exit", mainPID, grandchildPID)
	}

	// Trigger an unprompted clean exit (exit code 0) of the direct child
	// without calling Stop().
	resp, err := http.Get(h.Endpoint() + "/exit-clean")
	if err != nil {
		t.Fatalf("GET /exit-clean: %v", err)
	}
	_ = resp.Body.Close()

	select {
	case res := <-h.Wait():
		if res.Intentional {
			t.Errorf("ExitResult.Intentional = true, want false for unprompted exit")
		}
		if res.ExitCode != 0 {
			t.Errorf("ExitResult.ExitCode = %d, want 0", res.ExitCode)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Wait() timed out after unprompted parent clean exit")
	}

	// Orphaned stubborn grandchild MUST be dead (ESRCH) before Wait() delivers.
	if processGroupAlive(mainPID) {
		t.Errorf("process group -%d still alive after Wait() delivered", mainPID)
	}
	if err := syscall.Kill(grandchildPID, 0); !errors.Is(err, syscall.ESRCH) {
		t.Errorf("orphaned grandchild pid %d survived unprompted clean parent exit: kill(0) err = %v, want ESRCH", grandchildPID, err)
	}
	if h.State() != adapters.StateCrashed {
		t.Errorf("state = %q, want crashed", h.State())
	}
	if leases := readLeases(t, paths); len(leases) != 0 {
		t.Errorf("leases after unprompted exit = %+v, want none", leases)
	}
}

func TestSupervisorStartupTimeoutPrecedence(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	reg := adapters.NewRegistry()

	cfg := makeExtConfig("always-loading", config.ExternalHealthConfig{
		Path:           "/readyz",
		ReadyStatus:    []int{200},
		LoadingStatus:  []int{503},
		StartupTimeout: "12s",
	})
	extAdapter, extWorkload := makeExtAdapterAndWorkload(t, "timeout-prec", cfg, "ext-timeout-prec")
	mustRegister(t, reg, extAdapter)

	stdAdapter := helperAdapterFor("ready-after-ticks")
	mustRegister(t, reg, stdAdapter)
	stdWorkload := helperWorkload("std-timeout-prec")

	// 1. Default supervisor (no explicit option): adapter's 12s wins over
	//    supervisor fallback (30s); standard adapter uses supervisor fallback.
	supDefault, err := NewSupervisor(Config{
		Paths:              paths,
		Registry:           reg,
		StartupTimeout:     30 * time.Second,
		HealthPollInterval: 15 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewSupervisor(default): %v", err)
	}
	if got := supDefault.EffectiveStartupTimeout(extWorkload); got != 12*time.Second {
		t.Errorf("default EffectiveStartupTimeout(external) = %s, want 12s", got)
	}
	if got := supDefault.EffectiveStartupTimeout(stdWorkload); got != 30*time.Second {
		t.Errorf("default EffectiveStartupTimeout(standard) = %s, want 30s", got)
	}

	// 2. Explicit startup timeout option wins over adapter's 12s timeout both
	//    in EffectiveStartupTimeout and during live Start().
	supExplicit, err := NewSupervisor(Config{
		Paths:              paths,
		Registry:           reg,
		StartupTimeout:     30 * time.Second,
		HealthPollInterval: 15 * time.Millisecond,
	}, WithExplicitStartupTimeout(250*time.Millisecond))
	if err != nil {
		t.Fatalf("NewSupervisor(explicit): %v", err)
	}
	if got := supExplicit.EffectiveStartupTimeout(extWorkload); got != 250*time.Millisecond {
		t.Errorf("explicit EffectiveStartupTimeout(external) = %s, want 250ms", got)
	}
	if got := supExplicit.EffectiveStartupTimeout(stdWorkload); got != 250*time.Millisecond {
		t.Errorf("explicit EffectiveStartupTimeout(standard) = %s, want 250ms", got)
	}

	start := time.Now()
	h, err := supExplicit.Start(context.Background(), extWorkload)
	elapsed := time.Since(start)
	if h != nil {
		stopHandle(t, h)
		t.Fatal("Start returned handle despite explicit 250ms timeout")
	}
	if !errors.Is(err, ErrStartupTimeout) {
		t.Fatalf("Start error = %v, want ErrStartupTimeout", err)
	}
	if elapsed >= 5*time.Second {
		t.Fatalf("Start took %s; explicit 250ms startup timeout did not override adapter's 12s default", elapsed)
	}
}

func TestSupervisorPruneDigestAdapters(t *testing.T) {
	sup, reg, _ := newTestSupervisor(t, func(c *Config) {
		c.StartupTimeout = 30 * time.Second
		c.HealthPollInterval = 15 * time.Millisecond
	})

	aKeep, wKeep := makeExtAdapterAndWorkload(t, "prune-keep", makeExtConfig("readyz-transitions", config.ExternalHealthConfig{
		Path:          "/readyz-keep",
		ReadyStatus:   []int{200},
		LoadingStatus: []int{429, 503},
	}), "prune-keep")
	aLive, wLive := makeExtAdapterAndWorkload(t, "prune-live", makeExtConfig("readyz-transitions", config.ExternalHealthConfig{
		Path:          "/readyz-live",
		ReadyStatus:   []int{200},
		LoadingStatus: []int{429, 503},
	}), "prune-live")
	aStarting, wStarting := makeExtAdapterAndWorkload(t, "prune-starting", makeExtConfig("always-loading", config.ExternalHealthConfig{
		Path:          "/readyz-start",
		ReadyStatus:   []int{200},
		LoadingStatus: []int{503},
	}), "prune-starting")
	aStale, wStale := makeExtAdapterAndWorkload(t, "prune-stale", makeExtConfig("readyz-transitions", config.ExternalHealthConfig{
		Path:          "/readyz-stale",
		ReadyStatus:   []int{200},
		LoadingStatus: []int{429, 503},
	}), "prune-stale")

	for _, a := range []*external.Adapter{aKeep, aLive, aStarting, aStale} {
		mustRegister(t, reg, a)
	}
	sup.RegisterDigestAdapter(wKeep.Engine.Digest, aKeep)
	sup.RegisterDigestAdapter(wLive.Engine.Digest, aLive)
	sup.RegisterDigestAdapter(wStarting.Engine.Digest, aStarting)
	sup.RegisterDigestAdapter(wStale.Engine.Digest, aStale)

	// Start a live ready instance.
	hLive, err := sup.Start(context.Background(), wLive)
	if err != nil {
		t.Fatalf("Start live: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, hLive) })

	// Start an in-flight starting instance.
	startCtx, cancelStart := context.WithCancel(context.Background())
	defer cancelStart()
	startDone := make(chan error, 1)
	go func() {
		h, serr := sup.Start(startCtx, wStarting)
		if h != nil {
			stopHandle(t, h)
		}
		startDone <- serr
	}()

	if !waitFor(5*time.Second, func() bool {
		sup.mu.Lock()
		defer sup.mu.Unlock()
		return sup.startingDigests[wStarting.Engine.Digest] > 0
	}) {
		t.Fatal("starting instance never registered in startingDigests")
	}

	keep := map[string]struct{}{wKeep.Engine.Digest: {}}
	sup.PruneDigestAdapters(keep)

	hasDigest := func(d string) bool {
		sup.registryMu.RLock()
		defer sup.registryMu.RUnlock()
		_, ok := sup.digestAdapters[d]
		return ok
	}

	if !hasDigest(wKeep.Engine.Digest) {
		t.Error("kept digest adapter was pruned")
	}
	if !hasDigest(wLive.Engine.Digest) {
		t.Error("live handle digest adapter was pruned")
	}
	if !hasDigest(wStarting.Engine.Digest) {
		t.Error("starting instance digest adapter was pruned")
	}
	if hasDigest(wStale.Engine.Digest) {
		t.Error("stale digest adapter was NOT pruned")
	}

	// Stop the live instance and cancel the starting instance; pruning again
	// should now remove both while keeping wKeep.
	if err := hLive.Stop(context.Background()); err != nil {
		t.Fatalf("Stop live: %v", err)
	}
	cancelStart()
	select {
	case serr := <-startDone:
		if !errors.Is(serr, context.Canceled) {
			t.Errorf("canceled starting instance err = %v, want context.Canceled", serr)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("canceled starting instance did not exit")
	}

	sup.PruneDigestAdapters(keep)
	if !hasDigest(wKeep.Engine.Digest) {
		t.Error("kept digest adapter was pruned on second pass")
	}
	if hasDigest(wLive.Engine.Digest) {
		t.Error("stopped handle digest adapter was NOT pruned")
	}
	if hasDigest(wStarting.Engine.Digest) {
		t.Error("aborted starting digest adapter was NOT pruned")
	}
}
