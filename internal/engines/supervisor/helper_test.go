package supervisor

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file provides the hermetic test seams for the supervisor suite:
//
//   - TestSupervisorHelperProcess: a pure-Go helper process (the test binary
//     re-executed via os.Args[0] with LLMMGR_SUPERVISOR_HELPER=1) covering
//     every child behavior the supervisor must survive: ready-after-ticks
//     HTTP engines, fast OOM crashes, one-shot address-in-use bind races,
//     SIGTERM-ignoring survivors, chatty 512 KiB producers and the
//     forced-manager-death (Pdeathsig) harness. Because it is the test
//     binary itself, the whole suite runs hermetically inside the Nix check
//     sandbox — no external helper executable is needed.
//   - helperAdapter: an adapters.Adapter that spawns the helper process and
//     delegates HealthCheck/ParseError to the real llama-server adapter
//     (identical frozen probe/classification semantics).

// helperEnv activates helper-process mode in the re-executed test binary.
const helperEnv = "LLMMGR_SUPERVISOR_HELPER"

// helperAdapterName is the adapter identifier the helper adapter registers
// under.
const helperAdapterName = "supervisor-test-helper"

// helperExePath is the absolute path of the test binary itself: helper
// processes are re-executions of os.Args[0].
var helperExePath string

func init() {
	if abs, err := filepath.Abs(os.Args[0]); err == nil {
		helperExePath = abs
	} else {
		helperExePath = os.Args[0]
	}
}

// TestSupervisorHelperProcess is the helper-process entrypoint. It is a
// normal test in the regular suite (it skips without the env marker) and a
// pure-Go child process when re-executed with LLMMGR_SUPERVISOR_HELPER=1.
func TestSupervisorHelperProcess(t *testing.T) {
	if os.Getenv(helperEnv) != "1" {
		t.Skip("helper process mode (re-executed with " + helperEnv + "=1)")
	}
	args := flag.Args()
	if len(args) == 0 {
		t.Fatalf("helper process requires a mode argument")
	}
	mode, args := args[0], args[1:]
	switch mode {
	case "ready-after-ticks":
		helperReadyAfterTicks(t, args)
	case "crash-oom":
		helperCrashOOM()
	case "crash-addr-in-use-once":
		helperCrashAddrInUseOnce(t, args)
	case "ignore-sigterm":
		helperIgnoreSIGTERM(t, args)
	case "chatty":
		helperChatty(t, args)
	case "parent-pdeathsig-harness":
		helperParentPdeathsig(t, args)
	default:
		t.Fatalf("unknown helper mode %q", mode)
	}
}

// helperFlag returns the value of --name in args, or def when absent.
func helperFlag(args []string, name, def string) string {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "--"+name {
			return args[i+1]
		}
	}
	return def
}

// helperIntFlag returns the integer value of --name in args, or def.
func helperIntFlag(args []string, name string, def int) int {
	v := helperFlag(args, name, "")
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return def
	}
	return n
}

// helperServeReady starts the helper HTTP engine on 127.0.0.1:port:
// /health answers 503 {"status":"loading model"} until ready closes, then
// 200 {"status":"ok"} — the exact shapes the frozen llama adapter's
// HealthCheck distinguishes.
func helperServeReady(t *testing.T, port int, ready <-chan struct{}) {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		select {
		case <-ready:
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		default:
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"status":"loading model"}`))
		}
	})
	ln, err := net.Listen("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	if err != nil {
		fmt.Fprintf(os.Stderr, "helper: listen on port %d: %v\n", port, err)
		os.Exit(1)
	}
	srv := &http.Server{Handler: mux}
	go func() { _ = srv.Serve(ln) }()
}

// helperWaitForSignal blocks until SIGTERM and then exits 0 (the graceful
// shutdown contract Test 1 verifies).
func helperWaitForSignal() {
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGTERM)
	<-sigCh
	os.Exit(0)
}

// helperReadyAfterTicks serves /health (503 while loading) and becomes ready
// after --ticks × 100ms, then waits for SIGTERM → exit 0.
func helperReadyAfterTicks(t *testing.T, args []string) {
	port := helperIntFlag(args, "port", 0)
	ticks := helperIntFlag(args, "ticks", 3)
	if port <= 0 {
		t.Fatalf("ready-after-ticks requires --port")
	}
	ready := make(chan struct{})
	go func() {
		time.Sleep(time.Duration(ticks) * 100 * time.Millisecond)
		close(ready)
	}()
	helperServeReady(t, port, ready)
	helperWaitForSignal()
}

// helperCrashOOM simulates a fast VRAM exhaustion crash: ~15ms after spawn
// it prints the real b13449 OOM line and exits non-zero.
func helperCrashOOM() {
	time.Sleep(15 * time.Millisecond)
	fmt.Fprintln(os.Stderr, "CUDA error: out of memory")
	os.Exit(1)
}

// helperCrashAddrInUseOnce fails the first invocation with the real b13449
// bind-failure line (exit 1) and proceeds as a ready engine on later
// invocations, using --marker as the cross-process state.
func helperCrashAddrInUseOnce(t *testing.T, args []string) {
	marker := helperFlag(args, "marker", "")
	port := helperIntFlag(args, "port", 0)
	ticks := helperIntFlag(args, "ticks", 1)
	if marker == "" || port <= 0 {
		t.Fatalf("crash-addr-in-use-once requires --marker and --port")
	}
	if _, err := os.Stat(marker); err == nil {
		// Later invocation: the bind race is over; serve normally.
		helperReadyAfterTicks(t, []string{"--port", strconv.Itoa(port), "--ticks", strconv.Itoa(ticks)})
		return
	}
	if err := os.WriteFile(marker, []byte("1"), 0o600); err != nil {
		fmt.Fprintf(os.Stderr, "helper: write marker: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "couldn't bind HTTP server socket, hostname: 127.0.0.1, port: %d: address already in use\n", port)
	os.Exit(1)
}

// helperIgnoreSIGTERM serves a ready engine that ignores SIGTERM: only
// SIGKILL (via the process group) ends it.
func helperIgnoreSIGTERM(t *testing.T, args []string) {
	port := helperIntFlag(args, "port", 0)
	if port <= 0 {
		t.Fatalf("ignore-sigterm requires --port")
	}
	signal.Ignore(syscall.SIGTERM)
	ready := make(chan struct{})
	close(ready)
	helperServeReady(t, port, ready)
	select {} // only SIGKILL ends this process
}

// helperChatty writes --kib KiB to stdout AND --kib KiB to stderr (512 KiB
// total by default: 256+256), proving the pipe drains never deadlock, then
// serves ready and waits for SIGTERM → exit 0.
func helperChatty(t *testing.T, args []string) {
	port := helperIntFlag(args, "port", 0)
	kib := helperIntFlag(args, "kib", 256)
	if port <= 0 {
		t.Fatalf("chatty requires --port")
	}
	chunk := bytes.Repeat([]byte("x"), 4096)
	target := kib * 1024
	for written := 0; written < target; {
		n, err := os.Stdout.Write(chunk)
		if err != nil {
			fmt.Fprintf(os.Stderr, "helper: stdout write: %v\n", err)
			os.Exit(1)
		}
		written += n
		if _, err := os.Stderr.Write(chunk); err != nil {
			fmt.Fprintf(os.Stderr, "helper: stderr write: %v\n", err)
			os.Exit(1)
		}
	}
	_, _ = fmt.Fprintln(os.Stdout, "chatty: stdout stream complete")
	_, _ = fmt.Fprintln(os.Stderr, "chatty: stderr stream complete")
	ready := make(chan struct{})
	close(ready)
	helperServeReady(t, port, ready)
	helperWaitForSignal()
}

// helperParentPdeathsig runs inside the re-executed test binary as the
// "manager" of Test 6: it starts a long-lived child through a real
// Supervisor, prints the child PID, and then blocks forever until the test
// force-kills it. The kernel must then deliver the owner thread's Pdeathsig
// SIGKILL to the child (zero orphans).
func helperParentPdeathsig(t *testing.T, args []string) {
	workdir := helperFlag(args, "workdir", "")
	if workdir == "" {
		t.Fatalf("parent-pdeathsig-harness requires --workdir")
	}
	paths := config.PathsFromRoot(workdir)
	reg := adapters.NewRegistry()
	adapter := newHelperAdapter(func(_ adapters.Workload, _ string, port int) []string {
		return []string{"ready-after-ticks", "--port", strconv.Itoa(port), "--ticks", "2"}
	})
	if err := reg.Register(adapter); err != nil {
		t.Fatalf("harness: register adapter: %v", err)
	}
	sup, err := NewSupervisor(Config{
		Paths:          paths,
		Registry:       reg,
		StartupTimeout: 30 * time.Second,
		ShutdownGrace:  2 * time.Second,
	})
	if err != nil {
		t.Fatalf("harness: supervisor: %v", err)
	}
	h, err := sup.Start(context.Background(), helperWorkload("pdeathsig-child"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "harness: start child: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("CHILD_PID %d\n", h.PID())
	select {} // block until the manager is force-killed
}

// ---------------------------------------------------------------------------
// Test adapter: spawns the helper process; probes health and classifies
// stderr through the real llama-server adapter (frozen semantics).
// ---------------------------------------------------------------------------

var _ adapters.Adapter = (*helperAdapter)(nil)

type helperAdapter struct {
	argsFor func(w adapters.Workload, host string, port int) []string
	health  adapters.Adapter // delegates to the real llama adapter
}

// newHelperAdapter returns a helper adapter whose argv is built by argsFor.
func newHelperAdapter(argsFor func(w adapters.Workload, host string, port int) []string) *helperAdapter {
	return &helperAdapter{argsFor: argsFor, health: llama.NewAdapter(nil)}
}

// helperAdapterFor returns a helper adapter spawning the given helper mode
// with the given extra arguments (--port is always injected).
func helperAdapterFor(mode string, extra ...string) *helperAdapter {
	return newHelperAdapter(func(_ adapters.Workload, _ string, port int) []string {
		args := []string{mode, "--port", strconv.Itoa(port)}
		return append(args, extra...)
	})
}

func (a *helperAdapter) Name() string { return helperAdapterName }

func (a *helperAdapter) Version() int { return 1 }

func (a *helperAdapter) Capabilities(adapters.EngineRef) adapters.Capabilities {
	return adapters.Capabilities{
		Formats:                []string{"gguf"},
		Architectures:          nil, // unknown: never assume compatibility
		Endpoints:              []adapters.Endpoint{adapters.EndpointHealth},
		SupportsVision:         true,
		SupportsEmbeddings:     true,
		SupportsFlashAttention: true,
		SupportsKVCacheQuant:   true,
		SupportsStreaming:      true,
		SupportsGPULayers:      true,
	}
}

func (a *helperAdapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	if err := w.Validate(); err != nil {
		return adapters.CmdSpec{}, fmt.Errorf("helper adapter: invalid workload: %w", err)
	}
	if port < 1 || port > 65535 {
		return adapters.CmdSpec{}, fmt.Errorf("helper adapter: port %d out of range", port)
	}
	if helperExePath == "" {
		return adapters.CmdSpec{}, fmt.Errorf("helper adapter: cannot resolve the test binary path")
	}
	return adapters.CmdSpec{
		Executable: helperExePath,
		Args: append([]string{
			"-test.run=TestSupervisorHelperProcess",
			"--",
		}, a.argsFor(w, host, port)...),
		Env: []string{helperEnv + "=1"},
	}, nil
}

func (a *helperAdapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	return a.health.HealthCheck(ctx, endpoint)
}

func (a *helperAdapter) ParseError(stderrTail string) adapters.ClassifiedError {
	return a.health.ParseError(stderrTail)
}

func (a *helperAdapter) TranslateModelID(publicID string, _ adapters.Workload) string {
	return publicID
}

// helperWorkload builds a valid workload for the helper adapter: the model
// file never exists (the helper child never reads it), but every frozen
// validation rule is satisfied.
func helperWorkload(id string) adapters.Workload {
	return adapters.Workload{
		ID: id,
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/llmmgr-test/models",
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "test.gguf",
			AbsPath:      "/llmmgr-test/models/test.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("a", 64),
		}},
		Engine: adapters.EngineRef{
			Digest:                 strings.Repeat("b", 64),
			ExecutablePath:         helperExePath,
			Name:                   "llm-test-engine",
			Variant:                "helper",
			Version:                "test-r1",
			Adapter:                helperAdapterName,
			AdapterVersion:         1,
			Backend:                "cpu",
			Linkage:                adapters.LinkageFullyStatic,
			Origin:                 adapters.OriginRegistry,
			SupportedArchitectures: nil, // unknown: never assume compatibility
		},
		Options: adapters.RuntimeOptions{ContextSize: 128},
	}
}

// ---------------------------------------------------------------------------
// Shared test scaffolding
// ---------------------------------------------------------------------------

// newTestSupervisor builds a supervisor over an isolated XDG root with a
// real store manager and registry; mutate may adjust the Config before
// construction.
func newTestSupervisor(t *testing.T, mutate func(*Config)) (*Supervisor, *adapters.Registry, config.Paths) {
	t.Helper()
	paths := config.PathsFromRoot(t.TempDir())
	cfg := Config{
		Paths:              paths,
		Store:              store.NewManager(paths),
		Registry:           adapters.NewRegistry(),
		StartupTimeout:     30 * time.Second,
		HealthPollInterval: 20 * time.Millisecond,
		ShutdownGrace:      2 * time.Second,
	}
	if mutate != nil {
		mutate(&cfg)
	}
	sup, err := NewSupervisor(cfg)
	if err != nil {
		t.Fatalf("new supervisor: %v", err)
	}
	return sup, cfg.Registry, paths
}

// stateRecorder captures StateEvents race-safely.
type stateRecorder struct {
	mu     sync.Mutex
	events []adapters.StateEvent
}

func (r *stateRecorder) record(e adapters.StateEvent) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.events = append(r.events, e)
}

func (r *stateRecorder) states() []adapters.InstanceState {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]adapters.InstanceState, 0, len(r.events))
	for _, e := range r.events {
		out = append(out, e.State)
	}
	return out
}

// mustRegister registers an adapter or fails the test.
func mustRegister(t *testing.T, reg *adapters.Registry, a adapters.Adapter) {
	t.Helper()
	if err := reg.Register(a); err != nil {
		t.Fatalf("register adapter: %v", err)
	}
}

// readLeases reads the engineInventory leases directly from the store file.
func readLeases(t *testing.T, paths config.Paths) []store.ProcessLease {
	t.Helper()
	doc, err := store.NewManager(paths).EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	return doc.Leases
}

// findLease returns the lease with the given ID, or nil.
func findLease(leases []store.ProcessLease, leaseID string) *store.ProcessLease {
	for i := range leases {
		if leases[i].LeaseID == leaseID {
			return &leases[i]
		}
	}
	return nil
}

// processGone reports whether pid is gone: no /proc entry (or ESRCH on
// Darwin), or a zombie (already dead, awaiting reaping by its new parent).
// The zombie case still proves the kernel/watchdog delivered the signal —
// that is what Test 6 verifies.
func processGone(pid int) bool {
	if runtime.GOOS == "darwin" {
		if err := syscall.Kill(pid, 0); errors.Is(err, syscall.ESRCH) {
			return true
		}
		out, err := exec.Command("/bin/ps", "-o", "state=", "-p", strconv.Itoa(pid)).Output()
		if err != nil {
			return true
		}
		st := strings.TrimSpace(string(out))
		return st == "" || strings.HasPrefix(st, "Z")
	}
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return true
	}
	idx := strings.LastIndexByte(string(data), ')')
	if idx < 0 {
		return true
	}
	fields := strings.Fields(string(data[idx+2:]))
	if len(fields) == 0 {
		return true
	}
	return fields[0] == "Z"
}

// waitFor polls cond until it is true or the deadline passes.
func waitFor(timeout time.Duration, cond func() bool) bool {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return true
		}
		time.Sleep(10 * time.Millisecond)
	}
	return cond()
}

// stopHandle gracefully stops h and fails the test on error; it is the
// standard t.Cleanup teardown for started handles.
func stopHandle(t *testing.T, h adapters.ProcessHandle) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err := h.Stop(ctx); err != nil {
		t.Errorf("stop instance %s: %v", h.ID(), err)
	}
}
