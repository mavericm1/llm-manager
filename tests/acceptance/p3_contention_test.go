package acceptance

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/engines/adapters/fake"
	"github.com/llm-manager/llm-manager/internal/engines/adapters/ikllama"
	"github.com/llm-manager/llm-manager/internal/engines/adapters/llama"
	"github.com/llm-manager/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/llm-manager/llm-manager/internal/engines/supervisor"
	"github.com/llm-manager/llm-manager/internal/hwdetect"
	"github.com/llm-manager/llm-manager/internal/router"
	"github.com/llm-manager/llm-manager/internal/store"
)

// Workstream 3G: the Phase-3 mixed-engine acceptance proofs
// (ARCHITECTURE.md §11 Phase 3: "mixed workloads can coexist, drain and
// recover"). P3-A drives the REAL llama.cpp and ik_llama.cpp engines behind
// one router simultaneously (skips cleanly when the gitignored build outputs
// are absent, e.g. inside the Nix check sandbox). P3-B proves the full
// safetensors snapshot lifecycle end to end — real CLI import, inventory
// verification, the verified mistralrs argv and router-served traffic —
// fully hermetically with the fake engine loader.

// ---------------------------------------------------------------------------
// P3-A: real dual-engine coexistence.
// ---------------------------------------------------------------------------

// p3SupervisorLoader wraps the production supervisor and records started
// handles for the reaping assertions.
type p3SupervisorLoader struct {
	inner *supervisor.Supervisor

	mu      sync.Mutex
	handles []adapters.ProcessHandle
}

// Start implements adapters.WorkloadLoader.
func (l *p3SupervisorLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	h, err := l.inner.Start(ctx, w)
	if h != nil {
		l.mu.Lock()
		l.handles = append(l.handles, h)
		l.mu.Unlock()
	}
	return h, err
}

func (l *p3SupervisorLoader) snapshot() []adapters.ProcessHandle {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]adapters.ProcessHandle, len(l.handles))
	copy(out, l.handles)
	return out
}

// p3ModelStatuses fetches GET /v1/models and returns id → status.
func p3ModelStatuses(t *testing.T, baseURL string) map[string]string {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/v1/models", nil)
	if err != nil {
		t.Fatalf("build /v1/models request: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d: %s", resp.StatusCode, tailString(string(body), 400))
	}
	var parsed struct {
		Data []struct {
			ID     string `json:"id"`
			Status string `json:"status"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		t.Fatalf("parse /v1/models: %v", err)
	}
	out := map[string]string{}
	for _, m := range parsed.Data {
		out[m.ID] = m.Status
	}
	return out
}

// findP3EngineBinary returns the executable at path when present.
func findP3EngineBinary(t *testing.T, relative, what string) string {
	t.Helper()
	p := filepath.Join(repoRoot, relative)
	st, err := os.Stat(p)
	if err != nil || st.IsDir() || st.Mode()&0o111 == 0 {
		t.Skipf("%s binary not found at %s (gitignored build output; skips inside the Nix check sandbox)", what, p)
	}
	return p
}

// TestP3RealMixedEngineCoexistence is the Phase-3 dual-engine proof: ONE
// router, ONE provisioned model file (stories260K-f32.gguf), TWO real engine
// processes — the real llama.cpp llama-server AND the real ik_llama.cpp
// llama-server — resident SIMULTANEOUSLY (MaxLoaded 2), serving concurrent
// non-streaming and SSE traffic on both engines at once. It asserts both
// models report "ready" on GET /v1/models at the same time, every request
// returns a real HTTP 200 (non-streaming choices / SSE data: [DONE]), the
// resource ledger invariant holds, and Router.Close reaps BOTH child PIDs
// completely (ESRCH), leaves zero leases in engineInventory.json and zero
// reserved bytes on every ledger device.
func TestP3RealMixedEngineCoexistence(t *testing.T) {
	llamaBin := findP3EngineBinary(t, filepath.Join("build", "out", "llama.cpp", "cpu-avx2", "b13449-r1", "llama-server"), "llama.cpp")
	ikBin := findP3EngineBinary(t, filepath.Join("build", "out", "ik_llama.cpp", "cpu-avx2", "main-d3d432da-r1", "llama-server"), "ik_llama.cpp")

	// Run against a byte-identical copy in a temp dir: the ik_llama.cpp
	// server's default LOG_TARGET lazily opens ./llama.log in the engine's
	// working directory (the model dir, per the adapter's BuildCmd WorkDir),
	// and running in place would pollute the git-tracked testdata/ tree with
	// a runtime side-file (the same guard the ikllama conformance test uses).
	srcPath := modelFixture(t)
	modelPath := filepath.Join(t.TempDir(), "stories260K-f32.gguf")
	src, err := os.Open(srcPath)
	if err != nil {
		t.Fatalf("open model fixture: %v", err)
	}
	dst, err := os.Create(modelPath)
	if err != nil {
		_ = src.Close()
		t.Fatalf("create model copy: %v", err)
	}
	if _, err := io.Copy(dst, src); err != nil {
		_ = src.Close()
		_ = dst.Close()
		t.Fatalf("copy model fixture: %v", err)
	}
	_ = src.Close()
	if err := dst.Close(); err != nil {
		t.Fatalf("close model copy: %v", err)
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		t.Fatalf("stat model copy: %v", err)
	}
	modelDigest := hexEncode(sha256File(t, modelPath))

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	// Production supervisor over BOTH real engines, with a persistent store
	// so process leases land in engineInventory.json (the lease assertions
	// below read the real document).
	paths := config.PathsFromRoot(t.TempDir())
	reg := adapters.NewRegistry()
	llamaAdapter := llama.NewAdapter(nil)
	ikAdapter := ikllama.NewAdapter(nil)
	if err := reg.Register(llamaAdapter); err != nil {
		t.Fatalf("register llama adapter: %v", err)
	}
	if err := reg.Register(ikAdapter); err != nil {
		t.Fatalf("register ik-llama adapter: %v", err)
	}
	mgr := store.NewManager(paths)
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:              paths,
		Store:              mgr,
		Registry:           reg,
		StartupTimeout:     180 * time.Second, // model load on slow machines
		HealthPollInterval: 250 * time.Millisecond,
		ShutdownGrace:      15 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}
	loader := &p3SupervisorLoader{inner: sup}

	// One provisioned model file, TWO engine identities: the residency key
	// covers the model set digest, the engine digest AND the executable path,
	// so the two workloads never share a process.
	p3Workload := func(id, publicID, exe, engName, variant, version, adapterName string, adapterVersion int, engineDigest string) adapters.Workload {
		w := adapters.Workload{
			ID: id,
			ModelSet: store.ModelSet{
				SetDigest: modelDigest,
				Format:    "gguf",
				Origin:    store.OriginHub,
				BaseDir:   filepath.Dir(modelPath),
				Metadata:  store.GGUFMetadata{Architecture: "llama"},
			},
			Members: []adapters.ResolvedMember{{
				Role:         adapters.RoleWeights,
				RelativePath: "stories260K-f32.gguf",
				AbsPath:      modelPath,
				Size:         st.Size(),
				SHA256:       modelDigest,
			}},
			Engine: adapters.EngineRef{
				Digest:                 engineDigest,
				ExecutablePath:         exe,
				Name:                   engName,
				Variant:                variant,
				Version:                version,
				Adapter:                adapterName,
				AdapterVersion:         adapterVersion,
				Backend:                "cpu",
				Linkage:                adapters.LinkageFullyStatic,
				Origin:                 adapters.OriginRegistry,
				SupportedArchitectures: nil, // unknown: never assume compatibility
			},
			Options:       adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
			PublicModelID: publicID,
		}
		if err := w.Validate(); err != nil {
			t.Fatalf("workload %s invalid: %v", id, err)
		}
		return w
	}
	wA := p3Workload("p3-real-llama", "p3-llama", llamaBin, "llama.cpp", "cpu-avx2", "b13449-r1",
		llama.AdapterName, llama.AdapterVersion, strings.Repeat("a", 64))
	wB := p3Workload("p3-real-ik", "p3-ik", ikBin, "ik_llama.cpp", "cpu-avx2", "main-d3d432da-r1",
		ikllama.AdapterName, ikllama.AdapterVersion, strings.Repeat("c", 64))
	if wA.ResidencyKey() == wB.ResidencyKey() {
		t.Fatal("the two engine workloads share a residency key: they must never share a process")
	}

	// Resource ledger: the real hardware probe when it yields devices, else a
	// synthetic host-RAM ledger (both engines are CPU-backend workloads and
	// book on host-ram either way).
	var ledger *router.ResourceLedger
	if snap, perr := hwdetect.NewProber().Detect(ctx); perr == nil {
		ledger = router.LedgerFromSnapshot(snap, router.DefaultHeadroomPercent)
	}
	if ledger == nil || len(ledger.Snapshot()) == 0 {
		l, lerr := router.NewResourceLedger([]router.DeviceCapacity{{
			ID:          router.HostRAMDeviceID,
			Kind:        router.DeviceKindRAM,
			Index:       0,
			Name:        "P3 acceptance host RAM",
			TotalBytes:  16 << 30,
			UsableBytes: 16 << 30,
		}})
		if lerr != nil {
			t.Fatalf("synthetic ledger: %v", lerr)
		}
		ledger = l
	}

	entryA := router.CatalogEntry{
		PublicID:     "p3-llama",
		Workload:     wA,
		Capabilities: llamaAdapter.Capabilities(wA.Engine),
		Provisioned:  true,
		Adapter:      llamaAdapter,
	}
	entryB := router.CatalogEntry{
		PublicID:     "p3-ik",
		Workload:     wB,
		Capabilities: ikAdapter.Capabilities(wB.Engine),
		Provisioned:  true,
		Adapter:      ikAdapter,
	}
	catalog, err := router.NewCatalog(entryA, entryB)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	rt, err := router.NewRouter(router.Config{
		Host:            "127.0.0.1",
		MaxLoaded:       2,
		Ledger:          ledger,
		LoadTimeout:     180 * time.Second,
		MinResidency:    time.Second,
		ShutdownTimeout: 30 * time.Second,
	}, catalog, loader)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	srv := httptest.NewServer(rt.Handler())
	t.Cleanup(srv.Close)
	t.Cleanup(func() {
		closeCtx, closeCancel := context.WithTimeout(context.Background(), 60*time.Second)
		defer closeCancel()
		_ = rt.Close(closeCtx) // idempotent; safety net on failure paths
	})

	client := &http.Client{Timeout: 300 * time.Second}

	// Concurrent non-streaming + SSE traffic against BOTH engines at once:
	// each engine cold-loads independently while the other already serves.
	type outcome struct {
		model  string
		kind   string
		status int
		body   string
	}
	results := make(chan outcome, 4)

	go func() {
		resp, err := client.Post(srv.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"p3-llama","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":false}`))
		if err != nil {
			results <- outcome{"p3-llama", "non-stream", -1, err.Error()}
			return
		}
		defer func() { _ = resp.Body.Close() }()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		results <- outcome{"p3-llama", "non-stream", resp.StatusCode, string(b)}
	}()
	go func() {
		req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"p3-llama","messages":[{"role":"user","content":"The quick"}],"max_tokens":16,"stream":true}`))
		if err != nil {
			results <- outcome{"p3-llama", "stream", -1, err.Error()}
			return
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			results <- outcome{"p3-llama", "stream", -1, err.Error()}
			return
		}
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			results <- outcome{"p3-llama", "stream", resp.StatusCode, string(b)}
			return
		}
		var sse strings.Builder
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			sse.WriteString(scanner.Text())
			sse.WriteString("\n")
		}
		results <- outcome{"p3-llama", "stream", http.StatusOK, sse.String()}
	}()
	go func() {
		resp, err := client.Post(srv.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"p3-ik","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":false}`))
		if err != nil {
			results <- outcome{"p3-ik", "non-stream", -1, err.Error()}
			return
		}
		defer func() { _ = resp.Body.Close() }()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		results <- outcome{"p3-ik", "non-stream", resp.StatusCode, string(b)}
	}()
	go func() {
		req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"p3-ik","messages":[{"role":"user","content":"The quick"}],"max_tokens":16,"stream":true}`))
		if err != nil {
			results <- outcome{"p3-ik", "stream", -1, err.Error()}
			return
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			results <- outcome{"p3-ik", "stream", -1, err.Error()}
			return
		}
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			results <- outcome{"p3-ik", "stream", resp.StatusCode, string(b)}
			return
		}
		var sse strings.Builder
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			sse.WriteString(scanner.Text())
			sse.WriteString("\n")
		}
		results <- outcome{"p3-ik", "stream", http.StatusOK, sse.String()}
	}()

	seen := map[string]bool{}
	for i := 0; i < 4; i++ {
		select {
		case o := <-results:
			key := o.model + "/" + o.kind
			if seen[key] {
				t.Fatalf("duplicate outcome for %s", key)
			}
			seen[key] = true
			if o.status != http.StatusOK {
				t.Fatalf("%s %s = %d, want 200: %s", o.model, o.kind, o.status, tailString(o.body, 600))
			}
			if o.kind == "non-stream" {
				var chat struct {
					Choices []struct {
						Message struct {
							Content string `json:"content"`
						} `json:"message"`
					} `json:"choices"`
				}
				if err := json.Unmarshal([]byte(o.body), &chat); err != nil {
					t.Fatalf("%s non-stream parse: %v\nbody: %s", o.model, err, tailString(o.body, 600))
				}
				if len(chat.Choices) == 0 || strings.TrimSpace(chat.Choices[0].Message.Content) == "" {
					t.Errorf("%s non-stream completion has no content: %s", o.model, tailString(o.body, 600))
				}
			} else {
				if !strings.Contains(o.body, "data: {") {
					t.Errorf("%s SSE stream contains no data chunks: %s", o.model, tailString(o.body, 600))
				}
				if !strings.Contains(o.body, "data: [DONE]") {
					t.Errorf("%s SSE stream does not end with data: [DONE]: %s", o.model, tailString(o.body, 600))
				}
			}
		case <-time.After(280 * time.Second):
			t.Fatal("a concurrent dual-engine request timed out")
		}
	}

	// BOTH engines are resident and report "ready" SIMULTANEOUSLY.
	statuses := p3ModelStatuses(t, srv.URL)
	if statuses["p3-llama"] != "ready" {
		t.Errorf("p3-llama status = %q, want ready (dual-engine coexistence)", statuses["p3-llama"])
	}
	if statuses["p3-ik"] != "ready" {
		t.Errorf("p3-ik status = %q, want ready (dual-engine coexistence)", statuses["p3-ik"])
	}
	if got := len(loader.snapshot()); got != 2 {
		t.Errorf("engine starts = %d, want 2 (one per engine)", got)
	}

	// The ledger invariant holds with both residents booked.
	if err := ledger.InvariantCheck(); err != nil {
		t.Errorf("ledger invariant with dual residents: %v", err)
	}

	// Close: BOTH child processes are reaped completely, engineInventory.json
	// carries zero leases and the ledger books zero reserved bytes.
	closeCtx, closeCancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer closeCancel()
	if err := rt.Close(closeCtx); err != nil {
		t.Fatalf("Router.Close: %v", err)
	}
	for _, h := range loader.snapshot() {
		pid := h.PID()
		deadline := time.After(15 * time.Second)
		for {
			if err := syscall.Kill(pid, 0); err != nil {
				if errors.Is(err, syscall.ESRCH) {
					break
				}
				t.Fatalf("signal pid %d: %v", pid, err)
			}
			select {
			case <-deadline:
				t.Fatalf("child pid %d was not reaped after Close", pid)
			case <-time.After(50 * time.Millisecond):
			}
		}
	}
	leases, err := sup.ListLeases(closeCtx)
	if err != nil {
		t.Fatalf("ListLeases: %v", err)
	}
	if len(leases) != 0 {
		t.Errorf("supervisor leases after Close = %d, want 0: %+v", len(leases), leases)
	}
	doc, err := mgr.EngineInventory().Read(closeCtx)
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	if len(doc.Leases) != 0 {
		t.Errorf("engineInventory.json leases after Close = %d, want 0: %+v", len(doc.Leases), doc.Leases)
	}
	for _, d := range ledger.Snapshot() {
		if d.ReservedBytes != 0 {
			t.Errorf("device %s ReservedBytes = %d after Close, want 0", d.ID, d.ReservedBytes)
		}
	}
	if err := ledger.InvariantCheck(); err != nil {
		t.Errorf("ledger invariant after Close: %v", err)
	}
}

// ---------------------------------------------------------------------------
// P3-B: safetensors snapshot end-to-end (hermetic in the Nix sandbox too).
// ---------------------------------------------------------------------------

// buildP3SafetensorsFile builds one valid synthetic safetensors file: an
// 8-byte LE header length, a JSON header with a single F32 tensor and the
// raw payload bytes (same shape the modelstore/CLI import tests use).
func buildP3SafetensorsFile(t *testing.T, tensorBytes int64) []byte {
	t.Helper()
	header := map[string]any{
		"model.layers.0.weight": map[string]any{
			"dtype":        "F32",
			"shape":        []int{int(tensorBytes / 4)},
			"data_offsets": []int{0, int(tensorBytes)},
		},
	}
	headerJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	var buf bytes.Buffer
	lenBuf := make([]byte, 8)
	binary.LittleEndian.PutUint64(lenBuf, uint64(len(headerJSON)))
	buf.Write(lenBuf)
	buf.Write(headerJSON)
	buf.Write(make([]byte, tensorBytes))
	return buf.Bytes()
}

const p3ConfigDoc = `{
  "model_type": "llama",
  "max_position_embeddings": 4096,
  "num_hidden_layers": 2,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "hidden_size": 64,
  "torch_dtype": "bfloat16"
}`

const p3IndexDoc = `{
  "metadata": {"total_size": 1024},
  "weight_map": {
    "model.layers.0.weight": "model-00001-of-00002.safetensors",
    "model.layers.1.weight": "model-00002-of-00002.safetensors"
  }
}`

// writeP3SnapshotDir writes a complete 2-shard safetensors snapshot directory
// into a temp dir and returns its path.
func writeP3SnapshotDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string][]byte{
		"config.json":                      []byte(p3ConfigDoc),
		"tokenizer.json":                   []byte(`{"version":"1.0"}`),
		"model.safetensors.index.json":     []byte(p3IndexDoc),
		"model-00001-of-00002.safetensors": buildP3SafetensorsFile(t, 512),
		"model-00002-of-00002.safetensors": buildP3SafetensorsFile(t, 512),
	}
	for rel, content := range files {
		if err := os.WriteFile(filepath.Join(dir, rel), content, 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}
	return dir
}

// p3StoreRoleToAdapterRole maps the frozen store member roles of an imported
// safetensors snapshot set onto the runtime-contract member roles.
func p3StoreRoleToAdapterRole(t *testing.T, role string) string {
	t.Helper()
	switch role {
	case "config":
		return adapters.RoleConfig
	case "tokenizer":
		return adapters.RoleTokenizer
	case "weights-shard":
		return adapters.RoleWeightsShard
	case "model":
		return adapters.RoleWeights
	default:
		t.Fatalf("unknown store member role %q", role)
		return ""
	}
}

// TestP3SafetensorsSnapshotEndToEnd proves the full safetensors snapshot
// lifecycle end to end (workstreams 3A/3B feeding Phase 3): a 2-shard
// synthetic snapshot directory imports through the REAL llmmgr CLI
// (--copy), the modelInventory.json record carries Format "safetensors" and
// the parsed config metadata, the verified mistralrs adapter translates the
// imported set into `serve -m <snapshot-dir> --format plain` with
// HF_HUB_OFFLINE=1, and the set routes through the production router
// (non-streaming + SSE) over a resource ledger with a clean invariant.
// Fully hermetic: no engine binary, no network — the fake loader serves the
// routed traffic, so the test runs inside the Nix check sandbox too.
func TestP3SafetensorsSnapshotEndToEnd(t *testing.T) {
	srcDir := writeP3SnapshotDir(t)

	// 1. Real CLI import (managed copy) into an isolated state root.
	sc := newScenarioEnv(t)
	res := sc.env.runCLI(t, 60*time.Second, "import", "--copy", "--name", "p3-stories", srcDir)
	if res.code != 0 {
		t.Fatalf("llmmgr import = %d, want 0\nstderr: %s", res.code, res.stderr)
	}
	if !strings.Contains(res.stdout, "imported snapshot") {
		t.Errorf("import output = %q, want it to report a snapshot import", res.stdout)
	}
	if !strings.Contains(res.stdout, "copy mode") {
		t.Errorf("import output = %q, want copy mode", res.stdout)
	}

	// 2. modelInventory.json: exactly one set, Format "safetensors", the
	//    parsed config.json metadata and all five members.
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	mgr := store.NewManager(sc.env.paths)
	doc, err := mgr.ModelInventory().Read(ctx)
	if err != nil {
		t.Fatalf("read modelInventory: %v", err)
	}
	if len(doc.Sets) != 1 {
		t.Fatalf("imported sets = %d, want 1", len(doc.Sets))
	}
	var set store.ModelSet
	for _, s := range doc.Sets {
		set = s
	}
	if set.Format != "safetensors" {
		t.Errorf("set format = %q, want safetensors", set.Format)
	}
	if set.Origin != store.OriginImportCopy {
		t.Errorf("set origin = %q, want %q", set.Origin, store.OriginImportCopy)
	}
	if set.Metadata.Architecture != "llama" {
		t.Errorf("metadata architecture = %q, want llama", set.Metadata.Architecture)
	}
	if set.Metadata.ContextLength != 4096 {
		t.Errorf("metadata context length = %d, want 4096", set.Metadata.ContextLength)
	}
	if set.Metadata.LayerCount != 2 {
		t.Errorf("metadata layer count = %d, want 2", set.Metadata.LayerCount)
	}
	if set.Metadata.KVHeads != 1 {
		t.Errorf("metadata KV heads = %d, want 1", set.Metadata.KVHeads)
	}
	if set.Metadata.HeadDim != 32 {
		t.Errorf("metadata head dim = %d, want 32 (hidden_size 64 / 2 attention heads)", set.Metadata.HeadDim)
	}
	if set.Metadata.QuantType != "bfloat16" {
		t.Errorf("metadata quant type = %q, want bfloat16 (torch_dtype)", set.Metadata.QuantType)
	}
	if len(set.Members) != 5 {
		t.Errorf("set members = %d, want 5 (config, tokenizer, index, 2 shards)", len(set.Members))
	}

	// 3. Build the runtime workload from the imported set.
	baseDir := filepath.Join(sc.env.paths.DataHome(), set.BaseDir)
	members := make([]adapters.ResolvedMember, 0, len(set.Members))
	for _, m := range set.Members {
		members = append(members, adapters.ResolvedMember{
			Role:         p3StoreRoleToAdapterRole(t, m.Role),
			RelativePath: m.RelativePath,
			AbsPath:      filepath.Join(baseDir, m.RelativePath),
			Size:         m.Size,
			SHA256:       m.SHA256,
		})
	}
	w := adapters.Workload{
		ID: "p3-safetensors-workload",
		ModelSet: store.ModelSet{
			SetDigest: set.SetDigest,
			Format:    set.Format,
			Origin:    set.Origin,
			BaseDir:   set.BaseDir,
			Metadata:  set.Metadata,
		},
		Members: members,
		Engine: adapters.EngineRef{
			Digest:                 strings.Repeat("e", 64),
			ExecutablePath:         "/usr/bin/mistralrs", // placeholder: the fake loader never spawns it
			Name:                   "mistral.rs",
			Variant:                "cpu",
			Version:                "v0.9.5",
			Adapter:                mistralrs.AdapterName,
			AdapterVersion:         mistralrs.AdapterVersion,
			Backend:                "cpu",
			Linkage:                adapters.LinkageFullyStatic,
			Origin:                 adapters.OriginRegistry,
			SupportedArchitectures: nil,
		},
		Options:       adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
		PublicModelID: "p3-stories",
	}
	if err := w.Validate(); err != nil {
		t.Fatalf("workload invalid: %v", err)
	}

	// 4. The verified mistralrs argv: serve -m <snapshot-dir> --format plain
	//    with HF_HUB_OFFLINE=1 in the sanitized environment.
	mrsAdapter := mistralrs.NewAdapter(nil)
	spec, err := mrsAdapter.BuildCmd(w, "127.0.0.1", 23456)
	if err != nil {
		t.Fatalf("mistralrs BuildCmd: %v", err)
	}
	if len(spec.Args) == 0 || spec.Args[0] != "serve" {
		t.Errorf("BuildCmd args = %v, want them to start with serve", spec.Args)
	}
	mIdx := -1
	for i, a := range spec.Args {
		if a == "-m" {
			mIdx = i
			break
		}
	}
	if mIdx < 0 || mIdx+1 >= len(spec.Args) || spec.Args[mIdx+1] != baseDir {
		t.Errorf("BuildCmd args = %v, want -m %s", spec.Args, baseDir)
	}
	foundFormat := false
	for i := 0; i+1 < len(spec.Args); i++ {
		if spec.Args[i] == "--format" && spec.Args[i+1] == "plain" {
			foundFormat = true
		}
	}
	if !foundFormat {
		t.Errorf("BuildCmd args = %v, want --format plain", spec.Args)
	}
	foundOffline := false
	for _, e := range spec.Env {
		if e == "HF_HUB_OFFLINE=1" {
			foundOffline = true
		}
	}
	if !foundOffline {
		t.Errorf("BuildCmd env = %v, want HF_HUB_OFFLINE=1", spec.Env)
	}

	// 5. Route non-streaming + SSE traffic through the production router with
	//    a resource ledger (the fake loader serves; no mistralrs binary
	//    exists — 3B was an audit-only workstream).
	inner, err := fake.NewLoader(fake.LoaderConfig{
		StartDelay: 10 * time.Millisecond,
		Server: fake.ServerConfig{
			ChatReply:    "safetensors snapshot deterministic fake reply alpha beta",
			StreamChunks: 3,
			ChunkDelay:   10 * time.Millisecond,
		},
	})
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = inner.Close() })

	ledger, err := router.NewResourceLedger([]router.DeviceCapacity{{
		ID:          router.HostRAMDeviceID,
		Kind:        router.DeviceKindRAM,
		Index:       0,
		Name:        "P3-B acceptance host RAM",
		TotalBytes:  16 << 30,
		UsableBytes: 16 << 30,
	}})
	if err != nil {
		t.Fatalf("NewResourceLedger: %v", err)
	}

	entry := router.CatalogEntry{
		PublicID:     "p3-stories",
		Workload:     w,
		Capabilities: mrsAdapter.Capabilities(w.Engine),
		Provisioned:  true,
		Adapter:      mrsAdapter, // TranslateModelID maps the public ID onto "default"
	}
	catalog, err := router.NewCatalog(entry)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	rt, err := router.NewRouter(router.Config{
		Host:        "127.0.0.1",
		MaxLoaded:   1,
		Ledger:      ledger,
		LoadTimeout: 30 * time.Second,
	}, catalog, inner)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	srv := httptest.NewServer(rt.Handler())
	t.Cleanup(srv.Close)
	t.Cleanup(func() {
		closeCtx, closeCancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer closeCancel()
		_ = rt.Close(closeCtx) // idempotent; safety net on failure paths
	})

	// Non-streaming completion.
	resp, err := srv.Client().Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"p3-stories","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"stream":false}`))
	if err != nil {
		t.Fatalf("POST non-stream: %v", err)
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("non-stream completion = %d, want 200: %s", resp.StatusCode, tailString(string(body), 600))
	}
	var chat struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &chat); err != nil {
		t.Fatalf("parse completion: %v\nbody: %s", err, tailString(string(body), 600))
	}
	if len(chat.Choices) == 0 || strings.TrimSpace(chat.Choices[0].Message.Content) == "" {
		t.Errorf("completion has no content: %s", tailString(string(body), 600))
	}

	// SSE stream to its [DONE] terminator.
	streamResp, err := srv.Client().Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"p3-stories","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"stream":true}`))
	if err != nil {
		t.Fatalf("POST stream: %v", err)
	}
	defer func() { _ = streamResp.Body.Close() }()
	if streamResp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(streamResp.Body, 1<<20))
		t.Fatalf("stream = %d, want 200: %s", streamResp.StatusCode, tailString(string(b), 600))
	}
	var sse strings.Builder
	scanner := bufio.NewScanner(streamResp.Body)
	for scanner.Scan() {
		sse.WriteString(scanner.Text())
		sse.WriteString("\n")
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("SSE stream: %v", err)
	}
	if !strings.Contains(sse.String(), "data: [DONE]") {
		t.Errorf("SSE stream does not end with data: [DONE]: %s", tailString(sse.String(), 600))
	}

	// Clean ledger accounting: invariant holds while resident, everything is
	// released after Close.
	if err := ledger.InvariantCheck(); err != nil {
		t.Errorf("ledger invariant while resident: %v", err)
	}
	closeCtx, closeCancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer closeCancel()
	if err := rt.Close(closeCtx); err != nil {
		t.Fatalf("Router.Close: %v", err)
	}
	for _, d := range ledger.Snapshot() {
		if d.ReservedBytes != 0 {
			t.Errorf("device %s ReservedBytes = %d after Close, want 0", d.ID, d.ReservedBytes)
		}
	}
	if err := ledger.InvariantCheck(); err != nil {
		t.Errorf("ledger invariant after Close: %v", err)
	}

	// The fake engine actually received the translated "default" model ID
	// (mistralrs names its resident model "default").
	handles := inner.Handles()
	if len(handles) != 1 {
		t.Fatalf("fake engine handles = %d, want 1", len(handles))
	}
	if got := handles[0].Server().LastModel(); got != "default" {
		t.Errorf("engine-side model ID = %q, want default (mistralrs translation)", got)
	}
}
