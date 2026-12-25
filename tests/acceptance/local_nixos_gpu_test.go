package acceptance

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// The two tests of this file are the workstream "Local NixOS RTX 3090 CUDA
// Staging & Full Turnkey Local System Proof" acceptance suite, driving the
// REAL compiled llmmgr binary with ZERO --pubkey/--registry-url/
// --engine-bin flags, ZERO Docker and ZERO network I/O (no trusted keys:
// local-first resolution never touches the registry):
//
//   - TestLocalNixOSCUDAStagingAndExplain ingests the three local-build
//     engines, imports the test GGUF and proves the resolver detects the
//     RTX 3090 and auto-selects the NixOS-local CUDA engine. It needs NO
//     free VRAM: engine startup is best-effort and VRAM contention never
//     fails it.
//   - TestLocalNixOSRTX3090Turnkey is the full turnkey proof: run +
//     streaming completions + CUDA layer-offload log evidence, the
//     benchmark record and the dual-engine serve. It requires a quiet GPU
//     and skips cleanly below 1024 MiB free VRAM (the router books the
//     workload estimate against 95% of FREE VRAM and the engine needs a
//     CUDA context).

// TestLocalNixOSCUDAStagingAndExplain proves the local-build ingestion and
// the deterministic engine selection on the NixOS-local CUDA package —
// steps 1-2 of the turnkey proof plus the resolver decision, without any
// VRAM requirement (the engine may or may not start depending on the live
// VRAM state; that is environment, not a resolution failure).
func TestLocalNixOSCUDAStagingAndExplain(t *testing.T) {
	cpuDir, ikDir, cudaDir := requireNixOSCUDAInputs(t)

	e := newCLIEnv(t, t.TempDir())
	// No config.toml: the frozen default configuration applies (no trusted
	// keys, no registry bootstrap reachable). Local-first resolution keeps
	// the whole proof offline.

	ingestLocalEngines(t, e, cpuDir, ikDir, cudaDir)
	importTinyModel(t, e)

	run := e.startCLI("run", "tiny", "--engine", "auto", "--explain", "--ctx", "256")
	// The explain report is printed BEFORE the engine starts; waiting for
	// its final section guarantees the whole report is in stdout. A
	// resolution failure exits the process immediately — the wait fails
	// fast with the captured stdout+stderr instead of burning the timeout.
	waitForNeedleOrExit(t, run, "rejected candidates:", 5*time.Minute)
	assertExplainSelectsRTX3090(t, run.stdout.String())

	// Best-effort clean stop: under live VRAM contention the engine may
	// fail to start (the supervisor classifies it insufficient-memory and
	// llmmgr exits non-zero BEFORE any endpoint line). This test proves
	// resolution + explain, never engine startup.
	started := strings.Contains(run.stdout.String(), "endpoint:")
	_ = run.cmd.Process.Signal(syscall.SIGTERM) // no-op once the process exited
	select {
	case code := <-run.done:
		switch {
		case started && code != 0:
			t.Fatalf("run after SIGTERM = %d, want 0\nstderr: %s", code, run.stderr.String())
		case !started && code != 0:
			t.Logf("engine startup failed under the current VRAM state (exit %d); "+
				"resolution + explain are still proven", code)
		}
	case <-time.After(2 * time.Minute):
		t.Fatal("run did not exit within 2m after SIGTERM")
	}
	if started {
		assertNoLeases(t, e)
	}
}

// TestLocalNixOSRTX3090Turnkey is the full turnkey local-system proof:
//
//  1. ingest THREE local-build engines through `llmmgr engine build
//     --staged-dir` (llama.cpp cpu-avx2, ik_llama.cpp cpu-avx2 and the
//     NixOS-local CUDA re-staging of llama.cpp cuda12),
//  2. import the test GGUF with `llmmgr import --copy --alias tiny`,
//  3. `llmmgr run tiny --engine auto --explain --ctx 256`: non-streaming
//     AND SSE streaming completions answer 200; SIGTERM stops cleanly;
//     `llmmgr logs` proves the CUDA0 device assignment at llama.cpp's
//     default verbosity (3); `llmmgr ps --json` is empty afterwards,
//  4. `llmmgr bench tiny --runs 2 --prompt-tokens 32 --gen-tokens 16 --json`
//     records positive cold-load / TTFT / prefill / generation / peak-RSS
//     metrics, visible in `llmmgr bench list --json`,
//  5. two catalog entries (tiny-cuda on llama.cpp CUDA, tiny-ik on
//     ik_llama.cpp CPU) serve through ONE `llmmgr serve --max-loaded 2`
//     router: concurrent completions on BOTH models answer 200, GET
//     /v1/models reports both "ready", and SIGTERM shuts everything down
//     with zero leaked processes and zero leases.
//
// It skips cleanly inside the hermetic Nix check sandbox (no staged CUDA
// binary, no /run/opengl-driver) and on any host whose RTX 3090 has less
// than 1024 MiB free VRAM (contended GPU: the reservation-backed admission
// would reject the CUDA workload).
func TestLocalNixOSRTX3090Turnkey(t *testing.T) {
	cpuDir, ikDir, cudaDir := requireNixOSCUDAInputs(t)
	skipIfVRAMContended(t)

	e := newCLIEnv(t, t.TempDir())

	ingestLocalEngines(t, e, cpuDir, ikDir, cudaDir)
	importTinyModel(t, e)

	// ------------------------------------------------------------------
	// Step 3: run tiny with auto engine selection + the explain report.
	// ------------------------------------------------------------------
	run := e.startCLI("run", "tiny", "--engine", "auto", "--explain", "--ctx", "256")
	endpoint := waitForEndpointOrExit(t, run, 10*time.Minute)
	runStdout := run.stdout.String()
	assertExplainSelectsRTX3090(t, runStdout)

	client := &http.Client{Timeout: 5 * time.Minute}
	modelID := engineModelID(t, client, endpoint)
	driveCompletion(t, client, endpoint, modelID)
	driveSSEResponse(t, client, endpoint, modelID)

	instance := cliOutputField(runStdout, "instance:")
	if instance == "" {
		t.Fatalf("run did not report an instance id:\n%s", runStdout)
	}

	// Clean stop: SIGTERM exits 0 and reaps the engine.
	if err := run.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM run: %v", err)
	}
	code, ok := run.wait(2 * time.Minute)
	if !ok {
		t.Fatal("run did not exit within 2m after SIGTERM")
	}
	if code != 0 {
		t.Fatalf("run after SIGTERM = %d, want 0\nstderr: %s", code, run.stderr.String())
	}

	// The engine log proves the CUDA device assignment. llama.cpp b13449
	// logs "layer N is assigned to device CUDA0" at the DEFAULT verbosity
	// (3); the GPU marketing name and the full "offloaded 6/6 layers"
	// summary line are only emitted at -lv 4, so they are deliberately NOT
	// asserted here (see docs/evidence/hardware-verification.md#nvidia-rtx-3090).
	logsRes := e.runCLI(t, time.Minute, "logs", instance)
	if logsRes.code != 0 {
		t.Fatalf("logs %s = %d\nstderr: %s", instance, logsRes.code, logsRes.stderr)
	}
	for _, needle := range []string{
		"CUDA0",
		"assigned to device CUDA0",
	} {
		if !strings.Contains(logsRes.stdout, needle) {
			t.Errorf("engine log is missing %q:\n%s", needle, tailString(logsRes.stdout, 4000))
		}
	}

	// No lease survives the clean stop.
	assertNoLeases(t, e)

	// ------------------------------------------------------------------
	// Step 4: benchmark the CUDA-served model through the REAL CLI.
	// ------------------------------------------------------------------
	benchRes := e.runCLI(t, 20*time.Minute, "bench", "tiny", "--runs", "2", "--prompt-tokens", "32", "--gen-tokens", "16", "--json")
	if benchRes.code != 0 {
		t.Fatalf("bench = %d\nstderr: %s", benchRes.code, benchRes.stderr)
	}
	var rec localBenchRecord
	if err := json.Unmarshal([]byte(benchRes.stdout), &rec); err != nil {
		t.Fatalf("parse bench --json: %v\noutput: %s", err, benchRes.stdout)
	}
	assertLocalBenchRecord(t, "bench record", rec)
	if rec.EngineName != "llama.cpp" || rec.EngineVariant != "cuda12-nixos-local" || rec.EngineOrigin != "local-build" {
		t.Errorf("bench record engine = %s %s (%s), want llama.cpp cuda12-nixos-local (local-build)",
			rec.EngineName, rec.EngineVariant, rec.EngineOrigin)
	}

	listBenchRes := e.runCLI(t, time.Minute, "bench", "list", "--json")
	if listBenchRes.code != 0 {
		t.Fatalf("bench list --json = %d\nstderr: %s", listBenchRes.code, listBenchRes.stderr)
	}
	var records []localBenchRecord
	if err := json.Unmarshal([]byte(listBenchRes.stdout), &records); err != nil {
		t.Fatalf("parse bench list --json: %v\noutput: %s", err, listBenchRes.stdout)
	}
	if len(records) != 1 {
		t.Fatalf("bench list --json = %d records, want 1: %s", len(records), listBenchRes.stdout)
	}
	assertLocalBenchRecord(t, "bench list record", records[0])

	// ------------------------------------------------------------------
	// Step 5: dual-engine serve through ONE router (MaxLoaded 2).
	// ------------------------------------------------------------------
	// The router catalog resolves canonical "hf:" references, which match
	// Hub-origin sets only (modelstore matchCanonicalRef); seed the same
	// fixture as a Hub-origin set through the frozen store packages (the
	// established acceptance-harness pattern for serve scenarios). The
	// engines under test are the REAL local-build installs from step 1.
	seedHubModelSet(t, e, "turnkey", "tiny", "main", "f32", modelFixture(t))

	for _, entry := range []struct{ id, policy string }{
		{"tiny-cuda", "llama.cpp"},
		{"tiny-ik", "ik_llama.cpp"},
	} {
		res := e.runCLI(t, time.Minute, "catalog", "add", entry.id, "hf:turnkey/tiny",
			"--quant", "f32", "--engine-policy", entry.policy)
		if res.code != 0 {
			t.Fatalf("catalog add %s = %d\nstderr: %s", entry.id, res.code, res.stderr)
		}
	}

	serve := e.startCLI("serve", "--host", "127.0.0.1", "--port", "0", "--max-loaded", "2", "--min-residency", "1s")
	baseURL := waitForServeURL(t, e, serve, 5*time.Minute)
	if err := waitURLHealthy(t, client, baseURL+"/healthz", 30*time.Second); err != nil {
		t.Fatalf("router health: %v\nstderr: %s", err, serve.stderr.String())
	}

	// Concurrent non-streaming + SSE traffic against BOTH engines at once.
	type outcome struct {
		model  string
		kind   string
		status int
		body   string
	}
	results := make(chan outcome, 4)
	post := func(model, kind string, stream bool) {
		streamJSON := "false"
		if stream {
			streamJSON = "true"
		}
		payload := fmt.Sprintf(
			`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":%s}`,
			model, streamJSON)
		req, err := http.NewRequest(http.MethodPost, baseURL+"/v1/chat/completions", strings.NewReader(payload))
		if err != nil {
			results <- outcome{model, kind, -1, err.Error()}
			return
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			results <- outcome{model, kind, -1, err.Error()}
			return
		}
		defer func() { _ = resp.Body.Close() }()
		if stream {
			var sse strings.Builder
			scanner := bufio.NewScanner(resp.Body)
			for scanner.Scan() {
				sse.WriteString(scanner.Text())
				sse.WriteString("\n")
			}
			results <- outcome{model, kind, resp.StatusCode, sse.String()}
			return
		}
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		results <- outcome{model, kind, resp.StatusCode, string(body)}
	}
	go post("tiny-cuda", "non-stream", false)
	go post("tiny-cuda", "stream", true)
	go post("tiny-ik", "non-stream", false)
	go post("tiny-ik", "stream", true)

	seen := make(map[string]bool, 4)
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
		case <-time.After(6 * time.Minute):
			t.Fatal("a concurrent dual-engine request timed out")
		}
	}

	// BOTH engines are resident SIMULTANEOUSLY: two leases with live PIDs.
	leases := waitForLeases(t, e, 2, 30*time.Second)
	pids := make([]int, 0, len(leases))
	for _, l := range leases {
		pids = append(pids, l.PID)
	}

	// GET /v1/models reports both entries "ready" at the same time.
	statuses := p3ModelStatuses(t, baseURL)
	for _, id := range []string{"tiny-cuda", "tiny-ik"} {
		if statuses[id] != "ready" {
			t.Errorf("GET /v1/models %s status = %q, want ready (dual-engine coexistence)", id, statuses[id])
		}
	}

	// Clean shutdown: SIGTERM exits 0, every lease is gone and every engine
	// PID is reaped (zero leaked processes).
	if err := serve.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM serve: %v", err)
	}
	code, ok = serve.wait(2 * time.Minute)
	if !ok {
		t.Fatal("serve did not exit within 2m after SIGTERM")
	}
	if code != 0 {
		t.Fatalf("serve after SIGTERM = %d, want 0\nstderr: %s", code, serve.stderr.String())
	}
	if !strings.Contains(serve.stdout.String(), "llmmgr: stopped") {
		t.Errorf("serve did not report a clean stop:\n%s", serve.stdout.String())
	}
	assertNoLeases(t, e)
	assertPIDsReaped(t, pids)
}

// ---------------------------------------------------------------------------
// Shared steps of both tests.
// ---------------------------------------------------------------------------

// requireNixOSCUDAInputs returns the three staged build directories the
// proof ingests, skipping cleanly when the NixOS-local CUDA package or the
// NVIDIA driver stubs are absent (the hermetic Nix check sandbox state).
func requireNixOSCUDAInputs(t *testing.T) (cpuDir, ikDir, cudaDir string) {
	t.Helper()
	stagedBin := filepath.Join(repoRoot, "build", "out", "llama.cpp", "cuda12-nixos-local", "b13449-r1", "llama-server")
	if st, err := os.Stat(stagedBin); err != nil || st.IsDir() || st.Mode()&0o111 == 0 {
		t.Skipf("NixOS-local CUDA staged binary not found at %s (run scripts/stage-nixos-cuda-local.sh first; gitignored build output; skips inside the Nix check sandbox)", stagedBin)
	}
	const libcudaPath = "/run/opengl-driver/lib/libcuda.so.1"
	if _, err := os.Stat(libcudaPath); err != nil {
		t.Skipf("NVIDIA driver stubs %s not found (a bare NixOS host with the NVIDIA driver stack is required)", libcudaPath)
	}
	cpuDir = requireLocalStagedDir(t, filepath.Join("build", "out", "llama.cpp", "cpu-avx2", "b13449-r1"))
	ikDir = requireLocalStagedDir(t, filepath.Join("build", "out", "ik_llama.cpp", "cpu-avx2", "main-d3d432da-r1"))
	cudaDir = requireLocalStagedDir(t, filepath.Join("build", "out", "llama.cpp", "cuda12-nixos-local", "b13449-r1"))
	return cpuDir, ikDir, cudaDir
}

// skipIfVRAMContended skips the turnkey proof when the RTX 3090 has less
// than 1024 MiB free VRAM: the router's reservation-backed admission books
// the ~657 MiB workload estimate against 95% of FREE VRAM (needs ~692 MiB
// free) and the engine itself needs a CUDA context, so a contended GPU
// would reject the proof with insufficient_capacity / insufficient-memory
// — the product's capacity protection working as designed, not a defect.
func skipIfVRAMContended(t *testing.T) {
	t.Helper()
	const minFreeBytes = 1024 << 20
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	snap, err := hwdetect.NewProber().Detect(ctx)
	if err != nil {
		// The probe itself failing is not the contention skip: let the
		// test proceed and fail loudly on the explain assertions.
		return
	}
	for _, g := range snap.CUDA.GPUs {
		if g.FreeVRAMKnown && g.FreeVRAMBytes < minFreeBytes {
			t.Skipf("free VRAM on %q is only %d MiB (< %d MiB): the turnkey proof needs a quiet GPU "+
				"(the router books the 657 MiB workload estimate against 95%% of free VRAM and the engine needs a CUDA context). "+
				"Re-run once >= 1 GiB is free: nix develop --command go test -v -count=1 -timeout 30m -run TestLocalNixOSRTX3090Turnkey ./tests/acceptance/",
				g.Name, g.FreeVRAMBytes>>20, minFreeBytes>>20)
		}
	}
}

// ingestLocalEngines ingests the three staged directories through the REAL
// CLI (`engine build --staged-dir`) and asserts every install lands as
// origin "local-build".
func ingestLocalEngines(t *testing.T, e *cliEnv, dirs ...string) {
	t.Helper()
	for _, dir := range dirs {
		res := e.runCLI(t, 15*time.Minute, "engine", "build", "--staged-dir", dir, "--json")
		if res.code != 0 {
			t.Fatalf("engine build --staged-dir %s = %d\nstderr: %s", dir, res.code, res.stderr)
		}
		var row struct {
			Name    string `json:"name"`
			Variant string `json:"variant"`
			Origin  string `json:"origin"`
		}
		if err := json.Unmarshal([]byte(res.stdout), &row); err != nil {
			t.Fatalf("parse engine build --json for %s: %v\noutput: %s", dir, err, res.stdout)
		}
		if row.Origin != "local-build" {
			t.Errorf("engine build %s: origin = %q, want local-build", dir, row.Origin)
		}
	}

	listRes := e.runCLI(t, time.Minute, "engine", "list", "--json")
	if listRes.code != 0 {
		t.Fatalf("engine list --json = %d\nstderr: %s", listRes.code, listRes.stderr)
	}
	var installs []struct {
		Name    string `json:"name"`
		Variant string `json:"variant"`
		Origin  string `json:"origin"`
	}
	if err := json.Unmarshal([]byte(listRes.stdout), &installs); err != nil {
		t.Fatalf("parse engine list --json: %v\noutput: %s", err, listRes.stdout)
	}
	if len(installs) != len(dirs) {
		t.Fatalf("engine list --json = %d installs, want %d: %s", len(installs), len(dirs), listRes.stdout)
	}
	gotInstalls := make(map[string]string, len(installs))
	for _, in := range installs {
		gotInstalls[in.Name+"/"+in.Variant] = in.Origin
	}
	for _, family := range []string{"llama.cpp/cpu-avx2", "llama.cpp/cuda12-nixos-local", "ik_llama.cpp/cpu-avx2"} {
		if origin, ok := gotInstalls[family]; !ok {
			t.Errorf("engine list is missing %s (got %v)", family, gotInstalls)
		} else if origin != "local-build" {
			t.Errorf("engine %s origin = %q, want local-build", family, origin)
		}
	}
}

// importTinyModel imports the test GGUF through the REAL CLI.
func importTinyModel(t *testing.T, e *cliEnv) {
	t.Helper()
	res := e.runCLI(t, 5*time.Minute, "import", modelFixture(t), "--copy", "--alias", "tiny")
	if res.code != 0 {
		t.Fatalf("import = %d\nstderr: %s", res.code, res.stderr)
	}
	if !strings.Contains(res.stdout, "imported GGUF") {
		t.Errorf("import output does not confirm a GGUF import:\n%s", res.stdout)
	}
}

// assertExplainSelectsRTX3090 requires the explain report to show the RTX
// 3090 hardware evidence and the NixOS-local CUDA engine as the selection
// (never the CPU variants). hwdetect normalizes the compute capability
// ("8.6" -> "86").
func assertExplainSelectsRTX3090(t *testing.T, stdout string) {
	t.Helper()
	for _, needle := range []string{
		"cuda: verified",
		"NVIDIA GeForce RTX 3090",
		"SM 86",
		"name:            llama.cpp",
		"variant:         cuda12-nixos-local",
		"backend:         cuda",
	} {
		if !strings.Contains(stdout, needle) {
			t.Errorf("run --explain output is missing %q:\n%s", needle, stdout)
		}
	}
}

// assertNoLeases requires `ps --json` to report zero leases.
func assertNoLeases(t *testing.T, e *cliEnv) {
	t.Helper()
	psRes := e.runCLI(t, time.Minute, "ps", "--json")
	if psRes.code != 0 {
		t.Fatalf("ps --json = %d\nstderr: %s", psRes.code, psRes.stderr)
	}
	if strings.TrimSpace(psRes.stdout) != "[]" {
		t.Errorf("ps --json = %q, want []", psRes.stdout)
	}
}

// ---------------------------------------------------------------------------
// Helpers local to this proof.
// ---------------------------------------------------------------------------

// localBenchRecord is the slice of bench.Record this proof asserts on.
type localBenchRecord struct {
	EngineName    string `json:"engine_name"`
	EngineVariant string `json:"engine_variant"`
	EngineOrigin  string `json:"engine_origin"`
	Metrics       struct {
		ColdLoadMs          float64 `json:"cold_load_ms"`
		TTFTMs              float64 `json:"ttft_ms"`
		PrefillTokensPerSec float64 `json:"prefill_tokens_per_sec"`
		GenTokensPerSec     float64 `json:"gen_tokens_per_sec"`
		PeakRSSBytes        uint64  `json:"peak_rss_bytes"`
	} `json:"metrics"`
}

// assertLocalBenchRecord requires every headline metric to be positive.
func assertLocalBenchRecord(t *testing.T, what string, rec localBenchRecord) {
	t.Helper()
	m := rec.Metrics
	if m.ColdLoadMs <= 0 {
		t.Errorf("%s: cold_load_ms = %v, want > 0", what, m.ColdLoadMs)
	}
	if m.TTFTMs <= 0 {
		t.Errorf("%s: ttft_ms = %v, want > 0", what, m.TTFTMs)
	}
	if m.PrefillTokensPerSec <= 0 {
		t.Errorf("%s: prefill_tokens_per_sec = %v, want > 0", what, m.PrefillTokensPerSec)
	}
	if m.GenTokensPerSec <= 0 {
		t.Errorf("%s: gen_tokens_per_sec = %v, want > 0", what, m.GenTokensPerSec)
	}
	if m.PeakRSSBytes == 0 {
		t.Errorf("%s: peak_rss_bytes = %d, want > 0", what, m.PeakRSSBytes)
	}
}

// requireLocalStagedDir returns the absolute path of a staged build
// directory under the repo root, failing the test when it is absent.
func requireLocalStagedDir(t *testing.T, rel string) string {
	t.Helper()
	p := filepath.Join(repoRoot, rel)
	st, err := os.Stat(p)
	if err != nil || !st.IsDir() {
		t.Fatalf("required staged build directory %s is missing (gitignored build output; run the staging pipeline first)", p)
	}
	return p
}

// waitForEndpointOrExit polls a running `llmmgr run` process for its
// endpoint line and returns the engine base URL. Unlike waitForEndpoint it
// fails FAST when the process exits before printing the endpoint, so an
// engine startup failure (e.g. the supervisor's insufficient-memory
// classification under VRAM contention) surfaces immediately with its
// stderr instead of burning the full timeout.
func waitForEndpointOrExit(t *testing.T, p *cliProc, timeout time.Duration) string {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		out := p.stdout.String()
		if i := strings.Index(out, "endpoint:"); i >= 0 {
			rest := strings.TrimSpace(strings.TrimPrefix(out[i:], "endpoint:"))
			if j := strings.IndexAny(rest, " \n"); j >= 0 {
				rest = rest[:j]
			}
			if !strings.HasPrefix(rest, "http://") {
				t.Fatalf("run did not print an http endpoint; got %q", rest)
			}
			return rest
		}
		select {
		case code := <-p.done:
			t.Fatalf("llmmgr run exited with code %d before printing an endpoint (engine startup failure)\nstdout:\n%s\nstderr:\n%s",
				code, tailString(out, 4000), tailString(p.stderr.String(), 2000))
		default:
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timeout waiting for %q in stdout:\n%s\nstderr:\n%s", "endpoint:", p.stdout.String(), p.stderr.String())
	return ""
}

// waitForNeedleOrExit polls p.stdout until needle appears, returning the
// remainder of the output from it. It fails FAST (with stdout+stderr) when
// the process exits before the needle appears, so a resolution failure
// surfaces immediately instead of burning the full timeout.
func waitForNeedleOrExit(t *testing.T, p *cliProc, needle string, timeout time.Duration) string {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		out := p.stdout.String()
		if i := strings.Index(out, needle); i >= 0 {
			return out[i:]
		}
		select {
		case code := <-p.done:
			t.Fatalf("llmmgr process exited with code %d before %q appeared\nstdout:\n%s\nstderr:\n%s",
				code, needle, tailString(out, 4000), tailString(p.stderr.String(), 2000))
		default:
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timeout waiting for %q in stdout:\n%s\nstderr:\n%s", needle, p.stdout.String(), p.stderr.String())
	return ""
}

// cliOutputField extracts the value of a "field: value" line from CLI
// stdout (leading whitespace ignored); "" when absent.
func cliOutputField(stdout, field string) string {
	for _, line := range strings.Split(stdout, "\n") {
		line = strings.TrimSpace(line)
		if rest, ok := strings.CutPrefix(line, field); ok {
			return strings.TrimSpace(rest)
		}
	}
	return ""
}

// driveSSEResponse drives one streaming chat completion and asserts the SSE
// envelope: HTTP 200, data: chunks and the terminating data: [DONE].
func driveSSEResponse(t *testing.T, client *http.Client, baseURL, modelID string) {
	t.Helper()
	payload := fmt.Sprintf(
		`{"model":%q,"messages":[{"role":"user","content":"The quick"}],"max_tokens":16,"stream":true}`,
		modelID)
	req, err := http.NewRequest(http.MethodPost, baseURL+"/v1/chat/completions", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("build SSE request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST %s/v1/chat/completions (stream): %v", baseURL, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		t.Fatalf("SSE completion = %d, want 200: %s", resp.StatusCode, tailString(string(body), 600))
	}
	var sse strings.Builder
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		sse.WriteString(scanner.Text())
		sse.WriteString("\n")
	}
	body := sse.String()
	if !strings.Contains(body, "data: {") {
		t.Errorf("SSE stream contains no data chunks: %s", tailString(body, 600))
	}
	if !strings.Contains(body, "data: [DONE]") {
		t.Errorf("SSE stream does not end with data: [DONE]: %s", tailString(body, 600))
	}
}

// waitForLeases polls `ps --json` until exactly want leases are resident
// (or the deadline expires), returning the leases.
func waitForLeases(t *testing.T, e *cliEnv, want int, timeout time.Duration) []store.ProcessLease {
	t.Helper()
	deadline := time.Now().Add(timeout)
	var leases []store.ProcessLease
	for time.Now().Before(deadline) {
		leases = psLeases(t, e)
		if len(leases) == want {
			return leases
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("ps --json never reached %d leases (last: %d): %+v", want, len(leases), leases)
	return nil
}

// assertPIDsReaped requires every PID to be gone (signal 0 reports ESRCH),
// proving the shutdown leaked no engine process.
func assertPIDsReaped(t *testing.T, pids []int) {
	t.Helper()
	for _, pid := range pids {
		proc, err := os.FindProcess(pid)
		if err != nil {
			continue // the PID never existed on this platform
		}
		if err := proc.Signal(syscall.Signal(0)); err == nil {
			t.Errorf("process %d is still alive after the clean shutdown", pid)
		}
	}
}
