package ikllama

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/engines/supervisor"
	"github.com/llm-manager/llm-manager/internal/store"
)

// This file is the ARCHITECTURE.md §7 conformance gate for the
// ik-llama-server adapter (workstream 2E): it drives the REAL Phase-2E
// ik_llama.cpp binary
// (build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1/llama-server,
// gitignored — absent inside the Nix check sandbox, where the tests skip
// cleanly) through the production supervisor.Supervisor against the
// licensed tiny stories260K GGUF fixture and verifies the full contract
// surface end-to-end: supervised Start (which exercises BuildCmd argv and
// /health polling), /v1/models, non-streaming and SSE streaming chat
// completions, graceful SIGTERM shutdown via Handle.Stop, lease cleanup,
// and the classified-error path for a corrupt model spawn.

// findRealIKLlamaServer locates the Phase-2E static ik_llama.cpp
// llama-server binary. It returns ("", "") when the binary does not exist
// (e.g. inside the Nix check sandbox, where build/out/ is not part of the
// git-tracked source): the ONLY skip condition for these tests.
func findRealIKLlamaServer() (variant, path string) {
	candidates := []struct {
		variant  string
		relative string
	}{
		// internal/engines/adapters/ikllama → repo root is four levels up.
		{"cpu-avx2", "../../../../build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1/llama-server"},
	}
	for _, c := range candidates {
		abs, err := filepath.Abs(c.relative)
		if err != nil {
			continue
		}
		st, err := os.Stat(abs)
		if err != nil || st.IsDir() || st.Mode()&0o111 == 0 {
			continue
		}
		return c.variant, abs
	}
	return "", ""
}

// fileSHA256 returns the lowercase hex content digest of a file.
func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// copyFile copies src to dst (creating/truncating dst) and fails the test
// on any error.
func copyFile(t *testing.T, src, dst string) {
	t.Helper()
	in, err := os.Open(src)
	if err != nil {
		t.Fatalf("open %s: %v", src, err)
	}
	defer func() { _ = in.Close() }()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		t.Fatalf("create %s: %v", dst, err)
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		t.Fatalf("copy %s → %s: %v", src, dst, err)
	}
	if err := out.Close(); err != nil {
		t.Fatalf("close %s: %v", dst, err)
	}
}

// tailText returns the last max bytes of s for failure diagnostics.
func tailText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return "...[truncated]\n" + s[len(s)-max:]
}

// stateRecorder records the frozen instance state transitions a Supervisor
// emits (thread-safe: the supervisor calls OnStateChange from its own
// goroutines).
type stateRecorder struct {
	mu     sync.Mutex
	events []adapters.InstanceState
}

func (r *stateRecorder) record(e adapters.StateEvent) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.events = append(r.events, e.State)
}

func (r *stateRecorder) states() []adapters.InstanceState {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]adapters.InstanceState(nil), r.events...)
}

// conformanceWorkload builds the supervised conformance workload for the
// stories260K fixture on the pinned ik_llama.cpp engine.
func conformanceWorkload(bin, modelPath, digest string, size int64, publicID string) adapters.Workload {
	return adapters.Workload{
		ID: "conformance-ik-llama",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   filepath.Dir(modelPath),
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "stories260K-f32.gguf",
			AbsPath:      modelPath,
			Size:         size,
			SHA256:       digest,
		}},
		Engine: adapters.EngineRef{
			Digest:                 strings.Repeat("b", 64),
			ExecutablePath:         bin,
			Name:                   "ik_llama.cpp",
			Variant:                "cpu-avx2",
			Version:                "main-d3d432da-r1",
			Adapter:                AdapterName,
			AdapterVersion:         AdapterVersion,
			Backend:                "cpu",
			Linkage:                adapters.LinkageFullyStatic,
			Origin:                 adapters.OriginRegistry,
			SupportedArchitectures: nil, // unknown: never assume compatibility
		},
		Options:       adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
		PublicModelID: publicID,
	}
}

func TestRealIKLlamaServerConformance(t *testing.T) {
	variant, bin := findRealIKLlamaServer()
	if bin == "" {
		t.Skip("real ik_llama.cpp llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	}
	modelPath, err := filepath.Abs("../../../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatalf("resolve conformance model path: %v", err)
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		// testdata/ is git-tracked: a missing fixture here is a repo
		// error, not an environment gap.
		t.Fatalf("conformance model %s missing (testdata is tracked in git): %v", modelPath, err)
	}
	modelDigest, err := fileSHA256(modelPath)
	if err != nil {
		t.Fatalf("hash conformance model: %v", err)
	}

	// Run against a byte-identical copy of the fixture in a temp dir: the
	// adapter sets the engine's working directory to the model directory
	// (BuildCmd WorkDir), and the ik_llama.cpp server's default LOG_TARGET
	// lazily opens ./llama.log in its CWD — running in place would pollute
	// the git-tracked testdata/ tree with a runtime side-file.
	modelCopy := filepath.Join(t.TempDir(), "stories260K-f32.gguf")
	copyFile(t, modelPath, modelCopy)
	modelPath = modelCopy

	// The production supervisor with the ik-llama-server adapter
	// registered: Start exercises BuildCmd (argv, sanitized env), the
	// /health polling loop and the startup deadline for real.
	paths := config.PathsFromRoot(t.TempDir())
	mgr := store.NewManager(paths)
	reg := adapters.NewRegistry()
	a := NewAdapter(nil)
	if err := a.Register(reg); err != nil {
		t.Fatalf("register ik-llama-server adapter: %v", err)
	}
	rec := &stateRecorder{}
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:              paths,
		Store:              mgr,
		Registry:           reg,
		StartupTimeout:     180 * time.Second, // model load on slow machines
		HealthPollInterval: 250 * time.Millisecond,
		ShutdownGrace:      15 * time.Second,
		OnStateChange:      rec.record,
	})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}

	const publicID = "stories-ik-conformance"
	w := conformanceWorkload(bin, modelPath, modelDigest, st.Size(), publicID)
	if err := w.Validate(); err != nil {
		t.Fatalf("conformance workload invalid: %v", err)
	}

	h, err := sup.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("supervised Start of real ik_llama.cpp llama-server: %v", err)
	}
	t.Cleanup(func() {
		stopCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		_ = h.Stop(stopCtx)
	})
	t.Logf("real ik_llama.cpp (%s) supervised as instance %s, pid %d, endpoint %s",
		variant, h.ID(), h.PID(), h.Endpoint())

	// /health through the adapter: the supervisor already waited for
	// readiness, so this must report ready immediately.
	if res := a.HealthCheck(context.Background(), h.Endpoint()); res.State != adapters.HealthReady {
		t.Errorf("adapter HealthCheck after supervised readiness = %q, want ready (message %q)", res.State, res.Message)
	}

	client := &http.Client{Timeout: 120 * time.Second}

	t.Run("models", func(t *testing.T) {
		resp, err := client.Get(h.Endpoint() + "/v1/models")
		if err != nil {
			t.Fatalf("GET /v1/models: %v", err)
		}
		defer func() { _ = resp.Body.Close() }()
		body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		if err != nil {
			t.Fatalf("read /v1/models: %v", err)
		}
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET /v1/models status = %d, want 200: %s", resp.StatusCode, tailText(string(body), 500))
		}
		// The fork lists the --alias as data[].id (and in its
		// OpenAI-compat "models" array).
		var models struct {
			Data []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		if err := json.Unmarshal(body, &models); err != nil {
			t.Fatalf("parse /v1/models: %v", err)
		}
		found := false
		for _, m := range models.Data {
			if m.ID == publicID {
				found = true
			}
		}
		if !found {
			t.Errorf("GET /v1/models data[] lacks id %q (the --alias): %+v", publicID, models.Data)
		}
	})

	t.Run("chat-completions", func(t *testing.T) {
		payload := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":false}`, publicID)
		resp, err := client.Post(h.Endpoint()+"/v1/chat/completions", "application/json", strings.NewReader(payload))
		if err != nil {
			t.Fatalf("POST /v1/chat/completions: %v", err)
		}
		defer func() { _ = resp.Body.Close() }()
		body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		if err != nil {
			t.Fatalf("read chat completion: %v", err)
		}
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200: %s", resp.StatusCode, tailText(string(body), 500))
		}
		var chat struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(body, &chat); err != nil {
			t.Fatalf("parse chat completion: %v\nbody: %s", err, tailText(string(body), 500))
		}
		if len(chat.Choices) == 0 {
			t.Fatalf("chat completion returned no choices: %s", tailText(string(body), 500))
		}
		if strings.TrimSpace(chat.Choices[0].Message.Content) == "" {
			t.Errorf("chat completion content is empty: %s", tailText(string(body), 500))
		}
	})

	t.Run("streaming", func(t *testing.T) {
		payload := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"The quick"}],"max_tokens":16,"stream":true}`, publicID)
		resp, err := client.Post(h.Endpoint()+"/v1/chat/completions", "application/json", strings.NewReader(payload))
		if err != nil {
			t.Fatalf("POST /v1/chat/completions (stream): %v", err)
		}
		defer func() { _ = resp.Body.Close() }()
		if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
			t.Errorf("stream Content-Type = %q, want text/event-stream", ct)
		}
		body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		if err != nil {
			t.Fatalf("read stream: %v", err)
		}
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("stream status = %d, want 200: %s", resp.StatusCode, tailText(string(body), 500))
		}
		sse := string(body)
		// Fork SSE format (server-common.cpp server_sent_event):
		// "data: <json>\n\n" chunks, terminated by "data: [DONE]\n\n".
		if !strings.Contains(sse, "data: {") {
			t.Errorf("stream contains no data chunks: %s", tailText(sse, 500))
		}
		if !strings.Contains(sse, "data: [DONE]") {
			t.Errorf("stream does not end with data: [DONE]: %s", tailText(sse, 500))
		}
	})

	t.Run("shutdown", func(t *testing.T) {
		// Handle.Stop sends SIGTERM (then SIGKILL after the grace
		// period). Verified against the real fork binary: server.cpp
		// installs a sigaction handler for SIGTERM and shuts the server
		// down gracefully with exit code 0.
		stopCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if err := h.Stop(stopCtx); err != nil {
			t.Fatalf("Stop: %v", err)
		}
		select {
		case result := <-h.Wait():
			if !result.Intentional {
				t.Error("ExitResult.Intentional = false, want true (intentional SIGTERM shutdown)")
			}
			if result.ExitCode != 0 {
				t.Errorf("ExitResult.ExitCode = %d, want 0 (graceful SIGTERM shutdown)", result.ExitCode)
			}
		case <-time.After(15 * time.Second):
			t.Fatal("Wait() delivered no ExitResult after Stop")
		}
		if got := h.State(); got != adapters.StateStopped {
			t.Errorf("state after Stop = %q, want stopped", got)
		}

		// Lease cleared from engineInventory.json.
		doc, err := mgr.EngineInventory().Read(context.Background())
		if err != nil {
			t.Fatalf("read engineInventory: %v", err)
		}
		for _, l := range doc.Leases {
			if l.LeaseID == h.ID() {
				t.Errorf("lease %q still present after Stop: %+v", h.ID(), l)
			}
		}

		// The real engine's log is persisted for `llmmgr logs`.
		logText, err := sup.ReadLogFile(h.ID(), 0)
		if err != nil {
			t.Fatalf("ReadLogFile: %v", err)
		}
		if len(logText) == 0 {
			t.Error("real engine log file is empty")
		}

		// Full supervised lifecycle observed.
		want := []adapters.InstanceState{
			adapters.StateStarting, adapters.StateReady,
			adapters.StateStopping, adapters.StateStopped,
		}
		got := rec.states()
		if len(got) != len(want) {
			t.Errorf("state events = %v, want %v", got, want)
			return
		}
		for i := range want {
			if got[i] != want[i] {
				t.Errorf("state events = %v, want %v", got, want)
				return
			}
		}
	})
}

func TestRealIKLlamaServerConformanceCorruptModel(t *testing.T) {
	_, bin := findRealIKLlamaServer()
	if bin == "" {
		t.Skip("real ik_llama.cpp llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	}

	paths := config.PathsFromRoot(t.TempDir())
	mgr := store.NewManager(paths)
	reg := adapters.NewRegistry()
	a := NewAdapter(nil)
	if err := a.Register(reg); err != nil {
		t.Fatalf("register ik-llama-server adapter: %v", err)
	}
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:              paths,
		Store:              mgr,
		Registry:           reg,
		StartupTimeout:     60 * time.Second,
		HealthPollInterval: 250 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}

	// A corrupt GGUF must fail fast with a classifiable stderr tail. The
	// real fork binary exits non-zero with
	// "gguf_init_from_file: invalid magic characters 'xxxx'" (NOTE: no
	// ", expected 'GGUF'" suffix like upstream b13449), which the
	// supervisor must classify as incompatible weights (terminal) via the
	// adapter's ParseError and return as a *StartError immediately —
	// never waiting out the startup timeout.
	badDir := t.TempDir()
	badModel := filepath.Join(badDir, "corrupt.gguf")
	if err := os.WriteFile(badModel, []byte("this is not a GGUF file at all\n"), 0o644); err != nil {
		t.Fatalf("write corrupt model: %v", err)
	}
	badDigest, err := fileSHA256(badModel)
	if err != nil {
		t.Fatalf("hash corrupt model: %v", err)
	}
	bw := conformanceWorkload(bin, badModel, badDigest, 31, "corrupt-conformance")
	bw.ID = "conformance-ik-llama-corrupt"
	bw.ModelSet.SetDigest = strings.Repeat("f", 64)
	bw.Members[0].RelativePath = "corrupt.gguf"

	_, err = sup.Start(context.Background(), bw)
	if err == nil {
		t.Fatal("supervisor accepted a corrupt model file")
	}
	var startErr *supervisor.StartError
	if !errors.As(err, &startErr) {
		t.Fatalf("Start error type = %T, want *supervisor.StartError: %v", err, err)
	}
	if startErr.Classified.Class != adapters.ErrClassIncompatibleWeights {
		t.Errorf("classified class = %q, want %q\nstderr tail:\n%s",
			startErr.Classified.Class, adapters.ErrClassIncompatibleWeights, tailText(startErr.StderrTail, 4000))
	}
	if startErr.Classified.Retryable {
		t.Error("corrupt-weights failure must not be retryable")
	}
	if startErr.Classified.Summary == "" {
		t.Error("classified error has no summary")
	}
	if startErr.Exit == nil || startErr.Exit.ExitCode == 0 {
		t.Errorf("expected a non-zero process exit for the corrupt model spawn, got %+v", startErr.Exit)
	}
	// The adapter's own classification of the same tail agrees.
	classified := a.ParseError(startErr.StderrTail)
	if classified.Class != adapters.ErrClassIncompatibleWeights {
		t.Errorf("adapter ParseError class = %q, want %q\nstderr tail:\n%s",
			classified.Class, adapters.ErrClassIncompatibleWeights, tailText(startErr.StderrTail, 4000))
	}
}