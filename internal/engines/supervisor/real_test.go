package supervisor

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/engines/adapters/llama"
	"github.com/llm-manager/llm-manager/internal/store"
)

// Test 8 — real llama-server integration: the REAL Phase-0 llama-server
// binary (build/out/llama.cpp/*/b13449-r1/llama-server, gitignored — absent
// inside the Nix check sandbox, where this test skips cleanly) is supervised
// end-to-end by the production Supervisor over the licensed tiny
// stories260K GGUF fixture: Start → engineInventory.json lease active →
// real /v1/chat/completions → Handle.Stop → exit 0 → lease cleared.
func TestRealLlamaServerSupervised(t *testing.T) {
	variant, bin := findRealLlamaServer()
	if bin == "" {
		t.Skip("real llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	}
	modelPath, err := filepath.Abs("../../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatalf("resolve model path: %v", err)
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		// testdata/ is git-tracked: a missing fixture is a repo error.
		t.Fatalf("model %s missing (testdata is tracked in git): %v", modelPath, err)
	}
	modelDigest, err := fileSHA256(modelPath)
	if err != nil {
		t.Fatalf("hash model: %v", err)
	}

	paths := config.PathsFromRoot(t.TempDir())
	mgr := store.NewManager(paths)
	reg := adapters.NewRegistry()
	if err := reg.Register(llama.NewAdapter(nil)); err != nil {
		t.Fatalf("register llama adapter: %v", err)
	}
	rec := &stateRecorder{}
	sup, err := NewSupervisor(Config{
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

	const publicID = "stories-supervised"
	w := adapters.Workload{
		ID: "real-llama-supervised",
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
			Size:         st.Size(),
			SHA256:       modelDigest,
		}},
		Engine: adapters.EngineRef{
			Digest:                 strings.Repeat("b", 64),
			ExecutablePath:         bin,
			Name:                   "llama.cpp",
			Variant:                variant,
			Version:                "b13449-r1",
			Adapter:                llama.AdapterName,
			AdapterVersion:         llama.AdapterVersion,
			Backend:                "cpu",
			Linkage:                adapters.LinkageFullyStatic,
			Origin:                 adapters.OriginRegistry,
			SupportedArchitectures: nil, // unknown: never assume compatibility
		},
		Options:       adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
		PublicModelID: publicID,
	}
	if err := w.Validate(); err != nil {
		t.Fatalf("workload invalid: %v", err)
	}

	h, err := sup.Start(context.Background(), w)
	if err != nil {
		t.Fatalf("supervised Start of real llama-server: %v", err)
	}
	t.Cleanup(func() { stopHandle(t, h) })
	t.Logf("real llama-server (%s) supervised as instance %s, pid %d, endpoint %s",
		variant, h.ID(), h.PID(), h.Endpoint())

	// Lease active in engineInventory.json with PID + start identity.
	lease := waitForLease(t, mgr, h.ID())
	if lease.PID != h.PID() {
		t.Errorf("lease pid = %d, want %d", lease.PID, h.PID())
	}
	startTime, err := store.ReadProcStartTime(h.PID())
	if err != nil {
		t.Fatalf("read proc start time: %v", err)
	}
	if lease.ProcStartTime != startTime {
		t.Errorf("lease proc_start_time = %d, want %d", lease.ProcStartTime, startTime)
	}
	if lease.State != string(adapters.StateReady) {
		t.Errorf("lease state = %q, want ready", lease.State)
	}

	// Real /v1/chat/completions through the supervised endpoint.
	client := &http.Client{Timeout: 120 * time.Second}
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
		t.Fatalf("chat completion status = %d, want 200: %s", resp.StatusCode, tailText(string(body), 500))
	}
	var chat struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &chat); err != nil {
		t.Fatalf("parse chat completion: %v\nbody: %s", err, tailText(string(body), 500))
	}
	if len(chat.Choices) == 0 || strings.TrimSpace(chat.Choices[0].Message.Content) == "" {
		t.Fatalf("chat completion returned no content: %s", tailText(string(body), 500))
	}

	// Handle.Stop → graceful exit 0 → lease cleared.
	stopCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := h.Stop(stopCtx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	select {
	case result := <-h.Wait():
		if !result.Intentional {
			t.Error("ExitResult.Intentional = false, want true")
		}
		if result.ExitCode != 0 {
			t.Errorf("ExitResult.ExitCode = %d, want 0 (graceful SIGTERM shutdown)", result.ExitCode)
		}
	case <-time.After(10 * time.Second):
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
	if got := rec.states(); !equalStates(got, want) {
		t.Errorf("state events = %v, want %v", got, want)
	}
}

// waitForLease polls the store until the lease for instanceID exists.
func waitForLease(t *testing.T, mgr *store.Manager, instanceID string) store.ProcessLease {
	t.Helper()
	var found *store.ProcessLease
	if !waitFor(10*time.Second, func() bool {
		doc, err := mgr.EngineInventory().Read(context.Background())
		if err != nil {
			return false
		}
		found = findLease(doc.Leases, instanceID)
		return found != nil
	}) || found == nil {
		t.Fatalf("no lease for instance %q appeared in engineInventory.json", instanceID)
	}
	return *found
}

// findRealLlamaServer locates the Phase-0 static llama-server binary,
// preferring the AVX2 build and falling back to the generic build. It
// returns ("", "") when neither exists (e.g. inside the Nix check sandbox,
// where build/out/ is not part of the git-tracked source).
func findRealLlamaServer() (variant, path string) {
	candidates := []struct {
		variant  string
		relative string
	}{
		// internal/engines/supervisor → repo root is three levels up.
		{"cpu-avx2", "../../../build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server"},
		{"cpu-generic", "../../../build/out/llama.cpp/cpu-generic/b13449-r1/llama-server"},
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

// tailText returns the last max bytes of s for failure diagnostics.
func tailText(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return "...[truncated]\n" + s[len(s)-max:]
}
