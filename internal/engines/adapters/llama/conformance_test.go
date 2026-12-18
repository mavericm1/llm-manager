package llama

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/store"
)

// This file is the ARCHITECTURE.md §7 conformance gate for the llama-server
// adapter: it spawns the REAL Phase-0 llama-server binary
// (build/out/llama.cpp/*/b13449-r1/llama-server, gitignored — absent inside
// the Nix check sandbox, where the test skips cleanly) against the licensed
// tiny stories260K GGUF fixture and verifies the full contract surface:
// argv from BuildCmd, /health polling, /v1/models, non-streaming and
// streaming chat completions, SIGTERM shutdown, and stderr classification
// of a corrupt model spawn.

// findRealLlamaServer locates the Phase-0 static llama-server binary,
// preferring the AVX2 build and falling back to the generic build. It
// returns ("", "") when neither exists (e.g. inside the Nix check sandbox,
// where build/out/ is not part of the git-tracked source).
func findRealLlamaServer() (variant, path string) {
	candidates := []struct {
		variant  string
		relative string
	}{
		{"cpu-avx2", "../../../../build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server"},
		{"cpu-generic", "../../../../build/out/llama.cpp/cpu-generic/b13449-r1/llama-server"},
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

// freePort reserves an ephemeral loopback port and releases it immediately
// (the same TOCTOU window the supervisor lives with; in tests the race is
// negligible).
func freePort(t *testing.T) int {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve ephemeral port: %v", err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	if err := l.Close(); err != nil {
		t.Fatalf("release ephemeral port: %v", err)
	}
	return port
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

func TestRealLlamaServerConformance(t *testing.T) {
	variant, bin := findRealLlamaServer()
	if bin == "" {
		t.Skip("real llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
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

	const publicID = "stories-conformance"
	newWorkload := func(absPath, relPath, digest string) adapters.Workload {
		return adapters.Workload{
			ID:      "conformance-" + relPath,
			ModelSet: store.ModelSet{
				SetDigest: strings.Repeat("d", 64),
				Format:    "gguf",
				Origin:    store.OriginHub,
				BaseDir:   filepath.Dir(absPath),
				Metadata:  store.GGUFMetadata{Architecture: "llama"},
			},
			Members: []adapters.ResolvedMember{{
				Role:         adapters.RoleWeights,
				RelativePath: relPath,
				AbsPath:      absPath,
				Size:         st.Size(),
				SHA256:       digest,
			}},
			Engine: adapters.EngineRef{
				Digest:                 strings.Repeat("b", 64),
				ExecutablePath:         bin,
				Name:                   "llama.cpp",
				Variant:                variant,
				Version:                "b13449-r1",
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

	a := NewAdapter(nil)
	w := newWorkload(modelPath, "stories260K-f32.gguf", modelDigest)
	if err := w.Validate(); err != nil {
		t.Fatalf("conformance workload invalid: %v", err)
	}

	// Reserve an ephemeral port first, then build on it (the same
	// reserve-then-spawn order the supervisor uses).
	port := freePort(t)
	spec, err := a.BuildCmd(w, "127.0.0.1", port)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}

	// Sanity: the built argv carries the b13449 flags we expect.
	if !hasFlagPair(spec.Args, "--model", modelPath) ||
		!hasFlagPair(spec.Args, "--alias", publicID) ||
		!hasFlag(spec.Args, "--no-webui") {
		t.Fatalf("BuildCmd argv missing required flags: %v", spec.Args)
	}

	cmd := exec.Command(spec.Executable, spec.Args...)
	cmd.Env = spec.Env
	cmd.Dir = spec.WorkDir
	var stdoutBuf, stderrBuf bytes.Buffer
	cmd.Stdout = &stdoutBuf
	cmd.Stderr = &stderrBuf
	if err := cmd.Start(); err != nil {
		t.Fatalf("spawn llama-server: %v", err)
	}

	reaped := false
	// waitDone is closed when cmd.Wait returns; waitErr is written before
	// the close, so observing the closed channel establishes a
	// happens-before edge that makes reading waitErr race-free (and a
	// struct{} channel avoids discarding an error value on the drain
	// paths).
	waitDone := make(chan struct{})
	var waitErr error
	go func() {
		waitErr = cmd.Wait()
		close(waitDone)
	}()

	// Guarantee child cleanup on any test path (including Fatalf).
	t.Cleanup(func() {
		if reaped {
			return
		}
		_ = cmd.Process.Signal(syscall.SIGTERM)
		timer := time.NewTimer(10 * time.Second)
		defer timer.Stop()
		select {
		case <-waitDone:
		case <-timer.C:
			_ = cmd.Process.Kill()
			<-waitDone
		}
	})

	endpoint := fmt.Sprintf("http://127.0.0.1:%d", port)

	// Poll /health until ready; fail fast if the child dies first
	// (ARCHITECTURE.md §7 step 4: a fast crash returns its classified
	// stderr tail immediately).
	deadline := time.Now().Add(120 * time.Second)
	var last adapters.HealthResult
	ready := false
	for time.Now().Before(deadline) {
		last = a.HealthCheck(context.Background(), endpoint)
		if last.State == adapters.HealthReady {
			ready = true
			break
		}
		if last.State == adapters.HealthFailed {
			t.Fatalf("health probe failed while waiting for readiness: %s (status %d, err %v)\nstderr tail:\n%s",
				last.Message, last.StatusCode, last.Err, tailText(stderrBuf.String(), 4000))
		}
		select {
		case <-waitDone:
			reaped = true
			t.Fatalf("llama-server exited during startup: %v\nclassified: %+v\nstderr tail:\n%s",
				waitErr, a.ParseError(stderrBuf.String()), tailText(stderrBuf.String(), 4000))
		case <-time.After(250 * time.Millisecond):
		}
	}
	if !ready {
		t.Fatalf("llama-server not ready within 120s (last probe: %+v)\nstderr tail:\n%s",
			last, tailText(stderrBuf.String(), 4000))
	}

	client := &http.Client{Timeout: 60 * time.Second}

	t.Run("models", func(t *testing.T) {
		resp, err := client.Get(endpoint + "/v1/models")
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
		if !strings.Contains(string(body), publicID) {
			t.Errorf("GET /v1/models does not list the --alias %q: %s", publicID, tailText(string(body), 500))
		}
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
			t.Errorf("GET /v1/models data[] lacks id %q: %+v", publicID, models.Data)
		}
	})

	t.Run("chat-completions", func(t *testing.T) {
		payload := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":false}`, publicID)
		resp, err := client.Post(endpoint+"/v1/chat/completions", "application/json", strings.NewReader(payload))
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
		resp, err := client.Post(endpoint+"/v1/chat/completions", "application/json", strings.NewReader(payload))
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
		if !strings.Contains(sse, "data: {") {
			t.Errorf("stream contains no data chunks: %s", tailText(sse, 500))
		}
		if !strings.Contains(sse, "data: [DONE]") {
			t.Errorf("stream does not end with data: [DONE]: %s", tailText(sse, 500))
		}
	})

	t.Run("shutdown", func(t *testing.T) {
		// Intentional shutdown: SIGTERM. Verified against the real b13449
		// binary: llama-server catches SIGTERM and shuts down gracefully
		// with exit code 0 (cmd.Wait returns nil, WaitStatus exited(0)).
		if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
			t.Fatalf("SIGTERM: %v", err)
		}
		timer := time.NewTimer(10 * time.Second)
		defer timer.Stop()
		select {
		case <-waitDone:
			reaped = true
			if waitErr != nil {
				t.Fatalf("llama-server did not exit cleanly after SIGTERM: %v\nstderr tail:\n%s",
					waitErr, tailText(stderrBuf.String(), 2000))
			}
			ws, ok := cmd.ProcessState.Sys().(syscall.WaitStatus)
			if !ok {
				t.Fatal("cannot inspect wait status")
			}
			if !ws.Exited() || ws.ExitStatus() != 0 {
				t.Errorf("expected graceful exit code 0 after SIGTERM, got wait status %v", ws)
			}
		case <-timer.C:
			_ = cmd.Process.Kill()
			t.Fatal("llama-server did not exit within 10s of SIGTERM")
		}
	})

	t.Run("bad-model", func(t *testing.T) {
		// A corrupt GGUF must fail fast with a classifiable stderr tail:
		// the real b13449 binary exits non-zero with
		// "invalid magic characters: 'xxxx', expected 'GGUF'", which
		// ParseError must classify as incompatible weights (terminal).
		badDir := t.TempDir()
		badModel := filepath.Join(badDir, "corrupt.gguf")
		if err := os.WriteFile(badModel, []byte("this is not a GGUF file at all\n"), 0o644); err != nil {
			t.Fatalf("write corrupt model: %v", err)
		}
		bw := newWorkload(badModel, "corrupt.gguf", strings.Repeat("e", 64))
		bw.ID = "conformance-corrupt"
		bw.ModelSet.SetDigest = strings.Repeat("f", 64)
		bw.Options = adapters.RuntimeOptions{ContextSize: 256, Threads: 1}

		badSpec, err := a.BuildCmd(bw, "127.0.0.1", freePort(t))
		if err != nil {
			t.Fatalf("BuildCmd (corrupt model): %v", err)
		}
		badCmd := exec.Command(badSpec.Executable, badSpec.Args...)
		badCmd.Env = badSpec.Env
		badCmd.Dir = badSpec.WorkDir
		var badStderr bytes.Buffer
		badCmd.Stdout = io.Discard
		badCmd.Stderr = &badStderr
		if err := badCmd.Start(); err != nil {
			t.Fatalf("spawn llama-server (corrupt model): %v", err)
		}
		badDone := make(chan struct{})
		var badErr error
		go func() {
			badErr = badCmd.Wait()
			close(badDone)
		}()

		timer := time.NewTimer(60 * time.Second)
		defer timer.Stop()
		select {
		case <-badDone:
			if badErr == nil {
				t.Fatal("llama-server accepted a corrupt model file")
			}
			var exitErr *exec.ExitError
			if !errors.As(badErr, &exitErr) {
				t.Fatalf("unexpected wait error type %T: %v", badErr, badErr)
			}
			if exitErr.ExitCode() == 0 {
				t.Error("expected a non-zero exit code for the corrupt model spawn")
			}
			classified := a.ParseError(badStderr.String())
			if classified.Class != adapters.ErrClassIncompatibleWeights {
				t.Errorf("ParseError class = %q, want %q\nstderr tail:\n%s",
					classified.Class, adapters.ErrClassIncompatibleWeights, tailText(badStderr.String(), 4000))
			}
			if classified.Retryable {
				t.Error("corrupt-weights failure must not be retryable")
			}
			if classified.Summary == "" {
				t.Error("classified error has no summary")
			}
			if classified.StderrTail == "" {
				t.Error("classified error dropped the stderr tail")
			}
		case <-timer.C:
			_ = badCmd.Process.Kill()
			<-badDone
			t.Fatalf("llama-server did not exit on the corrupt model within 60s\nstderr tail:\n%s",
				tailText(badStderr.String(), 4000))
		}
	})
}