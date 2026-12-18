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
)

// TestAcceptanceS7SSESurvivalUnderEviction proves SSE fairness under
// eviction: with --min-residency 100ms, stream A (model A) is mid-flight
// when request B (model B) arrives. A completes with `data: [DONE]`, its
// engine stops BEFORE B's engine starts, and B answers 200.
//
// The scenario always uses the fakellama helper: the scheduler's fairness
// logic is engine-independent (router level), and only fakellama offers the
// baked SSE pacing knobs the deterministic interleaving requires (the real
// llama-server has no stream-pacing flag, and the engine child env is
// sanitized to HOME/TMPDIR so knobs cannot travel as environment).
func TestAcceptanceS7SSESurvivalUnderEviction(t *testing.T) {
	s := newScenarioEnv(t)

	// Paced fakellama: 4 chunks at 250ms each → ~1s streams.
	engine := buildFakellamaVariant(t, "-X main.streamIntervalMS=250 -X main.streamChunks=4")

	// Two distinct model sets (different content → different set digests
	// → different residency keys). B's GGUF has one flipped middle byte:
	// the header stays valid, the digest changes.
	dataA := readFixture(t, modelFixture(t))
	dataB := append([]byte{}, dataA...)
	dataB[len(dataB)/2] ^= 0xFF
	ggufA := filepath.Join(t.TempDir(), "model-a.gguf")
	ggufB := filepath.Join(t.TempDir(), "model-b.gguf")
	if err := os.WriteFile(ggufA, dataA, 0o644); err != nil {
		t.Fatalf("write gguf A: %v", err)
	}
	if err := os.WriteFile(ggufB, dataB, 0o644); err != nil {
		t.Fatalf("write gguf B: %v", err)
	}
	rev := "0123456789abcdef0123456789abcdef01234567"
	seedHubModelSet(t, s.env, "testorg", "stream-a", rev, "f32", ggufA)
	seedHubModelSet(t, s.env, "testorg", "stream-b", rev, "f32", ggufB)
	seedEngineInstall(t, s.env, engine)
	addCatalogEntry(t, s.env, "model-a", "hf:testorg/stream-a", "f32")
	addCatalogEntry(t, s.env, "model-b", "hf:testorg/stream-b", "f32")

	serve := s.env.startCLI("serve", "--host", "127.0.0.1", "--port", "0", "--min-residency", "100ms")
	baseURL := waitForServeURL(t, s.env, serve, 60*time.Second)
	client := &http.Client{Timeout: 120 * time.Second}
	if err := waitURLHealthy(t, client, baseURL+"/healthz", 30*time.Second); err != nil {
		t.Fatalf("router health: %v", err)
	}

	// Stream A in the background; capture every SSE line.
	type streamResult struct {
		status int
		lines  []string
		err    error
	}
	aDone := make(chan streamResult, 1)
	go func() {
		st, lines, err := postStreamChat(client, baseURL, "model-a")
		aDone <- streamResult{status: st, lines: lines, err: err}
	}()

	// Wait until A is mid-stream (400ms into the 250ms-per-chunk pacing),
	// then let B arrive while A is still in flight and past the 100ms
	// min-residency window.
	time.Sleep(400 * time.Millisecond)

	bStatus, bErr := postChatCompletion(context.Background(), client, baseURL, "", "model-b")
	if bErr != nil {
		t.Fatalf("request B failed: %v", bErr)
	}
	if bStatus != http.StatusOK {
		t.Fatalf("request B status = %d, want 200", bStatus)
	}

	// A completed with a well-formed SSE stream.
	select {
	case res := <-aDone:
		if res.err != nil {
			t.Fatalf("stream A failed: %v", res.err)
		}
		if res.status != http.StatusOK {
			t.Fatalf("stream A status = %d, want 200", res.status)
		}
		contentChunks, done := countSSE(res.lines)
		if contentChunks < 4 {
			t.Errorf("stream A delivered %d content chunks, want 4: %v", contentChunks, res.lines)
		}
		if !done {
			t.Errorf("stream A never delivered `data: [DONE]`: %v", res.lines)
		}
	case <-time.After(60 * time.Second):
		t.Fatal("stream A did not complete within 60s")
	}

	// Clean shutdown before inspecting the engine event logs.
	if err := serve.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM serve: %v", err)
	}
	code, ok := serve.wait(60 * time.Second)
	if !ok {
		t.Fatal("serve did not exit within 60s after SIGTERM")
	}
	if code != 0 {
		t.Fatalf("serve after SIGTERM = %d, want 0\nstderr: %s", code, serve.stderr.String())
	}

	// Ordering proof from the engine event logs (fakellama emits
	// start/stream-done/stop events with RFC3339Nano timestamps into each
	// instance log — one file per engine process): A's engine stopped
	// BEFORE B's engine started, and A's stream finished before its
	// engine stopped. Events are grouped per log file because only the
	// start event carries the model path.
	instances := readEngineInstances(t, s.env)
	aStart, aStop, aStreamDone, bStart := findEngineEvents(instances, "stream-a", "stream-b")
	if aStart.IsZero() || aStop.IsZero() || bStart.IsZero() {
		t.Fatalf("missing engine events: aStart=%v aStop=%v bStart=%v (instances: %d)", aStart, aStop, bStart, len(instances))
	}
	if aStreamDone.IsZero() {
		t.Errorf("engine A never recorded its stream-done event")
	} else if aStreamDone.After(aStop) {
		t.Errorf("engine A stop %s precedes its stream-done %s", aStop.Format(time.RFC3339Nano), aStreamDone.Format(time.RFC3339Nano))
	}
	if !aStop.Before(bStart) {
		t.Errorf("engine A stop %s does NOT precede engine B start %s",
			aStop.Format(time.RFC3339Nano), bStart.Format(time.RFC3339Nano))
	}
}

// engineEvent is one fakellama stdout event line.
type engineEvent struct {
	Event string
	TS    time.Time
	Model string
}

// engineInstance is the parsed event stream of ONE instance log file.
type engineInstance struct {
	ID     string
	Events []engineEvent
}

// readEngineInstances parses every instance log under the state logs dir,
// keeping one entry per log file.
func readEngineInstances(t *testing.T, e *cliEnv) []engineInstance {
	t.Helper()
	entries, err := os.ReadDir(e.paths.LogsDir())
	if err != nil {
		t.Fatalf("read logs dir: %v", err)
	}
	var instances []engineInstance
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".log") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(e.paths.LogsDir(), ent.Name()))
		if err != nil {
			t.Fatalf("read log %s: %v", ent.Name(), err)
		}
		inst := engineInstance{ID: strings.TrimSuffix(ent.Name(), ".log")}
		for _, line := range strings.Split(string(data), "\n") {
			const prefix = "fakellama: "
			if !strings.HasPrefix(line, prefix) {
				continue
			}
			payload := strings.TrimPrefix(line, prefix)
			var rec struct {
				Event string `json:"event"`
				TS    string `json:"ts"`
				Model string `json:"model"`
			}
			if err := json.Unmarshal([]byte(payload), &rec); err != nil {
				continue
			}
			ts, err := time.Parse(time.RFC3339Nano, rec.TS)
			if err != nil {
				continue
			}
			inst.Events = append(inst.Events, engineEvent{Event: rec.Event, TS: ts, Model: rec.Model})
		}
		instances = append(instances, inst)
	}
	if len(instances) == 0 {
		t.Fatal("no fakellama instance logs found")
	}
	return instances
}

// findEngineEvents locates the start/stop/stream-done timestamps of the two
// engines: the instance whose start event names the stream-a model path is
// engine A (and likewise for B); every later event of that file belongs to
// the same engine process.
func findEngineEvents(instances []engineInstance, repoA, repoB string) (aStart, aStop, aStreamDone, bStart time.Time) {
	for _, inst := range instances {
		var repo string
		switch {
		case len(inst.Events) > 0 && strings.Contains(inst.Events[0].Model, "/"+repoA+"/"):
			repo = repoA
		case len(inst.Events) > 0 && strings.Contains(inst.Events[0].Model, "/"+repoB+"/"):
			repo = repoB
		default:
			continue
		}
		for _, ev := range inst.Events {
			switch ev.Event {
			case "start":
				if repo == repoA && aStart.IsZero() {
					aStart = ev.TS
				}
				if repo == repoB && bStart.IsZero() {
					bStart = ev.TS
				}
			case "stop":
				if repo == repoA && aStop.IsZero() {
					aStop = ev.TS
				}
			case "stream-done":
				if repo == repoA {
					aStreamDone = ev.TS // last one wins
				}
			}
		}
	}
	return aStart, aStop, aStreamDone, bStart
}

// postStreamChat posts one streaming chat completion and returns the status
// plus every SSE line received.
func postStreamChat(client *http.Client, baseURL, model string) (int, []string, error) {
	payload := fmt.Sprintf(
		`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":true}`,
		model)
	resp, err := client.Post(baseURL+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		return 0, nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return resp.StatusCode, nil, fmt.Errorf("status %d: %s", resp.StatusCode, tailString(string(body), 400))
	}
	var lines []string
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		lines = append(lines, scanner.Text())
	}
	if err := scanner.Err(); err != nil {
		return resp.StatusCode, lines, err
	}
	return resp.StatusCode, lines, nil
}

// countSSE counts content chunks and the terminal [DONE] marker.
func countSSE(lines []string) (content int, done bool) {
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			done = true
			continue
		}
		if strings.Contains(data, `"chat.completion.chunk"`) {
			content++
		}
	}
	return content, done
}
