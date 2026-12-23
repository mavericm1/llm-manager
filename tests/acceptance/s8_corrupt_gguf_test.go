package acceptance

import (
	"os"
	"strings"
	"testing"
	"time"
)

// TestAcceptanceS8CorruptGGUF proves a corrupt GGUF fails fast: the engine
// exits immediately, `run` exits non-zero within 5 seconds with a
// classified failure, and `llmmgr logs` still shows the failed start.
func TestAcceptanceS8CorruptGGUF(t *testing.T) {
	s := newScenarioEnv(t)

	// Seed the corrupt set directly: Import would (correctly) reject a
	// corrupt header, so the scenario writes the inventory itself — the
	// corrupt file reaches the engine exactly as a bad download would.
	seedCorruptModelSet(t, s.env, "testorg", "corrupt", "0123456789abcdef0123456789abcdef01234567")

	start := time.Now()
	res := s.env.runCLI(t, 30*time.Second, "run", "hf:testorg/corrupt", "--engine-bin", engineBinary(), "--ctx", "256")
	elapsed := time.Since(start)

	// Immediate classified failure, well inside the 5s bound. The failed
	// START path classifies in the StartError itself (the engine never
	// reaches readiness, so run exits before printing an endpoint).
	if res.code == 0 {
		t.Fatalf("run accepted a CORRUPT GGUF; stdout: %s", res.stdout)
	}
	if elapsed > 5*time.Second {
		t.Errorf("run took %s to fail a corrupt GGUF, want < 5s", elapsed)
	}
	if !strings.Contains(res.stderr, `class "incompatible-weights"`) {
		t.Errorf("run failure is not classified as incompatible-weights:\nstderr: %s", res.stderr)
	}

	if !strings.Contains(res.stderr, "compatible GGUF model") {
		t.Errorf("missing GGUF guidance: %s", res.stderr)
	}

	// The failed start is still inspectable: `llmmgr logs` lists the
	// instance and its log contains the engine's invalid-magic error.
	if entries, err := os.ReadDir(s.env.paths.LogsDir()); err != nil || len(entries) == 0 {
		t.Fatalf("no instance log written for the failed start (err = %v)", err)
	}
	res = s.env.runCLI(t, 30*time.Second, "logs")
	if res.code != 0 {
		t.Fatalf("logs (list) = %d\nstderr: %s", res.code, res.stderr)
	}
	if !strings.Contains(res.stdout, "instance logs:") {
		t.Fatalf("logs listing lacks the instance section: %s", res.stdout)
	}
	var instance string
	for _, line := range strings.Split(res.stdout, "\n") {
		line = strings.TrimSpace(line)
		if line != "" && !strings.HasPrefix(line, "llmmgr:") && !strings.HasPrefix(line, "usage:") {
			instance = line
			break
		}
	}
	if instance == "" {
		t.Fatalf("no instance ID listed:\n%s", res.stdout)
	}
	res = s.env.runCLI(t, 30*time.Second, "logs", instance)
	if res.code != 0 {
		t.Fatalf("logs %s = %d\nstderr: %s", instance, res.code, res.stderr)
	}
	if !strings.Contains(res.stdout, "invalid magic") {
		t.Errorf("instance log lacks the invalid-magic error:\n%s", res.stdout)
	}

	// No lease survived the failed start.
	res = s.env.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json = %d\nstderr: %s", res.code, res.stderr)
	}
	if strings.TrimSpace(res.stdout) != "[]" {
		t.Errorf("ps --json after failed start = %q, want []", res.stdout)
	}
}
