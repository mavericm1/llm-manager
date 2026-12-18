package acceptance

import (
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestAcceptanceS4ImportAndRun covers the local-import journey:
//
//   - `import --copy --alias local-tiny` then `run local-tiny --engine-bin
//     <exe> --ctx 256` serves a completion and shuts down cleanly;
//   - a symlink import whose target is mutated (truncated) is caught by the
//     pre-launch revalidation with ErrSymlinkTargetChanged — the engine
//     never spawns.
func TestAcceptanceS4ImportAndRun(t *testing.T) {
	s := newScenarioEnv(t)

	// 1. Copy-import with a user alias.
	src := filepath.Join(t.TempDir(), "local-tiny-source.gguf")
	data := readFixture(t, modelFixture(t))
	if err := os.WriteFile(src, data, 0o644); err != nil {
		t.Fatalf("write import source: %v", err)
	}
	res := s.env.runCLI(t, 60*time.Second, "import", "--copy", "--alias", "local-tiny", src)
	if res.code != 0 {
		t.Fatalf("import --copy --alias = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	if !strings.Contains(res.stdout, "copy mode") {
		t.Errorf("import stdout lacks the copy-mode note: %s", res.stdout)
	}

	// The alias resolves through `run`.
	run := s.env.startCLI("run", "local-tiny", "--engine-bin", engineBinary(), "--ctx", "256")
	endpoint := waitForEndpoint(t, s.env, run, 180*time.Second)
	client := s.ca.client()
	driveCompletion(t, client, endpoint, engineModelID(t, client, endpoint))

	if err := run.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM run: %v", err)
	}
	code, ok := run.wait(60 * time.Second)
	if !ok {
		t.Fatal("run did not exit within 60s after SIGTERM")
	}
	if code != 0 {
		t.Fatalf("run after SIGTERM = %d, want 0\nstderr: %s", code, run.stderr.String())
	}

	// 2. Symlink import, then mutate the target before launch.
	src2 := filepath.Join(t.TempDir(), "symlinked.gguf")
	if err := os.WriteFile(src2, data, 0o644); err != nil {
		t.Fatalf("write symlink source: %v", err)
	}
	res = s.env.runCLI(t, 60*time.Second, "import", "--alias", "linked-tiny", src2)
	if res.code != 0 {
		t.Fatalf("import --symlink = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	if !strings.Contains(res.stdout, "symlink mode") {
		t.Errorf("import stdout lacks the symlink-mode note: %s", res.stdout)
	}

	// Mutate the symlink target: truncate it (size + digest change).
	f, err := os.OpenFile(src2, os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatalf("open symlink target for mutation: %v", err)
	}
	if _, err := f.Write([]byte("mutated payload — no longer the imported model")); err != nil {
		_ = f.Close()
		t.Fatalf("mutate symlink target: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close mutated target: %v", err)
	}

	// The run refuses BEFORE any engine spawn: the symlink revalidation
	// fails with ErrSymlinkTargetChanged.
	res = s.env.runCLI(t, 60*time.Second, "run", "linked-tiny", "--engine-bin", engineBinary(), "--ctx", "256")
	if res.code == 0 {
		t.Fatalf("run launched a model whose symlink target changed; stdout: %s", res.stdout)
	}
	if !strings.Contains(strings.ToLower(res.stderr), "symlink") {
		t.Errorf("run refusal does not mention the symlink revalidation:\n%s", res.stderr)
	}

	// Nothing spawned: no leases.
	res = s.env.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json = %d\nstderr: %s", res.code, res.stderr)
	}
	if strings.TrimSpace(res.stdout) != "[]" {
		t.Errorf("ps --json after refused run = %q, want []", res.stdout)
	}
}
