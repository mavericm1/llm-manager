package acceptance

import (
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/store"
)

// TestAcceptanceS1ColdStoreFreshInstall drives the complete cold-start
// journey on an empty state root: install an engine from the Minisign-signed
// mock registry, pull a model from the mock Hub, run it with --explain
// --ctx 256, shut down cleanly on SIGTERM and observe an empty `ps --json`.
func TestAcceptanceS1ColdStoreFreshInstall(t *testing.T) {
	s := newScenarioEnv(t)
	gguf := modelFixture(t)
	data := readFixture(t, gguf)

	// Hub: one repository with the real test GGUF.
	s.hub.addModel("testorg", "tiny", hubFile{Path: "stories260K-f32.gguf", Content: data})

	// Registry: both variants, signed snapshot 1.
	engineBin := readFixture(t, engineBinary())
	genericPath := "/stable/artifacts/llama.cpp-b13449-r1-cpu-generic.tar.zst"
	avx2Path := "/stable/artifacts/llama.cpp-b13449-r1-cpu-avx2.tar.zst"
	genericBytes := buildEngineArchive(t, engineBin, "cpu-generic")
	avx2Bytes := buildEngineArchive(t, engineBin, "cpu-avx2")
	generic := makeRegistryArtifact("cpu-generic", []string{}, genericBytes, engineBin, genericPath, s.env.regURL)
	avx2 := makeRegistryArtifact("cpu-avx2", []string{"avx2", "fma", "f16c", "bmi2"}, avx2Bytes, engineBin, avx2Path, s.env.regURL)
	s.reg.setArchive(genericPath, genericBytes)
	s.reg.setArchive(avx2Path, avx2Bytes)
	s.reg.publishSnapshot(t, 1, []store.RegistryArtifact{generic, avx2}, nil)

	// Cold store: no persisted state exists yet.
	for _, name := range []string{"modelInventory.json", "engineList.json", "engineInventory.json"} {
		if _, err := os.Stat(filepath.Join(s.env.paths.StateHome(), name)); !os.IsNotExist(err) {
			t.Fatalf("%s exists on a cold store (stat err = %v)", name, err)
		}
	}

	// 1. Bootstrap the channel index (the documented cold-cache path),
	//    then install both engine variants (the --variant form exercises
	//    the Part-1 flag surface).
	res := s.env.runCLI(t, 60*time.Second, "engine", "update",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine update (bootstrap) = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	res = s.env.runCLI(t, 120*time.Second, "engine", "install", "llama.cpp", "--variant", "cpu-generic",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine install cpu-generic = %d, want 0\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	res = s.env.runCLI(t, 120*time.Second, "engine", "install", "llama.cpp/cpu-avx2",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine install cpu-avx2 = %d, want 0\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}

	// engine list --json shows exactly the two installed engines.
	res = s.env.runCLI(t, 30*time.Second, "engine", "list", "--json")
	if res.code != 0 {
		t.Fatalf("engine list --json = %d\nstderr: %s", res.code, res.stderr)
	}
	var installed []struct {
		Name    string `json:"name"`
		Variant string `json:"variant"`
		Active  bool   `json:"active"`
	}
	if err := json.Unmarshal([]byte(res.stdout), &installed); err != nil {
		t.Fatalf("parse engine list --json: %v\noutput: %s", err, res.stdout)
	}
	if len(installed) != 2 {
		t.Fatalf("engine list --json shows %d engines, want 2: %s", len(installed), res.stdout)
	}

	// 2. Pull the model from the mock Hub (cold store: nothing local).
	res = s.env.runCLI(t, 120*time.Second, "pull", "hf:testorg/tiny")
	if res.code != 0 {
		t.Fatalf("pull = %d, want 0\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}

	// The committed set is listed and the downloads bookkeeping is clean.
	res = s.env.runCLI(t, 30*time.Second, "list", "--json")
	if res.code != 0 {
		t.Fatalf("list --json = %d\nstderr: %s", res.code, res.stderr)
	}
	var sets []store.ModelSet
	if err := json.Unmarshal([]byte(res.stdout), &sets); err != nil {
		t.Fatalf("parse list --json: %v\noutput: %s", err, res.stdout)
	}
	if len(sets) != 1 || sets[0].Org != "testorg" || sets[0].Repo != "tiny" {
		t.Fatalf("list --json = %+v, want exactly one testorg/tiny set", sets)
	}
	assertNoPartialFiles(t, s.env)

	// 3. Run with --explain --ctx 256: the resolver report prints, the
	//    engine starts and serves a completion.
	run := s.env.startCLI("run", "hf:testorg/tiny", "--explain", "--ctx", "256")
	endpoint := waitForEndpoint(t, s.env, run, 180*time.Second)
	out := run.stdout.String()
	if !strings.Contains(out, "llm-manager engine selection report") {
		t.Errorf("run --explain did not print the resolver report:\n%s", out)
	}
	if !strings.Contains(out, "selected engine:") {
		t.Errorf("run --explain report lacks the selected-engine section:\n%s", out)
	}
	client := s.ca.client()
	driveCompletion(t, client, endpoint, engineModelID(t, client, endpoint))

	// While running, ps shows exactly one lease.
	res = s.env.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json (running) = %d\nstderr: %s", res.code, res.stderr)
	}
	var leases []store.ProcessLease
	if err := json.Unmarshal([]byte(res.stdout), &leases); err != nil {
		t.Fatalf("parse ps --json: %v\noutput: %s", err, res.stdout)
	}
	if len(leases) != 1 {
		t.Fatalf("ps --json (running) = %d leases, want 1: %s", len(leases), res.stdout)
	}

	// 4. SIGTERM: clean shutdown, exit code 0.
	if err := run.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM run: %v", err)
	}
	code, ok := run.wait(60 * time.Second)
	if !ok {
		t.Fatal("run did not exit within 60s after SIGTERM")
	}
	if code != 0 {
		t.Fatalf("run after SIGTERM = %d, want 0\nstdout: %s\nstderr: %s", code, run.stdout.String(), run.stderr.String())
	}
	if !strings.Contains(run.stdout.String(), "engine stopped") {
		t.Errorf("run stdout lacks clean-shutdown line: %s", run.stdout.String())
	}

	// 5. ps --json is an empty array after shutdown.
	res = s.env.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json (after) = %d\nstderr: %s", res.code, res.stderr)
	}
	if strings.TrimSpace(res.stdout) != "[]" {
		t.Fatalf("ps --json (after) = %q, want []", res.stdout)
	}

	// Persisted state: engineList.json holds snapshot 1; the engine
	// inventory holds both installs.
	var engineList struct {
		Channels map[string]struct {
			LastSnapshot int `json:"last_snapshot"`
		} `json:"channels"`
	}
	if err := json.Unmarshal(readStateFile(t, s.env, "engineList.json"), &engineList); err != nil {
		t.Fatalf("parse engineList.json: %v", err)
	}
	if ch, ok := engineList.Channels["stable"]; !ok || ch.LastSnapshot != 1 {
		t.Errorf("engineList.json stable channel = %+v, want snapshot 1", engineList.Channels["stable"])
	}
	var inventory struct {
		Installs map[string]store.EngineInstall `json:"installs"`
	}
	if err := json.Unmarshal(readStateFile(t, s.env, "engineInventory.json"), &inventory); err != nil {
		t.Fatalf("parse engineInventory.json: %v", err)
	}
	if len(inventory.Installs) != 2 {
		t.Errorf("engineInventory.json holds %d installs, want 2", len(inventory.Installs))
	}
}

// readFixture reads a test fixture file.
func readFixture(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture %s: %v", path, err)
	}
	return data
}

// assertNoPartialFiles fails when any .partial file remains under the data
// or cache roots, and when the download bookkeeping directory (which holds
// the resume-identity records, deleted on commit) still holds entries.
func assertNoPartialFiles(t *testing.T, e *cliEnv) {
	t.Helper()
	var leftovers []string
	for _, root := range []string{e.paths.DataHome(), e.paths.CacheHome()} {
		err := filepath.Walk(root, func(path string, _ fs.FileInfo, err error) error {
			if err != nil {
				return nil
			}
			if strings.HasSuffix(path, ".partial") {
				leftovers = append(leftovers, path)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", root, err)
		}
	}
	if len(leftovers) > 0 {
		t.Errorf("leftover .partial files after successful pull: %v", leftovers)
	}
	// The bookkeeping directory must be empty (or absent): every commit
	// deletes its resume-identity record.
	entries, err := os.ReadDir(e.paths.DownloadsCacheDir())
	if err == nil && len(entries) > 0 {
		var names []string
		for _, ent := range entries {
			names = append(names, ent.Name())
		}
		t.Errorf("download bookkeeping dir holds %v after commit, want empty", names)
	}
}
