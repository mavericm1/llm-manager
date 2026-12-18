package acceptance

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/store"
)

// TestAcceptanceS3TamperAndRevocation covers the frozen trust boundaries:
//
//	(a) a tampered snapshot fails `engine update` with the signature-invalid
//	    class and leaves engineList.json byte-identical;
//	(b) a tampered .tar.zst fails `engine install` at SHA-256 verification
//	    and leaves engineInventory.json untouched;
//	(c) a snapshot revoking the installed+pinned engine records the
//	    revocation and the next `run` refuses to launch it.
func TestAcceptanceS3TamperAndRevocation(t *testing.T) {
	t.Run("tampered snapshot fails engine update", testS3TamperedSnapshot)
	t.Run("tampered archive fails engine install", testS3TamperedArchive)
	t.Run("revocation recorded and run refuses", testS3Revocation)
}

// testS3TamperedSnapshot: accept snapshot 1, then serve tampered snapshot
// bytes under the original signature: the refresh must fail and the
// persisted engineList.json must not change by a single byte.
func testS3TamperedSnapshot(t *testing.T) {
	s := newScenarioEnv(t)
	engineBin := readFixture(t, engineBinary())
	archive := buildEngineArchive(t, engineBin, "cpu-generic")
	artifact := makeRegistryArtifact("cpu-generic", nil, archive, engineBin,
		"/stable/artifacts/generic.tar.zst", s.env.regURL)
	s.reg.setArchive("/stable/artifacts/generic.tar.zst", archive)
	s.reg.publishSnapshot(t, 1, []store.RegistryArtifact{artifact}, nil)

	// Bootstrap the channel state with the valid snapshot.
	res := s.env.runCLI(t, 60*time.Second, "engine", "update",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine update (valid snapshot 1) = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	before, err := os.ReadFile(s.env.paths.EngineListPath())
	if err != nil {
		t.Fatalf("read engineList.json after bootstrap: %v", err)
	}

	// Tamper: the served snapshot bytes change; the signature does not.
	s.reg.tamperSnapshot()
	res = s.env.runCLI(t, 60*time.Second, "engine", "update",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code == 0 {
		t.Fatalf("engine update accepted a TAMPERED snapshot; stdout: %s", res.stdout)
	}
	if !strings.Contains(res.stderr, "signature") {
		t.Errorf("tampered-snapshot failure does not mention the signature class:\n%s", res.stderr)
	}
	after, err := os.ReadFile(s.env.paths.EngineListPath())
	if err != nil {
		t.Fatalf("read engineList.json after tampered update: %v", err)
	}
	if !bytes.Equal(before, after) {
		t.Error("engineList.json changed after a failed (tampered) refresh")
	}
}

// testS3TamperedArchive: the snapshot is validly signed but the served
// archive bytes are corrupted: the install must fail SHA-256 verification
// and engineInventory.json must stay untouched.
func testS3TamperedArchive(t *testing.T) {
	s := newScenarioEnv(t)
	engineBin := readFixture(t, engineBinary())
	archivePath := "/stable/artifacts/generic.tar.zst"
	archive := buildEngineArchive(t, engineBin, "cpu-generic")
	artifact := makeRegistryArtifact("cpu-generic", nil, archive, engineBin, archivePath, s.env.regURL)
	s.reg.setArchive(archivePath, archive)
	s.reg.publishSnapshot(t, 1, []store.RegistryArtifact{artifact}, nil)

	// Baseline: engineInventory.json does not exist on a cold store.
	if _, err := os.Stat(s.env.paths.EngineInventoryPath()); !os.IsNotExist(err) {
		t.Fatalf("expected no engineInventory.json on a cold store, stat err = %v", err)
	}

	// Bootstrap the channel index, then corrupt the served archive (the
	// signed digest still describes the original bytes).
	res := s.env.runCLI(t, 60*time.Second, "engine", "update",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine update (bootstrap) = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	s.reg.tamperArchive(archivePath)
	res = s.env.runCLI(t, 120*time.Second, "engine", "install", "llama.cpp/cpu-generic",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code == 0 {
		t.Fatalf("engine install accepted a TAMPERED archive; stdout: %s", res.stdout)
	}
	if !strings.Contains(res.stderr, "digest mismatch") {
		t.Errorf("tampered-archive failure does not mention the digest mismatch:\n%s", res.stderr)
	}
	if _, err := os.Stat(s.env.paths.EngineInventoryPath()); !os.IsNotExist(err) {
		t.Errorf("engineInventory.json exists after a failed install (stat err = %v)", err)
	}
	// No engine install directory survived either.
	if _, err := os.Stat(s.env.paths.EnginesDir()); !os.IsNotExist(err) {
		t.Errorf("engines/ directory exists after a failed install")
	}
}

// testS3Revocation: install the engine through the registry, pin it, then
// publish a revoking snapshot. `engine update` records the revocation in
// engineList.json; the next `run` refuses to launch the revoked engine.
func testS3Revocation(t *testing.T) {
	s := newScenarioEnv(t)
	engineBin := readFixture(t, engineBinary())
	archivePath := "/stable/artifacts/generic.tar.zst"
	archive := buildEngineArchive(t, engineBin, "cpu-generic")
	artifact := makeRegistryArtifact("cpu-generic", nil, archive, engineBin, archivePath, s.env.regURL)
	s.reg.setArchive(archivePath, archive)
	s.reg.publishSnapshot(t, 1, []store.RegistryArtifact{artifact}, nil)

	// Bootstrap the channel index, install through the verified registry
	// flow and pin the digest.
	res := s.env.runCLI(t, 60*time.Second, "engine", "update",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine update (bootstrap) = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	res = s.env.runCLI(t, 120*time.Second, "engine", "install", "llama.cpp/cpu-generic",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine install = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}
	res = s.env.runCLI(t, 30*time.Second, "engine", "pin", "llama.cpp", "cpu-generic", artifact.SHA256)
	if res.code != 0 {
		t.Fatalf("engine pin = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}

	// Seed the model set so `run` has a workload to resolve.
	s.hub.addModel("testorg", "tiny", hubFile{Path: "stories260K-f32.gguf", Content: readFixture(t, modelFixture(t))})
	seedHubModelSet(t, s.env, "testorg", "tiny", "0123456789abcdef0123456789abcdef01234567", "f32", modelFixture(t))

	// Snapshot 2 revokes the installed artifact digest.
	s.reg.publishSnapshot(t, 2, []store.RegistryArtifact{artifact}, []string{artifact.SHA256})
	res = s.env.runCLI(t, 60*time.Second, "engine", "update",
		"--registry-url", s.env.regURL, "--pubkey", s.env.pubkeyF)
	if res.code != 0 {
		t.Fatalf("engine update (revoking snapshot 2) = %d\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}

	// The revocation is recorded in the persisted channel state.
	var engineList struct {
		Channels map[string]store.ChannelState `json:"channels"`
	}
	if err := json.Unmarshal(readStateFile(t, s.env, "engineList.json"), &engineList); err != nil {
		t.Fatalf("parse engineList.json: %v", err)
	}
	ch, ok := engineList.Channels["stable"]
	if !ok {
		t.Fatal("engineList.json has no stable channel")
	}
	if ch.LastSnapshot != 2 {
		t.Errorf("stable channel last_snapshot = %d, want 2", ch.LastSnapshot)
	}
	var revoked bool
	for _, d := range ch.KnownRevokedSHA256 {
		if d == artifact.SHA256 {
			revoked = true
		}
	}
	if !revoked {
		t.Errorf("known_revoked_sha256 = %v, want it to contain %s", ch.KnownRevokedSHA256, artifact.SHA256)
	}

	// The next run refuses: the resolver re-checks revocations even for
	// installed and pinned engines.
	res = s.env.runCLI(t, 60*time.Second, "run", "hf:testorg/tiny")
	if res.code == 0 {
		t.Fatalf("run launched a REVOKED engine; stdout: %s", res.stdout)
	}
	if !strings.Contains(res.stderr, "revoked") {
		t.Errorf("run refusal does not mention revocation:\n%s", res.stderr)
	}
	// Nothing launched: no leases.
	res = s.env.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json = %d\nstderr: %s", res.code, res.stderr)
	}
	if strings.TrimSpace(res.stdout) != "[]" {
		t.Errorf("ps --json after refused run = %q, want []", res.stdout)
	}
}
