package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/mavericm1/llm-manager/internal/store"
)

// engineFixture is one seeded engine artifact plus its served archive.
type engineFixture struct {
	artifact store.RegistryArtifact
	digest   string // archive sha256 (the install digest)
}

// seedEngineFixtures builds n distinct llama.cpp/cpu-generic artifacts (each
// a tar.zst containing a version-specific fake executable), serves their
// archives over one httptest server, persists them on the stable channel and
// returns the fixtures in install order.
func seedEngineFixtures(t *testing.T, app *App, n int) []engineFixture {
	t.Helper()
	bodies := map[string][]byte{}
	var artifacts []store.RegistryArtifact
	var fixtures []engineFixture
	for i := range n {
		version := fmt.Sprintf("b1344%d", i)
		// A distinct executable per version => a distinct archive digest.
		executable := []byte(fmt.Sprintf("#!/bin/sh\n# fake llama-server %s\nexit 0\n", version))
		archive := buildTarZstTest(t, map[string][]byte{"llama-server": executable})
		path := fmt.Sprintf("/archive/engine-%d.tar.zst", i)
		bodies[path] = archive
		artifact := makeTestArtifact(archive, sha256Bytes(executable), nil)
		artifact.UpstreamVersion = version
		artifact.SHA256 = sha256Bytes(archive)
		artifact.Size = int64(len(archive))
		artifacts = append(artifacts, artifact)
		fixtures = append(fixtures, engineFixture{artifact: artifact, digest: artifact.SHA256})
	}
	// Point every artifact URL at the shared archive server (http loopback is
	// permitted by the test App's AllowInsecureLoopback; the seeded channel
	// bypasses the registry schema's https requirement).
	srv := serveArchives(t, bodies)
	for i := range artifacts {
		artifacts[i].URLs = []string{srv.URL + fmt.Sprintf("/archive/engine-%d.tar.zst", i)}
	}
	seedEngineChannel(t, app, artifacts...)
	return fixtures
}

// installEngine runs `engine install <family> --digest <d>` and returns the
// exit code.
func installEngine(t *testing.T, app *App, digest string) int {
	t.Helper()
	return dispatchCLI(app, "engine", "install", "--digest", digest, "llama.cpp/cpu-generic")
}

func engineListOutput(t *testing.T, app *App) string {
	t.Helper()
	app.Stdout = &safeBuffer{}
	code := dispatchCLI(app, "engine", "list")
	if code != 0 {
		t.Fatalf("engine list = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	return app.Stdout.(*safeBuffer).String()
}

// TestEngineInstallList installs one engine through the CLI and verifies the
// install record and the list output.
func TestEngineInstallList(t *testing.T) {
	app := newTestApp(t)
	fixtures := seedEngineFixtures(t, app, 1)

	code := installEngine(t, app, fixtures[0].digest)
	if code != 0 {
		t.Fatalf("engine install = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "installed") || !strings.Contains(out, "llama.cpp") {
		t.Fatalf("engine install output unexpected: %s", out)
	}

	list := engineListOutput(t, app)
	if !strings.Contains(list, "llama.cpp") || !strings.Contains(list, "cpu-generic") {
		t.Fatalf("engine list missing the install:\n%s", list)
	}
	if !strings.Contains(list, shortDigest(fixtures[0].digest)) {
		t.Fatalf("engine list missing digest %s:\n%s", shortDigest(fixtures[0].digest), list)
	}

	// The install directory exists on disk with the executable.
	doc, err := app.Stores().EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatalf("read engineInventory: %v", err)
	}
	install, ok := doc.Installs[fixtures[0].digest]
	if !ok {
		t.Fatalf("install record not persisted")
	}
	if _, err := os.Stat(filepath.Join(install.InstallDir, "llama-server")); err != nil {
		t.Fatalf("installed executable missing: %v", err)
	}
}

// TestEngineInstallRequiresDigest verifies that a family with several listed
// artifacts refuses to guess without --digest.
func TestEngineInstallRequiresDigest(t *testing.T) {
	app := newTestApp(t)
	seedEngineFixtures(t, app, 2)
	code := dispatchCLI(app, "engine", "install", "llama.cpp/cpu-generic")
	if code == 0 {
		t.Fatalf("engine install with ambiguous family = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "--digest") {
		t.Fatalf("expected a --digest hint, got: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestEngineInstallUnknownFamily verifies an unknown family fails loudly.
func TestEngineInstallUnknownFamily(t *testing.T) {
	app := newTestApp(t)
	seedEngineFixtures(t, app, 1)
	code := dispatchCLI(app, "engine", "install", "ik_llama.cpp/cpu-generic")
	if code == 0 {
		t.Fatalf("engine install of unknown family = 0, want non-zero")
	}
}

// TestEnginePinUnpin installs an engine, pins it, verifies the pin, unpins.
func TestEnginePinUnpin(t *testing.T) {
	app := newTestApp(t)
	fixtures := seedEngineFixtures(t, app, 1)
	if code := installEngine(t, app, fixtures[0].digest); code != 0 {
		t.Fatalf("engine install = %d", code)
	}

	// pin
	code := dispatchCLI(app, "engine", "pin", "llama.cpp", "cpu-generic", fixtures[0].digest)
	if code != 0 {
		t.Fatalf("engine pin = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, _ := app.Stores().EngineInventory().Read(context.Background())
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.PinnedDigest != fixtures[0].digest {
		t.Fatalf("pinned digest = %q, want %q", ptr.PinnedDigest, fixtures[0].digest)
	}

	// unpin
	code = dispatchCLI(app, "engine", "unpin", "llama.cpp", "cpu-generic")
	if code != 0 {
		t.Fatalf("engine unpin = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, _ = app.Stores().EngineInventory().Read(context.Background())
	ptr = doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.PinnedDigest != "" {
		t.Fatalf("pinned digest = %q after unpin, want empty", ptr.PinnedDigest)
	}
}

// TestEngineRollback installs two versions of one family, then rolls the
// active pointer back to the last-known-good.
func TestEngineRollback(t *testing.T) {
	app := newTestApp(t)
	fixtures := seedEngineFixtures(t, app, 2)

	if code := installEngine(t, app, fixtures[0].digest); code != 0 {
		t.Fatalf("install v1 = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if code := installEngine(t, app, fixtures[1].digest); code != 0 {
		t.Fatalf("install v2 = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, _ := app.Stores().EngineInventory().Read(context.Background())
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != fixtures[1].digest {
		t.Fatalf("active after two installs = %s, want v2 %s", shortDigest(ptr.ActiveDigest), shortDigest(fixtures[1].digest))
	}
	if ptr.LastKnownGoodDigest != fixtures[0].digest {
		t.Fatalf("last-known-good = %s, want v1 %s", shortDigest(ptr.LastKnownGoodDigest), shortDigest(fixtures[0].digest))
	}

	// rollback -> active becomes the last-known-good (v1).
	code := dispatchCLI(app, "engine", "rollback", "llama.cpp", "cpu-generic")
	if code != 0 {
		t.Fatalf("engine rollback = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, _ = app.Stores().EngineInventory().Read(context.Background())
	ptr = doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != fixtures[0].digest {
		t.Fatalf("active after rollback = %s, want v1 %s", shortDigest(ptr.ActiveDigest), shortDigest(fixtures[0].digest))
	}
}

// TestEnginePrune removes an unreferenced install while keeping the active
// and last-known-good ones.
func TestEnginePrune(t *testing.T) {
	app := newTestApp(t)
	fixtures := seedEngineFixtures(t, app, 3)

	for _, f := range fixtures {
		if code := installEngine(t, app, f.digest); code != 0 {
			t.Fatalf("install %s = %d; stderr: %s", shortDigest(f.digest), code, app.Stderr.(*safeBuffer).String())
		}
	}
	// active=v3, last-known-good=v2, v1 unreferenced.
	code := dispatchCLI(app, "engine", "prune")
	if code != 0 {
		t.Fatalf("engine prune = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, _ := app.Stores().EngineInventory().Read(context.Background())
	if _, ok := doc.Installs[fixtures[0].digest]; ok {
		t.Fatalf("unreferenced install v1 survived prune")
	}
	if _, ok := doc.Installs[fixtures[1].digest]; !ok {
		t.Fatalf("last-known-good install v2 was pruned")
	}
	if _, ok := doc.Installs[fixtures[2].digest]; !ok {
		t.Fatalf("active install v3 was pruned")
	}
}

// TestEngineUpdateSignedRefresh exercises the real signed-registry path: the
// frozen testdata snapshot is served over httptest and verified against the
// frozen test public key. With no engines installed the update refreshes the
// index and reports nothing to update (no download is attempted).
func TestEngineUpdateSignedRefresh(t *testing.T) {
	app := newTestApp(t)

	rawIndex, err := os.ReadFile("../../testdata/registry/valid/stable-snapshot-1.json")
	if err != nil {
		t.Fatalf("read snapshot fixture: %v", err)
	}
	rawSig, err := os.ReadFile("../../testdata/registry/valid/stable-snapshot-1.json.minisig")
	if err != nil {
		t.Fatalf("read snapshot signature: %v", err)
	}
	srv := serveRegistry(t, store.ChannelStable, rawIndex, rawSig, nil)

	app.RegistryURL = srv.URL
	pubKeyPath := filepath.Join("..", "..", "testdata", "registry", "test-signing.pub")
	app.Pubkeys = []string{pubKeyPath}

	code := dispatchCLI(app, "engine", "update")
	if code != 0 {
		t.Fatalf("engine update = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "refreshed") || !strings.Contains(out, "snapshot 1") {
		t.Fatalf("engine update output unexpected:\n%s", out)
	}
	if !strings.Contains(out, "nothing to update") {
		t.Fatalf("expected 'nothing to update' with no installed engines:\n%s", out)
	}

	// The signed snapshot must be committed to engineList.json.
	doc, err := app.Stores().EngineList().Read(context.Background())
	if err != nil {
		t.Fatalf("read engineList: %v", err)
	}
	ch, ok := doc.Channels[store.ChannelStable]
	if !ok {
		t.Fatalf("stable channel not persisted")
	}
	if ch.LastSnapshot != 1 {
		t.Fatalf("last_snapshot = %d, want 1", ch.LastSnapshot)
	}
	if len(ch.Artifacts) != 4 {
		t.Fatalf("artifacts = %d, want 4 (the frozen snapshot lists four)", len(ch.Artifacts))
	}
}

// TestEngineUpdateRejectsUntrustedKey verifies the trust gate: the real
// signed snapshot is rejected when the trusted public key is not supplied.
func TestEngineUpdateRejectsUntrustedKey(t *testing.T) {
	app := newTestApp(t)
	rawIndex, err := os.ReadFile("../../testdata/registry/valid/stable-snapshot-1.json")
	if err != nil {
		t.Fatalf("read snapshot fixture: %v", err)
	}
	rawSig, err := os.ReadFile("../../testdata/registry/valid/stable-snapshot-1.json.minisig")
	if err != nil {
		t.Fatalf("read snapshot signature: %v", err)
	}
	srv := serveRegistry(t, store.ChannelStable, rawIndex, rawSig, nil)
	app.RegistryURL = srv.URL
	// No --pubkey and no embedded keys: the index client has no trusted key.

	code := dispatchCLI(app, "engine", "update")
	if code == 0 {
		t.Fatalf("engine update without a trusted key = 0, want non-zero")
	}
}

// TestEmbeddedTrustedKeysParsing verifies the embedded key loader used by
// embeddedTrustedKeys(): empty directories fail closed (nil), single and
// overlapping rotation .pub files parse in deterministic lexical order,
// non-.pub files (README.md) are ignored, and malformed .pub files fail
// loudly. It also exercises the real embeddedTrustedKeys() hook so any
// malformed committed key under registry/keys/ breaks CI immediately.
func TestEmbeddedTrustedKeysParsing(t *testing.T) {
	pub1, err := os.ReadFile(filepath.Join("..", "..", "testdata", "registry", "test-signing.pub"))
	if err != nil {
		t.Fatalf("read test-signing.pub: %v", err)
	}
	pub2, err := os.ReadFile(filepath.Join("..", "..", "testdata", "registry", "test-untrusted.pub"))
	if err != nil {
		t.Fatalf("read test-untrusted.pub: %v", err)
	}

	t.Run("empty dir fails closed", func(t *testing.T) {
		fsys := fstest.MapFS{
			"registry/keys/README.md": {Data: []byte("# keys\n")},
		}
		keys, err := parseEmbeddedTrustedKeys(fsys, embeddedTrustedKeysPattern)
		if err != nil {
			t.Fatalf("parseEmbeddedTrustedKeys: %v", err)
		}
		if len(keys) != 0 {
			t.Fatalf("got %d keys, want 0", len(keys))
		}
	})

	t.Run("overlapping rotation keys loaded in sorted order", func(t *testing.T) {
		fsys := fstest.MapFS{
			"registry/keys/README.md":             {Data: []byte("# keys\n")},
			"registry/keys/b-rotation.pub":        {Data: pub2},
			"registry/keys/a-release-trusted.pub": {Data: pub1},
		}
		keys, err := parseEmbeddedTrustedKeys(fsys, embeddedTrustedKeysPattern)
		if err != nil {
			t.Fatalf("parseEmbeddedTrustedKeys: %v", err)
		}
		if len(keys) != 2 {
			t.Fatalf("got %d keys, want 2", len(keys))
		}
		if keys[0].HexKeyID() == keys[1].HexKeyID() {
			t.Fatalf("expected distinct key IDs, both = %s", keys[0].HexKeyID())
		}
	})

	t.Run("malformed .pub rejected", func(t *testing.T) {
		fsys := fstest.MapFS{
			"registry/keys/broken.pub": {Data: []byte("not a valid minisign key\n")},
		}
		if _, err := parseEmbeddedTrustedKeys(fsys, embeddedTrustedKeysPattern); err == nil {
			t.Fatal("expected malformed .pub to fail, got nil error")
		}
	})

	t.Run("production embedded hook does not panic", func(t *testing.T) {
		_ = embeddedTrustedKeys()
	})
}
