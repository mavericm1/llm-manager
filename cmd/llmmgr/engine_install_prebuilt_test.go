package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment: `llmmgr engine install-prebuilt` e2e.
// Every install runs OFFLINE from a local --asset file.
// ---------------------------------------------------------------------------

const prebuiltCLITestCommit = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"

// writePrebuiltCLIRecipe writes a mode = "prebuilt" recipe directory
// (source.toml + <variant>.toml) plus the pinned upstream asset file and
// returns the variant TOML path, the asset path and the executable body.
func writePrebuiltCLIRecipe(t *testing.T) (recipePath, assetPath string, execBody []byte) {
	t.Helper()
	dir := t.TempDir()

	execBody = []byte("#!/bin/sh\n# fake upstream llama-server (CLI e2e)\nexit 0\n")
	var tarBuf bytes.Buffer
	tw := tar.NewWriter(&tarBuf)
	hdr := &tar.Header{Name: "llama-b13449/bin/llama-server", Mode: 0o755, Typeflag: tar.TypeReg, Size: int64(len(execBody))}
	if err := tw.WriteHeader(hdr); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(execBody); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	var gzBuf bytes.Buffer
	zw := gzip.NewWriter(&gzBuf)
	if _, err := zw.Write(tarBuf.Bytes()); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	asset := gzBuf.Bytes()
	archiveSHA := sha256Bytes(asset)

	assetPath = filepath.Join(dir, "llama-b13449-bin-ubuntu-vulkan-x64.tar.gz")
	if err := os.WriteFile(assetPath, asset, 0o644); err != nil {
		t.Fatal(err)
	}

	sourceTOML := "schema = 1\nname = \"llama.cpp\"\n\n[source]\nrepo = \"https://github.com/ggml-org/llama.cpp.git\"\ncommit = \"" + prebuiltCLITestCommit + "\"\nupstream_version = \"b13449\"\nsubmodules = []\ndep = []\n"
	if err := os.WriteFile(filepath.Join(dir, "source.toml"), []byte(sourceTOML), 0o644); err != nil {
		t.Fatal(err)
	}

	variantTOML := "revision = 1\nvariant = \"prebuilt-upstream-llama-vulkan\"\nmode = \"prebuilt\"\n\n" +
		"[prebuilt]\nurls = [\"https://github.com/ggml-org/llama.cpp/releases/download/b13449/llama-b13449-bin-ubuntu-vulkan-x64.tar.gz\"]\nsha256 = \"" + archiveSHA + "\"\narchive_format = \"tar.gz\"\nexecutable_path = \"llama-b13449/bin/llama-server\"\n\n" +
		"[compatibility]\nos = \"linux\"\narch = \"x86_64\"\nbackend = \"vulkan\"\ncpu_features = []\nlinkage = \"prebuilt-upstream\"\nformats = [\"gguf\"]\nglibc_min = \"2.35\"\n\n" +
		"[compatibility.vulkan]\nmin_api_version = \"1.2.0\"\nloader_discovery = \"linked\"\n\n" +
		"[package]\nexecutable = \"llama-server\"\nadapter = \"llama-server\"\nadapter_version = 1\nlicense_files = []\nupstream_license = \"https://github.com/ggml-org/llama.cpp/blob/b13449/LICENSE\"\n"
	recipePath = filepath.Join(dir, "prebuilt-upstream-llama-vulkan.toml")
	if err := os.WriteFile(recipePath, []byte(variantTOML), 0o644); err != nil {
		t.Fatal(err)
	}
	return recipePath, assetPath, execBody
}

// TestEngineInstallPrebuiltE2E installs a prebuilt recipe through the CLI
// and verifies the human output, the persisted record, engine list and the
// --json surface.
func TestEngineInstallPrebuiltE2E(t *testing.T) {
	app := newTestApp(t)
	recipePath, assetPath, execBody := writePrebuiltCLIRecipe(t)

	code := dispatchCLI(app, "engine", "install-prebuilt", recipePath, "--asset", assetPath, "--no-nixos-patch")
	if code != 0 {
		t.Fatalf("engine install-prebuilt = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "installed prebuilt") || !strings.Contains(out, "prebuilt-upstream") {
		t.Fatalf("install-prebuilt output unexpected: %s", out)
	}
	if !strings.Contains(out, "active") {
		t.Fatalf("first install must activate: %s", out)
	}

	// Persisted record: origin, nested executable path, executable content.
	doc, err := app.Stores().EngineInventory().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(doc.Installs) != 1 {
		t.Fatalf("installs = %d, want 1", len(doc.Installs))
	}
	for _, install := range doc.Installs {
		if install.Origin != "prebuilt-upstream" {
			t.Errorf("origin = %q, want prebuilt-upstream", install.Origin)
		}
		if install.ExecutablePath != "llama-b13449/bin/llama-server" {
			t.Errorf("executable_path = %q", install.ExecutablePath)
		}
		got, rerr := os.ReadFile(filepath.Join(install.InstallDir, "llama-b13449", "bin", "llama-server"))
		if rerr != nil || !bytes.Equal(got, execBody) {
			t.Errorf("installed executable: %q, %v", got, rerr)
		}
		if ptr := doc.Pointers["llama.cpp/prebuilt-upstream-llama-vulkan"]; ptr.ActiveDigest != install.Digest {
			t.Errorf("first install must activate: %+v", ptr)
		}
	}

	// engine list shows the prebuilt-upstream origin.
	list := engineListOutput(t, app)
	if !strings.Contains(list, "prebuilt-upstream") {
		t.Fatalf("engine list missing the prebuilt-upstream origin:\n%s", list)
	}

	// --json: the idempotent re-install reports the same digest as JSON.
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "engine", "install-prebuilt", recipePath, "--asset", assetPath, "--no-nixos-patch", "--json")
	if code != 0 {
		t.Fatalf("engine install-prebuilt --json = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var row engineInstallPrebuiltJSON
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &row); err != nil {
		t.Fatalf("parse JSON output %q: %v", app.Stdout.(*safeBuffer).String(), err)
	}
	if row.Origin != "prebuilt-upstream" || row.Name != "llama.cpp" || row.Variant != "prebuilt-upstream-llama-vulkan" ||
		row.Version != "b13449-r1" || !row.Activated {
		t.Errorf("JSON row = %+v", row)
	}
}

// TestEngineInstallPrebuiltDigestMismatch verifies a tampered --asset file
// is refused loudly.
func TestEngineInstallPrebuiltDigestMismatch(t *testing.T) {
	app := newTestApp(t)
	recipePath, assetPath, _ := writePrebuiltCLIRecipe(t)
	if err := os.WriteFile(assetPath, []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	code := dispatchCLI(app, "engine", "install-prebuilt", recipePath, "--asset", assetPath, "--no-nixos-patch")
	if code == 0 {
		t.Fatalf("tampered asset install = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "digest mismatch") {
		t.Fatalf("expected a digest-mismatch error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestEngineInstallPrebuiltUsage verifies the argument contract.
func TestEngineInstallPrebuiltUsage(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "engine", "install-prebuilt"); code == 0 {
		t.Fatal("missing recipe argument = 0, want non-zero")
	}
	recipePath, assetPath, _ := writePrebuiltCLIRecipe(t)
	if code := dispatchCLI(app, "engine", "install-prebuilt", recipePath, assetPath); code == 0 {
		t.Fatal("positional asset argument = 0, want non-zero (assets need --asset)")
	}
	if code := dispatchCLI(app, "engine", "install-prebuilt", "/nonexistent/recipe.toml"); code == 0 {
		t.Fatal("missing recipe file = 0, want non-zero")
	}
}
