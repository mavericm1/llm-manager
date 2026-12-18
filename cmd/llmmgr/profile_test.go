package main

import (
	"context"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/profiles"
	"github.com/llm-manager/llm-manager/internal/store"
)

// writeFakeEngine writes an executable fake llama-server script for
// seedEngineInstall (the install record only needs a real file to hash).
func writeFakeEngine(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "llama-server")
	script := "#!/bin/sh\n# fake llama-server for profile tests\nexit 0\n"
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatalf("write fake engine: %v", err)
	}
	return path
}

// boolPtrForTest returns a pointer to b (test-only helper).
func boolPtrForTest(b bool) *bool { return &b }

// TestProfileSetListShowRm exercises the full profile lifecycle through the
// CLI: set persists a normalized profile in profiles.toml (config home,
// beside config.toml), list/show read it back, rm removes it.
func TestProfileSetListShowRm(t *testing.T) {
	app := newTestApp(t)

	// A fresh state root lists an empty JSON array (never null).
	stdout := app.Stdout.(*safeBuffer)
	if code := dispatchCLI(app, "profile", "list", "--json"); code != 0 {
		t.Fatalf("profile list --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if out := strings.TrimSpace(stdout.String()); out != "[]" {
		t.Fatalf("profile list --json = %q, want []", out)
	}
	stdout.buf.Reset()

	// set: flags after the positional (interspersed parsing), KV type in
	// upper case to verify normalization.
	code := dispatchCLI(app, "profile", "set", "fast",
		"--description", "low latency profile",
		"--ctx", "4096", "--threads", "4",
		"--gpu-layers", "-1", "--flash-attention",
		"--kv-cache-type-k", "Q8_0",
		"--extra-arg", "--mlock")
	if code != 0 {
		t.Fatalf("profile set = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := stdout.String()
	if !strings.Contains(out, "fast") || !strings.Contains(out, "fingerprint") {
		t.Fatalf("profile set output unexpected: %s", out)
	}

	// profiles.toml lives in the config home beside config.toml.
	path := profiles.DefaultPath(app.Paths.ConfigHome())
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("profiles.toml not written: %v", err)
	}

	// The persisted profile is normalized and tri-state complete.
	doc, err := profiles.LoadProfiles(path)
	if err != nil {
		t.Fatalf("load profiles: %v", err)
	}
	p, ok := doc["fast"]
	if !ok {
		t.Fatalf("profile fast not persisted: %v", doc)
	}
	if p.Description != "low latency profile" {
		t.Errorf("description = %q", p.Description)
	}
	if p.Options.ContextSize != 4096 || p.Options.Threads != 4 {
		t.Errorf("options = %+v", p.Options)
	}
	if p.Options.KVCacheTypeK != "q8_0" {
		t.Errorf("KV type not normalized: %q", p.Options.KVCacheTypeK)
	}
	if p.Options.GPULayers == nil || *p.Options.GPULayers != -1 {
		t.Errorf("gpu_layers = %v, want -1", p.Options.GPULayers)
	}
	if p.Options.FlashAttention == nil || !*p.Options.FlashAttention {
		t.Errorf("flash_attention = %v, want true", p.Options.FlashAttention)
	}
	if len(p.Options.ExtraArgs) != 1 || p.Options.ExtraArgs[0] != "--mlock" {
		t.Errorf("extra_args = %v", p.Options.ExtraArgs)
	}
	if p.UpdatedAt == "" {
		t.Error("updated_at not stamped")
	}

	// list shows the profile.
	stdout.buf.Reset()
	if code := dispatchCLI(app, "profile", "list"); code != 0 {
		t.Fatalf("profile list = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if out := stdout.String(); !strings.Contains(out, "fast") || !strings.Contains(out, "low latency profile") {
		t.Fatalf("profile list output unexpected:\n%s", out)
	}

	// show prints the full record including the fingerprint.
	stdout.buf.Reset()
	if code := dispatchCLI(app, "profile", "show", "fast"); code != 0 {
		t.Fatalf("profile show = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out = stdout.String()
	for _, want := range []string{"fast", "fingerprint:", "context_size", "4096", "gpu_layers", "-1", "q8_0", "--mlock"} {
		if !strings.Contains(out, want) {
			t.Fatalf("profile show missing %q:\n%s", want, out)
		}
	}

	// show of an unknown profile fails.
	if code := dispatchCLI(app, "profile", "show", "nope"); code == 0 {
		t.Fatal("profile show of unknown name = 0, want non-zero")
	}

	// rm removes it.
	stdout.buf.Reset()
	if code := dispatchCLI(app, "profile", "rm", "fast"); code != 0 {
		t.Fatalf("profile rm = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, err = profiles.LoadProfiles(path)
	if err != nil {
		t.Fatalf("load profiles after rm: %v", err)
	}
	if len(doc) != 0 {
		t.Fatalf("profile still present after rm: %v", doc)
	}
	// rm of an unknown profile fails.
	if code := dispatchCLI(app, "profile", "rm", "nope"); code == 0 {
		t.Fatal("profile rm of unknown name = 0, want non-zero")
	}
}

// TestProfileSetReplaceSemantics verifies `profile set` REPLACES the whole
// profile: flags not passed reset to engine defaults.
func TestProfileSetReplaceSemantics(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "profile", "set", "p", "--ctx", "8192", "--kv-cache-type-k", "q8_0"); code != 0 {
		t.Fatalf("profile set = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	// Second set without --ctx/--kv flags: everything else resets.
	if code := dispatchCLI(app, "profile", "set", "p", "--threads", "2"); code != 0 {
		t.Fatalf("profile set (replace) = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, err := profiles.LoadProfiles(profilesPath(app))
	if err != nil {
		t.Fatalf("load profiles: %v", err)
	}
	p := doc["p"]
	if p.Options.ContextSize != 0 || p.Options.KVCacheTypeK != "" {
		t.Errorf("replace semantics violated: %+v", p.Options)
	}
	if p.Options.Threads != 2 {
		t.Errorf("threads = %d, want 2", p.Options.Threads)
	}
}

// TestProfileSetRejectsInvalidInput verifies name and option validation.
func TestProfileSetRejectsInvalidInput(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "profile", "set", "bad name"); code == 0 {
		t.Fatal("profile set with an invalid name = 0, want non-zero")
	}
	if code := dispatchCLI(app, "profile", "set", "p", "--kv-cache-type-k", "q9_9"); code == 0 {
		t.Fatal("profile set with an unknown KV type = 0, want non-zero")
	}
	if code := dispatchCLI(app, "profile", "set", "p", "--ctx", "-5"); code == 0 {
		t.Fatal("profile set with a negative context size = 0, want non-zero")
	}
	if code := dispatchCLI(app, "profile", "set"); code != 2 {
		t.Fatalf("profile set without a name = %d, want 2 (usage)", code)
	}
}

// TestRunProfileNotFound verifies `run --profile <unknown>` fails loudly
// before any engine resolution.
func TestRunProfileNotFound(t *testing.T) {
	app := newTestApp(t)
	seedHubModelSet(t, app, "testorg", "stories", testCommit40, "f32", realModelFixture(t))
	code := dispatchCLI(app, "run", "hf:testorg/stories:f32",
		"--profile", "nope", "--engine-bin", "/nonexistent/engine")
	if code != 1 {
		t.Fatalf("run --profile nope = %d, want 1; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "nope") {
		t.Fatalf("expected the profile name in the error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestResolveRuntimeOptionsPrecedence verifies the merge precedence: the
// named profile is the lower layer and explicit CLI flags always override
// it (ARCHITECTURE.md §3).
func TestResolveRuntimeOptionsPrecedence(t *testing.T) {
	app := newTestApp(t)
	doc := map[string]profiles.Profile{}
	if err := profiles.Set(doc, profiles.Profile{
		Name: "fast",
		Options: adapters.RuntimeOptions{
			ContextSize:   4096,
			Threads:       4,
			KVCacheTypeK:  "q8_0",
			FlashAttention: boolPtrForTest(true),
			ExtraArgs:     []string{"--mlock"},
		},
	}); err != nil {
		t.Fatalf("seed profile: %v", err)
	}
	if err := profiles.SaveProfiles(profilesPath(app), doc); err != nil {
		t.Fatalf("save profiles: %v", err)
	}

	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	rt := registerRuntimeFlags(fs)
	if _, err := parseInterspersed(fs, []string{"--ctx", "8192", "--extra-arg", "--verbose"}); err != nil {
		t.Fatalf("parse flags: %v", err)
	}
	opts, err := resolveRuntimeOptions(app, "fast", rt)
	if err != nil {
		t.Fatalf("resolveRuntimeOptions: %v", err)
	}
	if opts.ContextSize != 8192 {
		t.Errorf("ContextSize = %d, want 8192 (CLI overrides profile)", opts.ContextSize)
	}
	if opts.Threads != 4 {
		t.Errorf("Threads = %d, want 4 (profile preserved)", opts.Threads)
	}
	if opts.KVCacheTypeK != "q8_0" {
		t.Errorf("KVCacheTypeK = %q, want q8_0 (profile preserved)", opts.KVCacheTypeK)
	}
	if opts.FlashAttention == nil || !*opts.FlashAttention {
		t.Errorf("FlashAttention = %v, want true (profile preserved)", opts.FlashAttention)
	}
	if strings.Join(opts.ExtraArgs, ",") != "--mlock,--verbose" {
		t.Errorf("ExtraArgs = %v, want [--mlock --verbose] in precedence order", opts.ExtraArgs)
	}

	// Without --profile the CLI flags alone are used.
	opts, err = resolveRuntimeOptions(app, "", rt)
	if err != nil {
		t.Fatalf("resolveRuntimeOptions (no profile): %v", err)
	}
	if opts.ContextSize != 8192 || opts.Threads != 0 || opts.KVCacheTypeK != "" {
		t.Errorf("CLI-only options = %+v", opts)
	}
}

// TestCatalogAddProfilePersistAndServe verifies the full 2A chain: a catalog
// entry registered with --profile persists the normalized runtime options
// (plus the fingerprint metadata key) in downloadableModels.json, and serve
// provisions the entry with them — including the pre-spawn capability
// checks (the quantized-KV block-size catch).
func TestCatalogAddProfilePersistAndServe(t *testing.T) {
	app := newTestApp(t)
	t.Setenv("LLMMGR_API_KEY", "")
	t.Setenv("LLMGR_ROUTER_API_KEY", "")

	seedHubModelSet(t, app, "testorg", "stories", testCommit40, "f32", realModelFixture(t))
	seedEngineInstall(t, app, writeFakeEngine(t))

	// Profile 1: context above the seeded trained length (512) — a warning,
	// never fatal.
	if code := dispatchCLI(app, "profile", "set", "ctxwarn", "--ctx", "4096"); code != 0 {
		t.Fatalf("profile set = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	// Profile 2: quantized KV cache — fatal for a model whose head
	// dimension is not divisible by 32 (set below).
	if code := dispatchCLI(app, "profile", "set", "kvq", "--kv-cache-type-k", "q8_0"); code != 0 {
		t.Fatalf("profile set kvq = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	if code := dispatchCLI(app, "catalog", "add", "--quant", "f32", "--profile", "ctxwarn", "stories:ctxwarn", "hf:testorg/stories"); code != 0 {
		t.Fatalf("catalog add ctxwarn = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if code := dispatchCLI(app, "catalog", "add", "--quant", "f32", "--profile", "kvq", "stories:kvq", "hf:testorg/stories"); code != 0 {
		t.Fatalf("catalog add kvq = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}

	// The runtime options (plus fingerprint) are persisted.
	doc, err := app.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	m := doc.Models["stories:ctxwarn"]
	if m.RuntimeOptions == nil {
		t.Fatal("runtime_options not persisted for stories:ctxwarn")
	}
	if v, ok := m.RuntimeOptions["context_size"].(float64); !ok || v != 4096 {
		t.Errorf("persisted context_size = %v, want 4096", m.RuntimeOptions["context_size"])
	}
	wantFP := profiles.Fingerprint(adapters.RuntimeOptions{ContextSize: 4096})
	if fp, ok := m.RuntimeOptions["profile_fingerprint"].(string); !ok || fp != wantFP {
		t.Errorf("persisted fingerprint = %v, want %s", m.RuntimeOptions["profile_fingerprint"], wantFP)
	}
	// An entry added WITHOUT a profile keeps runtime_options nil.
	if code := dispatchCLI(app, "catalog", "add", "--quant", "f32", "stories:plain", "hf:testorg/stories"); code != 0 {
		t.Fatalf("catalog add plain = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if doc2, _ := app.Stores().DownloadableModels().Read(context.Background()); doc2.Models["stories:plain"].RuntimeOptions != nil {
		t.Errorf("runtime_options persisted without runtime intent: %v", doc2.Models["stories:plain"].RuntimeOptions)
	}

	// Serve: the ctxwarn entry provisions with a warning; the kvq entry
	// stays unprovisioned because the model's head dimension blocks the
	// quantized KV cache.
	//
	// First make the seeded model report head_dim=8 (the stories260K
	// case): dim 64 / 8 heads.
	err = app.Stores().ModelInventory().Update(context.Background(), func(inv *store.ModelInventoryDoc) error {
		for digest, set := range inv.Sets {
			set.Metadata.HeadDim = 8
			inv.Sets[digest] = set
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed head_dim: %v", err)
	}

	startServe(t, app, "--host", "127.0.0.1", "--port", "0")
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "catalog stories:ctxwarn: provisioned") {
		t.Fatalf("ctxwarn entry not provisioned:\n%s", out)
	}
	if !strings.Contains(out, "context size 4096 exceeds the model's trained context length 512") {
		t.Fatalf("context-length warning missing:\n%s", out)
	}
	if !strings.Contains(out, "catalog stories:kvq: missing") {
		t.Fatalf("kvq entry should stay unprovisioned:\n%s", out)
	}
	if !strings.Contains(out, "head_dim=8") || !strings.Contains(out, "f16") {
		t.Fatalf("block-size rejection missing:\n%s", out)
	}
}

// TestEngineInstallColdRefresh verifies the 2A polish: a cold store with a
// configured registry and trusted keys bootstraps the index through
// pickFamilyArtifact (exactly like run does) instead of failing with
// "channel lists no artifacts".
func TestEngineInstallColdRefresh(t *testing.T) {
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
	app.Pubkeys = []string{filepath.Join("..", "..", "testdata", "registry", "test-signing.pub")}

	// Cold store: no channel state at all. pickFamilyArtifact must refresh
	// once and return the single llama.cpp/cpu-generic artifact.
	artifact, err := pickFamilyArtifact(context.Background(), app, "llama.cpp", "cpu-generic", "")
	if err != nil {
		t.Fatalf("cold pickFamilyArtifact = %v (want a cold bootstrap)", err)
	}
	if artifact.Name != "llama.cpp" || artifact.Variant != "cpu-generic" || artifact.UpstreamVersion != "b13449" {
		t.Fatalf("selected artifact = %+v", artifact)
	}

	// The refresh persisted the signed snapshot.
	listDoc, err := app.Stores().EngineList().Read(context.Background())
	if err != nil {
		t.Fatalf("read engineList: %v", err)
	}
	ch, ok := listDoc.Channels[store.ChannelStable]
	if !ok || ch.LastSnapshot != 1 || len(ch.Artifacts) != 4 {
		t.Fatalf("stable channel not bootstrapped: %+v", listDoc.Channels)
	}
}

// TestEngineInstallColdWithoutRegistry verifies the degraded path: a cold
// store without a registry URL or trusted keys keeps the original
// "lists no artifacts" error (no refresh is attempted).
func TestEngineInstallColdWithoutRegistry(t *testing.T) {
	app := newTestApp(t)
	_, err := pickFamilyArtifact(context.Background(), app, "llama.cpp", "cpu-generic", "")
	if err == nil {
		t.Fatal("cold pickFamilyArtifact without a registry = nil, want an error")
	}
	if !strings.Contains(err.Error(), "lists no artifacts") {
		t.Fatalf("unexpected error: %v", err)
	}
}