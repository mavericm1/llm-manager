package main

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file is the workstream 3H CLI gate: `llmmgr bench import-community`
// verifies a signed community benchmark bundle (ephemeral in-test
// Minisign keypair — zero private keys committed) into the community
// cache, ResolveWorkload then cites the trusted community benchmark as
// secondary ranking evidence, and after a local benchmark is saved the
// same resolution switches to citing the matching local benchmark
// (ARCHITECTURE.md §11 Phase 3: "Local measurements outrank comparable
// trusted community results").

// ---------------------------------------------------------------------------
// Ephemeral Minisign signing helpers (legacy "Ed" direct format).
// ---------------------------------------------------------------------------

// communitySigningKeypair generates an ephemeral Ed25519 keypair for
// in-test bundle signing.
func communitySigningKeypair(t *testing.T) (ed25519.PrivateKey, index.PublicKey) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate test keypair: %v", err)
	}
	var keyID [8]byte
	if _, err := rand.Read(keyID[:]); err != nil {
		t.Fatalf("generate test key id: %v", err)
	}
	return priv, index.PublicKey{KeyID: keyID, Key: pub}
}

// signMinisignLegacyTest builds a detached Minisign signature file over
// message with an ephemeral in-test keypair.
func signMinisignLegacyTest(t *testing.T, priv ed25519.PrivateKey, key index.PublicKey, message []byte) []byte {
	t.Helper()
	signed := ed25519.Sign(priv, message)
	block := make([]byte, 0, 74)
	block = append(block, "Ed"...)
	block = append(block, key.KeyID[:]...)
	block = append(block, signed...)
	const trusted = "llmmgr community bundle"
	payload := make([]byte, 0, 64+len(trusted))
	payload = append(payload, signed...)
	payload = append(payload, trusted...)
	global := ed25519.Sign(priv, payload)
	var buf strings.Builder
	fmt.Fprintf(&buf, "untrusted comment: test community signature\n")
	buf.WriteString(base64.StdEncoding.EncodeToString(block))
	buf.WriteByte('\n')
	fmt.Fprintf(&buf, "trusted comment: %s\n", trusted)
	buf.WriteString(base64.StdEncoding.EncodeToString(global))
	buf.WriteByte('\n')
	return []byte(buf.String())
}

// communityPubKeyFileTest renders the 2-line Minisign public key file.
func communityPubKeyFileTest(t *testing.T, key index.PublicKey) []byte {
	t.Helper()
	payload := make([]byte, 0, 42)
	payload = append(payload, "Ed"...)
	payload = append(payload, key.KeyID[:]...)
	payload = append(payload, key.Key...)
	var buf strings.Builder
	fmt.Fprintf(&buf, "untrusted comment: test community key %s\n", key.HexKeyID())
	buf.WriteString(base64.StdEncoding.EncodeToString(payload))
	buf.WriteByte('\n')
	return []byte(buf.String())
}

// ---------------------------------------------------------------------------
// Install seeding for a registry artifact.
// ---------------------------------------------------------------------------

// seedInstallForArtifact records an already-installed engine for a
// registry artifact: it creates the immutable install directory, copies
// the fake binary in and writes the engineInventory install record, so
// ResolveWorkload can resolve the executable without any download.
func seedInstallForArtifact(t *testing.T, app *App, a store.RegistryArtifact, binPath string) store.EngineInstall {
	t.Helper()
	execDigest := sha256File(t, binPath)
	version := a.UpstreamVersion + "-r" + strconv.Itoa(a.RecipeRevision)
	installDir, err := app.Paths.EngineInstallDir(a.Name, a.Variant, version, a.SHA256)
	if err != nil {
		t.Fatalf("engine install dir: %v", err)
	}
	if err := os.MkdirAll(installDir, 0o755); err != nil {
		t.Fatalf("mkdir install dir: %v", err)
	}
	data, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatalf("read engine binary: %v", err)
	}
	if err := os.WriteFile(filepath.Join(installDir, a.Executable), data, 0o755); err != nil {
		t.Fatalf("write engine binary: %v", err)
	}
	install := store.EngineInstall{
		Digest:           a.SHA256,
		ExecutableSHA256: execDigest,
		Name:             a.Name,
		Variant:          a.Variant,
		Version:          version,
		UpstreamVersion:  a.UpstreamVersion,
		Commit:           a.Commit,
		RecipeRevision:   a.RecipeRevision,
		Adapter:          a.Adapter,
		AdapterVersion:   a.AdapterVersion,
		Executable:       a.Executable,
		InstallDir:       installDir,
		Origin:           store.OriginRegistry,
		Linkage:          a.Linkage,
		Backend:          a.Backend,
		InstalledAt:      time.Now().UTC().Format(time.RFC3339),
	}
	err = app.Stores().EngineInventory().Update(context.Background(), func(doc *store.EngineInventoryDoc) error {
		doc.Installs[a.SHA256] = install
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		doc.Pointers[a.Name+"/"+a.Variant] = store.EnginePointer{
			ActiveDigest:        a.SHA256,
			LastKnownGoodDigest: a.SHA256,
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineInventory: %v", err)
	}
	return install
}

// ---------------------------------------------------------------------------
// The end-to-end community → local evidence switch.
// ---------------------------------------------------------------------------

// TestCLICommunityEvidenceFlow drives the full workstream 3H loop:
// import-community caches a signed bundle, ResolveWorkload cites the
// trusted community benchmark, and after a local benchmark record is
// saved the resolution switches to citing the matching local benchmark.
func TestCLICommunityEvidenceFlow(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	ctx := context.Background()

	// Two cpu candidates: the static order prefers the feature-carrying
	// build (isaScore beats the generic baseline), so a community
	// measurement for cpu-generic must visibly change the pick. The second
	// candidate's ISA features must be VERIFIED on the current test host:
	// AVX2/FMA on x86_64, NEON on Apple Silicon (ProbeDarwinCPU verifies
	// neon via sysctl hw.optional.neon) — otherwise the candidate would be
	// rejected at compatibility stage and the re-ranking would never be
	// exercised.
	generic := makeTestArtifact([]byte("generic-archive-bytes"), sha256Bytes([]byte("generic-exe")), []string{"https://example.invalid/generic.tar.zst"})
	avx2 := makeTestArtifact([]byte("avx2-archive-bytes"), sha256Bytes([]byte("avx2-exe")), []string{"https://example.invalid/avx2.tar.zst"})
	avx2.Variant = "cpu-avx2"
	if runtime.GOARCH == "arm64" {
		avx2.CPUFeatures = []string{"neon"}
	} else {
		avx2.CPUFeatures = []string{"avx2", "fma"}
	}
	seedEngineChannel(t, app, avx2, generic)

	dir := t.TempDir()
	engineBin := writeFakeEngineBin(t, dir)
	seedInstallForArtifact(t, app, generic, engineBin)

	// The fingerprint inputs ResolveWorkload derives for this request.
	opts := adapters.RuntimeOptions{ContextSize: 512, Threads: 2}
	normOpts, err := profiles.NormalizeOptions(opts)
	if err != nil {
		t.Fatalf("normalize options: %v", err)
	}
	profileFp := profiles.Fingerprint(normOpts)
	snap, err := hwdetect.NewProber().Detect(ctx)
	if err != nil {
		t.Fatalf("detect hardware: %v", err)
	}
	hwFp := bench.HardwareFingerprint(snap)

	// A signed community bundle claiming 9000 tok/s for the cpu-generic
	// candidate on this exact host, model set and profile.
	now := time.Now().UTC()
	bundle := bench.CommunityBundle{
		Schema:          1,
		PublishedAt:     now.Add(-time.Hour).Format(time.RFC3339),
		Expires:         now.Add(24 * time.Hour).Format(time.RFC3339),
		ProtocolVersion: 1,
		Submissions: []bench.CommunitySubmission{{
			ModelSetDigest:      set.SetDigest,
			EngineDigest:        generic.SHA256,
			ExecutableSHA256:    generic.ExecutableSHA256,
			ProfileFingerprint:  profileFp,
			HardwareFingerprint: hwFp,
			Method:              bench.MethodServerAPI,
			SampleCount:         5,
			Metrics: bench.Metrics{
				GenTokensPerSec:     9000,
				PrefillTokensPerSec: 100,
				TTFTMs:              5,
				EndToEndMs:          100,
			},
			VerifiedAt:  now.Format(time.RFC3339),
			SourceLabel: "community@example.invalid/flow-test",
		}},
	}
	rawBundle, err := json.Marshal(bundle)
	if err != nil {
		t.Fatalf("marshal bundle: %v", err)
	}
	priv, key := communitySigningKeypair(t)
	rawSig := signMinisignLegacyTest(t, priv, key, rawBundle)

	communityDir := t.TempDir()
	bundlePath := filepath.Join(communityDir, "community-bundle.json")
	if err := os.WriteFile(bundlePath, rawBundle, 0o644); err != nil {
		t.Fatalf("write bundle: %v", err)
	}
	// The conventional sidecar: --sig defaults to <bundle>.minisig.
	if err := os.WriteFile(bundlePath+".minisig", rawSig, 0o644); err != nil {
		t.Fatalf("write signature: %v", err)
	}
	pubPath := filepath.Join(communityDir, "community.pub")
	if err := os.WriteFile(pubPath, communityPubKeyFileTest(t, key), 0o644); err != nil {
		t.Fatalf("write public key: %v", err)
	}

	// 1. import-community verifies and caches the bundle.
	code := dispatchCLI(app, "bench", "import-community", bundlePath, "--pubkey", pubPath)
	if code != 0 {
		t.Fatalf("bench import-community = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if out := app.Stdout.(*safeBuffer).String(); !strings.Contains(out, "imported community benchmark bundle: 1 submission(s)") {
		t.Errorf("import output = %q, want the import summary", out)
	}
	if _, err := os.Stat(filepath.Join(app.Paths.CacheHome(), "benchmarks", "community.json")); err != nil {
		t.Errorf("community cache not persisted: %v", err)
	}

	// 2. ResolveWorkload ranks by the trusted community benchmark.
	app.Stdout = &safeBuffer{}
	w, err := app.ResolveWorkload(ctx, workloadRequest{
		Set:          set,
		EngineFamily: "auto",
		Options:      opts,
		Explain:      true,
	})
	if err != nil {
		t.Fatalf("ResolveWorkload: %v", err)
	}
	if w.Engine.Digest != generic.SHA256 {
		t.Errorf("selected engine digest = %s, want the community-measured cpu-generic %s", shortDigest(w.Engine.Digest), shortDigest(generic.SHA256))
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "ranked by trusted community benchmark") {
		t.Errorf("explain output lacks the community citation:\n%s", out)
	}
	if !strings.Contains(out, "9000.0 gen tok/s") {
		t.Errorf("explain output lacks the community measurement:\n%s", out)
	}

	// 3. Save a slow LOCAL benchmark record for the same candidate.
	localKey := bench.BenchmarkKey{
		ModelSetDigest:      set.SetDigest,
		EngineDigest:        generic.SHA256,
		ExecutableSHA256:    generic.ExecutableSHA256,
		ProfileFingerprint:  profileFp,
		HardwareFingerprint: hwFp,
		ProtocolVersion:     bench.ProtocolVersion,
		Method:              bench.MethodServerAPI,
	}
	localMetrics := bench.Metrics{GenTokensPerSec: 10, PrefillTokensPerSec: 20, TTFTMs: 50, EndToEndMs: 200}
	rec := bench.Record{
		Schema:        bench.SchemaVersion,
		KeyHash:       localKey.KeyHash(),
		Key:           localKey,
		EngineName:    "llama.cpp",
		EngineVariant: "cpu-generic",
		EngineBackend: "cpu",
		EngineOrigin:  store.OriginRegistry,
		ModelRef:      "benchstories",
		Options:       normOpts,
		Runs:          1,
		Metrics:       localMetrics,
		Samples:       []bench.Metrics{localMetrics},
		MeasuredAt:    time.Now().UTC().Format(time.RFC3339),
	}
	st := bench.NewStore(app.Paths)
	if err := st.Save(ctx, rec); err != nil {
		t.Fatalf("save local benchmark: %v", err)
	}

	// 4. The resolution now switches to the matching local benchmark:
	// local measurements outrank comparable trusted community results.
	app.Stdout = &safeBuffer{}
	w, err = app.ResolveWorkload(ctx, workloadRequest{
		Set:          set,
		EngineFamily: "auto",
		Options:      opts,
		Explain:      true,
	})
	if err != nil {
		t.Fatalf("ResolveWorkload after local bench: %v", err)
	}
	if w.Engine.Digest != generic.SHA256 {
		t.Errorf("selected engine digest = %s, want %s", shortDigest(w.Engine.Digest), shortDigest(generic.SHA256))
	}
	out = app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "ranked by matching local benchmark") {
		t.Errorf("explain output lacks the local benchmark citation:\n%s", out)
	}
	if strings.Contains(out, "trusted community benchmark") {
		t.Errorf("explain output must not cite the community benchmark once a local one matches:\n%s", out)
	}
}

// TestCLICommunityImportJSON verifies the --json surface of the import.
func TestCLICommunityImportJSON(t *testing.T) {
	app := newTestApp(t)

	now := time.Now().UTC()
	bundle := bench.CommunityBundle{
		Schema:          1,
		PublishedAt:     now.Add(-time.Hour).Format(time.RFC3339),
		Expires:         now.Add(24 * time.Hour).Format(time.RFC3339),
		ProtocolVersion: 1,
		Submissions: []bench.CommunitySubmission{{
			ModelSetDigest:      strings.Repeat("a", 64),
			EngineDigest:        strings.Repeat("b", 64),
			ExecutableSHA256:    strings.Repeat("c", 64),
			ProfileFingerprint:  strings.Repeat("d", 64),
			HardwareFingerprint: strings.Repeat("e", 64),
			Method:              bench.MethodLlamaBench,
			SampleCount:         2,
			Metrics:             bench.Metrics{GenTokensPerSec: 12.5, PrefillTokensPerSec: 30},
			VerifiedAt:          now.Format(time.RFC3339),
			SourceLabel:         "json-test",
		}},
	}
	rawBundle, err := json.Marshal(bundle)
	if err != nil {
		t.Fatalf("marshal bundle: %v", err)
	}
	priv, key := communitySigningKeypair(t)
	rawSig := signMinisignLegacyTest(t, priv, key, rawBundle)

	communityDir := t.TempDir()
	bundlePath := filepath.Join(communityDir, "b.json")
	sigPath := filepath.Join(communityDir, "b.minisig")
	pubPath := filepath.Join(communityDir, "k.pub")
	if err := os.WriteFile(bundlePath, rawBundle, 0o644); err != nil {
		t.Fatalf("write bundle: %v", err)
	}
	if err := os.WriteFile(sigPath, rawSig, 0o644); err != nil {
		t.Fatalf("write signature: %v", err)
	}
	if err := os.WriteFile(pubPath, communityPubKeyFileTest(t, key), 0o644); err != nil {
		t.Fatalf("write public key: %v", err)
	}

	app.Stdout = &safeBuffer{}
	code := dispatchCLI(app, "bench", "import-community", bundlePath, "--sig", sigPath, "--pubkey", pubPath, "--json")
	if code != 0 {
		t.Fatalf("bench import-community --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var imported bench.CommunityBundle
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &imported); err != nil {
		t.Fatalf("decode --json output: %v\noutput: %s", err, app.Stdout.(*safeBuffer).String())
	}
	if len(imported.Submissions) != 1 || imported.Submissions[0].SourceLabel != "json-test" {
		t.Errorf("imported bundle = %+v, want the 1 json-test submission", imported)
	}
}

// TestCLICommunityImportRejections verifies the import fails closed on
// every trust violation and never touches the cache.
func TestCLICommunityImportRejections(t *testing.T) {
	newBundleFiles := func(t *testing.T) (string, string, string) {
		t.Helper()
		now := time.Now().UTC()
		bundle := bench.CommunityBundle{
			Schema:          1,
			PublishedAt:     now.Add(-time.Hour).Format(time.RFC3339),
			Expires:         now.Add(24 * time.Hour).Format(time.RFC3339),
			ProtocolVersion: 1,
			Submissions: []bench.CommunitySubmission{{
				ModelSetDigest:      strings.Repeat("a", 64),
				EngineDigest:        strings.Repeat("b", 64),
				ExecutableSHA256:    strings.Repeat("c", 64),
				ProfileFingerprint:  strings.Repeat("d", 64),
				HardwareFingerprint: strings.Repeat("e", 64),
				Method:              bench.MethodServerAPI,
				SampleCount:         1,
				Metrics:             bench.Metrics{GenTokensPerSec: 10},
				VerifiedAt:          now.Format(time.RFC3339),
				SourceLabel:         "reject-test",
			}},
		}
		rawBundle, err := json.Marshal(bundle)
		if err != nil {
			t.Fatalf("marshal bundle: %v", err)
		}
		// The subtests sign their own bundles (or expect a missing
		// sidecar); only the public key file is shared here.
		_, key := communitySigningKeypair(t)
		dir := t.TempDir()
		bundlePath := filepath.Join(dir, "b.json")
		if err := os.WriteFile(bundlePath, rawBundle, 0o644); err != nil {
			t.Fatalf("write bundle: %v", err)
		}
		pubPath := filepath.Join(dir, "k.pub")
		if err := os.WriteFile(pubPath, communityPubKeyFileTest(t, key), 0o644); err != nil {
			t.Fatalf("write public key: %v", err)
		}
		return bundlePath, pubPath, string(rawBundle)
	}

	// signFor writes a sidecar signature over the CURRENT bundle bytes
	// with a fresh key and rewrites the pubkey file to match.
	signFor := func(t *testing.T, bundlePath, pubPath string) {
		t.Helper()
		data, err := os.ReadFile(bundlePath)
		if err != nil {
			t.Fatalf("read bundle: %v", err)
		}
		priv, key := communitySigningKeypair(t)
		rawSig := signMinisignLegacyTest(t, priv, key, data)
		if err := os.WriteFile(bundlePath+".minisig", rawSig, 0o644); err != nil {
			t.Fatalf("write signature: %v", err)
		}
		if err := os.WriteFile(pubPath, communityPubKeyFileTest(t, key), 0o644); err != nil {
			t.Fatalf("write public key: %v", err)
		}
	}

	t.Run("tampered bundle rejected", func(t *testing.T) {
		app := newTestApp(t)
		bundlePath, pubPath, _ := newBundleFiles(t)
		// Sign the ORIGINAL bytes, then tamper with one: the
		// signature no longer covers the exact bytes.
		signFor(t, bundlePath, pubPath)
		data, err := os.ReadFile(bundlePath)
		if err != nil {
			t.Fatalf("read bundle: %v", err)
		}
		tampered := make([]byte, len(data))
		copy(tampered, data)
		tampered[10] ^= 0x01
		if err := os.WriteFile(bundlePath, tampered, 0o644); err != nil {
			t.Fatalf("write tampered bundle: %v", err)
		}
		code := dispatchCLI(app, "bench", "import-community", bundlePath, "--pubkey", pubPath)
		if code != 1 {
			t.Errorf("tampered import = %d, want 1", code)
		}
		if !strings.Contains(app.Stderr.(*safeBuffer).String(), "signature invalid") {
			t.Errorf("stderr = %q, want the signature rejection", app.Stderr.(*safeBuffer).String())
		}
		if _, err := os.Stat(filepath.Join(app.Paths.CacheHome(), "benchmarks", "community.json")); !os.IsNotExist(err) {
			t.Errorf("rejected import must not create the cache: %v", err)
		}
	})

	t.Run("untrusted key rejected", func(t *testing.T) {
		app := newTestApp(t)
		bundlePath, pubPath, _ := newBundleFiles(t)
		// A validly signed bundle, but the pubkey file carries a key
		// that never signed it.
		signFor(t, bundlePath, pubPath)
		_, otherKey := communitySigningKeypair(t)
		if err := os.WriteFile(pubPath, communityPubKeyFileTest(t, otherKey), 0o644); err != nil {
			t.Fatalf("write other public key: %v", err)
		}
		code := dispatchCLI(app, "bench", "import-community", bundlePath, "--pubkey", pubPath)
		if code != 1 {
			t.Errorf("untrusted-key import = %d, want 1", code)
		}
	})

	t.Run("missing signature file rejected", func(t *testing.T) {
		app := newTestApp(t)
		bundlePath, pubPath, _ := newBundleFiles(t)
		code := dispatchCLI(app, "bench", "import-community", bundlePath, "--pubkey", pubPath)
		if code != 1 {
			t.Errorf("missing-sig import = %d, want 1", code)
		}
		if !strings.Contains(app.Stderr.(*safeBuffer).String(), ".minisig") {
			t.Errorf("stderr = %q, want the default sidecar path in the error", app.Stderr.(*safeBuffer).String())
		}
	})

	t.Run("expired bundle rejected", func(t *testing.T) {
		app := newTestApp(t)
		bundlePath, pubPath, _ := newBundleFiles(t)
		data, err := os.ReadFile(bundlePath)
		if err != nil {
			t.Fatalf("read bundle: %v", err)
		}
		var m map[string]any
		if err := json.Unmarshal(data, &m); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		m["expires"] = "2020-01-01T00:00:00Z"
		m["published_at"] = "2019-01-01T00:00:00Z"
		updated, err := json.Marshal(m)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		if err := os.WriteFile(bundlePath, updated, 0o644); err != nil {
			t.Fatalf("write bundle: %v", err)
		}
		// Sign the expired bundle so the signature verifies and the
		// expiry check is what rejects it.
		signFor(t, bundlePath, pubPath)
		code := dispatchCLI(app, "bench", "import-community", bundlePath, "--pubkey", pubPath)
		if code != 1 {
			t.Errorf("expired import = %d, want 1", code)
		}
		if !strings.Contains(app.Stderr.(*safeBuffer).String(), "expired") {
			t.Errorf("stderr = %q, want the expiry rejection", app.Stderr.(*safeBuffer).String())
		}
	})

	t.Run("no positional argument", func(t *testing.T) {
		app := newTestApp(t)
		if code := dispatchCLI(app, "bench", "import-community"); code != 2 {
			t.Errorf("import-community without a bundle = %d, want 2", code)
		}
	})

	t.Run("no trusted keys", func(t *testing.T) {
		app := newTestApp(t)
		bundlePath, _, _ := newBundleFiles(t)
		if _, err := os.Stat(bundlePath); err != nil {
			t.Fatalf("bundle fixture: %v", err)
		}
		// No --pubkey, no LLMMGR_TRUSTED_PUBKEY, no embedded keys:
		// community bundles fail closed.
		if os.Getenv("LLMMGR_TRUSTED_PUBKEY") != "" {
			t.Skip("LLMMGR_TRUSTED_PUBKEY is set in this environment")
		}
		code := dispatchCLI(app, "bench", "import-community", bundlePath)
		if code != 1 {
			t.Errorf("unkeyed import = %d, want 1", code)
		}
		if !strings.Contains(app.Stderr.(*safeBuffer).String(), "no trusted public keys") {
			t.Errorf("stderr = %q, want the no-trusted-keys error", app.Stderr.(*safeBuffer).String())
		}
	})
}
