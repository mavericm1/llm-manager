package main

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

// TestCatalogAddListRm exercises the full catalog round-trip: add registers
// a downloadable model (store-validated: key==id, hf_ref "hf:" prefix,
// lowercase quant), list shows it, rm removes it.
func TestCatalogAddListRm(t *testing.T) {
	app := newTestApp(t)

	// add
	code := dispatchCLI(app, "catalog", "add",
		"--quant", "Q4_K_M", "--revision", "main",
		"--description", "Qwen3 8B instruct",
		"--capabilities", "chat,completions",
		"qwen3:8b", "hf:Qwen/Qwen3-8B-GGUF")
	if code != 0 {
		t.Fatalf("catalog add = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	out := app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "qwen3:8b") {
		t.Fatalf("catalog add output missing id: %s", out)
	}

	// The quant must be normalized to lowercase in the store.
	doc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	m, ok := doc.Models["qwen3:8b"]
	if !ok {
		t.Fatalf("catalog entry qwen3:8b not persisted; models: %v", doc.Models)
	}
	if m.Quant != "q4_k_m" {
		t.Errorf("quant = %q, want lowercase q4_k_m", m.Quant)
	}
	if m.HFRef != "hf:Qwen/Qwen3-8B-GGUF" {
		t.Errorf("hf_ref = %q", m.HFRef)
	}
	if !m.RouterExposed {
		t.Errorf("router_exposed = false, want true by default")
	}
	if len(m.Capabilities) != 2 || m.Capabilities[0] != "chat" || m.Capabilities[1] != "completions" {
		t.Errorf("capabilities = %v, want [chat completions]", m.Capabilities)
	}

	// list
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "catalog", "list")
	if code != 0 {
		t.Fatalf("catalog list = %d, want 0", code)
	}
	out = app.Stdout.(*safeBuffer).String()
	if !strings.Contains(out, "qwen3:8b") || !strings.Contains(out, "hf:Qwen/Qwen3-8B-GGUF") {
		t.Fatalf("catalog list missing entry:\n%s", out)
	}

	// An unprovisioned model cannot gain routes from its operator tags.
	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "catalog", "list", "--endpoints", "--json"); code != 0 {
		t.Fatalf("catalog endpoints exit %d", code)
	}
	var paths map[string][]string
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &paths); err != nil {
		t.Fatal(err)
	}
	if got, ok := paths["qwen3:8b"]; !ok || got == nil || len(got) != 0 {
		t.Fatalf("unexpected inferred endpoints %v", paths)
	}
	// rm
	app.Stdout = &safeBuffer{}
	code = dispatchCLI(app, "catalog", "rm", "qwen3:8b")
	if code != 0 {
		t.Fatalf("catalog rm = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, err = app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog after rm: %v", err)
	}
	if _, ok := doc.Models["qwen3:8b"]; ok {
		t.Fatalf("catalog entry qwen3:8b still present after rm")
	}

	// rm of an unknown id fails.
	code = dispatchCLI(app, "catalog", "rm", "nope:nope")
	if code == 0 {
		t.Fatalf("catalog rm of unknown id = 0, want non-zero")
	}
}

// TestCatalogAddRejectsBadRef verifies the hf_ref prefix is enforced.
func TestCatalogAddRejectsBadRef(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "catalog", "add", "bad", "not-an-hf-ref")
	if code == 0 {
		t.Fatalf("catalog add with non-hf ref = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "hf:") {
		t.Fatalf("expected an hf: prefix error, got: %s", app.Stderr.(*safeBuffer).String())
	}
}

// TestCatalogAddImportedLocalAlias verifies that an already-imported local
// model's alias resolves to the set's canonical "local:" source ref, with
// the quant defaulted to the set's quant (lowercased) when --quant is not
// passed and the ref carries none.
func TestCatalogAddImportedLocalAlias(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "import", realModelFixture(t), "--copy",
		"--name", "stories260K-f32", "--quant", "f32", "--alias", "local-tiny"); code != 0 {
		t.Fatalf("import = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	set, err := mustModelManager(t, app).Lookup(t.Context(), "local-tiny")
	if err != nil {
		t.Fatalf("lookup imported alias: %v", err)
	}

	code := dispatchCLI(app, "catalog", "add", "my-local-api", "local-tiny")
	if code != 0 {
		t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	m, ok := doc.Models["my-local-api"]
	if !ok {
		t.Fatalf("catalog entry my-local-api not persisted; models: %v", doc.Models)
	}
	if !strings.HasPrefix(m.HFRef, "local:") {
		t.Errorf("hf_ref = %q, want a canonical local: ref", m.HFRef)
	}
	if m.HFRef != set.Source {
		t.Errorf("hf_ref = %q, want the set's canonical source %q", m.HFRef, set.Source)
	}
	if m.Quant != "f32" {
		t.Errorf("quant = %q, want the defaulted lowercase f32", m.Quant)
	}
}

// TestCatalogAddExplicitLocalAndDigestRefs verifies that explicit
// "local:<repo>[@<rev>]" and "sha256:<64-hex>" refs are accepted and
// persisted verbatim, and that malformed refs of either family are
// rejected by the store.
func TestCatalogAddExplicitLocalAndDigestRefs(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "import", realModelFixture(t), "--copy", "--name", "tiny", "--quant", "f32", "--alias", "tiny"); code != 0 {
		t.Fatalf("import = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	set, err := mustModelManager(t, app).Lookup(t.Context(), "tiny")
	if err != nil {
		t.Fatalf("lookup imported model: %v", err)
	}

	localRef := "local:tiny@" + set.Revision
	if code := dispatchCLI(app, "catalog", "add", "local-api", localRef); code != 0 {
		t.Fatalf("catalog add local ref = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	digestRef := "sha256:" + set.SetDigest
	if code := dispatchCLI(app, "catalog", "add", "digest-api", digestRef); code != 0 {
		t.Fatalf("catalog add digest ref = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	if m := doc.Models["local-api"]; m.HFRef != localRef {
		t.Errorf("local-api hf_ref = %q, want %q", m.HFRef, localRef)
	}
	if m := doc.Models["digest-api"]; m.HFRef != digestRef {
		t.Errorf("digest-api hf_ref = %q, want %q", m.HFRef, digestRef)
	}

	// Malformed refs of the new families are rejected loudly.
	for _, bad := range []string{"sha256:not-a-digest", "sha256:xyz", "local:"} {
		if code := dispatchCLI(app, "catalog", "add", "bad-entry", bad); code == 0 {
			t.Errorf("catalog add with malformed ref %q = 0, want non-zero", bad)
		}
	}
}

// TestCatalogAddUnresolvableRef verifies that an unprefixed argument that
// resolves to no local model fails with an actionable error listing every
// valid reference form.
func TestCatalogAddUnresolvableRef(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "catalog", "add", "x-api", "no-such-model")
	if code == 0 {
		t.Fatal("catalog add with an unresolvable ref = 0, want non-zero")
	}
	errOut := app.Stderr.(*safeBuffer).String()
	for _, want := range []string{"hf:", "local:", "sha256:"} {
		if !strings.Contains(errOut, want) {
			t.Errorf("error output missing %q: %s", want, errOut)
		}
	}
}

// TestCatalogAddNoRouter registers a model without router exposure.
func TestCatalogAddNoRouter(t *testing.T) {
	app := newTestApp(t)
	code := dispatchCLI(app, "catalog", "add", "--no-router", "local-only", "hf:org/repo")
	if code != 0 {
		t.Fatalf("catalog add --no-router = %d, want 0; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	doc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil {
		t.Fatalf("read catalog: %v", err)
	}
	if doc.Models["local-only"].RouterExposed {
		t.Errorf("router_exposed = true, want false with --no-router")
	}
}

func TestCatalogWarnsOnKnownModelMismatch(t *testing.T) {
	app := newTestApp(t)
	if code := dispatchCLI(app, "import", realModelFixture(t), "--copy", "--alias", "tiny"); code != 0 {
		t.Fatal(app.Stderr.(*safeBuffer).String())
	}
	t.Setenv("PATH", t.TempDir())
	host, err := app.workloads().Prober.Detect(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	digest := strings.Repeat("9", 64)
	if err := app.Stores().EngineInventory().Update(t.Context(), func(inv *store.EngineInventoryDoc) error {
		inv.Installs[digest] = store.EngineInstall{Name: "test-engine", Variant: "cpu", Backend: "cpu", Origin: store.OriginRegistry, Digest: digest, Compatibility: &store.CompatibilitySummary{OS: host.OS, Arch: host.Arch, Backend: "cpu", Formats: []string{"safetensors"}}}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if code := dispatchCLI(app, "catalog", "add", "tiny-api", "tiny", "--engine-policy", "test-engine"); code != 0 {
		t.Fatal(app.Stderr.(*safeBuffer).String())
	}
	if msg := app.Stderr.(*safeBuffer).String(); !strings.Contains(msg, "model mismatch") || !strings.Contains(msg, "Safetensors") {
		t.Fatal(msg)
	}
	doc, err := app.Stores().DownloadableModels().Read(t.Context())
	if err != nil || doc.Models["tiny-api"].EnginePolicy != "test-engine" {
		t.Fatalf("mismatched entry lost: %v", err)
	}
}

func TestCatalogEndpointsUseResolvedBuild(t *testing.T) {
	app := newTestApp(t)
	seedEngineInstall(t, app, writeFakeEngine(t))
	seedHubModelSet(t, app, "org", "stories", testCommit40, "f32", realModelFixture(t))
	for _, args := range [][]string{
		{"catalog", "add", "stories", "hf:org/stories:f32"},
		{"catalog", "add", "--extra-arg=--embeddings", "vector", "hf:org/stories:f32"},
		{"catalog", "add", "--no-router", "hidden", "hf:org/stories:f32"},
	} {
		if code := dispatchCLI(app, args...); code != 0 {
			t.Fatalf("catalog add: %s", app.Stderr.(*safeBuffer).String())
		}
	}
	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "catalog", "list", "--endpoints", "--json"); code != 0 {
		t.Fatalf("list: %s", app.Stderr.(*safeBuffer).String())
	}
	var paths map[string][]string
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &paths); err != nil {
		t.Fatal(err)
	}
	want := []string{"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens", "/completion"}
	if len(paths) != 2 || !slices.Equal(paths["vector"], []string{"/v1/embeddings"}) || !slices.Equal(paths["stories"], want) {
		t.Fatalf("resolved routes %v, want vector for embeddings and stories with %v", paths, want)
	}
	app.Stdout = &safeBuffer{}
	if code := dispatchCLI(app, "catalog", "list", "--operations", "--json"); code != 0 {
		t.Fatal(code)
	}
	var ops map[string][]string
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &ops); err != nil || len(ops) != 2 || ops["stories"] == nil || len(ops["stories"]) != 0 {
		t.Fatalf("non-POST operations %v, %v", ops, err)
	}

	if code := dispatchCLI(app, "catalog", "list", "--operations", "--endpoints"); code != 2 {
		t.Fatalf("combined flags exit %d", code)
	}

}

func TestCatalogCheckProvisioningAndRoutes(t *testing.T) {
	// Both the whole catalog and individual IDs must be checkable offline
	// even if config or environment names an unusable Hub mirror.
	t.Setenv("HF_ENDPOINT", "unsupported://invalid.example")
	app := newTestApp(t)
	app.Config.Download.HFEndpoint = "unsupported://invalid.example"
	check := func(want int, args ...string) []catalogCheck {
		t.Helper()
		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, append([]string{"catalog", "check", "--json"}, args...)...); code != want {
			t.Fatalf("check %v: code=%d stdout=%s stderr=%s", args, code, app.Stdout, app.Stderr)
		}
		var rows []catalogCheck
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &rows); err != nil || rows == nil {
			t.Fatalf("invalid JSON: %v %s", err, app.Stdout)
		}
		return rows
	}
	if rows := check(1); len(rows) != 0 {
		t.Fatalf("empty catalog: %+v", rows)
	}
	seedEngineInstall(t, app, writeFakeEngine(t))
	seedHubModelSet(t, app, "org", "stories", testCommit40, "f32", realModelFixture(t))
	for _, args := range [][]string{
		{"catalog", "add", "chat", "hf:org/stories:f32", "--ctx", "4096"},
		{"catalog", "add", "hidden", "local:unavailable", "--no-router"},
	} {
		if code := dispatchCLI(app, args...); code != 0 {
			t.Fatalf("seed: %s", app.Stderr)
		}
	}
	if rows := check(0); len(rows) != 1 || rows[0].ID != "chat" || !rows[0].Provisioned || rows[0].Engine == "" {
		t.Fatalf("available: %+v", rows)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "warning:") {
		t.Fatalf("expected warning on stderr: %s", app.Stderr)
	}
	check(0, "chat", "--require", "/v1/chat/completions")
	if rows := check(1, "--require", "/v1/embeddings", "chat"); !rows[0].Provisioned || !strings.Contains(rows[0].Problem, "/v1/embeddings") {
		t.Fatalf("unavailable route: %+v", rows)
	}
	for _, id := range []string{"hidden", "absent"} {
		if rows := check(1, id); len(rows) != 1 || rows[0].Problem == "" || rows[0].Provisioned {
			t.Fatalf("unexposed: %+v", rows)
		}
	}
	if code := dispatchCLI(app, "catalog", "add", "broken", "hf:org/missing:f32"); code != 0 {
		t.Fatal(app.Stderr)
	}
	if rows := check(1); len(rows) != 2 || rows[0].ID != "broken" || !strings.Contains(rows[0].Problem, "llmmgr pull") || !rows[1].Provisioned {
		t.Fatalf("mixed: %+v", rows)
	}
	check(0, "chat")
	for _, args := range [][]string{{"one", "two"}, {"--require", "/v1/embeddings"}, {"chat", "--require="}} {
		if code := dispatchCLI(app, append([]string{"catalog", "check"}, args...)...); code != 2 {
			t.Fatalf("args %v: code %d", args, code)
		}
	}
}
