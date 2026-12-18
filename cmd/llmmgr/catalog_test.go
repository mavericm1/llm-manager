package main

import (
	"strings"
	"testing"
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
