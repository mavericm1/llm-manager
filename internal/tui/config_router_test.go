package tui

import (
	"context"
	"net/http"
	"strings"
	"testing"
)

// TestConfigTabEditsAndPersistsAllRouterOptions verifies that every router
// option can be configured in the Config tab form, saved atomically to
// config.toml, reloaded from disk, and rendered in viewConfig.
func TestConfigTabEditsAndPersistsAllRouterOptions(t *testing.T) {
	svc, rt := newTestRuntime(t)
	m := New(svc, rt, TabConfig)
	m.width = 120
	m.height = 40

	_ = m.openConfigForm()
	f, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("expected *formModal, got %T", m.modal)
	}

	setField := func(label, val string) {
		t.Helper()
		for i := range f.fields {
			if f.fields[i].Label == label {
				switch f.fields[i].Kind {
				case fieldText:
					f.fields[i].input.SetValue(val)
					return
				case fieldChoice:
					for j, opt := range f.fields[i].options {
						if opt == val {
							f.fields[i].idx = j
							return
						}
					}
					t.Fatalf("choice %q not found in field %q", val, label)
				}
			}
		}
		t.Fatalf("form field %q not found", label)
	}

	setField("router.bind", "127.0.0.1:9191")
	setField("router.max_loaded", "2")
	setField("router.idle_ttl_seconds", "900")
	setField("router.load_timeout_seconds", "480")
	setField("router.startup_timeout_seconds", "600")
	setField("router.orphan_load_grace_seconds", "-1")
	setField("router.min_residency_seconds", "25")
	setField("router.max_queue", "64")
	setField("router.max_body_mb", "32")
	setField("router.placement_policy", "tensor-split")

	_, closed := f.submitForm(m)
	if !closed {
		t.Fatalf("expected form to close cleanly")
	}

	if err := svc.ReloadConfig(); err != nil {
		t.Fatalf("ReloadConfig: %v", err)
	}
	got := svc.GetConfig().Router
	if got.Bind != "127.0.0.1:9191" ||
		got.MaxLoaded != 2 ||
		got.IdleTTLSeconds != 900 ||
		got.LoadTimeoutSeconds != 480 ||
		got.StartupTimeoutSeconds != 600 ||
		got.OrphanLoadGraceSeconds != -1 ||
		got.MinResidencySeconds != 25 ||
		got.MaxQueue != 64 ||
		got.MaxBodyMB != 32 ||
		got.PlacementPolicy != "tensor-split" {
		t.Fatalf("reloaded router config mismatch: %+v", got)
	}

	view := m.viewConfig()
	for _, want := range []string{
		"router.load_timeout_seconds:",
		"480",
		"router.startup_timeout_seconds:",
		"600",
		"router.orphan_load_grace_seconds:",
		"-1 (disabled)",
		"router.min_residency_seconds:",
		"25",
		"router.max_queue:",
		"64",
		"router.max_body_mb:",
		"32",
		"router.placement_policy:",
		"tensor-split",
	} {
		if !strings.Contains(view, want) {
			t.Errorf("viewConfig() missing %q:\n%s", want, view)
		}
	}
}

// TestStartServerAppliesConfigRouterOverrides proves that saved config.toml
// [router] options override built-in defaults when ServerStartOpts leaves
// them unset (verified via the live router body limit returning HTTP 413).
func TestStartServerAppliesConfigRouterOverrides(t *testing.T) {
	svc, rt := newTestRuntime(t)
	t.Setenv("LLMMGR_API_KEY", "")
	ctx := context.Background()

	cfg := svc.GetConfig()
	cfg.Router.Bind = "127.0.0.1:0"
	cfg.Router.LoadTimeoutSeconds = 420
	cfg.Router.StartupTimeoutSeconds = 540
	cfg.Router.OrphanLoadGraceSeconds = 45
	cfg.Router.MinResidencySeconds = 15
	cfg.Router.MaxQueue = 48
	cfg.Router.MaxBodyMB = 1
	cfg.Router.PlacementPolicy = "cpu-only"
	if err := svc.SaveConfig(&cfg); err != nil {
		t.Fatalf("SaveConfig: %v", err)
	}

	if err := rt.StartServer(ctx, ServerStartOpts{}); err != nil {
		t.Fatalf("StartServer: %v", err)
	}
	defer func() { _ = rt.StopServer(ctx) }()

	// A 2 MiB body exceeds the 1 MiB config.toml router.max_body_mb override
	// (whereas the built-in default is 16 MiB) and must answer HTTP 413.
	addr := rt.ServerStatus().Address
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
	bigBody := strings.NewReader(`{"model":"x","messages":[{"role":"user","content":"` + strings.Repeat("a", 2<<20) + `"}]}`)
	resp, err := client.Post("http://"+addr+"/v1/chat/completions", "application/json", bigBody)
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Errorf("POST 2 MiB body with router.max_body_mb=1: status = %d, want 413", resp.StatusCode)
	}
}
