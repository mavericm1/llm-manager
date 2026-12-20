package tui

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestParseAndFormatExtraArgs(t *testing.T) {
	cases := []struct {
		name string
		raw  string
		want []string
	}{
		{
			name: "empty",
			raw:  "   ",
			want: nil,
		},
		{
			name: "space separated flags",
			raw:  "--spec-type draft-mtp --spec-draft-n-max 2 -ngl 99  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0",
			want: []string{
				"--spec-type", "draft-mtp",
				"--spec-draft-n-max", "2",
				"-ngl", "99",
				"--temp", "1.0",
				"--top-p", "0.95",
				"--top-k", "20",
				"--min-p", "0",
			},
		},
		{
			name: "preserves commas inside values",
			raw:  "--tensor-split 0.5,0.5 --temp 1.0",
			want: []string{"--tensor-split", "0.5,0.5", "--temp", "1.0"},
		},
		{
			name: "legacy comma space separated",
			raw:  "--no-mmap, --mlock",
			want: []string{"--no-mmap", "--mlock"},
		},
		{
			name: "legacy comma no space",
			raw:  "--no-mmap,--mlock",
			want: []string{"--no-mmap", "--mlock"},
		},
		{
			name: "quoted value with spaces",
			raw:  `--chat-template "my custom template" --mlock`,
			want: []string{"--chat-template", "my custom template", "--mlock"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := parseExtraArgs(tc.raw)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("parseExtraArgs(%q) = %#v, want %#v", tc.raw, got, tc.want)
			}
		})
	}

	// Round-trip via formatExtraArgs.
	orig := []string{"--chat-template", "my custom template", "--tensor-split", "0.5,0.5", "--mlock"}
	formatted := formatExtraArgs(orig)
	if got := parseExtraArgs(formatted); !reflect.DeepEqual(got, orig) {
		t.Fatalf("round-trip formatExtraArgs=%q -> %#v, want %#v", formatted, got, orig)
	}
}

func TestCatalogFormEnginePolicyUsesActiveEngines(t *testing.T) {
	ctx := context.Background()
	svc, rt := newTestRuntime(t)

	// Seed engine inventory: two active variants of llama.cpp (cuda13 + vulkan),
	// one active llamAmpere (cuda13), one inactive-only family (ik_llama.cpp),
	// and one revoked active digest.
	err := svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Installs["digest-llama-cuda13"] = store.EngineInstall{Digest: "digest-llama-cuda13", Name: "llama.cpp", Variant: "cuda13", Origin: "registry"}
		doc.Installs["digest-llama-vulkan"] = store.EngineInstall{Digest: "digest-llama-vulkan", Name: "llama.cpp", Variant: "vulkan", Origin: "registry"}
		doc.Installs["digest-ampere"] = store.EngineInstall{Digest: "digest-ampere", Name: "llamAmpere", Variant: "cuda13", Origin: "registry"}
		doc.Installs["digest-ik"] = store.EngineInstall{Digest: "digest-ik", Name: "ik_llama.cpp", Variant: "cpu", Origin: "registry"}
		doc.Installs["digest-revoked"] = store.EngineInstall{Digest: "digest-revoked", Name: "revoked-eng", Variant: "cpu", Origin: "registry"}
		doc.Pointers["llama.cpp/cuda13"] = store.EnginePointer{ActiveDigest: "digest-llama-cuda13"}
		doc.Pointers["llama.cpp/vulkan"] = store.EnginePointer{ActiveDigest: "digest-llama-vulkan"}
		doc.Pointers["llamAmpere/cuda13"] = store.EnginePointer{ActiveDigest: "digest-ampere"}
		doc.Pointers["revoked-eng/cpu"] = store.EnginePointer{ActiveDigest: "digest-revoked"}
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineInventory: %v", err)
	}
	err = svc.Stores().EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		doc.Channels["stable"] = store.ChannelState{KnownRevokedSHA256: []string{"digest-revoked"}}
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineList revocations: %v", err)
	}

	m := New(svc, rt, TabCatalog)

	// Adding a new entry offers "auto" + exact active non-revoked "<name>/<variant>" engines only.
	_ = m.openCatalogForm(catalogPrefill{EnginePolicy: "auto", RouterExposed: true})
	f, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("modal = %T, want *formModal", m.modal)
	}
	var policyField *formField
	for i := range f.fields {
		if f.fields[i].Label == "engine-policy" {
			policyField = &f.fields[i]
			break
		}
	}
	if policyField == nil {
		t.Fatal("engine-policy field missing from catalog form")
	}
	if policyField.Kind != fieldChoice {
		t.Fatalf("engine-policy field kind = %v, want fieldChoice", policyField.Kind)
	}
	wantOpts := []string{"auto", "llamAmpere/cuda13", "llama.cpp/cuda13", "llama.cpp/vulkan"}
	if !reflect.DeepEqual(policyField.options, wantOpts) {
		t.Fatalf("engine-policy options = %v, want %v", policyField.options, wantOpts)
	}
	if policyField.idx != 0 {
		t.Fatalf("engine-policy idx = %d, want 0 (auto)", policyField.idx)
	}

	// Editing an entry with an exact active engine/variant pre-selects it.
	opts, idx := m.catalogEnginePolicyOptions("llama.cpp/vulkan")
	if !reflect.DeepEqual(opts, wantOpts) || idx != 3 {
		t.Fatalf("catalogEnginePolicyOptions(llama.cpp/vulkan) = (%v, %d), want (%v, 3)", opts, idx, wantOpts)
	}

	// Editing an entry with a legacy family-only or non-active policy preserves it.
	opts, idx = m.catalogEnginePolicyOptions("llamAmpere")
	wantPreserved := []string{"auto", "llamAmpere/cuda13", "llama.cpp/cuda13", "llama.cpp/vulkan", "llamAmpere"}
	if !reflect.DeepEqual(opts, wantPreserved) || idx != 4 {
		t.Fatalf("catalogEnginePolicyOptions(llamAmpere) = (%v, %d), want (%v, 4)", opts, idx, wantPreserved)
	}

	// parseEnginePolicy splits <name>/<variant> accurately and stays compatible with legacy policies.
	if fam, v := parseEnginePolicy("llama.cpp/cuda13"); fam != "llama.cpp" || v != "cuda13" {
		t.Fatalf("parseEnginePolicy(llama.cpp/cuda13) = (%q, %q)", fam, v)
	}
	if fam, v := parseEnginePolicy("llamAmpere"); fam != "llamAmpere" || v != "" {
		t.Fatalf("parseEnginePolicy(llamAmpere) = (%q, %q)", fam, v)
	}
	if fam, v := parseEnginePolicy("auto"); fam != "auto" || v != "" {
		t.Fatalf("parseEnginePolicy(auto) = (%q, %q)", fam, v)
	}
}

func TestEngineStartupFailureSurfacesInTUI(t *testing.T) {
	svc, rt := newTestRuntime(t)

	// Write a realistic engine crash log (invalid extra_args).
	logsDir := svc.effPaths().LogsDir()
	if err := os.MkdirAll(logsDir, 0o755); err != nil {
		t.Fatalf("mkdir logs: %v", err)
	}
	logPath := filepath.Join(logsDir, "inst-bad-args.log")
	if err := os.WriteFile(logPath, []byte("error: invalid argument: --spec-type draft-mtp\n"), 0o600); err != nil {
		t.Fatalf("write log: %v", err)
	}

	rt.handleStateEvent(adapters.StateEvent{
		InstanceID: "inst-bad-args",
		State:      adapters.StateCrashed,
		Message:    "exit status 1",
	})

	st := rt.ServerStatus()
	if !strings.Contains(st.LastError, "invalid argument") {
		t.Fatalf("ServerStatus.LastError = %q, want invalid argument detail", st.LastError)
	}

	ev := <-rt.Events()
	if !ev.IsError {
		t.Fatalf("expected IsError=true on crashed state event: %+v", ev)
	}

	// Model.Update should surface the failure in the status bar and activity feed.
	m := New(svc, rt, TabDashboard)
	m.width, m.height = 120, 40
	m.server = ServerStatus{
		Running:           true,
		Address:           "127.0.0.1:8080",
		ProvisionedCount:  1,
		TotalCatalogCount: 1,
		LastError:         st.LastError,
		Metrics: router.MetricsSnapshot{
			MaxLoaded:         1,
			LoadFailuresTotal: 2,
		},
	}
	_, _ = m.Update(runtimeEventMsg{event: ev})
	if !m.statusIsErr {
		t.Fatal("expected statusIsErr=true after error runtime event")
	}
	if !strings.Contains(m.statusMsg, "invalid argument") {
		t.Fatalf("statusMsg = %q, want invalid argument", m.statusMsg)
	}

	dash := m.viewDashboard()
	if !strings.Contains(dash, "load failures: 2") {
		t.Fatalf("dashboard missing load failures banner:\n%s", dash)
	}
	if !strings.Contains(dash, "invalid argument") {
		t.Fatalf("dashboard missing last error detail:\n%s", dash)
	}
}

func TestExtractLogErrorLine(t *testing.T) {
	oomLog := strings.Join([]string{
		"0.00.150 I srv load_model: loading model '/models/foo.gguf'",
		"0.02.155 E ggml_backend_cuda: cudaMalloc failed: out of memory",
		"0.02.816 I srv operator(): cleaning up before exit...",
	}, "\n")
	if got := extractLogErrorLine(oomLog); !strings.Contains(got, "out of memory") {
		t.Fatalf("extractLogErrorLine(oom) = %q, want out of memory line", got)
	}
}

func TestTUIEngineDeactivateAndRemoveParity(t *testing.T) {
	ctx := context.Background()
	svc, rt := newTestRuntime(t)

	installDir := filepath.Join(svc.effPaths().EnginesDir(), "llama.cpp", "cuda", "digest-111111111111")
	if err := os.MkdirAll(installDir, 0o755); err != nil {
		t.Fatalf("mkdir install dir: %v", err)
	}
	if err := svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Installs["digest-111111111111"] = store.EngineInstall{
			Digest:     "digest-111111111111",
			Name:       "llama.cpp",
			Variant:    "cuda",
			Version:    "b1000",
			Origin:     "registry",
			InstallDir: installDir,
		}
		doc.Pointers["llama.cpp/cuda"] = store.EnginePointer{ActiveDigest: "digest-111111111111"}
		return nil
	}); err != nil {
		t.Fatalf("seed engine: %v", err)
	}

	// Verify Engines tab exposes [D Deactivate] and [d Delete] buttons.
	m := New(svc, rt, TabEngines)
	buttons := tabButtons(m)
	var hasDeactivate, hasDelete bool
	for _, b := range buttons {
		if b.Key == "D" {
			hasDeactivate = true
		}
		if b.Key == "d" {
			hasDelete = true
		}
	}
	if !hasDeactivate || !hasDelete {
		t.Fatalf("Engines action buttons missing Deactivate/Delete: %+v", buttons)
	}

	// Deactivate via Service.
	if err := svc.DeactivateEngine(ctx, "llama.cpp", "cuda"); err != nil {
		t.Fatalf("DeactivateEngine: %v", err)
	}
	views, err := svc.ListInstalledEngines(ctx)
	if err != nil {
		t.Fatalf("ListInstalledEngines: %v", err)
	}
	if len(views) != 1 || views[0].Active {
		t.Fatalf("expected 1 inactive engine, got %+v", views)
	}

	// Remove via Service.
	res, err := svc.RemoveEngine(ctx, "digest-111111111111", false)
	if err != nil {
		t.Fatalf("RemoveEngine: %v", err)
	}
	if res.Digest != "digest-111111111111" {
		t.Fatalf("RemoveEngine digest = %q", res.Digest)
	}
	if _, statErr := os.Stat(installDir); !os.IsNotExist(statErr) {
		t.Fatalf("expected %s deleted, stat err = %v", installDir, statErr)
	}
}
