package tui

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// writeNoExecScript creates an executable file that writes a marker file if
// ever executed, allowing tests to prove external discovery, inspect, and
// dry-run explain never execute user binaries.
func writeNoExecScript(t *testing.T, dir, name string) (scriptPath, markerPath string) {
	t.Helper()
	markerPath = filepath.Join(dir, name+".executed")
	scriptPath = filepath.Join(dir, name)
	body := fmt.Sprintf("#!/bin/sh\necho executed > %q\nexit 0\n", markerPath)
	if err := os.WriteFile(scriptPath, []byte(body), 0o755); err != nil {
		t.Fatalf("write script %s: %v", scriptPath, err)
	}
	return scriptPath, markerPath
}

func assertNotExecuted(t *testing.T, markerPath string) {
	t.Helper()
	if _, err := os.Stat(markerPath); err == nil {
		t.Fatalf("external binary was unexpectedly executed (marker %s exists)", markerPath)
	}
}

func writeExternalEnginesFile(t *testing.T, svc *Service, content string) string {
	t.Helper()
	p := svc.BasePaths().ExternalEnginesFile()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(p), err)
	}
	if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func seedLocalGGUFModel(t *testing.T, svc *Service, alias string) store.ModelSet {
	t.Helper()
	srcDir := t.TempDir()
	ggufPath := filepath.Join(srcDir, alias+".gguf")
	// Minimal valid GGUF v3 header (magic + version=3 + 0 tensors + 0 metadata KV pairs).
	data := []byte{
		'G', 'G', 'U', 'F',
		3, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0,
		0, 0, 0, 0, 0, 0, 0, 0,
	}
	if err := os.WriteFile(ggufPath, data, 0o644); err != nil {
		t.Fatalf("write gguf: %v", err)
	}
	set, err := svc.ImportModel(context.Background(), ggufPath, ImportOpts{
		Name:    alias,
		Quant:   "q4_k_m",
		Copy:    true,
		Aliases: []string{alias},
	})
	if err != nil {
		t.Fatalf("ImportModel(%s): %v", alias, err)
	}
	return set
}

func TestExternalEnginesTabDiscoveryRenderingAndInspect(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.width = 120
	m.height = 36

	binDir := t.TempDir()
	alphaScript, alphaMarker := writeNoExecScript(t, binDir, "alpha-server")
	missingPath := filepath.Join(binDir, "does-not-exist-server")

	tomlDoc := fmt.Sprintf(`schema = 1

[engines.alpha]
description = "Custom local GGUF server"
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.alpha.health]
path = "/health"
ready_status = [200]
loading_status = [503]
startup_timeout = "45s"

[engines.alpha.capabilities]
chat_completions = true
embeddings = true

[engines.alpha.resources]
ram_mib = 2048

[engines.alpha.defaults]
context_size = 4096

[engines.alpha.environment]
FOO = "bar"
LLAMA_LOG_COLORS = "0"

[engines.beta]
enabled = false
executable = %q
formats = ["gguf"]
backend = "cuda"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.beta.capabilities]
chat_completions = true

[engines.gamma]
executable = %q
formats = ["safetensors"]
backend = "vulkan"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_DIR}"]

[engines.gamma.capabilities]
chat_completions = true
`, alphaScript, alphaScript, missingPath)
	writeExternalEnginesFile(t, m.svc, tomlDoc)

	// Cycle 0 (Installed) -> 1 (Recipes) -> 2 (External) via 'v'.
	_, cmd := m.Update(key('v'))
	drainTUICmds(t, m, cmd)
	if m.engines.view != 1 {
		t.Fatalf("after first 'v', engines.view = %d, want 1", m.engines.view)
	}
	_, cmd = m.Update(key('v'))
	drainTUICmds(t, m, cmd)
	if m.engines.view != 2 {
		t.Fatalf("after second 'v', engines.view = %d, want 2", m.engines.view)
	}
	if len(m.engines.external) != 3 {
		t.Fatalf("len(m.engines.external) = %d, want 3 (err=%q)", len(m.engines.external), m.engines.externalErr)
	}
	if m.engines.externalErr != "" {
		t.Fatalf("unexpected externalErr: %q", m.engines.externalErr)
	}

	// Render view and verify trust/capability labels and all three statuses.
	plain := ansiSGR.ReplaceAllString(m.viewEngines(), "")
	for _, want := range []string{
		"External Engines (user-managed)",
		"capabilities are operator-declared",
		"alpha", "available",
		"beta", "disabled",
		"gamma", "missing",
		"external:alpha",
	} {
		if !strings.Contains(plain, want) {
			t.Errorf("External Engines view missing %q\nview:\n%s", want, plain)
		}
	}

	// Reverse cycle via '[' returns to Recipes (1), then Installed (0), then External (2).
	_, cmd = m.Update(key('['))
	drainTUICmds(t, m, cmd)
	if m.engines.view != 1 {
		t.Fatalf("after '[', engines.view = %d, want 1", m.engines.view)
	}
	_, cmd = m.Update(key('['))
	drainTUICmds(t, m, cmd)
	if m.engines.view != 0 {
		t.Fatalf("after second '[', engines.view = %d, want 0", m.engines.view)
	}
	_, cmd = m.Update(key('['))
	drainTUICmds(t, m, cmd)
	if m.engines.view != 2 {
		t.Fatalf("after third '[', engines.view = %d, want 2", m.engines.view)
	}

	// Filter external engines.
	m.engines.filter = "gamma"
	if got := m.engines.rowCount(); got != 1 {
		t.Fatalf("filtered external rowCount = %d, want 1", got)
	}
	m.engines.filter = ""
	m.engines.cursor = 0 // alpha

	// Inspect selected external engine with Enter.
	_, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	vm, ok := m.modal.(*viewerModal)
	if !ok {
		t.Fatalf("Enter on external engine opened %T, want *viewerModal", m.modal)
	}
	for _, want := range []string{
		"external:alpha",
		"external (user-managed)",
		"operator-declared",
		alphaScript,
		"chat_completions, embeddings",
		"/health",
		"45s",
		"FOO=bar",
		"LLAMA_LOG_COLORS=0",
	} {
		if !strings.Contains(vm.text, want) {
			t.Errorf("inspect modal missing %q\nbody:\n%s", want, vm.text)
		}
	}
	assertNotExecuted(t, alphaMarker)

	// Origin formatter check for managed and external origins.
	if got := formatEngineOrigin(store.OriginRegistry); got != "verified registry" {
		t.Errorf("formatEngineOrigin(registry) = %q", got)
	}
	if got := formatEngineOrigin(store.OriginLocalBuild); got != "local build" {
		t.Errorf("formatEngineOrigin(local-build) = %q", got)
	}
	if got := formatEngineOrigin(store.OriginPrebuiltUpstream); got != "pinned prebuilt" {
		t.Errorf("formatEngineOrigin(prebuilt-upstream) = %q", got)
	}
	if got := formatEngineOrigin(adapters.OriginExternal); got != "external (user-managed)" {
		t.Errorf("formatEngineOrigin(external) = %q", got)
	}
}

func TestExternalEnginesValidationErrorBannerAndNonFatalStartup(t *testing.T) {
	paths := config.PathsFromRoot(t.TempDir())
	cfgPath := paths.ExternalEnginesFile()
	if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cfgPath, []byte("schema = 999\n[engines.bad]\nexecutable = \"relative/path\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// TUI startup MUST NOT fail on invalid external-engines.toml.
	svc, err := NewService(ServiceConfig{Paths: paths, Version: "test", DisableEmbeddedKeys: true})
	if err != nil {
		t.Fatalf("NewService failed on invalid external-engines.toml: %v", err)
	}
	if svc.ExternalEnginesErr() == nil {
		t.Fatal("expected ExternalEnginesErr() != nil for invalid external-engines.toml")
	}

	rt := NewRuntimeManager(svc)
	t.Cleanup(func() { _ = rt.ShutdownAll(context.Background()) })
	m := New(svc, rt, TabEngines)
	m.width = 120
	m.height = 36
	m.engines.view = 2

	drainTUICmds(t, m, m.refreshExternalEngines())
	if m.engines.externalErr == "" {
		t.Fatal("expected engines.externalErr to be populated")
	}
	banner := m.externalBannerLines()
	if len(banner) == 0 {
		t.Fatal("expected non-empty validation banner lines")
	}
	plain := ansiSGR.ReplaceAllString(m.viewEngines(), "")
	if !strings.Contains(plain, "external-engines.toml validation failed") {
		t.Errorf("External Engines view missing validation failure banner:\n%s", plain)
	}
	geom := m.tableGeometry()
	if geom == nil || geom.firstRowY != 6+m.buttonBarHeight()+len(banner) {
		t.Fatalf("tableGeometry() = %+v, want firstRowY = %d", geom, 6+m.buttonBarHeight()+len(banner))
	}

	// Fix external-engines.toml and press 'r' to reload.
	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "valid-srv")
	validTOML := fmt.Sprintf(`schema = 1

[engines.good]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.good.capabilities]
chat_completions = true
`, scriptPath)
	writeExternalEnginesFile(t, svc, validTOML)

	_, cmd := m.Update(key('r'))
	drainTUICmds(t, m, cmd)
	if m.engines.externalErr != "" {
		t.Fatalf("expected externalErr cleared after valid reload, got %q", m.engines.externalErr)
	}
	if len(m.engines.external) != 1 || m.engines.external[0].Name != "good" {
		t.Fatalf("expected 1 external engine 'good', got %+v", m.engines.external)
	}

	// Corrupt the file again and reload: last valid config MUST be preserved
	// while the validation banner reappears.
	writeExternalEnginesFile(t, svc, "not valid toml {{{")
	_, cmd = m.Update(key('r'))
	drainTUICmds(t, m, cmd)
	if m.engines.externalErr == "" {
		t.Fatal("expected externalErr after corrupting external-engines.toml")
	}
	if _, ok := svc.ExternalEngines().Engines["good"]; !ok {
		t.Fatal("last valid external engine config was not preserved after invalid reload")
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEnginesManagedLifecycleActionsDisabled(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.width = 120
	m.height = 36

	binDir := t.TempDir()
	scriptPath, _ := writeNoExecScript(t, binDir, "ext-bin")
	writeExternalEnginesFile(t, m.svc, fmt.Sprintf(`schema = 1
[engines.myext]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.myext.capabilities]
chat_completions = true
`, scriptPath))

	m.engines.view = 2
	drainTUICmds(t, m, m.refreshExternalEngines())

	managedKeys := []tea.KeyMsg{
		key('I'), key('R'), key('U'), key('W'),
		key('b'), key('p'), key('u'), key('P'),
		key('d'), {Type: tea.KeyDelete}, {Type: tea.KeyBackspace},
		key('A'), key('D'), key('a'), key('B'),
		key('x'), key('m'), key('S'),
	}
	for _, k := range managedKeys {
		m.modal = nil
		m.statusMsg = ""
		m.statusIsErr = false
		_, _ = m.Update(k)
		if m.modal != nil {
			t.Errorf("key %q unexpectedly opened modal %T in External view", k.String(), m.modal)
		}
		if !m.statusIsErr {
			t.Errorf("key %q did not set status error in External view", k.String())
		}
		if !strings.Contains(m.statusMsg, "user-managed") || !strings.Contains(m.statusMsg, "disabled") {
			t.Errorf("key %q statusMsg = %q, want user-managed + disabled explanation", k.String(), m.statusMsg)
		}
	}
}

func TestExternalEnginesDryRunExplain(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.width = 120
	m.height = 36

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "explain-bin")
	writeExternalEnginesFile(t, m.svc, fmt.Sprintf(`schema = 1
[engines.custom]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.custom.capabilities]
chat_completions = true
`, scriptPath))

	m.engines.view = 2
	drainTUICmds(t, m, m.refreshExternalEngines())

	// With no local models installed, 'e' reports a clear actionable message.
	_, cmd := m.Update(key('e'))
	drainTUICmds(t, m, cmd)
	if !m.statusIsErr || !strings.Contains(m.statusMsg, "No local models installed") {
		t.Fatalf("explain without models: statusIsErr=%v statusMsg=%q", m.statusIsErr, m.statusMsg)
	}

	// Seed one local GGUF model and press 'e' again: single model runs explain immediately.
	seedLocalGGUFModel(t, m.svc, "demo-gguf")
	_, cmd = m.Update(key('e'))
	drainTUICmds(t, m, cmd)
	vm, ok := m.modal.(*viewerModal)
	if !ok {
		t.Fatalf("explain with local model opened %T (status=%q), want *viewerModal", m.modal, m.statusMsg)
	}
	if !strings.Contains(vm.text, "external:custom") && !strings.Contains(vm.text, "custom") {
		t.Errorf("explain modal missing engine name:\n%s", vm.text)
	}
	if !strings.Contains(vm.text, scriptPath) {
		t.Errorf("explain modal missing executable path %s:\n%s", scriptPath, vm.text)
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEngineRunFormPickerAndCatalogOptions(t *testing.T) {
	ctx := context.Background()
	m := newTestModel(t, TabCatalog)
	m.width = 120
	m.height = 36

	// Seed one active managed engine.
	if err := m.svc.Stores().EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Installs["digest-cpu"] = store.EngineInstall{
			Digest:  "digest-cpu",
			Name:    "llama.cpp",
			Variant: "cpu-avx2",
			Backend: "cpu",
			Version: "b5000",
			Origin:  store.OriginRegistry,
		}
		doc.Pointers["llama.cpp/cpu-avx2"] = store.EnginePointer{ActiveDigest: "digest-cpu"}
		return nil
	}); err != nil {
		t.Fatalf("seed engineInventory: %v", err)
	}

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "vllm-wrapper")
	writeExternalEnginesFile(t, m.svc, fmt.Sprintf(`schema = 1

[engines.my-vllm]
executable = %q
formats = ["safetensors"]
backend = "cuda"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_DIR}"]

[engines.my-vllm.capabilities]
chat_completions = true

[engines.disabled-srv]
enabled = false
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.disabled-srv.capabilities]
chat_completions = true
`, scriptPath, scriptPath))

	// Catalog policy options include enabled external engines and exclude disabled ones.
	opts, idx := m.catalogEnginePolicyOptions("auto")
	want := []string{"auto", "llama.cpp/cpu-avx2", "external:my-vllm"}
	if !reflect.DeepEqual(opts, want) || idx != 0 {
		t.Fatalf("catalogEnginePolicyOptions(auto) = (%v, %d), want (%v, 0)", opts, idx, want)
	}

	// Selecting an existing external policy pre-selects it.
	opts, idx = m.catalogEnginePolicyOptions("external:my-vllm")
	if idx != 2 || opts[idx] != "external:my-vllm" {
		t.Fatalf("catalogEnginePolicyOptions(external:my-vllm) = (%v, %d), want idx 2", opts, idx)
	}

	// Existing disabled external policy is preserved at the end so editing does not overwrite it.
	opts, idx = m.catalogEnginePolicyOptions("external:disabled-srv")
	if idx != len(opts)-1 || opts[idx] != "external:disabled-srv" {
		t.Fatalf("catalogEnginePolicyOptions(external:disabled-srv) = (%v, %d)", opts, idx)
	}

	// openRunForm keeps "engine family" as fieldText and offers external:<name> in its picker.
	m.openRunForm("demo")
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("openRunForm opened %T, want *formModal", m.modal)
	}
	ef := fm.findField("engine family")
	if ef == nil || ef.Kind != fieldText {
		t.Fatalf("engine family field = %+v, want fieldText", ef)
	}
	if ef.onPick == nil {
		t.Fatal("engine family field missing onPick engine picker")
	}
	if vf := fm.findField("variant"); vf != nil {
		vf.input.SetValue("cpu-avx2")
	}
	if bf := fm.findField("engine-bin"); bf != nil {
		bf.input.SetValue("/tmp/old")
	}
	ef.onPick(m, fm)
	pm, ok := m.modal.(*paletteModal)
	if !ok {
		t.Fatalf("engine picker opened %T, want *paletteModal", m.modal)
	}
	var picked bool
	for _, a := range pm.actions {
		if a.Title == "external:my-vllm" {
			a.Run(m)
			picked = true
			break
		}
	}
	if !picked {
		t.Fatalf("external:my-vllm missing from run engine picker actions: %+v", pm.actions)
	}
	if got := fm.findField("engine family").text(); got != "external:my-vllm" {
		t.Errorf("engine family after pick = %q, want external:my-vllm", got)
	}
	if got := fm.findField("variant").text(); got != "" {
		t.Errorf("variant after external pick = %q, want empty", got)
	}
	if got := fm.findField("engine-bin").text(); got != "" {
		t.Errorf("engine-bin after external pick = %q, want empty", got)
	}

	// openRunFormFromCatalog preserves external:<name> with empty variant.
	m.openRunFormFromCatalog(store.DownloadableModel{
		ID:           "ext-entry",
		HFRef:        "local:demo",
		EnginePolicy: "external:my-vllm",
	})
	cfm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("openRunFormFromCatalog opened %T, want *formModal", m.modal)
	}
	if got := cfm.findField("engine family").text(); got != "external:my-vllm" {
		t.Errorf("catalog run form engine family = %q, want external:my-vllm", got)
	}
	if got := cfm.findField("variant").text(); got != "" {
		t.Errorf("catalog run form variant = %q, want empty", got)
	}

	// ListCatalog gives an external-specific status message for missing external engines.
	seedLocalGGUFModel(t, m.svc, "demo-cat")
	if err := m.svc.UpsertCatalogEntry(ctx, store.DownloadableModel{
		ID:            "broken-ext",
		HFRef:         "local:demo-cat",
		EnginePolicy:  "external:nonexistent",
		RouterExposed: true,
	}); err != nil {
		t.Fatalf("UpsertCatalogEntry: %v", err)
	}
	rows, err := m.svc.ListCatalog(ctx)
	if err != nil {
		t.Fatalf("ListCatalog: %v", err)
	}
	var foundRow *CatalogRow
	for i := range rows {
		if rows[i].Model.ID == "broken-ext" {
			foundRow = &rows[i]
			break
		}
	}
	if foundRow == nil {
		t.Fatal("broken-ext catalog row missing")
	}
	if !strings.HasPrefix(foundRow.Status, "External engine · ") {
		t.Errorf("broken external catalog row status = %q, want 'External engine · ...'", foundRow.Status)
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEngineRuntimeResolutionLedgerAndReloadSafety(t *testing.T) {
	ctx := context.Background()
	svc, rt := newTestRuntime(t)

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "rt-ext")
	writeExternalEnginesFile(t, svc, fmt.Sprintf(`schema = 1

[engines.rt-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.rt-ext.capabilities]
chat_completions = true
`, scriptPath))
	if err := svc.ReloadExternalEngines(); err != nil {
		t.Fatalf("ReloadExternalEngines: %v", err)
	}
	modelSet := seedLocalGGUFModel(t, svc, "rt-model")

	// ResolveWorkloadWithAdapter returns external workload + matching immutable adapter.
	w, adapter, err := svc.ResolveWorkloadWithAdapter(ctx, WorkloadRequest{
		Set:          modelSet,
		EngineFamily: "external:rt-ext",
	})
	if err != nil {
		t.Fatalf("ResolveWorkloadWithAdapter: %v", err)
	}
	if w.Engine.Origin != adapters.OriginExternal {
		t.Errorf("workload Engine.Origin = %q, want %q", w.Engine.Origin, adapters.OriginExternal)
	}
	if adapter == nil {
		t.Fatal("ResolveWorkloadWithAdapter returned nil adapter")
	}
	if _, ok := adapter.(*external.Adapter); !ok {
		t.Fatalf("adapter type = %T, want *external.Adapter", adapter)
	}

	// Registering external catalog adapters on a supervisor works cleanly.
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:    svc.Paths(),
		Store:    svc.Stores(),
		Registry: svc.AdapterRegistry(),
	})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}
	entries := []router.CatalogEntry{
		{
			PublicID:     "ext-cat",
			Workload:     w,
			Adapter:      adapter,
			ExclusiveAll: true,
		},
	}
	internalapp.PinCatalogAdapters(sup, entries)

	// untrackedLedgerBackend MUST NOT disable the ledger solely because an
	// external entry has ExclusiveAll == true.
	if got := untrackedLedgerBackend(entries, nil); got != "" {
		t.Errorf("untrackedLedgerBackend(ExclusiveAll external entry) = %q, want empty", got)
	}

	// ExplainRun succeeds for external:<name> without executing the binary.
	report, err := rt.ExplainRun(ctx, RunModelOpts{
		Ref:          "local:rt-model",
		EngineFamily: "external:rt-ext",
	})
	if err != nil {
		t.Fatalf("ExplainRun: %v", err)
	}
	if !strings.Contains(report, scriptPath) {
		t.Errorf("ExplainRun report missing executable path %s:\n%s", scriptPath, report)
	}
	assertNotExecuted(t, markerPath)

	// Invalid reload of external-engines.toml during ReloadServerCatalog returns
	// an error and preserves the last valid external engine configuration.
	writeExternalEnginesFile(t, svc, "invalid = [toml")
	if _, _, err := rt.ReloadServerCatalog(ctx); err == nil {
		t.Fatal("expected ReloadServerCatalog to fail on invalid external-engines.toml")
	}
	if _, ok := svc.ExternalEngines().Engines["rt-ext"]; !ok {
		t.Fatal("last valid external engine 'rt-ext' lost after failed ReloadServerCatalog")
	}
}

func TestExternalEnginePresetsAllValid(t *testing.T) {
	byLabel := map[string]config.ExternalEngineConfig{}
	for _, p := range externalEnginePresets {
		def := presetToExternalConfig(p)
		def.Executable = "/usr/local/bin/example-server"
		if err := config.ValidateExternalEngine("preset-check", def); err != nil {
			t.Errorf("preset %q failed ValidateExternalEngine: %v", p.Label, err)
		}
		byLabel[p.Label] = def
	}

	// H2: llama.cpp main_gpu and tensor_split presets must explicitly set --split-mode.
	llamaDef, ok := byLabel["llama.cpp"]
	if !ok {
		t.Fatal("missing llama.cpp preset")
	}
	wantOpt := map[string][]string{
		"main_gpu":     {"--split-mode", "none", "--main-gpu", "${MAIN_GPU}"},
		"tensor_split": {"--split-mode", "layer", "--tensor-split", "${TENSOR_SPLIT}"},
	}
	foundOpt := map[string][]string{}
	for _, grp := range llamaDef.OptionalArgs {
		foundOpt[grp.When] = grp.Args
	}
	for when, wantArgs := range wantOpt {
		if !reflect.DeepEqual(foundOpt[when], wantArgs) {
			t.Errorf("llama.cpp preset optional_args[%q] = %q, want %q", when, foundOpt[when], wantArgs)
		}
	}

	// H2: vllm, sglang, mistral.rs presets must not pin an unrequested gpu_index.
	for _, label := range []string{"vllm", "sglang", "mistral.rs"} {
		def, ok := byLabel[label]
		if !ok {
			t.Fatalf("missing %s preset", label)
		}
		if def.Resources.GPUIndex != nil {
			t.Errorf("preset %q unexpectedly set Resources.GPUIndex = %d", label, *def.Resources.GPUIndex)
		}
	}
}

func TestSplitAndJoinExternalArgs(t *testing.T) {
	longVal := strings.Repeat("segment-0123456789-", 35) // > 600 chars
	in := []string{
		"--host", "${HOST}",
		"--port", "${PORT}",
		"--model", "/path with spaces/model.gguf",
		"--empty", "",
		"--quotes", `a"b'c`,
		"--backslash", `dir\sub\file`,
		"--literal-escapes", `\n\r\t\\`,
		"--control-ws", "line1\nline2\r\tindented",
		"--unicode-ws", "nbsp\u00a0ideographic\u3000space",
		"--long", longVal,
	}
	joined := joinExternalArgs(in)
	if len(joined) <= 512 {
		t.Fatalf("expected joined argv > 512 chars, got %d", len(joined))
	}
	got, err := splitExternalArgs(joined)
	if err != nil {
		t.Fatalf("splitExternalArgs(%q): %v", joined, err)
	}
	if !reflect.DeepEqual(got, in) {
		t.Fatalf("round-trip mismatch:\n got: %#v\nwant: %#v", got, in)
	}
	if _, err := splitExternalArgs(`--model "unterminated`); err == nil {
		t.Fatal("expected error for unterminated quote")
	}
	if _, err := splitExternalArgs(`--model 'unterminated`); err == nil {
		t.Fatal("expected error for unterminated single quote")
	}
	if _, err := splitExternalArgs(`--model trailing\`); err == nil {
		t.Fatal("expected error for trailing backslash")
	}
}

func TestExternalEngineFormLosslessLongArgsEdit(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.width = 120
	m.height = 36

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "long-args-bin")

	origArgs := []string{
		"--host", "${HOST}",
		"--port", "${PORT}",
		"--model", "${MODEL_PATH}",
		"--empty-flag", "",
		"--spaces", "alpha beta\tgamma",
		"--quotes", `say "hi" 'there'`,
		"--slash", `C:\models\foo`,
		"--unicode", "a\u00a0b\u3000c",
		"--long-a", strings.Repeat("A", 300),
		"--long-b", strings.Repeat("B", 300),
	}
	def := config.ExternalEngineConfig{
		Description: "Long args test",
		Executable:  scriptPath,
		Formats:     []string{"gguf"},
		Backend:     "cpu",
		Args:        origArgs,
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	}
	if err := m.svc.SaveExternalEngine(context.Background(), "long-ext", def, false); err != nil {
		t.Fatalf("SaveExternalEngine: %v", err)
	}
	m.engines.view = 2
	drainTUICmds(t, m, m.refreshExternalEngines())

	_, _ = m.Update(key('E'))
	editForm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("'E' opened %T, want *formModal", m.modal)
	}
	argsField := editForm.findField("args")
	if argsField == nil {
		t.Fatal("args field missing in edit form")
	}
	if argsField.input.CharLimit != 0 {
		t.Fatalf("args CharLimit = %d, want 0 (unlimited)", argsField.input.CharLimit)
	}
	if len(argsField.text()) <= 512 {
		t.Fatalf("args field was truncated to %d chars", len(argsField.text()))
	}

	// Edit an unrelated field and submit; argv must survive 100% intact.
	editForm.findField("description").input.SetValue("Long args edited")
	cmd, closed := editForm.submitForm(m)
	if !closed {
		t.Fatalf("expected valid edit to close modal; args err=%q", argsField.Error)
	}
	m.modal = nil
	drainTUICmds(t, m, cmd)

	reloaded, err := config.LoadExternalEngines(m.svc.BasePaths().ExternalEnginesFile())
	if err != nil {
		t.Fatalf("LoadExternalEngines: %v", err)
	}
	gotDef := reloaded.Engines["long-ext"]
	if !reflect.DeepEqual(gotDef.Args, origArgs) {
		t.Fatalf("lossless args edit failed:\n got: %#v\nwant: %#v", gotDef.Args, origArgs)
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEnginesSecretEnvRejectionAndInMemoryRedaction(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.width = 120
	m.height = 36

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "secret-env-bin")

	// Wave A validation MUST reject secret-looking env keys in external-engines.toml.
	secretTOML := fmt.Sprintf(`schema = 1

[engines.secret-srv]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.secret-srv.capabilities]
chat_completions = true

[engines.secret-srv.environment]
FOO = "bar"
OPENAI_API_KEY = "super-secret-value"
MY_TOKEN = "tok-123"
`, scriptPath)
	cfgPath := writeExternalEnginesFile(t, m.svc, secretTOML)
	if _, err := config.LoadExternalEngines(cfgPath); err == nil {
		t.Fatal("expected LoadExternalEngines to reject OPENAI_API_KEY / MY_TOKEN")
	}

	m.engines.view = 2
	drainTUICmds(t, m, m.refreshExternalEngines())
	if m.engines.externalErr == "" {
		t.Fatal("expected TUI externalErr to report rejected secret env vars")
	}
	if strings.Contains(m.engines.externalErr, "super-secret-value") || strings.Contains(m.engines.externalErr, "tok-123") {
		t.Fatalf("externalErr leaked secret value: %q", m.engines.externalErr)
	}

	// Defense-in-depth: in-memory redaction helpers MUST redact sensitive keys
	// without leaking plaintext values.
	rawEnv := map[string]string{
		"FOO":            "bar",
		"OPENAI_API_KEY": "super-secret-value",
		"MY_TOKEN":       "tok-123",
	}
	formatted := formatRedactedExternalEnv(rawEnv)
	wantFormatted := []string{
		"FOO=bar",
		"MY_TOKEN=<redacted>",
		"OPENAI_API_KEY=<redacted>",
	}
	if !reflect.DeepEqual(formatted, wantFormatted) {
		t.Fatalf("formatRedactedExternalEnv = %q, want %q", formatted, wantFormatted)
	}
	st := config.InspectExternalEngine("secret-srv", config.ExternalEngineConfig{
		Executable:  scriptPath,
		Formats:     []string{"gguf"},
		Backend:     "cpu",
		Args:        []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
		Environment: rawEnv,
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	})
	if st.Config.Environment["OPENAI_API_KEY"] != "<redacted>" || st.Config.Environment["MY_TOKEN"] != "<redacted>" {
		t.Fatalf("InspectExternalEngine did not redact sensitive env vars: %+v", st.Config.Environment)
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEnginesAddEditToggleAndPalette(t *testing.T) {
	m := newTestModel(t, TabDashboard)
	m.width = 120
	m.height = 36

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "custom-llama")

	// Open via the Command Palette from Dashboard.
	var paletteFound bool
	for _, act := range m.paletteActions() {
		if act.Title == "Add external engine" {
			paletteFound = true
			_ = act.Run(m)
			break
		}
	}
	if !paletteFound {
		t.Fatal("expected 'Add external engine' action in command palette")
	}
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("palette 'Add external engine' opened %T, want *formModal", m.modal)
	}

	// Cycle template preset to "llama.cpp" (index 1).
	tmplField := fm.findField("template")
	if tmplField == nil {
		t.Fatal("expected template choice field in add form")
	}
	tmplField.cycleRight()
	if got := tmplField.options[tmplField.idx]; got != "llama.cpp" {
		t.Fatalf("template after cycleRight = %q, want llama.cpp", got)
	}
	if !strings.Contains(fm.findField("args").text(), "--alias ${MODEL_ID}") {
		t.Fatalf("llama.cpp preset did not update args: %q", fm.findField("args").text())
	}

	// Inline validation rejects reserved engine name and relative executable.
	fm.findField("name").input.SetValue("auto")
	fm.findField("executable").input.SetValue("relative/llama-server")
	cmd, closed := fm.submitForm(m)
	if closed || cmd != nil {
		t.Fatalf("expected invalid submission to keep modal open, closed=%v cmd=%v", closed, cmd)
	}
	if fm.findField("name").Error == "" {
		t.Fatal("expected inline error on reserved name 'auto'")
	}

	// Fix name & executable, submit cleanly.
	fm.findField("name").input.SetValue("my-llama")
	fm.findField("executable").input.SetValue(scriptPath)
	fm.findField("description").input.SetValue("Local fork")
	fm.findField("vram mib").input.SetValue("8192")
	cmd, closed = fm.submitForm(m)
	if !closed {
		t.Fatalf("expected valid form submission to close modal; errors: name=%q exec=%q args=%q",
			fm.findField("name").Error, fm.findField("executable").Error, fm.findField("args").Error)
	}
	m.modal = nil
	drainTUICmds(t, m, cmd)

	// Adding switches to Engines -> External view and persists to external-engines.toml.
	if m.tab != TabEngines || m.engines.view != 2 {
		t.Fatalf("after add: tab=%v view=%d, want TabEngines view 2", m.tab, m.engines.view)
	}
	if len(m.engines.external) != 1 || m.engines.external[0].Name != "my-llama" {
		t.Fatalf("expected 1 external engine 'my-llama', got %+v", m.engines.external)
	}
	if m.engines.external[0].Status != "available" {
		t.Fatalf("status = %q, want available", m.engines.external[0].Status)
	}
	if len(m.engines.external[0].OptionalArgs) == 0 {
		t.Fatal("expected llama.cpp preset optional_args to be saved")
	}
	assertNotExecuted(t, markerPath)

	// H5: Verify TUI-saved external-engines.toml uses 0600 permissions.
	cfgPath := m.svc.BasePaths().ExternalEnginesFile()
	if info, err := os.Stat(cfgPath); err != nil {
		t.Fatalf("stat %s: %v", cfgPath, err)
	} else if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("after TUI add, external-engines.toml mode = %04o, want 0600", perm)
	}

	// Verify on-disk TOML reloads cleanly and includes preset optional_args & vram_mib.
	loaded, err := config.LoadExternalEngines(cfgPath)
	if err != nil {
		t.Fatalf("LoadExternalEngines after TUI save: %v", err)
	}
	savedDef, exists := loaded.Engines["my-llama"]
	if !exists {
		t.Fatal("saved external engine 'my-llama' missing on disk")
	}
	if savedDef.Resources.VRAMMiB != 8192 {
		t.Fatalf("saved vram_mib = %d, want 8192", savedDef.Resources.VRAMMiB)
	}

	// Inject hand-edited fields (environment, defaults, ram_mib) on disk, reload,
	// and verify Edit ('E') preserves them losslessly.
	savedDef.Environment = map[string]string{"LLAMA_LOG_COLORS": "0"}
	savedDef.Defaults.ContextSize = 8192
	savedDef.Resources.RAMMiB = 4096
	loaded.Engines["my-llama"] = savedDef
	if err := config.SaveExternalEngines(cfgPath, loaded); err != nil {
		t.Fatalf("SaveExternalEngines: %v", err)
	}
	drainTUICmds(t, m, m.refreshExternalEngines())

	_, _ = m.Update(key('E'))
	editForm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("'E' opened %T, want *formModal", m.modal)
	}
	editForm.findField("description").input.SetValue("Updated fork")
	cmd, closed = editForm.submitForm(m)
	if !closed {
		t.Fatal("expected valid edit submission to close modal")
	}
	m.modal = nil
	drainTUICmds(t, m, cmd)

	if info, err := os.Stat(cfgPath); err != nil {
		t.Fatalf("stat after edit: %v", err)
	} else if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("after TUI edit, external-engines.toml mode = %04o, want 0600", perm)
	}

	reloaded, err := config.LoadExternalEngines(cfgPath)
	if err != nil {
		t.Fatalf("LoadExternalEngines after edit: %v", err)
	}
	editedDef := reloaded.Engines["my-llama"]
	if editedDef.Description != "Updated fork" {
		t.Fatalf("description = %q, want 'Updated fork'", editedDef.Description)
	}
	if editedDef.Environment["LLAMA_LOG_COLORS"] != "0" || editedDef.Defaults.ContextSize != 8192 || editedDef.Resources.RAMMiB != 4096 {
		t.Fatalf("edit did not preserve advanced fields: env=%v defaults=%+v resources=%+v",
			editedDef.Environment, editedDef.Defaults, editedDef.Resources)
	}
	if len(editedDef.OptionalArgs) == 0 {
		t.Fatal("edit dropped optional_args")
	}

	// Toggle ('t') disables and re-enables the selected engine, preserving 0600 perms.
	_, cmd = m.Update(key('t'))
	drainTUICmds(t, m, cmd)
	if m.engines.external[0].Enabled || m.engines.external[0].Status != "disabled" {
		t.Fatalf("after toggle off: enabled=%v status=%q, want false/disabled",
			m.engines.external[0].Enabled, m.engines.external[0].Status)
	}
	if info, err := os.Stat(cfgPath); err != nil {
		t.Fatalf("stat after toggle: %v", err)
	} else if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("after TUI toggle, external-engines.toml mode = %04o, want 0600", perm)
	}
	_, cmd = m.Update(key('t'))
	drainTUICmds(t, m, cmd)
	if !m.engines.external[0].Enabled || m.engines.external[0].Status != "available" {
		t.Fatalf("after toggle on: enabled=%v status=%q, want true/available",
			m.engines.external[0].Enabled, m.engines.external[0].Status)
	}

	// Pressing 'n' in External view opens the Add form and rejects duplicate name.
	_, _ = m.Update(key('n'))
	addForm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("'n' opened %T, want *formModal", m.modal)
	}
	addForm.findField("name").input.SetValue("my-llama")
	addForm.findField("executable").input.SetValue(scriptPath)
	_, closed = addForm.submitForm(m)
	if closed || !strings.Contains(addForm.findField("name").Error, "already exists") {
		t.Fatalf("expected duplicate name inline error, closed=%v err=%q", closed, addForm.findField("name").Error)
	}

	// SaveExternalEngine refuses to clobber a corrupted external-engines.toml.
	writeExternalEnginesFile(t, m.svc, "corrupted = [toml")
	if err := m.svc.SaveExternalEngine(context.Background(), "second", editedDef, false); err == nil {
		t.Fatal("expected SaveExternalEngine to refuse overwriting invalid external-engines.toml")
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEngineSingleSnapshotAndDigestPruning(t *testing.T) {
	ctx := context.Background()
	svc, rt := newTestRuntime(t)

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "prune-ext")
	writeExternalEnginesFile(t, svc, fmt.Sprintf(`schema = 1

[engines.prune-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.prune-ext.health]
startup_timeout = "7m"

[engines.prune-ext.capabilities]
chat_completions = true
`, scriptPath))
	if err := svc.ReloadExternalEngines(); err != nil {
		t.Fatalf("ReloadExternalEngines: %v", err)
	}

	modelSet := seedLocalGGUFModel(t, svc, "prune-model")
	if err := svc.UpsertCatalogEntry(ctx, store.DownloadableModel{
		ID:            "prune-model",
		HFRef:         "local:prune-model",
		EnginePolicy:  "external:prune-ext",
		RouterExposed: true,
	}); err != nil {
		t.Fatalf("UpsertCatalogEntry: %v", err)
	}

	oldWorkload, _, err := svc.ResolveWorkloadWithAdapter(ctx, WorkloadRequest{
		Set:          modelSet,
		EngineFamily: "external:prune-ext",
	})
	if err != nil {
		t.Fatalf("ResolveWorkloadWithAdapter(old): %v", err)
	}

	zero := 0
	if err := rt.StartServer(ctx, ServerStartOpts{Host: "127.0.0.1", Port: &zero}); err != nil {
		t.Fatalf("StartServer: %v", err)
	}
	t.Cleanup(func() { _ = rt.StopServer(context.Background()) })

	rt.mu.Lock()
	sup := rt.serverSup
	rt.mu.Unlock()
	if sup == nil {
		t.Fatal("expected serverSup to be non-nil while server is running")
	}
	if got := sup.EffectiveStartupTimeout(oldWorkload); got != 7*time.Minute {
		t.Fatalf("before reload: EffectiveStartupTimeout(old) = %s, want 7m", got)
	}

	// Update startup_timeout from 7m -> 4m so the external identity digest changes,
	// then reload the server catalog. The stale old digest adapter MUST be pruned
	// while the new digest adapter is active.
	writeExternalEnginesFile(t, svc, fmt.Sprintf(`schema = 1

[engines.prune-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.prune-ext.health]
startup_timeout = "4m"

[engines.prune-ext.capabilities]
chat_completions = true
`, scriptPath))

	// A valid change to external-engines.toml is only a candidate until
	// the entire router catalog has been prepared and accepted.
	path := svc.Paths().DownloadableModelsPath()
	if err := os.Rename(path, path+".saved"); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(path, 0o700); err != nil {
		t.Fatal(err)
	}
	if _, _, err := rt.ReloadServerCatalog(ctx); err == nil {
		t.Fatal("expected an unreadable catalog to fail the reload")
	}
	if got := svc.ExternalEngines().Engines["prune-ext"].Health.StartupTimeout; got != "7m" {
		t.Fatalf("failed preparation changed the service snapshot to %q", got)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path+".saved", path); err != nil {
		t.Fatal(err)
	}

	// Force rejection after resolution. Check both the unpinned registry
	// and the candidate digest to catch even a partially installed adapter.
	candidate, err := svc.readExternalEngines()
	if err != nil {
		t.Fatal(err)
	}
	plan, err := svc.workloadsWithExternal(&candidate).PrepareServeCatalog(ctx)
	if err != nil || len(plan.Entries) != 1 || !plan.Entries[0].Provisioned {
		t.Fatalf("candidate catalog: %+v, %v", plan, err)
	}
	workload := plan.Entries[0].Workload
	plan.Entries = append(plan.Entries, plan.Entries[0])
	if err := plan.Reload(rt.rt, sup, candidate); err == nil {
		t.Fatal("router accepted duplicate IDs")
	}
	for _, digest := range []string{"", workload.Engine.Digest} {
		workload.Engine.Digest = digest
		if got := sup.EffectiveStartupTimeout(workload); got != 7*time.Minute {
			t.Fatalf("rejected reload changed supervisor timeout to %s for %q", got, digest)
		}
	}
	if snap := rt.ServerStatus().Metrics; snap.CatalogReloadFailuresTotal != 2 || snap.CatalogReloadsTotal != 0 {
		t.Fatalf("reload metrics after preparation and validation failures: %+v", snap)
	}

	if _, _, err := rt.ReloadServerCatalog(ctx); err != nil {
		t.Fatalf("ReloadServerCatalog: %v", err)
	}
	if got := svc.ExternalEngines().Engines["prune-ext"].Health.StartupTimeout; got != "4m" {
		t.Fatalf("successful reload did not commit the candidate: %q", got)
	}
	newWorkload, _, err := svc.ResolveWorkloadWithAdapter(ctx, WorkloadRequest{
		Set:          modelSet,
		EngineFamily: "external:prune-ext",
	})
	if err != nil {
		t.Fatalf("ResolveWorkloadWithAdapter(new): %v", err)
	}
	if newWorkload.Engine.Digest == oldWorkload.Engine.Digest {
		t.Fatal("expected external identity digest to change after startup_timeout edit")
	}
	if got := sup.EffectiveStartupTimeout(newWorkload); got != 4*time.Minute {
		t.Fatalf("after reload: EffectiveStartupTimeout(new) = %s, want 4m", got)
	}
	// Old digest was pruned, so looking up oldWorkload falls back to the registry's
	// updated external:prune-ext adapter (4m) rather than retaining the stale 7m adapter.
	if got := sup.EffectiveStartupTimeout(oldWorkload); got != 4*time.Minute {
		t.Fatalf("after reload: EffectiveStartupTimeout(stale old digest) = %s, want 4m (stale digest adapter was not pruned)", got)
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEngineStartupTimeoutPrecedenceAndDetach(t *testing.T) {
	ctx := context.Background()
	svc, rt := newTestRuntime(t)

	binDir := t.TempDir()
	scriptPath, markerPath := writeNoExecScript(t, binDir, "slow-ext")
	writeExternalEnginesFile(t, svc, fmt.Sprintf(`schema = 1

[engines.slow-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.slow-ext.health]
startup_timeout = "10m"

[engines.slow-ext.capabilities]
chat_completions = true
`, scriptPath))
	if err := svc.ReloadExternalEngines(); err != nil {
		t.Fatalf("ReloadExternalEngines: %v", err)
	}
	modelSet := seedLocalGGUFModel(t, svc, "slow-model")
	w, extAdapter, err := svc.ResolveWorkloadWithAdapter(ctx, WorkloadRequest{
		Set:          modelSet,
		EngineFamily: "external:slow-ext",
	})
	if err != nil {
		t.Fatalf("ResolveWorkloadWithAdapter: %v", err)
	}

	// Unspecified startupTimeout (0) MUST defer to the external adapter's 10m timeout.
	supDefault, err := svc.NewSupervisorWithTimeout(0, nil)
	if err != nil {
		t.Fatalf("NewSupervisorWithTimeout(0): %v", err)
	}
	supDefault.RegisterDigestAdapter(w.Engine.Digest, extAdapter)
	if got := supDefault.EffectiveStartupTimeout(w); got != 10*time.Minute {
		t.Fatalf("supervisor default EffectiveStartupTimeout = %s, want 10m", got)
	}

	// Explicit startupTimeout (45s) MUST override the external adapter's 10m timeout.
	supExplicit, err := svc.NewSupervisorWithTimeout(45*time.Second, nil)
	if err != nil {
		t.Fatalf("NewSupervisorWithTimeout(45s): %v", err)
	}
	supExplicit.RegisterDigestAdapter(w.Engine.Digest, extAdapter)
	if got := supExplicit.EffectiveStartupTimeout(w); got != 45*time.Second {
		t.Fatalf("supervisor explicit EffectiveStartupTimeout = %s, want 45s", got)
	}

	// Detached TUI run helper propagates external health.startup_timeout (10m)
	// into the readiness deadline (10m + 30s = 10m30s), while explicit overrides win.
	if got := rt.detachedRunStartupTimeout(RunModelOpts{EngineFamily: "external:slow-ext"}); got != 10*time.Minute {
		t.Fatalf("detachedRunStartupTimeout(default) = %s, want 10m", got)
	}
	if got := detachedRunReadinessDeadline(10 * time.Minute); got != 10*time.Minute+30*time.Second {
		t.Fatalf("detachedRunReadinessDeadline(10m) = %s, want 10m30s", got)
	}
	if got := rt.detachedRunStartupTimeout(RunModelOpts{EngineFamily: "external:slow-ext", StartupTimeout: 90 * time.Second}); got != 90*time.Second {
		t.Fatalf("detachedRunStartupTimeout(explicit 90s) = %s, want 90s", got)
	}
	if got := detachedRunReadinessDeadline(90 * time.Second); got != supervisor.DefaultStartupTimeout+30*time.Second {
		t.Fatalf("detachedRunReadinessDeadline(90s) = %s, want %s", got, supervisor.DefaultStartupTimeout+30*time.Second)
	}
	if got := rt.detachedRunStartupTimeout(RunModelOpts{EngineFamily: "external:slow-ext", StartupTimeout: 12 * time.Minute}); got != 12*time.Minute {
		t.Fatalf("detachedRunStartupTimeout(explicit 12m) = %s, want 12m", got)
	}
	if got := detachedRunReadinessDeadline(12 * time.Minute); got != 12*time.Minute+30*time.Second {
		t.Fatalf("detachedRunReadinessDeadline(12m) = %s, want 12m30s", got)
	}
	assertNotExecuted(t, markerPath)
}

func TestExternalEngineBenchOptimizeParityAndEngineBinConflict(t *testing.T) {
	ctx := context.Background()
	paths := config.PathsFromRoot(t.TempDir())
	loader, err := fake.NewLoader(fake.LoaderConfig{
		Server: fake.ServerConfig{ModelID: "upstream-custom-id"},
	})
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })
	svc, err := NewService(ServiceConfig{
		Paths:               paths,
		Version:             "test",
		DisableEmbeddedKeys: true,
		LoaderOverride:      loader,
	})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	rt := NewRuntimeManager(svc)
	t.Cleanup(func() { _ = rt.ShutdownAll(context.Background()) })

	binDir := t.TempDir()
	chatBin, chatMarker := writeNoExecScript(t, binDir, "chat-ext")
	embedBin, embedMarker := writeNoExecScript(t, binDir, "embed-ext")
	writeExternalEnginesFile(t, svc, fmt.Sprintf(`schema = 1

[engines.chat-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
upstream_model_id = "upstream-custom-id"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.chat-ext.defaults]
context_size = 512
parallel_slots = 2
gpu_layers = 0

[[engines.chat-ext.optional_args]]
when = "parallel_slots"
args = ["--parallel", "${PARALLEL_SLOTS}"]

[[engines.chat-ext.optional_args]]
when = "context_size"
args = ["--ctx-size", "${CONTEXT_SIZE}"]

[engines.chat-ext.capabilities]
chat_completions = true

[engines.embed-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.embed-ext.capabilities]
embeddings = true

[engines.st-ext]
executable = %q
formats = ["safetensors"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_DIR}"]

[engines.st-ext.capabilities]
chat_completions = true
`, chatBin, embedBin, chatBin))
	if err := svc.ReloadExternalEngines(); err != nil {
		t.Fatalf("ReloadExternalEngines: %v", err)
	}
	seedLocalGGUFModel(t, svc, "bench-gguf")

	// M11: --engine external:<name> + --engine-bin MUST fail in run, explain, bench, and optimize.
	if _, err := rt.ExplainRun(ctx, RunModelOpts{
		Ref:          "local:bench-gguf",
		EngineFamily: "external:chat-ext",
		EngineBin:    chatBin,
	}); err == nil || !strings.Contains(err.Error(), "cannot be combined with --engine-bin") {
		t.Fatalf("ExplainRun external+engine-bin err = %v, want conflict error", err)
	}
	if _, err := rt.StartModelRun(ctx, RunModelOpts{
		Ref:          "local:bench-gguf",
		EngineFamily: "external:chat-ext",
		EngineBin:    chatBin,
	}); err == nil || !strings.Contains(err.Error(), "cannot be combined with --engine-bin") {
		t.Fatalf("StartModelRun external+engine-bin err = %v, want conflict error", err)
	}
	if _, err := svc.RunBenchmark(ctx, BenchRunOpts{
		Query:        "local:bench-gguf",
		EngineFamily: "external:chat-ext",
		EngineBin:    chatBin,
	}); err == nil || !strings.Contains(err.Error(), "cannot be combined with --engine-bin") {
		t.Fatalf("RunBenchmark external+engine-bin err = %v, want conflict error", err)
	}
	if _, err := svc.RunBenchmark(ctx, BenchRunOpts{
		Query:        "local:bench-gguf",
		EngineFamily: "external:chat-ext",
		LlamaBench:   chatBin,
	}); err == nil || !strings.Contains(err.Error(), "--llama-bench") {
		t.Fatalf("RunBenchmark external+llama-bench err = %v, want conflict error", err)
	}
	if _, err := svc.RunOptimize(ctx, OptimizeOpts{
		Query:     "local:bench-gguf",
		Goal:      bench.GoalBalanced,
		Engine:    "external:chat-ext",
		EngineBin: chatBin,
	}); err == nil || !strings.Contains(err.Error(), "cannot be combined with --engine-bin") {
		t.Fatalf("RunOptimize external+engine-bin err = %v, want conflict error", err)
	}

	// M11: TUI run form submit rejects external:<name> + --engine-bin early on UI thread.
	m := New(svc, rt, TabModels)
	m.width = 120
	m.height = 36
	cmd := m.submitRunForm(map[string]string{
		"model ref":     "local:bench-gguf",
		"engine family": "external:chat-ext",
		"engine-bin":    chatBin,
		"backend":       "(any)",
	}, map[string]bool{})
	if cmd != nil || !m.statusIsErr || !strings.Contains(m.statusMsg, "cannot be combined with --engine-bin") {
		t.Fatalf("submitRunForm external+engine-bin: cmd=%v err=%v msg=%q", cmd, m.statusIsErr, m.statusMsg)
	}

	// M10: RunBenchmark rejects external engine without chat_completions.
	if _, err := svc.RunBenchmark(ctx, BenchRunOpts{
		Query:        "local:bench-gguf",
		EngineFamily: "external:embed-ext",
		PromptTokens: 16,
		GenTokens:    8,
		Runs:         1,
		NoSave:       true,
	}); err == nil || !strings.Contains(err.Error(), "chat_completions") {
		t.Fatalf("RunBenchmark without chat_completions err = %v, want chat_completions error", err)
	}

	// M10: RunBenchmark succeeds for explicit external:<name> and honors translated upstream_model_id.
	rec, err := svc.RunBenchmark(ctx, BenchRunOpts{
		Query:        "local:bench-gguf",
		EngineFamily: "external:chat-ext",
		PromptTokens: 16,
		GenTokens:    8,
		Runs:         1,
		Warmup:       0,
		NoSave:       true,
	})
	if err != nil {
		t.Fatalf("RunBenchmark(external:chat-ext): %v", err)
	}
	if rec.EngineOrigin != adapters.OriginExternal {
		t.Errorf("bench record EngineOrigin = %q, want %q", rec.EngineOrigin, adapters.OriginExternal)
	}
	if rec.Metrics.GenTokensPerSec <= 0 {
		t.Errorf("bench record GenTokensPerSec = %v, want > 0", rec.Metrics.GenTokensPerSec)
	}

	// Compare independent measurements so a cache hit cannot hide missing defaults.
	builtin, err := svc.RunOptimize(ctx, OptimizeOpts{
		Query: "local:bench-gguf", Engine: "external:chat-ext", Goal: bench.GoalBalanced,
		PromptTokens: 16, GenTokens: 8, Runs: 1, Force: true, SaveProfileName: "winner",
	})
	if err != nil {
		t.Fatalf("RunOptimize(defaults): %v", err)
	}
	if builtin.Recommended == nil {
		t.Fatalf("no default recommendation: %+v", builtin.Failures)
	}
	if got := builtin.Recommended.Record.KeyHash; got != rec.KeyHash {
		t.Errorf("default candidate key = %s, want benchmark key %s", got, rec.KeyHash)
	}
	saved, err := svc.ResolveProfileOptions("winner", adapters.RuntimeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if saved.ContextSize != 512 || saved.ParallelSlots != 2 || saved.GPULayers == nil || *saved.GPULayers != 0 {
		t.Errorf("saved profile missing external defaults: %+v", saved)
	}

	// M10: RunOptimize under "" (auto) MUST NOT include external engines.
	if _, err := svc.RunOptimize(ctx, OptimizeOpts{
		Query:        "local:bench-gguf",
		Goal:         bench.GoalBalanced,
		Engine:       "",
		PromptTokens: 16,
		GenTokens:    8,
		Runs:         1,
		Warmup:       0,
	}); err == nil {
		t.Fatal("expected RunOptimize with auto engine (no managed engines installed) to fail rather than selecting external engines")
	}

	// M10: RunOptimize rejects external engine without chat_completions or incompatible format.
	if _, err := svc.RunOptimize(ctx, OptimizeOpts{
		Query:  "local:bench-gguf",
		Goal:   bench.GoalBalanced,
		Engine: "external:embed-ext",
	}); err == nil || !strings.Contains(err.Error(), "chat_completions") {
		t.Fatalf("RunOptimize(embed-ext) err = %v, want chat_completions error", err)
	}
	if _, err := svc.RunOptimize(ctx, OptimizeOpts{
		Query:  "local:bench-gguf",
		Goal:   bench.GoalBalanced,
		Engine: "external:st-ext",
	}); err == nil || !strings.Contains(err.Error(), "does not support model format") {
		t.Fatalf("RunOptimize(st-ext) err = %v, want format incompatibility error", err)
	}

	// M10: RunOptimize succeeds for explicit external:chat-ext, filtering out
	// unsupported options (flash_attention / gpu_layers / kv_cache) cleanly.
	if err := svc.SaveProfile(profiles.Profile{
		Name:    "supported-ctx",
		Options: adapters.RuntimeOptions{ContextSize: 2048},
	}); err != nil {
		t.Fatalf("SaveProfile(supported-ctx): %v", err)
	}
	faFalse := false
	if err := svc.SaveProfile(profiles.Profile{
		Name:    "unsupported-fa",
		Options: adapters.RuntimeOptions{FlashAttention: &faFalse},
	}); err != nil {
		t.Fatalf("SaveProfile(unsupported-fa): %v", err)
	}
	report, err := svc.RunOptimize(ctx, OptimizeOpts{
		Query:        "local:bench-gguf",
		Goal:         bench.GoalBalanced,
		Engine:       "external:chat-ext",
		ProfileNames: []string{"supported-ctx", "unsupported-fa"},
		PromptTokens: 16,
		GenTokens:    8,
		Runs:         1,
		Warmup:       0,
	})
	if err != nil {
		t.Fatalf("RunOptimize(external:chat-ext): %v", err)
	}
	if report.Recommended == nil || report.Recommended.Record.ProfileName != "supported-ctx" {
		t.Fatalf("RunOptimize recommended = %+v, want profile supported-ctx", report.Recommended)
	}
	if o := report.Recommended.Record.Options; o.ContextSize != 2048 || o.ParallelSlots != 2 {
		t.Errorf("expected named context override and inherited parallel slots, got %+v", o)
	}
	if len(report.Ranked) != 1 {
		t.Fatalf("RunOptimize ranked len = %d, want 1 (unsupported-fa should be filtered out)", len(report.Ranked))
	}

	assertNotExecuted(t, chatMarker)
	assertNotExecuted(t, embedMarker)
}

func TestRunEnginePickerUsesCachedExternalConfigWithoutSyncHashing(t *testing.T) {
	m := newTestModel(t, TabModels)
	m.width = 120
	m.height = 36

	// Point executable to a non-existent path; because openRunEnginePicker reads
	// the cached ExternalEngines() snapshot without calling InspectExternalEngine
	// (no disk stat/SHA-256 hashing on the UI thread), the enabled external engine
	// appears immediately in the picker.
	writeExternalEnginesFile(t, m.svc, `schema = 1

[engines.cached-ext]
executable = "/nonexistent/very-large-binary"
formats = ["gguf"]
backend = "cuda"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.cached-ext.capabilities]
chat_completions = true
`)
	if err := m.svc.ReloadExternalEngines(); err != nil {
		t.Fatalf("ReloadExternalEngines: %v", err)
	}

	// Overwrite file on disk with invalid TOML to prove openRunEnginePicker does
	// NOT re-read disk or run ListExternalEngines synchronously on the UI thread.
	writeExternalEnginesFile(t, m.svc, "corrupted = [toml")

	m.openRunForm("demo")
	fm, ok := m.modal.(*formModal)
	if !ok {
		t.Fatalf("openRunForm opened %T, want *formModal", m.modal)
	}
	ef := fm.findField("engine family")
	ef.onPick(m, fm)
	pm, ok := m.modal.(*paletteModal)
	if !ok {
		t.Fatalf("engine picker opened %T, want *paletteModal", m.modal)
	}
	var found bool
	for _, a := range pm.actions {
		if a.Title == "external:cached-ext" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected external:cached-ext from cached snapshot in picker, got %+v", pm.actions)
	}
	if m.svc.ExternalEnginesErr() != nil {
		t.Fatalf("openRunEnginePicker unexpectedly touched disk / reloaded external-engines.toml: %v", m.svc.ExternalEnginesErr())
	}
}

func TestExternalOptimizeFiltersViaValidateWorkloadStatic(t *testing.T) {
	ctx := context.Background()
	paths := config.PathsFromRoot(t.TempDir())
	loader, err := fake.NewLoader(fake.LoaderConfig{
		Server: fake.ServerConfig{ModelID: "upstream-static-check"},
	})
	if err != nil {
		t.Fatalf("fake.NewLoader: %v", err)
	}
	t.Cleanup(func() { _ = loader.Close() })
	svc, err := NewService(ServiceConfig{
		Paths:               paths,
		Version:             "test",
		DisableEmbeddedKeys: true,
		LoaderOverride:      loader,
	})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}

	binDir := t.TempDir()
	extBin, marker := writeNoExecScript(t, binDir, "strict-ext")
	// Configure optional_args.embeddings and optional_args.vision so
	// SupportsOption("embeddings") and SupportsOption("vision") are both true,
	// while capabilities.embeddings is false and the GGUF model has no mmproj
	// (so ${MMPROJ_PATH} fails template expansion). Only ValidateWorkloadStatic
	// catches both cases and filters those profiles out cleanly.
	writeExternalEnginesFile(t, svc, fmt.Sprintf(`schema = 1

[engines.strict-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
upstream_model_id = "upstream-static-check"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[[engines.strict-ext.optional_args]]
when = "context_size"
args = ["--ctx-size", "${CONTEXT_SIZE}"]

[[engines.strict-ext.optional_args]]
when = "embeddings"
args = ["--embeddings"]

[[engines.strict-ext.optional_args]]
when = "vision"
args = ["--mmproj", "${MMPROJ_PATH}"]

[engines.strict-ext.capabilities]
chat_completions = true
vision = true
`, extBin))
	if err := svc.ReloadExternalEngines(); err != nil {
		t.Fatalf("ReloadExternalEngines: %v", err)
	}
	seedLocalGGUFModel(t, svc, "text-only-gguf")

	for _, p := range []profiles.Profile{
		{Name: "valid-ctx", Options: adapters.RuntimeOptions{ContextSize: 2048}},
		{Name: "invalid-embed", Options: adapters.RuntimeOptions{Embeddings: true}},
		{Name: "invalid-vision", Options: adapters.RuntimeOptions{Vision: true}},
	} {
		if err := svc.SaveProfile(p); err != nil {
			t.Fatalf("SaveProfile(%s): %v", p.Name, err)
		}
	}

	report, err := svc.RunOptimize(ctx, OptimizeOpts{
		Query:        "local:text-only-gguf",
		Goal:         bench.GoalBalanced,
		Engine:       "external:strict-ext",
		ProfileNames: []string{"valid-ctx", "invalid-embed", "invalid-vision"},
		PromptTokens: 16,
		GenTokens:    8,
		Runs:         1,
		Warmup:       0,
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	if report.Recommended == nil || report.Recommended.Record.ProfileName != "valid-ctx" {
		t.Fatalf("recommended = %+v, want valid-ctx", report.Recommended)
	}
	if len(report.Ranked) != 1 {
		t.Fatalf("ranked len = %d, want 1 (invalid-embed and invalid-vision must be filtered out)", len(report.Ranked))
	}
	assertNotExecuted(t, marker)
}
