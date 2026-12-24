package config

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func intPtr(v int) *int    { return &v }
func boolPtr(v bool) *bool { return &v }

func validGGUFEngine(exe string) ExternalEngineConfig {
	return ExternalEngineConfig{
		Description: "Custom llama.cpp CUDA server",
		Executable:  exe,
		Formats:     []string{"gguf"},
		Backend:     "cuda",
		Args: []string{
			"--model", "${MODEL_PATH}",
			"--host", "${HOST}",
			"--port", "${PORT}",
		},
		OptionalArgs: []ExternalOptionalArgGroup{
			{When: "context_size", Args: []string{"--ctx-size", "${CONTEXT_SIZE}"}},
			{When: "gpu_layers", Args: []string{"--n-gpu-layers", "${GPU_LAYERS}"}},
			{When: "mmproj", Args: []string{"--mmproj", "${MMPROJ_PATH}"}},
		},
		Defaults: ExternalEngineDefaults{
			ContextSize:   8192,
			GPULayers:     intPtr(-1),
			Threads:       8,
			BatchSize:     512,
			ParallelSlots: 2,
		},
		Health: ExternalHealthConfig{
			Path:           "/health",
			ReadyStatus:    []int{200},
			LoadingStatus:  []int{503},
			StartupTimeout: "90s",
		},
		Capabilities: ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Completions:     true,
			Vision:          true,
		},
		Environment: map[string]string{
			"CUDA_VISIBLE_DEVICES": "${MAIN_GPU}",
			"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "0",
		},
		Resources: ExternalResourcesConfig{
			RAMMiB:    4096,
			VRAMMiB:   12288,
			GPUIndex:  intPtr(0),
			Exclusive: boolPtr(true),
		},
	}
}

func validSafetensorsEngine(exe, workdir string) ExternalEngineConfig {
	return ExternalEngineConfig{
		Description:      "Custom Python venv safetensors server",
		Executable:       exe,
		WorkingDirectory: workdir,
		Formats:          []string{"safetensors"},
		Backend:          "cuda",
		UpstreamModelID:  "served-local",
		Args: []string{
			"-m", "my_inference.server",
			"--model-dir", "${MODEL_DIR}",
			"--served-name", "${MODEL_ID}",
			"--host", "${HOST}",
			"--port", "${PORT}",
		},
		OptionalArgs: []ExternalOptionalArgGroup{
			{When: "context_size", Args: []string{"--max-model-len", "${CONTEXT_SIZE}"}},
			{When: "flash_attention", Args: []string{"--flash-attn"}},
		},
		Health: ExternalHealthConfig{
			Path:           "/readyz",
			ReadyStatus:    []int{200, 204},
			LoadingStatus:  []int{429, 503},
			StartupTimeout: "3m",
		},
		Capabilities: ExternalCapabilitiesConfig{
			ChatCompletions:   true,
			Responses:         true,
			AnthropicMessages: true,
		},
		Environment: map[string]string{
			"PYTHONUNBUFFERED": "1",
		},
		Resources: ExternalResourcesConfig{
			VRAMMiB: 16384,
		},
	}
}

func TestLoadExternalEnginesMissingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "external-engines.toml")
	cfg, err := LoadExternalEngines(path)
	if err != nil {
		t.Fatalf("LoadExternalEngines on missing file returned error: %v", err)
	}
	if cfg.Schema != ExternalEnginesSchemaVersion {
		t.Errorf("Schema = %d, want %d", cfg.Schema, ExternalEnginesSchemaVersion)
	}
	if len(cfg.Engines) != 0 {
		t.Errorf("Engines = %+v, want empty map", cfg.Engines)
	}
	if cfg.Engines == nil {
		t.Error("Engines map is nil, want initialized empty map")
	}
}

func TestLoadExternalEnginesValidDefinitions(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "external-engines.toml")
	content := `schema = 1

[engines.custom-llama]
description = "Custom llama.cpp build"
executable = "/opt/llama/bin/llama-server"
formats = ["gguf"]
backend = "cuda"
args = [
  "--model", "${MODEL_PATH}",
  "--host", "${HOST}",
  "--port", "${PORT}",
]

[[engines.custom-llama.optional_args]]
when = "context_size"
args = ["--ctx-size", "${CONTEXT_SIZE}"]

[[engines.custom-llama.optional_args]]
when = "mmproj"
args = ["--mmproj", "${MMPROJ_PATH}"]

[engines.custom-llama.defaults]
context_size = 8192
gpu_layers = -1
threads = 8
batch_size = 512
parallel_slots = 2

[engines.custom-llama.health]
path = "/health"
ready_status = [200]
loading_status = [503]
startup_timeout = "2m"

[engines.custom-llama.capabilities]
chat_completions = true
completions = true
vision = true

[engines.custom-llama.environment]
CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"

[engines.custom-llama.resources]
ram_mib = 4096
vram_mib = 12288
gpu_index = 0
exclusive = true

[engines.py-sglang]
description = "Python venv safetensors server"
executable = "/opt/venv/bin/python3"
working_directory = "/opt/venv"
formats = ["safetensors"]
backend = "cuda"
upstream_model_id = "local-model"
args = [
  "-m", "sglang.launch_server",
  "--model-path", "${MODEL_DIR}",
  "--host", "${HOST}",
  "--port", "${PORT}",
]

[[engines.py-sglang.optional_args]]
when = "context_size"
args = ["--context-length", "${CONTEXT_SIZE}"]

[engines.py-sglang.health]
path = "/readyz"
ready_status = [200, 204]
loading_status = [429, 503]
startup_timeout = "5m"

[engines.py-sglang.capabilities]
chat_completions = true
responses = true
anthropic_messages = true
anthropic_count_tokens = true

[engines.py-sglang.environment]
PYTHONUNBUFFERED = "1"
`
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadExternalEngines(path)
	if err != nil {
		t.Fatalf("LoadExternalEngines valid config failed: %v", err)
	}
	if cfg.Schema != 1 {
		t.Errorf("Schema = %d, want 1", cfg.Schema)
	}
	if got := cfg.SortedNames(); !reflect.DeepEqual(got, []string{"custom-llama", "py-sglang"}) {
		t.Errorf("SortedNames = %v, want [custom-llama py-sglang]", got)
	}

	llama := cfg.Engines["custom-llama"]
	if !llama.IsEnabled() {
		t.Error("omitted enabled should default to true")
	}
	if llama.Defaults.GPULayers == nil || *llama.Defaults.GPULayers != -1 {
		t.Errorf("gpu_layers = %v, want -1", llama.Defaults.GPULayers)
	}
	if llama.Resources.GPUIndex == nil || *llama.Resources.GPUIndex != 0 {
		t.Errorf("gpu_index = %v, want 0", llama.Resources.GPUIndex)
	}
	if llama.Resources.Exclusive == nil || !*llama.Resources.Exclusive {
		t.Errorf("exclusive = %v, want true", llama.Resources.Exclusive)
	}
	if len(llama.OptionalArgs) != 2 {
		t.Errorf("len(OptionalArgs) = %d, want 2", len(llama.OptionalArgs))
	}

	py := cfg.Engines["py-sglang"]
	if py.WorkingDirectory != "/opt/venv" {
		t.Errorf("WorkingDirectory = %q, want /opt/venv", py.WorkingDirectory)
	}
	if py.UpstreamModelID != "local-model" {
		t.Errorf("UpstreamModelID = %q, want local-model", py.UpstreamModelID)
	}
	d, err := py.Health.EffectiveStartupTimeout()
	if err != nil || d != 5*time.Minute {
		t.Errorf("EffectiveStartupTimeout = (%v, %v), want 5m", d, err)
	}
}

func TestLoadExternalEnginesSchemaAndUnknownKeys(t *testing.T) {
	baseEngine := `
[engines.ok]
executable = "/usr/bin/env"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.ok.capabilities]
chat_completions = true
`
	cases := map[string]struct {
		toml    string
		wantSub string
	}{
		"missing-schema": {
			toml:    baseEngine,
			wantSub: "unsupported schema version 0",
		},
		"schema-zero": {
			toml:    "schema = 0\n" + baseEngine,
			wantSub: "unsupported schema version 0",
		},
		"schema-two": {
			toml:    "schema = 2\n" + baseEngine,
			wantSub: "unsupported schema version 2",
		},
		"unknown-top-level-key": {
			toml:    "schema = 1\nextra_top = true\n" + baseEngine,
			wantSub: "unknown keys",
		},
		"unknown-engine-key": {
			toml:    "schema = 1\n" + baseEngine + "\n[engines.ok]\nunknown_option = 42\n",
			wantSub: "duplicate", // duplicate [engines.ok] caught first
		},
		"unknown-engine-field": {
			toml: `schema = 1
[engines.ok]
executable = "/usr/bin/env"
formats = ["gguf"]
backend = "cpu"
bogus_flag = true
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.ok.capabilities]
chat_completions = true
`,
			wantSub: "unknown keys",
		},
		"unknown-health-field": {
			toml: `schema = 1
[engines.ok]
executable = "/usr/bin/env"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.ok.health]
path = "/health"
bogus_timeout = "5s"
[engines.ok.capabilities]
chat_completions = true
`,
			wantSub: "unknown keys",
		},
	}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "external-engines.toml")
			if err := os.WriteFile(path, []byte(tc.toml), 0o644); err != nil {
				t.Fatal(err)
			}
			_, err := LoadExternalEngines(path)
			if err == nil {
				t.Fatalf("LoadExternalEngines succeeded for %s, want error containing %q", name, tc.wantSub)
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.wantSub)) {
				t.Errorf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestLoadExternalEnginesDuplicateAndCaseCollisions(t *testing.T) {
	t.Run("duplicate-raw-toml-table", func(t *testing.T) {
		content := `schema = 1

[engines.foo]
executable = "/opt/a"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.foo.capabilities]
chat_completions = true

[engines.foo]
executable = "/opt/b"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.foo.capabilities]
chat_completions = true
`
		path := filepath.Join(t.TempDir(), "external-engines.toml")
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := LoadExternalEngines(path)
		if err == nil || !strings.Contains(err.Error(), "duplicate") {
			t.Fatalf("LoadExternalEngines error = %v, want duplicate error", err)
		}
	})

	t.Run("duplicate-quoted-and-unquoted-table", func(t *testing.T) {
		content := `schema = 1

[engines.foo]
executable = "/opt/a"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.foo.capabilities]
chat_completions = true

[engines."foo"]
executable = "/opt/b"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines."foo".capabilities]
chat_completions = true
`
		path := filepath.Join(t.TempDir(), "external-engines.toml")
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := LoadExternalEngines(path)
		if err == nil || !strings.Contains(err.Error(), "duplicate") {
			t.Fatalf("LoadExternalEngines error = %v, want duplicate error", err)
		}
	})

	t.Run("case-insensitive-collision", func(t *testing.T) {
		content := `schema = 1

[engines.foo]
executable = "/opt/a"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.foo.capabilities]
chat_completions = true

[engines.Foo]
executable = "/opt/b"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]
[engines.Foo.capabilities]
chat_completions = true
`
		path := filepath.Join(t.TempDir(), "external-engines.toml")
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := LoadExternalEngines(path)
		if err == nil || !strings.Contains(err.Error(), "duplicate external engine identifier") {
			t.Fatalf("LoadExternalEngines error = %v, want case-insensitive duplicate error", err)
		}
	})

	t.Run("multiline-string-does-not-false-trigger-duplicate", func(t *testing.T) {
		content := `schema = 1

[engines.foo]
description = """
not a header: [engines.foo]
"""
executable = "/opt/a"
formats = ["gguf"]
backend = "cpu"
args = ["--model", "${MODEL_PATH}", "--host", "${HOST}", "--port", "${PORT}"]

[[engines.foo.optional_args]]
when = "context_size"
args = ["--ctx", "${CONTEXT_SIZE}"]

[[engines.foo.optional_args]]
when = "threads"
args = ["--threads", "${THREADS}"]

[engines.foo.capabilities]
chat_completions = true
`
		path := filepath.Join(t.TempDir(), "external-engines.toml")
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		// Description has newlines which are control characters, so verify
		// detectDuplicateExternalEngineTables itself does not false-trigger.
		if err := detectDuplicateExternalEngineTables([]byte(content)); err != nil {
			t.Fatalf("detectDuplicateExternalEngineTables false-triggered on multiline string: %v", err)
		}
	})
}

func TestValidateExternalEngineNameReservedAndInvalid(t *testing.T) {
	reserved := []string{
		"auto", "Auto", "AUTO",
		"external", "EXTERNAL",
		"default", "none", "all",
		"llama.cpp", "Llama.CPP",
		"prism-llama.cpp", "llamampere", "llama-cpp-turboquant",
		"ik_llama.cpp", "mistral.rs", "seppia",
		"vllm", "VLLM",
		"stable-diffusion.cpp", "llama-server", "ik-llama-server", "mistralrs", "sd-server",
	}
	for _, name := range reserved {
		t.Run("reserved-"+name, func(t *testing.T) {
			err := ValidateExternalEngineName(name)
			if err == nil {
				t.Errorf("ValidateExternalEngineName(%q) = nil, want reserved error", name)
			}
			if err != nil && !strings.Contains(err.Error(), "reserved") {
				t.Errorf("ValidateExternalEngineName(%q) = %v, want reserved error", name, err)
			}
		})
	}

	invalid := []string{
		"",
		"-leading-dash",
		".leading-dot",
		"_leading-under",
		"has space",
		"external:foo",
		"foo/bar",
		strings.Repeat("a", MaxExternalEngineNameLen+1),
	}
	for _, name := range invalid {
		t.Run("invalid-"+name, func(t *testing.T) {
			if err := ValidateExternalEngineName(name); err == nil {
				t.Errorf("ValidateExternalEngineName(%q) = nil, want error", name)
			}
		})
	}

	valid := []string{"my-llama", "vllm_custom.2", "SGLang-01", "a", strings.Repeat("a", MaxExternalEngineNameLen)}
	for _, name := range valid {
		if err := ValidateExternalEngineName(name); err != nil {
			t.Errorf("ValidateExternalEngineName(%q) = %v, want nil", name, err)
		}
	}
}

func TestInspectExternalEngineLifecycleAndSymlinks(t *testing.T) {
	tmp := t.TempDir()

	// Create real executable file.
	storeBin := filepath.Join(tmp, "nix-store", "python3.12")
	if err := os.MkdirAll(filepath.Dir(storeBin), 0o755); err != nil {
		t.Fatal(err)
	}
	payload := []byte("#!/bin/sh\necho ok\n")
	if err := os.WriteFile(storeBin, payload, 0o755); err != nil {
		t.Fatal(err)
	}
	wantSumBytes := sha256.Sum256(payload)
	wantSum := hex.EncodeToString(wantSumBytes[:])

	// Create chained Nix/venv-style symlink: venv/bin/python -> store/python3.12.
	venvBinDir := filepath.Join(tmp, "venv", "bin")
	if err := os.MkdirAll(venvBinDir, 0o755); err != nil {
		t.Fatal(err)
	}
	link1 := filepath.Join(venvBinDir, "python3")
	if err := os.Symlink(storeBin, link1); err != nil {
		t.Fatal(err)
	}
	link2 := filepath.Join(venvBinDir, "python")
	if err := os.Symlink(link1, link2); err != nil {
		t.Fatal(err)
	}

	// Non-executable file.
	nonExec := filepath.Join(tmp, "not-exec")
	if err := os.WriteFile(nonExec, []byte("data"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Directory as executable.
	dirAsExec := filepath.Join(tmp, "exec-dir")
	if err := os.Mkdir(dirAsExec, 0o755); err != nil {
		t.Fatal(err)
	}

	t.Run("disabled-engine", func(t *testing.T) {
		def := validGGUFEngine(filepath.Join(tmp, "does-not-exist"))
		def.Enabled = boolPtr(false)
		st := InspectExternalEngine("my-disabled", def)
		if st.Status != "disabled" || st.Enabled || st.Available {
			t.Fatalf("disabled status = %+v, want status=disabled enabled=false available=false", st)
		}
	})

	t.Run("missing-executable", func(t *testing.T) {
		missing := filepath.Join(tmp, "missing-bin")
		def := validGGUFEngine(missing)
		st := InspectExternalEngine("my-missing", def)
		if st.Status != "missing" || st.Available || !strings.Contains(st.Issue, "not found") {
			t.Fatalf("missing status = %+v, want status=missing with 'not found'", st)
		}
		if _, _, err := HashExternalExecutable(missing); err == nil {
			t.Error("HashExternalExecutable succeeded on missing file")
		}
	})

	t.Run("non-executable-file", func(t *testing.T) {
		def := validGGUFEngine(nonExec)
		st := InspectExternalEngine("my-nonexec", def)
		if st.Status != "missing" || st.Available || !strings.Contains(st.Issue, "not executable") {
			t.Fatalf("non-exec status = %+v, want status=missing with 'not executable'", st)
		}
		if _, _, err := HashExternalExecutable(nonExec); err == nil {
			t.Error("HashExternalExecutable succeeded on non-executable file")
		}
	})

	t.Run("directory-as-executable", func(t *testing.T) {
		def := validGGUFEngine(dirAsExec)
		st := InspectExternalEngine("my-dir", def)
		if st.Status != "missing" || st.Available || !strings.Contains(st.Issue, "not a regular file") {
			t.Fatalf("dir status = %+v, want status=missing with 'not a regular file'", st)
		}
		if _, _, err := HashExternalExecutable(dirAsExec); err == nil {
			t.Error("HashExternalExecutable succeeded on directory")
		}
	})

	t.Run("valid-venv-nix-symlink", func(t *testing.T) {
		def := validSafetensorsEngine(link2, venvBinDir)
		st := InspectExternalEngine("py-venv", def)
		if st.Status != "available" || !st.Available || !st.Enabled || !st.WorkingDirOK {
			t.Fatalf("symlink status = %+v, want available", st)
		}
		wantResolved, err := filepath.EvalSymlinks(storeBin)
		if err != nil {
			t.Fatal(err)
		}
		if st.ResolvedExecutable != wantResolved {
			t.Errorf("ResolvedExecutable = %q, want %q", st.ResolvedExecutable, wantResolved)
		}
		if st.ExecutableSHA256 != wantSum {
			t.Errorf("ExecutableSHA256 = %q, want %q", st.ExecutableSHA256, wantSum)
		}
		sum, resolved, err := HashExternalExecutable(link2)
		if err != nil {
			t.Fatalf("HashExternalExecutable(symlink): %v", err)
		}
		if sum != wantSum || resolved != wantResolved {
			t.Errorf("HashExternalExecutable = (%q, %q), want (%q, %q)", sum, resolved, wantSum, wantResolved)
		}
	})

	t.Run("missing-working-directory", func(t *testing.T) {
		def := validSafetensorsEngine(storeBin, filepath.Join(tmp, "no-such-dir"))
		st := InspectExternalEngine("bad-wd", def)
		if st.Status != "missing" || st.Available || st.WorkingDirOK {
			t.Fatalf("missing working_directory status = %+v, want status=missing working_dir_ok=false", st)
		}
	})

	t.Run("file-as-working-directory", func(t *testing.T) {
		def := validSafetensorsEngine(storeBin, nonExec)
		st := InspectExternalEngine("file-wd", def)
		if st.Status != "missing" || st.Available || st.WorkingDirOK || !strings.Contains(st.Issue, "not a directory") {
			t.Fatalf("file working_directory status = %+v, want status=missing 'not a directory'", st)
		}
	})

	t.Run("invalid-config-status", func(t *testing.T) {
		def := validGGUFEngine("relative/path")
		st := InspectExternalEngine("bad-rel", def)
		if st.Status != "invalid" || st.Available {
			t.Fatalf("invalid config status = %+v, want status=invalid", st)
		}
	})
}

func TestValidateExternalEngineWorkingDirAndPaths(t *testing.T) {
	badPaths := []string{
		"",
		"relative/bin",
		"./relative/bin",
		"/opt/../bin/server",
		"/opt/bin/",
		"/opt//bin/server",
		"/opt/bin/bad\nname",
	}
	for _, p := range badPaths {
		def := validGGUFEngine(p)
		if err := ValidateExternalEngine("test-eng", def); err == nil {
			t.Errorf("ValidateExternalEngine accepted bad executable %q", p)
		}
	}

	badWorkDirs := []string{
		"relative/dir",
		"./here",
		"/opt/venv/../other",
		"/opt/venv/",
		"/opt/bad\x00dir",
	}
	for _, wd := range badWorkDirs {
		def := validGGUFEngine("/opt/bin/server")
		def.WorkingDirectory = wd
		if err := ValidateExternalEngine("test-eng", def); err == nil {
			t.Errorf("ValidateExternalEngine accepted bad working_directory %q", wd)
		}
	}
}

func TestValidateExternalEnvVarNamesAndForbidden(t *testing.T) {
	badNames := []string{
		"",
		"1INVALID",
		"BAD-NAME",
		"BAD.NAME",
		"BAD NAME",
		"A=B",
	}
	for _, k := range badNames {
		if err := ValidateExternalEnvVar(k, "1"); err == nil {
			t.Errorf("ValidateExternalEnvVar(%q) succeeded, want error", k)
		}
	}

	forbidden := []string{
		"LD_PRELOAD",
		"LD_LIBRARY_PATH",
		"LD_AUDIT",
		"ld_preload",
		"DYLD_INSERT_LIBRARIES",
		"DYLD_LIBRARY_PATH",
		"dyld_insert_libraries",
		"HF_TOKEN",
		"hf_token",
		"HUGGING_FACE_HUB_TOKEN",
		"LLMMGR_ROUTER_API_KEY",
		"LLMMGR_STATE_HOME",
		"LLMGR_SECRET",
		"HTTP_PROXY",
		"HTTPS_PROXY",
		"ALL_PROXY",
		"FTP_PROXY",
		"http_proxy",
		"BASH_ENV",
		"ENV",
		"IFS",
		"PYTHONSTARTUP",
	}
	for _, k := range forbidden {
		if err := ValidateExternalEnvVar(k, "val"); err == nil {
			t.Errorf("ValidateExternalEnvVar(%q) succeeded, want forbidden error", k)
		}
		def := validGGUFEngine("/opt/bin/server")
		def.Environment = map[string]string{k: "val"}
		if err := ValidateExternalEngine("test-eng", def); err == nil {
			t.Errorf("ValidateExternalEngine accepted forbidden env %q", k)
		}
	}

	if err := ValidateExternalEnvVar("SAFE_VAR", "line1\nline2"); err == nil {
		t.Error("ValidateExternalEnvVar accepted control character in value")
	}
	if err := ValidateExternalEnvVar("SAFE_VAR", strings.Repeat("x", MaxExternalEnvValLen+1)); err == nil {
		t.Error("ValidateExternalEnvVar accepted oversized value")
	}
	if err := ValidateExternalEnvVar("CUDA_VISIBLE_DEVICES", "0"); err != nil {
		t.Errorf("ValidateExternalEnvVar(CUDA_VISIBLE_DEVICES) = %v, want nil", err)
	}
}

func TestValidateExternalHealth(t *testing.T) {
	badHealthCases := map[string]ExternalHealthConfig{
		"missing-leading-slash": {Path: "health"},
		"absolute-http":         {Path: "http://127.0.0.1:8080/health"},
		"absolute-https":        {Path: "https://example.com/health"},
		"protocol-relative":     {Path: "//evil.example/health"},
		"dotdot-segment":        {Path: "/v1/../health"},
		"dotdot-root":           {Path: "/.."},
		"contains-space":        {Path: "/health check"},
		"contains-fragment":     {Path: "/health#section"},
		"contains-backslash":    {Path: `/health\check`},
		"contains-control":      {Path: "/health\r\n"},
		"too-long":              {Path: "/" + strings.Repeat("a", MaxExternalHealthPathLen)},
		"overlap-explicit":      {Path: "/health", ReadyStatus: []int{200, 204}, LoadingStatus: []int{204, 503}},
		"overlap-default-ready": {Path: "/health", LoadingStatus: []int{200}},
		"overlap-default-load":  {Path: "/health", ReadyStatus: []int{503}},
		"ready-too-low":         {Path: "/health", ReadyStatus: []int{99}},
		"ready-too-high":        {Path: "/health", ReadyStatus: []int{600}},
		"loading-too-low":       {Path: "/health", LoadingStatus: []int{0}},
		"loading-too-high":      {Path: "/health", LoadingStatus: []int{700}},
		"timeout-too-short":     {Path: "/health", StartupTimeout: "500ms"},
		"timeout-too-long":      {Path: "/health", StartupTimeout: "31m"},
		"timeout-unparseable":   {Path: "/health", StartupTimeout: "not-a-duration"},
	}

	for name, h := range badHealthCases {
		t.Run(name, func(t *testing.T) {
			def := validGGUFEngine("/opt/bin/server")
			def.Health = h
			if err := ValidateExternalEngine("test-eng", def); err == nil {
				t.Errorf("ValidateExternalEngine accepted invalid health config %s: %+v", name, h)
			}
		})
	}

	// Query string with valid path and boundary timeouts should succeed.
	def := validGGUFEngine("/opt/bin/server")
	def.Health = ExternalHealthConfig{
		Path:           "/v1/readyz?probe=1",
		ReadyStatus:    []int{200, 204},
		LoadingStatus:  []int{429, 503},
		StartupTimeout: "1s",
	}
	if err := ValidateExternalEngine("test-eng", def); err != nil {
		t.Errorf("valid health config rejected: %v", err)
	}
	def.Health.StartupTimeout = "30m"
	if err := ValidateExternalEngine("test-eng", def); err != nil {
		t.Errorf("30m boundary timeout rejected: %v", err)
	}
}

func TestValidateExternalCapabilities(t *testing.T) {
	invalid := map[string]ExternalCapabilitiesConfig{
		"none-enabled":              {},
		"vision-only":               {Vision: true},
		"vision-with-embeddings":    {Vision: true, Embeddings: true},
		"vision-with-image-gen":     {Vision: true, ImageGenerations: true},
		"vision-with-count-tokens":  {Vision: true, AnthropicCountTokens: true},
	}
	for name, caps := range invalid {
		t.Run(name, func(t *testing.T) {
			def := validGGUFEngine("/opt/bin/server")
			def.Capabilities = caps
			if err := ValidateExternalEngine("test-eng", def); err == nil {
				t.Errorf("ValidateExternalEngine accepted invalid capabilities %s: %+v", name, caps)
			}
		})
	}

	validVision := []ExternalCapabilitiesConfig{
		{Vision: true, ChatCompletions: true},
		{Vision: true, Completions: true},
		{Vision: true, Responses: true},
		{Vision: true, AnthropicMessages: true},
	}
	for i, caps := range validVision {
		def := validGGUFEngine("/opt/bin/server")
		def.Capabilities = caps
		if err := ValidateExternalEngine("test-eng", def); err != nil {
			t.Errorf("valid vision capabilities[%d] rejected: %v", i, err)
		}
	}
}

func TestValidateExternalConflictingOptionsAndTemplates(t *testing.T) {
	t.Run("cpu-with-gpu-layers-nonzero", func(t *testing.T) {
		def := validGGUFEngine("/opt/bin/server")
		def.Backend = "cpu"
		def.Resources = ExternalResourcesConfig{RAMMiB: 2048}
		def.Environment = nil
		def.Defaults.GPULayers = intPtr(-1)
		if err := ValidateExternalEngine("cpu-eng", def); err == nil {
			t.Error("cpu backend with gpu_layers=-1 should fail")
		}
		def.Defaults.GPULayers = intPtr(4)
		if err := ValidateExternalEngine("cpu-eng", def); err == nil {
			t.Error("cpu backend with gpu_layers=4 should fail")
		}
		// gpu_layers=0 is compatible with cpu.
		def.Defaults.GPULayers = intPtr(0)
		if err := ValidateExternalEngine("cpu-eng", def); err != nil {
			t.Errorf("cpu backend with gpu_layers=0 failed: %v", err)
		}
	})

	t.Run("cpu-with-vram-or-gpu-index", func(t *testing.T) {
		def := validGGUFEngine("/opt/bin/server")
		def.Backend = "cpu"
		def.Defaults.GPULayers = nil
		def.Environment = nil
		def.Resources = ExternalResourcesConfig{VRAMMiB: 4096}
		if err := ValidateExternalEngine("cpu-eng", def); err == nil {
			t.Error("cpu backend with vram_mib>0 should fail")
		}
		def.Resources = ExternalResourcesConfig{GPUIndex: intPtr(0)}
		if err := ValidateExternalEngine("cpu-eng", def); err == nil {
			t.Error("cpu backend with gpu_index should fail")
		}
	})

	t.Run("gpu-index-conflicts-with-device-visibility-env", func(t *testing.T) {
		cases := []struct {
			backend string
			envKey  string
			envVal  string
			wantErr bool
		}{
			{"cuda", "CUDA_VISIBLE_DEVICES", "0", true},
			{"cuda", "CUDA_VISIBLE_DEVICES", "0,1", true},
			{"cuda", "CUDA_VISIBLE_DEVICES", "1", false},
			{"cuda", "CUDA_VISIBLE_DEVICES", "${MAIN_GPU}", false},
			{"rocm", "HIP_VISIBLE_DEVICES", "0", true},
			{"rocm", "ROCR_VISIBLE_DEVICES", "2", true},
			{"rocm", "HIP_VISIBLE_DEVICES", "1", false},
			{"sycl", "ZE_AFFINITY_MASK", "0", true},
			{"sycl", "ZE_AFFINITY_MASK", "1", false},
		}
		for _, tc := range cases {
			def := validGGUFEngine("/opt/bin/server")
			def.Backend = tc.backend
			def.Resources = ExternalResourcesConfig{GPUIndex: intPtr(1)}
			def.Environment = map[string]string{tc.envKey: tc.envVal}
			err := ValidateExternalEngine("gpu-eng", def)
			if tc.wantErr && err == nil {
				t.Errorf("backend=%s gpu_index=1 %s=%q should conflict", tc.backend, tc.envKey, tc.envVal)
			}
			if !tc.wantErr && err != nil {
				t.Errorf("backend=%s gpu_index=1 %s=%q failed: %v", tc.backend, tc.envKey, tc.envVal, err)
			}
		}
	})

	t.Run("missing-required-placeholders-and-bad-templates", func(t *testing.T) {
		def := validGGUFEngine("/opt/bin/server")
		def.Args = []string{"--model", "${MODEL_PATH}", "--port", "${PORT}"}
		if err := ValidateExternalEngine("no-host", def); err == nil {
			t.Error("missing ${HOST} should fail")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.Args = []string{"--model", "${MODEL_PATH}", "--host", "${HOST}"}
		if err := ValidateExternalEngine("no-port", def); err == nil {
			t.Error("missing ${PORT} should fail")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.Args = []string{"--host", "${HOST}", "--port", "${PORT}"}
		if err := ValidateExternalEngine("no-model", def); err == nil {
			t.Error("missing ${MODEL_PATH}/${MODEL_DIR} should fail")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.Formats = []string{"safetensors"}
		if err := ValidateExternalEngine("st-model-path", def); err == nil {
			t.Error("safetensors-only using ${MODEL_PATH} without ${MODEL_DIR} should fail")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.Args = append(def.Args, "--bad", "${UNKNOWN_VAR}")
		if err := ValidateExternalEngine("unknown-var", def); err == nil {
			t.Error("unknown placeholder should fail")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.Args = append(def.Args, "--bad", "${UNCLOSED")
		if err := ValidateExternalEngine("unclosed-var", def); err == nil {
			t.Error("unclosed placeholder should fail")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.OptionalArgs = []ExternalOptionalArgGroup{{When: "not_a_when", Args: []string{"--x"}}}
		if err := ValidateExternalEngine("bad-when", def); err == nil {
			t.Error("unsupported optional_args.when should fail")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.OptionalArgs = []ExternalOptionalArgGroup{{When: "vision", Args: nil}}
		if err := ValidateExternalEngine("empty-opt-args", def); err == nil {
			t.Error("empty optional_args.args should fail")
		}
	})
}

func TestSaveExternalEnginesAtomicRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "nested", "external-engines.toml")

	cfg := ExternalEnginesConfig{
		// Schema 0 should be defaulted to 1 by SaveExternalEngines.
		Engines: map[string]ExternalEngineConfig{
			"custom-llama": validGGUFEngine("/opt/llama/bin/llama-server"),
			"py-server":    validSafetensorsEngine("/opt/venv/bin/python3", "/opt/venv"),
		},
	}

	if err := SaveExternalEngines(path, cfg); err != nil {
		t.Fatalf("SaveExternalEngines: %v", err)
	}

	// Ensure no sibling temp files remain in the target directory.
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "external-engines.toml" {
		t.Fatalf("unexpected files after atomic save: %v", entries)
	}

	loaded, err := LoadExternalEngines(path)
	if err != nil {
		t.Fatalf("LoadExternalEngines after save: %v", err)
	}
	if loaded.Schema != ExternalEnginesSchemaVersion {
		t.Errorf("reloaded Schema = %d, want %d", loaded.Schema, ExternalEnginesSchemaVersion)
	}
	for _, name := range []string{"custom-llama", "py-server"} {
		wantDigest := CanonicalConfigDigest(name, cfg.Engines[name])
		gotDigest := CanonicalConfigDigest(name, loaded.Engines[name])
		if gotDigest != wantDigest {
			t.Errorf("engine %q digest mismatch after round-trip: got %s, want %s", name, gotDigest, wantDigest)
		}
		if !reflect.DeepEqual(loaded.Engines[name], cfg.Engines[name]) {
			t.Errorf("engine %q mismatch after round-trip:\ngot:  %+v\nwant: %+v", name, loaded.Engines[name], cfg.Engines[name])
		}
	}

	// Invalid config must fail without creating target file.
	badPath := filepath.Join(dir, "bad.toml")
	badCfg := ExternalEnginesConfig{
		Schema: 1,
		Engines: map[string]ExternalEngineConfig{
			"auto": validGGUFEngine("/opt/bin/server"),
		},
	}
	if err := SaveExternalEngines(badPath, badCfg); err == nil {
		t.Fatal("SaveExternalEngines accepted invalid config")
	}
	if _, err := os.Stat(badPath); !os.IsNotExist(err) {
		t.Fatalf("bad config file was created despite validation error: err=%v", err)
	}
}

func TestCanonicalConfigAndIdentityDigests(t *testing.T) {
	base := validGGUFEngine("/opt/llama/bin/llama-server")
	base.Formats = []string{"gguf", "safetensors"}
	base.Health.ReadyStatus = []int{200, 204}
	base.Health.LoadingStatus = []int{429, 503}
	base.Environment = map[string]string{
		"ALPHA": "1",
		"BETA":  "2",
		"GAMMA": "3",
	}

	// Order invariance for maps, formats, ready/loading status codes.
	reordered := validGGUFEngine("/opt/llama/bin/llama-server")
	reordered.Formats = []string{"safetensors", "gguf"}
	reordered.Health.ReadyStatus = []int{204, 200}
	reordered.Health.LoadingStatus = []int{503, 429}
	reordered.Environment = map[string]string{
		"GAMMA": "3",
		"ALPHA": "1",
		"BETA":  "2",
	}
	// Non-behavior metadata (description / enabled) does not change config digest.
	reordered.Description = "Different human description"
	reordered.Enabled = boolPtr(false)

	dBase := CanonicalConfigDigest("eng", base)
	dReordered := CanonicalConfigDigest("eng", reordered)
	if len(dBase) != 64 {
		t.Fatalf("CanonicalConfigDigest length = %d, want 64", len(dBase))
	}
	if dBase != dReordered {
		t.Fatalf("order/metadata invariance failed: %s != %s", dBase, dReordered)
	}

	// Sensitivity to every behavior-affecting field.
	mutations := map[string]func(name string, def ExternalEngineConfig) string{
		"name": func(_ string, def ExternalEngineConfig) string {
			return CanonicalConfigDigest("eng-2", def)
		},
		"executable": func(name string, def ExternalEngineConfig) string {
			def.Executable = "/opt/llama/bin/llama-server-v2"
			return CanonicalConfigDigest(name, def)
		},
		"working_directory": func(name string, def ExternalEngineConfig) string {
			def.WorkingDirectory = "/opt/llama"
			return CanonicalConfigDigest(name, def)
		},
		"backend": func(name string, def ExternalEngineConfig) string {
			def.Backend = "vulkan"
			return CanonicalConfigDigest(name, def)
		},
		"upstream_model_id": func(name string, def ExternalEngineConfig) string {
			def.UpstreamModelID = "custom-upstream"
			return CanonicalConfigDigest(name, def)
		},
		"formats": func(name string, def ExternalEngineConfig) string {
			def.Formats = []string{"gguf"}
			return CanonicalConfigDigest(name, def)
		},
		"args": func(name string, def ExternalEngineConfig) string {
			def.Args = append(append([]string(nil), def.Args...), "--mlock")
			return CanonicalConfigDigest(name, def)
		},
		"optional_args_when": func(name string, def ExternalEngineConfig) string {
			def.OptionalArgs = []ExternalOptionalArgGroup{{When: "threads", Args: []string{"--threads", "${THREADS}"}}}
			return CanonicalConfigDigest(name, def)
		},
		"optional_args_val": func(name string, def ExternalEngineConfig) string {
			opt := make([]ExternalOptionalArgGroup, len(def.OptionalArgs))
			copy(opt, def.OptionalArgs)
			opt[0].Args = []string{"-c", "${CONTEXT_SIZE}"}
			def.OptionalArgs = opt
			return CanonicalConfigDigest(name, def)
		},
		"defaults_ctx": func(name string, def ExternalEngineConfig) string {
			def.Defaults.ContextSize = 4096
			return CanonicalConfigDigest(name, def)
		},
		"defaults_threads": func(name string, def ExternalEngineConfig) string {
			def.Defaults.Threads = 4
			return CanonicalConfigDigest(name, def)
		},
		"defaults_batch": func(name string, def ExternalEngineConfig) string {
			def.Defaults.BatchSize = 256
			return CanonicalConfigDigest(name, def)
		},
		"defaults_slots": func(name string, def ExternalEngineConfig) string {
			def.Defaults.ParallelSlots = 4
			return CanonicalConfigDigest(name, def)
		},
		"defaults_gpu_layers_nil": func(name string, def ExternalEngineConfig) string {
			def.Defaults.GPULayers = nil
			return CanonicalConfigDigest(name, def)
		},
		"defaults_gpu_layers_val": func(name string, def ExternalEngineConfig) string {
			def.Defaults.GPULayers = intPtr(32)
			return CanonicalConfigDigest(name, def)
		},
		"health_path": func(name string, def ExternalEngineConfig) string {
			def.Health.Path = "/readyz"
			return CanonicalConfigDigest(name, def)
		},
		"health_ready": func(name string, def ExternalEngineConfig) string {
			def.Health.ReadyStatus = []int{200}
			return CanonicalConfigDigest(name, def)
		},
		"health_loading": func(name string, def ExternalEngineConfig) string {
			def.Health.LoadingStatus = []int{503}
			return CanonicalConfigDigest(name, def)
		},
		"health_timeout": func(name string, def ExternalEngineConfig) string {
			def.Health.StartupTimeout = "120s"
			return CanonicalConfigDigest(name, def)
		},
		"capabilities": func(name string, def ExternalEngineConfig) string {
			def.Capabilities.Embeddings = true
			return CanonicalConfigDigest(name, def)
		},
		"environment_value": func(name string, def ExternalEngineConfig) string {
			def.Environment = map[string]string{"ALPHA": "99", "BETA": "2", "GAMMA": "3"}
			return CanonicalConfigDigest(name, def)
		},
		"resources_ram": func(name string, def ExternalEngineConfig) string {
			def.Resources.RAMMiB = 8192
			return CanonicalConfigDigest(name, def)
		},
		"resources_vram": func(name string, def ExternalEngineConfig) string {
			def.Resources.VRAMMiB = 24576
			return CanonicalConfigDigest(name, def)
		},
		"resources_gpu_index_nil": func(name string, def ExternalEngineConfig) string {
			def.Resources.GPUIndex = nil
			return CanonicalConfigDigest(name, def)
		},
		"resources_gpu_index_val": func(name string, def ExternalEngineConfig) string {
			def.Resources.GPUIndex = intPtr(1)
			return CanonicalConfigDigest(name, def)
		},
		"resources_exclusive_nil": func(name string, def ExternalEngineConfig) string {
			def.Resources.Exclusive = nil
			return CanonicalConfigDigest(name, def)
		},
		"resources_exclusive_false": func(name string, def ExternalEngineConfig) string {
			def.Resources.Exclusive = boolPtr(false)
			return CanonicalConfigDigest(name, def)
		},
	}

	for field, mutate := range mutations {
		got := mutate("eng", base)
		if got == dBase {
			t.Errorf("CanonicalConfigDigest did not change when mutating %s", field)
		}
	}

	// CanonicalIdentityDigest sensitivity to executable content, resolved path, and config.
	shaA := strings.Repeat("a", 64)
	shaB := strings.Repeat("b", 64)
	idBase := CanonicalIdentityDigest("eng", base, shaA, "/nix/store/111/bin/server")
	idSame := CanonicalIdentityDigest("eng", reordered, shaA, "/nix/store/111/bin/server")
	if idBase != idSame {
		t.Fatalf("CanonicalIdentityDigest not invariant under map/slice reorder: %s != %s", idBase, idSame)
	}
	if CanonicalIdentityDigest("eng", base, shaB, "/nix/store/111/bin/server") == idBase {
		t.Error("CanonicalIdentityDigest did not change when execSHA256 changed")
	}
	if CanonicalIdentityDigest("eng", base, shaA, "/nix/store/222/bin/server") == idBase {
		t.Error("CanonicalIdentityDigest did not change when resolvedExecPath changed")
	}
	mod := base
	mod.Args = append(append([]string(nil), base.Args...), "--extra")
	if CanonicalIdentityDigest("eng", mod, shaA, "/nix/store/111/bin/server") == idBase {
		t.Error("CanonicalIdentityDigest did not change when config changed")
	}
}

func TestExternalEnginePolicyHelpers(t *testing.T) {
	if IsExternalEnginePolicy("auto") || IsExternalEnginePolicy("llama.cpp") {
		t.Error("managed policy should not be treated as external")
	}
	if !IsExternalEnginePolicy("external:custom-llama") || !IsExternalEnginePolicy(" external:custom ") {
		t.Error("external policy not detected")
	}
	name, ok := ParseExternalEnginePolicy(" external:my-engine ")
	if !ok || name != "my-engine" {
		t.Errorf("ParseExternalEnginePolicy = (%q, %v), want (\"my-engine\", true)", name, ok)
	}
	if _, ok := ParseExternalEnginePolicy("llama.cpp"); ok {
		t.Error("ParseExternalEnginePolicy matched non-external policy")
	}
	if got := FormatExternalEnginePolicy(" my-engine "); got != "external:my-engine" {
		t.Errorf("FormatExternalEnginePolicy = %q, want \"external:my-engine\"", got)
	}
}

func TestSensitiveExternalEnvKeysRedactionAndRejection(t *testing.T) {
	sensitiveKeys := []string{
		"MY_TOKEN",
		"access_token",
		"MY_SECRET",
		"app_secret_val",
		"DB_PASSWORD",
		"user_passwd",
		"OPENAI_API_KEY",
		"service_apikey",
		"SSH_PRIVATE_KEY",
		"BEARER_HEADER",
		"AWS_CREDENTIAL",
		"BASIC_AUTH",
		"AuthHeader",
	}
	for _, k := range sensitiveKeys {
		if !IsSensitiveExternalEnvKey(k) {
			t.Errorf("IsSensitiveExternalEnvKey(%q) = false, want true", k)
		}
		err := ValidateExternalEnvVar(k, "super-secret-value")
		if err == nil {
			t.Errorf("ValidateExternalEnvVar(%q) succeeded, want secret rejection", k)
		} else if !strings.Contains(err.Error(), "external-engines.toml") {
			t.Errorf("ValidateExternalEnvVar(%q) error = %q, want actionable mention of external-engines.toml", k, err.Error())
		}
		def := validGGUFEngine("/opt/bin/server")
		def.Environment = map[string]string{k: "super-secret-value"}
		if err := ValidateExternalEngine("secret-eng", def); err == nil {
			t.Errorf("ValidateExternalEngine accepted sensitive env key %q", k)
		}
	}

	safeKeys := []string{"", "CUDA_VISIBLE_DEVICES", "PYTHONUNBUFFERED", "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "OMP_NUM_THREADS"}
	for _, k := range safeKeys {
		if IsSensitiveExternalEnvKey(k) {
			t.Errorf("IsSensitiveExternalEnvKey(%q) = true, want false", k)
		}
	}

	raw := map[string]string{
		"CUDA_VISIBLE_DEVICES": "0",
		"OPENAI_API_KEY":       "sk-live-secret",
		"my_secret":            "shh",
	}
	redacted := RedactExternalEnv(raw)
	if redacted["CUDA_VISIBLE_DEVICES"] != "0" {
		t.Errorf("safe env altered: %+v", redacted)
	}
	if redacted["OPENAI_API_KEY"] != "<redacted>" || redacted["my_secret"] != "<redacted>" {
		t.Errorf("sensitive keys not redacted: %+v", redacted)
	}
	if raw["OPENAI_API_KEY"] != "sk-live-secret" {
		t.Error("RedactExternalEnv mutated input map")
	}
	if got := RedactExternalEnv(nil); got != nil {
		t.Errorf("RedactExternalEnv(nil) = %v, want nil", got)
	}
}

func TestExternalEngineStatusSanitizedAndInspectRedaction(t *testing.T) {
	def := validGGUFEngine("/opt/bin/server")
	def.Environment = map[string]string{
		"CUDA_VISIBLE_DEVICES": "0",
		"CUSTOM_API_KEY":       "top-secret-123",
	}

	// InspectExternalEngine must redact sensitive values even on invalid status.
	st := InspectExternalEngine("bad-secret", def)
	if st.Status != "invalid" {
		t.Fatalf("InspectExternalEngine status = %q, want invalid", st.Status)
	}
	if st.Config.Environment["CUSTOM_API_KEY"] != "<redacted>" {
		t.Fatalf("InspectExternalEngine leaked secret in Status.Config.Environment: %+v", st.Config.Environment)
	}
	if st.Config.Environment["CUDA_VISIBLE_DEVICES"] != "0" {
		t.Errorf("InspectExternalEngine dropped safe env key: %+v", st.Config.Environment)
	}
	if def.Environment["CUSTOM_API_KEY"] != "top-secret-123" {
		t.Error("InspectExternalEngine mutated caller's def.Environment")
	}

	// Unvalidated in-memory ExternalEngineStatus sanitized explicitly.
	rawStatus := ExternalEngineStatus{
		Name:   "manual",
		Status: "available",
		Config: def,
	}
	sanitized := rawStatus.Sanitized()
	if sanitized.Config.Environment["CUSTOM_API_KEY"] != "<redacted>" {
		t.Fatalf("Sanitized() did not redact secret: %+v", sanitized.Config.Environment)
	}
	if rawStatus.Config.Environment["CUSTOM_API_KEY"] != "top-secret-123" {
		t.Error("Sanitized() mutated original status config")
	}
	// Verify deep clone of slices/maps.
	sanitized.Config.Args[0] = "mutated"
	if rawStatus.Config.Args[0] == "mutated" {
		t.Error("Sanitized() did not clone Config.Args")
	}
}

func TestSaveExternalEnginesFileMode0600(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "external-engines.toml")
	cfg := ExternalEnginesConfig{
		Schema: ExternalEnginesSchemaVersion,
		Engines: map[string]ExternalEngineConfig{
			"custom-llama": validGGUFEngine("/opt/llama/bin/llama-server"),
		},
	}

	if err := SaveExternalEngines(path, cfg); err != nil {
		t.Fatalf("SaveExternalEngines: %v", err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Errorf("SaveExternalEngines perm = %04o, want 0600", got)
	}

	// Existing wider permissions (0644) must be narrowed to 0600 on rewrite.
	if err := os.Chmod(path, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := SaveExternalEngines(path, cfg); err != nil {
		t.Fatalf("SaveExternalEngines rewrite: %v", err)
	}
	info, err = os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o600 {
		t.Errorf("SaveExternalEngines rewritten perm = %04o, want 0600", got)
	}
}

func TestValidateExternalMemoryOverflowBoundsAndRedirectStatuses(t *testing.T) {
	t.Run("memory-mib-overflow-rejected", func(t *testing.T) {
		def := validGGUFEngine("/opt/bin/server")
		def.Resources.RAMMiB = MaxExternalMemoryMiB + 1
		if err := ValidateExternalEngine("ram-overflow", def); err == nil {
			t.Error("ValidateExternalEngine accepted RAMMiB > MaxExternalMemoryMiB")
		}

		def = validGGUFEngine("/opt/bin/server")
		def.Resources.VRAMMiB = MaxExternalMemoryMiB + 1
		if err := ValidateExternalEngine("vram-overflow", def); err == nil {
			t.Error("ValidateExternalEngine accepted VRAMMiB > MaxExternalMemoryMiB")
		}

		// Exact boundary is accepted.
		def = validGGUFEngine("/opt/bin/server")
		def.Resources.RAMMiB = MaxExternalMemoryMiB
		def.Resources.VRAMMiB = MaxExternalMemoryMiB
		if err := ValidateExternalEngine("mem-boundary", def); err != nil {
			t.Errorf("ValidateExternalEngine rejected exact MaxExternalMemoryMiB boundary: %v", err)
		}
	})

	t.Run("3xx-redirect-statuses-rejected", func(t *testing.T) {
		for _, code := range []int{300, 301, 302, 303, 307, 308, 399} {
			def := validGGUFEngine("/opt/bin/server")
			def.Health.ReadyStatus = []int{200, code}
			if err := ValidateExternalEngine("redir-ready", def); err == nil {
				t.Errorf("ValidateExternalEngine accepted redirect status %d in ready_status", code)
			}

			def = validGGUFEngine("/opt/bin/server")
			def.Health.LoadingStatus = []int{503, code}
			if err := ValidateExternalEngine("redir-loading", def); err == nil {
				t.Errorf("ValidateExternalEngine accepted redirect status %d in loading_status", code)
			}
		}
	})
}
