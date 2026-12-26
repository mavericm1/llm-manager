package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/router"
)

// TestExternalHelperProcess is the self-reexec fake OpenAI-compatible HTTP
// server spawned by supervisor tests in this file. When EXT_TEST_HELPER_MODE
// is unset, it returns immediately without doing anything.
func TestExternalHelperProcess(t *testing.T) {
	if os.Getenv("EXT_TEST_HELPER_MODE") != "1" {
		return
	}

	var host, port, modelID, ctxArg string
	args := os.Args
	for i := 0; i < len(args); i++ {
		if args[i] == "--" {
			args = args[i+1:]
			break
		}
	}
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--host":
			if i+1 < len(args) {
				host = args[i+1]
				i++
			}
		case "--port":
			if i+1 < len(args) {
				port = args[i+1]
				i++
			}
		case "--model-id":
			if i+1 < len(args) {
				modelID = args[i+1]
				i++
			}
		case "--ctx":
			if i+1 < len(args) {
				ctxArg = args[i+1]
				i++
			}
		}
	}
	if host == "" {
		host = "127.0.0.1"
	}
	if port == "" {
		_, _ = fmt.Fprintln(os.Stderr, "missing --port")
		os.Exit(2)
	}

	recordPath := os.Getenv("EXT_TEST_RECORD_FILE")
	var recordMu sync.Mutex
	appendRecord := func(line string) {
		if recordPath == "" {
			return
		}
		recordMu.Lock()
		defer recordMu.Unlock()
		f, err := os.OpenFile(recordPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			return
		}
		_, _ = fmt.Fprintln(f, line)
		_ = f.Close()
	}
	appendRecord("ARGV:" + strings.Join(args, " "))
	if ctxArg != "" {
		appendRecord("CTX:" + ctxArg)
	}

	ln, err := net.Listen("tcp", net.JoinHostPort(host, port))
	if err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "listen failed: %v\n", err)
		os.Exit(1)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"object": "list",
			"data":   []map[string]any{{"id": modelID, "object": "model"}},
		})
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		_ = json.Unmarshal(body, &req)
		appendRecord("MODEL:" + req.Model)

		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			flusher, _ := w.(http.Flusher)
			_, _ = fmt.Fprint(w, "data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello \"}}]}\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			_, _ = fmt.Fprint(w, "data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}],\"timings\":{\"prompt_n\":16,\"prompt_per_second\":320.0,\"predicted_n\":8,\"predicted_per_second\":120.0}}\n\n")
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "cmpl-1",
			"object":  "chat.completion",
			"model":   req.Model,
			"choices": []map[string]any{{"index": 0, "message": map[string]string{"role": "assistant", "content": "hello world"}, "finish_reason": "stop"}},
		})
	})

	srv := &http.Server{Handler: mux}
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-sigCh
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()
	_ = srv.Serve(ln)
	os.Exit(0)
}

func testSelfExecutable(t *testing.T) string {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	return filepath.Clean(exe)
}

func writeCanaryScript(t *testing.T, dir, name, markerPath string) string {
	t.Helper()
	script := filepath.Join(dir, name)
	body := fmt.Sprintf("#!/bin/sh\necho executed > %q\nexit 0\n", markerPath)
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatalf("write canary script: %v", err)
	}
	return script
}

func saveExternalConfig(t *testing.T, app *App, cfg config.ExternalEnginesConfig) {
	t.Helper()
	if err := config.SaveExternalEngines(app.BasePaths().ExternalEnginesFile(), cfg); err != nil {
		t.Fatalf("save external-engines.toml: %v", err)
	}
}

func boolPtr(b bool) *bool { return &b }
func intPtr(i int) *int    { return &i }

func helperExternalEngineConfig(t *testing.T, recordFile, upstreamModelID string, optArgs []config.ExternalOptionalArgGroup) config.ExternalEngineConfig {
	t.Helper()
	env := map[string]string{
		"EXT_TEST_HELPER_MODE": "1",
	}
	if recordFile != "" {
		env["EXT_TEST_RECORD_FILE"] = recordFile
	}
	return config.ExternalEngineConfig{
		Description:     "self-reexec fake OpenAI external server",
		Executable:      testSelfExecutable(t),
		Formats:         []string{"gguf"},
		Backend:         "cpu",
		UpstreamModelID: upstreamModelID,
		Args: []string{
			"-test.run=^TestExternalHelperProcess$",
			"--",
			"--host", "${HOST}",
			"--port", "${PORT}",
			"--model-path", "${MODEL_PATH}",
			"--model-id", "${MODEL_ID}",
		},
		OptionalArgs: optArgs,
		Health: config.ExternalHealthConfig{
			Path:           "/health",
			ReadyStatus:    []int{200},
			LoadingStatus:  []int{503},
			StartupTimeout: "15s",
		},
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
		Environment: env,
	}
}

// TestEngineExternalHelpAndDispatch checks help flags, missing subcommand, and
// unknown subcommand behavior on `llmmgr engine external`.
func TestEngineExternalHelpAndDispatch(t *testing.T) {
	for _, form := range []string{"-h", "--help", "help"} {
		t.Run("help "+form, func(t *testing.T) {
			app := newTestApp(t)
			code := dispatchCLI(app, "engine", "external", form)
			if code != 0 {
				t.Fatalf("engine external %s = %d, want 0; stderr: %s", form, code, app.Stderr.(*safeBuffer).String())
			}
			out := app.Stdout.(*safeBuffer).String()
			for _, sub := range []string{"list", "show", "validate", "explain"} {
				if !strings.Contains(out, sub) {
					t.Errorf("help missing %q:\n%s", sub, out)
				}
			}
		})
	}

	t.Run("missing subcommand", func(t *testing.T) {
		app := newTestApp(t)
		if code := dispatchCLI(app, "engine", "external"); code != 2 {
			t.Fatalf("code = %d, want 2", code)
		}
		if !strings.Contains(app.Stderr.(*safeBuffer).String(), "subcommand is required") {
			t.Errorf("stderr = %q", app.Stderr.(*safeBuffer).String())
		}
	})

	t.Run("unknown subcommand", func(t *testing.T) {
		app := newTestApp(t)
		if code := dispatchCLI(app, "engine", "external", "bogus"); code != 2 {
			t.Fatalf("code = %d, want 2", code)
		}
		if !strings.Contains(app.Stderr.(*safeBuffer).String(), "unknown subcommand") {
			t.Errorf("stderr = %q", app.Stderr.(*safeBuffer).String())
		}
	})
}

// TestEngineExternalListShowValidateExplainAndNonExecution exercises
// `engine external list/show/validate/explain` across missing config, valid
// configs (including symlink resolution, disabled & missing engines, secret
// redaction), invalid config, and proves none of them ever execute external binaries.
func TestEngineExternalListShowValidateExplainAndNonExecution(t *testing.T) {
	t.Run("missing file is clean empty list and valid", func(t *testing.T) {
		app := newTestApp(t)
		if code := dispatchCLI(app, "engine", "external", "list"); code != 0 {
			t.Fatalf("list = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		if !strings.Contains(app.Stdout.(*safeBuffer).String(), "no external engines configured") {
			t.Errorf("unexpected stdout: %s", app.Stdout.(*safeBuffer).String())
		}

		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "list", "--json"); code != 0 {
			t.Fatalf("list --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		var rows []externalEngineListJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &rows); err != nil {
			t.Fatalf("unmarshal list JSON: %v", err)
		}
		if len(rows) != 0 {
			t.Fatalf("len(rows) = %d, want 0", len(rows))
		}

		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "validate"); code != 0 {
			t.Fatalf("validate = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
	})

	t.Run("list show validate explain with canary non-execution", func(t *testing.T) {
		app := newTestApp(t)
		set := importBenchModel(t, app)
		binDir := t.TempDir()
		marker := filepath.Join(binDir, "executed.marker")
		realBin := writeCanaryScript(t, binDir, "real-ext", marker)
		symlinkBin := filepath.Join(binDir, "ext-link")
		if err := os.Symlink(realBin, symlinkBin); err != nil {
			t.Fatalf("symlink: %v", err)
		}
		missingBin := filepath.Join(binDir, "does-not-exist")

		cfg := config.ExternalEnginesConfig{
			Schema: config.ExternalEnginesSchemaVersion,
			Engines: map[string]config.ExternalEngineConfig{
				"my-ext": {
					Description:     "operator custom server",
					Executable:      symlinkBin,
					Formats:         []string{"gguf"},
					Backend:         "cpu",
					UpstreamModelID: "upstream-stories",
					Args:            []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--served-name", "${MODEL_ID}"},
					OptionalArgs: []config.ExternalOptionalArgGroup{
						{When: "context_size", Args: []string{"--ctx", "${CONTEXT_SIZE}"}},
					},
					Defaults: config.ExternalEngineDefaults{ContextSize: 2048},
					Health:   config.ExternalHealthConfig{Path: "/healthz", ReadyStatus: []int{200}, LoadingStatus: []int{503}, StartupTimeout: "45s"},
					Capabilities: config.ExternalCapabilitiesConfig{
						ChatCompletions:   true,
						Responses:         true,
						AnthropicMessages: true,
					},
					Environment: map[string]string{
						"CUSTOM_FLAG": "enabled",
					},
					Resources: config.ExternalResourcesConfig{RAMMiB: 1024},
				},
				"disabled-ext": {
					Enabled:    boolPtr(false),
					Executable: missingBin,
					Formats:    []string{"gguf"},
					Backend:    "cpu",
					Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
					Capabilities: config.ExternalCapabilitiesConfig{
						ChatCompletions: true,
					},
				},
			},
		}
		saveExternalConfig(t, app, cfg)

		// 1. list text + JSON
		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "list"); code != 0 {
			t.Fatalf("list = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		listOut := app.Stdout.(*safeBuffer).String()
		for _, want := range []string{"NAME", "BACKEND", "FORMATS", "STATUS", "my-ext", "available", "disabled-ext", "disabled"} {
			if !strings.Contains(listOut, want) {
				t.Errorf("list output missing %q:\n%s", want, listOut)
			}
		}

		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "list", "--json"); code != 0 {
			t.Fatalf("list --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		var listRows []externalEngineListJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &listRows); err != nil {
			t.Fatalf("decode list JSON: %v", err)
		}
		if len(listRows) != 2 {
			t.Fatalf("len(listRows) = %d, want 2", len(listRows))
		}

		// 2. show text + JSON (verifying symlink target, digests, operator-declared label)
		wantResolvedBin, err := filepath.EvalSymlinks(realBin)
		if err != nil {
			t.Fatalf("EvalSymlinks(%s): %v", realBin, err)
		}
		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "show", "my-ext"); code != 0 {
			t.Fatalf("show = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		showOut := app.Stdout.(*safeBuffer).String()
		for _, want := range []string{
			"external:my-ext",
			"symlink target: " + wantResolvedBin,
			"executable sha256:",
			"config digest:",
			"identity digest:",
			"operator-declared",
			"chat_completions",
			"responses",
			"anthropic_messages",
			"GET /healthz",
			"scheduling policy:",
			"context_size=2048",
			"CUSTOM_FLAG=enabled",
		} {
			if !strings.Contains(showOut, want) {
				t.Errorf("show output missing %q:\n%s", want, showOut)
			}
		}

		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "show", "--json", "external:my-ext"); code != 0 {
			t.Fatalf("show --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		var showJSON externalEngineShowJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &showJSON); err != nil {
			t.Fatalf("decode show JSON: %v", err)
		}
		if showJSON.Name != "my-ext" || showJSON.ConfigDigest == "" || showJSON.IdentityDigest == "" {
			t.Errorf("unexpected show JSON: %+v", showJSON)
		}
		if showJSON.Environment["CUSTOM_FLAG"] != "enabled" {
			t.Errorf("show JSON missing CUSTOM_FLAG: %+v", showJSON.Environment)
		}

		// 3. validate passes when disabled engine has missing binary
		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "validate", "--json"); code != 0 {
			t.Fatalf("validate --json = %d; stderr: %s; stdout: %s",
				code, app.Stderr.(*safeBuffer).String(), app.Stdout.(*safeBuffer).String())
		}
		var valRep externalValidateReportJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &valRep); err != nil {
			t.Fatalf("decode validate JSON: %v", err)
		}
		if !valRep.Valid || len(valRep.Engines) != 2 {
			t.Errorf("unexpected validate report: %+v", valRep)
		}

		// 4. explain text + JSON (with runtime flag override)
		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "explain", "my-ext", set.SetDigest, "--ctx", "4096"); code != 0 {
			t.Fatalf("explain = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		explOut := app.Stdout.(*safeBuffer).String()
		for _, want := range []string{
			"Config digest:",
			"External engine: my-ext (external:my-ext)",
			"<supervisor-assigned-port>",
			"upstream-stories",
			"4096",
			"GET /healthz",
			"scheduling policy:",
			"CUSTOM_FLAG=enabled",
		} {
			if !strings.Contains(explOut, want) {
				t.Errorf("explain output missing %q:\n%s", want, explOut)
			}
		}

		app.Stdout = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "explain", "--json", "my-ext", set.SetDigest); code != 0 {
			t.Fatalf("explain --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		var explJSON externalExplainJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &explJSON); err != nil {
			t.Fatalf("decode explain JSON: %v", err)
		}
		if explJSON.EngineName != "my-ext" || explJSON.ConfigDigest == "" || explJSON.EngineRef.Digest == "" || explJSON.UpstreamModelID != "upstream-stories" {
			t.Errorf("unexpected explain JSON: %+v", explJSON)
		}

		// 5. validate fails when an enabled engine points to a missing binary
		cfg.Engines["missing-enabled"] = config.ExternalEngineConfig{
			Executable: missingBin,
			Formats:    []string{"gguf"},
			Backend:    "cpu",
			Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
			Capabilities: config.ExternalCapabilitiesConfig{
				ChatCompletions: true,
			},
		}
		saveExternalConfig(t, app, cfg)

		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "validate"); code == 0 {
			t.Fatalf("validate with missing enabled binary = 0, want non-zero")
		}
		if !strings.Contains(app.Stdout.(*safeBuffer).String(), "missing") {
			t.Errorf("validate stdout should mention missing:\n%s", app.Stdout.(*safeBuffer).String())
		}

		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "validate", "--json"); code == 0 {
			t.Fatalf("validate --json with missing enabled binary = 0, want non-zero")
		}
		var badVal externalValidateReportJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &badVal); err != nil {
			t.Fatalf("decode failed validate JSON: %v", err)
		}
		if badVal.Valid || len(badVal.Errors) == 0 {
			t.Errorf("expected invalid report with errors, got: %+v", badVal)
		}

		// Canary check: NONE of list/show/validate/explain ever executed realBin.
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("canary marker %s exists — inspection command executed external binary!", marker)
		}
	})

	t.Run("secret env keys rejected and JSON outputs never leak secret canaries", func(t *testing.T) {
		app := newTestApp(t)
		set := importBenchModel(t, app)
		bin := writeFakeEngineBin(t, t.TempDir())
		cfgPath := app.BasePaths().ExternalEnginesFile()
		if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
			t.Fatal(err)
		}

		// 1. ValidateExternalEnvVar / LoadExternalEngines / `engine external validate`
		// MUST reject secret-looking environment variable keys and never echo values.
		for _, tc := range []struct {
			key    string
			canary string
		}{
			{key: "OPENAI_API_KEY", canary: "CANARY-OPENAI-SECRET-9876"},
			{key: "MY_SECRET", canary: "CANARY-MY-SECRET-5432"},
			{key: "MY_TOKEN", canary: "CANARY-MY-TOKEN-1098"},
		} {
			rawTOML := fmt.Sprintf(`schema = 1

[engines.secret-ext]
executable = %q
formats = ["gguf"]
backend = "cpu"
args = ["--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"]

[engines.secret-ext.capabilities]
chat_completions = true

[engines.secret-ext.environment]
%s = %q
`, bin, tc.key, tc.canary)
			if err := os.WriteFile(cfgPath, []byte(rawTOML), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := config.LoadExternalEngines(cfgPath); err == nil {
				t.Fatalf("LoadExternalEngines accepted secret env key %q", tc.key)
			} else if strings.Contains(err.Error(), tc.canary) {
				t.Fatalf("LoadExternalEngines error leaked secret canary for %q: %v", tc.key, err)
			}

			for _, cmdArgs := range [][]string{
				{"engine", "external", "validate"},
				{"engine", "external", "validate", "--json"},
				{"engine", "external", "show", "--json", "secret-ext"},
				{"engine", "external", "explain", "--json", "secret-ext", set.SetDigest},
			} {
				app.Stdout = &safeBuffer{}
				app.Stderr = &safeBuffer{}
				if code := dispatchCLI(app, cmdArgs...); code == 0 {
					t.Fatalf("llmmgr %s with secret env key %q = 0, want non-zero", strings.Join(cmdArgs, " "), tc.key)
				}
				combined := app.Stdout.(*safeBuffer).String() + "\n" + app.Stderr.(*safeBuffer).String()
				if strings.Contains(combined, tc.canary) {
					t.Fatalf("llmmgr %s leaked secret canary %q:\n%s", strings.Join(cmdArgs, " "), tc.canary, combined)
				}
			}
		}

		// 2. Defense-in-depth JSON canary check: InspectExternalEngine.Sanitized(),
		// config.RedactExternalEnv, and redactDryRunEnvPairs strip synthetic secret
		// values from full serialized show --json and explain --json payloads (both
		// success and partial failure!).
		const secretCanary = "CANARY-RAW-SECRET-NEVER-SERIALIZE"
		rawDef := config.ExternalEngineConfig{
			Executable: bin,
			Formats:    []string{"gguf"},
			Backend:    "cpu",
			Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
			Capabilities: config.ExternalCapabilitiesConfig{
				ChatCompletions: true,
			},
			Environment: map[string]string{
				"SAFE_KEY":   "safe-value",
				"MY_SECRET":  secretCanary,
				"AUTH_TOKEN": secretCanary,
			},
		}
		showPayload := externalEngineShowJSON{
			ConfigPath:  cfgPath,
			Name:        "synthetic-ext",
			Policy:      config.FormatExternalEnginePolicy("synthetic-ext"),
			Status:      config.InspectExternalEngine("synthetic-ext", rawDef).Sanitized(),
			Environment: config.RedactExternalEnv(rawDef.Environment),
		}
		showRawJSON, err := json.Marshal(showPayload)
		if err != nil {
			t.Fatalf("marshal show JSON: %v", err)
		}
		if strings.Contains(string(showRawJSON), secretCanary) {
			t.Fatalf("serialized show JSON leaked secret canary:\n%s", string(showRawJSON))
		}
		var decodedShow externalEngineShowJSON
		if err := json.Unmarshal(showRawJSON, &decodedShow); err != nil {
			t.Fatalf("unmarshal show JSON: %v", err)
		}
		if decodedShow.Environment["MY_SECRET"] != "<redacted>" || decodedShow.Status.Config.Environment["MY_SECRET"] != "<redacted>" {
			t.Fatalf("show JSON did not redact MY_SECRET: env=%+v status.config.env=%+v",
				decodedShow.Environment, decodedShow.Status.Config.Environment)
		}

		explPayload := externalExplainJSON{
			ExternalExplanation: internalapp.ExternalExplanation{
				EngineName:         "synthetic-ext",
				Status:             config.InspectExternalEngine("synthetic-ext", rawDef).Sanitized(),
				DryRunEnv:          redactDryRunEnvPairs([]string{"SAFE_KEY=safe-value", "MY_SECRET=" + secretCanary, "OPENAI_API_KEY=" + secretCanary}),
				CompatibilityError: "partial failure: unsupported option",
			},
		}
		explRawJSON, err := json.Marshal(explPayload)
		if err != nil {
			t.Fatalf("marshal explain JSON: %v", err)
		}
		if strings.Contains(string(explRawJSON), secretCanary) {
			t.Fatalf("serialized partial-failure explain JSON leaked secret canary:\n%s", string(explRawJSON))
		}
		var decodedExpl externalExplainJSON
		if err := json.Unmarshal(explRawJSON, &decodedExpl); err != nil {
			t.Fatalf("unmarshal explain JSON: %v", err)
		}
		if decodedExpl.Status.Config.Environment["MY_SECRET"] != "<redacted>" {
			t.Fatalf("explain JSON did not redact status.config.environment: %+v", decodedExpl.Status.Config.Environment)
		}

		// 3. Real CLI `show --json` and `explain --json` (both success AND partial failure
		// via unsupported --batch 256) with valid config emit well-formed JSON with no
		// secret canaries anywhere in stdout/stderr.
		saveExternalConfig(t, app, config.ExternalEnginesConfig{
			Schema: config.ExternalEnginesSchemaVersion,
			Engines: map[string]config.ExternalEngineConfig{
				"clean-ext": {
					Executable: bin,
					Formats:    []string{"gguf"},
					Backend:    "cpu",
					Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
					Capabilities: config.ExternalCapabilitiesConfig{
						ChatCompletions: true,
					},
					Environment: map[string]string{"SAFE_KEY": "safe-value"},
				},
			},
		})
		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "explain", "--json", "clean-ext", set.SetDigest); code != 0 {
			t.Fatalf("explain --json success = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}
		var okExpl externalExplainJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &okExpl); err != nil {
			t.Fatalf("decode explain --json success: %v", err)
		}
		if okExpl.CompatibilityError != "" {
			t.Fatalf("expected empty compatibility_error on success, got %q", okExpl.CompatibilityError)
		}

		// Partial failure: --batch 256 is unsupported by clean-ext, so explain --json
		// emits the partial JSON explanation AND exits non-zero.
		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "explain", "--json", "--batch", "256", "clean-ext", set.SetDigest); code == 0 {
			t.Fatalf("explain --json partial failure = 0, want non-zero")
		}
		partialRaw := app.Stdout.(*safeBuffer).String()
		var partialExpl externalExplainJSON
		if err := json.Unmarshal([]byte(partialRaw), &partialExpl); err != nil {
			t.Fatalf("decode explain --json partial failure: %v\nraw: %s", err, partialRaw)
		}
		if partialExpl.EngineName != "clean-ext" || partialExpl.CompatibilityError == "" {
			t.Errorf("expected partial failure explanation with compatibility_error, got: %+v", partialExpl)
		}
	})

	t.Run("invalid external-engines.toml returns error cleanly", func(t *testing.T) {
		app := newTestApp(t)
		cfgPath := app.BasePaths().ExternalEnginesFile()
		if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(cfgPath, []byte("schema = 99\n[engines.bad]\nexecutable = \"relative\"\n"), 0o600); err != nil {
			t.Fatal(err)
		}

		if code := dispatchCLI(app, "engine", "external", "list"); code == 0 {
			t.Fatalf("list on invalid config = 0, want non-zero")
		}
		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, "engine", "external", "validate", "--json"); code == 0 {
			t.Fatalf("validate --json on invalid config = 0, want non-zero")
		}
		var rep externalValidateReportJSON
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &rep); err != nil {
			t.Fatalf("decode invalid validate JSON: %v", err)
		}
		if rep.Valid || rep.Error == "" {
			t.Errorf("expected invalid JSON report with error, got: %+v", rep)
		}
	})
}

// TestCatalogAddExternalPolicyAndEndpoints verifies `catalog add --engine-policy external:<name>`
// name validation, non-blocking warnings when undefined/disabled/missing, and
// `catalog list --endpoints` displaying declared native APIs.
func TestCatalogAddExternalPolicyAndEndpoints(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)

	// Invalid external policy names are rejected.
	for _, badPolicy := range []string{"external:", "external:llama.cpp", "external:../escape", "external:bad name"} {
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, "catalog", "add", "--engine-policy", badPolicy, "bad-id", set.SetDigest); code == 0 {
			t.Fatalf("catalog add --engine-policy %q = 0, want non-zero", badPolicy)
		}
	}

	// Undefined external engine warns on stderr but STILL saves the catalog entry.
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "catalog", "add", "--engine-policy", "external:my-custom", "ext-model", set.SetDigest); code != 0 {
		t.Fatalf("catalog add undefined external = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "is not defined") {
		t.Errorf("expected undefined external warning on stderr, got: %s", app.Stderr.(*safeBuffer).String())
	}

	// Now configure the external engine with native Responses + Anthropic Messages APIs.
	bin := writeFakeEngineBin(t, t.TempDir())
	saveExternalConfig(t, app, config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"my-custom": {
				Executable: bin,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions:      true,
					Responses:            true,
					AnthropicMessages:    true,
					AnthropicCountTokens: true,
				},
			},
		},
	})

	// `catalog list --endpoints --json` exposes the declared native routes.
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "catalog", "list", "--endpoints", "--json"); code != 0 {
		t.Fatalf("catalog list --endpoints --json = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
	}
	var routes map[string][]string
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &routes); err != nil {
		t.Fatalf("decode catalog endpoints JSON: %v", err)
	}
	got := strings.Join(routes["ext-model"], ",")
	for _, want := range []string{"/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens"} {
		if !strings.Contains(got, want) {
			t.Errorf("catalog endpoints for ext-model missing %q: %v", want, routes["ext-model"])
		}
	}
}

// TestRunExternalExplainAndRejectEngineBin verifies `run` rejects combining
// `--engine external:<name>` with `--engine-bin` and supports `--explain` +
// supervised startup/shutdown against the self-reexec external server.
func TestRunExternalExplainAndRejectEngineBin(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	bin := writeFakeEngineBin(t, t.TempDir())

	// Reject combining --engine external:<name> with --engine-bin.
	if code := dispatchCLI(app, "run", "--engine", "external:my-srv", "--engine-bin", bin, set.SetDigest); code != 2 {
		t.Fatalf("run with --engine external + --engine-bin = %d, want 2", code)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "cannot be combined") {
		t.Errorf("stderr missing conflict message: %s", app.Stderr.(*safeBuffer).String())
	}

	// Run --explain --engine external:my-srv against the self-reexec server and stop cleanly.
	saveExternalConfig(t, app, config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"my-srv": helperExternalEngineConfig(t, "", "run-upstream-id", nil),
		},
	})

	ctx, cancel := context.WithCancel(context.Background())
	app.ctxOverride = ctx
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}

	done := make(chan int, 1)
	go func() {
		done <- dispatchCLI(app, "run", "--explain", "--engine", "external:my-srv", set.SetDigest)
	}()

	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if strings.Contains(app.Stdout.(*safeBuffer).String(), "attached to the engine") {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	cancel()

	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("run --explain --engine external:my-srv = %d, want 0; stderr:\n%s\nstdout:\n%s",
				code, app.Stderr.(*safeBuffer).String(), app.Stdout.(*safeBuffer).String())
		}
	case <-time.After(15 * time.Second):
		t.Fatal("run did not shut down within 15s")
	}

	out := app.Stdout.(*safeBuffer).String()
	for _, want := range []string{
		"External engine: my-srv (external:my-srv)",
		"scheduling policy:",
		"health check: GET /health",
		"dry-run command",
		"llmmgr: serving",
		"llmmgr: engine stopped",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("run stdout missing %q:\n%s", want, out)
		}
	}
}

// TestServeUntrackedLedgerBackendSkipsExclusiveAllAndReloadPreservesConfig
// verifies both serve-side guarantees:
//  1. untrackedLedgerBackend skips ExclusiveAll external entries so managed
//     CUDA ledger accounting is NOT disabled globally.
//  2. ReloadExternalEngines and SIGHUP watchCatalogReload preserve the previous
//     valid external engine config and catalog on invalid external-engines.toml.
func TestServeUntrackedLedgerBackendSkipsExclusiveAllAndReloadPreservesConfig(t *testing.T) {
	t.Run("untrackedLedgerBackend skips ExclusiveAll entries", func(t *testing.T) {
		ledger, err := router.NewResourceLedger([]router.DeviceCapacity{
			{ID: router.GPUDeviceID(router.DeviceKindCUDA, 0), Kind: router.DeviceKindCUDA, Index: 0, Name: "Test GPU", TotalBytes: 24 << 30, UsableBytes: 22 << 30},
			{ID: router.HostRAMDeviceID, Kind: router.DeviceKindRAM, Index: 0, Name: "System RAM", TotalBytes: 64 << 30, UsableBytes: 60 << 30},
		})
		if err != nil {
			t.Fatalf("NewResourceLedger: %v", err)
		}
		entries := []router.CatalogEntry{
			{
				PublicID:    "managed-cuda",
				Provisioned: true,
				Workload:    adapters.Workload{Engine: adapters.EngineRef{Backend: "cuda"}},
			},
			{
				PublicID:     "external-vulkan",
				Provisioned:  true,
				ExclusiveAll: true,
				Workload:     adapters.Workload{Engine: adapters.EngineRef{Backend: "vulkan"}},
			},
		}
		if got := untrackedLedgerBackend(entries, ledger); got != "" {
			t.Fatalf("untrackedLedgerBackend = %q, want empty when untracked entry is ExclusiveAll", got)
		}

		// Without ExclusiveAll, an untracked Vulkan entry still triggers slot-count fallback.
		entries[1].ExclusiveAll = false
		if got := untrackedLedgerBackend(entries, ledger); got != "vulkan" {
			t.Fatalf("untrackedLedgerBackend without ExclusiveAll = %q, want vulkan", got)
		}
	})

	t.Run("ReloadExternalEngines and SIGHUP reload preserve previous valid config on error", func(t *testing.T) {
		app := newTestApp(t)
		set := importBenchModel(t, app)
		bin := writeFakeEngineBin(t, t.TempDir())

		saveExternalConfig(t, app, config.ExternalEnginesConfig{
			Schema: config.ExternalEnginesSchemaVersion,
			Engines: map[string]config.ExternalEngineConfig{
				"ext-a": {
					Executable: bin,
					Formats:    []string{"gguf"},
					Backend:    "cpu",
					Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
					Capabilities: config.ExternalCapabilitiesConfig{
						ChatCompletions: true,
					},
				},
			},
		})
		if err := app.ReloadExternalEngines(); err != nil {
			t.Fatalf("initial ReloadExternalEngines: %v", err)
		}
		if _, ok := app.ExternalEnginesSnapshot().Engines["ext-a"]; !ok {
			t.Fatalf("ext-a missing after valid reload")
		}

		if code := dispatchCLI(app, "catalog", "add", "--engine-policy", "external:ext-a", "model-ext", set.SetDigest); code != 0 {
			t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		entries, provisioned, err := app.buildServeCatalog(ctx)
		if err != nil || provisioned != 1 {
			t.Fatalf("buildServeCatalog = (%d provisioned, %v), want 1, nil", provisioned, err)
		}
		cat, err := router.NewCatalog(entries...)
		if err != nil {
			t.Fatalf("NewCatalog: %v", err)
		}
		sup, err := app.Supervisor()
		if err != nil {
			t.Fatalf("Supervisor: %v", err)
		}
		registerCatalogExternalAdapters(sup, entries)
		rt, err := router.NewRouter(router.Config{Host: "127.0.0.1"}, cat, sup)
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close(context.Background()) }()

		// Corrupt external-engines.toml and trigger reload via sighupCh.
		if err := os.WriteFile(app.BasePaths().ExternalEnginesFile(), []byte("not valid toml [[["), 0o600); err != nil {
			t.Fatal(err)
		}
		app.Stderr = &safeBuffer{}
		sighupCh := make(chan os.Signal, 1)
		go watchCatalogReload(app, ctx, rt, sup, sighupCh)

		sighupCh <- syscall.SIGHUP
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if strings.Contains(app.Stderr.(*safeBuffer).String(), "external-engines.toml reload failed") {
				break
			}
			time.Sleep(15 * time.Millisecond)
		}
		if !strings.Contains(app.Stderr.(*safeBuffer).String(), "external-engines.toml reload failed") {
			t.Fatalf("expected external-engines.toml reload failure warning; stderr: %s", app.Stderr.(*safeBuffer).String())
		}

		// Previous valid ExternalEngines config MUST be preserved.
		if _, ok := app.ExternalEnginesSnapshot().Engines["ext-a"]; !ok {
			t.Fatalf("previous valid external engine ext-a was lost after failed reload")
		}
		// Previous working adapter registry MUST still contain external:ext-a.
		if _, err := app.AdapterRegistry().Lookup(external.AdapterName("ext-a"), external.AdapterVersion); err != nil {
			t.Fatalf("AdapterRegistry lost external:ext-a after failed reload: %v", err)
		}
	})
}

// TestBenchExternalRejectsInvalidModesAndRunsEndToEnd verifies `bench --engine external:<name>`:
//   - rejects --llama-bench
//   - rejects --engine-bin
//   - rejects external engine without chat_completions
//   - runs end-to-end against self-reexec fake OpenAI server, verifying translated
//     upstream_model_id and recorded bench.Record.
func TestBenchExternalRejectsInvalidModesAndRunsEndToEnd(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	bin := writeFakeEngineBin(t, dir)
	benchBin := writeFakeLlamaBench(t, dir)

	// 1. Reject --llama-bench with external:<name>.
	if code := dispatchCLI(app, "bench", "--engine", "external:my-bench", "--llama-bench", benchBin, set.SetDigest); code != 2 {
		t.Fatalf("bench external + --llama-bench = %d, want 2", code)
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "--llama-bench") {
		t.Errorf("stderr missing --llama-bench error: %s", app.Stderr.(*safeBuffer).String())
	}

	// 2. Reject --engine-bin with external:<name>.
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "bench", "--engine", "external:my-bench", "--engine-bin", bin, set.SetDigest); code != 2 {
		t.Fatalf("bench external + --engine-bin = %d, want 2", code)
	}

	// 3. Reject embeddings-only external engine (no chat_completions).
	recordFile := filepath.Join(dir, "requests.log")
	saveExternalConfig(t, app, config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"embed-only": {
				Executable: bin,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Capabilities: config.ExternalCapabilitiesConfig{
					Embeddings: true,
				},
			},
			"chat-srv": helperExternalEngineConfig(t, recordFile, "translated-upstream-model", nil),
		},
	})

	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "bench", "--engine", "external:embed-only", set.SetDigest); code == 0 {
		t.Fatalf("bench embeddings-only external engine = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "chat_completions") {
		t.Errorf("stderr missing chat_completions requirement: %s", app.Stderr.(*safeBuffer).String())
	}

	// 4. End-to-end bench against self-reexec fake OpenAI server!
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	code := dispatchCLI(app, "bench",
		"--engine", "external:chat-srv",
		"--prompt-tokens", "16",
		"--gen-tokens", "8",
		"--runs", "1",
		"--warmup", "1",
		"--json",
		set.SetDigest,
	)
	if code != 0 {
		t.Fatalf("bench --engine external:chat-srv = %d, want 0; stderr:\n%s", code, app.Stderr.(*safeBuffer).String())
	}
	var rec bench.Record
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &rec); err != nil {
		t.Fatalf("decode bench JSON: %v\nstdout: %s", err, app.Stdout.(*safeBuffer).String())
	}
	if rec.EngineOrigin != adapters.OriginExternal || rec.EngineName != "external:chat-srv" {
		t.Errorf("unexpected record engine: name=%q origin=%q", rec.EngineName, rec.EngineOrigin)
	}
	if rec.Metrics.GenTokensPerSec <= 0 {
		t.Errorf("expected positive gen tok/s, got %v", rec.Metrics.GenTokensPerSec)
	}

	rawRec, err := os.ReadFile(recordFile)
	if err != nil {
		t.Fatalf("read helper record file: %v", err)
	}
	if !strings.Contains(string(rawRec), "MODEL:translated-upstream-model") {
		t.Errorf("expected bench request to send translated upstream_model_id; got:\n%s", string(rawRec))
	}
}

func TestOptimizeExternalReusesBenchWithDefaults(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	logPath := filepath.Join(t.TempDir(), "requests.log")
	def := helperExternalEngineConfig(t, logPath, "upstream", []config.ExternalOptionalArgGroup{
		{When: "context_size", Args: []string{"--ctx", "${CONTEXT_SIZE}"}},
		{When: "threads", Args: []string{"--threads", "${THREADS}"}},
		{When: "batch_size", Args: []string{"--batch", "${BATCH_SIZE}"}},
	})
	def.Defaults = config.ExternalEngineDefaults{ContextSize: 512, Threads: 4, BatchSize: 32}
	saveExternalConfig(t, app, config.ExternalEnginesConfig{
		Schema:  config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{"cpu": def},
	})
	if code := dispatchCLI(app, "profile", "set", "small", "--threads", "2"); code != 0 {
		t.Fatalf("profile set: %s", app.Stderr.(*safeBuffer).String())
	}
	run := func(result any, args ...string) {
		t.Helper()
		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		args = append(args, "--engine", "external:cpu", "--prompt-tokens", "16",
			"--gen-tokens", "8", "--runs", "1", "--warmup", "0", "--json", set.SetDigest)
		if code := dispatchCLI(app, args...); code != 0 {
			t.Fatalf("%s: %s", args[0], app.Stderr.(*safeBuffer).String())
		}
		if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), result); err != nil {
			t.Fatalf("%s: %v", args[0], err)
		}
	}
	var measured bench.Record
	run(&measured, "bench", "--profile", "small")
	if measured.Options.ContextSize != 512 || measured.Options.Threads != 2 || measured.Key.BatchSize != 32 {
		t.Fatalf("unexpected bench defaults or override: %+v", measured)
	}
	checkOptimize := func(wantLaunches int, args ...string) {
		t.Helper()
		var report bench.OptimizeReport
		run(&report, append([]string{"optimize", "--profiles", "small"}, args...)...)
		if report.Recommended == nil {
			t.Fatalf("no recommendation: %+v", report.Failures)
		}
		rec := report.Recommended.Record
		if rec.KeyHash != measured.KeyHash || rec.Options.ContextSize != 512 || rec.Options.Threads != 2 || rec.Options.BatchSize != 32 {
			t.Errorf("optimize options %+v, key %s, want bench options %+v, key %s", rec.Options, rec.KeyHash, measured.Options, measured.KeyHash)
		}
		log, err := os.ReadFile(logPath)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Count(string(log), "ARGV:"); got != wantLaunches {
			t.Errorf("got %d engine launches, want %d", got, wantLaunches)
		}
	}
	checkOptimize(1)
	checkOptimize(2, "--force")
}

// TestOptimizeExternalAutoExcludesAndFiltersOptions verifies:
//   - `--engine auto` NEVER selects external engines
//   - explicit `--engine external:<name>` filters unsupported options
//     (flash_attention, gpu_layers, batch_size, etc.) instead of sweeping into failures
//   - end-to-end optimization against the self-reexec fake OpenAI server passes
//     the translated upstream_model_id and produces a valid ranking.
func TestOptimizeExternalAutoExcludesAndFiltersOptions(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	dir := t.TempDir()
	recordFile := filepath.Join(dir, "opt-requests.log")

	saveExternalConfig(t, app, config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"opt-srv": helperExternalEngineConfig(t, recordFile, "opt-upstream-id", []config.ExternalOptionalArgGroup{
				{When: "context_size", Args: []string{"--ctx", "${CONTEXT_SIZE}"}},
			}),
		},
	})

	// 1. `--engine auto` MUST NOT pick external engines when no managed engines exist.
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "optimize", "--engine", "auto", set.SetDigest); code == 0 {
		t.Fatalf("optimize --engine auto with only external engine = 0, want non-zero")
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "no engines are installed") {
		t.Errorf("expected no installed managed engines error, got: %s", app.Stderr.(*safeBuffer).String())
	}

	// 2. Named profiles: one supported (context_size), one unsupported (batch_size + gpu_layers).
	pdoc, err := profiles.LoadProfiles(profilesPath(app))
	if err != nil {
		t.Fatal(err)
	}
	if err := profiles.Set(pdoc, profiles.Profile{
		Name:    "supported-ctx",
		Options: adapters.RuntimeOptions{ContextSize: 1024},
	}); err != nil {
		t.Fatal(err)
	}
	if err := profiles.Set(pdoc, profiles.Profile{
		Name:    "unsupported-gpu",
		Options: adapters.RuntimeOptions{GPULayers: intPtr(-1), BatchSize: 512},
	}); err != nil {
		t.Fatal(err)
	}
	if err := profiles.SaveProfiles(profilesPath(app), pdoc); err != nil {
		t.Fatal(err)
	}

	// Explicit --engine external:opt-srv filters unsupported-gpu and measures supported-ctx cleanly.
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	code := dispatchCLI(app, "optimize",
		"--engine", "external:opt-srv",
		"--profiles", "supported-ctx,unsupported-gpu",
		"--prompt-tokens", "16",
		"--gen-tokens", "8",
		"--runs", "1",
		"--warmup", "0",
		"--json",
		set.SetDigest,
	)
	if code != 0 {
		t.Fatalf("optimize --engine external:opt-srv = %d; stderr:\n%s", code, app.Stderr.(*safeBuffer).String())
	}
	if !strings.Contains(app.Stderr.(*safeBuffer).String(), "skipping profile \"unsupported-gpu\"") {
		t.Errorf("expected skipping note for unsupported-gpu, stderr:\n%s", app.Stderr.(*safeBuffer).String())
	}
	var report bench.OptimizeReport
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &report); err != nil {
		t.Fatalf("decode optimize JSON: %v", err)
	}
	if len(report.Failures) != 0 {
		t.Errorf("expected 0 optimize failures after option filtering, got: %+v", report.Failures)
	}
	if len(report.Ranked) != 1 || report.Recommended == nil {
		t.Fatalf("expected 1 ranked candidate, got %d (recommended=%v)", len(report.Ranked), report.Recommended)
	}
	rawRec, err := os.ReadFile(recordFile)
	if err != nil {
		t.Fatalf("read helper record file: %v", err)
	}
	if !strings.Contains(string(rawRec), "MODEL:opt-upstream-id") || !strings.Contains(string(rawRec), "CTX:1024") {
		t.Errorf("expected translated model ID and --ctx 1024 in helper log; got:\n%s", string(rawRec))
	}

	// 3. Built-in candidates also filter out flash-attn when unsupported (0 failures).
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	code = dispatchCLI(app, "optimize",
		"--engine", "external:opt-srv",
		"--prompt-tokens", "16",
		"--gen-tokens", "8",
		"--runs", "1",
		"--warmup", "0",
		"--json",
		set.SetDigest,
	)
	if code != 0 {
		t.Fatalf("optimize built-in external = %d; stderr:\n%s", code, app.Stderr.(*safeBuffer).String())
	}
	var builtinReport bench.OptimizeReport
	if err := json.Unmarshal([]byte(app.Stdout.(*safeBuffer).String()), &builtinReport); err != nil {
		t.Fatalf("decode builtin optimize JSON: %v", err)
	}
	if len(builtinReport.Failures) != 0 || len(builtinReport.Ranked) != 1 {
		t.Errorf("expected 1 ranked built-in candidate with 0 failures, got ranked=%d failures=%+v",
			len(builtinReport.Ranked), builtinReport.Failures)
	}
}

// TestManagedAndEngineBinUnaffectedByInvalidExternalConfig verifies that a
// corrupt external-engines.toml never breaks unrelated managed CLI commands or
// legacy `--engine-bin` workflows.
func TestManagedAndEngineBinUnaffectedByInvalidExternalConfig(t *testing.T) {
	app := newTestApp(t)
	cfgPath := app.BasePaths().ExternalEnginesFile()
	if err := os.MkdirAll(filepath.Dir(cfgPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cfgPath, []byte("schema = 1\n[engines.broken]\nexecutable = \"not-abs\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := app.loadConfig(); err != nil {
		t.Fatalf("loadConfig must not fail on invalid external-engines.toml: %v", err)
	}
	if app.ExternalEnginesErr == nil {
		t.Fatalf("expected ExternalEnginesErr to be recorded")
	}

	// Unrelated managed commands continue working cleanly.
	for _, cmd := range [][]string{{"list"}, {"ps"}, {"engine", "list"}} {
		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		if code := dispatchCLI(app, cmd...); code != 0 {
			t.Fatalf("llmmgr %s = %d with invalid external-engines.toml; stderr: %s",
				strings.Join(cmd, " "), code, app.Stderr.(*safeBuffer).String())
		}
	}

	// Legacy --engine-bin bench workflow remains unaffected.
	set := importBenchModel(t, app)
	dir := t.TempDir()
	engineBin := writeFakeEngineBin(t, dir)
	benchBin := writeFakeLlamaBench(t, dir)
	app.Stdout = &safeBuffer{}
	app.Stderr = &safeBuffer{}
	if code := dispatchCLI(app, "bench", set.SetDigest,
		"--engine-bin", engineBin,
		"--llama-bench", benchBin,
		"--prompt-tokens", "64", "--gen-tokens", "32", "--runs", "1"); code != 0 {
		t.Fatalf("bench --engine-bin = %d with invalid external-engines.toml; stderr: %s",
			code, app.Stderr.(*safeBuffer).String())
	}
}

// TestServeSingleSnapshotReloadAndPruneDigestAdapters verifies M4:
//  1. buildServeCatalogWithExternal uses the exact pre-validated snapshot
//     passed to it and never re-reads external-engines.toml from disk (even if
//     disk is corrupted between validation and catalog build).
//  2. SIGHUP watchCatalogReload reloads external-engines.toml ONCE, registers
//     new digest adapters, updates the supervisor registry, swaps the router
//     catalog, commits the new snapshot, and prunes stale historical digest
//     adapters while keeping active/running digest adapters safe.
func TestServeSingleSnapshotReloadAndPruneDigestAdapters(t *testing.T) {
	t.Run("background verification pins its original external configuration", func(t *testing.T) {
		app := newTestApp(t)
		snapshot := func(timeout string) config.ExternalEnginesConfig {
			def := helperExternalEngineConfig(t, "", "upstream", nil)
			def.Health.StartupTimeout = timeout
			return config.ExternalEnginesConfig{
				Schema:  config.ExternalEnginesSchemaVersion,
				Engines: map[string]config.ExternalEngineConfig{"cold-ext": def},
			}
		}
		first := snapshot("11s")
		saveExternalConfig(t, app, first)
		if dispatchCLI(app, "import", largeLinkedFixture(t), "--alias", "linked") != 0 ||
			dispatchCLI(app, "catalog", "add", "late", "linked", "--engine-policy", "external:cold-ext") != 0 {
			t.Fatal(app.Stderr.(*safeBuffer).String())
		}
		if err := os.Remove(filepath.Join(app.Paths.CacheHome(), "symlink-verify.json")); err != nil {
			t.Fatal(err)
		}
		plan, err := app.prepareServeCatalog(t.Context(), &first)
		if err != nil || plan.Resolve == nil {
			t.Fatalf("expected a pending external model: %v", err)
		}
		// Simulate a newer registry already installed while the original
		// catalog is still active. The worker must use its pinned snapshot.
		next := snapshot("29s")
		saveExternalConfig(t, app, next)
		sup, err := app.SupervisorWithOptions(0, internalapp.AdapterRegistryWithExternal(next))
		if err != nil {
			t.Fatal(err)
		}
		cat, err := router.NewCatalog(plan.Entries...)
		if err != nil {
			t.Fatal(err)
		}
		rt, err := router.NewRouter(router.Config{Host: "127.0.0.1"}, cat, sup)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = rt.Close(context.Background()) }()
		app.verifyPending(rt, sup, plan)
		deadline := time.Now().Add(5 * time.Second)
		for rt.MetricsSnapshot().CatalogModelsVerifying > 0 && time.Now().Before(deadline) {
			time.Sleep(10 * time.Millisecond)
		}
		e, ok := cat.Get("late")
		if !ok || !e.Provisioned || sup.EffectiveStartupTimeout(e.Workload) != 11*time.Second {
			t.Fatalf("published entry lost its original adapter: %v", e.ProvisionError)
		}
		if err := rt.ReloadCatalog(); err != nil {
			t.Fatal(err)
		}
		sup.PruneDigestAdapters(nil)
		if got := sup.EffectiveStartupTimeout(e.Workload); got != 29*time.Second {
			t.Fatalf("idle adapter still pinned after removal: %v", got)
		}
	})

	t.Run("single snapshot isolates catalog build from concurrent disk corruption", func(t *testing.T) {
		app := newTestApp(t)
		set := importBenchModel(t, app)
		bin := writeFakeEngineBin(t, t.TempDir())

		saveExternalConfig(t, app, config.ExternalEnginesConfig{
			Schema: config.ExternalEnginesSchemaVersion,
			Engines: map[string]config.ExternalEngineConfig{
				"snap-ext": {
					Executable: bin,
					Formats:    []string{"gguf"},
					Backend:    "cpu",
					Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
					Health:     config.ExternalHealthConfig{StartupTimeout: "19s"},
					Capabilities: config.ExternalCapabilitiesConfig{
						ChatCompletions: true,
					},
				},
			},
		})
		if code := dispatchCLI(app, "catalog", "add", "--engine-policy", "external:snap-ext", "snap-model", set.SetDigest); code != 0 {
			t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}

		// Load once into snap, then corrupt the file on disk BEFORE building catalog.
		snap, err := config.LoadExternalEngines(app.BasePaths().ExternalEnginesFile())
		if err != nil {
			t.Fatalf("LoadExternalEngines: %v", err)
		}
		if err := os.WriteFile(app.BasePaths().ExternalEnginesFile(), []byte("corrupt [[[ toml"), 0o600); err != nil {
			t.Fatal(err)
		}

		entries, provisioned, err := app.buildServeCatalogWithExternal(context.Background(), &snap)
		if err != nil {
			t.Fatalf("buildServeCatalogWithExternal: %v", err)
		}
		if len(entries) != 1 || provisioned != 1 || !entries[0].Provisioned {
			t.Fatalf("expected 1 provisioned entry from pinned snapshot despite corrupt disk, got len=%d provisioned=%d entry=%+v",
				len(entries), provisioned, entries)
		}
	})

	t.Run("SIGHUP reload swaps catalog and prunes stale digest adapters", func(t *testing.T) {
		app := newTestApp(t)
		set := importBenchModel(t, app)

		cfgV1 := config.ExternalEnginesConfig{
			Schema: config.ExternalEnginesSchemaVersion,
			Engines: map[string]config.ExternalEngineConfig{
				"reload-ext": func() config.ExternalEngineConfig {
					c := helperExternalEngineConfig(t, "", "upstream-v1", nil)
					c.Health.StartupTimeout = "11s"
					return c
				}(),
			},
		}
		saveExternalConfig(t, app, cfgV1)
		if err := app.ReloadExternalEngines(); err != nil {
			t.Fatalf("initial ReloadExternalEngines: %v", err)
		}
		if code := dispatchCLI(app, "catalog", "add", "--engine-policy", "external:reload-ext", "reload-model", set.SetDigest); code != 0 {
			t.Fatalf("catalog add = %d; stderr: %s", code, app.Stderr.(*safeBuffer).String())
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		snap1 := app.ExternalEnginesSnapshot()
		entries1, provisioned1, err := app.buildServeCatalogWithExternal(ctx, &snap1)
		if err != nil || provisioned1 != 1 {
			t.Fatalf("buildServeCatalog v1 = (%d provisioned, %v), want 1, nil", provisioned1, err)
		}
		w1 := entries1[0].Workload
		d1 := w1.Engine.Digest
		if d1 == "" {
			t.Fatal("expected non-empty v1 engine digest")
		}

		cat, err := router.NewCatalog(entries1...)
		if err != nil {
			t.Fatalf("NewCatalog: %v", err)
		}
		sup, err := app.SupervisorWithOptions(0, internalapp.AdapterRegistryWithExternal(snap1))
		if err != nil {
			t.Fatalf("SupervisorWithOptions: %v", err)
		}
		registerCatalogExternalAdapters(sup, entries1)
		if got := sup.EffectiveStartupTimeout(w1); got != 11*time.Second {
			t.Fatalf("v1 EffectiveStartupTimeout = %s, want 11s", got)
		}

		rt, err := router.NewRouter(router.Config{Host: "127.0.0.1"}, cat, sup)
		if err != nil {
			t.Fatalf("NewRouter: %v", err)
		}
		defer func() { _ = rt.Close(context.Background()) }()

		// Also pin an unrelated historical digest adapter (v0 with 7s timeout) to
		// verify stale idle digests are pruned on reload.
		v0Def := cfgV1.Engines["reload-ext"]
		v0Def.Health.StartupTimeout = "7s"
		v0Adapter, err := external.NewAdapter("reload-ext", v0Def, nil)
		if err != nil {
			t.Fatalf("NewAdapter v0: %v", err)
		}
		w0 := w1
		w0.Engine.Digest = strings.Repeat("a", 64)
		sup.RegisterDigestAdapter(w0.Engine.Digest, v0Adapter)
		if got := sup.EffectiveStartupTimeout(w0); got != 7*time.Second {
			t.Fatalf("v0 EffectiveStartupTimeout before reload = %s, want 7s", got)
		}

		// Start v1 under sup so v1's digest is actively in use during reload!
		handle1, err := sup.Start(ctx, w1)
		if err != nil {
			t.Fatalf("sup.Start v1: %v", err)
		}
		defer func() {
			stopCtx, stopCancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer stopCancel()
			_ = handle1.Stop(stopCtx)
		}()

		// Update external-engines.toml to v2 (29s timeout -> new digest d2) and trigger SIGHUP.
		cfgV2 := config.ExternalEnginesConfig{
			Schema: config.ExternalEnginesSchemaVersion,
			Engines: map[string]config.ExternalEngineConfig{
				"reload-ext": func() config.ExternalEngineConfig {
					c := helperExternalEngineConfig(t, "", "upstream-v2", nil)
					c.Health.StartupTimeout = "29s"
					return c
				}(),
			},
		}
		saveExternalConfig(t, app, cfgV2)

		app.Stdout = &safeBuffer{}
		app.Stderr = &safeBuffer{}
		sighupCh := make(chan os.Signal, 1)
		go watchCatalogReload(app, ctx, rt, sup, sighupCh)

		sighupCh <- syscall.SIGHUP
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if strings.Contains(app.Stdout.(*safeBuffer).String(), "reloaded catalog: 1 model(s) (1 provisioned)") {
				break
			}
			time.Sleep(15 * time.Millisecond)
		}
		if !strings.Contains(app.Stdout.(*safeBuffer).String(), "reloaded catalog: 1 model(s) (1 provisioned)") {
			t.Fatalf("expected successful catalog reload; stdout=%s stderr=%s",
				app.Stdout.(*safeBuffer).String(), app.Stderr.(*safeBuffer).String())
		}

		// Snapshot committed to v2.
		if got := app.ExternalEnginesSnapshot().Engines["reload-ext"].Health.StartupTimeout; got != "29s" {
			t.Fatalf("committed snapshot startup_timeout = %q, want 29s", got)
		}
		// Active v1 digest MUST remain pinned while handle1 is live (returns 11s).
		if got := sup.EffectiveStartupTimeout(w1); got != 11*time.Second {
			t.Fatalf("active v1 EffectiveStartupTimeout during reload = %s, want 11s (active digest must stay pinned)", got)
		}
		// Idle historical v0 digest MUST have been pruned (falls back to updated v2 registry -> 29s).
		if got := sup.EffectiveStartupTimeout(w0); got != 29*time.Second {
			t.Fatalf("idle v0 EffectiveStartupTimeout after reload = %s, want 29s (stale digest should be pruned)", got)
		}

		// Stop handle1 and trigger another SIGHUP: now v1 is no longer active and MUST be pruned too!
		stopCtx, stopCancel := context.WithTimeout(context.Background(), 5*time.Second)
		if err := handle1.Stop(stopCtx); err != nil {
			stopCancel()
			t.Fatalf("stop handle1: %v", err)
		}
		stopCancel()
		<-handle1.Wait()

		app.Stdout = &safeBuffer{}
		sighupCh <- syscall.SIGHUP
		deadline = time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			if strings.Contains(app.Stdout.(*safeBuffer).String(), "reloaded catalog: 1 model(s) (1 provisioned)") {
				break
			}
			time.Sleep(15 * time.Millisecond)
		}
		if got := sup.EffectiveStartupTimeout(w1); got != 29*time.Second {
			t.Fatalf("stopped v1 EffectiveStartupTimeout after second reload = %s, want 29s (pruned once idle)", got)
		}
	})
}

// TestStartupTimeoutExplicitPrecedence verifies M9:
//   - When --startup-timeout is NOT explicitly passed on the CLI, external-engines.toml's
//     health.startup_timeout wins over the global default.
//   - When --startup-timeout IS explicitly passed on the CLI, supervisor.WithExplicitStartupTimeout
//     is wired so the explicit CLI flag wins over external-engines.toml's health.startup_timeout.
func TestStartupTimeoutExplicitPrecedence(t *testing.T) {
	app := newTestApp(t)
	set := importBenchModel(t, app)
	bin := writeFakeEngineBin(t, t.TempDir())

	saveExternalConfig(t, app, config.ExternalEnginesConfig{
		Schema: config.ExternalEnginesSchemaVersion,
		Engines: map[string]config.ExternalEngineConfig{
			"timeout-ext": {
				Executable: bin,
				Formats:    []string{"gguf"},
				Backend:    "cpu",
				Args:       []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
				Health:     config.ExternalHealthConfig{StartupTimeout: "42s"},
				Capabilities: config.ExternalCapabilitiesConfig{
					ChatCompletions: true,
				},
			},
		},
	})
	if err := app.ReloadExternalEngines(); err != nil {
		t.Fatalf("ReloadExternalEngines: %v", err)
	}

	w, resolvedAdapter, err := app.ResolveWorkloadWithAdapter(context.Background(), workloadRequest{
		Set:           set,
		EngineFamily:  "external:timeout-ext",
		PublicModelID: "timeout-model",
	})
	if err != nil {
		t.Fatalf("ResolveWorkloadWithAdapter: %v", err)
	}

	// 1. Flag omitted: flagExplicitlySet is false -> external health.startup_timeout (42s) wins.
	fsDefault := flag.NewFlagSet("test", flag.ContinueOnError)
	defaultTimeout := fsDefault.Duration("startup-timeout", 0, "")
	if _, err := parseInterspersed(fsDefault, []string{"model-arg"}); err != nil {
		t.Fatalf("parseInterspersed default: %v", err)
	}
	if flagExplicitlySet(fsDefault, "startup-timeout") {
		t.Fatal("flagExplicitlySet reported true when --startup-timeout was omitted")
	}
	supDefault, err := app.SupervisorWithTimeout(*defaultTimeout)
	if err != nil {
		t.Fatalf("SupervisorWithTimeout default: %v", err)
	}
	supDefault.RegisterDigestAdapter(w.Engine.Digest, resolvedAdapter)
	if got := supDefault.EffectiveStartupTimeout(w); got != 42*time.Second {
		t.Fatalf("omitted --startup-timeout: EffectiveStartupTimeout = %s, want 42s (from external-engines.toml)", got)
	}

	// 2. Flag explicitly set: flagExplicitlySet is true -> explicit CLI timeout (17s) wins over 42s.
	fsExplicit := flag.NewFlagSet("test", flag.ContinueOnError)
	explicitTimeout := fsExplicit.Duration("startup-timeout", 0, "")
	if _, err := parseInterspersed(fsExplicit, []string{"--startup-timeout", "17s", "model-arg"}); err != nil {
		t.Fatalf("parseInterspersed explicit: %v", err)
	}
	if !flagExplicitlySet(fsExplicit, "startup-timeout") {
		t.Fatal("flagExplicitlySet reported false when --startup-timeout was explicitly set")
	}
	supExplicit, err := app.SupervisorWithTimeout(*explicitTimeout, supervisor.WithExplicitStartupTimeout(*explicitTimeout))
	if err != nil {
		t.Fatalf("SupervisorWithTimeout explicit: %v", err)
	}
	supExplicit.RegisterDigestAdapter(w.Engine.Digest, resolvedAdapter)
	if got := supExplicit.EffectiveStartupTimeout(w); got != 17*time.Second {
		t.Fatalf("explicit --startup-timeout=17s: EffectiveStartupTimeout = %s, want 17s", got)
	}
}
