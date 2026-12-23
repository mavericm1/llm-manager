// Package pack supervises Python HTTP servers with native GPU workers.
package pack

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

type adapter string

func Register(r *adapters.Registry) error {
	for _, a := range []adapter{"basalt", "strata"} {
		if err := r.Register(a); err != nil {
			return err
		}
	}
	return nil
}

func (a adapter) Name() string { return string(a) }

func (adapter) Version() int { return 1 }

func (adapter) TranslateModelID(id string, _ adapters.Workload) string { return id }

func (a adapter) Capabilities(adapters.EngineRef) adapters.Capabilities {
	backends := []string{"cuda"}
	if a == "strata" {
		backends = append(backends, "metal", "hip", "sycl")
	}
	return adapters.Capabilities{Formats: []string{a.Name()}, Backends: backends, Endpoints: []adapters.Endpoint{adapters.EndpointHealth, adapters.EndpointModels, adapters.EndpointChatCompletions}, SupportsStreaming: true}
}

func (a adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	var spec adapters.CmdSpec
	caps := a.Capabilities(w.Engine)
	if err := caps.ValidateWorkload(w); err != nil {
		return spec, err
	}
	if host != "127.0.0.1" || port < 1 || port > 65535 || w.Engine.Linkage != adapters.LinkageManagedPython || w.Engine.Adapter != a.Name() || !slices.Contains(caps.Backends, w.Engine.Backend) {
		return spec, fmt.Errorf("%s requires a supported managed GPU bundle and a loopback port", a)
	}
	o := w.Options
	if o.Threads != 0 || o.BatchSize != 0 || o.ParallelSlots > 1 || o.FlashAttention != nil || o.KVCacheTypeK != "" || o.KVCacheTypeV != "" || len(o.ExtraArgs) > 0 || o.GPULayers != nil {
		return spec, fmt.Errorf("%s accepts only context size and one parallel slot", a)
	}
	model, err := w.PrimaryWeightsPath()
	if err != nil {
		return spec, err
	}
	id := w.PublicModelID
	if id == "" {
		id = w.ModelSet.Repo
	}
	if id == "" || strings.ContainsAny(id, "\r\n\x00") {
		return spec, fmt.Errorf("invalid model ID")
	}
	exe := w.Engine.ExecutablePath
	root := filepath.Dir(exe)
	spec.Env = []string{"PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1", "HF_HUB_OFFLINE=1"}
	keys := []string{"HOME", "TMPDIR"}
	switch w.Engine.Backend {
	case "cuda":
		keys = append(keys, "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
	case "hip":
		keys = append(keys, "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
	case "sycl":
		keys = append(keys, "ONEAPI_DEVICE_SELECTOR", "ZE_AFFINITY_MASK", "LD_LIBRARY_PATH")
	}
	for _, key := range keys {
		if value := os.Getenv(key); value != "" {
			spec.Env = append(spec.Env, key+"="+value)
		}
	}
	bind := []string{"--host", host, "--port", strconv.Itoa(port)}
	if a == "basalt" {
		spec.Executable = exe
		spec.WorkDir = filepath.Dir(root)
		spec.Args = append([]string{"serve", "--model", model, "--alias", id}, bind...)
		if o.ContextSize > 0 {
			spec.Args = append(spec.Args, "--max-context", strconv.Itoa(o.ContextSize))
		}
		return spec, nil
	}
	dir := filepath.Dir(model)
	args := []string{"--pack", dir, "--ple-gguf", filepath.Join(dir, "ple.gguf")}
	if o.ContextSize > 0 {
		args = append(args, "--max-context", strconv.Itoa(o.ContextSize))
	}
	// Always construct the config from resolved paths, never from model data.
	cfg := map[string]any{
		"exe": exe, "args": args, "cwd": root, "tokenizer": filepath.Join(dir, "tokenizer"), "model_name": id,
		"lib_dirs": []string{root}, "backend": w.Engine.Backend, "port": port,
	}
	if w.Engine.Backend == "cuda" {
		cfg["cuda"] = 12
		if w.Engine.Variant == "prebuilt-cuda13" {
			cfg["cuda"] = 13
		}
	}
	spec.ConfigJSON, err = json.Marshal(cfg)
	if err != nil {
		return adapters.CmdSpec{}, err
	}
	if w.Engine.Backend == "metal" {
		root = filepath.Join(root, "control")
	}
	spec.Executable = filepath.Join(root, "python/bin/python3.12")
	spec.WorkDir = root
	spec.Args = append([]string{"-EsB", "-m", "serve.server", "--engine", "strata", "--offline", "--no-api-key"}, bind...)
	return spec, nil
}

var client = http.Client{Timeout: 5 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}

func (a adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimSuffix(endpoint, "/")+"/health", nil)
	if err != nil {
		return adapters.HealthResult{State: adapters.HealthFailed, Err: err}
	}
	resp, err := client.Do(req)
	if err != nil {
		state := adapters.HealthLoading
		if ctx.Err() != nil {
			state = adapters.HealthFailed
		}
		return adapters.HealthResult{State: state, Err: err}
	}
	defer func() { _ = resp.Body.Close() }()
	result := adapters.HealthResult{State: adapters.HealthLoading, StatusCode: resp.StatusCode}
	if resp.StatusCode == 503 {
		return result
	}
	var status struct {
		Loaded  bool
		Service string
	}
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&status) != nil || status.Service != a.Name() {
		result.State = adapters.HealthFailed
		result.Message = "unexpected " + a.Name() + " health response"
	} else if status.Loaded {
		result.State = adapters.HealthReady
	}
	return result
}

func (adapter) ParseError(tail string) adapters.ClassifiedError {
	if len(tail) > 64<<10 {
		tail = tail[len(tail)-(64<<10):]
	}
	e := adapters.ClassifiedError{Class: adapters.ErrClassUnknown, StderrTail: tail}
	s := strings.ToLower(tail)
	switch {
	case strings.Contains(s, "address already in use") || strings.Contains(s, "port") && strings.Contains(s, "is in use"):
		e.Class = adapters.ErrClassAddressInUse
		e.Retryable = true
	case strings.Contains(s, "out of memory"):
		e.Class = adapters.ErrClassInsufficientMemory
	case strings.Contains(s, "cublas") || strings.Contains(s, "no cuda") || strings.Contains(s, "blackwell"):
		e.Class = adapters.ErrClassUnsupportedDevice
	case strings.Contains(s, "invalid pack"), strings.Contains(s, "tokenizer is missing"),
		strings.Contains(s, "unsupported model architecture"), strings.Contains(s, "unknown model architecture"),
		strings.Contains(s, "unsupported model format"), strings.Contains(s, "unsupported pack version"):
		e.Class = adapters.ErrClassIncompatibleWeights
	}
	e.Summary = string(e.Class)
	switch e.Class {
	case adapters.ErrClassIncompatibleWeights:
		e.Summary = "the model pack is incomplete or incompatible with this worker"
	case adapters.ErrClassUnknown:
		e.Summary = "engine startup failed. Check llmmgr logs for the worker error"
	}
	return e
}
