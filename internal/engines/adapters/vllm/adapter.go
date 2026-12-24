// Package vllm serves local Hugging Face snapshots with a private Python runtime.
package vllm

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/native"
)

const AdapterName = "vllm"

var healthHTTPClient = &http.Client{
	Timeout:       5 * time.Second,
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

type Adapter struct{}

func (Adapter) Name() string { return AdapterName }
func (Adapter) Version() int { return 1 }
func (Adapter) Capabilities(e adapters.EngineRef) adapters.Capabilities {
	return adapters.Capabilities{
		Formats:           []string{"safetensors"},
		Architectures:     e.SupportedArchitectures,
		Backends:          []string{"cuda", "metal", "rocm", "sycl", "cpu"},
		Endpoints:         []adapters.Endpoint{adapters.EndpointHealth, adapters.EndpointModels, adapters.EndpointChatCompletions, adapters.EndpointCompletions},
		SupportsStreaming: true,
		SupportsGPULayers: e.Backend != "cpu",
	}
}

func (Adapter) TranslateModelID(_ string, w adapters.Workload) string {
	if w.PublicModelID != "" {
		return w.PublicModelID
	}
	return w.ID
}

func (a Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	var empty adapters.CmdSpec
	if err := a.Capabilities(w.Engine).ValidateWorkload(w); err != nil {
		return empty, err
	}
	if !net.ParseIP(host).IsLoopback() || port < 1 || port > 65535 {
		return empty, fmt.Errorf("vllm requires a loopback IP and valid port")
	}
	if w.Engine.Linkage != "managed-python" {
		return empty, fmt.Errorf("vllm requires a managed Python runtime")
	}
	id := a.TranslateModelID("", w)
	if strings.HasPrefix(id, "-") || strings.IndexFunc(id, unicode.IsControl) >= 0 {
		return empty, fmt.Errorf("invalid vllm model ID")
	}
	var dir string
	hasWeights := false
	tokenizer := false
	for _, m := range w.Members {
		if m.Role == adapters.RoleConfig && m.RelativePath == "config.json" {
			dir = filepath.Dir(m.AbsPath)
		}
		if m.Role == adapters.RoleTokenizer {
			tokenizer = true
		}
		if (m.Role == adapters.RoleWeights || m.Role == adapters.RoleWeightsShard) && m.AbsPath != "" {
			hasWeights = true
		}
	}
	if !hasWeights {
		return empty, fmt.Errorf("vllm requires local safetensors weights")
	}
	if dir == "" || !tokenizer {
		return empty, fmt.Errorf("vllm requires a local safetensors snapshot with config.json and tokenizer")
	}
	o := w.Options
	backend := w.Engine.Backend
	if backend == "cpu" && o.GPULayers != nil && *o.GPULayers != 0 {
		return empty, fmt.Errorf("vllm CPU cannot offload GPU layers")
	}
	if backend != "cpu" && o.GPULayers != nil && *o.GPULayers != -1 {
		return empty, fmt.Errorf("vllm requires full GPU residency")
	}
	gpu := "0"
	if len(o.ExtraArgs) > 0 {
		// Only the placement selector is accepted. Never forward arbitrary Python
		// server flags that could change the listener, model or code loading.
		if backend == "cpu" || backend == "metal" || len(o.ExtraArgs) != 2 || o.ExtraArgs[0] != "--device" {
			return empty, fmt.Errorf("vllm only supports --device N as an extra argument")
		}
		n, err := strconv.Atoi(o.ExtraArgs[1])
		if err != nil || n < 0 {
			return empty, fmt.Errorf("invalid vllm GPU index")
		}
		gpu = strconv.Itoa(n)
	}
	// Eager execution avoids long compilation delays on cold router loads.
	args := []string{
		"-IB", "-m", "vllm.entrypoints.cli.main", "serve", dir,
		"--host", host, "--port", strconv.Itoa(port),
		"--served-model-name", id, "--load-format", "safetensors",
	}
	if backend == "cuda" || backend == "rocm" || backend == "sycl" {
		args = append(args, "--gpu-memory-utilization", "0.85", "--enforce-eager")
	}
	if o.ContextSize > 0 {
		args = append(args, "--max-model-len", strconv.Itoa(o.ContextSize))
	}
	if o.ParallelSlots > 0 {
		args = append(args, "--max-num-seqs", strconv.Itoa(o.ParallelSlots))
	}
	if o.BatchSize > 0 {
		args = append(args, "--max-num-batched-tokens", strconv.Itoa(o.BatchSize))
	}
	env := adapters.SanitizedEnv("HF_HUB_OFFLINE=1", "VLLM_NO_USAGE_STATS=1", "DO_NOT_TRACK=1", "PATH=/usr/bin:/bin:/run/current-system/sw/bin")
	switch backend {
	case "cuda":
		env = append(env, "CUDA_VISIBLE_DEVICES="+gpu)
		// NixOS exposes the driver here and has no /sbin/ldconfig for Triton.
		if _, err := os.Stat("/run/opengl-driver/lib/libcuda.so.1"); err == nil {
			env = append(env, "TRITON_LIBCUDA_PATH=/run/opengl-driver/lib")
		}
	case "rocm":
		env = append(env, "HIP_VISIBLE_DEVICES="+gpu)
	case "sycl":
		env = append(env, "ZE_AFFINITY_MASK="+gpu)
	case "metal":
		env = append(env, "VLLM_WORKER_MULTIPROC_METHOD=spawn")
	case "cpu":
		env = append(env, "VLLM_CPU_KVCACHE_SPACE=4")
	default:
		return empty, fmt.Errorf("unsupported vllm backend %q", backend)
	}
	if o.Threads > 0 {
		env = append(env, "OMP_NUM_THREADS="+strconv.Itoa(o.Threads))
	}
	return adapters.CmdSpec{Executable: w.Engine.ExecutablePath, Args: args, Env: env, WorkDir: filepath.Dir(w.Engine.ExecutablePath)}, nil
}

func (Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(endpoint, "/")+"/health_generate", nil)
	if err != nil {
		return adapters.HealthResult{State: adapters.HealthFailed, Err: err, Message: err.Error()}
	}
	resp, err := healthHTTPClient.Do(req)
	if err != nil {
		state := adapters.HealthLoading
		if ctx.Err() != nil {
			state = adapters.HealthFailed
		}
		return adapters.HealthResult{State: state, Err: err, Message: err.Error()}
	}
	defer func() {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
	}()
	result := adapters.HealthResult{State: adapters.HealthFailed, StatusCode: resp.StatusCode, Message: resp.Status}
	switch resp.StatusCode {
	case http.StatusOK:
		result.State = adapters.HealthReady
	case http.StatusServiceUnavailable:
		result.State = adapters.HealthLoading
	}
	return result
}

func (Adapter) ParseError(tail string) adapters.ClassifiedError {
	if len(tail) > 65536 {
		tail = tail[len(tail)-65536:]
	}
	msg := strings.ToLower(tail)
	class := adapters.ErrClassUnknown
	switch {
	case strings.Contains(msg, "address already in use"):
		class = adapters.ErrClassAddressInUse
	case strings.Contains(msg, "out of memory"), strings.Contains(msg, "free memory on device"), strings.Contains(msg, "no available memory"):
		class = adapters.ErrClassInsufficientMemory
	case strings.Contains(msg, "no cuda"), strings.Contains(msg, "compute capability"), strings.Contains(msg, "cuda driver"):
		class = adapters.ErrClassUnsupportedDevice
	case strings.Contains(msg, "unrecognized arguments"):
		class = adapters.ErrClassInvalidArgs
	case strings.Contains(msg, "model architectures"), strings.Contains(msg, "unsupported architecture"):
		class = adapters.ErrClassIncompatibleWeights
	}
	return adapters.ClassifiedError{Class: class, Summary: "vllm: " + string(class), Retryable: class == adapters.ErrClassAddressInUse, StderrTail: tail}
}

// NativeAPIs lists the POST routes verified for these exact recipe pins.
func (Adapter) NativeAPIs(e adapters.EngineRef) native.Set {
	if e.Name == "vllm" && e.Linkage == "managed-python" {
		switch e.Version {
		case "v0.34.0-r1", "v0.35.0-r1", "v0.35.0-r2":
			return native.All
		}
	}
	return 0
}
