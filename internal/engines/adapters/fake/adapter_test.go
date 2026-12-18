package fake

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/store"
)

// fakeWorkload returns a valid workload for adapter tests.
func fakeWorkload() adapters.Workload {
	return adapters.Workload{
		ID: "fake-workload",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   "/models/test",
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "model.gguf",
			AbsPath:      "/models/test/model.gguf",
			Size:         1024,
			SHA256:       strings.Repeat("a", 64),
		}},
		Engine: adapters.EngineRef{
			Digest:           strings.Repeat("b", 64),
			ExecutableSHA256: strings.Repeat("c", 64),
			ExecutablePath:   "/engines/fake/fake-engine",
			Name:             "fake-engine",
			Variant:          "test",
			Version:          "0.0.1",
			Adapter:          "fake",
			AdapterVersion:   1,
			Backend:          "cpu",
			Linkage:          adapters.LinkageFullyStatic,
			Origin:           adapters.OriginRegistry,
		},
		PublicModelID: "fake:model",
	}
}

func TestFakeAdapterImplementsContract(t *testing.T) {
	var a adapters.Adapter = NewAdapter(AdapterConfig{})
	if a.Name() != "fake" {
		t.Errorf("Name = %q, want fake", a.Name())
	}
	if a.Version() != 1 {
		t.Errorf("Version = %d, want 1", a.Version())
	}
}

func TestFakeAdapterCapabilitiesDefaults(t *testing.T) {
	a := NewAdapter(AdapterConfig{})
	caps := a.Capabilities(adapters.EngineRef{})
	if len(caps.Formats) != 1 || caps.Formats[0] != "gguf" {
		t.Errorf("Formats = %v, want [gguf]", caps.Formats)
	}
	for _, e := range adapters.AllEndpoints {
		if !caps.SupportsEndpoint(e) {
			t.Errorf("endpoint %q not supported by default capabilities", e)
		}
	}
	// Architectures default to nil (unknown), never empty (tested-none).
	if caps.Architectures != nil {
		t.Errorf("Architectures = %v, want nil (unknown)", caps.Architectures)
	}
}

func TestFakeAdapterCapabilitiesConfigurable(t *testing.T) {
	caps := DefaultCapabilities()
	caps.SupportsEmbeddings = false
	caps.Architectures = []string{"llama"}
	a := NewAdapter(AdapterConfig{Capabilities: caps})
	got := a.Capabilities(adapters.EngineRef{})
	if got.SupportsEmbeddings {
		t.Error("SupportsEmbeddings should be false as configured")
	}
	if len(got.Architectures) != 1 || got.Architectures[0] != "llama" {
		t.Errorf("Architectures = %v, want [llama]", got.Architectures)
	}
}

func TestFakeAdapterBuildCmd(t *testing.T) {
	a := NewAdapter(AdapterConfig{})
	w := fakeWorkload()
	gpuLayers := -1
	flash := true
	w.Options = adapters.RuntimeOptions{
		ContextSize:    8192,
		Threads:        4,
		GPULayers:      &gpuLayers,
		ParallelSlots:  2,
		BatchSize:      512,
		FlashAttention: &flash,
		KVCacheTypeK:   "q8_0",
		Embeddings:     true,
		ExtraArgs:      []string{"--no-mmproj-offload"},
	}

	cmd, err := a.BuildCmd(w, "127.0.0.1", 34567)
	if err != nil {
		t.Fatalf("BuildCmd: %v", err)
	}
	if cmd.Executable != "/engines/fake/fake-engine" {
		t.Errorf("Executable = %q", cmd.Executable)
	}
	if cmd.WorkDir != "/models/test" {
		t.Errorf("WorkDir = %q, want the model directory", cmd.WorkDir)
	}

	joined := strings.Join(cmd.Args, " ")
	for _, want := range []string{
		"--host 127.0.0.1",
		"--port 34567",
		"--model /models/test/model.gguf",
		"--ctx 8192",
		"--threads 4",
		"--n-gpu-layers -1",
		"--parallel 2",
		"--batch-size 512",
		"--flash-attn",
		"--cache-type-k q8_0",
		"--embeddings",
		"--no-mmproj-offload",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("argv %q missing %q", joined, want)
		}
	}
	// Unset options must not appear.
	if strings.Contains(joined, "--cache-type-v") {
		t.Errorf("argv contains unset --cache-type-v: %q", joined)
	}

	// Env is explicit and sanitized: no inherited environment leakage.
	envJoined := strings.Join(cmd.Env, "|")
	if !strings.Contains(envJoined, "LLMMGR_FAKE=1") {
		t.Errorf("Env missing LLMMGR_FAKE: %q", envJoined)
	}
	for _, e := range cmd.Env {
		if strings.HasPrefix(e, "LD_") || strings.HasPrefix(e, "HF_TOKEN") {
			t.Errorf("Env leaks a sensitive variable: %q", e)
		}
	}
}

func TestFakeAdapterBuildCmdInvalid(t *testing.T) {
	a := NewAdapter(AdapterConfig{})
	w := fakeWorkload()

	if _, err := a.BuildCmd(w, "", 8080); err == nil {
		t.Error("empty host accepted")
	}
	if _, err := a.BuildCmd(w, "127.0.0.1", 0); err == nil {
		t.Error("port 0 accepted")
	}
	if _, err := a.BuildCmd(w, "127.0.0.1", 70000); err == nil {
		t.Error("port 70000 accepted")
	}
	bad := fakeWorkload()
	bad.ID = ""
	if _, err := a.BuildCmd(bad, "127.0.0.1", 8080); err == nil {
		t.Error("invalid workload accepted")
	}
}

func TestFakeAdapterHealthCheckLoadingThenReady(t *testing.T) {
	s := NewServer(ServerConfig{LoadingTicks: 1})
	defer s.Close()
	a := NewAdapter(AdapterConfig{})

	res := a.HealthCheck(context.Background(), s.URL())
	if res.State != adapters.HealthLoading {
		t.Errorf("first probe state = %q, want loading (message %q)", res.State, res.Message)
	}
	if res.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("first probe status = %d, want 503", res.StatusCode)
	}

	res = a.HealthCheck(context.Background(), s.URL())
	if res.State != adapters.HealthReady {
		t.Errorf("second probe state = %q, want ready (message %q)", res.State, res.Message)
	}
	if res.StatusCode != http.StatusOK {
		t.Errorf("second probe status = %d, want 200", res.StatusCode)
	}
}

func TestFakeAdapterHealthCheckFailed(t *testing.T) {
	s := NewServer(ServerConfig{HealthFail: true})
	defer s.Close()
	a := NewAdapter(AdapterConfig{})

	res := a.HealthCheck(context.Background(), s.URL())
	if res.State != adapters.HealthFailed {
		t.Errorf("state = %q, want failed", res.State)
	}
	if res.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("status = %d, want 503", res.StatusCode)
	}
}

func TestFakeAdapterHealthCheckCanceledContext(t *testing.T) {
	s := NewServer(ServerConfig{})
	defer s.Close()
	a := NewAdapter(AdapterConfig{})

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res := a.HealthCheck(ctx, s.URL())
	if res.State != adapters.HealthFailed {
		t.Errorf("state = %q, want failed", res.State)
	}
	if res.Err == nil {
		t.Error("canceled context probe returned no error")
	}
}

func TestFakeAdapterHealthCheckUnreachable(t *testing.T) {
	a := NewAdapter(AdapterConfig{})
	res := a.HealthCheck(context.Background(), "http://127.0.0.1:1")
	if res.State != adapters.HealthFailed {
		t.Errorf("state = %q, want failed", res.State)
	}
	if res.Err == nil {
		t.Error("unreachable endpoint returned no error")
	}
}

func TestFakeAdapterParseError(t *testing.T) {
	a := NewAdapter(AdapterConfig{})
	tests := []struct {
		stderr    string
		wantClass adapters.ErrorClass
		wantRetry bool
	}{
		{"error locating server: bind: address already in use", adapters.ErrClassAddressInUse, true},
		{"CUDA error: out of memory", adapters.ErrClassInsufficientMemory, false},
		{"failed to allocate 2.00 GiB for compute buffer", adapters.ErrClassInsufficientMemory, false},
		{"unsupported device: no compatible GPU found", adapters.ErrClassUnsupportedDevice, false},
		{"vulkan loader not found", adapters.ErrClassUnsupportedDevice, false},
		{"model not found: /models/test/model.gguf", adapters.ErrClassModelNotFound, false},
		{"failed to open model file", adapters.ErrClassModelNotFound, false},
		{"unknown architecture: 'gpt5'", adapters.ErrClassIncompatibleWeights, false},
		{"incompatible weights for this build", adapters.ErrClassIncompatibleWeights, false},
		{"unknown argument: --wat", adapters.ErrClassInvalidArgs, false},
		{"error: invalid value for --ctx", adapters.ErrClassInvalidArgs, false},
		{"segmentation fault at 0xdeadbeef", adapters.ErrClassUnknown, false},
		{"", adapters.ErrClassUnknown, false},
	}
	for _, tc := range tests {
		got := a.ParseError(tc.stderr)
		if got.Class != tc.wantClass {
			t.Errorf("ParseError(%q).Class = %q, want %q", tc.stderr, got.Class, tc.wantClass)
		}
		if got.Retryable != tc.wantRetry {
			t.Errorf("ParseError(%q).Retryable = %v, want %v", tc.stderr, got.Retryable, tc.wantRetry)
		}
		if got.StderrTail != tc.stderr {
			t.Errorf("ParseError(%q).StderrTail = %q", tc.stderr, got.StderrTail)
		}
		if tc.wantClass != adapters.ErrClassUnknown && got.Summary == "" {
			t.Errorf("ParseError(%q) has no summary", tc.stderr)
		}
	}
}

func TestFakeAdapterTranslateModelID(t *testing.T) {
	a := NewAdapter(AdapterConfig{})
	w := fakeWorkload()
	got := a.TranslateModelID("fake:model", w)
	if got != "model.gguf" {
		t.Errorf("TranslateModelID = %q, want the primary weights file name", got)
	}
	// Fallback to the public ID when no weights resolve.
	noWeights := fakeWorkload()
	noWeights.Members = nil
	if got := a.TranslateModelID("fake:model", noWeights); got != "fake:model" {
		t.Errorf("TranslateModelID fallback = %q, want the public ID", got)
	}
}

func TestFakeAdapterHealthCheckBadEndpoint(t *testing.T) {
	a := NewAdapter(AdapterConfig{})
	// A malformed endpoint (no scheme) must fail loudly at request build.
	res := a.HealthCheck(context.Background(), "not a url at all")
	if res.State != adapters.HealthFailed {
		t.Errorf("state = %q, want failed", res.State)
	}
	if res.Err == nil {
		t.Error("malformed endpoint returned no error")
	}
}
