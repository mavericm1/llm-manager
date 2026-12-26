package adapters

import (
	"context"
	"testing"
	"time"
)

// stubAdapter is a minimal Adapter implementation for registry tests.
type stubAdapter struct {
	name    string
	version int
}

func (s stubAdapter) Name() string                      { return s.name }
func (s stubAdapter) Version() int                      { return s.version }
func (stubAdapter) Capabilities(EngineRef) Capabilities { return Capabilities{} }
func (stubAdapter) BuildCmd(Workload, string, int) (CmdSpec, error) {
	return CmdSpec{}, nil
}
func (stubAdapter) HealthCheck(context.Context, string) HealthResult { return HealthResult{} }
func (stubAdapter) ParseError(string) ClassifiedError                { return ClassifiedError{} }
func (stubAdapter) TranslateModelID(publicID string, _ Workload) string {
	return publicID
}

func TestRegistryRegisterLookup(t *testing.T) {
	r := NewRegistry()
	a1 := stubAdapter{name: "llama-server", version: 1}
	a2 := stubAdapter{name: "llama-server", version: 2}
	other := stubAdapter{name: "mistral-rs", version: 1}

	if err := r.Register(a1); err != nil {
		t.Fatalf("Register v1: %v", err)
	}
	if err := r.Register(a2); err != nil {
		t.Fatalf("Register v2: %v", err)
	}
	if err := r.Register(other); err != nil {
		t.Fatalf("Register other: %v", err)
	}

	got, err := r.Lookup("llama-server", 1)
	if err != nil {
		t.Fatalf("Lookup v1: %v", err)
	}
	if got.Name() != "llama-server" || got.Version() != 1 {
		t.Errorf("Lookup v1 returned %q v%d", got.Name(), got.Version())
	}
	latest, err := r.Latest("llama-server")
	if err != nil {
		t.Fatalf("Latest: %v", err)
	}
	if latest.Version() != 2 {
		t.Errorf("Latest version = %d, want 2", latest.Version())
	}

	// Duplicate registration is rejected.
	if err := r.Register(a1); err == nil {
		t.Error("duplicate Register accepted")
	}
	// Missing lookups fail loudly.
	if _, err := r.Lookup("llama-server", 99); err == nil {
		t.Error("Lookup of unregistered version accepted")
	}
	if _, err := r.Lookup("nope", 1); err == nil {
		t.Error("Lookup of unregistered name accepted")
	}
	if _, err := r.Latest("nope"); err == nil {
		t.Error("Latest of unregistered name accepted")
	}
}

func TestRegistryRegisterValidation(t *testing.T) {
	r := NewRegistry()
	if err := r.Register(nil); err == nil {
		t.Error("nil Register accepted")
	}
	if err := r.Register(stubAdapter{name: "", version: 1}); err == nil {
		t.Error("empty-name Register accepted")
	}
	if err := r.Register(stubAdapter{name: "x", version: 0}); err == nil {
		t.Error("version-0 Register accepted")
	}
}

func TestDefaultHTTPClientOwnership(t *testing.T) {
	c1 := DefaultHTTPClient(nil)
	c2 := DefaultHTTPClient(nil)
	if c1 == c2 {
		t.Fatal("DefaultHTTPClient(nil) returned a shared singleton client")
	}
	c1.Timeout = 123 * time.Millisecond
	if c2.Timeout != 5*time.Second {
		t.Fatalf("mutating first client affected second client timeout: got %v", c2.Timeout)
	}
}
