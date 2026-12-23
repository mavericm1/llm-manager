package adapters

import (
	"context"
	"errors"
	"fmt"
	"sync"
)

// CmdSpec is the fully resolved command an adapter builds for one workload:
// the executable plus an explicit, sanitized environment. The supervisor
// (1M) executes it with exec.Command and individual validated arguments —
// never through a shell (ARCHITECTURE.md §7, AGENTGUIDE.md §4). Env must
// never inherit secrets, loader overrides (LD_LIBRARY_PATH, LD_PRELOAD,
// Nix-style overrides) or unrelated environment state: it is the exact,
// minimal environment the engine needs.
type CmdSpec struct {
	// ConfigJSON, when present, is passed via --config in a private
	// directory owned by the supervisor for this spawn attempt.
	ConfigJSON []byte
	// Executable is the absolute path of the engine executable.
	Executable string
	// Args is the argument vector (argv[0] is the executable name,
	// supplied by the OS; Args holds arguments only).
	Args []string
	// Env is the explicit sanitized environment as KEY=VALUE strings.
	Env []string
	// WorkDir is the working directory for the child ("" = inherit
	// the manager's working directory).
	WorkDir string
}

// HealthState is the outcome class of a health probe (ARCHITECTURE.md §7:
// "HealthCheck(ctx, endpoint) distinguishes loading, ready and terminal
// failure").
type HealthState string

const (
	// HealthLoading means the engine is still starting; poll again.
	HealthLoading HealthState = "loading"
	// HealthReady means the engine serves requests.
	HealthReady HealthState = "ready"
	// HealthFailed means a terminal failure; do not keep polling.
	HealthFailed HealthState = "failed"
)

// HealthResult is one health probe outcome.
type HealthResult struct {
	// State is the probe outcome class.
	State HealthState
	// Message is a human-readable detail (engine body, error text).
	Message string
	// StatusCode is the observed HTTP status code (0 when no response
	// was received).
	StatusCode int
	// Err is the underlying transport error, if any (cancellation,
	// connection refused, ...).
	Err error
}

// ErrorClass classifies engine failures parsed from stderr (ARCHITECTURE.md
// §7: "ParseError(stderrTail) classifies failures such as incompatible
// weights, insufficient memory, unsupported device or address already in
// use").
type ErrorClass string

const (
	// ErrClassNone means no failure was parsed.
	ErrClassNone ErrorClass = "none"
	// ErrClassIncompatibleWeights means the model file set cannot run on
	// this engine build (unknown architecture, unsupported quant,
	// corrupted or mismatched weights).
	ErrClassIncompatibleWeights ErrorClass = "incompatible-weights"
	// ErrClassInsufficientMemory means RAM/VRAM allocation failed.
	ErrClassInsufficientMemory ErrorClass = "insufficient-memory"
	// ErrClassUnsupportedDevice means no usable device/backend was
	// found (missing GPU driver, Vulkan loader, incompatible SM).
	ErrClassUnsupportedDevice ErrorClass = "unsupported-device"
	// ErrClassAddressInUse means the requested port was already bound.
	// This is retryable on an ephemeral port bind race (ARCHITECTURE.md
	// §7: reserve, release just before spawn, retry boundedly on a
	// confirmed bind race).
	ErrClassAddressInUse ErrorClass = "address-in-use"
	// ErrClassInvalidArgs means the engine rejected the argument vector.
	ErrClassInvalidArgs ErrorClass = "invalid-args"
	// ErrClassModelNotFound means the engine could not find/load the
	// model file set.
	ErrClassModelNotFound ErrorClass = "model-not-found"
	// ErrClassUnknown means the failure does not match any known class.
	ErrClassUnknown ErrorClass = "unknown"
)

// ClassifiedError is the result of ParseError.
type ClassifiedError struct {
	// Class is the failure class.
	Class ErrorClass
	// Summary is a one-line human-readable summary.
	Summary string
	// Retryable reports whether the supervisor may retry the spawn
	// (e.g. ErrClassAddressInUse on an ephemeral port bind race).
	Retryable bool
	// StderrTail is the bounded stderr tail the classification was
	// derived from, for diagnostics and logs.
	StderrTail string
}

// Adapter is the narrow engine contract (ARCHITECTURE.md §7: "Implement the
// llama-server adapter directly in Go for v1. Use a narrow internal
// interface rather than a general plugin framework"). One adapter
// implementation exists per engine family (1K: llama-server; later:
// ik_llama.cpp, mistral.rs). Adapters are resolved by (Name, Version)
// through Registry — no plugin framework, no dlopen.
type Adapter interface {
	// Name is the adapter identifier (e.g. "llama-server").
	Name() string
	// Version is the adapter contract version this implementation
	// satisfies (1 in v1).
	Version() int
	// Capabilities returns the formats, architectures, endpoints,
	// backends and features of the selected engine build.
	Capabilities(engine EngineRef) Capabilities
	// BuildCmd translates a validated workload and normalized runtime
	// options into an executable argument vector and allowed environment
	// for the given host/port.
	BuildCmd(workload Workload, host string, port int) (CmdSpec, error)
	// HealthCheck probes the engine endpoint and distinguishes loading,
	// ready and terminal failure, honoring context cancellation.
	HealthCheck(ctx context.Context, endpoint string) HealthResult
	// ParseError classifies an engine failure from the bounded stderr
	// tail.
	ParseError(stderrTail string) ClassifiedError
	// TranslateModelID maps a router-facing public model ID onto the
	// model identifier the engine expects (ARCHITECTURE.md §9:
	// "translating the public model ID if the adapter requires it").
	TranslateModelID(publicID string, workload Workload) string
}

// Registry resolves adapters by (name, version) without a plugin framework:
// concrete adapters are compiled in and registered explicitly at startup.
type Registry struct {
	mu     sync.RWMutex
	byName map[string]map[int]Adapter
}

// NewRegistry returns an empty adapter registry.
func NewRegistry() *Registry {
	return &Registry{
		byName: map[string]map[int]Adapter{},
	}
}

// Register adds an adapter under (Name(), Version()). Duplicate
// registrations are rejected: a (name, version) pair has exactly one
// implementation.
func (r *Registry) Register(a Adapter) error {
	if a == nil {
		return errors.New("adapters: cannot register a nil adapter")
	}
	name, version := a.Name(), a.Version()
	if name == "" {
		return errors.New("adapters: cannot register an adapter with an empty name")
	}
	if version < 1 {
		return fmt.Errorf("adapters: cannot register adapter %q with version %d (want >= 1)", name, version)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	versions := r.byName[name]
	if versions == nil {
		versions = map[int]Adapter{}
		r.byName[name] = versions
	}
	if _, exists := versions[version]; exists {
		return fmt.Errorf("adapters: adapter %q version %d is already registered", name, version)
	}
	versions[version] = a
	return nil
}

// Lookup returns the adapter registered under (name, version).
func (r *Registry) Lookup(name string, version int) (Adapter, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	a, ok := r.byName[name][version]
	if !ok {
		return nil, fmt.Errorf("adapters: no adapter %q version %d registered", name, version)
	}
	return a, nil
}

// Latest returns the highest registered version of the named adapter.
func (r *Registry) Latest(name string) (Adapter, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	versions := r.byName[name]
	if len(versions) == 0 {
		return nil, fmt.Errorf("adapters: no adapter %q registered", name)
	}
	best := 0
	var bestAdapter Adapter
	for v, a := range versions {
		if v > best {
			best, bestAdapter = v, a
		}
	}
	return bestAdapter, nil
}
