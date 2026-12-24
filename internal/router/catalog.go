package router

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// ModelStatus is the availability status a catalog entry reports on
// GET /v1/models (ARCHITECTURE.md §9: "missing, downloading, loading, ready,
// unloaded or failed"). Statuses never carry filesystem paths.
type ModelStatus string

const (
	// StatusMissing means the entry is configured but not provisioned.
	StatusMissing ModelStatus = "missing"
	// StatusDownloading means an operator-initiated model pull is in
	// progress for the entry.
	StatusDownloading ModelStatus = "downloading"
	// StatusLoading means the entry's engine is starting (cold load in
	// flight).
	StatusLoading ModelStatus = "loading"
	// StatusReady means the entry's engine is resident and serving.
	StatusReady ModelStatus = "ready"
	// StatusUnloaded means the entry is provisioned but no engine is
	// currently resident for it.
	StatusUnloaded ModelStatus = "unloaded"
	// StatusFailed means provisioning or engine startup/execution failed
	// terminally for the entry.
	StatusFailed ModelStatus = "failed"
)

// CatalogEntry is one router-allowed public model ID: the client-facing ID,
// its fully resolved workload, the selected engine's capabilities, and its
// provisioning state (ARCHITECTURE.md §9: "The catalog maps allowed client
// IDs to provisioned model sets, engine policy and runtime options").
type CatalogEntry struct {
	// PublicID is the router-facing model ID clients send in "model".
	PublicID string
	// Workload is the fully resolved, spawn-ready workload for the entry.
	Workload adapters.Workload
	// Capabilities describes the selected engine build (endpoint support
	// is checked before residency acquisition).
	Capabilities adapters.Capabilities
	// NativeAPIs holds reviewed protocol support for the resolved build.
	NativeAPIs NativeAPIs
	// EmbeddingMode includes adapter-specific flags in existing profiles.
	EmbeddingMode bool
	// Ranking workloads cannot also serve ordinary generation.
	RankingMode bool
	// AudioOnlyProjector suppresses vision inference from mmproj presence.
	AudioOnlyProjector bool
	// Provisioned reports whether the model file set and engine are
	// locally available. Unprovisioned entries return actionable 503s.
	Provisioned bool
	// ProvisionError is the operator-facing reason provisioning failed
	// (empty when no failure was recorded).
	ProvisionError string
	// ModelMismatch marks a known model incompatibility, distinct from a missing download.
	ModelMismatch bool
	// Downloading reports an operator-initiated pull in progress
	// (visibility on GET /v1/models).
	Downloading bool
	// Adapter is the entry's engine adapter, used for TranslateModelID
	// when proxying. May be nil (no translation).
	Adapter adapters.Adapter
	// MemoryEstimate is the advisory device-memory estimate for the
	// entry's workload (workstream 3E placement input, ARCHITECTURE.md
	// §8). When nil and the scheduler runs with a resource ledger, the
	// estimate is computed on the fly from the workload via
	// hwdetect.EstimateWorkloadMemory.
	MemoryEstimate *hwdetect.MemoryEstimate
	// ExclusiveGPU requires an idle GPU and reserves its full usable VRAM
	// (used for engines like vLLM and conservative external GPU servers).
	ExclusiveGPU bool
	// ExclusiveAll enforces conservative exclusive scheduling: the workload
	// cannot coexist with any other resident, loading, or stopping slot.
	// Used for external engines whose safe multi-model placement cannot be
	// guaranteed, without disabling managed-engine ledger accounting globally.
	ExclusiveAll bool
	// DisableTensorSplit prevents the placement planner from splitting this
	// workload across multiple GPUs when it does not fit on a single GPU.
	DisableTensorSplit bool
	// AllowedGPUs restricts GPU placement to the listed device indices (e.g.
	// from external engine resources.gpu_index or device visibility env).
	AllowedGPUs []int
	// HostOverheadBytes overrides the default host RAM overhead booked
	// alongside a GPU workload when > 0.
	HostOverheadBytes uint64
}

// Catalog is the provisioned model catalog: exact PublicID lookup only
// (ARCHITECTURE.md §9: "Resolve incoming model values by exact catalog
// lookup only. No request can trigger an arbitrary download."). It is
// thread-safe and lists entries in deterministic (sorted) order.
type Catalog struct {
	mu      sync.RWMutex
	entries map[string]CatalogEntry
}

// NewCatalog builds a catalog from the given entries. It rejects empty or
// duplicate PublicIDs and entries without a workload.
func NewCatalog(entries ...CatalogEntry) (*Catalog, error) {
	c := &Catalog{entries: make(map[string]CatalogEntry, len(entries))}
	if err := c.Replace(entries...); err != nil {
		return nil, err
	}
	return c, nil
}

// Get performs the exact catalog lookup for publicID. Unknown IDs return
// (CatalogEntry{}, false): callers must answer with an OpenAI-shaped 404 and
// MUST NOT fetch anything from the network or invoke the loader.
func (c *Catalog) Get(publicID string) (CatalogEntry, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	e, ok := c.entries[publicID]
	return e, ok
}

// Replace atomically hot-reloads the catalog with the given entries: EVERY
// entry is validated BEFORE anything is swapped (the same rules as
// NewCatalog: non-empty public ID, no duplicates, a workload per entry), so
// an invalid replacement fails cleanly and leaves the existing catalog
// 100% untouched. On success the internal map is swapped under c.mu.Lock():
// readers see either the complete old or the complete new catalog, never a
// torn state. An empty entry list is a valid (empty) catalog.
func (c *Catalog) Replace(entries ...CatalogEntry) error {
	next := make(map[string]CatalogEntry, len(entries))
	for i := range entries {
		e := entries[i]
		if strings.TrimSpace(e.PublicID) == "" {
			return fmt.Errorf("router: catalog entry %d has an empty public ID", i)
		}
		if _, exists := next[e.PublicID]; exists {
			return fmt.Errorf("router: duplicate catalog entry for public ID %q", e.PublicID)
		}
		if e.Workload.ID == "" {
			return fmt.Errorf("router: catalog entry %q has no workload", e.PublicID)
		}
		next[e.PublicID] = e
	}
	c.mu.Lock()
	c.entries = next
	c.mu.Unlock()
	return nil
}

// List returns all entries sorted by PublicID (deterministic listing).
func (c *Catalog) List() []CatalogEntry {
	c.mu.RLock()
	defer c.mu.RUnlock()
	out := make([]CatalogEntry, 0, len(c.entries))
	for _, e := range c.entries {
		out = append(out, e)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].PublicID < out[j].PublicID })
	return out
}
