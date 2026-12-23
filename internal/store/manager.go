package store

import (
	"context"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
)

// Manager coordinates the five state stores over one XDG layout: typed
// store accessors, canonical-order multi-store locking, and the active /
// protected digest checks that model and engine lifecycle operations must
// respect (ARCHITECTURE.md §3, §6: pruning respects active,
// last-known-good, pinned and running digests; active sets are never
// removed).
type Manager struct {
	paths              config.Paths
	knownRecipes       *Store[KnownRecipesDoc]
	downloadableModels *Store[DownloadableModelsDoc]
	modelInventory     *Store[ModelInventoryDoc]
	engineList         *Store[EngineListDoc]
	engineInventory    *Store[EngineInventoryDoc]
}

// NewManager builds the store manager for the given XDG paths. No file is
// created until a store is read or written.
func NewManager(paths config.Paths) *Manager {
	return &Manager{
		paths:              paths,
		knownRecipes:       NewStore(paths, StoreKnownRecipes, NewKnownRecipesDoc),
		downloadableModels: NewStore(paths, StoreDownloadableModels, NewDownloadableModelsDoc),
		modelInventory:     NewStore(paths, StoreModelInventory, NewModelInventoryDoc),
		engineList:         NewStore(paths, StoreEngineList, NewEngineListDoc),
		engineInventory:    NewStore(paths, StoreEngineInventory, NewEngineInventoryDoc),
	}
}

// Paths returns the underlying XDG layout.
func (m *Manager) Paths() config.Paths { return m.paths }

// KnownRecipes returns the knownRecipes store.
func (m *Manager) KnownRecipes() *Store[KnownRecipesDoc] { return m.knownRecipes }

// DownloadableModels returns the downloadableModels store.
func (m *Manager) DownloadableModels() *Store[DownloadableModelsDoc] { return m.downloadableModels }

// ModelInventory returns the modelInventory store.
func (m *Manager) ModelInventory() *Store[ModelInventoryDoc] { return m.modelInventory }

// EngineList returns the engineList store.
func (m *Manager) EngineList() *Store[EngineListDoc] { return m.engineList }

// EngineInventory returns the engineInventory store.
func (m *Manager) EngineInventory() *Store[EngineInventoryDoc] { return m.engineInventory }

// LockMany acquires locks for the given stores in the canonical order
// (KnownRecipes → DownloadableModels → ModelInventory → EngineList →
// EngineInventory), deduplicating IDs. Never hold the returned lock across
// network I/O, downloads or engine startup.
func (m *Manager) LockMany(ctx context.Context, ids ...StoreID) (*MultiLock, error) {
	return LockMany(ctx, m.paths.LocksDir(), ids...)
}

// LockShared acquires shared locks in canonical order for concurrent
// readers.
func (m *Manager) LockShared(ctx context.Context, ids ...StoreID) (*MultiLock, error) {
	return LockShared(ctx, m.paths.LocksDir(), ids...)
}

// IsModelSetActive reports whether any process lease currently references
// the model set digest. Active sets must never be removed (ARCHITECTURE.md
// §3: "Reject removal of active sets").
func (m *Manager) IsModelSetActive(ctx context.Context, setDigest string) (bool, error) {
	doc, err := m.engineInventory.Read(ctx)
	if err != nil {
		return false, fmt.Errorf("store: check active model set %q: %w", setDigest, err)
	}
	for _, lease := range doc.Leases {
		if lease.ModelSetDigest == setDigest {
			return true, nil
		}
	}
	return false, nil
}

// IsEngineDigestProtected reports whether an engine digest must be kept:
// it is referenced by an active process lease, or by any per-family pointer
// as active, last-known-good or pinned (ARCHITECTURE.md §6: "Pruning
// respects active, last-known-good, pinned and running digests").
func (m *Manager) IsEngineDigestProtected(ctx context.Context, digest string) (bool, error) {
	doc, err := m.engineInventory.Read(ctx)
	if err != nil {
		return false, fmt.Errorf("store: check protected engine digest %q: %w", digest, err)
	}
	for _, lease := range doc.Leases {
		if lease.EngineDigest == digest {
			return true, nil
		}
	}
	for _, ptr := range doc.Pointers {
		if ptr.ActiveDigest == digest || ptr.LastKnownGoodDigest == digest || ptr.PinnedDigest == digest {
			return true, nil
		}
	}
	return false, nil
}

// UpdateModelForRemoval serializes the final lease check and removal with
// RecordProcessLease. Both operations lock modelInventory before engineInventory.
// The caller releases all store locks before unlinking any model files.
func (m *Manager) UpdateModelForRemoval(ctx context.Context, digest string, fn func(*ModelInventoryDoc, bool) error) error {
	lock, err := m.LockMany(ctx, StoreModelInventory)
	if err != nil {
		return err
	}
	defer lock.Unlock()
	active, err := m.IsModelSetActive(ctx, digest)
	if err != nil {
		return err
	}
	return m.modelInventory.updateLocked(func(doc *ModelInventoryDoc) error { return fn(doc, active) })
}

// RecordProcessLease checks that a managed set still exists after spawn.
// A racing removal either observes the new lease or wins first, in which
// case the supervisor aborts the child. Absolute paths are standalone
// workloads without inventory entries.
func (m *Manager) RecordProcessLease(ctx context.Context, lease ProcessLease, baseDir string) error {
	if strings.HasPrefix(baseDir, "models/") {
		lock, err := m.LockShared(ctx, StoreModelInventory)
		if err != nil {
			return err
		}
		defer lock.Unlock()
		doc, err := m.modelInventory.readLocked()
		if err != nil {
			return err
		}
		if set, ok := doc.Sets[lease.ModelSetDigest]; !ok || set.BaseDir != baseDir {
			return fmt.Errorf("model set %s removed or relocated during startup", lease.ModelSetDigest)
		}
	}
	return m.engineInventory.Update(ctx, func(doc *EngineInventoryDoc) error {
		doc.Leases = append(doc.Leases, lease)
		return nil
	})
}
