// Package internal/store implements the five schema-versioned JSON state
// stores defined in ARCHITECTURE.md §3 and docs/contracts/store-layout.md:
//
//	knownRecipes.json       known engine build recipes, pins, variants
//	downloadableModels.json configured downloadable / router-allowed catalog
//	modelInventory.json     local model file sets, members, metadata, usage
//	engineList.json         verified registry engines, channel history, revocations
//	engineInventory.json    installed engines, pointers, pins, process leases
//
// There is no embedded database and no database driver: these five JSON
// files are the only local state. Every document carries an explicit
// "schema": 1; unknown schema versions fail loudly (ErrUnsupportedSchema).
//
// Concurrency rules (frozen, ARCHITECTURE.md §3):
//
//   - per-file flock under <state>/locks/<name>.lock
//   - mutations are read-modify-write under an exclusive lock: sibling
//     temp file, fsync, atomic rename, directory fsync
//   - multi-file updates acquire locks in the canonical order
//     knownRecipes → downloadableModels → modelInventory → engineList →
//     engineInventory, making deadlocks impossible by construction
//   - file locks are never held across network I/O
package store

import (
	"errors"
	"fmt"
)

// SchemaVersion is the store document schema version. Every document must
// carry exactly this value; anything else fails loudly.
const SchemaVersion = 1

var (
	// ErrUnsupportedSchema marks a document whose "schema" field is
	// missing or not exactly 1. Unknown versions never guess or silently
	// drop fields (ARCHITECTURE.md §3).
	ErrUnsupportedSchema = errors.New("store: unsupported schema version")
	// ErrCorruptStore marks a document that is not valid JSON or does not
	// match the expected document shape.
	ErrCorruptStore = errors.New("store: corrupt store document")
)

// StoreID identifies one of the five state stores. The numeric values ARE
// the canonical lock order (ARCHITECTURE.md §3):
//
//	KnownRecipes → DownloadableModels → ModelInventory → EngineList → EngineInventory
type StoreID int

const (
	// StoreKnownRecipes is store 0: knownRecipes.json.
	StoreKnownRecipes StoreID = iota
	// StoreDownloadableModels is store 1: downloadableModels.json.
	StoreDownloadableModels
	// StoreModelInventory is store 2: modelInventory.json.
	StoreModelInventory
	// StoreEngineList is store 3: engineList.json.
	StoreEngineList
	// StoreEngineInventory is store 4: engineInventory.json.
	StoreEngineInventory

	numStores = 5
)

var storeNames = [numStores]string{
	StoreKnownRecipes:       "knownRecipes",
	StoreDownloadableModels: "downloadableModels",
	StoreModelInventory:     "modelInventory",
	StoreEngineList:         "engineList",
	StoreEngineInventory:    "engineInventory",
}

// String returns the canonical store name (the JSON file stem).
func (id StoreID) String() string {
	if int(id) < 0 || int(id) >= numStores {
		return fmt.Sprintf("StoreID(%d)", int(id))
	}
	return storeNames[id]
}

// Valid reports whether id is one of the five known stores.
func (id StoreID) Valid() bool { return int(id) >= 0 && int(id) < numStores }

// JSONFileName returns the state file name, e.g. "knownRecipes.json".
func (id StoreID) JSONFileName() string { return id.String() + ".json" }

// LockFileName returns the flock file name, e.g. "knownRecipes.lock".
func (id StoreID) LockFileName() string { return id.String() + ".lock" }

// CanonicalOrder sorts ids into the canonical lock order and removes
// duplicates, so LockMany acquires in the frozen deterministic order
// regardless of caller argument order.
func CanonicalOrder(ids []StoreID) []StoreID {
	seen := make(map[StoreID]bool, len(ids))
	out := make([]StoreID, 0, len(ids))
	// Iterating the canonical order guarantees sorted, deduplicated output.
	for candidate := range numStores {
		id := StoreID(candidate)
		if !seen[id] {
			for _, in := range ids {
				if in == id {
					seen[id] = true
					out = append(out, id)
					break
				}
			}
		}
	}
	return out
}
