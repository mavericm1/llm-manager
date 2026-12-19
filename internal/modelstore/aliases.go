package modelstore

// Model-set alias editing (TUI workstream): SetAliases atomically replaces
// the alias list of one model set in modelInventory.json under its store
// lock. aliases.toml (config.Aliases) remains the authoritative user alias
// document; modelInventory.json aliases are the per-set convenience record
// (ARCHITECTURE.md §2).

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

// SetAliases replaces the alias list of the model set with digest
// setDigest in modelInventory.json. Every alias is trimmed and validated
// with config.ValidateSegment; duplicates (after trimming) are collapsed.
// An empty newAliases clears the list. The update runs under the
// modelInventory store lock (read-modify-write) and returns the updated
// set; an unknown digest fails with ErrModelNotFound.
func (m *Manager) SetAliases(ctx context.Context, setDigest string, newAliases []string) (store.ModelSet, error) {
	if !isSHA256Hex(setDigest) {
		return store.ModelSet{}, fmt.Errorf("modelstore: SetAliases: %q is not a 64-character lowercase hex set digest", setDigest)
	}
	cleaned := make([]string, 0, len(newAliases))
	seen := map[string]bool{}
	for _, a := range newAliases {
		a = strings.TrimSpace(a)
		if a == "" {
			continue
		}
		if err := config.ValidateSegment(a); err != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: alias %q: %w", a, err)
		}
		if seen[a] {
			continue
		}
		seen[a] = true
		cleaned = append(cleaned, a)
	}
	sort.Strings(cleaned)

	var updated store.ModelSet
	err := m.stores.ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		set, ok := d.Sets[setDigest]
		if !ok {
			return fmt.Errorf("%w: %s", ErrModelNotFound, setDigest)
		}
		set.Aliases = cleaned
		d.Sets[setDigest] = set
		updated = set
		return nil
	})
	if err != nil {
		return store.ModelSet{}, err
	}
	return updated, nil
}