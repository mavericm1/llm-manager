package modelstore

// Model-set alias editing (TUI workstream): SetAliases atomically replaces
// the alias list of one model set in modelInventory.json under its store
// lock. aliases.toml (config.Aliases) remains the authoritative user alias
// document; modelInventory.json aliases are the per-set convenience record
// (ARCHITECTURE.md §2).

import (
	"context"
	"fmt"
	"slices"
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

// reuseImport handles repeated imports without rewriting the model files.
// A failed staging space check permits reuse of an intact managed copy only.
func (m *Manager) reuseImport(ctx context.Context, doc *store.ModelInventoryDoc, digest string, names []string, stage *importStage) (store.ModelSet, bool, error) {
	set, ok := doc.Sets[digest]
	if stage.spaceErr != nil && (!ok || set.Origin == store.OriginImportSymlink) {
		return store.ModelSet{}, false, stage.spaceErr
	}
	if !ok {
		return store.ModelSet{}, false, mergeImportAliases(doc, &store.ModelSet{SetDigest: digest}, names)
	}
	if err := m.checkPublishedFiles(ctx, set); err != nil {
		return store.ModelSet{}, false, err
	}
	if err := stage.checkTargets(ctx); err != nil {
		return store.ModelSet{}, false, err
	}
	if len(names) > 0 {
		err := m.stores.ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
			var found bool
			set, found = d.Sets[digest]
			if !found {
				return fmt.Errorf("%w: %s", ErrModelNotFound, digest)
			}
			if err := mergeImportAliases(d, &set, names); err != nil {
				return err
			}
			d.Sets[digest] = set
			return nil
		})
		if err != nil {
			return store.ModelSet{}, false, err
		}
	}
	m.seedSymlinkCache(ctx, stage)
	return set, true, nil
}

func (m *Manager) publishImport(ctx context.Context, set store.ModelSet, names []string, stage *importStage) (store.ModelSet, error) {
	if stage.origin == store.OriginImportSymlink {
		lock, err := m.lockSymlinkTargets(ctx)
		if err != nil {
			return store.ModelSet{}, err
		}
		defer lock.Unlock()
		if err := stage.checkTargets(ctx); err != nil {
			return store.ModelSet{}, err
		}
	}
	err := m.stores.ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		if _, ok := d.Sets[set.SetDigest]; ok {
			return fmt.Errorf("modelstore: set %s appeared during import", set.SetDigest)
		}
		if err := mergeImportAliases(d, &set, names); err != nil {
			return err
		}
		d.Sets[set.SetDigest] = set
		return nil
	})
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: commit import: %w", err)
	}
	return set, nil
}

func mergeImportAliases(d *store.ModelInventoryDoc, set *store.ModelSet, names []string) error {
	for _, raw := range names {
		name := strings.TrimSpace(raw)
		if name == "" || slices.Contains(set.Aliases, name) {
			continue
		}
		for digest, other := range d.Sets {
			if digest != set.SetDigest && slices.Contains(other.Aliases, name) {
				return fmt.Errorf("%w: alias %q already belongs to %s", ErrAmbiguousModel, name, digest)
			}
		}
		set.Aliases = append(set.Aliases, name)
	}
	return nil
}
