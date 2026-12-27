package tui

import (
	"context"
	"errors"
	"fmt"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/modelstore"
)

// Warm the local catalog even when the Dashboard opens with no server.
// Catalog previews stay responsive and never write the saved router toggle.
func (m *Model) warmCatalog() tea.Cmd {
	updates := make(chan struct{}, 1)
	m.catalog.warming = updates
	svc := m.svc
	return m.startJob("catalog cache", func(ctx context.Context, emit jobEmitter) (any, error) {
		return nil, svc.verifyCatalogImports(ctx, emit, updates)
	}, func(_ any, err error) tea.Cmd {
		m.catalog.warming = nil
		if errors.Is(err, context.Canceled) {
			return nil
		}
		if err != nil {
			m.setStatusErr("catalog verification: %v", err)
		}
		if m.tab == TabCatalog {
			return m.refreshCatalog()
		}
		return nil
	})
}

func (s *Service) verifyCatalogImports(ctx context.Context, emit jobEmitter, updates chan<- struct{}) error {
	models, err := s.ModelManager()
	if err != nil {
		return err
	}
	catalog, err := models.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		return err
	}
	inventory, err := models.Stores().ModelInventory().Read(ctx)
	if err != nil {
		return err
	}
	seen := make(map[string]bool)
	failed := 0
	for _, id := range sortedCatalogIDs(catalog) {
		if err := ctx.Err(); err != nil {
			return err
		}
		set, err := modelstore.LookupInDoc(*inventory, CatalogModelRef(catalog.Models[id]))
		if err != nil || seen[set.SetDigest] {
			continue // Absent or ambiguous models are reported by the catalog.
		}
		seen[set.SetDigest] = true
		emit("checking", id, -1, 0, 0)
		models.OnVerification = func(reason string, total int64) func(int64) {
			s.recordActivity("verifying imported files for %s: %s", id, reason)
			detail := id + " · " + reason
			return func(done int64) {
				emit("verifying", detail, 100*float64(done)/float64(total), done, total)
			}
		}
		cold, err := models.WarmVerificationCache(ctx, set)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil {
			failed++
			s.warn("catalog %s: verification failed: %v", id, err)
		}
		if cold {
			select {
			case updates <- struct{}{}:
			default:
			}
		}
	}
	if failed > 0 {
		return fmt.Errorf("%d imported model set(s) failed verification, see Activity", failed)
	}
	return nil
}
