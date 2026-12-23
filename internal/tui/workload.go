package tui

import (
	"context"
	"io"

	"github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

type WorkloadRequest = app.Request
type CatalogEntryStatus = app.CatalogEntryStatus

func (s *Service) workloads() *app.Service {
	return &app.Service{
		Backend: s, Paths: s.effPaths(), Prober: s.prober,
		RecipesFS: s.cfg.RecipesFS, RecipesRoot: s.cfg.RecipesRoot,
		ProfileWarning: func(w string) { s.warn("warning: %s", w) },
		Warn:           s.warn, Stdout: io.Discard,
	}
}

func (s *Service) ResolveWorkload(ctx context.Context, req WorkloadRequest) (adapters.Workload, error) {
	return s.workloads().ResolveWorkload(ctx, req)
}

func (s *Service) ExplainWorkload(ctx context.Context, req WorkloadRequest) (string, error) {
	return s.workloads().ExplainWorkload(ctx, req)
}

func (s *Service) BuildServeCatalog(ctx context.Context) ([]CatalogEntryStatus, int, error) {
	return s.workloads().BuildServeCatalog(ctx)
}

func CatalogModelRef(m store.DownloadableModel) string { return app.CatalogModelRef(m) }
func parseEnginePolicy(policy string) (string, string) { return app.ParseEnginePolicy(policy) }
func refCarriesQuantSuffix(ref string) bool            { return app.RefCarriesQuantSuffix(ref) }
func ShortDigest(d string) string                      { return app.ShortDigest(d) }
