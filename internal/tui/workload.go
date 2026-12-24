package tui

import (
	"context"
	"io"

	"github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

type WorkloadRequest = app.Request
type CatalogEntryStatus = app.CatalogEntryStatus

func (s *Service) workloads() *app.Service {
	snap := s.ExternalEngines()
	return s.workloadsWithExternal(&snap)
}

func (s *Service) workloadsWithExternal(extCfg *config.ExternalEnginesConfig) *app.Service {
	return &app.Service{
		Backend: s, Paths: s.effPaths(), Prober: s.prober,
		RecipesFS: s.cfg.RecipesFS, RecipesRoot: s.cfg.RecipesRoot,
		ExternalEnginesConfig: extCfg,
		ProfileWarning:        func(w string) { s.warn("warning: %s", w) },
		Warn:                  s.warn, Stdout: io.Discard,
	}
}

func (s *Service) ResolveWorkload(ctx context.Context, req WorkloadRequest) (adapters.Workload, error) {
	return s.workloads().ResolveWorkload(ctx, req)
}

// ResolveWorkloadWithAdapter resolves one workload and returns its exact
// resolved adapter (including any immutable external adapter constructed for
// this engine identity digest) using a single shared app.Service instance.
func (s *Service) ResolveWorkloadWithAdapter(ctx context.Context, req WorkloadRequest) (adapters.Workload, adapters.Adapter, error) {
	snap := s.ExternalEngines()
	return s.resolveWorkloadWithAdapterAndExternal(ctx, req, snap)
}

func (s *Service) resolveWorkloadWithAdapterAndExternal(ctx context.Context, req WorkloadRequest, extCfg config.ExternalEnginesConfig) (adapters.Workload, adapters.Adapter, error) {
	appSvc := s.workloadsWithExternal(&extCfg)
	w, err := appSvc.ResolveWorkload(ctx, req)
	if err != nil {
		return adapters.Workload{}, nil, err
	}
	adapter, err := appSvc.LookupAdapter(w)
	if err != nil {
		return adapters.Workload{}, nil, err
	}
	return w, adapter, nil
}

func (s *Service) ExplainWorkload(ctx context.Context, req WorkloadRequest) (string, error) {
	return s.workloads().ExplainWorkload(ctx, req)
}

func (s *Service) BuildServeCatalog(ctx context.Context) ([]CatalogEntryStatus, int, error) {
	return s.workloads().BuildServeCatalog(ctx)
}

func (s *Service) BuildServeCatalogWithExternal(ctx context.Context, extCfg config.ExternalEnginesConfig) ([]CatalogEntryStatus, int, error) {
	return s.workloadsWithExternal(&extCfg).BuildServeCatalog(ctx)
}

func CatalogModelRef(m store.DownloadableModel) string { return app.CatalogModelRef(m) }
func parseEnginePolicy(policy string) (string, string) { return app.ParseEnginePolicy(policy) }
func refCarriesQuantSuffix(ref string) bool            { return app.RefCarriesQuantSuffix(ref) }
func ShortDigest(d string) string                      { return app.ShortDigest(d) }
