package main

import (
	"context"
	"fmt"

	"github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

type workloadRequest = app.Request

func (a *App) workloads() *app.Service {
	return a.workloadsWithExternal(nil)
}

func (a *App) workloadsWithExternal(ext *config.ExternalEnginesConfig) *app.Service {
	var snap *config.ExternalEnginesConfig
	if ext != nil {
		cloned := cloneExternalEnginesConfig(*ext)
		snap = &cloned
	}
	return &app.Service{Backend: a, Paths: a.Paths, Prober: a.Prober(), RecipesFS: a.RecipesFS, RecipesRoot: a.RecipesRoot,
		DisableEmbeddedAutoInstall: a.DisableEmbeddedAutoInstall, Stdout: a.Stdout,
		ExternalEnginesConfig: snap,
		ProfileWarning:        func(w string) { _, _ = fmt.Fprintf(a.Stdout, "llmmgr: warning: %s\n", w) },
		Warn:                  func(format string, args ...any) { _, _ = fmt.Fprintf(a.Stderr, "llmmgr: "+format+"\n", args...) },
		Progress: func(label string) func(download.ProgressEvent) {
			return downloadProgressAdapter(NewProgressRenderer(a.Stderr), label)
		},
	}
}

func (a *App) ResolveWorkload(ctx context.Context, req workloadRequest) (adapters.Workload, error) {
	return a.workloads().ResolveWorkload(ctx, req)
}

func (a *App) ResolveWorkloadWithAdapter(ctx context.Context, req workloadRequest) (adapters.Workload, adapters.Adapter, error) {
	return resolveWorkloadWithAdapter(ctx, a.workloads(), req)
}

func resolveWorkloadWithAdapter(ctx context.Context, svc *app.Service, req workloadRequest) (adapters.Workload, adapters.Adapter, error) {
	w, err := svc.ResolveWorkload(ctx, req)
	if err != nil {
		return adapters.Workload{}, nil, err
	}
	adapter, err := svc.LookupAdapter(w)
	if err != nil {
		return adapters.Workload{}, nil, err
	}
	return w, adapter, nil
}

func shortDigest(d string) string { return app.ShortDigest(d) }
