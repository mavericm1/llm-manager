package main

import (
	"context"
	"fmt"

	"github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

type workloadRequest = app.Request

func (a *App) workloads() *app.Service {
	return &app.Service{Backend: a, Paths: a.Paths, Prober: hwdetect.NewProber(), RecipesFS: a.RecipesFS, RecipesRoot: a.RecipesRoot,
		DisableEmbeddedAutoInstall: a.DisableEmbeddedAutoInstall, Stdout: a.Stdout,
		ProfileWarning: func(w string) { _, _ = fmt.Fprintf(a.Stdout, "llmmgr: warning: %s\n", w) },
		Warn:           func(format string, args ...any) { _, _ = fmt.Fprintf(a.Stderr, "llmmgr: "+format+"\n", args...) },
		Progress: func(label string) func(download.ProgressEvent) {
			return downloadProgressAdapter(NewProgressRenderer(a.Stderr), label)
		},
	}
}

func (a *App) ResolveWorkload(ctx context.Context, req workloadRequest) (adapters.Workload, error) {
	return a.workloads().ResolveWorkload(ctx, req)
}

func shortDigest(d string) string { return app.ShortDigest(d) }
