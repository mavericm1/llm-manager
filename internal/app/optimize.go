package app

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/store"
)

// OptimizeEngines builds the engine side of the candidate matrix: the
// single --engine-bin external binary, an explicitly selected
// external:<name> server, or every installed verified managed engine package
// (optionally restricted to one engine family). External engines are NEVER
// included under --engine auto.
func (s *Service) OptimizeEngines(ctx context.Context, family, engineBin string, set store.ModelSet) ([]adapters.EngineRef, *external.Adapter, error) {
	if bin := strings.TrimSpace(engineBin); bin != "" {
		ref, err := ExternalEngineRef(bin)
		if err != nil {
			return nil, nil, err
		}
		return []adapters.EngineRef{ref}, nil, nil
	}
	if extName, isExt := config.ParseExternalEnginePolicy(family); isExt {
		ref, extAdapter, err := s.ResolveExternalEngine(ctx, extName)
		if err != nil {
			return nil, nil, err
		}
		if !extAdapter.ExternalConfig().Capabilities.ChatCompletions {
			return nil, nil, fmt.Errorf("external engine %q does not declare chat_completions capability (required for optimize benchmarking)", extAdapter.EngineName())
		}
		if err := extAdapter.Capabilities(ref).CheckModel(ref.Name, set.Format, set.Metadata.Architecture); err != nil {
			return nil, nil, err
		}
		return []adapters.EngineRef{ref}, extAdapter, nil
	}
	inst, err := s.Installer()
	if err != nil {
		return nil, nil, err
	}
	installed, err := inst.List(ctx)
	if err != nil {
		return nil, nil, err
	}
	family = strings.TrimSpace(family)
	var out []adapters.EngineRef
	var rejected error
	for _, view := range installed {
		in := view.Install
		if family != "" && family != "auto" && in.Name != family {
			continue
		}
		// Resolve through the same installer gate as run and serve. In
		// particular, a cached benchmark cannot qualify a removed engine.
		ref, err := inst.ResolveExecutable(ctx, in.Digest)
		if err != nil {
			if ctx.Err() != nil {
				return nil, nil, ctx.Err()
			}
			rejected = fmt.Errorf("skip engine %s/%s: %w", in.Name, in.Variant, err)
			if s.Warn != nil {
				s.Warn("warning: %v", rejected)
			}
			continue
		}
		out = append(out, ref)
	}
	if len(out) > 0 {
		return out, nil, nil
	}
	if rejected != nil {
		return nil, nil, fmt.Errorf("no verified engine candidates: %w", rejected)
	}
	if family != "" && family != "auto" {
		return nil, nil, fmt.Errorf("no installed engine matches family %q; install one with 'llmmgr engine install' or pass --engine-bin", family)
	}
	return nil, nil, errors.New("no engines are installed; install one with 'llmmgr engine install' or pass --engine-bin")
}
