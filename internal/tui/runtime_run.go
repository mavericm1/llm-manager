package tui

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Direct model runs.
// ---------------------------------------------------------------------------

// lookupRunModel resolves the model reference of one run: local lookup,
// with the optional pull fallback (the CLI's run resolution prefix). It
// NEVER installs engines.
func (r *RuntimeManager) lookupRunModel(ctx context.Context, opts RunModelOpts) (store.ModelSet, error) {
	models, err := r.svc.ModelManager()
	if err != nil {
		return store.ModelSet{}, err
	}
	ref := strings.TrimSpace(opts.Ref)
	if ref == "" {
		return store.ModelSet{}, errors.New("tui: model reference is required")
	}
	set, err := models.Lookup(ctx, ref)
	if err != nil {
		if !errors.Is(err, modelstore.ErrModelNotFound) || !opts.AllowPull {
			return store.ModelSet{}, fmt.Errorf("tui: resolve model %s: %w", ref, err)
		}
		set, err = models.Pull(ctx, ref, modelstore.PullOptions{Quant: opts.Quant})
		if err != nil {
			return store.ModelSet{}, fmt.Errorf("tui: pull %s: %w", ref, err)
		}
	}
	return set, nil
}

// resolveRun is the shared prefix of StartModelRun: model lookup (with the
// optional pull fallback), profile merging and the deterministic workload
// resolution (engine acquisition allowed — the CLI's run behaviour).
func (r *RuntimeManager) resolveRun(ctx context.Context, opts RunModelOpts, extSnap config.ExternalEnginesConfig) (store.ModelSet, string, adapters.Workload, adapters.Adapter, error) {
	set, err := r.lookupRunModel(ctx, opts)
	if err != nil {
		return store.ModelSet{}, "", adapters.Workload{}, nil, err
	}
	ref := strings.TrimSpace(opts.Ref)

	publicID := strings.TrimSpace(opts.PublicModelID)
	if publicID == "" {
		publicID = DefaultRunAlias(ref, set)
	}
	options, oerr := r.svc.ResolveProfileOptions(opts.ProfileName, opts.Options)
	if oerr != nil {
		return store.ModelSet{}, "", adapters.Workload{}, nil, oerr
	}
	w, adapter, err := r.svc.resolveWorkloadWithAdapterAndExternal(ctx, WorkloadRequest{
		Set:           set,
		EngineBin:     opts.EngineBin,
		EngineFamily:  opts.EngineFamily,
		Variant:       opts.Variant,
		Backend:       opts.Backend,
		Options:       options,
		AllowAcquire:  true,
		PublicModelID: publicID,
	}, extSnap)
	if err != nil {
		return store.ModelSet{}, "", adapters.Workload{}, nil, err
	}
	return set, publicID, w, adapter, nil
}

// ExplainRun returns the deterministic engine-selection explain report for
// one run reference WITHOUT starting or installing anything: the model is
// looked up locally (pulled only when opts.AllowPull), and the workload is
// explained through the read-only resolver path (AllowAcquire=false).
func (r *RuntimeManager) ExplainRun(ctx context.Context, opts RunModelOpts) (string, error) {
	if config.IsExternalEnginePolicy(opts.EngineFamily) && strings.TrimSpace(opts.EngineBin) != "" {
		return "", errors.New("tui: --engine external:<name> cannot be combined with --engine-bin")
	}
	set, err := r.lookupRunModel(ctx, opts)
	if err != nil {
		return "", err
	}
	ref := strings.TrimSpace(opts.Ref)
	publicID := strings.TrimSpace(opts.PublicModelID)
	if publicID == "" {
		publicID = DefaultRunAlias(ref, set)
	}
	options, oerr := r.svc.ResolveProfileOptions(opts.ProfileName, opts.Options)
	if oerr != nil {
		return "", oerr
	}
	return r.svc.ExplainWorkload(ctx, WorkloadRequest{
		Set:           set,
		EngineBin:     opts.EngineBin,
		EngineFamily:  opts.EngineFamily,
		Variant:       opts.Variant,
		Backend:       opts.Backend,
		Options:       options,
		AllowAcquire:  false,
		PublicModelID: publicID,
	})
}

// StartModelRun resolves the model (pulling it when absent and allowed),
// resolves the workload through the deterministic resolver and starts it
// under the supervisor. A watcher goroutine records exit/crash events.
func (r *RuntimeManager) StartModelRun(ctx context.Context, opts RunModelOpts) (InstanceInfo, error) {
	if config.IsExternalEnginePolicy(opts.EngineFamily) && strings.TrimSpace(opts.EngineBin) != "" {
		return InstanceInfo{}, errors.New("tui: --engine external:<name> cannot be combined with --engine-bin")
	}
	if selfBin := strings.TrimSpace(r.svc.cfg.SelfBinary); selfBin != "" {
		return r.startDetachedRun(ctx, selfBin, opts)
	}
	extSnap, _ := r.svc.ReloadExternalEnginesSnapshot()
	set, _, w, adapter, err := r.resolveRun(ctx, opts, extSnap)
	if err != nil {
		return InstanceInfo{}, err
	}
	models, err := r.svc.ModelManager()
	if err != nil {
		return InstanceInfo{}, err
	}

	extReg := r.svc.AdapterRegistryForExternal(extSnap)
	var sup *supervisor.Supervisor
	if opts.StartupTimeout > 0 {
		sup, err = supervisor.NewSupervisor(supervisor.Config{
			Paths:          r.svc.Paths(),
			Store:          r.svc.Stores(),
			Registry:       extReg,
			StartupTimeout: opts.StartupTimeout,
			OnStateChange:  r.handleStateEvent,
		}, supervisor.WithExplicitStartupTimeout(opts.StartupTimeout))
	} else {
		sup, err = r.supervisor()
		if err == nil {
			sup.UpdateRegistry(extReg)
		}
	}
	if err != nil {
		return InstanceInfo{}, err
	}
	if adapter != nil && w.Engine.Origin == adapters.OriginExternal && w.Engine.Digest != "" {
		sup.RegisterDigestAdapter(w.Engine.Digest, adapter)
	}
	runCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	handle, err := sup.Start(runCtx, w)
	if err != nil {
		cancel()
		return InstanceInfo{}, fmt.Errorf("tui: start engine: %w", err)
	}

	// Record the access (best effort).
	if terr := models.TouchLastUsed(ctx, set.SetDigest); terr != nil {
		r.svc.warn("warning: update last-used: %v", terr)
	}

	info := InstanceInfo{
		InstanceID:     handle.ID(),
		Source:         "tui-run",
		ModelLabel:     ModelDisplayID(set),
		ModelSetDigest: set.SetDigest,
		EngineLabel:    fmt.Sprintf("%s %s (%s)", w.Engine.Name, w.Engine.Variant, ShortDigest(w.Engine.Digest)),
		State:          string(handle.State()),
		PID:            handle.PID(),
		Endpoint:       handle.Endpoint(),
		CreatedAt:      nowRFC3339(),
		Managed:        true,
	}
	r.mu.Lock()
	r.runs[info.InstanceID] = &runHandle{info: info, handle: handle, cancel: cancel}
	r.mu.Unlock()

	// Watcher: record exit/crash events and forget the handle.
	go func() {
		res := <-handle.Wait()
		r.mu.Lock()
		rh := r.runs[info.InstanceID]
		delete(r.runs, info.InstanceID)
		r.mu.Unlock()
		if rh != nil {
			rh.cancel()
		}
		if res.Intentional {
			r.emit(EventRun, fmt.Sprintf("instance %s stopped", info.InstanceID), info.InstanceID)
			return
		}
		msg := fmt.Sprintf("instance %s exited: code %d", info.InstanceID, res.ExitCode)
		if res.Signal != "" {
			msg += fmt.Sprintf(", signal %s", res.Signal)
		}
		if res.Classified.Class != adapters.ErrClassNone {
			msg += fmt.Sprintf(" [%s: %s]", res.Classified.Class, res.Classified.Summary)
		}
		r.emit(EventRun, msg, info.InstanceID)
	}()

	r.emit(EventRun, fmt.Sprintf("instance %s started (pid %d, %s)", info.InstanceID, info.PID, info.Endpoint), info.InstanceID)
	return info, nil
}
