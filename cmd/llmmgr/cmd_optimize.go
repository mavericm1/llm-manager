package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"sort"
	"strings"

	workloads "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// optimizeCommand implements `llmmgr optimize <model-query>` (workstream
// 2D, ARCHITECTURE.md §8 "Later measurement loop" and §11 Phase 2 task
// 2D: "optimize and local preference ranking → explainable profile
// recommendations"): it builds the engine × runtime-profile candidate
// matrix, measures every candidate through the server-API benchmark
// (reusing cached comparable records unless --force), ranks the results
// deterministically by the requested goal and prints a crisp comparison
// table with the recommendation and its explicit measured reason.
// --save-profile persists the winning options atomically to
// profiles.toml.
func optimizeCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("optimize", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	goalFlag := fs.String("goal", string(bench.GoalBalanced), "optimization goal: balanced (default), throughput, latency or memory")
	profilesFlag := fs.String("profiles", "", "comma-separated named profiles from profiles.toml to evaluate (default: conservative built-in candidates)")
	engine := fs.String("engine", "auto", "engine family: auto (all installed managed engines), an explicit name (e.g. llama.cpp), or external:<name>")
	engineBin := fs.String("engine-bin", "", "external engine binary (absolute path); bypasses registry selection")
	startupTimeout := fs.Duration("startup-timeout", 0, "override startup readiness timeout (default 5m for managed engines, health.startup_timeout for external:<name>)")
	promptTokens := fs.Int("prompt-tokens", 32, "synthetic prompt size in tokens")
	genTokens := fs.Int("gen-tokens", 32, "generated tokens per completion")
	runs := fs.Int("runs", 2, "measured iterations (median aggregation)")
	warmup := fs.Int("warmup", 1, "unrecorded warmup completions")
	saveProfile := fs.String("save-profile", "", "save the winning options as this named profile in profiles.toml")
	force := fs.Bool("force", false, "re-measure every candidate instead of reusing cached matching records")
	asJSON := fs.Bool("json", false, "print the optimize report as JSON")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr optimize [options] <model-query>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	explicitStartup := flagExplicitlySet(fs, "startup-timeout") && *startupTimeout > 0
	if strings.TrimSpace(*engineBin) != "" && config.IsExternalEnginePolicy(*engine) {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr optimize: --engine external:<name> cannot be combined with --engine-bin")
		return 2
	}
	goal, gerr := bench.ParseGoal(*goalFlag)
	if gerr != nil {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr optimize:", gerr)
		return 2
	}
	if *promptTokens < 1 || *genTokens < 1 || *runs < 1 || *warmup < 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr optimize: --prompt-tokens, --gen-tokens and --runs must be >= 1 and --warmup >= 0")
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr optimize: exactly one model reference is required")
		fs.Usage()
		return 2
	}
	query := fs.Arg(0)

	ctx, cancel := app.commandContext()
	defer cancel()

	// Optimize measures a locally available set: it never silently pulls.
	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}
	set, err := models.Lookup(ctx, query)
	if errors.Is(err, modelstore.ErrModelNotFound) {
		return fail(app, fmt.Errorf("model %q is not available locally; fetch it first with 'llmmgr pull %s'", query, query))
	}
	if err != nil {
		return fail(app, fmt.Errorf("resolve model %s: %w", query, err))
	}
	members, err := models.ResolveMembers(ctx, set)
	if err != nil {
		return fail(app, fmt.Errorf("resolve model members: %w", err))
	}

	// Candidate matrix: engines × runtime profiles.
	engines, extAdapter, eerr := optimizeEngines(ctx, app, *engine, *engineBin, set)
	if eerr != nil {
		return fail(app, eerr)
	}
	base := adapters.Workload{
		ID:       workloads.WorkloadID(set, engines[0]),
		ModelSet: set,
		Members:  members,
		Engine:   engines[0],
	}
	if extAdapter != nil {
		base.PublicModelID = extAdapter.TranslateModelID(defaultRunAlias(query, set), base)
	}

	profileSets, perr := optimizeProfiles(app, *profilesFlag)
	if perr != nil {
		return fail(app, perr)
	}
	if extAdapter != nil {
		profileSets, perr = filterExternalOptimizeProfiles(app, extAdapter, base, profileSets)
		if perr != nil {
			return fail(app, perr)
		}
	}
	candidates := make([]bench.OptimizeCandidate, 0, len(engines)*len(profileSets))
	for _, eng := range engines {
		engineLabel := eng.Name + "/" + eng.Variant + "@" + shortDigest(eng.Digest)
		for _, ps := range profileSets {
			candidates = append(candidates, bench.OptimizeCandidate{
				Label:       engineLabel + ":" + ps.label,
				Engine:      eng,
				ProfileName: ps.name,
				Options:     ps.opts,
			})
		}
	}

	snap, err := app.Prober().Detect(ctx)
	if err != nil {
		return fail(app, fmt.Errorf("detect hardware: %w", err))
	}

	// The bench server-API path loads through the supervisor in
	// production; tests may inject a fake loader (loaderOverride).
	var loader adapters.WorkloadLoader
	if app.loaderOverride != nil {
		loader = app.loaderOverride
	} else {
		var supOpts []supervisor.Option
		if explicitStartup {
			supOpts = append(supOpts, supervisor.WithExplicitStartupTimeout(*startupTimeout))
		}
		sup, serr := app.SupervisorWithTimeout(*startupTimeout, supOpts...)
		if serr != nil {
			return fail(app, serr)
		}
		if extAdapter != nil {
			sup.RegisterDigestAdapter(engines[0].Digest, extAdapter)
		}
		loader = sup
	}

	optStartupTimeout := bench.DefaultStartupTimeout
	if explicitStartup {
		optStartupTimeout = *startupTimeout
	} else if extAdapter != nil {
		if d := extAdapter.StartupTimeout(base); d > 0 {
			optStartupTimeout = d
		}
	}
	report, err := bench.RunOptimize(ctx, bench.OptimizeConfig{
		Loader:         loader,
		Store:          bench.NewStore(app.Paths),
		Workload:       base,
		Candidates:     candidates,
		Goal:           goal,
		Hardware:       snap,
		DriverVersion:  snap.CUDA.DriverVersion,
		PromptTokens:   *promptTokens,
		GenTokens:      *genTokens,
		Runs:           *runs,
		Warmup:         *warmup,
		Force:          *force,
		StartupTimeout: optStartupTimeout,
	})
	if err != nil {
		return fail(app, err)
	}

	// --save-profile persists the winning options atomically.
	if name := strings.TrimSpace(*saveProfile); name != "" {
		if report.Recommended == nil {
			return fail(app, fmt.Errorf("no candidate could be measured; --save-profile %q needs a recommendation", name))
		}
		confirmation := app.Stdout
		if *asJSON {
			confirmation = app.Stderr
		}
		if serr := saveOptimizeProfile(app, name, goal, *report.Recommended, confirmation); serr != nil {
			return fail(app, serr)
		}
	}

	if *asJSON {
		if err := writeJSON(app.Stdout, report); err != nil {
			return fail(app, err)
		}
		return 0
	}
	printOptimizeReport(app, report)
	return 0
}

// optimizeProfileSet is one runtime-profile candidate of the matrix.
type optimizeProfileSet struct {
	// name is the named profile label ("" for built-in candidates).
	name string
	// label identifies the candidate in the report.
	label string
	// opts is the candidate runtime profile.
	opts adapters.RuntimeOptions
}

// optimizeEngines builds the engine side of the candidate matrix: the
// single --engine-bin external binary, an explicitly selected
// external:<name> server, or every installed verified managed engine package
// (optionally restricted to one engine family). External engines are NEVER
// included under --engine auto.
func optimizeEngines(ctx context.Context, app *App, family, engineBin string, set store.ModelSet) ([]adapters.EngineRef, *external.Adapter, error) {
	if bin := strings.TrimSpace(engineBin); bin != "" {
		ref, err := workloads.ExternalEngineRef(bin)
		if err != nil {
			return nil, nil, err
		}
		return []adapters.EngineRef{ref}, nil, nil
	}
	if extName, isExt := config.ParseExternalEnginePolicy(family); isExt {
		ref, extAdapter, err := app.workloads().ResolveExternalEngine(ctx, extName)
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
	inventory, err := app.Stores().EngineInventory().Read(ctx)
	if err != nil {
		return nil, nil, fmt.Errorf("read engine inventory: %w", err)
	}
	digests := make([]string, 0, len(inventory.Installs))
	for d := range inventory.Installs {
		digests = append(digests, d)
	}
	sort.Strings(digests)
	var out []adapters.EngineRef
	for _, d := range digests {
		in := inventory.Installs[d]
		if f := strings.TrimSpace(family); f != "" && f != "auto" && in.Name != f {
			continue
		}
		out = append(out, adapters.EngineRef{
			Digest:           in.Digest,
			ExecutableSHA256: in.ExecutableSHA256,
			ExecutablePath:   filepath.Join(in.InstallDir, in.Executable),
			Name:             in.Name,
			Variant:          in.Variant,
			Version:          in.Version,
			Adapter:          in.Adapter,
			AdapterVersion:   in.AdapterVersion,
			Backend:          in.Backend,
			Linkage:          in.Linkage,
			Origin:           in.Origin,
		})
	}
	if len(out) == 0 {
		if f := strings.TrimSpace(family); f != "" && f != "auto" {
			return nil, nil, fmt.Errorf("no installed engine matches family %q; install one with 'llmmgr engine install' or pass --engine-bin", f)
		}
		return nil, nil, errors.New("no engines are installed; install one with 'llmmgr engine install' or pass --engine-bin")
	}
	return out, nil, nil
}

// filterExternalOptimizeProfiles drops candidate profiles that fail the
// external adapter's authoritative static workload validation (which checks
// scoped option representability via SupportsOption, capabilities, extra_args,
// and template expansion), preventing unsupported profiles from sweeping into
// guaranteed failures.
func filterExternalOptimizeProfiles(app *App, ext *external.Adapter, base adapters.Workload, sets []optimizeProfileSet) ([]optimizeProfileSet, error) {
	kept := make([]optimizeProfileSet, 0, len(sets))
	var skippedReasons []string
	defaults := ext.ExternalConfig().Defaults
	for _, ps := range sets {
		ps.opts = workloads.EffectiveExternalOptions(defaults, ps.opts)
		cand := base
		cand.Options = ps.opts
		if err := ext.ValidateWorkloadStatic(cand); err == nil {
			kept = append(kept, ps)
		} else {
			reason := err.Error()
			skippedReasons = append(skippedReasons, fmt.Sprintf("%s (%s)", ps.label, reason))
			if ps.name != "" && app != nil && app.Stderr != nil {
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: skipping profile %q for external engine %q: %s\n",
					ps.name, ext.EngineName(), reason)
			}
		}
	}
	if len(kept) == 0 {
		return nil, fmt.Errorf("external engine %q supports none of the candidate profiles (%s)",
			ext.EngineName(), strings.Join(skippedReasons, "; "))
	}
	return kept, nil
}

// optimizeProfiles builds the runtime-profile side of the candidate
// matrix: the requested named profiles from profiles.toml, or the
// conservative built-in candidates (engine defaults and the validated
// flash-attention variant) when --profiles is omitted.
func optimizeProfiles(app *App, profilesFlag string) ([]optimizeProfileSet, error) {
	if list := strings.TrimSpace(profilesFlag); list != "" {
		doc, err := profiles.LoadProfiles(profilesPath(app))
		if err != nil {
			return nil, err
		}
		var out []optimizeProfileSet
		for _, name := range strings.Split(list, ",") {
			name = strings.TrimSpace(name)
			if name == "" {
				continue
			}
			p, err := profiles.Get(doc, name)
			if err != nil {
				return nil, err
			}
			out = append(out, optimizeProfileSet{name: name, label: name, opts: p.Options})
		}
		if len(out) == 0 {
			return nil, errors.New("--profiles names no valid profile")
		}
		return out, nil
	}
	flash := true
	return []optimizeProfileSet{
		{label: "default", opts: adapters.RuntimeOptions{}},
		{label: "flash-attn", opts: adapters.RuntimeOptions{FlashAttention: &flash}},
	}, nil
}

// saveOptimizeProfile persists the winning options as a named profile in
// profiles.toml (atomic write via profiles.SaveProfiles), with a
// description citing the goal and the measured evidence.
func saveOptimizeProfile(app *App, name string, goal bench.Goal, rec bench.RankedRecord, confirmation io.Writer) error {
	if err := profiles.ValidateName(name); err != nil {
		return err
	}
	path := profilesPath(app)
	doc, err := profiles.LoadProfiles(path)
	if err != nil {
		return err
	}
	desc := fmt.Sprintf("saved by llmmgr optimize (goal=%s: %.1f gen tok/s, TTFT %.1f ms, hw=%s)",
		goal, rec.Record.Metrics.GenTokensPerSec, rec.Record.Metrics.TTFTMs,
		shortDigest(rec.Record.Key.HardwareFingerprint))
	if err := profiles.Set(doc, profiles.Profile{
		Name:        name,
		Description: desc,
		Options:     rec.Record.Options,
	}); err != nil {
		return err
	}
	if err := profiles.SaveProfiles(path, doc); err != nil {
		return err
	}
	p, _ := profiles.Get(doc, name)
	_, _ = fmt.Fprintf(confirmation, "llmmgr: saved profile %s (fingerprint %s)\n", name, profiles.Fingerprint(p.Options))
	return nil
}

// printOptimizeReport prints the crisp ranked comparison table with the
// recommendation, its explicit measured reason and the failure notes.
func printOptimizeReport(app *App, report bench.OptimizeReport) {
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: optimize goal=%s — %d candidate(s) ranked, %d failure(s) (hw %s, model %s)\n\n",
		report.Goal, len(report.Ranked), len(report.Failures),
		shortDigest(report.HardwareFingerprint), shortDigest(report.ModelSetDigest))
	if len(report.Ranked) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "no candidate could be measured; see the failure notes below")
	} else {
		_, _ = fmt.Fprintf(app.Stdout, "%-5s %-44s %10s %12s %9s %9s %9s %6s\n",
			"RANK", "CANDIDATE", "GEN(t/s)", "PREFILL(t/s)", "TTFT(ms)", "E2E(ms)", "RSS(MiB)", "SCORE")
		for _, r := range report.Ranked {
			rec := r.Record
			engine := rec.EngineName
			if rec.EngineVariant != "" {
				engine += "/" + rec.EngineVariant
			}
			label := engine + "@" + shortDigest(rec.Key.EngineDigest)
			if rec.ProfileName != "" {
				label += ":" + rec.ProfileName
			}
			_, _ = fmt.Fprintf(app.Stdout, "%-5d %-44s %10.1f %12.1f %9.1f %9.1f %9.1f %6.3f\n",
				r.Rank,
				truncForTable(label, 44),
				rec.Metrics.GenTokensPerSec,
				rec.Metrics.PrefillTokensPerSec,
				rec.Metrics.TTFTMs,
				rec.Metrics.EndToEndMs,
				float64(rec.Metrics.PeakRSSBytes)/(1024*1024),
				r.Score,
			)
		}
		best := report.Recommended
		if best != nil {
			_, _ = fmt.Fprintf(app.Stdout, "\nrecommendation: rank %d — %s\n", best.Rank, best.Reason)
		}
	}
	if len(report.Failures) > 0 {
		_, _ = fmt.Fprintln(app.Stdout, "\nfailures:")
		for _, f := range report.Failures {
			_, _ = fmt.Fprintf(app.Stdout, "  - %s: %s\n", f.Label, f.Reason)
		}
	}
}
