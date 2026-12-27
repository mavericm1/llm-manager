package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// runCommand implements `llmmgr run <model-ref>` (ARCHITECTURE.md §2):
// resolve the model (pulling it when absent), ensure the engine (installing
// the resolver-selected artifact when missing), start it under the
// supervisor, print the startup summary and attach to the child until
// exit. SIGINT/SIGTERM trigger a clean engine shutdown.
func runCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	engineBin := fs.String("engine-bin", "", "external engine binary (absolute path); bypasses registry selection")
	engine := fs.String("engine", "auto", "engine family: auto (default), an explicit name (e.g. llama.cpp), or external:<name>")
	variant := fs.String("variant", "", "managed engine variant filter (e.g. cpu-avx2)")
	backend := fs.String("backend", "", "explicit backend filter: cpu, cuda, vulkan, sycl, rocm (hip) or metal")
	explain := fs.Bool("explain", false, "print engine selection and continue startup (use engine external explain for a dry run)")
	quant := fs.String("quant", "", "quantization override for the pull fallback")
	alias := fs.String("alias", "", "router-facing public model ID served under GET /v1/models (default: derived from the model reference)")
	profileName := fs.String("profile", "", "named runtime profile from profiles.toml (explicit flags override it)")
	startupTimeout := fs.Duration("startup-timeout", 0, "override startup readiness timeout (default 5m for managed engines, health.startup_timeout for external:<name>)")
	rt := registerRuntimeFlags(fs)
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr run [options] <model-ref>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	explicitStartup := flagExplicitlySet(fs, "startup-timeout") && *startupTimeout > 0
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
	if strings.TrimSpace(*engineBin) != "" && config.IsExternalEnginePolicy(*engine) {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr run: --engine external:<name> cannot be combined with --engine-bin")
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr run: exactly one model reference is required")
		fs.Usage()
		return 2
	}
	ref := fs.Arg(0)

	ctx, cancel := app.commandContext()
	defer cancel()

	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}

	// Model acquisition: a locally resolved set is reused offline; an
	// unknown reference is pulled explicitly (ARCHITECTURE.md §2).
	set, err := models.Lookup(ctx, ref)
	switch {
	case err == nil:
	case errors.Is(err, modelstore.ErrModelNotFound):
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: model %q is not available locally; pulling it\n", ref)
		set, err = models.Pull(ctx, ref, modelstore.PullOptions{
			Quant:      *quant,
			OnProgress: app.pullProgress,
		})
		if err != nil {
			return fail(app, fmt.Errorf("pull %s: %w", ref, err))
		}
	default:
		return fail(app, fmt.Errorf("resolve model %s: %w", ref, err))
	}

	// The router-facing public model ID: an explicit --alias is validated
	// against the adapters' single-value rules up front; otherwise it is
	// derived cleanly from the query, so GET /v1/models serves the alias
	// instead of a local .gguf filepath (llama-server --alias).
	publicID := strings.TrimSpace(*alias)
	if publicID != "" {
		if err := validateRunAlias(publicID); err != nil {
			return fail(app, err)
		}
	} else {
		publicID = defaultRunAlias(ref, set)
	}

	// Runtime options: the named profile (when requested) is the lower
	// layer; explicit CLI flags always override it (ARCHITECTURE.md §3:
	// "Configuration precedence is explicit CLI options, per-workload
	// configuration, global configuration, then conservative defaults").
	options, oerr := resolveRuntimeOptions(app, *profileName, rt)
	if oerr != nil {
		return fail(app, oerr)
	}
	if name := strings.TrimSpace(*profileName); name != "" && *explain {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: profile %s (fingerprint %s)\n", name, profiles.Fingerprint(options))
	}

	w, resolvedAdapter, err := app.ResolveWorkloadWithAdapter(ctx, workloadRequest{
		Set:           set,
		EngineBin:     *engineBin,
		EngineFamily:  *engine,
		Variant:       *variant,
		Backend:       *backend,
		Options:       options,
		Explain:       *explain,
		AllowAcquire:  true,
		PublicModelID: publicID,
	})
	if err != nil {
		return fail(app, err)
	}

	var supOpts []supervisor.Option
	if explicitStartup {
		supOpts = append(supOpts, supervisor.WithExplicitStartupTimeout(*startupTimeout))
	}
	sup, err := app.SupervisorWithTimeout(*startupTimeout, supOpts...)
	if err != nil {
		return fail(app, err)
	}
	if external.IsExternalAdapter(w.Engine.Adapter) && resolvedAdapter != nil {
		sup.RegisterDigestAdapter(w.Engine.Digest, resolvedAdapter)
	}
	handle, err := sup.Start(ctx, w)
	if err != nil {
		return fail(app, fmt.Errorf("start engine: %w", err))
	}

	// Record the access (best effort: a bookkeeping failure must not
	// take down a running engine).
	if terr := models.TouchLastUsed(ctx, set.SetDigest); terr != nil {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: update last-used: %v\n", terr)
	}

	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: serving %s\n", modelDisplayID(set))
	_, _ = fmt.Fprintf(app.Stdout, "  endpoint: %s\n", handle.Endpoint())
	_, _ = fmt.Fprintf(app.Stdout, "  instance: %s\n", handle.ID())
	_, _ = fmt.Fprintf(app.Stdout, "  pid:      %d\n", handle.PID())
	_, _ = fmt.Fprintf(app.Stdout, "  engine:   %s %s %s (%s, %s)\n",
		w.Engine.Name, w.Engine.Variant, w.Engine.Version, w.Engine.Linkage, w.Engine.Origin)
	_, _ = fmt.Fprintf(app.Stdout, "  model:    %s (%d member(s), digest %s)\n",
		set.Org+"/"+set.Repo, len(w.Members), shortDigest(set.SetDigest))
	_, _ = fmt.Fprintln(app.Stdout, "llmmgr: attached to the engine; press Ctrl-C to stop")

	// Attach until the engine exits or a signal arrives.
	select {
	case res := <-handle.Wait():
		if res.Intentional {
			return 0
		}
		code := res.ExitCode
		if code == 0 {
			code = 1
		}
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: engine %s exited: code %d", handle.ID(), res.ExitCode)
		if res.Signal != "" {
			_, _ = fmt.Fprintf(app.Stderr, ", signal %s", res.Signal)
		}
		_, _ = fmt.Fprintln(app.Stderr)
		if res.Classified.Class != adapters.ErrClassNone {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: failure class: %s: %s\n", res.Classified.Class, res.Classified.Summary)
		}
		if tail := handle.LogTail(8192); tail != "" {
			_, _ = fmt.Fprintf(app.Stderr, "----- last engine output -----\n%s\n", tail)
		}
		return code
	case <-ctx.Done():
		shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer shutdownCancel()
		if serr := handle.Stop(shutdownCtx); serr != nil {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: shutdown: %v\n", serr)
		}
		<-handle.Wait()
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: engine stopped")
		return 0
	}
}

// pullProgress routes every pull progress notification through the
// per-App ProgressRenderer (progress.go): a single-line TTY bar with
// human-readable sizes, rolling rate and ETA on a terminal, clean
// milestone lines when piped. Progress is written to app.Stderr ONLY —
// the stdout stream of pull/run stays free of progress noise.
func (a *App) pullProgress(p modelstore.PullProgress) {
	a.pullRenderer().Notify(progressInput{
		Phase:            string(p.Phase),
		Label:            p.RelativePath,
		BytesTransferred: p.BytesTransferred,
		ResumedFrom:      p.ResumedFrom,
		TotalBytes:       p.TotalBytes,
		MembersDone:      p.MembersDone,
		MembersTotal:     p.MembersTotal,
	})
}

// modelDisplayID renders the canonical user-facing identity of a model
// set: its source reference plus quantization.
func modelDisplayID(set store.ModelSet) string {
	id := set.Org + "/" + set.Repo
	if set.Revision != "" {
		rev := set.Revision
		if len(rev) > 12 {
			rev = rev[:12]
		}
		id += "@" + rev
	}
	if set.Quant != "" {
		id += ":" + set.Quant
	}
	return id
}

// defaultRunAlias derives the router-facing public model ID for a run
// workload from the user query: a leading "hf:" / "local:" namespace is
// stripped ("hf:org/repo:Q4_K_M" → "org/repo:Q4_K_M"), a query left
// without any usable identity falls back to set.Repo, and the result is
// sanitized out of commas and control characters (bytes <= 0x20 or 0x7f)
// so the engine adapters' validatePublicModelID never rejects it
// (llama-server --alias is comma-separated and cannot carry control
// characters).
func defaultRunAlias(query string, set store.ModelSet) string {
	id := strings.TrimPrefix(query, "hf:")
	id = strings.TrimPrefix(id, "local:")
	id = sanitizeRunAlias(id)
	if id == "" {
		id = sanitizeRunAlias(set.Repo)
	}
	return id
}

// sanitizeRunAlias drops every comma and control character (bytes <= 0x20
// or 0x7f) from id — exactly the characters the engine adapters'
// validatePublicModelID rejects in a public model ID.
func sanitizeRunAlias(id string) string {
	var b strings.Builder
	b.Grow(len(id))
	for i := 0; i < len(id); i++ {
		if c := id[i]; c > 0x20 && c != 0x7f && c != ',' {
			b.WriteByte(c)
		}
	}
	return b.String()
}

// validateRunAlias rejects an explicit --alias the engine adapters would
// refuse as a public model ID, so the failure surfaces at flag-validation
// time instead of at engine spawn.
func validateRunAlias(alias string) error {
	for i := 0; i < len(alias); i++ {
		if alias[i] <= 0x20 || alias[i] == 0x7f {
			return fmt.Errorf("llmmgr: --alias %q contains whitespace or control characters", alias)
		}
	}
	if strings.Contains(alias, ",") {
		return fmt.Errorf("llmmgr: --alias %q contains a comma (llama-server --alias is comma-separated)", alias)
	}
	return nil
}

// fail prints one error to stderr and returns exit code 1.
func fail(app *App, err error) int {
	_, _ = fmt.Fprintf(app.Stderr, "llmmgr: %v\n", err)
	return 1
}
