package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"strings"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/modelstore"
	"github.com/llm-manager/llm-manager/internal/profiles"
	"github.com/llm-manager/llm-manager/internal/store"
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
	engine := fs.String("engine", "auto", "engine family: auto (default) or an explicit name (e.g. llama.cpp)")
	variant := fs.String("variant", "", "explicit engine variant filter (e.g. cpu-avx2)")
	backend := fs.String("backend", "", "explicit backend filter: cpu, cuda or vulkan")
	explain := fs.Bool("explain", false, "print the deterministic engine selection report")
	quant := fs.String("quant", "", "quantization override for the pull fallback")
	profileName := fs.String("profile", "", "named runtime profile from profiles.toml (explicit flags override it)")
	rt := registerRuntimeFlags(fs)
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr run [options] <model-ref>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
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

	w, err := app.ResolveWorkload(ctx, workloadRequest{
		Set:          set,
		EngineBin:    *engineBin,
		EngineFamily: *engine,
		Variant:      *variant,
		Backend:      *backend,
		Options:      options,
		Explain:      *explain,
		AllowAcquire: true,
	})
	if err != nil {
		return fail(app, err)
	}

	sup, err := app.Supervisor()
	if err != nil {
		return fail(app, err)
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

// pullProgress prints bounded pull progress lines to stdout.
func (a *App) pullProgress(p modelstore.PullProgress) {
	if p.RelativePath == "" {
		_, _ = fmt.Fprintf(a.Stdout, "llmmgr: %s (%d/%d members)\n", p.Phase, p.MembersDone, p.MembersTotal)
		return
	}
	if p.TotalBytes > 0 {
		_, _ = fmt.Fprintf(a.Stdout, "llmmgr: %s %s: %d/%d bytes\n", p.Phase, p.RelativePath, p.BytesTransferred, p.TotalBytes)
		return
	}
	_, _ = fmt.Fprintf(a.Stdout, "llmmgr: %s %s: %d bytes\n", p.Phase, p.RelativePath, p.BytesTransferred)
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

// fail prints one error to stderr and returns exit code 1.
func fail(app *App, err error) int {
	_, _ = fmt.Fprintf(app.Stderr, "llmmgr: %v\n", err)
	return 1
}
