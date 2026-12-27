package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
)

// benchHelpText is the structured `llmmgr bench --help` usage printed to
// stdout (exit 0).
const benchHelpText = `llmmgr bench — benchmark a model and inspect benchmark records

Usage:
  llmmgr bench [options] <model-query>      Measure one locally available model
  llmmgr bench list [options]               List the saved comparable benchmark records
  llmmgr bench import-community [options]   Import a signed community benchmark bundle

Run "llmmgr bench list --help" or "llmmgr bench import-community --help"
for subcommand-specific options.
`

// benchCommand implements `llmmgr bench <model-query>` (workstream 2C,
// ARCHITECTURE.md §8 "Later measurement loop" and §11 Phase 2 task 2C):
// measure load time, time to first token, prefill/generation throughput
// and peak memory for one locally available model, keyed by workload and
// hardware fingerprint so results are only compared on matching hosts.
//
// Two measurement methods exist:
//
//   - the default server-API method starts the resolved workload through
//     the supervisor and drives deterministic streaming completions, and
//   - --llama-bench <path> measures upstream kernel throughput through
//     the llama-bench JSON output instead (the engine identity still comes
//     from workload resolution, so the record stays attributable).
//
// `llmmgr bench list [--model <query>] [--json]` inspects the saved
// comparable benchmark records with their hardware and profile
// fingerprints. `llmmgr bench import-community <bundle.json>` (workstream
// 3H) verifies a signed community benchmark bundle and caches its
// verified submissions as trusted secondary ranking evidence.
func benchCommand(app *App, args []string) int {
	if parentHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, benchHelpText)
		return 0
	}
	if len(args) > 0 {
		switch args[0] {
		case "list":
			return benchListCommand(app, args[1:])
		case "import-community":
			return benchImportCommunityCommand(app, args[1:])
		}
	}
	return benchRunCommand(app, args)
}

// benchRunCommand implements `llmmgr bench <model-query> [options]`.
func benchRunCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	engine := fs.String("engine", "auto", "engine family: auto (default), an explicit name (e.g. llama.cpp), or external:<name>")
	variant := fs.String("variant", "", "managed engine variant filter (e.g. cpu-avx2)")
	backend := fs.String("backend", "", "explicit backend filter: cpu, cuda, vulkan, sycl, rocm (hip) or metal")
	engineBin := fs.String("engine-bin", "", "external engine binary (absolute path); bypasses registry selection")
	profileName := fs.String("profile", "", "named runtime profile from profiles.toml (explicit flags override it)")
	startupTimeout := fs.Duration("startup-timeout", 0, "override startup readiness timeout (default 5m for managed engines, health.startup_timeout for external:<name>)")
	rt := registerRuntimeFlags(fs)
	promptTokens := fs.Int("prompt-tokens", bench.DefaultPromptTokens, "synthetic prompt size in tokens")
	genTokens := fs.Int("gen-tokens", bench.DefaultGenTokens, "generated tokens per completion")
	runs := fs.Int("runs", bench.DefaultRuns, "measured iterations (median aggregation)")
	warmup := fs.Int("warmup", bench.DefaultWarmup, "unrecorded warmup completions")
	llamaBench := fs.String("llama-bench", "", "path to a llama-bench binary: measure kernel throughput instead of the server API")
	noSave := fs.Bool("no-save", false, "do not persist the record to the benchmark cache store")
	asJSON := fs.Bool("json", false, "print the benchmark record as JSON")
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, false)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr bench [options] <model-query>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	explicitStartup := flagExplicitlySet(fs, "startup-timeout") && *startupTimeout > 0
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
	if config.IsExternalEnginePolicy(*engine) {
		if strings.TrimSpace(*engineBin) != "" {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr bench: --engine external:<name> cannot be combined with --engine-bin")
			return 2
		}
		if strings.TrimSpace(*llamaBench) != "" {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr bench: --llama-bench cannot be used with --engine external:<name> (external engines only support server-API benchmarking)")
			return 2
		}
	}
	if *promptTokens < 1 || *genTokens < 1 || *runs < 1 || *warmup < 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr bench: --prompt-tokens, --gen-tokens and --runs must be >= 1 and --warmup >= 0")
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr bench: exactly one model reference is required")
		fs.Usage()
		return 2
	}
	query := fs.Arg(0)

	ctx, cancel := app.commandContext()
	defer cancel()

	// Bench measures a locally available set: it never silently pulls
	// (fetch explicitly with 'llmmgr pull <ref>' first).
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

	options, oerr := resolveRuntimeOptions(app, *profileName, rt)
	if oerr != nil {
		return fail(app, oerr)
	}

	svc := app.workloads()
	if *asJSON {
		// Profile warnings and automatic engine installation can both
		// produce human-readable output before the benchmark record.
		svc.Stdout = app.Stderr
		svc.ProfileWarning = func(w string) { svc.Warn("warning: %s", w) }
	}
	w, resolvedAdapter, err := resolveWorkloadWithAdapter(ctx, svc, workloadRequest{
		Set:           set,
		EngineBin:     *engineBin,
		EngineFamily:  *engine,
		Variant:       *variant,
		Backend:       *backend,
		Options:       options,
		AllowAcquire:  true,
		PublicModelID: defaultRunAlias(query, set),
	})
	if err != nil {
		return fail(app, err)
	}

	var (
		extAdapter *external.Adapter
		benchModel string
	)
	if external.IsExternalAdapter(w.Engine.Adapter) {
		ea, ok := resolvedAdapter.(*external.Adapter)
		if !ok || ea == nil {
			return fail(app, fmt.Errorf("external adapter %q could not be resolved", w.Engine.Adapter))
		}
		if !ea.ExternalConfig().Capabilities.ChatCompletions {
			return fail(app, fmt.Errorf("external engine %q does not declare chat_completions capability (required for server-API benchmarking)", ea.EngineName()))
		}
		extAdapter = ea
		benchModel = ea.TranslateModelID(w.PublicModelID, w)
	}

	snap, err := app.Prober().Detect(ctx)
	if err != nil {
		return fail(app, fmt.Errorf("detect hardware: %w", err))
	}

	var rec bench.Record
	if bin := strings.TrimSpace(*llamaBench); bin != "" {
		modelPath, perr := w.PrimaryWeightsPath()
		if perr != nil {
			return fail(app, perr)
		}
		key := benchKeyFor(w, options, snap, *promptTokens, *genTokens, bench.MethodLlamaBench)
		rec, err = bench.RunLlamaBench(ctx, bin, modelPath, options, bench.LlamaBenchConfig{
			Key:           key,
			EngineName:    w.Engine.Name,
			EngineVariant: w.Engine.Variant,
			EngineBackend: w.Engine.Backend,
			EngineOrigin:  w.Engine.Origin,
			ModelRef:      modelDisplayID(set),
			ProfileName:   strings.TrimSpace(*profileName),
			Runs:          *runs,
		})
	} else {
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
				sup.RegisterDigestAdapter(w.Engine.Digest, extAdapter)
			}
			loader = sup
		}
		var benchStartupTimeout time.Duration
		if explicitStartup {
			benchStartupTimeout = *startupTimeout
		} else if extAdapter != nil {
			benchStartupTimeout = extAdapter.StartupTimeout(w)
		}
		rec, err = bench.RunServerBenchmark(ctx, bench.ServerConfig{
			Loader:         loader,
			Workload:       w,
			ModelID:        benchModel,
			ProfileName:    strings.TrimSpace(*profileName),
			Hardware:       snap,
			DriverVersion:  snap.CUDA.DriverVersion,
			PromptTokens:   *promptTokens,
			GenTokens:      *genTokens,
			Runs:           *runs,
			Warmup:         *warmup,
			StartupTimeout: benchStartupTimeout,
		})
	}
	if err != nil {
		return fail(app, err)
	}

	if !*noSave {
		st := bench.NewStore(app.Paths)
		if serr := st.Save(ctx, rec); serr != nil {
			// A bookkeeping failure must not discard a completed
			// measurement: warn and keep going.
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: save benchmark record: %v\n", serr)
		}
	}

	if *asJSON {
		if err := writeJSON(app.Stdout, rec); err != nil {
			return fail(app, err)
		}
		return 0
	}
	printBenchRecords(app, []bench.Record{rec})
	return 0
}

// benchListCommand implements `llmmgr bench list [--model <query>] [--json]`.
func benchListCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("bench list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	modelQuery := fs.String("model", "", "filter records by model reference substring or set digest")
	asJSON := fs.Bool("json", false, "print the records as a JSON array")
	fs.Usage = func() {
		// fs.Output() keeps the error path on stderr and lets the -h /
		// --help path below redirect the usage to stdout.
		_, _ = fmt.Fprintf(fs.Output(), "usage: llmmgr bench list [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if flagHelpRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr bench list: takes no positional arguments")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	st := bench.NewStore(app.Paths)
	records, err := st.List(ctx, bench.QueryFilter{})
	if err != nil {
		return fail(app, err)
	}
	if q := strings.TrimSpace(*modelQuery); q != "" {
		filtered := make([]bench.Record, 0, len(records))
		for _, rec := range records {
			if recordMatchesModelQuery(rec, q) {
				filtered = append(filtered, rec)
			}
		}
		records = filtered
	}

	if *asJSON {
		if err := writeJSON(app.Stdout, records); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(records) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no benchmark records (run 'llmmgr bench <model-query>' first)")
		return 0
	}
	printBenchRecords(app, records)
	return 0
}

// benchImportCommunityCommand implements
// `llmmgr bench import-community <bundle.json> --sig <bundle.json.minisig>
// --pubkey <key.pub> [--json]` (workstream 3H, ARCHITECTURE.md §11 Phase 3
// task 3H): verify one signed community benchmark bundle (detached Minisign
// signature over the EXACT raw bytes, enforced BEFORE parsing), enforce
// schema, expiry and per-submission validation, and atomically persist the
// verified submissions into <CacheHome>/benchmarks/community.json. The
// submissions become trusted secondary ranking evidence: local
// measurements always outrank them, and they never bypass pins,
// revocations or explicit overrides.
func benchImportCommunityCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("bench import-community", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	sigPath := fs.String("sig", "", "detached Minisign signature file (default: <bundle>.minisig)")
	asJSON := fs.Bool("json", false, "print the imported bundle as JSON")
	_, _, pubkeys := applyCommonFlags(fs, app, false)
	fs.Usage = func() {
		// fs.Output() keeps the error path on stderr and lets the -h /
		// --help path below redirect the usage to stdout.
		_, _ = fmt.Fprintf(fs.Output(), "usage: llmmgr bench import-community [options] <bundle.json>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if flagHelpRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	applyCommonFlagValues(app, nil, nil, pubkeys)
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr bench import-community: exactly one bundle path is required")
		fs.Usage()
		return 2
	}
	bundlePath := fs.Arg(0)
	sig := strings.TrimSpace(*sigPath)
	if sig == "" {
		// Default: the conventional Minisign sidecar of the bundle.
		sig = bundlePath + ".minisig"
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	keys, err := app.TrustedKeys()
	if err != nil {
		return fail(app, err)
	}
	if len(keys) == 0 {
		return fail(app, errors.New("llmmgr: no trusted public keys: pass --pubkey <key.pub> (community bundles are only trusted via explicitly supplied keys)"))
	}
	rawBundle, err := os.ReadFile(bundlePath)
	if err != nil {
		return fail(app, fmt.Errorf("llmmgr: read community bundle %s: %w", bundlePath, err))
	}
	rawSig, err := os.ReadFile(sig)
	if err != nil {
		return fail(app, fmt.Errorf("llmmgr: read community bundle signature %s: %w", sig, err))
	}

	st := bench.NewCommunityStore(app.Paths)
	imported, err := st.ImportVerified(ctx, keys, rawBundle, rawSig, time.Now())
	if err != nil {
		return fail(app, err)
	}

	if *asJSON {
		if err := writeJSON(app.Stdout, imported); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: imported community benchmark bundle: %d submission(s), published %s, expires %s (protocol %d)\n",
		len(imported.Submissions), imported.PublishedAt, imported.Expires, imported.ProtocolVersion)
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: verified submissions cached in %s\n", st.Path())
	return 0
}

// benchKeyFor assembles the comparability key of one benchmark from the
// resolved workload, normalized options, host snapshot and prompt shape.
func benchKeyFor(w adapters.Workload, options adapters.RuntimeOptions, snap hwdetect.Snapshot, promptTokens, genTokens int, method string) bench.BenchmarkKey {
	return bench.BenchmarkKey{
		ModelSetDigest:      w.ModelSet.SetDigest,
		EngineDigest:        w.Engine.Digest,
		ExecutableSHA256:    w.Engine.ExecutableSHA256,
		ProfileFingerprint:  profiles.Fingerprint(options),
		HardwareFingerprint: bench.HardwareFingerprint(snap),
		DriverVersion:       snap.CUDA.DriverVersion,
		PromptTokens:        promptTokens,
		GenTokens:           genTokens,
		BatchSize:           options.BatchSize,
		ProtocolVersion:     bench.ProtocolVersion,
		Method:              method,
	}
}

// recordMatchesModelQuery reports whether a record matches a bench list
// --model query: a 64-hex value matches the exact set digest, anything
// else is a case-insensitive substring of the model reference.
func recordMatchesModelQuery(rec bench.Record, query string) bool {
	q := strings.ToLower(strings.TrimSpace(query))
	if len(q) == 64 && isLowerHex(q) {
		return strings.EqualFold(rec.Key.ModelSetDigest, q)
	}
	return strings.Contains(strings.ToLower(rec.ModelRef), q)
}

// isLowerHex reports whether s consists solely of lowercase hex digits.
func isLowerHex(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return len(s) > 0
}

// printBenchRecords prints the crisp benchmark table: Model, Engine
// (variant + origin), Profile FP, Hardware FP, Cold Load (ms), TTFT (ms),
// Prefill (tok/s), Gen (tok/s) and Peak RSS (MiB).
func printBenchRecords(app *App, records []bench.Record) {
	_, _ = fmt.Fprintf(app.Stdout, "%-28s %-30s %-12s %-12s %10s %9s %12s %9s %9s\n",
		"MODEL", "ENGINE", "PROFILE FP", "HARDWARE FP", "COLD(ms)", "TTFT(ms)", "PREFILL(t/s)", "GEN(t/s)", "RSS(MiB)")
	for _, rec := range records {
		engine := rec.EngineName
		if rec.EngineVariant != "" {
			engine += " " + rec.EngineVariant
		}
		if rec.EngineOrigin != "" {
			engine += " (" + rec.EngineOrigin + ")"
		}
		_, _ = fmt.Fprintf(app.Stdout, "%-28s %-30s %-12s %-12s %10.1f %9.1f %12.1f %9.1f %9.1f\n",
			truncForTable(rec.ModelRef, 28),
			truncForTable(engine, 30),
			shortDigest(rec.Key.ProfileFingerprint),
			shortDigest(rec.Key.HardwareFingerprint),
			rec.Metrics.ColdLoadMs,
			rec.Metrics.TTFTMs,
			rec.Metrics.PrefillTokensPerSec,
			rec.Metrics.GenTokensPerSec,
			float64(rec.Metrics.PeakRSSBytes)/(1024*1024),
		)
		_, _ = fmt.Fprintf(app.Stdout, "  measured %s · method %s · %d run(s) · key %s\n",
			rec.MeasuredAt, rec.Key.Method, rec.Runs, shortDigest(rec.KeyHash))
	}
}

// truncForTable truncates s to max runes for the fixed-width table.
func truncForTable(s string, max int) string {
	runes := []rune(s)
	if len(runes) <= max {
		return s
	}
	if max <= 1 {
		return string(runes[:max])
	}
	return string(runes[:max-1]) + "…"
}
