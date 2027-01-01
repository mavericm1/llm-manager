package main

import (
	"flag"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/profiles"
)

// runtimeFlags is the shared runtime-option flag set: every command that
// accepts a runtime profile (run, catalog add, profile set) registers the
// same flags so the option surface is identical everywhere (ARCHITECTURE.md
// §3: explicit CLI options win over per-workload and global configuration).
type runtimeFlags struct {
	ctxSize        *int
	threads        *int
	gpuLayers      *optInt
	flashAttention *optBool
	slots          *int
	batch          *int
	kvCacheTypeK   *string
	kvCacheTypeV   *string
	embeddings     *bool
	vision         *bool
	specType       *string
	draftModel     *string
	extraArgs      *stringListFlag
}

// registerRuntimeFlags registers the runtime-option flags on fs and returns
// them. Unset flags map onto the tri-state pointer options: gpu-layers and
// flash-attention stay nil ("engine default") when never passed.
func registerRuntimeFlags(fs *flag.FlagSet) *runtimeFlags {
	f := &runtimeFlags{}
	f.ctxSize = fs.Int("ctx", 0, "context window in tokens (0 = engine default)")
	f.threads = fs.Int("threads", 0, "CPU thread count (0 = engine default)")
	f.gpuLayers = &optInt{}
	fs.Var(f.gpuLayers, "gpu-layers", "GPU layer offload count (-1 = all, 0 = CPU only)")
	f.flashAttention = &optBool{}
	fs.Var(f.flashAttention, "flash-attention", "flash attention: on/off (default: engine)")
	f.slots = fs.Int("slots", 0, "parallel request slots (0 = engine default)")
	f.batch = fs.Int("batch", 0, "logical batch size (0 = engine default)")
	f.kvCacheTypeK = fs.String("kv-cache-type-k", "", "K-cache type (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; \"\" = engine default)")
	f.kvCacheTypeV = fs.String("kv-cache-type-v", "", "V-cache type (same vocabulary as --kv-cache-type-k)")
	f.embeddings = fs.Bool("embeddings", false, "request an embeddings-capable workload")
	f.vision = fs.Bool("vision", false, "request a vision workload (GGUF requires an mmproj member)")
	f.specType = fs.String("spec-type", "", "llama.cpp speculative decoding: "+strings.Join(profiles.SpecTypes[1:], ", "))
	f.draftModel = fs.String("draft-model", "", "absolute draft GGUF path (optional for embedded MTP)")
	f.extraArgs = &stringListFlag{}
	fs.Var(f.extraArgs, "extra-arg", "additional engine argument, appended verbatim (repeatable)")
	return f
}

// options builds the runtime options from the flag values. Flags never
// passed stay unset (0 / "" / nil pointers), so merging a profile underneath
// the CLI layer preserves the profile's explicit values.
func (f *runtimeFlags) options() (adapters.RuntimeOptions, error) {
	args, err := profiles.SpecArgs(*f.extraArgs, *f.specType, *f.draftModel)
	if err != nil {
		return adapters.RuntimeOptions{}, err
	}
	return adapters.RuntimeOptions{
		ContextSize:    *f.ctxSize,
		Threads:        *f.threads,
		GPULayers:      f.gpuLayers.Get(),
		ParallelSlots:  *f.slots,
		BatchSize:      *f.batch,
		FlashAttention: f.flashAttention.Get(),
		KVCacheTypeK:   *f.kvCacheTypeK,
		KVCacheTypeV:   *f.kvCacheTypeV,
		Embeddings:     *f.embeddings,
		Vision:         *f.vision,
		ExtraArgs:      args,
	}, nil
}

// resolveRuntimeOptions merges the named profile (when requested) under the
// explicit CLI flags — the CLI layer always wins (ARCHITECTURE.md §3) — and
// returns the normalized result. An empty profileName means "CLI flags only".
func resolveRuntimeOptions(app *App, profileName string, rt *runtimeFlags) (adapters.RuntimeOptions, error) {
	opts, err := rt.options()
	if err != nil {
		return opts, err
	}
	if name := strings.TrimSpace(profileName); name != "" {
		doc, err := profiles.LoadProfiles(profilesPath(app))
		if err != nil {
			return adapters.RuntimeOptions{}, err
		}
		p, err := profiles.Get(doc, name)
		if err != nil {
			return adapters.RuntimeOptions{}, err
		}
		opts = profiles.MergeOptions(p.Options, opts)
	}
	return profiles.NormalizeOptions(opts)
}

// runtimeFlagNames lists every flag registerRuntimeFlags registers, plus
// the --profile flag. runtimeIntentPresent uses it to detect whether the
// user expressed any runtime-profile intent on the command line.
var runtimeFlagNames = []string{
	"ctx", "threads", "gpu-layers", "flash-attention", "slots", "batch",
	"kv-cache-type-k", "kv-cache-type-v", "embeddings", "vision", "extra-arg", "spec-type", "draft-model",
	"profile",
}

// runtimeIntentPresent reports whether any runtime-profile flag (the shared
// runtime flags or --profile) was actually set on fs. flag.Visit only
// visits flags that were set, so this distinguishes "user passed --ctx 0"
// from "flag never mentioned".
func runtimeIntentPresent(fs *flag.FlagSet) bool {
	present := false
	fs.Visit(func(f *flag.Flag) {
		for _, n := range runtimeFlagNames {
			if f.Name == n {
				present = true
				return
			}
		}
	})
	return present
}

// profileHelpText is the structured `llmmgr profile --help` usage printed
// to stdout (exit 0).
const profileHelpText = `llmmgr profile — manage named runtime profiles (profiles.toml)

Usage:
  llmmgr profile <subcommand> [options]

Subcommands:
  list               List the configured profiles
  show               Show one full profile record with its fingerprint
  set                Create or replace one profile (REPLACE semantics)
  rm                 Remove one profile

Run "llmmgr profile <subcommand> --help" for subcommand-specific options.
`

// profileCommand implements `llmmgr profile <list|show|set|rm>`: named
// runtime profiles persisted in profiles.toml beside config.toml and
// aliases.toml (ARCHITECTURE.md §4 "Three independent documents" item 3:
// the runtime profile — context size, GPU layer offload, KV-cache
// quantization, flash attention — is how a workload runs, and 2A persists
// workload options plus capability checks as a normalized fingerprint).
func profileCommand(app *App, args []string) int {
	if parentHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, profileHelpText)
		return 0
	}
	if len(args) == 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr profile: a subcommand is required (list, show, set, rm)")
		return 2
	}
	switch args[0] {
	case "list":
		return profileListCommand(app, args[1:])
	case "show":
		return profileShowCommand(app, args[1:])
	case "set":
		return profileSetCommand(app, args[1:])
	case "rm":
		return profileRmCommand(app, args[1:])
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr profile: unknown subcommand %q\n", args[0])
		return 2
	}
}

// profilesPath returns the profiles.toml path for the app's config home.
func profilesPath(app *App) string {
	return profiles.DefaultPath(app.Paths.ConfigHome())
}

// profileListCommand implements `llmmgr profile list [--json]`.
func profileListCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("profile list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the profiles as a JSON array")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr profile list [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	doc, err := profiles.LoadProfiles(profilesPath(app))
	if err != nil {
		return fail(app, err)
	}
	list := profiles.List(doc)
	if *asJSON {
		if err := writeJSON(app.Stdout, list); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(list) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no profiles configured (use 'llmmgr profile set <name> --ctx 8192 ...')")
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%-20s %-16s %s\n", "NAME", "FINGERPRINT", "UPDATED")
	for _, p := range list {
		_, _ = fmt.Fprintf(app.Stdout, "%-20s %-16s %s\n",
			p.Name, shortDigest(profiles.Fingerprint(p.Options)), orDash(p.UpdatedAt))
		if p.Description != "" {
			_, _ = fmt.Fprintf(app.Stdout, "%-20s %s\n", "", p.Description)
		}
	}
	return 0
}

// profileShowCommand implements `llmmgr profile show <name>`: the full
// profile record including the normalized fingerprint.
func profileShowCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("profile show", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr profile show <name>\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr profile show: exactly one profile name is required")
		fs.Usage()
		return 2
	}
	name := fs.Arg(0)
	doc, err := profiles.LoadProfiles(profilesPath(app))
	if err != nil {
		return fail(app, err)
	}
	p, err := profiles.Get(doc, name)
	if err != nil {
		return fail(app, err)
	}
	_, _ = fmt.Fprintf(app.Stdout, "name:        %s\n", p.Name)
	_, _ = fmt.Fprintf(app.Stdout, "fingerprint: %s\n", profiles.Fingerprint(p.Options))
	if p.Description != "" {
		_, _ = fmt.Fprintf(app.Stdout, "description: %s\n", p.Description)
	}
	if p.UpdatedAt != "" {
		_, _ = fmt.Fprintf(app.Stdout, "updated:     %s\n", p.UpdatedAt)
	}
	_, _ = fmt.Fprintln(app.Stdout, "options:")
	printRuntimeOptions(app, p.Options)
	return 0
}

// profileSetCommand implements `llmmgr profile set <name> [options]`:
// REPLACE semantics — the whole profile is rebuilt from the flag set, so
// flags not passed reset to engine defaults (a set never silently merges
// the previous record).
func profileSetCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("profile set", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	description := fs.String("description", "", "human-readable profile description")
	rt := registerRuntimeFlags(fs)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr profile set <name> [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr profile set: exactly one profile name is required")
		fs.Usage()
		return 2
	}
	name := fs.Arg(0)
	if err := profiles.ValidateName(name); err != nil {
		return fail(app, err)
	}
	path := profilesPath(app)
	doc, err := profiles.LoadProfiles(path)
	if err != nil {
		return fail(app, err)
	}
	opts, err := rt.options()
	if err != nil {
		return fail(app, err)
	}
	err = profiles.Set(doc, profiles.Profile{
		Name:        name,
		Description: strings.TrimSpace(*description),
		Options:     opts,
	})
	if err != nil {
		return fail(app, err)
	}
	if err := profiles.SaveProfiles(path, doc); err != nil {
		return fail(app, err)
	}
	p, _ := profiles.Get(doc, name)
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: profile %s saved (fingerprint %s)\n", name, profiles.Fingerprint(p.Options))
	return 0
}

// profileRmCommand implements `llmmgr profile rm <name>`.
func profileRmCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("profile rm", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr profile rm <name>\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr profile rm: exactly one profile name is required")
		fs.Usage()
		return 2
	}
	name := fs.Arg(0)
	path := profilesPath(app)
	doc, err := profiles.LoadProfiles(path)
	if err != nil {
		return fail(app, err)
	}
	if err := profiles.Delete(doc, name); err != nil {
		return fail(app, err)
	}
	if err := profiles.SaveProfiles(path, doc); err != nil {
		return fail(app, err)
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: removed profile %s\n", name)
	return 0
}

// printRuntimeOptions prints one option record in the canonical shape,
// marking unset values so the tri-state semantics stay visible.
func printRuntimeOptions(app *App, opts adapters.RuntimeOptions) {
	line := func(key, value string) {
		_, _ = fmt.Fprintf(app.Stdout, "  %-16s %s\n", key, value)
	}
	line("context_size", orZero(opts.ContextSize))
	line("threads", orZero(opts.Threads))
	if opts.GPULayers == nil {
		line("gpu_layers", "-")
	} else {
		line("gpu_layers", fmt.Sprintf("%d", *opts.GPULayers))
	}
	line("parallel_slots", orZero(opts.ParallelSlots))
	line("batch_size", orZero(opts.BatchSize))
	switch {
	case opts.FlashAttention == nil:
		line("flash_attention", "-")
	case *opts.FlashAttention:
		line("flash_attention", "true")
	default:
		line("flash_attention", "false")
	}
	line("kv_cache_type_k", orDash(opts.KVCacheTypeK))
	line("kv_cache_type_v", orDash(opts.KVCacheTypeV))
	line("embeddings", fmt.Sprintf("%t", opts.Embeddings))
	line("vision", fmt.Sprintf("%t", opts.Vision))
	if len(opts.ExtraArgs) == 0 {
		line("extra_args", "-")
	} else {
		line("extra_args", strings.Join(opts.ExtraArgs, " "))
	}
}

// orZero renders an integer option, marking 0 ("engine default").
func orZero(n int) string {
	if n == 0 {
		return "-"
	}
	return fmt.Sprintf("%d", n)
}
