package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/llm-manager/llm-manager/internal/modelstore"
	"github.com/llm-manager/llm-manager/internal/store"
)

// pullCommand implements `llmmgr pull <model-ref>` (ARCHITECTURE.md §2):
// download a model without starting it. The full 6-step pull transaction
// (alias expansion, commit pinning, metadata probe, resumable verified
// transfer, publish) lives in 1C/1D/1E; the CLI only reports progress —
// via app.pullProgress, which renders the TTY bar / milestone lines on
// app.Stderr (progress.go) so stdout stays machine-clean.
func pullCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("pull", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	quant := fs.String("quant", "", "quantization override (merged with the reference quant)")
	includeVision := fs.Bool("include-vision", false, "include the vision projector (mmproj) member")
	mmproj := fs.String("mmproj", "", "projector disambiguator when the repository has several")
	refresh := fs.Bool("refresh", false, "force the full pipeline even when a pinned set is already on disk")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr pull [options] <model-ref>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr pull: exactly one model reference is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}
	set, err := models.Pull(ctx, fs.Arg(0), modelstore.PullOptions{
		Quant:          *quant,
		IncludeVision:  *includeVision,
		MMProjSelector: *mmproj,
		Refresh:        *refresh,
		OnProgress:     app.pullProgress,
	})
	if err != nil {
		return fail(app, fmt.Errorf("pull %s: %w", fs.Arg(0), err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pulled %s (%d member(s), digest %s)\n",
		modelDisplayID(set), len(set.Members), shortDigest(set.SetDigest))
	return 0
}

// importCommand implements `llmmgr import <file.gguf|dir>` (ARCHITECTURE.md
// §2/§3): register a local GGUF or safetensors snapshot directory in the
// reserved local namespace by managed copy or managed symlink (the
// default). Both --copy and --symlink at once is a contradiction and is
// rejected. A directory source imports as a safetensors snapshot set
// (workstream 3A/3B, ARCHITECTURE.md §3): the frozen modelstore contract
// requires a root config.json, a tokenizer file and sharded or single
// safetensors weights inside it.
func importCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("import", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	name := fs.String("name", "", "display repo name (default: sanitized filename stem)")
	quant := fs.String("quant", "", "quantization label")
	mmproj := fs.String("mmproj", "", "companion vision projector file to import alongside (GGUF file imports only)")
	alias := &stringListFlag{}
	fs.Var(alias, "alias", "record a user-chosen lookup alias on the set (repeatable)")
	copyMode := fs.Bool("copy", false, "copy the content into the model directory (default: symlink)")
	symlink := fs.Bool("symlink", false, "create a managed symlink to the file (default)")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr import [options] <file.gguf|snapshot-dir>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if *copyMode && *symlink {
		return fail(app, fmt.Errorf("choose either --copy or --symlink, not both"))
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr import: exactly one source file or snapshot directory is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}

	src := fs.Arg(0)
	isDir := false
	if fi, serr := os.Stat(src); serr == nil && fi.IsDir() {
		isDir = true
	}
	var set store.ModelSet
	if isDir {
		// Safetensors snapshot directory import (workstream 3B):
		// --mmproj has no meaning for snapshot sets (vision projectors
		// are GGUF companions) and is rejected rather than dropped.
		if *mmproj != "" {
			return fail(app, fmt.Errorf("--mmproj applies to GGUF file imports only; snapshot directories carry their own members"))
		}
		set, err = models.ImportSnapshotDir(ctx, src, modelstore.ImportOptions{
			Name:    *name,
			Quant:   *quant,
			Copy:    *copyMode,
			Aliases: *alias,
		})
	} else {
		set, err = models.Import(ctx, src, modelstore.ImportOptions{
			Name:       *name,
			Quant:      *quant,
			MMProjPath: *mmproj,
			Copy:       *copyMode,
			Aliases:    *alias,
		})
	}
	if err != nil {
		return fail(app, fmt.Errorf("import %s: %w", src, err))
	}
	mode := "symlink"
	if *copyMode {
		mode = "copy"
	}
	kind := "GGUF"
	if isDir {
		kind = "snapshot"
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: imported %s %s (%s mode, %d member(s), digest %s)\n",
		kind, modelDisplayID(set), mode, len(set.Members), shortDigest(set.SetDigest))
	return 0
}

// listCommand implements `llmmgr list`: every local model set with its
// identity, quantization, member count, origin and last-used time.
func listCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the model sets as a JSON array")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}
	sets, err := models.List(ctx)
	if err != nil {
		return fail(app, err)
	}
	if *asJSON {
		if sets == nil {
			sets = []store.ModelSet{}
		}
		sort.Slice(sets, func(i, j int) bool {
			a, b := sets[i], sets[j]
			if a.Org != b.Org {
				return a.Org < b.Org
			}
			if a.Repo != b.Repo {
				return a.Repo < b.Repo
			}
			return a.Quant < b.Quant
		})
		if err := writeJSON(app.Stdout, sets); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(sets) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no local model sets (use 'llmmgr pull' or 'llmmgr import')")
		return 0
	}
	sort.Slice(sets, func(i, j int) bool {
		a, b := sets[i], sets[j]
		if a.Org != b.Org {
			return a.Org < b.Org
		}
		if a.Repo != b.Repo {
			return a.Repo < b.Repo
		}
		return a.Quant < b.Quant
	})
	_, _ = fmt.Fprintf(app.Stdout, "%-12s %-28s %-8s %-6s %-8s %-15s %s\n",
		"DIGEST", "SOURCE", "QUANT", "FORMAT", "MEMBERS", "ORIGIN", "LAST USED")
	for _, s := range sets {
		_, _ = fmt.Fprintf(app.Stdout, "%-12s %-28s %-8s %-6s %-8d %-15s %s\n",
			shortDigest(s.SetDigest), s.Org+"/"+s.Repo, orDash(s.Quant), orDash(s.Format),
			len(s.Members), s.Origin, orDash(s.LastUsedAt))
	}
	return 0
}

// inspectCommand implements `llmmgr inspect <query>` (ARCHITECTURE.md §2:
// "shows resolved revision, members, hashes, parsed metadata and aliases").
func inspectCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the full inspection report as JSON")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr inspect: exactly one model query is required")
		fs.Usage()
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}
	report, err := models.Inspect(ctx, fs.Arg(0))
	if err != nil {
		return fail(app, err)
	}
	if *asJSON {
		if err := writeJSON(app.Stdout, report); err != nil {
			return fail(app, err)
		}
		return 0
	}
	s := report.Set
	_, _ = fmt.Fprintf(app.Stdout, "set:        %s\n", shortDigest(s.SetDigest))
	_, _ = fmt.Fprintf(app.Stdout, "source:     %s\n", s.Source)
	_, _ = fmt.Fprintf(app.Stdout, "revision:   %s\n", s.Revision)
	_, _ = fmt.Fprintf(app.Stdout, "quant:      %s\n", orDash(s.Quant))
	_, _ = fmt.Fprintf(app.Stdout, "format:     %s\n", orDash(s.Format))
	_, _ = fmt.Fprintf(app.Stdout, "origin:     %s\n", s.Origin)
	_, _ = fmt.Fprintf(app.Stdout, "base dir:   %s\n", report.BaseDir)
	aliases := strings.Join(s.Aliases, ", ")
	if aliases == "" {
		aliases = "-"
	}
	_, _ = fmt.Fprintf(app.Stdout, "aliases:    %s\n", aliases)
	_, _ = fmt.Fprintf(app.Stdout, "created:    %s\n", s.CreatedAt)
	_, _ = fmt.Fprintf(app.Stdout, "last used:  %s\n", orDash(s.LastUsedAt))
	_, _ = fmt.Fprintf(app.Stdout, "lease:      %s\n", yesNo(report.ActiveLease))
	_, _ = fmt.Fprintf(app.Stdout, "metadata:   arch=%s ctx=%d quant=%s layers=%d file_type=%s\n",
		orDash(s.Metadata.Architecture), s.Metadata.ContextLength, orDash(s.Metadata.QuantType),
		s.Metadata.LayerCount, orDash(s.Metadata.FileType))
	_, _ = fmt.Fprintln(app.Stdout, "members:")
	for _, m := range report.Members {
		status := "ok"
		if !m.Exists {
			status = "missing"
		}
		_, _ = fmt.Fprintf(app.Stdout, "  %-10s %-40s %10d bytes  %s  [%s]\n",
			m.Role, m.RelativePath, m.Size, m.SHA256, status)
		if m.SymlinkTarget != "" {
			_, _ = fmt.Fprintf(app.Stdout, "  %s-> %s\n", strings.Repeat(" ", 12), m.SymlinkTarget)
		}
	}
	return 0
}

// rmCommand implements `llmmgr rm <query>`: remove a model set
// lease-safely. Removal is confirmed interactively unless --yes is given.
func rmCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("rm", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	yes := fs.Bool("yes", false, "skip the confirmation prompt")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr rm: exactly one model query is required")
		fs.Usage()
		return 2
	}
	query := fs.Arg(0)

	ctx, cancel := app.commandContext()
	defer cancel()
	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}
	// Resolve first so the confirmation names the exact set.
	set, err := models.Lookup(ctx, query)
	if err != nil {
		return fail(app, err)
	}
	if !*yes {
		_, _ = fmt.Fprintf(app.Stdout, "remove %s (digest %s)? [y/N] ", modelDisplayID(set), shortDigest(set.SetDigest))
		var answer string
		if _, err := fmt.Fscanln(app.Stdin, &answer); err != nil {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr: no confirmation read; pass --yes to remove non-interactively")
			return 1
		}
		if strings.ToLower(strings.TrimSpace(answer)) != "y" && strings.ToLower(strings.TrimSpace(answer)) != "yes" {
			_, _ = fmt.Fprintln(app.Stdout, "llmmgr: aborted")
			return 1
		}
	}

	result, err := models.Remove(ctx, query)
	if err != nil {
		return fail(app, err)
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: removed %s (%s)\n", modelDisplayID(result.Set), shortDigest(result.Set.SetDigest))
	if len(result.RemovedFiles) > 0 {
		_, _ = fmt.Fprintf(app.Stdout, "  removed files: %d\n", len(result.RemovedFiles))
	}
	if len(result.KeptSharedFiles) > 0 {
		_, _ = fmt.Fprintf(app.Stdout, "  kept (shared by other sets): %d\n", len(result.KeptSharedFiles))
	}
	if len(result.PrunedDirs) > 0 {
		_, _ = fmt.Fprintf(app.Stdout, "  pruned directories: %d\n", len(result.PrunedDirs))
	}
	return 0
}

// orDash renders an empty string as a dash for table output.
func orDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "-"
	}
	return s
}

// yesNo renders a boolean as yes/no.
func yesNo(b bool) string {
	if b {
		return "active"
	}
	return "none"
}
