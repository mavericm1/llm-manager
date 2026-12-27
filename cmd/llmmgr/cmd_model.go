package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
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
	ggufFile := fs.String("gguf-file", "", "exact repository path to a GGUF weight or shard when several sets share a quant")
	skip := fs.Bool("no-companions", false, "skip the interactive offer of optional companion files")
	only := fs.Bool("companions-only", false, "download selected companions without weights or model registration")
	var companions stringListFlag
	fs.Var(&companions, "companion", "optional companion: all, or repeat with dflash, mtp, lora, imatrix, config, params, template or an exact path")
	includeVision := fs.Bool("include-vision", false, "include the vision projector (mmproj) member")
	mmproj := fs.String("mmproj", "", "projector disambiguator when the repository has several")
	refresh := fs.Bool("refresh", false, "force the full pipeline even when a pinned set is already on disk")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr pull [options] <model-ref>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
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
	var files []string
	warnedPLE := false
	opts := modelstore.PullOptions{
		Companions:     companions,
		CompanionsOnly: *only,
		GGUFFile:       *ggufFile,
		Quant:          *quant,
		IncludeVision:  *includeVision,
		MMProjSelector: *mmproj,
		Refresh:        *refresh,
		OnProgress: func(progress modelstore.PullProgress) {
			if len(companions) > 0 && progress.Phase == modelstore.PullPhaseChecking && aliases.CompanionKind(progress.RelativePath) != "" {
				files = append(files, progress.DestPath)
			}
			if !warnedPLE && aliases.IsPLETable(progress.RelativePath) {
				_, _ = fmt.Fprintln(app.Stderr, "llmmgr:", aliases.PLETableWarning)
				warnedPLE = true
			}
			app.pullProgress(progress)
		},
	}
	if *skip && (len(companions) > 0 || *only) {
		return fail(app, fmt.Errorf("--no-companions conflicts with companion selection"))
	}
	if stdin, ok := app.Stdin.(*os.File); ok && !*skip && len(companions) == 0 && isTerminal(stdin) && isTerminal(app.Stderr) {
		opts.Preview, err = models.PreviewPull(ctx, fs.Arg(0), opts)
		if err != nil {
			return fail(app, err)
		}
		if opts.Preview != nil && len(opts.Preview.Companions) > 0 {
			if opts.Preview.CompanionsOnly {
				opts.CompanionsOnly = true
			}
			companions, err = promptCompanions(app, opts.Preview.Companions)
			if err != nil {
				return fail(app, err)
			}
			if opts.CompanionsOnly && len(companions) == 0 {
				return 0
			}
			opts.Companions = companions
		}
	}
	set, err := models.Pull(ctx, fs.Arg(0), opts)
	if err != nil {
		return fail(app, fmt.Errorf("pull %s: %w", fs.Arg(0), err))
	}
	for _, file := range files {
		_, _ = fmt.Fprintln(app.Stdout, "companion:", file)
	}
	if opts.CompanionsOnly {
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pulled %s (%d member(s), digest %s)\n",
		modelDisplayID(set), len(set.Members), shortDigest(set.SetDigest))
	return 0
}

func promptCompanions(app *App, files []aliases.FileSummary) ([]string, error) {
	var total int64
	_, _ = fmt.Fprintln(app.Stderr, "Optional companion files:")
	for i, file := range files {
		total += file.Size
		_, _ = fmt.Fprintf(app.Stderr, "  %d. %s  %s  (%s)\n", i+1, aliases.CompanionKind(file.RelativePath), file.RelativePath, humanBytes(file.Size))
	}
	input := bufio.NewScanner(app.Stdin)
	for {
		_, _ = fmt.Fprintf(app.Stderr, "Choose file numbers (e.g. 1 3), all (%s), or Enter to skip: ", humanBytes(total))
		if !input.Scan() {
			if err := input.Err(); err != nil {
				return nil, err
			}
			return nil, nil
		}
		if strings.EqualFold(strings.TrimSpace(input.Text()), "all") {
			selected := make([]string, len(files))
			for i, file := range files {
				selected[i] = file.RelativePath
			}
			return selected, nil
		}
		seen := map[int]bool{}
		var selected []string
		valid := true
		for _, token := range strings.Fields(strings.ReplaceAll(input.Text(), ",", " ")) {
			n, err := strconv.Atoi(token)
			if err != nil || n < 1 || n > len(files) {
				valid = false
				break
			}
			if !seen[n] {
				selected = append(selected, files[n-1].RelativePath)
				seen[n] = true
			}
		}
		if valid {
			return selected, nil
		}
		_, _ = fmt.Fprintln(app.Stderr, "Invalid selection. Choose file numbers or type all.")
	}
}

// importCommand implements `llmmgr import <file.gguf|dir>` (ARCHITECTURE.md
// §2/§3): register a local GGUF or safetensors snapshot directory in the
// reserved local namespace by managed copy or managed symlink (the
// default). Both --copy and --symlink at once is a contradiction and is
// rejected. A directory source imports as a safetensors snapshot set
// (workstream 3A/3B, ARCHITECTURE.md §3): the frozen modelstore contract
// requires a root config.json, a tokenizer file and sharded or single
// safetensors weights inside it.
//
// `llmmgr import --scan <dir>` instead scans <dir> recursively for GGUF
// and safetensors models (split shards auto-discovered, mmproj companions
// auto-paired) and imports every discovered set; --dry-run prints the
// discovered table without touching any store, --catalog additionally
// registers every imported set as a router-exposed catalog entry and
// --json prints structured output (progress strictly on stderr).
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
	scanMode := fs.Bool("scan", false, "scan <dir> recursively for GGUF & safetensors models instead of importing a single file/snapshot")
	dryRun := fs.Bool("dry-run", false, "with --scan: print the discovered models without hashing or modifying any store")
	catalogReg := fs.Bool("catalog", false, "also register each imported set as a router-exposed catalog entry (downloadableModels.json)")
	asJSON := fs.Bool("json", false, "print structured JSON output (progress goes to stderr)")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr import [options] <file.gguf|snapshot-dir>\n"+
			"       llmmgr import --scan [options] <dir>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if *copyMode && *symlink {
		return fail(app, fmt.Errorf("choose either --copy or --symlink, not both"))
	}
	if *dryRun && !*scanMode {
		return fail(app, fmt.Errorf("--dry-run requires --scan"))
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr import: exactly one source file or snapshot directory is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	if *scanMode {
		// Scan mode: the per-set options (--name/--quant/--alias/--mmproj)
		// belong to single imports and are rejected rather than dropped.
		if *mmproj != "" || *name != "" || *quant != "" || len(*alias) > 0 {
			return fail(app, fmt.Errorf("--scan derives name, quant, alias and mmproj per discovered model; --name/--quant/--alias/--mmproj do not apply"))
		}
		return scanImportCommand(app, ctx, fs.Arg(0), scanImportOptions{
			Copy:    *copyMode,
			Catalog: *catalogReg,
			JSON:    *asJSON,
			DryRun:  *dryRun,
		})
	}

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
		return fail(app, fmt.Errorf("import %s: %s", src, importErrorMessage(err)))
	}
	mode := "symlink"
	if *copyMode {
		mode = "copy"
	}
	kind := "GGUF"
	if isDir {
		kind = "snapshot"
	}
	catalogID := ""
	if *catalogReg {
		catalogID = set.Repo
		if len(*alias) > 0 && strings.TrimSpace((*alias)[0]) != "" {
			catalogID = strings.TrimSpace((*alias)[0])
		}
		if cerr := registerCatalogEntryForSet(app, ctx, catalogID, set); cerr != nil {
			return fail(app, cerr)
		}
	}
	if *asJSON {
		out := struct {
			Kind      string         `json:"kind"`
			Mode      string         `json:"mode"`
			CatalogID string         `json:"catalog_id,omitempty"`
			Set       store.ModelSet `json:"set"`
		}{
			Kind:      kind,
			Mode:      mode,
			CatalogID: catalogID,
			Set:       set,
		}
		if err := writeJSON(app.Stdout, out); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: imported %s %s (%s mode, %d member(s), digest %s)\n",
		kind, modelDisplayID(set), mode, len(set.Members), shortDigest(set.SetDigest))
	return 0
}

func importErrorMessage(err error) string {
	var space *download.DiskSpaceError
	if errors.As(err, &space) {
		return fmt.Sprintf("insufficient disk space in %q. This file needs %s more (%s required, %s available). Free space or use --symlink if the source will stay in place.",
			space.Path, formatBytes(space.Required-space.Available), formatBytes(space.Required), formatBytes(space.Available))
	}
	return err.Error()
}

// scanImportOptions configures one `llmmgr import --scan` run.
type scanImportOptions struct {
	Copy    bool
	Catalog bool
	JSON    bool
	DryRun  bool
}

// scanImportResult is one candidate's outcome in the --json report.
type scanImportResult struct {
	Alias  string `json:"alias"`
	Path   string `json:"path"`
	Status string `json:"status"` // imported | already-present | failed
	Digest string `json:"digest,omitempty"`
	Error  string `json:"error,omitempty"`
}

// scanImportCommand implements `llmmgr import --scan <dir>`: discover
// every importable model set under <dir> and import each one (or, with
// --dry-run, print the discovered table without touching any store).
func scanImportCommand(app *App, ctx context.Context, dir string, opts scanImportOptions) int {
	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}
	scan, serr := modelstore.ScanDirectory(dir)
	if serr != nil {
		return fail(app, fmt.Errorf("scan %s: %w", dir, serr))
	}

	if opts.DryRun {
		if opts.JSON {
			if werr := writeJSON(app.Stdout, scan); werr != nil {
				return fail(app, werr)
			}
			return 0
		}
		printScanTable(app, scan)
		return 0
	}

	// Real scan import: sets already published are detected via the
	// inventory snapshot taken before the first import.
	existingDigests := map[string]bool{}
	if doc, rerr := app.Stores().ModelInventory().Read(ctx); rerr == nil {
		for dg := range doc.Sets {
			existingDigests[dg] = true
		}
	}
	results := make([]scanImportResult, 0, len(scan.Candidates))
	imported, present, failed := 0, 0, 0
	for i, c := range scan.Candidates {
		_, _ = fmt.Fprintf(app.Stderr, "[%d/%d] importing %s (%s) ...\n",
			i+1, len(scan.Candidates), c.Alias, humanBytes(c.TotalBytes))
		var set store.ModelSet
		var ierr error
		if c.Format == aliases.FormatSafetensors {
			// Snapshot directories import from their directory; the
			// quant defaults to "safetensors" inside the store.
			set, ierr = models.ImportSnapshotDir(ctx, filepath.Dir(c.PrimaryPath), modelstore.ImportOptions{
				Name:    c.Alias,
				Copy:    opts.Copy,
				Aliases: []string{c.Alias},
			})
		} else {
			set, ierr = models.Import(ctx, c.PrimaryPath, modelstore.ImportOptions{
				Name:       c.Alias,
				Quant:      c.Quant,
				MMProjPath: c.MMProjPath,
				Copy:       opts.Copy,
				Aliases:    []string{c.Alias},
			})
		}
		if ierr != nil {
			failed++
			results = append(results, scanImportResult{Alias: c.Alias, Path: c.PrimaryPath, Status: "failed", Error: importErrorMessage(ierr)})
			continue
		}
		alreadyPresent := existingDigests[set.SetDigest]
		existingDigests[set.SetDigest] = true
		if opts.Catalog {
			if cerr := registerCatalogEntryForSet(app, ctx, c.Alias, set); cerr != nil {
				failed++
				results = append(results, scanImportResult{Alias: c.Alias, Path: c.PrimaryPath, Status: "failed", Digest: set.SetDigest,
					Error: fmt.Sprintf("imported but catalog registration failed: %v", cerr)})
				continue
			}
		}
		status := "imported"
		if alreadyPresent {
			status = "already-present"
			present++
		} else {
			imported++
		}
		results = append(results, scanImportResult{Alias: c.Alias, Path: c.PrimaryPath, Status: status, Digest: set.SetDigest})
	}

	summary := fmt.Sprintf("imported %d, already-present %d, failed %d", imported, present, failed)
	if opts.JSON {
		report := struct {
			Imported       int                `json:"imported"`
			AlreadyPresent int                `json:"already_present"`
			Failed         int                `json:"failed"`
			Results        []scanImportResult `json:"results"`
		}{imported, present, failed, results}
		if werr := writeJSON(app.Stdout, report); werr != nil {
			return fail(app, werr)
		}
	} else {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: scan import: %s\n", summary)
	}
	if failed > 0 {
		return 1
	}
	return 0
}

// registerCatalogEntryForSet registers one imported set as a
// router-exposed catalog entry (downloadableModels.json): id = alias,
// hf_ref = the set's canonical source ("local:<repo>@<rev>"), lowercase
// quant, engine_policy "auto", router_exposed = true — so `llmmgr serve`
// can serve it immediately.
func registerCatalogEntryForSet(app *App, ctx context.Context, id string, set store.ModelSet) error {
	if strings.TrimSpace(id) == "" {
		return fmt.Errorf("catalog registration: empty id for set %s", shortDigest(set.SetDigest))
	}
	return app.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		d.Models[id] = store.DownloadableModel{
			ID:            id,
			HFRef:         set.Source,
			Quant:         strings.ToLower(set.Quant),
			EnginePolicy:  "auto",
			RouterExposed: true,
			UpdatedAt:     time.Now().UTC().Format(time.RFC3339),
		}
		return nil
	})
}

// printScanTable prints the dry-run discovery table (ALIAS, QUANT, SHARDS,
// MMPROJ, SIZE, PATH) plus the skipped-file summary.
func printScanTable(app *App, scan modelstore.ScanResult) {
	if len(scan.Candidates) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no importable models found")
	} else {
		_, _ = fmt.Fprintf(app.Stdout, "%-24s %-10s %-7s %-24s %-10s %s\n",
			"ALIAS", "QUANT", "SHARDS", "MMPROJ", "SIZE", "PATH")
		for _, c := range scan.Candidates {
			mmproj := "-"
			if c.MMProjPath != "" {
				mmproj = filepath.Base(c.MMProjPath)
			}
			quant := c.Quant
			if quant == "" {
				quant = "-"
			}
			_, _ = fmt.Fprintf(app.Stdout, "%-24s %-10s %-7d %-24s %-10s %s\n",
				c.Alias, quant, len(c.ShardPaths), mmproj, humanBytes(c.TotalBytes), c.PrimaryPath)
		}
	}
	if len(scan.Skipped) > 0 {
		_, _ = fmt.Fprintf(app.Stdout, "\nskipped %d file(s):\n", len(scan.Skipped))
		for _, s := range scan.Skipped {
			_, _ = fmt.Fprintf(app.Stdout, "  %s — %s\n", s.Path, s.Reason)
		}
	}
}

// listCommand implements `llmmgr list`: every local model set with its
// identity, quantization, member count, origin and last-used time.
func listCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the model sets as a JSON array")
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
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
		return flagExitCode(err)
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
		_, _ = fmt.Fprintf(app.Stdout, "  %-10s %-40s %10d bytes  %s  [%s]\n",
			m.Role, m.RelativePath, m.Size, m.SHA256, m.Status)
		if m.DefaultLink {
			_, _ = fmt.Fprintln(app.Stdout, "              Managed link remains under the default data directory (outside paths.models_dir).")
		}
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
	dryRun := fs.Bool("dry-run", false, "preview managed bytes, shared files and links without removing anything")
	asJSON := fs.Bool("json", false, "print the removal preview as JSON (requires --dry-run)")
	yes := fs.Bool("yes", false, "skip the confirmation prompt")
	fs.Usage = func() {
		_, _ = fmt.Fprintln(fs.Output(), "usage: llmmgr rm <query> [--dry-run [--json] | --yes]")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 || strings.TrimSpace(fs.Arg(0)) == "" {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr rm: exactly one model query is required")
		fs.Usage()
		return 2
	}
	if (*asJSON && !*dryRun) || (*dryRun && *yes) {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr rm: use --dry-run [--json] or --yes separately")
		return 2
	}
	query := fs.Arg(0)

	ctx, cancel := app.commandContext()
	defer cancel()
	models := modelstore.NewManager(app.Paths, app.Stores(), nil, nil)
	if *dryRun {
		plan, err := models.PreviewRemoval(ctx, query)
		if err != nil {
			return fail(app, err)
		}
		if *asJSON {
			if err := writeJSON(app.Stdout, plan); err != nil {
				return fail(app, err)
			}
		} else {
			_, _ = fmt.Fprintf(app.Stdout, "Removal preview for %s (%s in managed files)\n", shortDigest(plan.SetDigest), formatBytes(plan.ManagedBytes))
			if plan.Active {
				_, _ = fmt.Fprintln(app.Stdout, "Blocked by an active process. Stop the workload before removal.")
			}
			if len(plan.Aliases) > 0 {
				_, _ = fmt.Fprintf(app.Stdout, "Aliases to remove: %s\n", strings.Join(plan.Aliases, ", "))
			}
			for _, file := range plan.Files {
				_, _ = fmt.Fprintf(app.Stdout, "  %-16s %s\n", file.Action, file.RelativePath)
				if file.Action == "keep_default_link" {
					_, _ = fmt.Fprintln(app.Stdout, "    Link remains in the default data directory outside paths.models_dir.")
				}
			}
			_, _ = fmt.Fprintln(app.Stdout, "No changes made. External link targets are kept.")
		}
		return 0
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

	result, err := models.Remove(ctx, set.SetDigest)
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
