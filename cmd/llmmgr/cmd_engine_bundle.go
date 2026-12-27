package main

import (
	"flag"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/installer"
)

// engineExportJSON is the machine-readable row of `engine export --json`.
type engineExportJSON struct {
	Channel    string   `json:"channel"`
	Snapshot   int      `json:"snapshot"`
	OutputPath string   `json:"output_path"`
	SizeBytes  int64    `json:"size_bytes"`
	Digests    []string `json:"digests"`
}

// engineExportCommand implements
// `llmmgr engine export --output <bundle.tar.zst>` (ARCHITECTURE.md §6:
// "Offline bundles carry the signed snapshot, signatures, exact archives
// and provenance"). The verified snapshot + detached signature are
// re-verified with the identical trust rules before anything is written;
// revoked digests are filtered out and every included archive's exact
// size + SHA-256 is checked against the signed snapshot.
func engineExportCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine export", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	output := fs.String("output", "", "write the signed offline bundle to this path (required)")
	onlyEngine := fs.String("engine", "", "restrict the export to one engine family")
	onlyVariant := fs.String("variant", "", "restrict the export to one variant")
	digest := fs.String("digest", "", "restrict the export to one exact artifact digest")
	var archives stringListFlag
	fs.Var(&archives, "archive", "local verified archive file to include (repeatable); fetched from the registry when omitted")
	snapshot := fs.String("snapshot", "", "snapshot.json path (default: the verified cached snapshot for the channel)")
	sig := fs.String("sig", "", "snapshot.json.minisig path (default: the cached signature for the channel)")
	asJSON := fs.Bool("json", false, "print the export result as JSON")
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr engine export --output <bundle.tar.zst> [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
	if strings.TrimSpace(*output) == "" {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine export: --output <bundle.tar.zst> is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	res, err := inst.ExportBundle(ctx, installer.ExportOptions{
		Channel:       app.ChannelOrDefault(),
		OutputPath:    *output,
		SnapshotPath:  *snapshot,
		SignaturePath: *sig,
		ArchivePaths:  archives,
		EngineFilter:  *onlyEngine,
		VariantFilter: *onlyVariant,
		DigestFilter:  *digest,
	})
	if err != nil {
		return fail(app, fmt.Errorf("export bundle: %w", err))
	}
	if *asJSON {
		if err := writeJSON(app.Stdout, engineExportJSON{
			Channel:    res.Channel,
			Snapshot:   res.Snapshot,
			OutputPath: res.OutputPath,
			SizeBytes:  res.Size,
			Digests:    res.Digests,
		}); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: exported %s bundle: channel %s, snapshot %d, %d archive(s), %d bytes\n",
		res.OutputPath, res.Channel, res.Snapshot, len(res.Digests), res.Size)
	for _, d := range res.Digests {
		_, _ = fmt.Fprintf(app.Stdout, "  %s\n", shortDigest(d))
	}
	return 0
}

// engineImportJSON is the machine-readable row of `engine import --json`.
type engineImportJSON struct {
	Channel   string              `json:"channel"`
	Snapshot  int                 `json:"snapshot"`
	Installed []engineImportedRow `json:"installed"`
}

// engineImportedRow is one installed engine of an import.
type engineImportedRow struct {
	Name    string `json:"name"`
	Variant string `json:"variant"`
	Version string `json:"version"`
	Digest  string `json:"digest"`
}

// engineImportCommand implements
// `llmmgr engine import <bundle.tar.zst>` (ARCHITECTURE.md §6: import uses
// the same expiry, rollback, revocation and integrity checks as online
// installation — with zero network I/O). The bundled snapshot is verified
// with the identical Minisign trust path and every archive is validated
// against it before anything is installed.
func engineImportCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine import", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	activate := fs.Bool("activate", false, "promote each installed engine to its family's active pointer")
	force := fs.Bool("force", false, "activate even when the family is pinned to another digest")
	onlyEngine := fs.String("engine", "", "install only this engine family")
	onlyVariant := fs.String("variant", "", "install only this variant")
	digest := fs.String("digest", "", "install only this exact artifact digest")
	asJSON := fs.Bool("json", false, "print the import result as JSON")
	registryURL, _, pubkeys := applyCommonFlags(fs, app, false)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr engine import <bundle.tar.zst> [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	applyCommonFlagValues(app, registryURL, nil, pubkeys)
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine import: exactly one <bundle.tar.zst> path is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	res, err := inst.ImportBundle(ctx, fs.Arg(0), installer.ImportBundleOptions{
		Activate:      *activate,
		Force:         *force,
		EngineFilter:  *onlyEngine,
		VariantFilter: *onlyVariant,
		DigestFilter:  *digest,
	})
	if err != nil {
		return fail(app, fmt.Errorf("import bundle: %w", err))
	}
	if *asJSON {
		rows := make([]engineImportedRow, 0, len(res.Installed))
		for _, in := range res.Installed {
			rows = append(rows, engineImportedRow{
				Name:    in.Name,
				Variant: in.Variant,
				Version: in.Version,
				Digest:  in.Digest,
			})
		}
		if err := writeJSON(app.Stdout, engineImportJSON{
			Channel:   res.Channel,
			Snapshot:  res.Snapshot,
			Installed: rows,
		}); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: imported bundle: channel %s, snapshot %d, %d engine(s) installed\n",
		res.Channel, res.Snapshot, len(res.Installed))
	for _, in := range res.Installed {
		_, _ = fmt.Fprintf(app.Stdout, "  %s %s %s (digest %s)\n", in.Name, in.Variant, in.Version, shortDigest(in.Digest))
	}
	return 0
}
