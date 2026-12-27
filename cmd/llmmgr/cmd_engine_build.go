package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/store"
)

// engineBuildJSON is the machine-readable row of `engine build --json`.
type engineBuildJSON struct {
	Name             string `json:"name"`
	Variant          string `json:"variant"`
	Version          string `json:"version"`
	Digest           string `json:"digest"`
	Origin           string `json:"origin"`
	ExecutableSHA256 string `json:"executable_sha256"`
	InstallDir       string `json:"install_dir"`
	LocallyOptimized bool   `json:"locally_optimized"`
	Activated        bool   `json:"activated"`
}

// engineBuildCommand implements `llmmgr engine build` (ARCHITECTURE.md §2:
// "engine build wraps the repository build entrypoint in that phase"; §11
// phase 2, 2B: locally identified package with provenance, distinct from
// signed releases). Two modes:
//
//   - Mode A (--staged-dir <dir>): directly ingest an already-staged 0C
//     build directory (recipe-schema.md §10) via InstallLocalBuild,
//     validating digests and provenance.
//   - Mode B (<recipe.toml>): resolve scripts/build-engine.sh under
//     --repo-root (default $LLMMGR_REPO_ROOT or "."), run it with explicit
//     argv (NEVER through a shell) targeting a fresh temp --out-dir, stream
//     its output to the user (stderr when --json keeps stdout machine-
//     readable), locate the staged package it produced, ingest it via
//     InstallLocalBuild, and remove the temp output dir on exit.
func engineBuildCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine build", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	stagedDir := fs.String("staged-dir", "", "ingest an already-staged build directory (recipe-schema.md §10) instead of building from a recipe")
	repoRoot := fs.String("repo-root", "", "repository root containing scripts/build-engine.sh (default: $LLMMGR_REPO_ROOT or \".\")")
	sourceDir := fs.String("source-dir", "", "use this local git checkout as the pinned source (recipe builds only)")
	prebuiltFile := fs.String("prebuilt-file", "", "use this local file as the prebuilt upstream asset (prebuilt recipes only)")
	activate := fs.Bool("activate", false, "promote the new build to its family's active pointer")
	force := fs.Bool("force", false, "activate even when the family is pinned to another digest")
	asJSON := fs.Bool("json", false, "print the build result as JSON (build output is streamed to stderr)")
	fs.Usage = func() {
		_, _ = fmt.Fprint(app.Stderr, `usage: llmmgr engine build [<recipe.toml>] [options]

Build an engine package from a Recipe Schema v1 recipe (or ingest an
already-staged build directory) and install it as a local-build:

  llmmgr engine build recipes/llama.cpp/cpu-avx2.toml
  llmmgr engine build --staged-dir build/out/llama.cpp/cpu-avx2/b13449-r1

The build runs scripts/build-engine.sh with explicit arguments (never a
shell); the staged package is verified, installed under
engines/<name>/<variant>/<version>/<local-digest>/ with origin
"local-build", and the temp build output is removed.

options:
`)
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}

	staged := strings.TrimSpace(*stagedDir)
	if staged != "" {
		// Mode A: ingest an existing staged directory.
		if fs.NArg() != 0 {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine build: --staged-dir ingests an existing staged directory; no recipe argument is accepted")
			fs.Usage()
			return 2
		}
		if strings.TrimSpace(*repoRoot) != "" || strings.TrimSpace(*sourceDir) != "" || strings.TrimSpace(*prebuiltFile) != "" {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine build: --repo-root, --source-dir and --prebuilt-file are only valid with a recipe build (not with --staged-dir)")
			fs.Usage()
			return 2
		}
	} else if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine build: exactly one <recipe.toml> is required (or pass --staged-dir <dir>)")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}

	opts := installer.LocalBuildOptions{Activate: *activate, Force: *force}

	if staged != "" {
		abs, aerr := filepath.Abs(staged)
		if aerr != nil {
			return fail(app, aerr)
		}
		install, ierr := inst.InstallLocalBuild(ctx, abs, opts)
		if ierr != nil {
			return fail(app, fmt.Errorf("install local build: %w", ierr))
		}
		return reportLocalBuild(app, ctx, install, *asJSON)
	}

	// Mode B: run the repository build entrypoint.
	recipeArg := fs.Arg(0)
	recipePath, err := filepath.Abs(recipeArg)
	if err != nil {
		return fail(app, err)
	}
	rst, err := os.Stat(recipePath)
	if err != nil {
		return fail(app, fmt.Errorf("recipe %s: %w", recipeArg, err))
	}
	if !rst.Mode().IsRegular() {
		return fail(app, fmt.Errorf("recipe %s is not a regular file", recipeArg))
	}

	root := strings.TrimSpace(*repoRoot)
	if root == "" {
		root = strings.TrimSpace(os.Getenv("LLMMGR_REPO_ROOT"))
	}
	if root == "" {
		root = "."
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return fail(app, err)
	}
	scriptPath := filepath.Join(absRoot, "scripts", "build-engine.sh")
	sst, err := os.Stat(scriptPath)
	if err != nil {
		return fail(app, fmt.Errorf("build entrypoint %s: %w", scriptPath, err))
	}
	if !sst.Mode().IsRegular() {
		return fail(app, fmt.Errorf("build entrypoint %s is not a regular file", scriptPath))
	}
	if sst.Mode().Perm()&0o111 == 0 {
		return fail(app, fmt.Errorf("build entrypoint %s is not executable", scriptPath))
	}

	// Fresh temp output root, removed on exit (the package is ingested into
	// the immutable install dir before cleanup).
	outDir, err := os.MkdirTemp("", "llmmgr-engine-build-")
	if err != nil {
		return fail(app, fmt.Errorf("create build output dir: %w", err))
	}
	defer func() { _ = os.RemoveAll(outDir) }()

	scriptArgs := []string{recipePath, "--out-dir", outDir}
	if *sourceDir != "" {
		sd, serr := filepath.Abs(*sourceDir)
		if serr != nil {
			return fail(app, serr)
		}
		dst, serr := os.Stat(sd)
		if serr != nil {
			return fail(app, fmt.Errorf("--source-dir %s: %w", *sourceDir, serr))
		}
		if !dst.IsDir() {
			return fail(app, fmt.Errorf("--source-dir %s is not a directory", *sourceDir))
		}
		scriptArgs = append(scriptArgs, "--source-dir", sd)
	}
	if *prebuiltFile != "" {
		pf, perr := filepath.Abs(*prebuiltFile)
		if perr != nil {
			return fail(app, perr)
		}
		pst, perr := os.Stat(pf)
		if perr != nil {
			return fail(app, fmt.Errorf("--prebuilt-file %s: %w", *prebuiltFile, perr))
		}
		if !pst.Mode().IsRegular() {
			return fail(app, fmt.Errorf("--prebuilt-file %s is not a regular file", *prebuiltFile))
		}
		scriptArgs = append(scriptArgs, "--prebuilt-file", pf)
	}

	// exec.CommandContext with individual validated arguments — never a
	// shell (AGENTGUIDE.md §4). The build output is streamed to the user;
	// with --json the stdout stream stays machine-readable, so the build
	// output goes to stderr instead.
	cmd := exec.CommandContext(ctx, scriptPath, scriptArgs...)
	if *asJSON {
		cmd.Stdout = app.Stderr
		cmd.Stderr = app.Stderr
	} else {
		cmd.Stdout = app.Stdout
		cmd.Stderr = app.Stderr
	}
	if err := cmd.Run(); err != nil {
		return fail(app, fmt.Errorf("scripts/build-engine.sh failed: %w", err))
	}

	stagedPath, err := findStagedPackage(outDir)
	if err != nil {
		return fail(app, err)
	}
	install, err := inst.InstallLocalBuild(ctx, stagedPath, opts)
	if err != nil {
		return fail(app, fmt.Errorf("install local build: %w", err))
	}
	return reportLocalBuild(app, ctx, install, *asJSON)
}

// findStagedPackage locates the single staged package directory under the
// build output root: the directory containing manifest.unsigned.json
// (recipe-schema.md §10). In-flight ".staging-*" directories are skipped.
func findStagedPackage(outDir string) (string, error) {
	var found []string
	err := filepath.WalkDir(outDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if path != outDir && strings.HasPrefix(d.Name(), ".staging-") {
				return fs.SkipDir
			}
			return nil
		}
		if d.Name() == "manifest.unsigned.json" {
			found = append(found, filepath.Dir(path))
		}
		return nil
	})
	if err != nil {
		return "", fmt.Errorf("locate staged package under %s: %w", outDir, err)
	}
	switch len(found) {
	case 0:
		return "", errors.New("scripts/build-engine.sh completed but produced no staged package under its output directory")
	case 1:
		return found[0], nil
	default:
		return "", fmt.Errorf("scripts/build-engine.sh produced %d staged packages under %s; expected exactly one", len(found), outDir)
	}
}

// reportLocalBuild prints (or JSON-prints) the result of a local-build
// ingestion: the immutable install identity, the locally-optimized
// distinction and the activation status.
func reportLocalBuild(app *App, ctx context.Context, install store.EngineInstall, asJSON bool) int {
	activated := false
	doc, err := app.Stores().EngineInventory().Read(ctx)
	if err == nil {
		if ptr, ok := doc.Pointers[install.Name+"/"+install.Variant]; ok {
			activated = ptr.ActiveDigest == install.Digest
		}
	}
	locallyOptimized := false
	if prov, perr := installer.ReadLocalBuildProvenance(install.InstallDir); perr == nil {
		locallyOptimized = prov.LocallyOptimized
	}
	if asJSON {
		if err := writeJSON(app.Stdout, engineBuildJSON{
			Name:             install.Name,
			Variant:          install.Variant,
			Version:          install.Version,
			Digest:           install.Digest,
			Origin:           install.Origin,
			ExecutableSHA256: install.ExecutableSHA256,
			InstallDir:       install.InstallDir,
			LocallyOptimized: locallyOptimized,
			Activated:        activated,
		}); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: installed local build %s %s %s (origin local-build, digest %s)\n",
		install.Name, install.Variant, install.Version, shortDigest(install.Digest))
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr:   install dir: %s\n", install.InstallDir)
	if locallyOptimized {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   locally optimized build (native tuning recorded; distinct from portable builds)")
	}
	if activated {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   active")
	} else {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   staged (not active; the family's active digest is unchanged)")
	}
	return 0
}
