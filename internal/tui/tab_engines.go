package tui

// Engines tab: the full `llmmgr engine` surface — list, recipes (mode +
// compat filters, --recipes-dir, knownRecipes sync, HOST COMPAT),
// install (registry, --digest/--force), install-prebuilt (short name or
// recipe file, --activate/--force/--asset/--companion/--no-nixos-patch/
// --recipes-dir), update (--engine/--variant/--force), pin, unpin,
// rollback, prune, build (staged-dir AND recipe Mode B with --repo-root/
// --source-dir/--prebuilt-file), export (--output/--engine/--variant/
// --digest/--archive/--snapshot/--sig), import (bundle + filters) and
// promote.

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/store"
)

// enginesState is the engines tab state.
type enginesState struct {
	// view is 0 = installed engines, 1 = recipes.
	view       int
	installed  []installer.InstalledView
	recipes    []RecipeView
	cursor     int
	modeFilter string // "" | prebuilt | build
	compatOnly bool
	loaded     bool
	recipesDir string
}

// refreshEngines reloads the active view.
func (m *Model) refreshEngines() tea.Cmd {
	if m.engines.view == 0 {
		svc := m.svc
		return m.startJob("engines", func(ctx context.Context, _ jobEmitter) (any, error) {
			return svc.ListInstalledEngines(ctx)
		}, func(value any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("engines: %v", err)
				return nil
			}
			m.engines.installed, _ = value.([]installer.InstalledView)
			m.engines.loaded = true
			if m.engines.cursor >= len(m.engines.installed) {
				m.engines.cursor = max(0, len(m.engines.installed)-1)
			}
			return nil
		})
	}
	return m.refreshRecipes()
}

// refreshRecipes reloads the recipe catalog view.
func (m *Model) refreshRecipes() tea.Cmd {
	svc := m.svc
	mode := m.engines.modeFilter
	dir := m.engines.recipesDir
	return m.startJob("recipes", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ListRecipes(ctx, mode, dir, false)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("recipes: %v", err)
			return nil
		}
		views, _ := value.([]RecipeView)
		if m.engines.compatOnly {
			filtered := views[:0:0]
			for _, v := range views {
				if v.Compatible {
					filtered = append(filtered, v)
				}
			}
			views = filtered
		}
		m.engines.recipes = views
		m.engines.loaded = true
		if m.engines.cursor >= len(views) {
			m.engines.cursor = max(0, len(views)-1)
		}
		return nil
	})
}

// selectedEngine returns the cursor-selected installed engine view.
func (m *Model) selectedEngine() (installer.InstalledView, bool) {
	if m.engines.cursor >= len(m.engines.installed) {
		return installer.InstalledView{}, false
	}
	return m.engines.installed[m.engines.cursor], true
}

// selectedRecipe returns the cursor-selected recipe view.
func (m *Model) selectedRecipe() (RecipeView, bool) {
	if m.engines.cursor >= len(m.engines.recipes) {
		return RecipeView{}, false
	}
	return m.engines.recipes[m.engines.cursor], true
}

// updateEngines routes the engines tab keys.
func (m *Model) updateEngines(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "j", "down":
		m.moveEngineCursor(1)
		return m, nil
	case "k", "up":
		m.moveEngineCursor(-1)
		return m, nil
	case "g":
		m.engines.cursor = 0
		return m, nil
	case "G":
		count := len(m.engines.installed)
		if m.engines.view == 1 {
			count = len(m.engines.recipes)
		}
		if count > 0 {
			m.engines.cursor = count - 1
		}
		return m, nil
	case "v", "[", "]": // switch installed <-> recipes
		m.engines.view = 1 - m.engines.view
		m.engines.cursor = 0
		m.engines.loaded = false
		return m, m.refreshEngines()
	case "U": // update from the signed registry
		return m, m.openUpdateConfirm()
	case "P": // prune
		return m, m.openPruneConfirm()
	case "S": // sync knownRecipes.json
		svc := m.svc
		dir := m.engines.recipesDir
		return m, m.startJob("sync recipes", func(ctx context.Context, _ jobEmitter) (any, error) {
			_, err := svc.ListRecipes(ctx, "", dir, true)
			return nil, err
		}, func(_ any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("sync: %v", err)
				return nil
			}
			m.setStatus("knownRecipes.json synced")
			return nil
		})
	case "r": // refresh
		return m, m.refreshTab()
	}
	if m.engines.view == 0 {
		return m.updateEnginesInstalled(key)
	}
	return m.updateEnginesRecipes(key)
}

// moveEngineCursor moves the selection within the active view.
func (m *Model) moveEngineCursor(delta int) {
	count := len(m.engines.installed)
	if m.engines.view == 1 {
		count = len(m.engines.recipes)
	}
	next := m.engines.cursor + delta
	if next < 0 {
		next = 0
	}
	if next > count-1 {
		next = count - 1
	}
	m.engines.cursor = next
}

// updateEnginesInstalled routes the installed-engine keys.
func (m *Model) updateEnginesInstalled(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	view, ok := m.selectedEngine()
	switch key.String() {
	case "A": // promote / activate
		if !ok {
			m.setStatusErr("no engine selected")
			return m, nil
		}
		svc := m.svc
		digest := view.Install.Digest
		return m, m.startJob("promote", func(ctx context.Context, _ jobEmitter) (any, error) {
			return nil, svc.PromoteEngine(ctx, digest)
		}, func(_ any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("promote: %v", err)
				return nil
			}
			m.setStatus("activated %s", ShortDigest(digest))
			return m.refreshEngines()
		})
	case "D": // deactivate family
		if !ok {
			m.setStatusErr("no engine selected")
			return m, nil
		}
		svc := m.svc
		in := view.Install
		return m, m.startJob("deactivate", func(ctx context.Context, _ jobEmitter) (any, error) {
			return nil, svc.DeactivateEngine(ctx, in.Name, in.Variant)
		}, func(_ any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("deactivate: %v", err)
				return nil
			}
			m.setStatus("deactivated %s/%s", in.Name, in.Variant)
			return m.refreshEngines()
		})
	case "d", "delete", "backspace": // delete installed engine
		if !ok {
			m.setStatusErr("no engine selected")
			return m, nil
		}
		return m, m.openRemoveEngineConfirm(view)
	case "p": // pin
		if !ok {
			m.setStatusErr("no engine selected")
			return m, nil
		}
		svc := m.svc
		in := view.Install
		return m, m.startJob("pin", func(ctx context.Context, _ jobEmitter) (any, error) {
			return nil, svc.PinEngine(ctx, in.Name, in.Variant, in.Digest)
		}, func(_ any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("pin: %v", err)
				return nil
			}
			m.setStatus("pinned %s/%s", in.Name, in.Variant)
			return m.refreshEngines()
		})
	case "u": // unpin the family
		if !ok {
			m.setStatusErr("no engine selected")
			return m, nil
		}
		svc := m.svc
		in := view.Install
		return m, m.startJob("unpin", func(ctx context.Context, _ jobEmitter) (any, error) {
			return nil, svc.UnpinEngine(ctx, in.Name, in.Variant)
		}, func(_ any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("unpin: %v", err)
				return nil
			}
			m.setStatus("unpinned %s/%s", in.Name, in.Variant)
			return m.refreshEngines()
		})
	case "b": // rollback
		if !ok {
			m.setStatusErr("no engine selected")
			return m, nil
		}
		svc := m.svc
		in := view.Install
		return m, m.startJob("rollback", func(ctx context.Context, _ jobEmitter) (any, error) {
			return svc.RollbackEngine(ctx, in.Name, in.Variant)
		}, func(value any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("rollback: %v", err)
				return nil
			}
			digest, _ := value.(string)
			m.setStatus("rolled back %s/%s → %s", in.Name, in.Variant, ShortDigest(digest))
			return m.refreshEngines()
		})
	case "x": // export bundle
		return m, m.openExportForm()
	case "m": // import bundle
		return m, m.openImportBundleForm()
	case "I": // install from the signed registry
		return m, m.openRegistryInstallForm()
	case "B": // build
		return m, m.openBuildForm("")
	}
	return m, nil
}

// updateEnginesRecipes routes the recipe-view keys.
func (m *Model) updateEnginesRecipes(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "m": // cycle mode filter
		modes := []string{"", "prebuilt", "build"}
		i := 0
		for idx, mode := range modes {
			if mode == m.engines.modeFilter {
				i = idx
			}
		}
		m.engines.modeFilter = modes[(i+1)%len(modes)]
		m.setStatus("recipe mode: %s", orDash(m.engines.modeFilter))
		m.engines.cursor = 0
		return m, m.refreshRecipes()
	case "f": // cycle compat filter
		m.engines.compatOnly = !m.engines.compatOnly
		m.setStatus("compat filter: %s", map[bool]string{true: "compatible only", false: "all"}[m.engines.compatOnly])
		m.engines.cursor = 0
		return m, m.refreshRecipes()
	case "enter": // quick install with activation
		return m, m.installSelectedRecipe(true)
	case "i": // install WITHOUT activation (staged)
		return m, m.installSelectedRecipe(false)
	case "a": // install WITH activation
		return m, m.installSelectedRecipe(true)
	case "I": // advanced install-prebuilt form (every flag)
		view, ok := m.selectedRecipe()
		if !ok {
			m.setStatusErr("no recipe selected")
			return m, nil
		}
		return m, m.openPrebuiltForm(view.Entry)
	case "B": // build the selected recipe from its catalog file
		return m, m.openBuildForRecipe()
	case "D": // recipe details viewer
		view, ok := m.selectedRecipe()
		if !ok {
			m.setStatusErr("no recipe selected")
			return m, nil
		}
		return m, m.openModal(newViewerModal("Recipe — "+view.Entry.Key(), formatRecipeDetails(view), m.width, m.height))
	}
	return m, nil
}

// installSelectedRecipe installs the selected PREBUILT recipe (activate
// controls the --activate flag).
func (m *Model) installSelectedRecipe(activate bool) tea.Cmd {
	view, ok := m.selectedRecipe()
	if !ok {
		m.setStatusErr("no recipe selected")
		return nil
	}
	if view.Entry.Mode != ModePrebuilt {
		m.setStatusErr("%s is a mode = \"build\" recipe; build it with B", view.Entry.Key())
		return nil
	}
	return m.installPrebuilt(view.Entry, InstallPrebuiltOpts{Activate: activate, RecipesDir: m.engines.recipesDir})
}

// openBuildForRecipe prefills the build form (Mode B) with the selected
// recipe's catalog file. It prefers a configured recipes-dir, falls back to
// a local ./recipes checkout when present, and otherwise opens the build
// form directly so the user can supply a local <recipe.toml> or --staged-dir.
func (m *Model) openBuildForRecipe() tea.Cmd {
	view, ok := m.selectedRecipe()
	if !ok {
		m.setStatusErr("no recipe selected")
		return nil
	}
	dir := strings.TrimSpace(m.engines.recipesDir)
	if dir != "" {
		return m.openBuildForm(filepath.Join(dir, filepath.FromSlash(view.Entry.VariantPath)))
	}
	if candidate := filepath.Join("recipes", filepath.FromSlash(view.Entry.VariantPath)); candidate != "" {
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			return m.openBuildForm(candidate)
		}
	}
	m.setStatus("embedded recipe %s has no on-disk path — enter a local <recipe.toml> or --staged-dir", view.Entry.Key())
	return m.openBuildForm("")
}

// formatRecipeDetails renders the full recipe record.
func formatRecipeDetails(v RecipeView) string {
	e := v.Entry
	var b strings.Builder
	fmt.Fprintf(&b, "key:         %s\n", e.Key())
	fmt.Fprintf(&b, "mode:        %s\n", e.Mode)
	fmt.Fprintf(&b, "revision:    %d\n", e.Revision)
	fmt.Fprintf(&b, "upstream:    %s @ %s\n", orDash(e.UpstreamVersion), orDash(e.Commit))
	fmt.Fprintf(&b, "recipe sha:  %s\n", e.RecipeSHA256)
	fmt.Fprintf(&b, "adapter:     %s (v%d)\n", orDash(e.Adapter), e.AdapterVersion)
	fmt.Fprintf(&b, "backend:     %s\n", orDash(e.Compatibility.Backend))
	fmt.Fprintf(&b, "linkage:     %s\n", orDash(e.Compatibility.Linkage))
	fmt.Fprintf(&b, "license:     %s\n", orDash(e.UpstreamLicense))
	fmt.Fprintf(&b, "source:      %s\n", e.SourcePath)
	fmt.Fprintf(&b, "variant:     %s\n", e.VariantPath)
	fmt.Fprintf(&b, "host compat: %v\n", v.Compatible)
	if v.CompatReason != "" {
		fmt.Fprintf(&b, "compat:      %s\n", v.CompatReason)
	}
	return b.String()
}

// downloadEmitter adapts a download.ProgressEvent onto the job emitter
// with a byte-based percentage whenever the total is known.
func downloadEmitter(emit jobEmitter) func(download.ProgressEvent) {
	return func(e download.ProgressEvent) {
		percent := -1.0
		if e.TotalBytes > 0 {
			percent = float64(e.BytesTransferred) / float64(e.TotalBytes) * 100
			if percent > 100 {
				percent = 100
			}
		}
		emit("download", e.URL, percent, e.BytesTransferred, e.TotalBytes)
	}
}

// installPrebuilt installs one prebuilt recipe as a job.
func (m *Model) installPrebuilt(entry installer.RecipeEntry, opts InstallPrebuiltOpts) tea.Cmd {
	svc := m.svc
	return m.startJob("install-prebuilt "+entry.Key(), func(ctx context.Context, emit jobEmitter) (any, error) {
		opts.OnProgress = downloadEmitter(emit)
		return svc.InstallPrebuiltRecipe(ctx, entry, opts)
	}, prebuiltDone(m))
}

// openPrebuiltForm opens the advanced install-prebuilt form (every flag).
func (m *Model) openPrebuiltForm(entry installer.RecipeEntry) tea.Cmd {
	f := &formModal{
		title: "Install prebuilt — " + entry.Key(),
		fields: []formField{
			newBoolField("activate", true),
			newBoolField("force", false),
			newTextField("asset", "", "local file as the pinned upstream asset (offline install)"),
			newTextField("companions", "", "local companion files, comma-separated in recipe order"),
			newBoolField("no-nixos-patch", false),
			newTextField("recipes-dir", m.engines.recipesDir, "resolve from this recipe directory (empty = embedded)"),
			newTextField("recipe file", "", "alternative: install this <recipe.toml> file instead (overrides selection)"),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			opts := InstallPrebuiltOpts{
				Activate:       checks["activate"],
				Force:          checks["force"],
				LocalAssetPath: strings.TrimSpace(values["asset"]),
				CompanionPaths: parseCSV(values["companions"]),
				SkipNixOSPatch: checks["no-nixos-patch"],
				RecipesDir:     strings.TrimSpace(values["recipes-dir"]),
			}
			if opts.RecipesDir != "" {
				m.engines.recipesDir = opts.RecipesDir
			}
			svc := m.svc
			if recipeFile := strings.TrimSpace(values["recipe file"]); recipeFile != "" {
				return m.startJob("install-prebuilt "+recipeFile, func(ctx context.Context, emit jobEmitter) (any, error) {
					opts.OnProgress = downloadEmitter(emit)
					return svc.InstallPrebuiltRecipeFile(ctx, recipeFile, opts)
				}, prebuiltDone(m))
			}
			return m.installPrebuilt(entry, opts)
		},
	}
	return m.openModal(f)
}

// prebuiltDone is the shared completion handler of prebuilt installs.
func prebuiltDone(m *Model) func(value any, err error) tea.Cmd {
	return func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("install-prebuilt: %v", err)
			return nil
		}
		install, _ := value.(store.EngineInstall)
		m.setStatus("installed %s %s (%s)", install.Name, install.Variant, ShortDigest(install.Digest))
		m.engines.view = 0
		m.engines.cursor = 0
		return m.refreshEngines()
	}
}

// openRegistryInstallForm installs one registry artifact (engine install).
func (m *Model) openRegistryInstallForm() tea.Cmd {
	f := &formModal{
		title: "Install from signed registry (engine install)",
		fields: []formField{
			newRequiredTextField("engine", "", "engine family name (e.g. llama.cpp)"),
			newRequiredTextField("variant", "", "explicit variant (e.g. cpu-avx2)"),
			newTextField("digest", "", "exact artifact digest (required when the channel lists several)"),
			newBoolField("force", false),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			name := strings.TrimSpace(values["engine"])
			variant := strings.TrimSpace(values["variant"])
			if name == "" || variant == "" {
				m.setStatusErr("install: engine and variant are required")
				return nil
			}
			svc := m.svc
			digest := strings.TrimSpace(values["digest"])
			force := checks["force"]
			return m.startJob("install "+name+"/"+variant, func(ctx context.Context, emit jobEmitter) (any, error) {
				return svc.InstallRegistryEngine(ctx, name, variant, digest, force, downloadEmitter(emit))
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("install: %v", err)
					return nil
				}
				install, _ := value.(store.EngineInstall)
				m.setStatus("installed %s %s (%s)", install.Name, install.Variant, ShortDigest(install.Digest))
				m.engines.view = 0
				m.engines.cursor = 0
				return m.refreshEngines()
			})
		},
	}
	return m.openModal(f)
}

// openUpdateConfirm confirms the engine update (every update flag with
// defaults: all families, no force).
func (m *Model) openUpdateConfirm() tea.Cmd {
	f := &formModal{
		title: "Update engines (engine update)",
		fields: []formField{
			newTextField("engine", "", "restrict to one engine family (empty = all)"),
			newTextField("variant", "", "restrict to one variant (empty = all)"),
			newBoolField("force", false),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			svc := m.svc
			onlyEngine := strings.TrimSpace(values["engine"])
			onlyVariant := strings.TrimSpace(values["variant"])
			force := checks["force"]
			return m.startJob("engine update", func(ctx context.Context, emit jobEmitter) (any, error) {
				return svc.UpdateEngines(ctx, onlyEngine, onlyVariant, force, downloadEmitter(emit))
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("update: %v", err)
					return nil
				}
				updated, _ := value.([]store.EngineInstall)
				m.setStatus("updated %d engine(s)", len(updated))
				return m.refreshEngines()
			})
		},
	}
	return m.openModal(f)
}

// openRemoveEngineConfirm confirms deleting one installed engine package.
func (m *Model) openRemoveEngineConfirm(view installer.InstalledView) tea.Cmd {
	svc := m.svc
	in := view.Install
	force := view.Active || view.Pinned
	body := fmt.Sprintf("Delete engine %s/%s %s (%s)?\nThis removes the install record and files from disk.",
		in.Name, in.Variant, in.Version, ShortDigest(in.Digest))
	if force {
		var flags []string
		if view.Active {
			flags = append(flags, "active")
		}
		if view.Pinned {
			flags = append(flags, "pinned")
		}
		body += fmt.Sprintf("\n\nWarning: this install is currently %s — confirming will clear its pointer(s) and delete it.\n(Engines held by a running process lease cannot be deleted until stopped.)",
			strings.Join(flags, " and "))
	}
	return m.openModal(&confirmModal{
		title: "Delete engine",
		body:  body,
		onConfirm: func(m *Model) tea.Cmd {
			return m.startJob("delete engine", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.RemoveEngine(ctx, in.Digest, force)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("delete engine: %v", err)
					return nil
				}
				res, _ := value.(EngineRemoveResult)
				m.setStatus("deleted %s/%s %s (%s)", res.Name, res.Variant, res.Version, ShortDigest(res.Digest))
				return m.refreshEngines()
			})
		},
	})
}

// openPruneConfirm confirms the prune (removes unreferenced installs).
func (m *Model) openPruneConfirm() tea.Cmd {
	svc := m.svc
	return m.openModal(&confirmModal{
		title: "Prune engines",
		body:  "Remove every unreferenced engine install?\n(Leased installs are kept; stale leases are reconciled.)",
		onConfirm: func(m *Model) tea.Cmd {
			return m.startJob("prune", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.PruneEngines(ctx)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("prune: %v", err)
					return nil
				}
				res, _ := value.(PruneResult)
				m.setStatus("pruned %d install(s), %d dir(s), %d lease(s) reconciled",
					len(res.Removed), len(res.RemovedDirs), res.LeasesReconciled)
				return m.refreshEngines()
			})
		},
	})
}

// openExportForm exports a signed offline bundle (every export flag).
func (m *Model) openExportForm() tea.Cmd {
	f := &formModal{
		title: "Export offline bundle (engine export)",
		fields: []formField{
			newRequiredTextField("output", "", "bundle output path (required)"),
			newTextField("engine", "", "restrict to one engine family"),
			newTextField("variant", "", "restrict to one variant"),
			newTextField("digest", "", "restrict to one exact artifact digest"),
			newTextField("archives", "", "local verified archive files, comma-separated (optional)"),
			newTextField("snapshot", "", "snapshot.json path (empty = verified cached snapshot)"),
			newTextField("sig", "", "snapshot.json.minisig path (empty = cached signature)"),
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			output := strings.TrimSpace(values["output"])
			if output == "" {
				m.setStatusErr("export: output path is required")
				return nil
			}
			svc := m.svc
			opts := ExportEngineBundleOpts{
				OutputPath:    output,
				EngineFilter:  strings.TrimSpace(values["engine"]),
				VariantFilter: strings.TrimSpace(values["variant"]),
				DigestFilter:  strings.TrimSpace(values["digest"]),
				ArchivePaths:  parseCSV(values["archives"]),
				SnapshotPath:  strings.TrimSpace(values["snapshot"]),
				SignaturePath: strings.TrimSpace(values["sig"]),
			}
			return m.startJob("export", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.ExportEngineBundle(ctx, opts)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("export: %v", err)
					return nil
				}
				res, _ := value.(installer.ExportResult)
				m.setStatus("exported %d artifact(s) to %s (%s)", len(res.Digests), res.OutputPath, HumanBytes(res.Size))
				return nil
			})
		},
	}
	return m.openModal(f)
}

// openImportBundleForm imports a signed offline bundle (every import
// flag).
func (m *Model) openImportBundleForm() tea.Cmd {
	f := &formModal{
		title: "Import offline bundle (engine import)",
		fields: []formField{
			newRequiredTextField("bundle", "", "bundle.tar.zst path (required)"),
			newBoolField("activate", false),
			newBoolField("force", false),
			newTextField("engine", "", "install only this engine family"),
			newTextField("variant", "", "install only this variant"),
			newTextField("digest", "", "install only this exact artifact digest"),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			bundle := strings.TrimSpace(values["bundle"])
			if bundle == "" {
				m.setStatusErr("import: bundle path is required")
				return nil
			}
			svc := m.svc
			opts := ImportEngineBundleOpts{
				Activate:      checks["activate"],
				Force:         checks["force"],
				EngineFilter:  strings.TrimSpace(values["engine"]),
				VariantFilter: strings.TrimSpace(values["variant"]),
				DigestFilter:  strings.TrimSpace(values["digest"]),
			}
			return m.startJob("import bundle", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.ImportEngineBundle(ctx, bundle, opts)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("import: %v", err)
					return nil
				}
				res, _ := value.(installer.ImportBundleResult)
				m.setStatus("imported %d engine(s) from bundle (snapshot %d)", len(res.Installed), res.Snapshot)
				return m.refreshEngines()
			})
		},
	}
	return m.openModal(f)
}

// openBuildForm builds from a recipe or ingests a staged directory (every
// build flag). prefillRecipe optionally prefills the Mode-B recipe file.
func (m *Model) openBuildForm(prefillRecipe string) tea.Cmd {
	f := &formModal{
		title: "Build engine (engine build)",
		fields: []formField{
			newTextField("staged-dir", "", "Mode A: ingest an already-staged build directory"),
			newTextField("recipe.toml", prefillRecipe, "Mode B: recipe file to build from"),
			newTextField("repo-root", "", "repository root with scripts/build-engine.sh (default: $LLMMGR_REPO_ROOT or .)"),
			newTextField("source-dir", "", "local git checkout as the pinned source (recipe builds)"),
			newTextField("prebuilt-file", "", "local file as the prebuilt upstream asset (prebuilt recipes)"),
			newBoolField("activate", false),
			newBoolField("force", false),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			svc := m.svc
			opts := BuildOpts{
				StagedDir:    strings.TrimSpace(values["staged-dir"]),
				RecipePath:   strings.TrimSpace(values["recipe.toml"]),
				RepoRoot:     strings.TrimSpace(values["repo-root"]),
				SourceDir:    strings.TrimSpace(values["source-dir"]),
				PrebuiltFile: strings.TrimSpace(values["prebuilt-file"]),
				Activate:     checks["activate"],
				Force:        checks["force"],
			}
			if opts.StagedDir == "" && opts.RecipePath == "" {
				m.setStatusErr("build: a <recipe.toml> or --staged-dir is required")
				return nil
			}
			return m.startJob("build", func(ctx context.Context, emit jobEmitter) (any, error) {
				emit("build", "scripts/build-engine.sh", -1, 0, 0)
				return svc.BuildEngine(ctx, opts)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("build: %v", err)
					return nil
				}
				install, _ := value.(store.EngineInstall)
				m.setStatus("built and installed %s %s (%s)", install.Name, install.Variant, ShortDigest(install.Digest))
				m.engines.view = 0
				m.engines.cursor = 0
				return m.refreshEngines()
			})
		},
	}
	return m.openModal(f)
}

// viewEngines renders the active engines view.
func (m *Model) viewEngines() string {
	if m.engines.view == 0 {
		rows := make([][]string, 0, len(m.engines.installed))
		for _, v := range m.engines.installed {
			in := v.Install
			// Combined status badges: revoked wins; otherwise every
			// applicable flag is shown (active · pinned · lkg).
			var state string
			if v.Revoked {
				state = badge("revoked", "revoked")
			} else {
				var parts []string
				if v.Active {
					parts = append(parts, badge("ok", "active"))
				}
				if v.Pinned {
					parts = append(parts, badge("pinned", "pinned"))
				}
				if v.LastKnownGood {
					parts = append(parts, badge("info", "lkg"))
				}
				if len(parts) == 0 {
					parts = append(parts, badge("muted", "staged"))
				}
				state = strings.Join(parts, " ")
			}
			rows = append(rows, []string{
				in.Name, in.Variant, in.UpstreamVersion, in.Adapter,
				in.Backend, in.Linkage, state, ShortDigest(in.Digest), in.InstalledAt,
			})
		}
		header := mutedStyle.Render(truncateLine("A activate · p pin · u unpin · b rollback · U update · P prune · x export · m import · I registry install · B build · S sync recipes · v recipes", m.paneTableWidth())) + "\n"
		return pane("Installed Engines (engine list)", true, header+renderTable(
			[]string{"name", "variant", "version", "adapter", "backend", "linkage", "status", "digest", "installed"},
			rows, m.engines.cursor, m.height-12, m.paneTableWidth()), m.width, m.bodyBudget())
	}
	rows := make([][]string, 0, len(m.engines.recipes))
	for _, v := range m.engines.recipes {
		e := v.Entry
		compat := badge("ok", "compatible")
		if !v.Compatible {
			compat = badge("err", v.CompatReason)
		}
		rows = append(rows, []string{
			e.Key(), e.Mode, e.Compatibility.Backend, e.Compatibility.Linkage,
			e.UpstreamVersion, fmt.Sprintf("%d", e.Revision), compat,
		})
	}
	headerText := fmt.Sprintf("mode: %s · compat-only: %v · Enter/a install+activate · i install · I advanced · B build · D details · m mode · f compat · S sync · v installed",
		orDash(m.engines.modeFilter), yesNo(m.engines.compatOnly))
	header := mutedStyle.Render(truncateLine(headerText, m.paneTableWidth())) + "\n"
	return pane("Recipe Catalog (engine recipes)", true, header+renderTable(
		[]string{"recipe", "mode", "backend", "linkage", "version", "rev", "host compat"},
		rows, m.engines.cursor, m.height-12, m.paneTableWidth()), m.width, m.bodyBudget())
}
