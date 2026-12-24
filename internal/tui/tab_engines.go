package tui

// Engines tab: the full `llmmgr engine` surface — list, recipes (mode +
// compat filters, --recipes-dir, knownRecipes sync, HOST COMPAT),
// install (registry selection by digest), install-prebuilt (short name or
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
	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/store"
)

// enginesState is the engines tab state.
type enginesState struct {
	// view is 0 = installed engines, 1 = recipes, 2 = external (user-managed).
	view               int
	installed          []installer.InstalledView
	registryStatus     string
	available          map[string]string
	recipes            []RecipeView
	external           []ExternalEngineRow
	externalErr        string
	externalConfigPath string
	cursor             int
	filter             string
	modeFilter         string // "" | prebuilt | build
	compatOnly         bool
	loaded             bool
	recipesDir         string
}

// refreshEngines reloads the active view.
func (m *Model) refreshEngines() tea.Cmd {
	switch m.engines.view {
	case 1:
		return m.refreshRecipes()
	case 2:
		return m.refreshExternalEngines()
	default:
		return m.loadInstalledEngines(false)
	}
}

func (m *Model) loadInstalledEngines(refresh bool) tea.Cmd {
	svc := m.svc
	label := "engines"
	if refresh {
		label = "refresh registry"
	}
	type result struct {
		installed []installer.InstalledView
		status    string
		available map[string]string
	}
	return m.startJob(label, func(ctx context.Context, _ jobEmitter) (any, error) {
		view, err := svc.engineRegistry(ctx, refresh)
		if err != nil {
			return nil, err
		}
		installed, err := svc.ListInstalledEngines(ctx)
		if err != nil {
			return nil, err
		}
		r := result{installed: installed, available: make(map[string]string)}
		switch {
		case view.LastSnapshot == 0:
			r.status = view.Channel + " · no cached registry"
		case !view.AuthorizesNewInstalls:
			r.status = view.Channel + " · registry expired"
		default:
			for _, plan := range installer.PlanUpdates(installed, view.Artifacts, "", "") {
				if plan.Target != nil {
					r.available[plan.Key] = installer.VersionString(*plan.Target)
				}
			}
			r.status = fmt.Sprintf("%s · cached #%d · updates: %d", view.Channel, view.LastSnapshot, len(r.available))
		}
		return r, nil
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("%v", err)
			return nil
		}
		r := value.(result)
		m.engines.installed = r.installed
		m.engines.registryStatus = r.status
		m.engines.available = r.available
		if refresh {
			m.setStatus("Registry refreshed · %s · no engines changed", r.status)
		}
		if m.engines.view == 0 {
			m.engines.loaded = true
			m.moveEngineCursor(0)
		}
		return nil
	})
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
		if m.engines.view == 1 {
			m.engines.loaded = true
			m.moveEngineCursor(0)
		}
		return nil
	})
}

// refreshExternalEngines reloads external-engines.toml and inspects every
// configured external inference engine without ever executing external binaries.
func (m *Model) refreshExternalEngines() tea.Cmd {
	svc := m.svc
	type result struct {
		rows       []ExternalEngineRow
		cfgErr     error
		configPath string
	}
	return m.startJob("external engines", func(ctx context.Context, _ jobEmitter) (any, error) {
		rows, cfgErr := svc.ListExternalEngines(ctx)
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return result{
			rows:       rows,
			cfgErr:     cfgErr,
			configPath: svc.BasePaths().ExternalEnginesFile(),
		}, nil
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("external engines: %v", err)
			return nil
		}
		r := value.(result)
		m.engines.external = r.rows
		m.engines.externalConfigPath = r.configPath
		if r.cfgErr != nil {
			m.engines.externalErr = r.cfgErr.Error()
			m.setStatusErr("external-engines.toml: %v", r.cfgErr)
		} else {
			m.engines.externalErr = ""
		}
		if m.engines.view == 2 {
			m.engines.loaded = true
			m.moveEngineCursor(0)
		}
		return nil
	})
}

// Filter the displayed lists without changing the inventory used by other tabs.
func (s *enginesState) filteredInstalled() []installer.InstalledView {
	if s.filter == "" {
		return s.installed
	}
	query := strings.ToLower(s.filter)
	var out []installer.InstalledView
	for _, v := range s.installed {
		in := v.Install
		key := in.Name + "/" + in.Variant
		fields := []string{key, in.Version, s.available[key], in.Backend, in.Adapter, in.Linkage, in.Digest, in.Origin}
		if strings.Contains(strings.ToLower(strings.Join(fields, " ")), query) {
			out = append(out, v)
		}
	}
	return out
}

func (s *enginesState) filteredRecipes() []RecipeView {
	if s.filter == "" {
		return s.recipes
	}
	query := strings.ToLower(s.filter)
	var out []RecipeView
	for _, v := range s.recipes {
		e := v.Entry
		fields := []string{e.Key(), e.UpstreamVersion, e.Compatibility.Backend, e.Adapter, e.Compatibility.Linkage, e.Mode}
		if strings.Contains(strings.ToLower(strings.Join(fields, " ")), query) {
			out = append(out, v)
		}
	}
	return out
}

func (s *enginesState) filteredExternal() []ExternalEngineRow {
	if s.filter == "" {
		return s.external
	}
	query := strings.ToLower(s.filter)
	var out []ExternalEngineRow
	for _, r := range s.external {
		fields := []string{
			r.Name, r.Policy, r.Backend, r.Status, r.Executable,
			strings.Join(r.Formats, " "),
			strings.Join(r.DeclaredCaps, " "),
			r.Description, r.Notes,
		}
		if strings.Contains(strings.ToLower(strings.Join(fields, " ")), query) {
			out = append(out, r)
		}
	}
	return out
}

func (s *enginesState) rowCount() int {
	switch s.view {
	case 1:
		return len(s.filteredRecipes())
	case 2:
		return len(s.filteredExternal())
	default:
		return len(s.filteredInstalled())
	}
}

// selectedEngine returns the cursor-selected installed engine view.
func (m *Model) selectedEngine() (installer.InstalledView, bool) {
	rows := m.engines.filteredInstalled()
	if m.engines.cursor >= len(rows) {
		return installer.InstalledView{}, false
	}
	return rows[m.engines.cursor], true
}

// selectedRecipe returns the cursor-selected recipe view.
func (m *Model) selectedRecipe() (RecipeView, bool) {
	rows := m.engines.filteredRecipes()
	if m.engines.cursor >= len(rows) {
		return RecipeView{}, false
	}
	return rows[m.engines.cursor], true
}

// selectedExternalEngine returns the cursor-selected external engine row.
func (m *Model) selectedExternalEngine() (ExternalEngineRow, bool) {
	rows := m.engines.filteredExternal()
	if m.engines.cursor >= len(rows) {
		return ExternalEngineRow{}, false
	}
	return rows[m.engines.cursor], true
}

type engineAction struct {
	key, label, short, hint string
}

// The first row has one extra action in Installed and two in Recipes.
func engineButtonSplit(count int) int { return (count + 2) / 2 }

// Choose compact labels once for Installed and Recipes so shared columns stay
// anchored across view switches, and lay out the user-managed External view
// cleanly on the same two-row bar.
func (m *Model) engineButtons() []uiButton {
	if m.engines.view == 2 {
		ext := engineActionsForView(2)
		split := engineButtonSplit(len(ext))
		rowWidth := func(actions []engineAction) int {
			width := 0
			for _, action := range actions {
				width += lipglossWidth(action.label) + 5
			}
			return width - 1
		}
		compact := max(rowWidth(ext[:split]), rowWidth(ext[split:])) > m.width
		out := make([]uiButton, len(ext))
		for i, a := range ext {
			label := "[" + a.key + " " + a.label + "]"
			if compact {
				title := a.label
				if a.short != "" {
					title = a.short
				}
				label = buttonStyle.Bold(true).Reverse(true).Render(a.key) + " " + buttonStyle.Render(title)
			}
			out[i] = uiButton{Label: label, Key: a.key}
		}
		return out
	}
	installed, recipes := engineActionsForView(0), engineActionsForView(1)
	first, second := engineButtonSplit(len(installed)), engineButtonSplit(len(recipes))
	rowWidth := func(local, catalog []engineAction) int {
		width := 0
		for i, action := range local {
			w := lipglossWidth(action.label)
			if i < len(catalog) {
				w = max(w, lipglossWidth(catalog[i].label))
			}
			width += w + 5 // brackets, key, space and separator
		}
		return width - 1
	}
	compact := max(rowWidth(installed[:first], recipes[:second]), rowWidth(installed[first:], recipes[second:])) > m.width
	buttons := func(actions []engineAction) []uiButton {
		out := make([]uiButton, len(actions))
		for i, a := range actions {
			label := "[" + a.key + " " + a.label + "]"
			if compact {
				title := a.label
				if a.short != "" {
					title = a.short
				}
				label = buttonStyle.Bold(true).Reverse(true).Render(a.key) + " " + buttonStyle.Render(title)
			}
			out[i] = uiButton{Label: label, Key: a.key}
		}
		return out
	}
	return append(modeButtons(m.engines.view, buttons(installed[:first]), buttons(recipes[:second])),
		modeButtons(m.engines.view, buttons(installed[first:]), buttons(recipes[second:]))...)
}

func (m *Model) engineActions() []engineAction {
	return engineActionsForView(m.engines.view)
}

func engineActionsForView(view int) []engineAction {
	if view == 2 {
		return []engineAction{
			{"v", "Installed", "View", "Manage local engines"},
			{"h", "Actions", "Menu", ""},
			{"/", "Filter", "", "Search external engines"},
			{"r", "Reload", "Load", "Reload external-engines.toml"},
			{"n", "Add", "", "Add an external engine to external-engines.toml"},

			{"i", "Inspect", "", "Inspect selected external engine"},
			{"e", "Explain", "", "Dry-run command and scheduling preview"},
			{"E", "Edit", "", "Edit selected external engine"},
			{"t", "Toggle", "", "Enable or disable selected external engine"},
		}
	}
	if view == 1 {
		return []engineAction{
			{"v", "External", "View", "Browse external user-managed engines"},
			{"h", "Actions", "Menu", ""},
			{"/", "Filter", "", "Search engines and recipes"},
			{"B", "Build", "", "Build the selected recipe"},
			{"r", "Reload", "Load", "Reread local recipes"},
			{"S", "Sync", "", "Write local recipe catalog"},
			{"I", "Advanced", "Adv", "Set prebuilt install options"},

			{"a", "Install", "", "Install and activate selected prebuilt"},
			{"D", "Details", "", "Inspect selected recipe"},
			{"i", "Stage", "", "Install without activating"},
			{"m", "Mode", "", "Filter by build or prebuilt"},
			{"f", "Compat", "", "Toggle compatible recipes only"},
		}
	}
	return []engineAction{
		{"v", "Recipes", "View", "Browse local recipes"},
		{"h", "Actions", "Menu", ""},
		{"/", "Filter", "", "Search engines and recipes"},
		{"B", "Build", "", "Build or ingest local files"},
		{"r", "Reload", "Load", "Reread inventory and cache"},
		{"S", "Sync", "", "Write local recipe catalog"},
		{"I", "Registry", "Add", "Select compatible engines to install and activate"},
		{"R", "Check registry", "Check", "Refresh signed index only"},
		{"U", "Update selected", "Update", "Refresh + upgrade one variant"},
		{"W", "Update all", "", "Refresh + upgrade all variants"},

		{"A", "Activate", "", "Use selected version"},
		{"D", "Deactivate", "", "Clear variant's active version"},
		{"b", "Rollback", "", "Restore last known good"},
		{"m", "Import", "", "Install from offline bundle"},
		{"x", "Export", "", "Create offline bundle"},
		{"p", "Pin", "", "Lock variant to this version"},
		{"u", "Unpin", "", "Unlock selected variant"},
		{"d", "Delete", "Del", "Remove selected version"},
		{"P", "Prune", "", "Remove all unused installs"},
	}
}

func (m *Model) openEngineActions() tea.Cmd {
	var actions []paletteAction
	for _, action := range m.engineActions() {
		if action.key == "h" {
			continue
		}
		actions = append(actions, paletteAction{
			Title: action.key + "  " + action.label, Hint: action.hint,
			Run: func(m *Model) tea.Cmd {
				_, cmd := m.updateEngines(keyMsgFromString(action.key))
				return cmd
			},
		})
	}
	return m.openModal(newPickerModal("Engine actions", actions))
}

// updateEngines routes the engines tab keys.
func (m *Model) updateEngines(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "/":
		m.inputMode = "filter engines"
		m.input.SetValue(m.engines.filter)
		return m, m.input.Focus()
	case "h":
		return m, m.openEngineActions()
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
		m.engines.cursor = max(0, m.engines.rowCount()-1)
		return m, nil
	case "v", "]": // cycle installed -> recipes -> external -> installed
		m.engines.view = (m.engines.view + 1) % 3
		m.engines.cursor = 0
		m.engines.loaded = false
		return m, m.refreshEngines()
	case "[": // reverse cycle installed <- recipes <- external
		m.engines.view = (m.engines.view + 2) % 3
		m.engines.cursor = 0
		m.engines.loaded = false
		return m, m.refreshEngines()
	case "r": // refresh
		return m, m.refreshTab()
	}
	if m.engines.view == 2 {
		return m.updateEnginesExternal(key)
	}
	switch key.String() {
	case "P": // prune (managed engines only)
		return m, m.openPruneConfirm()
	case "S": // sync knownRecipes.json (managed recipes only)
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
	}
	if m.engines.view == 0 {
		return m.updateEnginesInstalled(key)
	}
	return m.updateEnginesRecipes(key)
}

// updateEnginesExternal routes keys for the External (user-managed) sub-view.
// Managed-only lifecycle actions are explicitly disabled with clear operator
// feedback pointing to external-engines.toml.
func (m *Model) updateEnginesExternal(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "enter", "i":
		row, ok := m.selectedExternalEngine()
		if !ok {
			m.setStatusErr("no external engine selected")
			return m, nil
		}
		return m, m.openModal(newViewerModal("External Engine — "+row.Policy, formatExternalEngineDetails(row), m.width, m.height))
	case "e":
		return m, m.explainSelectedExternalEngine()
	case "n":
		return m, m.openExternalEngineForm("")
	case "E":
		row, ok := m.selectedExternalEngine()
		if !ok {
			m.setStatusErr("no external engine selected")
			return m, nil
		}
		return m, m.openExternalEngineForm(row.Name)
	case "t":
		return m, m.toggleSelectedExternalEngine()
	case "I":
		return m, m.externalLifecycleDisabled("install")
	case "R":
		return m, m.externalLifecycleDisabled("registry check")
	case "U", "W":
		return m, m.externalLifecycleDisabled("update")
	case "b":
		return m, m.externalLifecycleDisabled("rollback")
	case "p":
		return m, m.externalLifecycleDisabled("pin")
	case "u":
		return m, m.externalLifecycleDisabled("unpin")
	case "P":
		return m, m.externalLifecycleDisabled("prune")
	case "d", "delete", "backspace":
		return m, m.externalLifecycleDisabled("remove")
	case "A":
		return m, m.externalLifecycleDisabled("activate")
	case "D":
		return m, m.externalLifecycleDisabled("deactivate")
	case "a":
		return m, m.externalLifecycleDisabled("install/activate")
	case "B":
		return m, m.externalLifecycleDisabled("build")
	case "x", "m":
		return m, m.externalLifecycleDisabled("bundle export/import")
	case "S":
		return m, m.externalLifecycleDisabled("recipe sync")
	}
	return m, nil
}

func (m *Model) externalLifecycleDisabled(action string) tea.Cmd {
	cfgPath := m.engines.externalConfigPath
	if cfgPath == "" && m.svc != nil {
		cfgPath = m.svc.BasePaths().ExternalEnginesFile()
	}
	m.setStatusErr("External engines are user-managed in %s — %s is disabled for external engines", cfgPath, action)
	return nil
}

func (m *Model) explainSelectedExternalEngine() tea.Cmd {
	row, ok := m.selectedExternalEngine()
	if !ok {
		m.setStatusErr("no external engine selected")
		return nil
	}
	var sets []store.ModelSet
	if m.svc != nil {
		if list, err := m.svc.ListModels(context.Background()); err == nil {
			sets = list
		}
	}
	if len(sets) == 0 {
		sets = m.models.sets
	}
	if len(sets) == 0 {
		m.setStatusErr("No local models installed to explain %s against — pull or import a model first", row.Policy)
		return nil
	}
	if len(sets) == 1 {
		return m.runExplainExternalEngine(row, sets[0])
	}
	actions := make([]paletteAction, 0, len(sets))
	for _, set := range sets {
		s := set
		hint := orDash(s.Format) + " · " + ShortDigest(s.SetDigest)
		actions = append(actions, paletteAction{
			Title: ModelDisplayID(s),
			Hint:  hint,
			Run: func(m *Model) tea.Cmd {
				return m.runExplainExternalEngine(row, s)
			},
		})
	}
	return m.openModal(newPickerModal("Explain "+row.Policy+" — Select Local Model", actions))
}

func (m *Model) runExplainExternalEngine(row ExternalEngineRow, set store.ModelSet) tea.Cmd {
	svc := m.svc
	modelRef := selectedSetRef(set)
	modelLabel := ModelDisplayID(set)
	return m.startJob("explain "+row.Policy, func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ExplainExternalEngine(ctx, row.Name, modelRef, adapters.RuntimeOptions{})
	}, func(value any, err error) tea.Cmd {
		expl, _ := value.(internalapp.ExternalExplanation)
		if err != nil {
			m.setStatusErr("explain %s: %v", row.Policy, err)
			if expl.EngineName != "" {
				return m.openModal(newViewerModal("Explain — "+row.Policy+" ("+modelLabel+")", expl.FormatText(), m.width, m.height))
			}
			return nil
		}
		m.setStatus("dry-run explain for %s (%s) — binary not executed", row.Policy, modelLabel)
		return m.openModal(newViewerModal("Explain — "+row.Policy+" ("+modelLabel+")", expl.FormatText(), m.width, m.height))
	})
}

// moveEngineCursor moves the selection within the active view.
func (m *Model) moveEngineCursor(delta int) {
	m.engines.cursor = max(0, min(m.engines.cursor+delta, m.engines.rowCount()-1))
}

// updateEnginesInstalled routes the installed-engine keys.
func (m *Model) updateEnginesInstalled(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	view, ok := m.selectedEngine()
	switch key.String() {
	case "R":
		return m, m.loadInstalledEngines(true)
	case "U":
		if !ok {
			m.setStatusErr("Select an installed engine to update")
			return m, nil
		}
		return m, m.openUpdateConfirm(view.Install.Name, view.Install.Variant)
	case "W":
		return m, m.openUpdateConfirm("", "")
	case "A": // promote / activate
		return m, m.runSelectedEngineJob(ok, "promote", func(ctx context.Context) (string, error) {
			return fmt.Sprintf("Activated %s", ShortDigest(view.Install.Digest)), m.svc.PromoteEngine(ctx, view.Install.Digest)
		})
	case "D": // deactivate family
		return m, m.runSelectedEngineJob(ok, "deactivate", func(ctx context.Context) (string, error) {
			in := view.Install
			return fmt.Sprintf("deactivated %s/%s", in.Name, in.Variant), m.svc.DeactivateEngine(ctx, in.Name, in.Variant)
		})
	case "d", "delete", "backspace": // delete installed engine
		if !ok {
			m.setStatusErr("no engine selected")
			return m, nil
		}
		return m, m.openRemoveEngineConfirm(view)
	case "p": // pin
		return m, m.runSelectedEngineJob(ok, "pin", func(ctx context.Context) (string, error) {
			in := view.Install
			return fmt.Sprintf("pinned %s/%s", in.Name, in.Variant), m.svc.PinEngine(ctx, in.Name, in.Variant, in.Digest)
		})
	case "u": // unpin the family
		return m, m.runSelectedEngineJob(ok, "unpin", func(ctx context.Context) (string, error) {
			in := view.Install
			return fmt.Sprintf("unpinned %s/%s", in.Name, in.Variant), m.svc.UnpinEngine(ctx, in.Name, in.Variant)
		})
	case "b": // rollback
		return m, m.runSelectedEngineJob(ok, "rollback", func(ctx context.Context) (string, error) {
			in := view.Install
			digest, err := m.svc.RollbackEngine(ctx, in.Name, in.Variant)
			return fmt.Sprintf("Rolled back %s/%s → %s", in.Name, in.Variant, ShortDigest(digest)), err
		})
	case "x": // export bundle
		return m, m.openExportForm()
	case "m": // import bundle
		return m, m.openImportBundleForm()
	case "I": // install from the signed registry
		return m, m.openRegistryPicker()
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

// Recipe downloads have no up-front size for companion archives. Label
// each new file explicitly, including when the server omits its length.
func downloadEmitter(emit jobEmitter) func(download.ProgressEvent) {
	file := 1
	return func(e download.ProgressEvent) {
		phase := string(e.Phase)
		if e.Phase == download.PhaseComplete {
			phase = "installing"
		}
		if file > 1 {
			phase = fmt.Sprintf("file %d %s", file, phase)
		}
		done := max(e.BytesTransferred, e.ResumedFrom)
		emit(phase, "", downloadPercent(done, e.TotalBytes, 0, 0), done, e.TotalBytes)
		if e.Phase == download.PhaseComplete {
			file++
		}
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
		return m.refreshEngineCatalog()
	}
}

// Capture the selected family before opening the modal. Only the separate
// bulk action accepts optional filters that can expand to all families.
func (m *Model) openUpdateConfirm(name, variant string) tea.Cmd {
	const override = "Move existing pins"
	title := "Update " + name + "/" + variant
	var fields []formField
	if name == "" {
		title = "Update all installed variants"
		fields = append(fields,
			newTextField("engine", "", "optional filter · blank includes all engines"),
			newTextField("variant", "", "optional filter · blank includes all variants"))
	}
	f := &formModal{
		title:  title,
		fields: append(fields, newBoolField(override, false)),
		cursor: len(fields) + 1,
		note: func(*formModal) string {
			return "Refresh registry, activate upgrades and reload the catalog."
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			svc := m.svc
			onlyEngine, onlyVariant := name, variant
			if name == "" {
				onlyEngine = strings.TrimSpace(values["engine"])
				onlyVariant = strings.TrimSpace(values["variant"])
			}
			force := checks[override]
			return m.startJob("engine update", func(ctx context.Context, emit jobEmitter) (any, error) {
				return svc.UpdateEngines(ctx, onlyEngine, onlyVariant, force, downloadEmitter(emit))
			}, m.finishEngineUpdate)
		},
	}
	return m.openModal(f)
}

// The persisted engine policy selects a family/variant. Catalog rows and
// the running router cache resolved workloads, so refresh both after any
// successful activation, including partial success during bulk updates.
func (m *Model) finishEngineUpdate(value any, updateErr error) tea.Cmd {
	updated, _ := value.([]store.EngineInstall)
	switch {
	case updateErr != nil:
		m.setStatusErr("Updated %d · %v", len(updated), updateErr)
	case len(updated) == 0:
		m.setStatus("Registry refreshed · no eligible updates")
	default:
		m.setStatus("Updated and activated %d engine(s)", len(updated))
	}
	if len(updated) == 0 {
		return m.refreshEngines()
	}
	return m.refreshEngineCatalog()
}

// refreshEngineCatalog also covers switching to an already installed
// release and rolling back, neither of which needs a registry download.
func (m *Model) refreshEngineCatalog() tea.Cmd {
	return tea.Batch(m.refreshEngines(), m.refreshCatalogAndRouter())
}

func (m *Model) refreshCatalogAndRouter() tea.Cmd {
	catalog := m.refreshCatalog()
	rt := m.rt
	if !rt.ServerStatus().Running {
		return catalog
	}
	status := m.statusMsg
	reload := m.startJob("reload server catalog", func(ctx context.Context, _ jobEmitter) (any, error) {
		_, _, err := rt.ReloadServerCatalog(ctx)
		return nil, err
	}, func(_ any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("Server catalog reload failed: %v", err)
		} else if !m.statusIsErr && m.statusMsg == status {
			m.setStatus("%s · server catalog reload requested", status)
		}
		return nil
	})
	return tea.Batch(catalog, reload)
}

// openRemoveEngineConfirm confirms deleting one installed engine package.
func (m *Model) openRemoveEngineConfirm(view installer.InstalledView) tea.Cmd {
	svc := m.svc
	in := view.Install
	force := view.Active || view.Pinned
	body := fmt.Sprintf("Delete engine %s/%s %s (%s)?\nModels will use another active release of this variant if available.\nOtherwise, choose a replacement in Catalog.",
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
					return m.refreshEngineCatalog()
				}
				res, _ := value.(EngineRemoveResult)
				m.setStatus("deleted %s/%s %s (%s)", res.Name, res.Variant, res.Version, ShortDigest(res.Digest))
				return m.refreshEngineCatalog()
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
				return m.refreshEngineCatalog()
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
				return m.refreshEngineCatalog()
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
				return m.refreshEngineCatalog()
			})
		},
	}
	return m.openModal(f)
}

func (m *Model) engineHeader(summary string, count int) string {
	if m.engines.filter != "" {
		summary = fmt.Sprintf("filter: %s (%d) · Esc clears · %s", m.engines.filter, count, summary)
	}
	return mutedStyle.Render(truncateLine(summary, m.paneTableWidth())) + "\n"
}

// formatEngineOrigin renders the human-readable provenance/trust label of an
// engine origin.
func formatEngineOrigin(origin string) string {
	switch strings.TrimSpace(origin) {
	case store.OriginRegistry:
		return "verified registry"
	case store.OriginLocalBuild:
		return "local build"
	case store.OriginPrebuiltUpstream:
		return "pinned prebuilt"
	case adapters.OriginExternal:
		return "external (user-managed)"
	default:
		return orDash(origin)
	}
}

func formatIntList(vals []int) string {
	if len(vals) == 0 {
		return "—"
	}
	parts := make([]string, 0, len(vals))
	for _, v := range vals {
		parts = append(parts, fmt.Sprintf("%d", v))
	}
	return strings.Join(parts, ", ")
}

// formatExternalEngineDetails renders the full static configuration, trust
// posture, operator-declared capabilities, health checks, scheduling policy,
// args, and redacted environment of one external engine.
func formatExternalEngineDetails(row ExternalEngineRow) string {
	var b strings.Builder
	fmt.Fprintf(&b, "name:              %s\n", row.Name)
	fmt.Fprintf(&b, "policy:            %s\n", row.Policy)
	fmt.Fprintf(&b, "origin / trust:    external (user-managed) — NOT signed or verified by llmmgr registry\n")
	fmt.Fprintf(&b, "status:            %s (enabled: %v, available: %v)\n", row.Status, row.Enabled, row.Available)
	if row.Notes != "" {
		fmt.Fprintf(&b, "issue:             %s\n", row.Notes)
	}
	if row.Description != "" {
		fmt.Fprintf(&b, "description:       %s\n", row.Description)
	}
	fmt.Fprintf(&b, "config file:       %s\n", orDash(row.ConfigPath))
	fmt.Fprintf(&b, "backend:           %s\n", orDash(row.Backend))
	fmt.Fprintf(&b, "formats:           %s\n", orDash(strings.Join(row.Formats, ", ")))
	fmt.Fprintf(&b, "executable:        %s\n", orDash(row.Executable))
	if row.ResolvedExecutable != "" {
		fmt.Fprintf(&b, "resolved path:     %s\n", row.ResolvedExecutable)
	}
	fmt.Fprintf(&b, "executable sha256: %s\n", orDash(row.ExecutableSHA256))
	fmt.Fprintf(&b, "config digest:     %s\n", orDash(row.ConfigDigest))
	fmt.Fprintf(&b, "identity digest:   %s\n", orDash(row.IdentityDigest))
	if row.WorkingDirectory != "" {
		fmt.Fprintf(&b, "working directory: %s\n", row.WorkingDirectory)
	}
	if row.UpstreamModelID != "" {
		fmt.Fprintf(&b, "upstream model id: %s\n", row.UpstreamModelID)
	}

	b.WriteString("\nCapabilities (operator-declared — NOT verified by llmmgr)\n")
	if len(row.DeclaredCaps) == 0 {
		b.WriteString("  (none declared)\n")
	} else {
		fmt.Fprintf(&b, "  %s\n", strings.Join(row.DeclaredCaps, ", "))
	}

	b.WriteString("\nHealth Check\n")
	fmt.Fprintf(&b, "  path:            %s\n", orDash(row.HealthPath))
	fmt.Fprintf(&b, "  ready statuses:  %s\n", formatIntList(row.HealthReadyStatus))
	fmt.Fprintf(&b, "  loading statuses:%s\n", " "+formatIntList(row.HealthLoading))
	fmt.Fprintf(&b, "  startup timeout: %s\n", orDash(row.HealthTimeout))

	b.WriteString("\nResources & Scheduling\n")
	if row.SchedulingSummary != "" {
		fmt.Fprintf(&b, "  policy:          %s\n", row.SchedulingSummary)
	}
	if row.Resources.RAMMiB > 0 {
		fmt.Fprintf(&b, "  ram_mib:         %d\n", row.Resources.RAMMiB)
	}
	if row.Resources.VRAMMiB > 0 {
		fmt.Fprintf(&b, "  vram_mib:        %d\n", row.Resources.VRAMMiB)
	}
	if row.Resources.GPUIndex != nil {
		fmt.Fprintf(&b, "  gpu_index:       %d\n", *row.Resources.GPUIndex)
	}
	if row.Resources.Exclusive != nil {
		fmt.Fprintf(&b, "  exclusive:       %v\n", *row.Resources.Exclusive)
	}
	if row.Resources.RAMMiB == 0 && row.Resources.VRAMMiB == 0 && row.Resources.GPUIndex == nil && row.Resources.Exclusive == nil {
		b.WriteString("  explicit limits: none (defaults to conservative scheduling)\n")
	}

	b.WriteString("\nDefaults\n")
	hasDefaults := false
	if row.Defaults.ContextSize > 0 {
		fmt.Fprintf(&b, "  context_size:    %d\n", row.Defaults.ContextSize)
		hasDefaults = true
	}
	if row.Defaults.GPULayers != nil {
		fmt.Fprintf(&b, "  gpu_layers:      %d\n", *row.Defaults.GPULayers)
		hasDefaults = true
	}
	if row.Defaults.Threads > 0 {
		fmt.Fprintf(&b, "  threads:         %d\n", row.Defaults.Threads)
		hasDefaults = true
	}
	if row.Defaults.BatchSize > 0 {
		fmt.Fprintf(&b, "  batch_size:      %d\n", row.Defaults.BatchSize)
		hasDefaults = true
	}
	if row.Defaults.ParallelSlots > 0 {
		fmt.Fprintf(&b, "  parallel_slots:  %d\n", row.Defaults.ParallelSlots)
		hasDefaults = true
	}
	if !hasDefaults {
		b.WriteString("  (none)\n")
	}

	b.WriteString("\nArgs Template\n")
	if len(row.Args) == 0 {
		b.WriteString("  (none)\n")
	} else {
		fmt.Fprintf(&b, "  %s\n", strings.Join(row.Args, " "))
	}
	if len(row.OptionalArgs) > 0 {
		b.WriteString("\nOptional Arg Groups\n")
		for _, g := range row.OptionalArgs {
			fmt.Fprintf(&b, "  when %-14s -> %s\n", g.When, strings.Join(g.Args, " "))
		}
	}

	b.WriteString("\nEnvironment (sensitive values redacted)\n")
	if len(row.Environment) == 0 {
		b.WriteString("  (none)\n")
	} else {
		for _, kv := range row.Environment {
			fmt.Fprintf(&b, "  %s\n", kv)
		}
	}

	b.WriteString("\nLifecycle\n")
	b.WriteString("  Managed actions (install/update/rollback/pin/prune/remove/activate/build/bundle)\n")
	b.WriteString("  are disabled. Edit external-engines.toml and press r to reload.\n")
	return b.String()
}

// externalBannerLines returns the rendered validation warning banner lines
// shown above the External Engines table when external-engines.toml currently
// fails parsing or validation. Shared by viewEngines and mouse.go tableGeometry
// so mouse row hit-testing never drifts.
func (m *Model) externalBannerLines() []string {
	if m.engines.view != 2 || strings.TrimSpace(m.engines.externalErr) == "" {
		return nil
	}
	w := m.paneTableWidth()
	cfgPath := m.engines.externalConfigPath
	if cfgPath == "" && m.svc != nil {
		cfgPath = m.svc.BasePaths().ExternalEnginesFile()
	}
	head := errStyle.Render(truncateLine(fmt.Sprintf("✗ external-engines.toml validation failed (%s) — fix file & press r to reload", cfgPath), w))
	detail := warnStyle.Render(truncateLine("  "+strings.ReplaceAll(strings.TrimSpace(m.engines.externalErr), "\n", " · "), w))
	return []string{head, detail}
}

func externalStatusBadge(status string) string {
	switch status {
	case "available":
		return badge("ok", "available")
	case "disabled":
		return badge("muted", "disabled")
	case "missing":
		return badge("warn", "missing")
	case "invalid":
		return badge("err", "invalid")
	default:
		return badge("muted", orDash(status))
	}
}

// viewEngines renders the active engines view.
func (m *Model) viewEngines() string {
	if m.engines.view == 0 {
		installed := m.engines.filteredInstalled()
		rows := make([][]string, 0, len(installed))
		for _, v := range installed {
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
			update := orDash(m.engines.available[in.Name+"/"+in.Variant])
			row := []string{in.Name, in.Variant, in.Version, update, state}
			if m.width >= 100 {
				row = append(row, formatEngineOrigin(in.Origin), ShortDigest(in.Digest), in.Backend)
			}
			if m.width >= 130 {
				row = append(row, in.Adapter, in.Linkage, in.InstalledAt)
			}
			rows = append(rows, row)
		}
		columns := []string{"name", "variant", "installed", "update", "status"}
		if m.width >= 100 {
			columns = append(columns, "origin", "digest", "backend")
		}
		if m.width >= 130 {
			columns = append(columns, "adapter", "linkage", "installed at")
		}
		header := m.engineHeader(m.engines.registryStatus+" · R check registry only · r reload local", len(rows))
		return pane("Installed Engines · [Installed] · Recipes · External", true, header+renderTable(
			columns, rows, m.engines.cursor, m.tableRows(), m.paneTableWidth()), m.width, m.bodyBudget())
	}
	if m.engines.view == 2 {
		extRows := m.engines.filteredExternal()
		rows := make([][]string, 0, len(extRows))
		for _, r := range extRows {
			caps := "none"
			if len(r.DeclaredCaps) > 0 {
				caps = strings.Join(r.DeclaredCaps, ",")
			}
			execCell := r.Executable
			if r.Notes != "" && !r.Available && r.Enabled {
				execCell = r.Executable + " (" + r.Notes + ")"
			}
			row := []string{
				r.Name,
				externalStatusBadge(r.Status),
				orDash(r.Backend),
				orDash(strings.Join(r.Formats, ",")),
				orDash(execCell),
				caps,
			}
			if m.width >= 110 {
				row = append(row, orDash(r.HealthPath), r.Policy)
			}
			rows = append(rows, row)
		}
		columns := []string{"name", "status", "backend", "formats", "executable", "declared caps (operator)"}
		if m.width >= 110 {
			columns = append(columns, "health", "policy")
		}
		cfgPath := m.engines.externalConfigPath
		if cfgPath == "" && m.svc != nil {
			cfgPath = m.svc.BasePaths().ExternalEnginesFile()
		}
		headerSummary := fmt.Sprintf("external (user-managed) · capabilities are operator-declared · config: %s", orDash(cfgPath))
		header := m.engineHeader(headerSummary, len(rows))
		banner := m.externalBannerLines()
		bannerBlock := ""
		if len(banner) > 0 {
			bannerBlock = strings.Join(banner, "\n") + "\n"
		}
		body := header + bannerBlock
		if len(rows) == 0 && m.engines.filter == "" {
			body += mutedStyle.Render(truncateLine(
				fmt.Sprintf("  (no external engines configured — add [engines.<name>] blocks to %s and press r)", orDash(cfgPath)),
				m.paneTableWidth()))
		} else {
			body += renderTable(columns, rows, m.engines.cursor, max(1, m.tableRows()-len(banner)), m.paneTableWidth())
		}
		return pane("External Engines (user-managed) · Installed · Recipes · [External]", true, body, m.width, m.bodyBudget())
	}
	recipes := m.engines.filteredRecipes()
	rows := make([][]string, 0, len(recipes))
	for _, v := range recipes {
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
	headerText := fmt.Sprintf("mode: %s · compatible only: %v · r reload local · S sync local recipes · h actions",
		orDash(m.engines.modeFilter), yesNo(m.engines.compatOnly))
	header := m.engineHeader(headerText, len(rows))
	return pane("Recipe Catalog · Installed · [Recipes] · External", true, header+renderTable(
		[]string{"recipe", "mode", "backend", "linkage", "version", "rev", "host compat"},
		rows, m.engines.cursor, m.tableRows(), m.paneTableWidth()), m.width, m.bodyBudget())
}

func (m *Model) runSelectedEngineJob(selected bool, action string, fn func(context.Context) (string, error)) tea.Cmd {
	if !selected {
		m.setStatusErr("no engine selected")
		return nil
	}
	return m.startJob(action, func(ctx context.Context, _ jobEmitter) (any, error) {
		return fn(ctx)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("%s: %v", action, err)
			return nil
		}
		if msg, _ := value.(string); msg != "" {
			m.setStatus("%s", msg)
		}
		return m.refreshEngineCatalog()
	})
}
