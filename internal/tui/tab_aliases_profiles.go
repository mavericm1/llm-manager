package tui

// Aliases & Profiles tab: the UNIFIED alias table — every alias across all
// three sources (downloadableModels.json catalog entries, modelInventory.json
// per-set aliases and the aliases.toml global aliases) in one filterable,
// source-cycled table with context-aware actions — plus named runtime
// profiles (the full `llmmgr profile` surface: list, show, set, rm with
// EVERY runtime option and the fingerprint display).

import (
	"context"
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Unified alias sources (the source badge / filter vocabulary).
const (
	aliasSourceCatalog = "catalog"
	aliasSourceModel   = "model"
	aliasSourceGlobal  = "global"
)

// aliasSourceCycle is the f-key cycle: all → catalog → model → global.
var aliasSourceCycle = []string{"all", aliasSourceCatalog, aliasSourceModel, aliasSourceGlobal}

// unifiedAliasRow is one row of the unified alias table: one alias of any
// source, carrying the full payload of its origin for the context-aware
// actions.
type unifiedAliasRow struct {
	// Name is the alias / catalog ID / model-set alias.
	Name string
	// Source is aliasSourceCatalog, aliasSourceModel or aliasSourceGlobal.
	Source string
	// Target is the catalog HF ref, the model display ID or the global
	// hf_ref.
	Target string
	// Details summarizes the source record (quant, engine policy, ctx,
	// digest, description …).
	Details string

	// Set is the local model set payload (model rows).
	Set store.ModelSet
	// Model is the downloadableModels.json entry (catalog rows).
	Model store.DownloadableModel
	// Entry is the aliases.toml entry (global rows).
	Entry config.AliasEntry

	HasSet   bool
	HasModel bool
	HasEntry bool
}

// aliasesProfilesState is the tab state.
type aliasesProfilesState struct {
	// view is 0 = aliases, 1 = profiles.
	view     int
	aliases  []AliasRow
	unified  []unifiedAliasRow
	profiles []profiles.Profile
	cursor   int
	// filter is the inline ( / ) case-insensitive substring filter over
	// Name, Source, Target and Details of the unified alias table.
	filter string
	// sourceFilter is the f-cycled source filter ("all" or one source).
	sourceFilter string
	loaded       bool
}

// refreshAliasesProfiles reloads all four documents (aliases.toml,
// modelInventory.json, downloadableModels.json, profiles.toml) with
// lightweight synchronous reads so the unified table is fresh after every
// edit/delete.
// refreshAliasesProfiles reloads all four backing sources from disk
// (aliases.toml, downloadableModels.json, modelInventory.json and
// profiles.toml).
func (m *Model) refreshAliasesProfiles() tea.Cmd {
	st := &m.aliasesProfiles
	ctx := context.Background()

	// Reload aliases.toml from disk so CLI edits appear on tab switch / F5.
	if err := m.svc.ReloadAliases(); err != nil {
		m.setStatusErr("aliases: %v", err)
	}
	st.aliases = m.svc.ListAliases()

	// Catalog entries (downloadableModels.json, sorted by ID).
	st.unified = nil
	if doc, err := m.svc.Stores().DownloadableModels().Read(ctx); err != nil {
		m.setStatusErr("catalog: %v", err)
	} else {
		for _, id := range sortedCatalogIDs(doc) {
			st.unified = append(st.unified, unifiedCatalogRow(doc.Models[id]))
		}
	}

	// Per-set aliases (modelInventory.json): one row per (alias, set).
	if sets, err := m.svc.ListModels(ctx); err != nil {
		m.setStatusErr("models: %v", err)
	} else {
		for _, s := range sets {
			for _, alias := range s.Aliases {
				st.unified = append(st.unified, unifiedModelRow(alias, s))
			}
		}
	}

	// Global alias entries (aliases.toml).
	for _, row := range st.aliases {
		st.unified = append(st.unified, unifiedGlobalRow(row))
	}
	sort.SliceStable(st.unified, func(i, j int) bool {
		if st.unified[i].Name != st.unified[j].Name {
			return st.unified[i].Name < st.unified[j].Name
		}
		return st.unified[i].Source < st.unified[j].Source
	})

	// Profiles (profiles.toml).
	doc, err := profiles.LoadProfiles(m.svc.profilesPath())
	if err != nil {
		m.setStatusErr("profiles: %v", err)
		return nil
	}
	st.profiles = profiles.List(doc)
	st.loaded = true
	if st.cursor >= len(st.filteredUnified()) && st.view == 0 {
		st.cursor = 0
	}
	return nil
}

// unifiedCatalogRow builds one catalog-source alias row.
func unifiedCatalogRow(mm store.DownloadableModel) unifiedAliasRow {
	details := []string{}
	if mm.Quant != "" {
		details = append(details, mm.Quant)
	}
	if mm.EnginePolicy != "" {
		details = append(details, mm.EnginePolicy)
	}
	if mm.RuntimeOptions != nil {
		if opts, err := profiles.FromMap(mm.RuntimeOptions); err == nil && opts.ContextSize > 0 {
			details = append(details, fmt.Sprintf("ctx=%d", opts.ContextSize))
		}
	}
	if !mm.RouterExposed {
		details = append(details, "router=no")
	}
	return unifiedAliasRow{
		Name:     mm.ID,
		Source:   aliasSourceCatalog,
		Target:   mm.HFRef,
		Details:  strings.Join(details, " "),
		Model:    mm,
		HasModel: true,
	}
}

// unifiedModelRow builds one model-source alias row (one per alias, set).
func unifiedModelRow(alias string, set store.ModelSet) unifiedAliasRow {
	return unifiedAliasRow{
		Name:    alias,
		Source:  aliasSourceModel,
		Target:  ModelDisplayID(set),
		Details: ShortDigest(set.SetDigest) + " " + set.Format,
		Set:     set,
		HasSet:  true,
	}
}

// unifiedGlobalRow builds one global-source alias row (aliases.toml).
func unifiedGlobalRow(row AliasRow) unifiedAliasRow {
	details := strings.TrimSpace(row.Entry.Quant + " " + row.Entry.Description)
	return unifiedAliasRow{
		Name:     row.Name,
		Source:   aliasSourceGlobal,
		Target:   row.Entry.HFRef,
		Details:  details,
		Entry:    row.Entry,
		HasEntry: true,
	}
}

// filteredUnified applies the source filter (f) and the inline filter ( / )
// to the unified table.
func (st aliasesProfilesState) filteredUnified() []unifiedAliasRow {
	rows := st.unified
	if src := st.sourceFilter; src != "" && src != "all" {
		filtered := make([]unifiedAliasRow, 0, len(rows))
		for _, r := range rows {
			if r.Source == src {
				filtered = append(filtered, r)
			}
		}
		rows = filtered
	}
	if f := strings.ToLower(strings.TrimSpace(st.filter)); f != "" {
		filtered := make([]unifiedAliasRow, 0, len(rows))
		for _, r := range rows {
			hay := strings.ToLower(r.Name + " " + r.Source + " " + r.Target + " " + r.Details)
			if strings.Contains(hay, f) {
				filtered = append(filtered, r)
			}
		}
		rows = filtered
	}
	return rows
}

// selectedUnifiedRow returns the cursor-selected filtered alias row.
func (m *Model) selectedUnifiedRow() (unifiedAliasRow, bool) {
	rows := m.aliasesProfiles.filteredUnified()
	if m.aliasesProfiles.cursor >= len(rows) {
		return unifiedAliasRow{}, false
	}
	return rows[m.aliasesProfiles.cursor], true
}

// cycleAliasSource cycles the source filter (all → catalog → model →
// global) and resets the cursor.
func (m *Model) cycleAliasSource() {
	idx := 0
	for i, s := range aliasSourceCycle {
		if s == m.aliasesProfiles.sourceFilter {
			idx = i
		}
	}
	m.aliasesProfiles.sourceFilter = aliasSourceCycle[(idx+1)%len(aliasSourceCycle)]
	m.aliasesProfiles.cursor = 0
	m.setStatus("alias source: %s", m.aliasesProfiles.sourceFilter)
}

// updateAliasesProfiles routes the tab keys.
func (m *Model) updateAliasesProfiles(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "j", "down":
		m.moveAPCursor(1)
		return m, nil
	case "k", "up":
		m.moveAPCursor(-1)
		return m, nil
	case "g":
		m.aliasesProfiles.cursor = 0
		return m, nil
	case "G":
		m.jumpAPCursorBottom()
		return m, nil
	case "v", "[", "]":
		m.aliasesProfiles.view = 1 - m.aliasesProfiles.view
		m.aliasesProfiles.cursor = 0
		return m, m.refreshAliasesProfiles()
	case "n", "a":
		if m.aliasesProfiles.view == 0 {
			return m, m.openAliasForm()
		}
		return m, m.openProfileForm("", false)
	case "C": // add a new catalog entry (downloadableModels.json)
		if m.aliasesProfiles.view == 0 {
			return m, m.openCatalogForm(m.catalogPrefillForNewEntry())
		}
		return m, nil
	case "e":
		if m.aliasesProfiles.view == 1 {
			return m, m.openEditProfileForm()
		}
		row, ok := m.selectedUnifiedRow()
		if !ok {
			m.setStatusErr("no alias selected")
			return m, nil
		}
		return m, m.editUnifiedRow(row)
	case "d":
		if m.aliasesProfiles.view == 1 {
			return m, m.openDeleteProfileConfirm()
		}
		row, ok := m.selectedUnifiedRow()
		if !ok {
			m.setStatusErr("no alias selected")
			return m, nil
		}
		return m, m.deleteUnifiedRow(row)
	}
	if m.aliasesProfiles.view == 0 {
		return m.updateAliasesView(key)
	}
	return m.updateProfilesView(key)
}

// editUnifiedRow runs the source-aware edit action of one alias row.
func (m *Model) editUnifiedRow(row unifiedAliasRow) tea.Cmd {
	switch row.Source {
	case aliasSourceGlobal:
		return m.openAliasEditForm(row.Name, row.Name, row.Entry)
	case aliasSourceModel:
		if row.HasSet {
			return m.openSetAliasesForm(row.Set)
		}
	case aliasSourceCatalog:
		if row.HasModel {
			return m.openCatalogForm(catalogPrefillFromEntry(row.Model))
		}
	}
	m.setStatusErr("%s row: no editable payload", row.Source)
	return nil
}

// deleteUnifiedRow runs the source-aware delete action of one alias row.
func (m *Model) deleteUnifiedRow(row unifiedAliasRow) tea.Cmd {
	switch row.Source {
	case aliasSourceGlobal:
		return m.openDeleteGlobalAliasConfirm(row.Name)
	case aliasSourceCatalog:
		if row.HasModel {
			return m.openDeleteCatalogEntryConfirm(row.Model.ID)
		}
	default:
		m.setStatusErr("%s rows are edited from the Models tab (a)", row.Source)
	}
	return nil
}

// moveAPCursor moves the selection within the active view.
func (m *Model) moveAPCursor(delta int) {
	count := len(m.aliasesProfiles.filteredUnified())
	if m.aliasesProfiles.view == 1 {
		count = len(m.aliasesProfiles.profiles)
	}
	next := m.aliasesProfiles.cursor + delta
	if next < 0 {
		next = 0
	}
	if next > count-1 {
		next = count - 1
	}
	m.aliasesProfiles.cursor = next
}

// jumpAPCursorBottom moves the selection to the last row of the active
// view (the G key).
func (m *Model) jumpAPCursorBottom() {
	count := len(m.aliasesProfiles.filteredUnified())
	if m.aliasesProfiles.view == 1 {
		count = len(m.aliasesProfiles.profiles)
	}
	if count > 0 {
		m.aliasesProfiles.cursor = count - 1
	}
}

// updateAliasesView routes the unified-aliases-view keys.
func (m *Model) updateAliasesView(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch key.String() {
	case "f": // cycle the source filter: all → catalog → model → global
		m.cycleAliasSource()
		return m, nil
	case "/":
		m.inputMode = "filter aliases"
		m.input.SetValue(m.aliasesProfiles.filter)
		m.input.Focus()
		return m, nil
	}
	row, ok := m.selectedUnifiedRow()
	if !ok {
		return m, nil
	}
	switch key.String() {
	case "p": // pull (global + catalog rows)
		if row.HasEntry {
			return m, m.openPullForm(row.Name)
		}
		if row.HasModel {
			return m, m.openPullForm(catalogPullRef(row.Model))
		}
	case "q": // quants of the global alias' repo
		if row.HasEntry {
			return m, m.openQuantsForm(row.Name)
		}
	case "r": // run the selected alias
		switch {
		case row.HasModel:
			return m, m.openRunFormFromCatalog(row.Model)
		case row.HasSet, row.HasEntry:
			return m, m.openRunForm(row.Name)
		}
	case "enter":
		switch {
		case row.HasEntry: // global: quants of the alias' repo
			return m, m.openQuantsForm(row.Name)
		case row.HasSet: // model: inspect the set
			return m, m.inspectModel(row.Set)
		case row.HasModel: // catalog: full entry detail viewer
			return m, m.openModal(newViewerModal("Catalog — "+row.Model.ID,
				formatCatalogEntryDetail(row.Model, "live status: see [5] Catalog"), m.width, m.height))
		}
	case "c": // add the model set to the catalog
		if row.HasSet {
			return m, m.openCatalogForm(catalogPrefillFromSet(row.Set))
		}
	case "t": // toggle router-exposed (catalog rows)
		if row.HasModel {
			return m, m.toggleCatalogExposedJob(row.Model.ID)
		}
	}
	return m, nil
}

// catalogPullRef builds the pull reference of one catalog entry (quant
// suffix only when the ref does not already carry one).
func catalogPullRef(mm store.DownloadableModel) string {
	ref := mm.HFRef
	if q := strings.TrimSpace(mm.Quant); q != "" && !refCarriesQuantSuffixPublic(ref) {
		ref += ":" + q
	}
	return ref
}

// openDeleteGlobalAliasConfirm confirms a global alias deletion.
func (m *Model) openDeleteGlobalAliasConfirm(name string) tea.Cmd {
	svc := m.svc
	return m.openModal(&confirmModal{
		title: "Delete alias",
		body:  fmt.Sprintf("Delete alias %q from aliases.toml?", name),
		onConfirm: func(m *Model) tea.Cmd {
			if err := svc.DeleteAlias(name); err != nil {
				m.setStatusErr("alias: %v", err)
				return nil
			}
			m.setStatus("alias %s deleted", name)
			m.refreshAliasesProfiles()
			return nil
		},
	})
}

// openDeleteCatalogEntryConfirm confirms a catalog entry deletion (the
// model files themselves are never touched).
func (m *Model) openDeleteCatalogEntryConfirm(id string) tea.Cmd {
	svc := m.svc
	return m.openModal(&confirmModal{
		title: "Remove catalog entry",
		body:  fmt.Sprintf("Remove catalog entry %q?\nThe model files themselves are NOT touched.", id),
		onConfirm: func(m *Model) tea.Cmd {
			return m.startJob("catalog rm", func(ctx context.Context, _ jobEmitter) (any, error) {
				return nil, svc.RemoveCatalogEntry(ctx, id)
			}, func(_ any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("catalog rm: %v", err)
					return nil
				}
				m.setStatus("removed %s", id)
				return m.refreshAliasesProfiles()
			})
		},
	})
}

// toggleCatalogExposedJob flips one catalog entry's router-exposed flag
// and refreshes both catalog-backed views.
func (m *Model) toggleCatalogExposedJob(id string) tea.Cmd {
	svc := m.svc
	return m.startJob("toggle", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ToggleCatalogExposed(ctx, id)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("toggle: %v", err)
			return nil
		}
		exposed, _ := value.(bool)
		m.setStatus("%s router-exposed: %v", id, exposed)
		return m.refreshAliasesProfiles()
	})
}

// updateProfilesView routes the profiles-view keys.
func (m *Model) updateProfilesView(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.aliasesProfiles.cursor >= len(m.aliasesProfiles.profiles) {
		if key.String() == "r" {
			return m, m.refreshAliasesProfiles()
		}
		return m, nil
	}
	p := m.aliasesProfiles.profiles[m.aliasesProfiles.cursor]
	switch key.String() {
	case "r": // refresh
		return m, m.refreshAliasesProfiles()
	case "enter", "s":
		m.openModal(newViewerModal("Profile — "+p.Name, formatProfileDetail(p), m.width, m.height))
	}
	return m, nil
}

// formatProfileDetail renders one profile with its options and
// fingerprint.
func formatProfileDetail(p profiles.Profile) string {
	var b strings.Builder
	fmt.Fprintf(&b, "name:        %s\n", p.Name)
	fmt.Fprintf(&b, "description: %s\n", orDash(p.Description))
	fmt.Fprintf(&b, "updated:     %s\n", orDash(p.UpdatedAt))
	fmt.Fprintf(&b, "fingerprint: %s\n\n", profiles.Fingerprint(p.Options))
	b.WriteString(formatRuntimeOptions(p.Options))
	return b.String()
}

// formatRuntimeOptions renders one normalized runtime option set.
func formatRuntimeOptions(opts adapters.RuntimeOptions) string {
	var b strings.Builder
	fmt.Fprintf(&b, "ctx:             %d\n", opts.ContextSize)
	fmt.Fprintf(&b, "threads:         %d\n", opts.Threads)
	gl := "engine default"
	if opts.GPULayers != nil {
		gl = fmt.Sprintf("%d", *opts.GPULayers)
	}
	fmt.Fprintf(&b, "gpu-layers:     %s\n", gl)
	fa := "engine default"
	if opts.FlashAttention != nil {
		fa = map[bool]string{true: "on", false: "off"}[*opts.FlashAttention]
	}
	fmt.Fprintf(&b, "flash-attention: %s\n", fa)
	fmt.Fprintf(&b, "slots:           %d\n", opts.ParallelSlots)
	fmt.Fprintf(&b, "batch:           %d\n", opts.BatchSize)
	fmt.Fprintf(&b, "kv-cache-type-k: %s\n", orDash(opts.KVCacheTypeK))
	fmt.Fprintf(&b, "kv-cache-type-v: %s\n", orDash(opts.KVCacheTypeV))
	fmt.Fprintf(&b, "embeddings:      %v\n", opts.Embeddings)
	fmt.Fprintf(&b, "vision:          %v\n", opts.Vision)
	fmt.Fprintf(&b, "extra-arg:       %s\n", orDash(strings.Join(opts.ExtraArgs, " ")))
	return b.String()
}

// openAliasForm adds one global alias (aliases.toml). When an alias-list row
// is selected, its payload prefills the form: the HF ref and quant carry over
// and the description seeds the free-text field; the alias name stays empty
// so the user types a fresh one.
func (m *Model) openAliasForm() tea.Cmd {
	pre := config.AliasEntry{}
	if row, ok := m.selectedUnifiedRow(); ok {
		switch {
		case row.HasEntry:
			pre.HFRef = row.Entry.HFRef
			pre.Quant = strings.ToLower(strings.TrimSpace(row.Entry.Quant))
			pre.Description = strings.TrimSpace(row.Entry.Description)
		case row.HasModel:
			if strings.HasPrefix(row.Model.HFRef, store.RefPrefixHub) {
				pre.HFRef = row.Model.HFRef
				pre.Quant = strings.ToLower(strings.TrimSpace(row.Model.Quant))
				pre.Description = strings.TrimSpace(row.Model.Description)
			}
		case row.HasSet:
			if strings.HasPrefix(row.Set.Source, store.RefPrefixHub) {
				pre.HFRef = row.Set.Source
				pre.Quant = strings.ToLower(strings.TrimSpace(row.Set.Quant))
			}
		}
	}
	return m.openAliasEditForm("", "", pre)
}

// openAliasEditForm is the shared alias add/edit form.
func (m *Model) openAliasEditForm(name, originalName string, entry config.AliasEntry) tea.Cmd {
	title := "Add alias (aliases.toml)"
	if originalName != "" {
		title = "Edit alias — " + originalName
	}
	hfRefField := attachModelPicker(
		newRequiredTextField("hf_ref", entry.HFRef, "hf:<org>/<repo> · Ctrl+L or [Pick] to choose a local hf: model"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openLocalModelPicker(fm, localModelPickOpts{
				title:  "Select Local HF Model (hf_ref)",
				hfOnly: true,
				onPickSet: func(m *Model, fm *formModal, set store.ModelSet, _ bool) {
					if rf := fm.findField("hf_ref"); rf != nil {
						rf.input.SetValue(set.Source)
					}
					if qf := fm.findField("quant"); qf != nil {
						qf.input.SetValue(strings.ToLower(strings.TrimSpace(set.Quant)))
					}
					m.setStatus("selected model %s", CatalogIDForSet(set))
				},
			})
		},
	)
	f := &formModal{
		title: title,
		fields: []formField{
			newRequiredTextField("name", name, "alias name"),
			hfRefField,
			newTextField("quant", entry.Quant, "default quantization (optional)"),
			newTextField("description", entry.Description, "human-readable description (optional)"),
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			aliasName := strings.TrimSpace(values["name"])
			hfRef := strings.TrimSpace(values["hf_ref"])
			if aliasName == "" || hfRef == "" {
				m.setStatusErr("alias: name and hf_ref are required")
				return nil
			}
			svc := m.svc
			newEntry := config.AliasEntry{
				HFRef:       hfRef,
				Quant:       strings.TrimSpace(values["quant"]),
				Description: strings.TrimSpace(values["description"]),
			}
			if originalName != "" && originalName != aliasName {
				// Rename: ONE atomic save (never delete-then-set, which
				// could lose the alias when the second save fails).
				if err := svc.RenameAlias(originalName, aliasName, newEntry); err != nil {
					m.setStatusErr("alias: %v", err)
					return nil
				}
			} else if err := svc.SetAlias(aliasName, newEntry); err != nil {
				m.setStatusErr("alias: %v", err)
				return nil
			}
			m.setStatus("alias %s saved", aliasName)
			m.refreshAliasesProfiles()
			return nil
		},
	}
	return m.openModal(f)
}

// openProfileForm adds one runtime profile (every profile option).
func (m *Model) openProfileForm(name string, existing bool) tea.Cmd {
	fields := []formField{
		newRequiredTextField("name", name, "profile name"),
		newTextField("description", "", "human-readable description (optional)"),
	}
	fields = append(fields, runtimeFormFields()...)
	title := "Add profile (profile set)"
	if existing {
		title = "Edit profile — " + name
	}
	f := &formModal{
		title:  title,
		fields: fields,
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			profileName := strings.TrimSpace(values["name"])
			if profileName == "" {
				m.setStatusErr("profile: name is required")
				return nil
			}
			opts, err := runtimeOptionsFromForm(values, checks)
			if err != nil {
				m.setStatusErr("%v", err)
				return nil
			}
			normalized, err := profiles.NormalizeOptions(opts)
			if err != nil {
				m.setStatusErr("profile: %v", err)
				return nil
			}
			svc := m.svc
			p := profiles.Profile{
				Name:        profileName,
				Description: strings.TrimSpace(values["description"]),
				Options:     normalized,
			}
			if err := svc.SaveProfile(p); err != nil {
				m.setStatusErr("profile: %v", err)
				return nil
			}
			m.setStatus("profile %s saved (fingerprint %s)", profileName, profiles.Fingerprint(normalized))
			m.refreshAliasesProfiles()
			return nil
		},
	}
	return m.openModal(f)
}

// openEditProfileForm edits the cursor-selected profile.
func (m *Model) openEditProfileForm() tea.Cmd {
	if m.aliasesProfiles.cursor >= len(m.aliasesProfiles.profiles) {
		m.setStatusErr("no profile selected")
		return nil
	}
	p := m.aliasesProfiles.profiles[m.aliasesProfiles.cursor]
	f := &formModal{
		title:  "Edit profile — " + p.Name,
		fields: nil, // built below
	}
	fields := []formField{
		newRequiredTextField("name", p.Name, "profile name"),
		newTextField("description", p.Description, "human-readable description (optional)"),
	}
	rtFields := runtimeFormFields()
	applyPresetToForm(rtFields, presetOptionsFrom(p.Options))
	fields = append(fields, rtFields...)
	f.fields = fields
	f.onSubmit = func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
		profileName := strings.TrimSpace(values["name"])
		if profileName == "" {
			m.setStatusErr("profile: name is required")
			return nil
		}
		opts, err := runtimeOptionsFromForm(values, checks)
		if err != nil {
			m.setStatusErr("%v", err)
			return nil
		}
		normalized, err := profiles.NormalizeOptions(opts)
		if err != nil {
			m.setStatusErr("profile: %v", err)
			return nil
		}
		svc := m.svc
		renamed := profileName != p.Name
		if renamed {
			// Atomic rename: the new profile is validated + installed
			// and the old one removed in a SINGLE save — a failed
			// validation never loses the old profile.
			if err := svc.RenameProfile(p.Name, profileName, profiles.Profile{
				Name:        profileName,
				Description: strings.TrimSpace(values["description"]),
				Options:     normalized,
			}); err != nil {
				m.setStatusErr("profile: %v", err)
				return nil
			}
		} else if err := svc.SaveProfile(profiles.Profile{
			Name:        profileName,
			Description: strings.TrimSpace(values["description"]),
			Options:     normalized,
		}); err != nil {
			m.setStatusErr("profile: %v", err)
			return nil
		}
		if renamed {
			m.setStatus("profile renamed %s → %s (fingerprint %s)", p.Name, profileName, profiles.Fingerprint(normalized))
		} else {
			m.setStatus("profile %s saved (fingerprint %s)", profileName, profiles.Fingerprint(normalized))
		}
		m.refreshAliasesProfiles()
		return nil
	}
	return m.openModal(f)
}

// presetOptionsFrom adapts a normalized option set onto the form preset.
func presetOptionsFrom(opts adapters.RuntimeOptions) presetOptions {
	return presetOptions{
		ContextSize: opts.ContextSize,
		Threads:     opts.Threads,
		GPULayers:   opts.GPULayers,
		Flash:       opts.FlashAttention,
		Slots:       opts.ParallelSlots,
		Batch:       opts.BatchSize,
		KVK:         opts.KVCacheTypeK,
		KVV:         opts.KVCacheTypeV,
		Embeddings:  opts.Embeddings,
		Vision:      opts.Vision,
		ExtraArgs:   opts.ExtraArgs,
	}
}

// openDeleteProfileConfirm confirms a profile deletion.
func (m *Model) openDeleteProfileConfirm() tea.Cmd {
	if m.aliasesProfiles.cursor >= len(m.aliasesProfiles.profiles) {
		m.setStatusErr("no profile selected")
		return nil
	}
	name := m.aliasesProfiles.profiles[m.aliasesProfiles.cursor].Name
	svc := m.svc
	return m.openModal(&confirmModal{
		title: "Delete profile",
		body:  fmt.Sprintf("Delete profile %q from profiles.toml?", name),
		onConfirm: func(m *Model) tea.Cmd {
			if err := svc.DeleteProfile(name); err != nil {
				m.setStatusErr("profile: %v", err)
				return nil
			}
			m.setStatus("profile %s deleted", name)
			m.refreshAliasesProfiles()
			return nil
		},
	})
}

// aliasSourceBadge renders the semantic source badge of one unified row.
func aliasSourceBadge(source string) string {
	switch source {
	case aliasSourceCatalog:
		return badge("ok", "catalog")
	case aliasSourceModel:
		return badge("active", "model")
	default:
		return badge("pinned", "global")
	}
}

// viewAliasesProfiles renders the active view.
func (m *Model) viewAliasesProfiles() string {
	if m.aliasesProfiles.view == 0 {
		st := m.aliasesProfiles
		filtered := st.filteredUnified()
		rows := make([][]string, 0, len(filtered))
		for _, row := range filtered {
			rows = append(rows, []string{
				row.Name,
				aliasSourceBadge(row.Source),
				row.Target,
				orDash(row.Details),
			})
		}
		srcLabel := st.sourceFilter
		if srcLabel == "" {
			srcLabel = "all"
		}
		headerText := fmt.Sprintf(
			"source: %s · filter: %s  (f source · / filter · n add global · C add catalog · e edit · d delete · p pull · q quants · r/Enter run · c catalog · t router · g/G top/bottom · v profiles)",
			srcLabel, orDash(st.filter))
		header := mutedStyle.Render(truncateLine(headerText, m.paneTableWidth())) + "\n"
		return pane("Aliases (unified: catalog + model + global)", true, header+renderTable(
			[]string{"name", "source", "target", "details"},
			rows, st.cursor, m.tableRows(), m.paneTableWidth()), m.width, m.bodyBudget())
	}
	rows := make([][]string, 0, len(m.aliasesProfiles.profiles))
	for _, p := range m.aliasesProfiles.profiles {
		rows = append(rows, []string{
			p.Name,
			orDash(p.Description),
			ShortDigest(profiles.Fingerprint(p.Options)),
			orDash(p.UpdatedAt),
		})
	}
	header := mutedStyle.Render(truncateLine("n add · e edit · d delete · r refresh · Enter/s show (options + fingerprint) · g/G top/bottom · v aliases", m.paneTableWidth())) + "\n"
	return pane("Runtime Profiles (profile list)", true, header+renderTable(
		[]string{"name", "description", "fingerprint", "updated"},
		rows, m.aliasesProfiles.cursor, m.tableRows(), m.paneTableWidth()), m.width, m.bodyBudget())
}
