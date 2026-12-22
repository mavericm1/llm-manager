package tui

// Catalog tab: the downloadable-model catalog (`catalog add/list/rm`)
// with live provisioning status, router-exposed toggling, server
// hot-reload and the full add/edit form (id, ref, --quant, --revision,
// --description, --engine-policy, --capabilities, --no-router, --profile
// and every runtime option override).

import (
	"context"
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// catalogState is the catalog tab state.
type catalogState struct {
	rows   []CatalogRow
	cursor int
	filter string
	loaded bool
}

// catalogPrefill seeds the catalog add/edit form.
type catalogPrefill struct {
	ID            string
	Ref           string
	Quant         string
	Revision      string
	Description   string
	EnginePolicy  string
	Capabilities  []string
	RouterExposed bool
	ProfileName   string
	// Options carries the persisted runtime options of an edited entry
	// (nil = no persisted options).
	Options  *presetOptions
	Existing bool
	// CloneFrom is the source ID of a clone prefill ("" = not a clone):
	// the modal title names the entry being cloned rather than the new
	// (non-colliding) clone ID.
	CloneFrom string
}

// presetOptions is the parsed preset carried into the form.
type presetOptions struct {
	ProfileName string
	ContextSize int
	Threads     int
	GPULayers   *int
	Flash       *bool
	Slots       int
	Batch       int
	KVK         string
	KVV         string
	Embeddings  bool
	Vision      bool
	ExtraArgs   []string
}

// refreshCatalog reloads the catalog with live provisioning status.
func (m *Model) refreshCatalog() tea.Cmd {
	svc := m.svc
	return m.startJob("catalog", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ListCatalog(ctx)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("catalog: %v", err)
			return nil
		}
		m.catalog.rows, _ = value.([]CatalogRow)
		m.catalog.loaded = true
		if m.catalog.cursor >= len(m.catalog.rows) {
			m.catalog.cursor = max(0, len(m.catalog.rows)-1)
		}
		return nil
	})
}

// filteredRows returns the catalog rows narrowed by the inline filter
// (case-insensitive substring over ID, ref, quant, description and
// status).
func (c catalogState) filteredRows() []CatalogRow {
	f := strings.TrimSpace(c.filter)
	if f == "" {
		return c.rows
	}
	lf := strings.ToLower(f)
	out := make([]CatalogRow, 0, len(c.rows))
	for _, r := range c.rows {
		hay := strings.ToLower(r.Model.ID + " " + r.Model.HFRef + " " + r.Model.Quant + " " +
			r.Model.Description + " " + r.Status)
		if strings.Contains(hay, lf) {
			out = append(out, r)
		}
	}
	return out
}

// selectedCatalogRow returns the cursor-selected (filtered) catalog row.
func (m *Model) selectedCatalogRow() (CatalogRow, bool) {
	rows := m.catalog.filteredRows()
	if m.catalog.cursor >= len(rows) {
		return CatalogRow{}, false
	}
	return rows[m.catalog.cursor], true
}

// catalogPrefillFromSet derives the catalog prefill of one local model set.
func catalogPrefillFromSet(set store.ModelSet) catalogPrefill {
	ref := set.Source
	if !strings.HasPrefix(ref, store.RefPrefixHub) && !strings.HasPrefix(ref, store.RefPrefixLocal) {
		ref = store.RefPrefixSetDigest + set.SetDigest
	}
	return catalogPrefill{
		ID:            CatalogIDForSet(set),
		Ref:           ref,
		Quant:         strings.ToLower(set.Quant),
		EnginePolicy:  "auto",
		RouterExposed: true,
	}
}

// catalogPrefillForNewEntry derives the prefill of the aliases-tab "C"
// (add catalog entry) action: when a row is selected, its payload seeds the
// form. The client-facing ID stays blank so the user types a fresh one —
// submitting must never silently overwrite the source entry.
func (m *Model) catalogPrefillForNewEntry() catalogPrefill {
	pre := catalogPrefill{EnginePolicy: "auto", RouterExposed: true}
	row, ok := m.selectedUnifiedRow()
	if !ok {
		return pre
	}
	switch {
	case row.HasModel:
		p := catalogPrefillFromEntry(row.Model)
		p.ID = ""
		p.Existing = false
		return p
	case row.HasSet:
		p := catalogPrefillFromSet(row.Set)
		p.ID = ""
		return p
	case row.HasEntry:
		pre.Ref = row.Entry.HFRef
		pre.Quant = strings.ToLower(strings.TrimSpace(row.Entry.Quant))
		pre.Description = strings.TrimSpace(row.Entry.Description)
		return pre
	}
	return pre
}

// updateCatalog routes the catalog tab keys.
func (m *Model) updateCatalog(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	count := len(m.catalog.filteredRows())
	switch key.String() {
	case "j", "down":
		if m.catalog.cursor < count-1 {
			m.catalog.cursor++
		}
		return m, nil
	case "k", "up":
		if m.catalog.cursor > 0 {
			m.catalog.cursor--
		}
		return m, nil
	case "g":
		m.catalog.cursor = 0
		return m, nil
	case "G":
		if count > 0 {
			m.catalog.cursor = count - 1
		}
		return m, nil
	case "n", "a": // add
		return m, m.openCatalogForm(catalogPrefill{EnginePolicy: "auto", RouterExposed: true})
	case "/":
		m.inputMode = "filter catalog"
		m.input.SetValue(m.catalog.filter)
		m.input.Focus()
		return m, nil
	case "R": // hot-reload the running server catalog
		return m, m.reloadServerCatalog()
	case "enter": // full catalog-entry detail viewer
		row, ok := m.selectedCatalogRow()
		if !ok {
			return m, nil
		}
		return m, m.openModal(newViewerModal("Catalog — "+row.Model.ID, formatCatalogEntryDetail(row.Model, row.Status), m.width, m.height))
	case "r": // run the selected entry pre-filled (F5 refreshes instead)
		row, ok := m.selectedCatalogRow()
		if !ok {
			m.setStatusErr("no catalog entry selected")
			return m, nil
		}
		return m, m.openRunFormFromCatalog(row.Model)
	}
	row, ok := m.selectedCatalogRow()
	if !ok {
		return m, nil
	}
	switch key.String() {
	case "e": // edit
		return m, m.openCatalogForm(catalogPrefillFromEntry(row.Model))
	case "c": // clone into a new entry (prefilled, non-colliding ID)
		return m, m.openCatalogForm(m.cloneCatalogPrefill(row.Model))
	case "t": // toggle router-exposed
		svc := m.svc
		id := row.Model.ID
		return m, m.startJob("toggle", func(ctx context.Context, _ jobEmitter) (any, error) {
			return svc.ToggleCatalogExposed(ctx, id)
		}, func(value any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("toggle: %v", err)
				return nil
			}
			exposed, _ := value.(bool)
			m.setStatus("%s router-exposed: %v", id, exposed)
			return m.refreshCatalog()
		})
	case "d": // remove
		svc := m.svc
		id := row.Model.ID
		return m, m.openModal(&confirmModal{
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
					return m.refreshCatalog()
				})
			},
		})
	case "p": // pull a missing HF model
		ref := row.Model.HFRef
		if q := strings.TrimSpace(row.Model.Quant); q != "" && !refCarriesQuantSuffixPublic(ref) {
			ref += ":" + q
		}
		return m, m.openPullForm(ref)
	}
	return m, nil
}

// refCarriesQuantSuffixPublic is the exported-shape wrapper of the
// workload.go helper (kept for tab-level clarity).
func refCarriesQuantSuffixPublic(ref string) bool { return refCarriesQuantSuffix(ref) }

// catalogPrefillFromEntry derives the edit prefill of one catalog entry,
// including the persisted runtime profile and options.
func catalogPrefillFromEntry(mm store.DownloadableModel) catalogPrefill {
	p := catalogPrefill{
		ID:            mm.ID,
		Ref:           mm.HFRef,
		Quant:         mm.Quant,
		Revision:      mm.Revision,
		Description:   mm.Description,
		EnginePolicy:  orDash(mm.EnginePolicy),
		Capabilities:  mm.Capabilities,
		RouterExposed: mm.RouterExposed,
		Existing:      true,
	}
	if p.EnginePolicy == "—" {
		p.EnginePolicy = "auto"
	}
	if mm.RuntimeOptions != nil {
		if opts, err := profiles.FromMap(mm.RuntimeOptions); err == nil {
			p.Options = &presetOptions{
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
	}
	return p
}

// cloneCatalogPrefill derives the CLONE prefill of one catalog entry: every
// field of the source (runtime options included) is copied, the source ID
// names the modal title (CloneFrom) and the clone ID defaults to a
// non-colliding "<id>-copy" variant, so submitting the form immediately
// never overwrites the source entry.
func (m *Model) cloneCatalogPrefill(mm store.DownloadableModel) catalogPrefill {
	p := catalogPrefillFromEntry(mm)
	p.Existing = false
	p.CloneFrom = mm.ID
	p.ID = m.uniqueCloneID(mm.ID)
	return p
}

// uniqueCloneID returns the first clone ID for sourceID that is free in the
// loaded catalog: "<id>-copy" first, then "<id>-copy-2", "<id>-copy-3", …
// so repeated clones never collide with each other or with the source.
func (m *Model) uniqueCloneID(sourceID string) string {
	taken := make(map[string]bool, len(m.catalog.rows)+1)
	for _, row := range m.catalog.rows {
		taken[row.Model.ID] = true
	}
	taken[sourceID] = true
	for n := 1; ; n++ {
		cand := sourceID + "-copy"
		if n > 1 {
			cand = fmt.Sprintf("%s-copy-%d", sourceID, n)
		}
		if !taken[cand] {
			return cand
		}
	}
}

// catalogEnginePolicyOptions returns the selectable engine-policy choices for
// the catalog form ("auto" followed by every active, non-revoked installed
// engine "<name>/<variant>") and the index matching current. When editing an
// existing entry whose engine_policy is not currently active (or uses a
// legacy family-only name), that policy is appended and pre-selected so
// saving never silently overwrites it.
func (m *Model) catalogEnginePolicyOptions(current string) ([]string, int) {
	opts := []string{"auto"}
	seen := map[string]bool{"auto": true}
	var views []installer.InstalledView
	if m.svc != nil {
		if list, err := m.svc.ListInstalledEngines(context.Background()); err == nil {
			views = list
		}
	}
	if len(views) == 0 {
		views = m.engines.installed
	}
	for _, v := range views {
		if !v.Active || v.Revoked {
			continue
		}
		name := strings.TrimSpace(v.Install.Name)
		variant := strings.TrimSpace(v.Install.Variant)
		if name == "" {
			continue
		}
		key := name
		if variant != "" {
			key = name + "/" + variant
		}
		if !seen[key] {
			seen[key] = true
			opts = append(opts, key)
		}
	}
	if len(opts) > 2 {
		sort.Strings(opts[1:])
	}
	cur := strings.TrimSpace(current)
	if cur == "" || cur == "—" || cur == "auto" {
		return opts, 0
	}
	for i, o := range opts {
		if o == cur {
			return opts, i
		}
	}
	opts = append(opts, cur)
	return opts, len(opts) - 1
}

// catalogFormState holds mutable discovery state shared by the catalog form's
// model picker, vision toggle, vision note and submit handler.
type catalogFormState struct {
	mmprojs   []LocalMMProj
	lastQuery string
}

// openCatalogForm opens the full catalog add/edit form.
func (m *Model) openCatalogForm(pre catalogPrefill) tea.Cmd {
	policyOpts, policyIdx := m.catalogEnginePolicyOptions(pre.EnginePolicy)
	state := &catalogFormState{}

	refField := attachModelPicker(
		newRequiredTextField("ref", pre.Ref, "hf:/local:/sha256:/alias · Ctrl+L or [Pick] to choose a local model"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openCatalogModelPicker(fm, state)
		},
	)

	fields := []formField{
		newRequiredTextField("id", pre.ID, "catalog ID (client-facing model ID)"),
		refField,
		newTextField("quant", pre.Quant, "quantization (normalized to lowercase)"),
		newTextField("revision", pre.Revision, "pinned revision or ref (default: main)"),
		newTextField("description", pre.Description, "human-readable description"),
		newChoiceField("engine-policy", policyOpts, policyIdx),
		newTextField("capabilities", strings.Join(pre.Capabilities, ","), "e.g. chat,completions,embeddings,vision,multimodal,image_generation"),
		newBoolField("router-exposed", pre.RouterExposed),
		newTextField("profile", pre.ProfileName, "named runtime profile persisted with the entry (optional)"),
	}
	rtFields := runtimeFormFields()

	// Discover local vision projectors for this model: when at least one
	// mmproj file exists, expose a selectable "mmproj" choice right after
	// "vision" ("(auto)" uses the model set's recorded mmproj member).
	var mmprojs []LocalMMProj
	if m.svc != nil && strings.TrimSpace(pre.Ref) != "" {
		query := CatalogModelRef(store.DownloadableModel{
			HFRef:    pre.Ref,
			Quant:    pre.Quant,
			Revision: pre.Revision,
		})
		state.lastQuery = query
		mmprojs = m.svc.ListModelMMProjs(context.Background(), query)
	}
	mmprojIdx := 0
	presetCopy := pre.Options
	if len(mmprojs) >= 1 && presetCopy != nil {
		cp := *presetCopy
		var selected string
		selected, cp.ExtraArgs = extractMMProjFlag(cp.ExtraArgs)
		if selected != "" {
			matched := false
			for i, p := range mmprojs {
				if filepath.Clean(selected) == p.AbsPath || filepath.Base(selected) == p.Filename {
					mmprojIdx = i + 1
					matched = true
					break
				}
			}
			// Preserve an explicit custom --mmproj path that isn't in the
			// discovered directory so editing and saving never silently
			// drops it (mirrors catalogEnginePolicyOptions).
			if !matched {
				mmprojs = append(mmprojs, LocalMMProj{
					AbsPath:  selected,
					Filename: filepath.Base(selected),
				})
				mmprojIdx = len(mmprojs)
			}
		}
		presetCopy = &cp
	}
	state.mmprojs = mmprojs
	if presetCopy != nil {
		applyPresetToForm(rtFields, *presetCopy)
	}
	if len(mmprojs) >= 1 {
		mmField := buildMMProjField(mmprojs, mmprojIdx)
		inserted := false
		withMM := make([]formField, 0, len(rtFields)+1)
		for _, rf := range rtFields {
			withMM = append(withMM, rf)
			if rf.Label == "vision" {
				withMM = append(withMM, mmField)
				inserted = true
			}
		}
		if !inserted {
			withMM = append(withMM, mmField)
		}
		rtFields = withMM
	}
	fields = append(fields, rtFields...)

	title := "Add catalog entry (catalog add)"
	switch {
	case pre.Existing:
		title = "Edit catalog entry — " + pre.ID
	case pre.CloneFrom != "":
		title = "Clone catalog entry — " + pre.CloneFrom
	}
	f := &formModal{
		title:  title,
		fields: fields,
		onBoolToggle: func(fm *formModal, idx int) {
			fld := &fm.fields[idx]
			if fld.Kind != fieldBool {
				return
			}
			switch fld.Label {
			case "vision":
				syncCapabilitySlug(fm, "vision", fld.value)
				if fld.value {
					m.refreshCatalogFormMMProjs(fm, state)
				}
			case "embeddings":
				syncCapabilitySlug(fm, "embeddings", fld.value)
			}
		},
		note: catalogVisionNote(state),
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd {
			return m.submitCatalogForm(pre.Existing, values, checks, choices, state.mmprojs)
		},
	}
	return m.openModal(f)
}

// refreshCatalogFormMMProjs re-discovers local mmproj files for the form's
// current ref/quant/revision whenever the typed query changed since the last
// lookup (so manually typing a ref and checking vision behaves identically
// to choosing one via [Pick]).
func (m *Model) refreshCatalogFormMMProjs(fm *formModal, state *catalogFormState) {
	if m.svc == nil {
		return
	}
	ref := ""
	if rf := fm.findField("ref"); rf != nil {
		ref = rf.text()
	}
	if ref == "" {
		return
	}
	quant := ""
	if qf := fm.findField("quant"); qf != nil {
		quant = qf.text()
	}
	rev := ""
	if rvf := fm.findField("revision"); rvf != nil {
		rev = rvf.text()
	}
	query := CatalogModelRef(store.DownloadableModel{
		HFRef:    ref,
		Quant:    quant,
		Revision: rev,
	})
	if query == state.lastQuery {
		return
	}
	state.lastQuery = query
	discovered := m.svc.ListModelMMProjs(context.Background(), query)
	setCatalogFormMMProjs(fm, state, discovered, 0)
}

func formatMMProjChoice(p LocalMMProj) string {
	if p.Size > 0 {
		return fmt.Sprintf("%s (%s)", p.Filename, HumanBytes(p.Size))
	}
	return p.Filename
}

func buildMMProjField(mmprojs []LocalMMProj, idx int) formField {
	mmOpts := make([]string, 0, len(mmprojs)+1)
	mmOpts = append(mmOpts, "(auto)")
	for _, p := range mmprojs {
		mmOpts = append(mmOpts, formatMMProjChoice(p))
	}
	return newChoiceField("mmproj", mmOpts, idx)
}

// setCatalogFormMMProjs updates state.mmprojs and inserts, replaces, or
// removes the "mmproj" choice field right after "vision" in fm while keeping
// fm.cursor on the same field.
func setCatalogFormMMProjs(fm *formModal, state *catalogFormState, mmprojs []LocalMMProj, selectedIdx int) {
	state.mmprojs = mmprojs
	curLabel := ""
	if fm.cursor >= 0 && fm.cursor < len(fm.fields) {
		curLabel = fm.fields[fm.cursor].Label
	}
	wasSubmit := fm.cursor >= len(fm.fields)

	cleaned := make([]formField, 0, len(fm.fields)+1)
	for _, fld := range fm.fields {
		if fld.Label == "mmproj" {
			continue
		}
		cleaned = append(cleaned, fld)
	}
	if len(mmprojs) >= 1 {
		mmField := buildMMProjField(mmprojs, selectedIdx)
		withMM := make([]formField, 0, len(cleaned)+1)
		inserted := false
		for _, fld := range cleaned {
			withMM = append(withMM, fld)
			if fld.Label == "vision" {
				withMM = append(withMM, mmField)
				inserted = true
			}
		}
		if !inserted {
			withMM = append(withMM, mmField)
		}
		cleaned = withMM
	}
	fm.fields = cleaned
	if wasSubmit {
		fm.cursor = len(fm.fields)
		return
	}
	for i := range fm.fields {
		if fm.fields[i].Label == curLabel {
			fm.cursor = i
			return
		}
	}
	if fm.cursor > len(fm.fields) {
		fm.cursor = len(fm.fields)
	}
}

// instanceIsActiveModel reports whether an instance represents an active
// non-router model process.
func instanceIsActiveModel(inst InstanceInfo) bool {
	if inst.Source == "tui-router" {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(inst.State)) {
	case "stopped", "crashed", "exited":
		return false
	}
	return true
}

// modelSetIsRunning reports whether any active non-router instance (including
// external / router-resident leased processes) is currently serving this
// local model set.
func modelSetIsRunning(set store.ModelSet, instances []InstanceInfo) bool {
	display := ModelDisplayID(set)
	query := ModelQueryLabel(set)
	catID := CatalogIDForSet(set)
	for _, inst := range instances {
		if !instanceIsActiveModel(inst) {
			continue
		}
		if inst.Lease != nil && inst.Lease.ModelSetDigest != "" && inst.Lease.ModelSetDigest == set.SetDigest {
			return true
		}
		lbl := strings.TrimSpace(inst.ModelLabel)
		if lbl == "" {
			continue
		}
		if lbl == display || lbl == query || lbl == catID || lbl == set.Source {
			return true
		}
		for _, al := range set.Aliases {
			if lbl == al {
				return true
			}
		}
	}
	return false
}

// localModelPickOpts configures openLocalModelPicker for one form field.
type localModelPickOpts struct {
	title      string
	hfOnly     bool // include only hf: sets (e.g. aliases.toml hf_ref)
	onPickSet  func(m *Model, fm *formModal, set store.ModelSet, multiRev bool)
	onPickInst func(m *Model, fm *formModal, label string)
}

// openLocalModelPicker opens a filterable picker of local (and currently
// running) models and restores fm on selection or cancel (Esc / outside click).
func (m *Model) openLocalModelPicker(fm *formModal, opts localModelPickOpts) tea.Cmd {
	var sets []store.ModelSet
	if m.svc != nil {
		if list, err := m.svc.ListModels(context.Background()); err == nil {
			sets = list
		}
	}

	type candidate struct {
		set      store.ModelSet
		running  bool
		title    string
		multiRev bool
	}
	idCount := map[string]int{}
	for _, s := range sets {
		if opts.hfOnly && !strings.HasPrefix(s.Source, store.RefPrefixHub) {
			continue
		}
		idCount[CatalogIDForSet(s)]++
	}
	cands := make([]candidate, 0, len(sets))
	matchedRunningLabels := map[string]bool{}
	matchedRunningDigests := map[string]bool{}
	for _, s := range sets {
		if opts.hfOnly && !strings.HasPrefix(s.Source, store.RefPrefixHub) {
			continue
		}
		running := modelSetIsRunning(s, m.instances)
		if running {
			matchedRunningDigests[s.SetDigest] = true
			matchedRunningLabels[ModelDisplayID(s)] = true
			matchedRunningLabels[ModelQueryLabel(s)] = true
			matchedRunningLabels[CatalogIDForSet(s)] = true
			matchedRunningLabels[s.Source] = true
			for _, al := range s.Aliases {
				matchedRunningLabels[al] = true
			}
		}
		catID := CatalogIDForSet(s)
		multiRev := idCount[catID] > 1
		title := catID
		if multiRev {
			title = ModelDisplayID(s)
		}
		cands = append(cands, candidate{set: s, running: running, title: title, multiRev: multiRev})
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].running != cands[j].running {
			return cands[i].running
		}
		return cands[i].title < cands[j].title
	})

	actions := make([]paletteAction, 0, len(cands)+len(m.instances))
	// Surface any currently running non-router instance whose label/digest
	// wasn't already matched to a local model set.
	if opts.onPickInst != nil && !opts.hfOnly {
		seenExtra := map[string]bool{}
		for _, inst := range m.instances {
			if !instanceIsActiveModel(inst) {
				continue
			}
			if inst.Lease != nil && matchedRunningDigests[inst.Lease.ModelSetDigest] {
				continue
			}
			lbl := strings.TrimSpace(inst.ModelLabel)
			if lbl == "" || matchedRunningLabels[lbl] || seenExtra[lbl] {
				continue
			}
			seenExtra[lbl] = true
			modelLbl := lbl
			hint := "running"
			if inst.EngineLabel != "" {
				hint += " · " + inst.EngineLabel
			}
			actions = append(actions, paletteAction{
				Title: modelLbl,
				Hint:  hint,
				Run: func(m *Model) tea.Cmd {
					opts.onPickInst(m, fm, modelLbl)
					m.setStatus("selected running model %s", modelLbl)
					return m.openModal(fm)
				},
			})
		}
	}

	for _, c := range cands {
		set := c.set
		multiRev := c.multiRev
		var hints []string
		if c.running {
			hints = append(hints, "running")
		}
		if set.Format != "" {
			hints = append(hints, set.Format)
		}
		var total int64
		hasMM := false
		for _, mem := range set.Members {
			total += mem.Size
			if mem.Role == "mmproj" {
				hasMM = true
			}
		}
		if total > 0 {
			hints = append(hints, HumanBytes(total))
		}
		if hasMM {
			hints = append(hints, "vision")
		}
		if len(set.Aliases) > 0 {
			hints = append(hints, "aliases: "+strings.Join(set.Aliases, ","))
		}
		actions = append(actions, paletteAction{
			Title: c.title,
			Hint:  strings.Join(hints, " · "),
			Run: func(m *Model) tea.Cmd {
				opts.onPickSet(m, fm, set, multiRev)
				return m.openModal(fm)
			},
		})
	}

	if len(actions) == 0 {
		if opts.hfOnly {
			m.setStatusErr("no local hf: models available to pick (pull one or type an hf: ref)")
		} else {
			m.setStatusErr("no local models available to pick (pull/import one or type a ref)")
		}
		return fm.focusInput()
	}
	title := opts.title
	if title == "" {
		title = "Select Local Model"
	}
	pm := newPickerModal(title, actions)
	pm.onCancel = func(m *Model) tea.Cmd {
		return m.openModal(fm)
	}
	return m.openModal(pm)
}

// openCatalogModelPicker opens a filterable picker of local (and currently
// running) models so the user can populate the catalog form's ref/quant/id
// without typing them by hand.
func (m *Model) openCatalogModelPicker(fm *formModal, state *catalogFormState) tea.Cmd {
	return m.openLocalModelPicker(fm, localModelPickOpts{
		title: "Select Local Model (ref)",
		onPickInst: func(_ *Model, fm *formModal, label string) {
			if rf := fm.findField("ref"); rf != nil {
				rf.input.SetValue(label)
			}
			if idf := fm.findField("id"); idf != nil && idf.text() == "" {
				idf.input.SetValue(label)
			}
		},
		onPickSet: func(m *Model, fm *formModal, set store.ModelSet, multiRev bool) {
			pre := catalogPrefillFromSet(set)
			if rf := fm.findField("ref"); rf != nil {
				rf.input.SetValue(pre.Ref)
			}
			if qf := fm.findField("quant"); qf != nil {
				qf.input.SetValue(pre.Quant)
			}
			rev := ""
			if multiRev {
				rev = set.Revision
			}
			if rvf := fm.findField("revision"); rvf != nil {
				rvf.input.SetValue(rev)
			}
			if idf := fm.findField("id"); idf != nil && idf.text() == "" {
				idf.input.SetValue(pre.ID)
			}
			var discovered []LocalMMProj
			query := CatalogModelRef(store.DownloadableModel{
				HFRef:    pre.Ref,
				Quant:    pre.Quant,
				Revision: rev,
			})
			state.lastQuery = query
			if m.svc != nil {
				discovered = m.svc.ListModelMMProjs(context.Background(), query)
			}
			setCatalogFormMMProjs(fm, state, discovered, 0)
			m.setStatus("selected model %s", pre.ID)
		},
	})
}

// openRefModelPicker opens the shared local-model picker targeting a single
// ref text field (used by Run, Bench and Optimize forms).
func (m *Model) openRefModelPicker(fm *formModal, title, fieldLabel string) tea.Cmd {
	return m.openLocalModelPicker(fm, localModelPickOpts{
		title: title,
		onPickInst: func(_ *Model, fm *formModal, label string) {
			if fld := fm.findField(fieldLabel); fld != nil {
				fld.input.SetValue(label)
			}
		},
		onPickSet: func(m *Model, fm *formModal, set store.ModelSet, _ bool) {
			ref := ModelDisplayID(set)
			if fld := fm.findField(fieldLabel); fld != nil {
				fld.input.SetValue(ref)
			}
			m.setStatus("selected model %s", ref)
		},
	})
}

// extractMMProjFlag removes any "--mmproj <val>" / "--mmproj=<val>" pair from
// args, returning the last value found (if any) and the remaining args.
func extractMMProjFlag(args []string) (string, []string) {
	if len(args) == 0 {
		return "", nil
	}
	var last string
	out := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		if args[i] == "--mmproj" && i+1 < len(args) {
			last = args[i+1]
			i++
			continue
		}
		if strings.HasPrefix(args[i], "--mmproj=") {
			last = strings.TrimPrefix(args[i], "--mmproj=")
			continue
		}
		out = append(out, args[i])
	}
	return last, out
}

// syncCapabilitySlug keeps the capabilities CSV in step with a capability
// toggle (vision or embeddings): checking ensures the slug is present
// (case-insensitively deduplicated); unchecking removes it while preserving
// every other slug.
func syncCapabilitySlug(fm *formModal, slug string, on bool) {
	fld := fm.findField("capabilities")
	if fld == nil || fld.Kind != fieldText {
		return
	}
	parts := parseCSV(fld.text())
	out := make([]string, 0, len(parts)+1)
	for _, p := range parts {
		if strings.EqualFold(p, slug) {
			continue
		}
		out = append(out, p)
	}
	if on {
		out = append(out, slug)
	}
	fld.input.SetValue(strings.Join(out, ","))
}

// catalogVisionNote renders the catalog form's vision→mmproj summary line:
// while vision is checked it names the projector that will load (the chosen
// override, the model set's recorded RoleMMProj default, or a warning when
// no mmproj member is registered); while vision is unchecked it stays empty.
func catalogVisionNote(state *catalogFormState) func(f *formModal) string {
	return func(f *formModal) string {
		v := f.findField("vision")
		if v == nil || !v.value {
			return ""
		}
		mmprojs := state.mmprojs
		if len(mmprojs) == 0 {
			return "vision → no local mmproj registered (engine rejects vision without one)"
		}
		mm := f.findField("mmproj")
		if mm != nil && mm.Kind == fieldChoice && mm.idx > 0 && mm.idx <= len(mmprojs) {
			return "vision → mmproj: " + formatMMProjChoice(mmprojs[mm.idx-1])
		}
		for _, p := range mmprojs {
			if p.IsDefault {
				return "vision → default mmproj: " + formatMMProjChoice(p)
			}
		}
		return "vision → no registered mmproj (pick one above or import with --mmproj)"
	}
}

// applyPresetToForm pre-fills the runtime-option fields from a persisted
// preset.
func applyPresetToForm(fields []formField, p presetOptions) {
	setText := func(label, v string) {
		for i := range fields {
			if fields[i].Label == label {
				fields[i].input.SetValue(v)
			}
		}
	}
	setBool := func(label string, v bool) {
		for i := range fields {
			if fields[i].Label == label {
				fields[i].value = v
			}
		}
	}
	setChoice := func(label, v string, options []string) {
		for i := range fields {
			if fields[i].Label == label {
				for j, o := range options {
					if o == v {
						fields[i].idx = j
					}
				}
			}
		}
	}
	if p.ContextSize > 0 {
		setText("ctx", fmt.Sprintf("%d", p.ContextSize))
	}
	if p.Threads > 0 {
		setText("threads", fmt.Sprintf("%d", p.Threads))
	}
	if p.GPULayers != nil {
		setText("gpu-layers", fmt.Sprintf("%d", *p.GPULayers))
	}
	if p.Flash != nil {
		setChoice("flash-attention", map[bool]string{true: "on", false: "off"}[*p.Flash], flashAttentionOptions)
	}
	if p.Slots > 0 {
		setText("slots", fmt.Sprintf("%d", p.Slots))
	}
	if p.Batch > 0 {
		setText("batch", fmt.Sprintf("%d", p.Batch))
	}
	if p.KVK != "" {
		setChoice("kv-cache-type-k", p.KVK, kvCacheTypeOptions)
	}
	if p.KVV != "" {
		setChoice("kv-cache-type-v", p.KVV, kvCacheTypeOptions)
	}
	setBool("embeddings", p.Embeddings)
	setBool("vision", p.Vision)
	if len(p.ExtraArgs) > 0 {
		setText("extra-arg", formatExtraArgs(p.ExtraArgs))
	}
}

// submitCatalogForm validates and writes the catalog entry (the CLI's
// catalog add resolution rules verbatim).
func (m *Model) submitCatalogForm(existing bool, values map[string]string, checks map[string]bool, choices map[string]int, mmprojs []LocalMMProj) tea.Cmd {
	id := strings.TrimSpace(values["id"])
	ref := strings.TrimSpace(values["ref"])
	if id == "" || ref == "" {
		m.setStatusErr("catalog: id and ref are required")
		return nil
	}
	opts, err := runtimeOptionsFromForm(values, checks)
	if err != nil {
		m.setStatusErr("%v", err)
		return nil
	}
	// When local mmproj files were presented via the choice field, apply the
	// chosen projector when vision is enabled (index 0 = "(auto)" leaves
	// --mmproj unset so the engine auto-picks the model's projector).
	if len(mmprojs) >= 1 {
		_, opts.ExtraArgs = extractMMProjFlag(opts.ExtraArgs)
		if checks["vision"] {
			if idx := choices["mmproj"]; idx > 0 && idx <= len(mmprojs) {
				opts.ExtraArgs = append(opts.ExtraArgs, "--mmproj", mmprojs[idx-1].AbsPath)
			}
		}
	}
	quantValue := strings.ToLower(strings.TrimSpace(values["quant"]))
	profileName := strings.TrimSpace(values["profile"])
	intent := runtimeIntentPresent(values, checks)

	svc := m.svc
	entry := store.DownloadableModel{
		ID:            id,
		HFRef:         ref,
		Quant:         quantValue,
		Revision:      strings.TrimSpace(values["revision"]),
		Description:   strings.TrimSpace(values["description"]),
		EnginePolicy:  strings.TrimSpace(values["engine-policy"]),
		Capabilities:  parseCSV(values["capabilities"]),
		RouterExposed: checks["router-exposed"],
	}
	if entry.EnginePolicy == "" {
		entry.EnginePolicy = "auto"
	}
	// Runtime profile persistence (the CLI rule): persist the merged,
	// normalized options + fingerprint when a profile or any runtime
	// intent was expressed.
	if profileName != "" || intent {
		merged, merr := svc.ResolveProfileOptions(profileName, opts)
		if merr != nil {
			m.setStatusErr("catalog: %v", merr)
			return nil
		}
		runtimeMap := profiles.ToMap(merged)
		runtimeMap[profiles.FingerprintKey] = profiles.Fingerprint(merged)
		entry.RuntimeOptions = runtimeMap
	}

	return m.startJob("catalog "+id, func(ctx context.Context, _ jobEmitter) (any, error) {
		// Bare references resolve to an imported local model (the CLI's
		// catalog add rule) with the set's quant defaulted in.
		finalRef := entry.HFRef
		if !strings.HasPrefix(finalRef, store.RefPrefixHub) &&
			!strings.HasPrefix(finalRef, store.RefPrefixLocal) &&
			!strings.HasPrefix(finalRef, store.RefPrefixSetDigest) {
			models, merr := svc.ModelManager()
			if merr != nil {
				return nil, merr
			}
			set, lerr := models.Lookup(ctx, finalRef)
			if lerr != nil {
				return nil, fmt.Errorf("catalog ref %q does not resolve to a local model: %w", finalRef, lerr)
			}
			if strings.HasPrefix(set.Source, store.RefPrefixHub) || strings.HasPrefix(set.Source, store.RefPrefixLocal) {
				finalRef = set.Source
			} else {
				finalRef = store.RefPrefixSetDigest + set.SetDigest
			}
			if entry.Quant == "" && set.Quant != "" && !refCarriesQuantSuffix(finalRef) {
				entry.Quant = strings.ToLower(set.Quant)
			}
		}
		entry.HFRef = finalRef
		return nil, svc.UpsertCatalogEntry(ctx, entry)
	}, func(_ any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("catalog: %v", err)
			return nil
		}
		m.setStatus("catalog %s saved (%s)", id, entry.HFRef)
		if m.tab == TabAliasesProfiles {
			return tea.Batch(m.refreshCatalog(), m.refreshAliasesProfiles())
		}
		return m.refreshCatalog()
	})
}

// formatCatalogEntryDetail renders the full catalog-entry record: identity,
// reference, policy, capabilities, description and every parsed runtime
// option (context_size, extra_args, … — the exact persisted values). The
// status line carries the live provisioning status of one CatalogRow (or a
// pointer to it when rendered outside Tab 5).
func formatCatalogEntryDetail(mm store.DownloadableModel, status string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "id:             %s\n", mm.ID)
	fmt.Fprintf(&b, "hf_ref:         %s\n", mm.HFRef)
	fmt.Fprintf(&b, "quant:          %s\n", orDash(mm.Quant))
	fmt.Fprintf(&b, "revision:       %s\n", orDash(mm.Revision))
	fmt.Fprintf(&b, "engine_policy:  %s\n", orDash(mm.EnginePolicy))
	fmt.Fprintf(&b, "router_exposed: %s\n", yesNo(mm.RouterExposed))
	if status != "" {
		fmt.Fprintf(&b, "status:         %s\n", status)
	}
	fmt.Fprintf(&b, "capabilities:   %s\n", orDash(strings.Join(mm.Capabilities, ", ")))
	fmt.Fprintf(&b, "description:    %s\n", orDash(mm.Description))
	fmt.Fprintf(&b, "updated:        %s\n", orDash(mm.UpdatedAt))
	fmt.Fprintf(&b, "model query:    %s\n", CatalogModelRef(mm))
	b.WriteString("\nruntime_options:\n")
	if mm.RuntimeOptions == nil {
		b.WriteString("  (none — engine defaults)\n")
		return b.String()
	}
	opts, err := profiles.FromMap(mm.RuntimeOptions)
	if err != nil {
		fmt.Fprintf(&b, "  (unparseable: %v)\n", err)
		return b.String()
	}
	b.WriteString(formatRuntimeOptions(opts))
	return b.String()
}

// viewCatalog renders the catalog table with live status.
func (m *Model) viewCatalog() string {
	header := ""
	if m.catalog.filter != "" {
		header = mutedStyle.Render(truncateLine("filter: "+m.catalog.filter+"  (/ to edit)", m.paneTableWidth())) + "\n"
	}
	filtered := m.catalog.filteredRows()
	rows := make([][]string, 0, len(filtered))
	for _, row := range filtered {
		exposed := badge("muted", "no")
		if row.Model.RouterExposed {
			exposed = badge("ok", "yes")
		}
		status := badge("ok", "provisioned")
		if !row.Provisioned {
			status = badge("missing", row.Status)
		}
		rows = append(rows, []string{
			row.Model.ID, row.Model.HFRef, orDash(row.Model.Quant),
			orDash(row.Model.EnginePolicy), exposed, status,
		})
	}
	if !m.catalog.loaded {
		return pane("Catalog", true, header+mutedStyle.Render("  loading…"), m.width, m.bodyBudget())
	}
	return pane("Catalog (catalog list — live provisioning status)", true, header+renderTable(
		[]string{"id", "ref", "quant", "policy", "router", "status"},
		rows, m.catalog.cursor, m.height-12, m.paneTableWidth()), m.width, m.bodyBudget())
}
