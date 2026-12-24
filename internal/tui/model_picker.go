package tui

import (
	"context"
	"fmt"
	"io/fs"
	"path/filepath"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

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
		if !running && m.models.unavailable[s.SetDigest] != "" {
			continue
		}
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

// selectedSetRef uses the recorded revision, not the abbreviated display ID.
// A digest also handles inventory entries without a canonical source.
func selectedSetRef(set store.ModelSet) string {
	ref, _, _ := strings.Cut(set.Source, "@")
	if !strings.HasPrefix(ref, store.RefPrefixHub) && !strings.HasPrefix(ref, store.RefPrefixLocal) {
		return store.RefPrefixSetDigest + set.SetDigest
	}
	return CatalogModelRef(store.DownloadableModel{HFRef: ref, Quant: set.Quant, Revision: set.Revision})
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
			ref := selectedSetRef(set)
			if fld := fm.findField(fieldLabel); fld != nil {
				fld.input.SetValue(ref)
			}
			m.setStatus("selected model %s", ref)
		},
	})
}

type localDraft struct {
	path, rel, mode string
}

// Walk only the selected revision for inline choices. The explicit picker
// also includes shared drafters downloaded from a different repository.
func localDrafts(root string) []localDraft {
	drafts, _ := localCompanions(root)
	return drafts
}

// companionRelFromModelsDir strips the "<org>/<repo>/<commit>/" (or
// "local/<repo>/<rev>/") prefix from a path relative to ModelsDir so
// repository/org directory names containing "dflash" or "mtp" do not
// misclassify standalone weight files as speculative drafters.
func companionRelFromModelsDir(rel string) string {
	parts := strings.Split(filepath.ToSlash(rel), "/")
	if len(parts) >= 4 {
		return strings.Join(parts[3:], "/")
	}
	return filepath.Base(rel)
}

func localCompanions(root string) ([]localDraft, []string) {
	return walkLocalCompanions(root, false)
}

func localCompanionsUnderModelsDir(modelsDir string) ([]localDraft, []string) {
	return walkLocalCompanions(modelsDir, true)
}

func walkLocalCompanions(root string, fromModelsDir bool) ([]localDraft, []string) {
	if root == "" {
		return nil, nil
	}
	var loras []string
	var files []localDraft
	_ = filepath.WalkDir(root, func(name string, d fs.DirEntry, err error) error {
		if err != nil {
			if name == root {
				return err
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		rel, err := filepath.Rel(root, name)
		if err != nil {
			return err
		}
		checkPath := filepath.ToSlash(rel)
		if fromModelsDir {
			checkPath = companionRelFromModelsDir(checkPath)
		}
		kind := aliases.CompanionKind(checkPath)
		if kind == "lora" {
			loras = append(loras, name)
			return nil
		}
		if kind != "dflash" && kind != "mtp" {
			return nil
		}
		mode := "draft-" + kind
		if lower := strings.ToLower(checkPath); kind == "dflash" && (strings.Contains(lower, "dflash2") || strings.Contains(lower, "dflash-2")) {
			mode = "draft-dflash2"
		}
		files = append(files, localDraft{name, rel, mode})
		return nil
	})
	return files, loras
}

// configureDraftChoices adds one choice per local drafter alongside the
// engine modes. Keep the manual path editable for cross-repository pairings.
func (m *Model) configureDraftChoices(fm *formModal) {
	field := fm.findField("spec-type")
	if field == nil || m.svc == nil {
		return
	}
	var lastQuery string
	var files []localDraft
	refresh := func() {
		field := fm.findField("spec-type")
		path := fm.findField("draft-model")
		query := func(label string) string {
			if f := fm.findField(label); f != nil {
				return f.text()
			}
			return ""
		}
		ref := query("ref")
		if ref == "" {
			ref = query("model ref")
		}
		key := CatalogModelRef(store.DownloadableModel{HFRef: ref, Quant: query("quant"), Revision: query("revision")})
		if key != lastQuery {
			lastQuery = key
			files = nil
			if report, err := m.svc.InspectModel(context.Background(), key); err == nil {
				files = localDrafts(report.BaseDir)
			}
		}
		current := field.options[field.idx]
		field.options = append([]string(nil), profiles.SpecTypes...)
		field.idx = formatIndex(field.options, current)
		field.optionLabels = append([]string(nil), field.options...)
		for i, mode := range field.options {
			switch mode {
			case "draft-mtp":
				field.optionLabels[i] = "MTP (embedded or custom file)"
			case "draft-dflash":
				field.optionLabels[i] = "DFlash (custom file)"
			case "draft-dflash2":
				field.optionLabels[i] = "DFlash 2 (custom file)"
			}
		}
		for _, file := range files {
			if file.path == path.text() && file.mode == current {
				field.idx = len(field.options)
			}
			field.options = append(field.options, file.mode)
			field.optionLabels = append(field.optionLabels, file.mode+" · "+companionLabel(file.rel, 40))
		}
		field.Hint = "Ctrl+L on draft-model browses other repositories"
		if len(files) > 0 {
			field.optionLabels[0] = fmt.Sprintf("default · %d local draft file(s)", len(files))
			field.Hint = "← from default selects a local draft · Ctrl+L on draft-model browses all"
		}
		field.onCycle = func(idx int) {
			draft := fm.findField("draft-model")
			if idx >= len(profiles.SpecTypes) {
				draft.input.SetValue(files[idx-len(profiles.SpecTypes)].path)
				return
			}
			mode := profiles.SpecTypes[idx]
			if mode == "none" || mode == "default" || mode == "draft-mtp" {
				draft.input.SetValue("")
			}
		}
	}
	field.onFocus = refresh
	refresh()
}

func pickDraftModel(m *Model, fm *formModal) tea.Cmd {
	if m.svc == nil {
		return nil
	}
	root := m.svc.Paths().ModelsDir()
	var actions []paletteAction
	drafts, _ := localCompanionsUnderModelsDir(root)
	for _, file := range drafts {
		name, rel, mode := file.path, file.rel, file.mode
		actions = append(actions, paletteAction{Title: filepath.Base(name), Hint: rel, Run: func(m *Model) tea.Cmd {
			fm.findField("draft-model").input.SetValue(name)
			field := fm.findField("spec-type")
			field.idx = formatIndex(field.options, mode)
			if field.onFocus != nil {
				field.onFocus()
			}
			return m.openModal(fm)
		}})
	}
	if len(actions) == 0 {
		m.setStatusErr("No local DFlash or MTP files found under %s. Enter an absolute path.", root)
		return fm.focusInput()
	}
	pm := newPickerModal("Select draft model · verify compatibility with target", actions)
	pm.onCancel = func(m *Model) tea.Cmd { return m.openModal(fm) }
	return m.openModal(pm)
}
