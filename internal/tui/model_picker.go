package tui

import (
	"context"
	"io/fs"
	"path/filepath"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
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

// Drafters may live in separate repositories shared by several models.
// Only scan on explicit picker requests. Never follow directory symlinks.
func pickDraftModel(m *Model, fm *formModal) tea.Cmd {
	if m.svc == nil {
		return nil
	}
	root := m.svc.Paths().ModelsDir()
	var actions []paletteAction
	err := filepath.WalkDir(root, func(name string, d fs.DirEntry, err error) error {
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
		kind := aliases.CompanionKind(filepath.ToSlash(rel))
		if kind != "dflash" && kind != "mtp" {
			return nil
		}
		mode := "draft-" + kind
		if lower := strings.ToLower(rel); kind == "dflash" && (strings.Contains(lower, "dflash2") || strings.Contains(lower, "dflash-2")) {
			mode = "draft-dflash2"
		}
		actions = append(actions, paletteAction{Title: d.Name(), Hint: rel, Run: func(m *Model) tea.Cmd {
			fm.findField("draft-model").input.SetValue(name)
			field := fm.findField("spec-type")
			field.idx = formatIndex(field.options, mode)
			return m.openModal(fm)
		}})
		return nil
	})
	if err != nil || len(actions) == 0 {
		m.setStatusErr("No local DFlash or MTP files found under %s. Enter an absolute path.", root)
		return fm.focusInput()
	}
	pm := newPickerModal("Select draft model · verify compatibility with target", actions)
	pm.onCancel = func(m *Model) tea.Cmd { return m.openModal(fm) }
	return m.openModal(pm)
}
