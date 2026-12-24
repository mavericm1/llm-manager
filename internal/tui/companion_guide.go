package tui

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// A guide choice couples the mode and file so switching to embedded MTP or
// turning drafting off cannot leave a stale model path in the launch args.
type draftChoice struct {
	label, mode, path, hint string
}

func draftLabel(mode string) string {
	switch mode {
	case "draft-mtp":
		return "MTP"
	case "draft-dflash":
		return "DFlash"
	case "draft-dflash2":
		return "DFlash 2"
	case "draft-simple":
		return "Simple draft"
	case "draft-eagle3":
		return "EAGLE 3"
	}
	return mode
}

func guideDrafts(local, shared []localDraft, mode, path string) ([]draftChoice, int) {
	choices := []draftChoice{
		{"Engine or profile default", "default", "", "Let the engine or profile decide whether to draft tokens."},
		{"Off", "none", "", "Disable speculative decoding, including a profile default."},
		{"Embedded MTP", "draft-mtp", "", "Use only if the target weights include MTP prediction heads."},
	}
	seen := map[string]bool{}
	add := func(file localDraft, source string) {
		if seen[file.path] {
			return
		}
		seen[file.path] = true
		label := draftLabel(file.mode) + " · " + source + " · " + companionLabel(filepath.Base(file.path), 33)
		hint := "Predict several tokens ahead with a matching draft model."
		if source == "Shared" {
			hint = "From another directory. Verify the target model and tokenizer."
		}
		choices = append(choices, draftChoice{label, file.mode, file.path, hint})
	}
	for _, file := range local {
		add(file, "Local")
	}
	for _, file := range shared {
		add(file, "Shared")
	}
	for i, c := range choices {
		if c.mode == mode && c.path == path {
			return choices, i
		}
	}
	// Keep an explicit custom path or mode even if discovery cannot find it.
	choices = append(choices, draftChoice{draftLabel(mode) + " · current setting", mode, path, "Keeps the existing draft mode and path."})
	return choices, len(choices) - 1
}

// Only take ownership of one ordinary adapter flag. Leave scaled adapters,
// lists and repeated flags in the advanced editor without rewriting them.
func guideLoRA(args []string) (string, []string, bool) {
	var file string
	var rest []string
	for i := 0; i < len(args); i++ {
		flag, value, inline := strings.Cut(args[i], "=")
		if flag == "--lora-scaled" || flag == "--lora-init-without-apply" {
			return "", args, false
		}
		if flag != "--lora" {
			rest = append(rest, args[i])
			continue
		}
		if !inline {
			i++
			if i == len(args) {
				return "", args, false
			}
			value = args[i]
		}
		if file != "" || strings.Contains(value, ",") || !filepath.IsAbs(value) {
			return "", args, false
		}
		file = value
	}
	return file, rest, true
}

func (m *Model) openCompanionGuide(parent *formModal, state *catalogFormState) tea.Cmd {
	ref := parent.findField("ref").text()
	if ref == "" {
		m.setStatusErr("Choose a model reference before setting up companions")
		return parent.focusInput()
	}
	m.refreshCatalogFormMMProjs(parent, state)
	key := CatalogModelRef(store.DownloadableModel{HFRef: ref, Quant: parent.findField("quant").text(), Revision: parent.findField("revision").text()})
	var local, shared []localDraft
	var loras []string
	if m.svc != nil {
		var baseDir string
		if report, err := m.svc.InspectModel(context.Background(), key); err == nil {
			baseDir = filepath.Clean(report.BaseDir)
		}
		modelsDir := filepath.Clean(m.svc.Paths().ModelsDir())
		allDrafts, allLoras := localCompanionsUnderModelsDir(modelsDir)
		basePrefix := baseDir + string(filepath.Separator)
		// Partition the single ModelsDir walk into local (same revision) vs
		// shared (other repositories), falling back to a direct BaseDir walk
		// only if BaseDir lives outside ModelsDir (e.g. symlink/external import).
		if baseDir != "" && baseDir != modelsDir && !strings.HasPrefix(baseDir, modelsDir+string(filepath.Separator)) {
			local, loras = localCompanions(baseDir)
			shared = allDrafts
			for _, p := range allLoras {
				if !slices.Contains(loras, p) {
					loras = append(loras, p)
				}
			}
		} else {
			for _, d := range allDrafts {
				if baseDir != "" && strings.HasPrefix(d.path, basePrefix) {
					if rel, err := filepath.Rel(baseDir, d.path); err == nil {
						local = append(local, localDraft{d.path, rel, d.mode})
						continue
					}
				}
				shared = append(shared, d)
			}
			var otherLoras []string
			for _, p := range allLoras {
				if baseDir != "" && strings.HasPrefix(p, basePrefix) {
					loras = append(loras, p)
				} else {
					otherLoras = append(otherLoras, p)
				}
			}
			loras = append(loras, otherLoras...)
		}
	}
	spec := parent.findField("spec-type")
	file := parent.findField("draft-model")
	drafts, idx := guideDrafts(local, shared, spec.options[spec.idx], file.text())
	var labels []string
	for _, d := range drafts {
		labels = append(labels, d.label)
	}
	draft := newChoiceField("Drafting", labels, idx)
	draft.Hint = drafts[idx].hint

	vision := parent.findField("vision")
	mm := parent.findField("mmproj")
	visionLabels := []string{"No vision request"}
	visionIdx := 0
	registered := slices.ContainsFunc(state.mmprojs, func(p LocalMMProj) bool { return p.IsDefault })
	if vision.value || registered {
		visionLabels = append(visionLabels, "Use registered projector")
		if vision.value {
			visionIdx = 1
			if mm != nil {
				visionIdx += mm.idx
			}
		}
		for _, p := range state.mmprojs {
			visionLabels = append(visionLabels, companionLabel(formatMMProjChoice(p), 49))
		}
	}
	projector := newChoiceField("Vision", visionLabels, visionIdx)
	projector.Hint = "Choose the projector for image input."
	if !registered {
		projector.Hint = "Pull with include-vision to register a projector."
	}

	extra := parent.findField("extra-arg")
	original := parseExtraArgs(extra.text())
	current, rest, editable := guideLoRA(original)
	if current != "" && !slices.Contains(loras, current) {
		loras = append(loras, current)
	}
	adapterNames := []string{"Off"}
	if !editable {
		adapterNames[0] = "Managed in extra-arg"
		loras = nil
	}
	for _, p := range loras {
		adapterNames = append(adapterNames, companionLabel(filepath.Base(p), 45))
	}
	adapter := newChoiceField("LoRA adapter", adapterNames, slices.Index(loras, current)+1)
	adapter.Hint = "Apply a fine-tuning adapter trained for these base weights."
	if len(loras) == 0 {
		adapter.Hint = "No LoRA found. Use Pull to download one."
	}
	if !editable {
		adapter.Hint = "Existing custom LoRA arguments will be preserved."
	}

	engine := parent.findField("engine-policy")
	policyField := newChoiceField("Engine", engine.options, engine.idx)
	policyField.Hint = "Choose a llama.cpp-compatible build for drafting and LoRA."
	version := newChoiceField("DFlash version", []string{"From filename", "DFlash", "DFlash 2"}, 0)
	version.Hint = "Override only if the DFlash file uses a different version."
	guide := &formModal{title: "Model companions · " + companionLabel(ref, 42), fields: []formField{draft, version, projector, adapter, policyField}}
	updateHint := func(i int) {
		guide.fields[0].Hint = drafts[i].hint
		guide.fields[1].idx = 0
		if !strings.HasPrefix(drafts[i].mode, "draft-dflash") {
			guide.fields[1].options = []string{"Unused"}
		} else {
			guide.fields[1].options = version.options
		}
	}
	guide.fields[0].onCycle = updateHint
	updateHint(idx)
	guide.onCancel = func(m *Model) tea.Cmd { return m.openModal(parent) }
	guide.note = func(f *formModal) string {
		d := drafts[f.fields[0].idx]
		if f.cursor == 3 && f.fields[3].idx > 0 {
			return companionLabel(loras[f.fields[3].idx-1], 68)
		}
		if f.cursor == 0 && d.path != "" {
			return companionLabel(d.path, 68)
		}
		return "←/→ choose · Ctrl+S review engine arguments · Esc back"
	}
	resolveGuideArgs := func(draftIdx, versionIdx, adapterIdx int) (draftChoice, []string, []string, error) {
		d := drafts[draftIdx]
		if versionIdx > 0 {
			d.mode = []string{"", "draft-dflash", "draft-dflash2"}[versionIdx]
			d.label = draftLabel(d.mode) + " · " + filepath.Base(d.path)
		}
		args := original
		if editable && adapterIdx != adapter.idx {
			args = slices.Clone(rest)
			if adapterIdx > 0 {
				args = append(args, "--lora", loras[adapterIdx-1])
			}
		}
		encoded, err := profiles.SpecArgs(args, d.mode, d.path)
		return d, args, encoded, err
	}
	guide.validate = func(_ map[string]string) map[string]string {
		if _, _, _, err := resolveGuideArgs(guide.fields[0].idx, guide.fields[1].idx, guide.fields[3].idx); err != nil {
			return map[string]string{"Drafting": err.Error()}
		}
		return nil
	}
	guide.onSubmit = func(m *Model, _ map[string]string, _ map[string]bool, choices map[string]int) tea.Cmd {
		vi := choices["Vision"]
		ai := choices["LoRA adapter"]
		policy := engine.options[choices["Engine"]]
		// Validate through the same encoder used by the final catalog save.
		d, args, encoded, err := resolveGuideArgs(choices["Drafting"], choices["DFlash version"], ai)
		if err != nil {
			guide.fields[0].Error = err.Error()
			return m.openModal(guide)
		}
		flags := slices.Clone(encoded[len(args):])
		if vi > 1 {
			flags = append(flags, "--mmproj", state.mmprojs[vi-2].AbsPath)
		}
		if ai > 0 {
			flags = append(flags, "--lora", loras[ai-1])
		}
		var body strings.Builder
		fmt.Fprintf(&body, "Engine policy · %s\nDrafting · %s\nVision · %s\nLoRA · %s\n", policy, d.label, visionLabels[vi], adapterNames[ai])
		if len(flags) > 0 {
			body.WriteString("\nCompanion arguments\n" + formatExtraArgs(flags) + "\n")
		} else {
			body.WriteString("\nNo additional arguments from the guide.\n")
		}
		if registered && vi <= 1 {
			for _, p := range state.mmprojs {
				if p.IsDefault {
					fmt.Fprintf(&body, "The llama.cpp adapter also loads the registered projector with %s.\n", formatExtraArgs([]string{"--mmproj", p.AbsPath}))
					break
				}
			}
		}
		if vi > 0 && !registered {
			body.WriteString("No registered projector. Pull with vision enabled before launch.\n")
		}
		family, _ := parseEnginePolicy(policy)
		if d.mode == "draft-dflash2" && strings.EqualFold(family, "llamAmpere") {
			body.WriteString("Check DFlash 2 support. Some llamAmpere builds only support DFlash 1.\n")
		}
		if d.mode != "default" || ai > 0 {
			body.WriteString("Requires a compatible llama.cpp build. Verify that the files match the target model.\n")
		}
		if (d.mode != "default" || ai > 0) && family != "auto" && family != "llama.cpp" && !strings.EqualFold(family, "llamAmpere") {
			body.WriteString("This engine may reject these options. Go back to choose another engine.\n")
		}
		if parent.findField("profile").text() != "" || len(rest) > 0 {
			body.WriteString("The preview covers guided settings only. Profile and custom arguments still apply.\n")
		}
		body.WriteString("\nConfirm to update the editor. Save the catalog entry with Ctrl+S. Changes apply on the next launch.")
		return m.openModal(&confirmModal{title: "Review companions", body: body.String(),
			onCancel: func(m *Model) tea.Cmd { return m.openModal(guide) },
			onConfirm: func(m *Model) tea.Cmd {
				engine.idx = choices["Engine"]
				spec.idx = formatIndex(spec.options, d.mode)
				file.input.SetValue(d.path)
				if spec.onFocus != nil {
					spec.onFocus()
				}
				if vision.value != (vi > 0) {
					vision.value = vi > 0
					syncCapabilitySlug(parent, "vision", vision.value)
				}
				if mm != nil {
					mm.idx = max(0, vi-1)
				}
				if editable && !slices.Equal(args, original) {
					extra.input.SetValue(formatExtraArgs(args))
				}
				m.setStatus("Companions configured · Ctrl+S saves this catalog entry")
				return m.openModal(parent)
			}})
	}
	return m.openModal(guide)
}
