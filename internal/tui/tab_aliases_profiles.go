package tui

// Aliases & Profiles tab: global aliases (aliases.toml CRUD — the
// `llmmgr` alias document) and named runtime profiles (the full `llmmgr
// profile` surface: list, show, set, rm with EVERY runtime option and the
// fingerprint display).

import (
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/profiles"
)

// aliasesProfilesState is the tab state.
type aliasesProfilesState struct {
	// view is 0 = aliases, 1 = profiles.
	view     int
	aliases  []AliasRow
	profiles []profiles.Profile
	cursor   int
	loaded   bool
}

// refreshAliasesProfiles reloads both documents (cheap, synchronous).
func (m *Model) refreshAliasesProfiles() tea.Cmd {
	m.aliasesProfiles.aliases = m.svc.ListAliases()
	doc, err := profiles.LoadProfiles(m.svc.profilesPath())
	if err != nil {
		m.setStatusErr("profiles: %v", err)
		return nil
	}
	m.aliasesProfiles.profiles = profiles.List(doc)
	m.aliasesProfiles.loaded = true
	return nil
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
	case "v", "[", "]":
		m.aliasesProfiles.view = 1 - m.aliasesProfiles.view
		m.aliasesProfiles.cursor = 0
		return m, m.refreshAliasesProfiles()
	case "n", "a":
		if m.aliasesProfiles.view == 0 {
			return m, m.openAliasForm("", "")
		}
		return m, m.openProfileForm("", false)
	case "e":
		if m.aliasesProfiles.view == 0 {
			return m, m.openEditAliasForm()
		}
		return m, m.openEditProfileForm()
	case "d":
		if m.aliasesProfiles.view == 0 {
			return m, m.openDeleteAliasConfirm()
		}
		return m, m.openDeleteProfileConfirm()
	}
	if m.aliasesProfiles.view == 0 {
		return m.updateAliasesView(key)
	}
	return m.updateProfilesView(key)
}

// moveAPCursor moves the selection within the active view.
func (m *Model) moveAPCursor(delta int) {
	count := len(m.aliasesProfiles.aliases)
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

// updateAliasesView routes the aliases-view keys.
func (m *Model) updateAliasesView(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.aliasesProfiles.cursor >= len(m.aliasesProfiles.aliases) {
		return m, nil
	}
	row := m.aliasesProfiles.aliases[m.aliasesProfiles.cursor]
	switch key.String() {
	case "p": // pull the alias
		return m, m.openPullForm(row.Name)
	case "q": // quants of the alias' repo
		return m, m.openQuantsForm(row.Name)
	case "r": // run the alias
		return m, m.openRunForm(row.Name)
	case "enter":
		return m, m.openQuantsForm(row.Name)
	}
	return m, nil
}

// updateProfilesView routes the profiles-view keys.
func (m *Model) updateProfilesView(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.aliasesProfiles.cursor >= len(m.aliasesProfiles.profiles) {
		return m, nil
	}
	p := m.aliasesProfiles.profiles[m.aliasesProfiles.cursor]
	if key.String() == "enter" || key.String() == "s" {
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

// openAliasForm adds one global alias (aliases.toml).
func (m *Model) openAliasForm(name, quant string) tea.Cmd {
	return m.openAliasEditForm(name, "", config.AliasEntry{HFRef: "", Quant: quant})
}

// openEditAliasForm edits the cursor-selected alias.
func (m *Model) openEditAliasForm() tea.Cmd {
	if m.aliasesProfiles.cursor >= len(m.aliasesProfiles.aliases) {
		m.setStatusErr("no alias selected")
		return nil
	}
	row := m.aliasesProfiles.aliases[m.aliasesProfiles.cursor]
	return m.openAliasEditForm(row.Name, row.Name, row.Entry)
}

// openAliasEditForm is the shared alias add/edit form.
func (m *Model) openAliasEditForm(name, originalName string, entry config.AliasEntry) tea.Cmd {
	title := "Add alias (aliases.toml)"
	if originalName != "" {
		title = "Edit alias — " + originalName
	}
	f := &formModal{
		title: title,
		fields: []formField{
			newRequiredTextField("name", name, "alias name"),
			newRequiredTextField("hf_ref", entry.HFRef, "hf:<org>/<repo> or a repository reference"),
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

// openDeleteAliasConfirm confirms an alias deletion.
func (m *Model) openDeleteAliasConfirm() tea.Cmd {
	if m.aliasesProfiles.cursor >= len(m.aliasesProfiles.aliases) {
		m.setStatusErr("no alias selected")
		return nil
	}
	name := m.aliasesProfiles.aliases[m.aliasesProfiles.cursor].Name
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

// viewAliasesProfiles renders the active view.
func (m *Model) viewAliasesProfiles() string {
	if m.aliasesProfiles.view == 0 {
		rows := make([][]string, 0, len(m.aliasesProfiles.aliases))
		for _, row := range m.aliasesProfiles.aliases {
			rows = append(rows, []string{row.Name, row.Entry.HFRef, orDash(row.Entry.Quant), orDash(row.Entry.Description)})
		}
		header := mutedStyle.Render("n add · e edit · d delete · p pull · q quants · r run · v profiles") + "\n"
		return pane("Global Aliases (aliases.toml)", true, header+renderTable(
			[]string{"name", "hf_ref", "quant", "description"},
			rows, m.aliasesProfiles.cursor, m.height-10), m.width, m.height-6)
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
	header := mutedStyle.Render("n add · e edit · d delete · Enter/s show (options + fingerprint) · v aliases") + "\n"
	return pane("Runtime Profiles (profile list)", true, header+renderTable(
		[]string{"name", "description", "fingerprint", "updated"},
		rows, m.aliasesProfiles.cursor, m.height-10), m.width, m.height-6)
}
