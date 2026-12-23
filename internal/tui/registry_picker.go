package tui

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

type registryChoice struct {
	artifact                    store.RegistryArtifact
	local, reason               string
	installed, pinned, selected bool
}

func registryChoices(artifacts []store.RegistryArtifact, installed []installer.InstalledView, host hwdetect.Snapshot) []registryChoice {
	choices := make([]registryChoice, 0, len(artifacts))
	for _, a := range artifacts {
		_, reason := installer.EvaluateRecipeCompatibility(installer.RecipeEntry{Name: a.Name, Compatibility: store.CompatibilitySummary{
			OS: a.OS, Arch: a.Arch, Backend: a.Backend, Linkage: a.Linkage,
			CPUFeatures: a.CPUFeatures, Formats: a.Formats, GlibcMin: a.GlibcMin, CUDA: a.CUDA, Vulkan: a.Vulkan, SYCL: a.SYCL, ROCM: a.ROCM,
		}}, host)
		c := registryChoice{artifact: a, local: "—", reason: strings.ReplaceAll(reason, "recipe", "engine")}
		for _, v := range installed {
			in := v.Install
			if in.Name != a.Name || in.Variant != a.Variant || v.Revoked {
				continue
			}
			c.pinned = c.pinned || v.Pinned
			if in.Digest == a.SHA256 || (in.UpstreamVersion == a.UpstreamVersion && in.RecipeRevision == a.RecipeRevision) {
				c.installed = true
				c.local = "Installed"
				if v.Active {
					c.local = "Active"
				}
			} else if !c.installed && (v.Active || c.local == "—") {
				c.local = in.Version
			}
		}
		choices = append(choices, c)
	}
	sort.SliceStable(choices, func(i, j int) bool {
		a, b := choices[i], choices[j]
		if (a.reason == "") != (b.reason == "") {
			return a.reason == ""
		}
		if a.artifact.Name != b.artifact.Name {
			return a.artifact.Name < b.artifact.Name
		}
		return a.artifact.Variant < b.artifact.Variant
	})
	return choices
}

type registryPicker struct {
	title, note string
	choices     []registryChoice
	cursor      int
}

func (m *Model) openRegistryPicker() tea.Cmd {
	p := &registryPicker{title: "Signed registry", note: "Loading registry and checking hardware…"}
	m.openModal(p)
	svc := m.svc
	return m.startJob("browse registry", func(ctx context.Context, _ jobEmitter) (any, error) {
		view, err := svc.engineRegistry(ctx, false)
		if err != nil {
			return nil, err
		}
		if !view.AuthorizesNewInstalls {
			view, err = svc.engineRegistry(ctx, true)
			if err != nil {
				return nil, err
			}
		}
		if !view.AuthorizesNewInstalls || len(view.Artifacts) == 0 {
			return nil, fmt.Errorf("no current engine packages in %s", view.Channel)
		}
		installed, err := svc.ListInstalledEngines(ctx)
		if err != nil {
			return nil, err
		}
		host, err := svc.DetectHardware(ctx)
		if err != nil {
			return nil, err
		}
		return registryPicker{
			title:   fmt.Sprintf("Signed registry · %s #%d · %s/%s", view.Channel, view.LastSnapshot, host.OS, host.Arch),
			choices: registryChoices(view.Artifacts, installed, host),
		}, nil
	}, func(value any, err error) tea.Cmd {
		if m.modal != p {
			return nil
		}
		if err != nil {
			m.modal = nil
			m.setStatusErr("Registry: %v", err)
			return nil
		}
		*p = value.(registryPicker)
		return m.refreshEngines()
	})
}

func registryButtons(width int) []buttonSpan {
	return layoutButtonBar([]uiButton{
		{Label: "[Space Select]", Key: " "},
		{Label: "[Enter Install selected]", Key: "enter"},
		{Label: "[Esc Cancel]", Key: "esc"},
	}, width-4, 0)
}

func registryPage(height int) int { return max(1, height-9) }

func (p *registryPicker) view(width, height int) string {
	w := max(1, width-4)
	var b strings.Builder
	b.WriteString(renderButtonSpans(registryButtons(width)) + "\n")
	if len(p.choices) > 0 {
		var rows [][]string
		count := 0
		for _, c := range p.choices {
			mark := "[ ]"
			if c.selected {
				mark = "[x]"
				count++
			} else if c.installed || c.reason != "" || c.pinned {
				mark = " – "
			}
			fit := "Compatible"
			if strings.Contains(c.reason, "unverified") {
				fit = "Unverified"
			} else if c.reason != "" {
				fit = "Incompatible"
			}
			a := c.artifact
			rows = append(rows, []string{mark, a.Name, a.Variant, installer.VersionString(a), c.local, fit})
		}
		b.WriteString(renderTable([]string{"", "Engine", "Variant", "Version", "Local", "Host"}, rows, p.cursor, registryPage(height), w))
		c := p.choices[p.cursor]
		a := c.artifact
		b.WriteString(truncateLine(fmt.Sprintf("%s/%s · %s · %s · %s", a.Name, a.Variant, installer.VersionString(a), ShortDigest(a.SHA256), humanBytesOrUnknown(a.Size)), w) + "\n")
		hint := "Space or click to select · Enter installs and activates"
		switch {
		case c.reason != "":
			hint = c.reason
		case c.installed:
			hint = "Already installed · use A in Engines to activate"
		case c.pinned:
			hint = "Pinned · unpin this variant in Engines before installing"
		case p.note != "":
			hint = p.note
		}
		b.WriteString(truncateLine(fmt.Sprintf("%d selected · %s", count, hint), w))
	} else {
		b.WriteString(truncateLine(p.note, w))
	}
	return pane(truncateLine(p.title, w-2), true, fitToHeight(b.String(), max(1, height-3)), width, height)
}

func (p *registryPicker) update(m *Model, msg tea.Msg) (tea.Cmd, bool) {
	page := registryPage(m.layoutHeight())
	var key string
	switch v := msg.(type) {
	case tea.KeyMsg:
		key = v.String()
	case tea.MouseMsg:
		switch v.Button {
		case tea.MouseButtonWheelUp:
			key = "up"
		case tea.MouseButtonWheelDown:
			key = "down"
		case tea.MouseButtonLeft:
			if v.Action != tea.MouseActionPress || v.X < 2 || v.X >= m.width-2 {
				return nil, false
			}
			if v.Y == 2 {
				btn, _ := hitTestButton(registryButtons(m.width), v.X-2)
				key = btn.Key
			} else if v.Y >= 4 {
				start, end := tableScrollWindow(p.cursor, len(p.choices), page)
				if i := start + v.Y - 4; i < end {
					p.cursor = i
					key = " "
				}
			}
		}
	}
	if key == "esc" || key == "q" {
		return nil, true
	}
	if len(p.choices) == 0 {
		return nil, false
	}
	p.note = ""
	switch key {
	case "up", "k":
		p.cursor--
	case "down", "j":
		p.cursor++
	case "pgup":
		p.cursor -= page
	case "pgdown":
		p.cursor += page
	case "home", "g":
		p.cursor = 0
	case "end", "G":
		p.cursor = len(p.choices) - 1
	case " ":
		c := &p.choices[p.cursor]
		if c.reason != "" || c.installed || c.pinned {
			return nil, false
		}
		for _, other := range p.choices {
			if !c.selected && other.selected && other.artifact.Name == c.artifact.Name && other.artifact.Variant == c.artifact.Variant {
				p.note = "Choose only one version per variant"
				return nil, false
			}
		}
		c.selected = !c.selected
	case "enter":
		var selected []store.RegistryArtifact
		for _, c := range p.choices {
			if c.selected {
				selected = append(selected, c.artifact)
			}
		}
		if len(selected) == 0 {
			p.note = "Select engines with Space first"
			return nil, false
		}
		return m.installRegistrySelection(selected), true
	}
	p.cursor = max(0, min(p.cursor, len(p.choices)-1))
	return nil, false
}

func (m *Model) installRegistrySelection(selected []store.RegistryArtifact) tea.Cmd {
	svc := m.svc
	channel := svc.ChannelOrDefault()
	return m.startJob(fmt.Sprintf("install %d engines", len(selected)), func(ctx context.Context, emit jobEmitter) (any, error) {
		var failures []error
		done := 0
		for i, a := range selected {
			if ctx.Err() != nil {
				failures = append(failures, ctx.Err())
				break
			}
			if svc.ChannelOrDefault() != channel {
				failures = append(failures, errors.New("registry channel changed"))
				break
			}
			label := fmt.Sprintf("%d/%d %s/%s", i+1, len(selected), a.Name, a.Variant)
			emit("install", label, 0, 0, 0)
			progress := downloadEmitter(func(phase, _ string, percent float64, done, total int64) {
				emit(fmt.Sprintf("%d/%d %s", i+1, len(selected), phase), label, percent, done, total)
			})
			_, err := svc.InstallRegistryEngine(ctx, a.Name, a.Variant, a.SHA256, false, progress)
			if err != nil {
				failures = append(failures, err)
				continue
			}
			done++
		}
		return done, errors.Join(failures...)
	}, func(value any, err error) tea.Cmd {
		done := value.(int)
		if err != nil {
			m.setStatusErr("Installed %d/%d · %v", done, len(selected), strings.SplitN(err.Error(), "\n", 2)[0])
			if m.tab == TabEngines && m.modal == nil {
				m.openModal(newViewerModal(fmt.Sprintf("Installed %d/%d engines", done, len(selected)), err.Error(), m.width, m.height))
			}
		} else {
			m.setStatus("Installed and activated %d/%d", done, len(selected))
		}
		if done == 0 {
			return m.refreshEngines()
		}
		return m.refreshEngineCatalog()
	})
}
