package tui

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/mavericm1/llm-manager/internal/profiles"
)

func TestCatalogCompanionGuide(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	projector := seedSingleMMProj(t, m)
	dir := filepath.Dir(projector)
	draft := filepath.Join(dir, "target-DFlash2.gguf")
	adapter := filepath.Join(dir, "target-LoRA.gguf")
	for _, p := range []string{draft, adapter} {
		if err := os.WriteFile(p, nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	m.openCatalogForm(catalogPrefill{ID: "guided", Ref: "hf:vlmorg/vlmrepo", Quant: "q4_k_m", Capabilities: []string{"chat"}, Options: &presetOptions{ExtraArgs: []string{"--temp", "0.5"}}})
	parent := m.modal.(*formModal)
	press := func(k tea.KeyType) tea.Cmd { _, cmd := m.Update(tea.KeyMsg{Type: k}); return cmd }
	setFormCursor(t, parent, "companions")
	press(tea.KeyEnter)
	guide := m.modal.(*formModal)
	for _, label := range []string{"Drafting", "Vision", "LoRA adapter"} {
		setFormCursor(t, guide, label)
		press(tea.KeyLeft)
	}
	press(tea.KeyCtrlS)
	preview := m.modal.(*confirmModal)
	for _, s := range []string{"--spec-type draft-dflash2", "--spec-draft-model " + draft, "--lora " + adapter, "--mmproj " + projector} {
		if !strings.Contains(preview.body, s) {
			t.Fatalf("missing %q in %s", s, preview.body)
		}
	}
	press(tea.KeyEsc)
	if m.modal != guide || parent.findField("draft-model").text() != "" || parent.findField("vision").value {
		t.Fatal("preview changed the editor before confirmation")
	}
	press(tea.KeyCtrlS)
	press(tea.KeyEnter)
	if m.modal != parent || parent.findField("draft-model").text() != draft || parent.findField("capabilities").text() != "chat,vision" {
		t.Fatal("guide did not populate catalog fields")
	}
	save := press(tea.KeyCtrlS)
	result := save().(jobResult)
	if result.Err != nil {
		t.Fatal(result.Err)
	}
	doc, err := m.svc.Stores().DownloadableModels().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	entry := doc.Models["guided"]
	opts, err := profiles.FromMap(entry.RuntimeOptions)
	want := []string{"--temp", "0.5", "--lora", adapter, "--spec-type", "draft-dflash2", "--spec-draft-model", draft, "--mmproj", projector}
	if err != nil || !opts.Vision || !slices.Equal(opts.ExtraArgs, want) {
		t.Fatalf("saved options %+v error %v", opts, err)
	}
	m.openCatalogForm(catalogPrefillFromEntry(entry))
	parent = m.modal.(*formModal)
	setFormCursor(t, parent, "companions")
	press(tea.KeyEnter)
	guide = m.modal.(*formModal)
	press(tea.KeyLeft) // local DFlash 2 -> embedded MTP
	setFormCursor(t, guide, "LoRA adapter")
	press(tea.KeyLeft)
	press(tea.KeyCtrlS)
	preview = m.modal.(*confirmModal)
	if !strings.Contains(preview.body, "--spec-type draft-mtp") || strings.Contains(preview.body, "--spec-draft-model") || strings.Contains(preview.body, "--lora") {
		t.Fatalf("stale flags: %s", preview.body)
	}
	press(tea.KeyEnter)
	if parent.findField("draft-model").text() != "" || parent.findField("extra-arg").text() != "--temp 0.5" {
		t.Fatal("switching to embedded MTP retained an old argument or dropped custom settings")
	}
}

func TestGuidePreservesAdvancedLoRA(t *testing.T) {
	for _, args := range [][]string{{"--lora", "/a.gguf", "--lora", "/b.gguf"}, {"--lora-scaled", "/a.gguf", "0.8"}, {"--lora=/a.gguf,/b.gguf"}} {
		if _, rest, editable := guideLoRA(args); editable || !slices.Equal(rest, args) {
			t.Fatalf("guide rewrote %q", args)
		}
	}
}

func TestCompanionGuideVersionOverride(t *testing.T) {
	m := newTestModel(t, TabCatalog)
	dir := filepath.Dir(seedSingleMMProj(t, m))
	draft := filepath.Join(dir, "dflash-target.gguf")
	if err := os.WriteFile(draft, nil, 0600); err != nil {
		t.Fatal(err)
	}
	m.openCatalogForm(catalogPrefill{ID: "guide", Ref: "hf:vlmorg/vlmrepo", Quant: "q4_k_m", EnginePolicy: "llamAmpere/cuda13"})
	editor := m.modal.(*formModal)
	setFormCursor(t, editor, "companions")
	press := func(k tea.KeyType) { m.Update(tea.KeyMsg{Type: k}) }
	press(tea.KeyEnter)
	press(tea.KeyLeft)
	press(tea.KeyDown)
	press(tea.KeyLeft)
	press(tea.KeyCtrlS)
	preview := m.modal.(*confirmModal)
	if !strings.Contains(preview.body, "--spec-type draft-dflash2") || !strings.Contains(preview.body, "Check DFlash 2 support") {
		t.Fatal(preview.body)
	}
	press(tea.KeyEsc)
	press(tea.KeyEsc)
	if m.modal != editor || editor.findField("draft-model").text() != "" {
		t.Fatal("cancel should return to unchanged editor")
	}
}
