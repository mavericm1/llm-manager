package tui

import (
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestRegistryPickerInstall(t *testing.T) {
	for _, failFirst := range []bool{false, true} {
		t.Run(fmt.Sprintf("failFirst=%t", failFirst), func(t *testing.T) {
			m := newTestModel(t, TabEngines)
			m.Update(tea.WindowSizeMsg{Width: 80, Height: 24})
			var hits atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hits.Add(1)
				if failFirst && r.URL.Path == "/alpha" {
					http.NotFound(w, r)
					return
				}
				_, _ = fmt.Fprint(w, r.URL.Path)
			}))
			defer srv.Close()
			m.svc.cfg.AllowInsecureLoopback = true
			var artifacts []store.RegistryArtifact
			for _, variant := range []string{"bravo", "alpha", "unselected"} {
				payload := "/" + variant
				digest := fmt.Sprintf("%x", sha256.Sum256([]byte(payload)))
				artifacts = append(artifacts, store.RegistryArtifact{
					Name: "llama.cpp", Variant: variant, Mode: store.ModePrebuilt, UpstreamVersion: "b1", RecipeRevision: 1,
					Backend: "cpu", Linkage: "fully-static", Adapter: "llama-server", AdapterVersion: 1,
					ArchiveFormat: installer.FormatRaw, Executable: "llama-server", ExecutablePath: "llama-server",
					SHA256: digest, ExecutableSHA256: digest, Size: int64(len(payload)), URLs: []string{srv.URL + payload},
				})
			}
			if err := m.svc.Stores().EngineList().Update(t.Context(), func(doc *store.EngineListDoc) error {
				doc.Channels["stable"] = store.ChannelState{LastSnapshot: 1, Expires: time.Now().Add(time.Hour).UTC().Format(time.RFC3339), Artifacts: artifacts}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			var run func(tea.Cmd)
			run = func(cmd tea.Cmd) {
				if cmd == nil {
					return
				}
				msg := cmd()
				if batch, ok := msg.(tea.BatchMsg); ok {
					for _, child := range batch {
						run(child)
					}
					return
				}
				_, next := m.Update(msg)
				run(next)
			}
			open := func() *registryPicker {
				_, cmd := m.Update(key('I'))
				run(cmd)
				p, ok := m.modal.(*registryPicker)
				if !ok {
					t.Fatalf("picker %T: %s", m.modal, m.statusMsg)
				}
				return p
			}
			p := open()
			if hits.Load() != 0 {
				t.Fatal("browsing a current snapshot downloaded files")
			}
			m.Update(tea.KeyMsg{Type: tea.KeyEnter})
			if m.modal != p {
				t.Fatal("empty selection closed picker")
			}
			m.Update(tea.KeyMsg{Type: tea.KeySpace})
			y := selectedRowY(t, m.View(), "alpha")
			updateMouse(t, m, mousePress(5, y+1))
			frame := ansiSGR.ReplaceAllString(m.View(), "")
			if !strings.Contains(frame, "2 selected") || !strings.Contains(frame, "Compatible") || !strings.Contains(frame, "bravo") {
				t.Fatal(frame)
			}
			lines := strings.Split(frame, "\n")
			if len(lines) != 24 || lipglossWidth(frame) > 80 {
				t.Fatalf("overflow: %s", frame)
			}
			x := strings.Index(lines[2], "Install")
			_, cmd := m.Update(mousePress(x, 2))
			if cmd == nil || m.modal != nil {
				t.Fatal("install button did not submit")
			}
			run(cmd)
			if !m.catalog.loaded || !m.engines.loaded || hits.Load() != 2 {
				t.Fatalf("hits %d, status %s", hits.Load(), m.statusMsg)
			}
			if failFirst {
				if len(m.engines.installed) != 1 || m.engines.installed[0].Install.Variant != "bravo" || !m.statusIsErr || !strings.Contains(m.statusMsg, "1/2") {
					t.Fatal(m.statusMsg)
				}
				return
			}
			if len(m.engines.installed) != 2 || !m.engines.installed[0].Active || !m.engines.installed[1].Active {
				t.Fatal(m.statusMsg)
			}
			p = open()
			m.Update(tea.KeyMsg{Type: tea.KeySpace})
			if p.choices[0].selected || !strings.Contains(m.View(), "Active") || hits.Load() != 2 {
				t.Fatal(m.View())
			}
		})
	}
}

func TestRegistryPickerCompatibilityAndScroll(t *testing.T) {
	m := newTestModel(t, TabEngines)
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 16})
	var artifacts []store.RegistryArtifact
	for i := range 15 {
		artifacts = append(artifacts, store.RegistryArtifact{Name: "engine", Variant: fmt.Sprintf("cpu-%02d", i), Backend: "cpu", SHA256: fmt.Sprint(i), UpstreamVersion: "v2", RecipeRevision: 1})
	}
	artifacts[0].OS = "darwin"
	installed := []installer.InstalledView{{Install: store.EngineInstall{Name: "engine", Variant: "cpu-01", Version: "v1-r1", Digest: "older"}, Pinned: true},
		{Install: store.EngineInstall{Name: "engine", Variant: "cpu-02", Digest: "2"}}}
	p := &registryPicker{title: "Registry", choices: registryChoices(artifacts, installed, hwdetect.Snapshot{OS: "linux"})}
	m.openModal(p)
	if !strings.Contains(m.View(), "v1-r1") || !strings.Contains(m.View(), "Installed") {
		t.Fatal(m.View())
	}
	for i := range 2 {
		m.Update(key(' '))
		if p.choices[i].selected {
			t.Fatal("selected an installed or pinned package")
		}
		m.Update(key('j'))
	}
	m.Update(key('G'))
	m.Update(key(' '))
	if !strings.Contains(m.View(), "darwin") || !strings.Contains(m.View(), "Incompatible") || p.choices[14].selected {
		t.Fatal(m.View())
	}
	y := selectedRowY(t, m.View(), "cpu-00")
	updateMouse(t, m, mousePress(5, y-1))
	if !p.choices[13].selected {
		t.Fatal("click after scroll missed row")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.modal != nil {
		t.Fatal("cancel failed")
	}
}
