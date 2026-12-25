package tui

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
)

func TestTabFromNameInfer(t *testing.T) {
	for _, alias := range []string{"infer", "inference", "chat"} {
		tab, ok := TabFromName(alias)
		if !ok || tab != TabInfer {
			t.Errorf("TabFromName(%q) = (%v, %v), want (TabInfer, true)", alias, tab, ok)
		}
	}
	if tabNames[TabInfer] != "Infer" || compactTabNames[TabInfer] != "AI" {
		t.Errorf("Infer tab labels = (%q, %q), want (Infer, AI)", tabNames[TabInfer], compactTabNames[TabInfer])
	}
}

func TestInferTargetDiscoveryAndStreaming(t *testing.T) {
	const secretKey = "sk-test-infer-secret-never-render"
	var gotAuth string
	var gotModel string
	var gotUserPrompt string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			// Include a missing model and an image-only model ahead of the
			// ready chat model to verify Infer skips unusable models.
			_, _ = w.Write([]byte(`{"data":[` +
				`{"id":"not-downloaded","status":"missing","capabilities":["completion"]},` +
				`{"id":"sd-image","status":"ready","capabilities":["image_generation"]},` +
				`{"id":"llama-3.1-8b","status":"unloaded","capabilities":["completion"]},` +
				`{"id":"qwen4-35b-a3b","status":"ready","capabilities":["completion","multimodal","responses"],"endpoints":["/v1/chat/completions","/v1/responses"],"operations":["GET /v1/realtime"]}` +
				`]}`))
		case "/v1/chat/completions":
			var body struct {
				Model    string `json:"model"`
				Messages []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			gotModel = body.Model
			if len(body.Messages) > 0 {
				gotUserPrompt = body.Messages[len(body.Messages)-1].Content
			}
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			for _, tok := range []string{"Hello", " from", " infer!"} {
				_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", tok)
				if flusher != nil {
					flusher.Flush()
				}
			}
			_, _ = fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"completion_tokens\":3}}\n\ndata: [DONE]\n\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	m := newTestModel(t, TabInfer)
	m.width = 120
	m.height = 30
	m.server.Running = true
	m.server.Address = strings.TrimPrefix(srv.URL, "http://")
	m.rt.mu.Lock()
	m.rt.serverAPIKey = secretKey
	m.rt.mu.Unlock()
	m.instances = []InstanceInfo{{
		InstanceID:  "inst-1",
		Source:      "external",
		State:       "ready",
		PID:         999,
		ModelLabel:  "qwen4-35b-a3b",
		EngineLabel: "llamAmpere/cuda12",
		Endpoint:    "127.0.0.1:19999",
	}}

	opts := m.inferTargetOptions()
	if len(opts) != 2 || !opts[0].UseServerKey {
		t.Fatalf("inferTargetOptions = %+v, want router + 1 engine instance", opts)
	}

	// Refresh auto-selects the router server and discovers /v1/models.
	cmd := m.refreshInfer()
	if cmd == nil {
		t.Fatal("refreshInfer returned nil cmd")
	}
	msg := cmd()
	updated, _ := m.Update(msg)
	m = updated.(*Model)
	if m.infer.model != "qwen4-35b-a3b" || len(m.infer.models) != 4 {
		t.Fatalf("after /v1/models: model=%q models=%+v (want ready chat model qwen4-35b-a3b)", m.infer.model, m.infer.models)
	}
	if got := m.infer.models[0].Endpoints; len(got) != 2 || got[1] != "/v1/responses" {
		t.Fatalf("native routes missing: %v", got)
	}
	if got := m.infer.models[0].Operations; len(got) != 1 || got[0] != "GET /v1/realtime" {
		t.Fatalf("operations lost: %v", got)
	}
	if gotAuth != "Bearer "+secretKey {
		t.Errorf("/v1/models Authorization = %q, want Bearer <key>", gotAuth)
	}

	// Empty-state view renders available /v1/models options with statuses.
	emptyView := m.View()
	if !strings.Contains(emptyView, "Available from /v1/models:") || !strings.Contains(emptyView, "llama-3.1-8b") {
		t.Errorf("empty Infer view missing /v1/models options:\n%s", emptyView)
	}

	// Pressing 'm' opens the model picker modal with router models.
	updated, _ = m.Update(key('m'))
	m = updated.(*Model)
	if _, ok := m.modal.(*paletteModal); !ok {
		t.Fatalf("'m' opened modal %T, want *paletteModal", m.modal)
	}
	updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	m = updated.(*Model)

	// Wildcard bind addresses normalize to 127.0.0.1 for client dialing.
	if got := normalizeInferEndpoint("0.0.0.0:8080"); got != "http://127.0.0.1:8080" {
		t.Errorf("normalizeInferEndpoint(0.0.0.0:8080) = %q, want http://127.0.0.1:8080", got)
	}

	// Enter prompt mode, type a prompt containing 'q' (must NOT quit), and send.
	updated, _ = m.Update(key('i'))
	m = updated.(*Model)
	if !m.infer.inPrompt {
		t.Fatal("'i' did not enter prompt input mode")
	}
	for _, r := range "quick test" {
		updated, _ = m.Update(key(r))
		m = updated.(*Model)
	}
	if m.quitting {
		t.Fatal("typing 'q' inside Infer prompt mode triggered quit")
	}

	updated, streamCmd := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	m = updated.(*Model)
	if !m.infer.generating || streamCmd == nil {
		t.Fatalf("Enter did not start streaming: generating=%v cmd=%v", m.infer.generating, streamCmd != nil)
	}

	// Drain streaming SSE messages.
	for streamCmd != nil {
		ev := streamCmd()
		updated, streamCmd = m.Update(ev)
		m = updated.(*Model)
	}

	if m.infer.generating {
		t.Fatal("generating still true after stream finished")
	}
	if gotModel != "qwen4-35b-a3b" || gotUserPrompt != "quick test" {
		t.Errorf("request got model=%q prompt=%q", gotModel, gotUserPrompt)
	}
	if len(m.infer.messages) != 2 || m.infer.messages[1].Content != "Hello from infer!" {
		t.Fatalf("messages = %+v, want assistant reply 'Hello from infer!'", m.infer.messages)
	}

	view := m.View()
	if !strings.Contains(view, "Hello from infer!") {
		t.Errorf("viewInfer missing assistant reply:\n%s", view)
	}
	if strings.Contains(view, secretKey) {
		t.Fatal("SECRET LEAK: API key appeared in rendered Infer view")
	}

	// 'c' clears conversation.
	updated, _ = m.Update(key('c'))
	m = updated.(*Model)
	if len(m.infer.messages) != 0 {
		t.Errorf("'c' did not clear messages: len=%d", len(m.infer.messages))
	}
}

func TestInferSwitchToRouterClearsDirectAlias(t *testing.T) {
	m := &Model{}
	m.applyInferTarget(inferTargetOption{Endpoint: "direct", Model: "local-alias"})
	m.infer.models = []inferModelInfo{{ID: "local-alias"}}
	m.applyInferTarget(inferTargetOption{Endpoint: "router", UseServerKey: true})
	m.handleInferModelsMsg(inferModelsMsg{endpoint: "direct", models: []inferModelInfo{{ID: "local-alias"}}})
	if m.infer.model != "" || len(m.infer.models) != 0 || m.sendInferPrompt("hello") != nil {
		t.Fatal("direct alias crossed over to router")
	}
	missing := inferModelInfo{ID: "missing-copy", Status: "missing"}
	m.handleInferModelsMsg(inferModelsMsg{endpoint: "router", models: []inferModelInfo{missing, {ID: "catalog-id", Status: "unloaded"}}})
	if m.infer.model != "catalog-id" {
		t.Fatalf("selected %q", m.infer.model)
	}
	m.handleInferModelsMsg(inferModelsMsg{endpoint: "router", models: []inferModelInfo{missing}})
	if m.infer.model != "" {
		t.Fatalf("picked unavailable entry %q", m.infer.model)
	}
}

func TestInferBrowseAndUnselect(t *testing.T) {
	m := newTestModel(t, TabInfer)
	m.width, m.height = 80, 20
	m.infer.endpoint = "test"
	var models []inferModelInfo
	for i := range 25 {
		models = append(models, inferModelInfo{ID: fmt.Sprintf("chat-%02d", i)})
	}
	msg := inferModelsMsg{endpoint: "test", models: models}
	m.Update(msg)
	m.Update(key('G'))
	if !strings.Contains(m.View(), "chat-24") {
		t.Error("last model not visible")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.infer.model != "chat-24" || m.infer.inPrompt {
		t.Fatalf("selection = %q", m.infer.model)
	}
	updateMouse(t, m, mousePress(5, 9))
	if m.infer.model != "chat-18" {
		t.Fatalf("clicked model = %q", m.infer.model)
	}
	m.Update(key('u'))
	m.Update(msg)
	if m.infer.model != "" {
		t.Fatal("refresh undid deselection")
	}
	m.Update(key('j'))
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.infer.model == "" {
		t.Fatal("cannot reselect")
	}
}
