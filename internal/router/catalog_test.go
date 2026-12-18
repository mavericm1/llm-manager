package router

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/engines/adapters/fake"
)

func TestCatalogValidationAndListing(t *testing.T) {
	w1 := newTestWorkload(t, "one", "one")
	w2 := newTestWorkload(t, "two", "two")

	if _, err := NewCatalog(CatalogEntry{PublicID: "", Workload: w1}); err == nil {
		t.Error("empty public ID accepted")
	}
	if _, err := NewCatalog(CatalogEntry{PublicID: "x", Workload: adapters.Workload{}}); err == nil {
		t.Error("entry without workload accepted")
	}
	if _, err := NewCatalog(
		CatalogEntry{PublicID: "dup", Workload: w1},
		CatalogEntry{PublicID: "dup", Workload: w2},
	); err == nil {
		t.Error("duplicate public ID accepted")
	}

	c, err := NewCatalog(
		CatalogEntry{PublicID: "zulu", Workload: w2},
		CatalogEntry{PublicID: "alpha", Workload: w1},
	)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	if got, ok := c.Get("alpha"); !ok || got.PublicID != "alpha" {
		t.Errorf("Get(alpha) = %+v, %v", got, ok)
	}
	if _, ok := c.Get("missing"); ok {
		t.Error("Get(missing) reported found")
	}
	list := c.List()
	if len(list) != 2 || list[0].PublicID != "alpha" || list[1].PublicID != "zulu" {
		t.Errorf("List() not deterministically sorted: %+v", list)
	}
}

// modelsStatuses fetches GET /v1/models and returns id → status.
func modelsStatuses(t *testing.T, srv *httptest.Server) map[string]ModelStatus {
	t.Helper()
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read /v1/models: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d: %s", resp.StatusCode, body)
	}
	var parsed struct {
		Object string `json:"object"`
		Data   []struct {
			ID     string      `json:"id"`
			Object string      `json:"object"`
			Status ModelStatus `json:"status"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		t.Fatalf("parse /v1/models: %v", err)
	}
	if parsed.Object != "list" {
		t.Errorf("object = %q, want list", parsed.Object)
	}
	out := map[string]ModelStatus{}
	for _, m := range parsed.Data {
		if m.Object != "model" {
			t.Errorf("entry %q object = %q, want model", m.ID, m.Object)
		}
		out[m.ID] = m.Status
	}
	return out
}

func TestModelStatusTransitions(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{
		StartDelay: 250 * time.Millisecond, // slow enough to observe "loading"
	})

	prov := newTestWorkload(t, "prov", "prov")
	caps := fake.DefaultCapabilities()
	noEmbed := caps
	noEmbed.Endpoints = []adapters.Endpoint{
		adapters.EndpointHealth,
		adapters.EndpointChatCompletions,
	}

	entries := []CatalogEntry{
		{PublicID: "missing-model", Workload: newTestWorkload(t, "missing-model", "missing-model"), Provisioned: false},
		{PublicID: "failed-provision", Workload: newTestWorkload(t, "failed-provision", "failed-provision"), Provisioned: false, ProvisionError: "download interrupted"},
		{PublicID: "downloading-model", Workload: newTestWorkload(t, "downloading-model", "downloading-model"), Downloading: true},
		{PublicID: "prov", Workload: prov, Capabilities: caps, Provisioned: true},
		{PublicID: "never-loaded", Workload: newTestWorkload(t, "never-loaded", "never-loaded"), Capabilities: caps, Provisioned: true},
		{PublicID: "no-embeddings", Workload: newTestWorkload(t, "no-embeddings", "no-embeddings"), Capabilities: noEmbed, Provisioned: true},
	}
	_, srv := testRouter(t, Config{}, loader, entries...)

	// Initial statuses.
	statuses := modelsStatuses(t, srv)
	wantInitial := map[string]ModelStatus{
		"missing-model":     StatusMissing,
		"failed-provision":  StatusFailed,
		"downloading-model": StatusDownloading,
		"prov":              StatusUnloaded,
		"never-loaded":      StatusUnloaded,
		"no-embeddings":     StatusUnloaded,
	}
	for id, want := range wantInitial {
		if got := statuses[id]; got != want {
			t.Errorf("status(%q) = %q, want %q", id, got, want)
		}
	}

	// No filesystem paths may leak through /v1/models.
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	for _, leak := range []string{"/models/", "/usr/bin", "fake-engine", "BaseDir", "base_dir", "abs_path", "AbsPath"} {
		if strings.Contains(string(body), leak) {
			t.Errorf("/v1/models leaks filesystem path marker %q: %s", leak, body)
		}
	}

	// Loading → ready transition: fire a request, observe "loading", then
	// "ready" once the load completes.
	chatDone := make(chan int, 1)
	go func() {
		resp, err := srv.Client().Post(srv.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(chatBody("prov", false)))
		if err != nil {
			chatDone <- -1
			return
		}
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		chatDone <- resp.StatusCode
	}()

	deadline := time.After(3 * time.Second)
	sawLoading := false
	for !sawLoading {
		select {
		case <-deadline:
			t.Fatal("never observed status 'loading' during cold start")
		case <-time.After(10 * time.Millisecond):
			if modelsStatuses(t, srv)["prov"] == StatusLoading {
				sawLoading = true
			}
		}
	}

	if code := <-chatDone; code != http.StatusOK {
		t.Fatalf("chat completion = %d, want 200", code)
	}
	if got := modelsStatuses(t, srv)["prov"]; got != StatusReady {
		t.Errorf("status(prov) after completion = %q, want ready", got)
	}

	// Capability gate: /v1/embeddings on a model without the embeddings
	// endpoint → 400 BEFORE any residency acquisition.
	resp = postJSON(t, srv, "/v1/embeddings", `{"model":"no-embeddings","input":"hello"}`)
	embBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("POST /v1/embeddings (unsupported) = %d, want 400: %s", resp.StatusCode, embBody)
	}
	env := decodeError(t, embBody)
	if env.Error.Code == nil || *env.Error.Code != "endpoint_unsupported" {
		t.Errorf("error code = %v, want endpoint_unsupported", env.Error.Code)
	}
	// The gate must not have spawned anything for no-embeddings; the only
	// start so far is the "prov" chat completion.
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1 (capability gate must not load)", got)
	}
}

func TestUnknownModelIs404WithZeroLoaderCalls(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "known",
		Workload:     newTestWorkload(t, "known", "known"),
		Capabilities: fake.DefaultCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	// Unknown model: OpenAI-shaped 404, zero loader invocation, zero
	// network fetch (the fake loader would otherwise be the only sink).
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("definitely-not-in-catalog", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("POST unknown model = %d, want 404: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if env.Error.Type != errTypeInvalidRequest {
		t.Errorf("error type = %q, want %q", env.Error.Type, errTypeInvalidRequest)
	}
	if env.Error.Code == nil || *env.Error.Code != "model_not_found" {
		t.Errorf("error code = %v, want model_not_found", env.Error.Code)
	}
	if env.Error.Param == nil || *env.Error.Param != "model" {
		t.Errorf("error param = %v, want model", env.Error.Param)
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for unknown model", got)
	}

	// Same for an unknown model on /v1/embeddings and /v1/completions.
	for _, path := range []string{"/v1/embeddings", "/v1/completions"} {
		resp := postJSON(t, srv, path, `{"model":"ghost","input":"x"}`)
		respBody, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("POST %s unknown model = %d, want 404: %s", path, resp.StatusCode, respBody)
		}
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0", got)
	}
}

func TestUnprovisionedEntryIs503(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:       "not-ready",
		Workload:       newTestWorkload(t, "not-ready", "not-ready"),
		Capabilities:   fake.DefaultCapabilities(),
		Provisioned:    false,
		ProvisionError: "model set not pulled yet; run: llmmgr pull not-ready",
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	resp := postJSON(t, srv, "/v1/chat/completions", chatBody("not-ready", false))
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("POST unprovisioned = %d, want 503: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if !strings.Contains(env.Error.Message, "llmmgr pull not-ready") {
		t.Errorf("503 message is not actionable: %q", env.Error.Message)
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for unprovisioned model", got)
	}
}
