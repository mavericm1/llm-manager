package router

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestCatalogValidationAndListing(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	if !strings.Contains(env.Error.Message, "/v1/models") || !strings.Contains(env.Error.Message, "catalog ID") {
		t.Errorf("missing catalog ID guidance: %s", env.Error.Message)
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

// TestModelsAdvertiseVisionModalities locks in capability discovery: a
// provisioned workload with an mmproj member must be advertised as
// multimodal with image input on GET /v1/models (and the single-model
// GET /v1/models/{id}, slashes included), while text-only and
// unprovisioned entries stay text-only. Clients gate image attachments
// on this metadata; llama-server advertises the same on its own
// /v1/models and the router must not strip it.
func TestModelsAdvertiseVisionModalities(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	caps := fake.DefaultCapabilities()

	vision := newTestWorkload(t, "vision-model", "unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl")
	vision.Members = append(vision.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj-F32.gguf",
		AbsPath:      "/models/vision-model/mmproj-F32.gguf",
		Size:         1024,
		SHA256:       strings.Repeat("c", 64),
	})
	vision.Options.Vision = true

	unprovVision := newTestWorkload(t, "vision-stub", "vision-stub")
	unprovVision.Members = append(unprovVision.Members, adapters.ResolvedMember{
		Role:         adapters.RoleMMProj,
		RelativePath: "mmproj-F32.gguf",
		AbsPath:      "/models/vision-stub/mmproj-F32.gguf",
		Size:         1024,
		SHA256:       strings.Repeat("d", 64),
	})
	unprovVision.Options.Vision = true

	entries := []CatalogEntry{
		{PublicID: "unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl", Workload: vision, Capabilities: caps, Provisioned: true},
		{PublicID: "text-model", Workload: newTestWorkload(t, "text-model", "text-model"), Capabilities: caps, Provisioned: true},
		{PublicID: "vision-stub", Workload: unprovVision, Capabilities: caps, Provisioned: false, ProvisionError: "not pulled"},
	}
	_, srv := testRouter(t, Config{}, loader, entries...)

	type arch struct {
		InputModalities  []string `json:"input_modalities"`
		OutputModalities []string `json:"output_modalities"`
	}
	type entry struct {
		ID           string   `json:"id"`
		Capabilities []string `json:"capabilities"`
		Architecture arch     `json:"architecture"`
	}
	byID := map[string]entry{}
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d: %s", resp.StatusCode, body)
	}
	var list struct {
		Data []entry `json:"data"`
	}
	if err := json.Unmarshal(body, &list); err != nil {
		t.Fatalf("parse /v1/models: %v", err)
	}
	for _, e := range list.Data {
		byID[e.ID] = e
	}

	contains := func(list []string, want string) bool {
		for _, s := range list {
			if s == want {
				return true
			}
		}
		return false
	}

	vis := byID["unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl"]
	if !contains(vis.Capabilities, "multimodal") {
		t.Errorf("vision model capabilities = %v, want multimodal advertised", vis.Capabilities)
	}
	if !contains(vis.Architecture.InputModalities, "image") || !contains(vis.Architecture.InputModalities, "text") {
		t.Errorf("vision model input_modalities = %v, want text+image", vis.Architecture.InputModalities)
	}

	txt := byID["text-model"]
	if contains(txt.Capabilities, "multimodal") || contains(txt.Architecture.InputModalities, "image") {
		t.Errorf("text model advertised as vision: capabilities=%v modalities=%v", txt.Capabilities, txt.Architecture.InputModalities)
	}

	stub := byID["vision-stub"]
	if contains(stub.Architecture.InputModalities, "image") {
		t.Errorf("unprovisioned stub advertised as vision: %v", stub.Architecture.InputModalities)
	}

	// Single-model lookup, including a slash-bearing public ID.
	resp, err = srv.Client().Get(srv.URL + "/v1/models/unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl")
	if err != nil {
		t.Fatalf("GET /v1/models/{id}: %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models/{id} = %d: %s", resp.StatusCode, body)
	}
	var single entry
	if err := json.Unmarshal(body, &single); err != nil {
		t.Fatalf("parse /v1/models/{id}: %v", err)
	}
	if single.ID != "unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl" || !contains(single.Architecture.InputModalities, "image") {
		t.Errorf("single model entry = %+v, want the vision model with image input", single)
	}

	// Unknown ID: OpenAI-shaped 404.
	resp, err = srv.Client().Get(srv.URL + "/v1/models/nope")
	if err != nil {
		t.Fatalf("GET /v1/models/nope: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("GET /v1/models/nope = %d, want 404", resp.StatusCode)
	}
}

func TestUnprovisionedEntryIs503(t *testing.T) {
	t.Parallel()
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

func TestModelMismatchClientGuidance(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:       "incompatible",
		Workload:       newTestWorkload(t, "incompatible", "incompatible"),
		ModelMismatch:  true,
		ProvisionError: "incompatible /private/path/to/worker",
	}
	_, srv := testRouter(t, Config{}, loader, entry)
	res := postJSON(t, srv, "/v1/chat/completions", chatBody("incompatible", false))
	body, _ := io.ReadAll(res.Body)
	_ = res.Body.Close()
	msg := decodeError(t, body).Error.Message
	if res.StatusCode != http.StatusServiceUnavailable || !strings.Contains(msg, "catalog check incompatible") ||
		strings.Contains(msg, "/private") || strings.Contains(msg, "pull") || loader.startCount() != 0 {
		t.Fatalf("unexpected mismatch response: %d %s", res.StatusCode, body)
	}
}

func TestEngineStartClientGuidance(t *testing.T) {
	t.Parallel()
	for class, hint := range map[adapters.ErrorClass]string{
		adapters.ErrClassIncompatibleWeights: "compatible GGUF model",
		adapters.ErrClassInsufficientMemory:  "ran out of memory",
		adapters.ErrClassUnknown:             "consult the manager logs",
	} {
		t.Run(string(class), func(t *testing.T) {
			const private = "/private/path/to/worker"
			boom := &supervisor.StartError{Classified: adapters.ClassifiedError{Class: class, Summary: private}, StderrTail: private}
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{StartErr: boom})
			entry := nativeEntry(t, "model", Messages)
			entry.Workload.Engine.Name = "llama.cpp"
			_, srv := testRouter(t, Config{}, loader, entry)
			for _, path := range []string{"/v1/chat/completions", "/v1/messages"} {
				res := postJSON(t, srv, path, chatBody("model", false))
				body, _ := io.ReadAll(res.Body)
				_ = res.Body.Close()
				if res.StatusCode != http.StatusServiceUnavailable || strings.Contains(string(body), private) || !strings.Contains(string(body), hint) {
					t.Errorf("%s: unexpected %d: %s", path, res.StatusCode, body)
				}
				if path == "/v1/chat/completions" {
					if code := decodeError(t, body).Error.Code; code == nil || *code != "engine_start_failed" {
						t.Errorf("unexpected error code: %s", body)
					}
				}
			}
		})
	}
}

func TestMemoryErrorOffloadHint(t *testing.T) {
	t.Parallel()
	all, few, cpu := -1, 8, 0
	for _, tc := range []struct {
		engine string
		layers *int
		want   bool
	}{
		{"llama.cpp", &all, true},
		{"llama.cpp", &few, true},
		{"llama.cpp", &cpu, false},
		{"llama.cpp", nil, false},
		{"other", &all, false},
	} {
		entry := nativeEntry(t, "model", Messages)
		entry.Workload.Engine.Name = tc.engine
		entry.Workload.Options.GPULayers = tc.layers
		boom := &supervisor.StartError{Classified: adapters.ClassifiedError{Class: adapters.ErrClassInsufficientMemory}}
		w := httptest.NewRecorder()
		inferenceRoutes[0].writeAcquireError(w, entry, boom)
		message := decodeError(t, w.Body.Bytes()).Error.Message
		if strings.Contains(message, "gpu-layers") != tc.want || !strings.Contains(message, "ran out of memory") {
			t.Errorf("%s: want offload hint %v, got %q", tc.engine, tc.want, message)
		}
	}
}

func TestCatalogClusterDigestIsolatesMemberMutations(t *testing.T) {
	t.Parallel()
	w := newTestWorkload(t, "model", "model")
	w.ModelSet.Format = "gguf"
	w.ModelSet.Members = []store.FileMember{
		{Role: "weights", RelativePath: "model.gguf", Size: 1024, SHA256: strings.Repeat("a", 64)},
	}
	entry := CatalogEntry{PublicID: "model", Workload: w, Provisioned: true}
	cat, err := NewCatalog(entry)
	if err != nil {
		t.Fatal(err)
	}
	origDigest := cat.clusterDigestFor(entry)
	if origDigest != clusterDigest(entry.Workload) {
		t.Fatalf("initial digest mismatch: got %q want %q", origDigest, clusterDigest(entry.Workload))
	}

	// Mutating the original slice passed to NewCatalog must not corrupt the snapshot.
	entry.Workload.ModelSet.Members[0].SHA256 = strings.Repeat("b", 64)
	if got := cat.clusterDigestFor(entry); got != clusterDigest(entry.Workload) || got == origDigest {
		t.Fatalf("stale digest after original input mutation: got %q want %q", got, clusterDigest(entry.Workload))
	}
	gotEntry, ok := cat.Get("model")
	if !ok {
		t.Fatal("missing catalog entry")
	}
	if got := cat.clusterDigestFor(gotEntry); got != origDigest {
		t.Fatalf("catalog snapshot mutated by original input: got %q want %q", got, origDigest)
	}

	// Mutating the slice returned from Get must still recompute the updated digest.
	gotEntry.Workload.ModelSet.Members[0].SHA256 = strings.Repeat("c", 64)
	wantMutated := clusterDigest(gotEntry.Workload)
	if got := cat.clusterDigestFor(gotEntry); got != wantMutated || got == origDigest {
		t.Fatalf("stale digest after Get mutation: got %q want %q", got, wantMutated)
	}
}

func TestCatalogVerificationSnapshotIsolation(t *testing.T) {
	t.Parallel()
	a, z := pendingEntry(t, "a"), pendingEntry(t, "z")
	cat, err := NewCatalog(z, a)
	if err != nil {
		t.Fatal(err)
	}
	initial := cat.snap.Load()
	ready := provisionedEntry(t, "a")
	ready.Workload.ModelSet.SetDigest = strings.Repeat("d", 64)
	next := cat.completeVerification(initial, 0, ready)
	if next == nil || next.verifyingCount != 1 || next.provisionedCount != 1 {
		t.Fatal("first verification did not publish its own counters")
	}
	if !initial.ordered[0].entry.Verifying || initial.verifyingCount != 2 || next.ordered[1] != initial.ordered[1] {
		t.Fatal("verification mutated the previous snapshot or rebuilt an unchanged record")
	}
	got, ok := cat.Get("a")
	if !ok || !got.Provisioned || cat.clusterDigestFor(got) != clusterDigest(ready.Workload) ||
		cat.clusterDigestFor(a) != clusterDigest(a.Workload) || !cat.List()[1].Verifying {
		t.Fatal("lookup, listing and digest disagree after partial verification")
	}
	if err := cat.Replace(provisionedEntry(t, "z")); err != nil {
		t.Fatal(err)
	}
	if cat.completeVerification(next, 1, provisionedEntry(t, "z")) != nil || len(cat.List()) != 1 {
		t.Fatal("stale publication undid a concurrent replacement")
	}
}

func TestModelsVideoInput(t *testing.T) {
	t.Parallel()
	e := provisionedEntry(t, "vision")
	e.Workload.Members = append(e.Workload.Members, adapters.ResolvedMember{
		Role: adapters.RoleMMProj, AbsPath: "/models/projector.gguf",
	})
	e.VideoInput = true
	rt, srv := testRouter(t, Config{}, &benchLoader{}, e)
	want := []string{"text", "image", "video"}
	list := clusterList(t, srv)
	if len(list) != 1 {
		t.Fatalf("got %d models, want 1", len(list))
	}
	if got := list[0].Architecture.InputModalities; !slices.Equal(got, want) {
		t.Fatalf("model list inputs = %v, want %v", got, want)
	}
	single := getDiscoveredModel(t, rt, e.PublicID)
	if !slices.Equal(single.Architecture.InputModalities, want) || !slices.Equal(single.Architecture.OutputModalities, []string{"text"}) {
		t.Errorf("single model architecture = %+v", single.Architecture)
	}
	for name, change := range map[string]func(*CatalogEntry){
		"image only": func(e *CatalogEntry) { e.VideoInput = false },
		"missing":    func(e *CatalogEntry) { e.Provisioned = false },
		"text only":  func(e *CatalogEntry) { e.Workload.Members = e.Workload.Members[:1] },
		"audio only": func(e *CatalogEntry) { e.AudioOnlyProjector = true },
		"embeddings": func(e *CatalogEntry) { e.EmbeddingMode = true },
		"ranking":    func(e *CatalogEntry) { e.RankingMode = true },
	} {
		other := e
		change(&other)
		if inputs := rt.modelEntryJSONFor(other, 0).Architecture.InputModalities; slices.Contains(inputs, "video") {
			t.Errorf("%s advertised video: %v", name, inputs)
		}
	}
}

func getDiscoveredModel(t *testing.T, rt *Router, id string) modelEntryJSON {
	t.Helper()
	rec := httptest.NewRecorder()
	rt.Handler().ServeHTTP(rec, httptest.NewRequest("GET", "/v1/models/"+id, nil))
	var single modelEntryJSON
	if err := json.Unmarshal(rec.Body.Bytes(), &single); err != nil {
		t.Fatal(err)
	}
	if rec.Code != http.StatusOK || single.ID != id || single.Architecture == nil {
		t.Fatalf("GET /v1/models/%s = %d: %s", id, rec.Code, rec.Body.String())
	}
	return single
}
