package router

// OpenAI-compatible image endpoint integration tests (ARCHITECTURE.md §9
// request lifecycle applied to POST /v1/images/generations and
// POST /v1/images/edits): the two routes share the exact inference
// pipeline — bearer auth, bounded body, exact catalog lookup, capability
// gate BEFORE residency acquisition, residency scheduler, model-ID
// translation and metrics — and additionally accept multipart/form-data
// bodies (the OpenAI image-edit shape, where "model" is a form field
// alongside the image file).

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

// imageCapabilities returns the fake engine capability record of an
// image-generation engine: the fully capable default record with
// SupportsImageGeneration enabled. (fake.DefaultCapabilities copies
// adapters.AllEndpoints, which includes both image endpoints.)
func imageCapabilities() adapters.Capabilities {
	caps := fake.DefaultCapabilities()
	caps.SupportsImageGeneration = true
	return caps
}

// chatOnlyCapabilities returns a capability record WITHOUT the image
// endpoints (a chat engine under Design A: the router must reject image
// requests on such a model with 400 before any residency acquisition).
func chatOnlyCapabilities() adapters.Capabilities {
	caps := fake.DefaultCapabilities()
	eps := make([]adapters.Endpoint, 0, len(caps.Endpoints))
	for _, e := range caps.Endpoints {
		if e == adapters.EndpointImagesGenerations || e == adapters.EndpointImagesEdits {
			continue
		}
		eps = append(eps, e)
	}
	caps.Endpoints = eps
	return caps
}

// imagesResponseShape decodes the OpenAI image response envelope.
type imagesResponseShape struct {
	Created int64 `json:"created"`
	Data    []struct {
		B64JSON string `json:"b64_json"`
		URL     string `json:"url"`
	} `json:"data"`
}

// buildMultipartBody builds a multipart/form-data body with a "model" form
// field followed by a small "image" file part (the OpenAI image-edit
// shape). Returns the body bytes and the exact Content-Type header value.
func buildMultipartBody(t *testing.T, model string, withModelField bool) ([]byte, string) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	if withModelField {
		if err := mw.WriteField("model", model); err != nil {
			t.Fatalf("WriteField(model): %v", err)
		}
	}
	if err := mw.WriteField("prompt", "a tiny test image"); err != nil {
		t.Fatalf("WriteField(prompt): %v", err)
	}
	part, err := mw.CreateFormFile("image", "input.png")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	// A minimal 1x1 PNG payload (the fake engine never decodes it).
	png, err := base64.StdEncoding.DecodeString("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
	if err != nil {
		t.Fatalf("decode PNG fixture: %v", err)
	}
	if _, err := part.Write(png); err != nil {
		t.Fatalf("write image part: %v", err)
	}
	if err := mw.Close(); err != nil {
		t.Fatalf("Close multipart writer: %v", err)
	}
	return buf.Bytes(), mw.FormDataContentType()
}

// postMultipart POSTs a multipart/form-data body to the test server.
func postMultipart(t *testing.T, srv *httptest.Server, path string, body []byte, contentType string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, srv.URL+path, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Content-Type", contentType)
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", path, err)
	}
	return resp
}

// ---------------------------------------------------------------------------
// Happy paths: generations (JSON) and edits (multipart AND JSON).
// ---------------------------------------------------------------------------

func TestImageGenerationsProxied(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "sd-image-model",
		Workload:     newTestWorkload(t, "sd-image-model", "sd-image-model"),
		Capabilities: imageCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	resp := postJSON(t, srv, "/v1/images/generations",
		`{"model":"sd-image-model","prompt":"a tiny test image","size":"512x512"}`)
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/images/generations = %d, want 200: %s", resp.StatusCode, body)
	}
	var img imagesResponseShape
	if err := json.Unmarshal(body, &img); err != nil {
		t.Fatalf("decode image response %q: %v", body, err)
	}
	if len(img.Data) != 1 || img.Data[0].B64JSON == "" {
		t.Fatalf("image response = %s, want one b64_json data entry", body)
	}
	// The payload must decode to a real PNG (the deterministic fake
	// image): the router proxies the engine response byte-for-byte.
	raw, err := base64.StdEncoding.DecodeString(img.Data[0].B64JSON)
	if err != nil {
		t.Fatalf("b64_json does not decode: %v", err)
	}
	if len(raw) < 8 || string(raw[:4]) != "\x89PNG" {
		t.Errorf("decoded payload is not a PNG: %q", raw[:min(len(raw), 8)])
	}

	// Exactly one engine load, and the fake engine served one generations
	// request (the rewritten model ID is recorded by the fake server).
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1", got)
	}
	h := loader.handle(0)
	if h == nil {
		t.Fatal("no fake engine handle recorded")
	}
	if got := h.Server().ImageGenerationsRequests(); got != 1 {
		t.Errorf("engine ImageGenerationsRequests = %d, want 1", got)
	}
}

func TestImageEditsMultipartPreserved(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "sd-image-model",
		Workload:     newTestWorkload(t, "sd-image-model", "sd-image-model"),
		Capabilities: imageCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	body, contentType := buildMultipartBody(t, "sd-image-model", true)
	resp := postMultipart(t, srv, "/v1/images/edits", body, contentType)
	respBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/images/edits (multipart) = %d, want 200: %s", resp.StatusCode, respBody)
	}
	var img imagesResponseShape
	if err := json.Unmarshal(respBody, &img); err != nil {
		t.Fatalf("decode image response %q: %v", respBody, err)
	}
	if len(img.Data) != 1 || img.Data[0].B64JSON == "" {
		t.Fatalf("image response = %s, want one b64_json data entry", respBody)
	}
	if got := loader.startCount(); got != 1 {
		t.Errorf("loader starts = %d, want 1", got)
	}
	h := loader.handle(0)
	if h == nil {
		t.Fatal("no fake engine handle recorded")
	}
	if got := h.Server().ImageEditsRequests(); got != 1 {
		t.Errorf("engine ImageEditsRequests = %d, want 1", got)
	}
}

func TestImageEditsJSONAccepted(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "sd-image-model",
		Workload:     newTestWorkload(t, "sd-image-model", "sd-image-model"),
		Capabilities: imageCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	// JSON-shaped edits are accepted too (the fake engine and sd-server
	// both serve the route; the router pipeline is content-type agnostic).
	resp := postJSON(t, srv, "/v1/images/edits",
		`{"model":"sd-image-model","prompt":"make it tiny","image":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}`)
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/images/edits (JSON) = %d, want 200: %s", resp.StatusCode, body)
	}
	var img imagesResponseShape
	if err := json.Unmarshal(body, &img); err != nil {
		t.Fatalf("decode image response %q: %v", body, err)
	}
	if len(img.Data) != 1 || img.Data[0].B64JSON == "" {
		t.Fatalf("image response = %s, want one b64_json data entry", body)
	}
	h := loader.handle(0)
	if h == nil {
		t.Fatal("no fake engine handle recorded")
	}
	if got := h.Server().ImageEditsRequests(); got != 1 {
		t.Errorf("engine ImageEditsRequests = %d, want 1", got)
	}
}

// ---------------------------------------------------------------------------
// Error paths: 400 missing model, 404 unknown, capability gate, 401, 413.
// ---------------------------------------------------------------------------

func TestImageRequestsMissingModelIs400(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "sd-image-model",
		Workload:     newTestWorkload(t, "sd-image-model", "sd-image-model"),
		Capabilities: imageCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	// JSON body without "model" → OpenAI-shaped 400.
	resp := postJSON(t, srv, "/v1/images/generations", `{"prompt":"no model here"}`)
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("POST generations without model = %d, want 400: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "missing_model" {
		t.Errorf("error code = %v, want missing_model", env.Error.Code)
	}
	if env.Error.Type != errTypeInvalidRequest {
		t.Errorf("error type = %q, want %q", env.Error.Type, errTypeInvalidRequest)
	}

	// Multipart body without a "model" form field → same 400.
	multipartBody, contentType := buildMultipartBody(t, "", false)
	resp = postMultipart(t, srv, "/v1/images/edits", multipartBody, contentType)
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("POST edits multipart without model = %d, want 400: %s", resp.StatusCode, body)
	}
	env = decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "missing_model" {
		t.Errorf("error code = %v, want missing_model", env.Error.Code)
	}

	// Zero loads: a missing model never reaches the engine.
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for missing model", got)
	}
}

func TestImageRequestsUnknownModelIs404WithZeroLoaderCalls(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "known-image-model",
		Workload:     newTestWorkload(t, "known-image-model", "known-image-model"),
		Capabilities: imageCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	for _, path := range []string{"/v1/images/generations", "/v1/images/edits"} {
		resp := postJSON(t, srv, path, `{"model":"definitely-not-in-catalog","prompt":"x"}`)
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("POST %s unknown model = %d, want 404: %s", path, resp.StatusCode, body)
		}
		env := decodeError(t, body)
		if env.Error.Code == nil || *env.Error.Code != "model_not_found" {
			t.Errorf("POST %s error code = %v, want model_not_found", path, env.Error.Code)
		}
		if env.Error.Param == nil || *env.Error.Param != "model" {
			t.Errorf("POST %s error param = %v, want model", path, env.Error.Param)
		}
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for unknown models", got)
	}
}

func TestImageCapabilityGateBeforeResidency(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	// A chat-only model (no image endpoints in its capability record).
	entry := CatalogEntry{
		PublicID:     "chat-only-model",
		Workload:     newTestWorkload(t, "chat-only-model", "chat-only-model"),
		Capabilities: chatOnlyCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{}, loader, entry)

	for _, path := range []string{"/v1/images/generations", "/v1/images/edits"} {
		resp := postJSON(t, srv, path, `{"model":"chat-only-model","prompt":"x"}`)
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("POST %s on chat-only model = %d, want 400: %s", path, resp.StatusCode, body)
		}
		env := decodeError(t, body)
		if env.Error.Code == nil || *env.Error.Code != "endpoint_unsupported" {
			t.Errorf("POST %s error code = %v, want endpoint_unsupported", path, env.Error.Code)
		}
		if !strings.Contains(env.Error.Message, "does not support") {
			t.Errorf("POST %s message = %q, want an explicit endpoint_unsupported message", path, env.Error.Message)
		}
	}
	// The gate must fire BEFORE any residency acquisition: zero loads.
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 (capability gate must not load)", got)
	}
}

func TestImageRequestsRequireBearerAuth(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "sd-image-model",
		Workload:     newTestWorkload(t, "sd-image-model", "sd-image-model"),
		Capabilities: imageCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{APIKey: "sekret"}, loader, entry)

	// No bearer token → 401 on both image routes, zero loads.
	for _, path := range []string{"/v1/images/generations", "/v1/images/edits"} {
		resp, err := srv.Client().Post(srv.URL+path, "application/json",
			strings.NewReader(`{"model":"sd-image-model","prompt":"x"}`))
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusUnauthorized {
			t.Fatalf("POST %s without auth = %d, want 401: %s", path, resp.StatusCode, body)
		}
		env := decodeError(t, body)
		if env.Error.Type != errTypeAuth {
			t.Errorf("POST %s error type = %q, want %q", path, env.Error.Type, errTypeAuth)
		}
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for unauthenticated requests", got)
	}

	// Correct bearer token → 200.
	req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/images/generations",
		strings.NewReader(`{"model":"sd-image-model","prompt":"x"}`))
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer sekret")
	req.Header.Set("Content-Type", "application/json")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST /v1/images/generations (auth): %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/images/generations (auth) = %d, want 200: %s", resp.StatusCode, body)
	}
}

func TestImageRequestBodyTooLargeIs413(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := CatalogEntry{
		PublicID:     "bounded-image-model",
		Workload:     newTestWorkload(t, "bounded-image-model", "bounded-image-model"),
		Capabilities: imageCapabilities(),
		Provisioned:  true,
	}
	_, srv := testRouter(t, Config{MaxRequestBodyBytes: 1024}, loader, entry)

	// Oversized JSON generations body → 413 before model extraction.
	resp := postJSON(t, srv, "/v1/images/generations",
		`{"model":"bounded-image-model","prompt":"`+strings.Repeat("x", 2048)+`"}`)
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized generations body = %d, want 413: %s", resp.StatusCode, body)
	}
	env := decodeError(t, body)
	if env.Error.Code == nil || *env.Error.Code != "request_too_large" {
		t.Errorf("error code = %v, want request_too_large", env.Error.Code)
	}

	// Oversized multipart edits body (a huge "model" form field) → 413.
	bigBody, contentType := buildMultipartBody(t, strings.Repeat("m", 4096), true)
	resp = postMultipart(t, srv, "/v1/images/edits", bigBody, contentType)
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized edits body = %d, want 413: %s", resp.StatusCode, body)
	}
	if got := loader.startCount(); got != 0 {
		t.Errorf("loader starts = %d, want 0 for oversized bodies", got)
	}
}

// ---------------------------------------------------------------------------
// /v1/models advertising for image-generation engines.
// ---------------------------------------------------------------------------

func TestModelsAdvertiseImageGeneration(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	imgCaps := imageCapabilities()

	imageModel := newTestWorkload(t, "image-model", "org/sd-model:gguf")
	textModel := newTestWorkload(t, "text-model", "text-model")
	chatCaps := fake.DefaultCapabilities() // SupportsImageGeneration false

	entries := []CatalogEntry{
		{PublicID: "org/sd-model:gguf", Workload: imageModel, Capabilities: imgCaps, Provisioned: true},
		{PublicID: "text-model", Workload: textModel, Capabilities: chatCaps, Provisioned: true},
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
	contains := func(list []string, want string) bool {
		for _, s := range list {
			if s == want {
				return true
			}
		}
		return false
	}

	var list struct {
		Data []entry `json:"data"`
	}
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d: %s", resp.StatusCode, body)
	}
	if err := json.Unmarshal(body, &list); err != nil {
		t.Fatalf("parse /v1/models: %v", err)
	}
	byID := map[string]entry{}
	for _, e := range list.Data {
		byID[e.ID] = e
	}

	// Image-generation engine: "image_generation" capability, image OUTPUT
	// modality, and image INPUT modality (the engine also serves the
	// image-edits endpoint).
	img := byID["org/sd-model:gguf"]
	if !contains(img.Capabilities, "image_generation") {
		t.Errorf("image model capabilities = %v, want image_generation advertised", img.Capabilities)
	}
	if !contains(img.Architecture.OutputModalities, "image") {
		t.Errorf("image model output_modalities = %v, want image", img.Architecture.OutputModalities)
	}
	if !contains(img.Architecture.InputModalities, "image") {
		t.Errorf("image model input_modalities = %v, want image (edits endpoint)", img.Architecture.InputModalities)
	}
	if !contains(img.Architecture.OutputModalities, "text") || !contains(img.Architecture.InputModalities, "text") {
		t.Errorf("image model modalities dropped text: %+v", img.Architecture)
	}

	// Chat model advertisement is UNCHANGED: no image_generation, text
	// modalities only.
	txt := byID["text-model"]
	if contains(txt.Capabilities, "image_generation") {
		t.Errorf("chat model advertised image_generation: %v", txt.Capabilities)
	}
	if contains(txt.Architecture.OutputModalities, "image") || contains(txt.Architecture.InputModalities, "image") {
		t.Errorf("chat model advertised image modalities: %+v", txt.Architecture)
	}

	// Single-model lookup of the image model (slash-bearing public ID).
	resp, err = srv.Client().Get(srv.URL + "/v1/models/org/sd-model:gguf")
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
	if !contains(single.Capabilities, "image_generation") || !contains(single.Architecture.OutputModalities, "image") {
		t.Errorf("single image model entry = %+v, want image_generation + image output", single)
	}
}

// TestModelsAdvertisePureImageGeneration locks in the advertisement of a
// PURE image-generation engine (sd-server shape: health, models listing
// and the two image endpoints — NO chat/completions or completions
// routes). GET /v1/models must advertise exactly ["image_generation"]
// (never "completion"), input_modalities ["text", "image"] (the edits
// endpoint takes an input image) and output_modalities ["image"] (never
// "text"). A generations-only variant (no edits endpoint) takes text
// input only, and a chat model keeps its unchanged ["completion"] /
// text-only advertisement.
func TestModelsAdvertisePureImageGeneration(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})

	// sd-server-shaped capabilities (mirrors the sdcpp adapter record):
	// image endpoints only, no text-generation routes.
	pureImageCaps := adapters.Capabilities{
		Formats: []string{"gguf", "safetensors"},
		Endpoints: []adapters.Endpoint{
			adapters.EndpointHealth,
			adapters.EndpointModels,
			adapters.EndpointImagesGenerations,
			adapters.EndpointImagesEdits,
		},
		SupportsImageGeneration: true,
	}
	// Generations-only variant: same engine minus the edits endpoint.
	generationsOnlyCaps := pureImageCaps
	generationsOnlyCaps.Endpoints = []adapters.Endpoint{
		adapters.EndpointHealth,
		adapters.EndpointModels,
		adapters.EndpointImagesGenerations,
	}

	entries := []CatalogEntry{
		{PublicID: "sd-model", Workload: newTestWorkload(t, "sd-model", "sd-model"), Capabilities: pureImageCaps, Provisioned: true},
		{PublicID: "sd-generations-only", Workload: newTestWorkload(t, "sd-generations-only", "sd-generations-only"), Capabilities: generationsOnlyCaps, Provisioned: true},
		{PublicID: "chat-model", Workload: newTestWorkload(t, "chat-model", "chat-model"), Capabilities: chatOnlyCapabilities(), Provisioned: true},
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
	var list struct {
		Data []entry `json:"data"`
	}
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models = %d: %s", resp.StatusCode, body)
	}
	if err := json.Unmarshal(body, &list); err != nil {
		t.Fatalf("parse /v1/models: %v", err)
	}
	byID := map[string]entry{}
	for _, e := range list.Data {
		byID[e.ID] = e
	}

	// Pure image-generation model (edits endpoint served): exactly
	// ["image_generation"], text+image input, image-only output.
	sd := byID["sd-model"]
	if !slices.Equal(sd.Capabilities, []string{"image_generation"}) {
		t.Errorf("pure image model capabilities = %v, want exactly [image_generation] (no completion)", sd.Capabilities)
	}
	if !slices.Equal(sd.Architecture.InputModalities, []string{"text", "image"}) {
		t.Errorf("pure image model input_modalities = %v, want exactly [text image]", sd.Architecture.InputModalities)
	}
	if !slices.Equal(sd.Architecture.OutputModalities, []string{"image"}) {
		t.Errorf("pure image model output_modalities = %v, want exactly [image] (no text)", sd.Architecture.OutputModalities)
	}

	// Generations-only variant: text input only (no edits endpoint).
	gen := byID["sd-generations-only"]
	if !slices.Equal(gen.Capabilities, []string{"image_generation"}) {
		t.Errorf("generations-only model capabilities = %v, want exactly [image_generation]", gen.Capabilities)
	}
	if !slices.Equal(gen.Architecture.InputModalities, []string{"text"}) {
		t.Errorf("generations-only model input_modalities = %v, want exactly [text]", gen.Architecture.InputModalities)
	}
	if !slices.Equal(gen.Architecture.OutputModalities, []string{"image"}) {
		t.Errorf("generations-only model output_modalities = %v, want exactly [image]", gen.Architecture.OutputModalities)
	}

	// Chat model advertisement is UNCHANGED: exactly ["completion"],
	// text-only modalities.
	chat := byID["chat-model"]
	if !slices.Equal(chat.Capabilities, []string{"completion"}) {
		t.Errorf("chat model capabilities = %v, want exactly [completion]", chat.Capabilities)
	}
	if !slices.Equal(chat.Architecture.InputModalities, []string{"text"}) ||
		!slices.Equal(chat.Architecture.OutputModalities, []string{"text"}) {
		t.Errorf("chat model modalities changed: %+v", chat.Architecture)
	}

	// Single-model lookup of the pure image model answers the same.
	resp, err = srv.Client().Get(srv.URL + "/v1/models/sd-model")
	if err != nil {
		t.Fatalf("GET /v1/models/{id}: %v", err)
	}
	body, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models/sd-model = %d: %s", resp.StatusCode, body)
	}
	var single entry
	if err := json.Unmarshal(body, &single); err != nil {
		t.Fatalf("parse /v1/models/{id}: %v", err)
	}
	if !slices.Equal(single.Capabilities, []string{"image_generation"}) ||
		!slices.Equal(single.Architecture.OutputModalities, []string{"image"}) {
		t.Errorf("single pure image model entry = %+v, want image_generation + image output only", single)
	}
}

// ---------------------------------------------------------------------------
// Unit coverage of the content-type-aware model extraction.
// ---------------------------------------------------------------------------

func TestExtractModelForRequestMultipart(t *testing.T) {
	t.Parallel()
	body, contentType := buildMultipartBody(t, "org/sd-model:gguf", true)
	r := httptest.NewRequest(http.MethodPost, "/v1/images/edits", bytes.NewReader(body))
	r.Header.Set("Content-Type", contentType)

	m, err := extractModelForRequest(r, body)
	if err != nil {
		t.Fatalf("extractModelForRequest (multipart): %v", err)
	}
	if m.id != "org/sd-model:gguf" {
		t.Errorf("multipart model id = %q, want org/sd-model:gguf", m.id)
	}
	// Multipart bodies are never rewritten: the span is not JSON.
	if m.json {
		t.Error("multipart extraction must not claim a rewritable JSON span")
	}

	// No "model" field → ErrModelMissing (the caller answers 400).
	noModel, contentType := buildMultipartBody(t, "", false)
	r2 := httptest.NewRequest(http.MethodPost, "/v1/images/edits", bytes.NewReader(noModel))
	r2.Header.Set("Content-Type", contentType)
	if _, err := extractModelForRequest(r2, noModel); err != ErrModelMissing {
		t.Errorf("multipart without model = %v, want ErrModelMissing", err)
	}

	// Malformed boundary → ErrModelMissing.
	r3 := httptest.NewRequest(http.MethodPost, "/v1/images/edits", bytes.NewReader(body))
	r3.Header.Set("Content-Type", "multipart/form-data")
	if _, err := extractModelForRequest(r3, body); err != ErrModelMissing {
		t.Errorf("multipart without boundary = %v, want ErrModelMissing", err)
	}
}

func TestExtractModelForRequestJSONUnchanged(t *testing.T) {
	t.Parallel()
	body := []byte(`{"model":"org/sd-model:gguf","prompt":"x"}`)
	r := httptest.NewRequest(http.MethodPost, "/v1/images/generations", bytes.NewReader(body))
	r.Header.Set("Content-Type", "application/json")

	m, err := extractModelForRequest(r, body)
	if err != nil {
		t.Fatalf("extractModelForRequest (JSON): %v", err)
	}
	if m.id != "org/sd-model:gguf" {
		t.Errorf("JSON model id = %q, want org/sd-model:gguf", m.id)
	}
	if !m.json {
		t.Error("JSON extraction must carry a rewritable span")
	}
	// The rewritable span still rewrites the body correctly.
	out := rewriteModelID(body, m, "translated")
	if !strings.Contains(string(out), `"translated"`) || !strings.Contains(string(out), `"prompt"`) {
		t.Errorf("rewriteModelID broke the JSON body: %s", out)
	}
}