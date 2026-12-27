// Package router implements the OpenAI and Anthropic model router (workstream
// 1N, ARCHITECTURE.md §9; multi-model residency scheduler workstream 3E,
// §11 Phase 3): the provisioned catalog with exact-ID lookup, bearer
// authentication and the loopback bind policy, bounded request bodies, the
// multi-model admission scheduler (bounded queue, per-key single-flight
// cold-load coalescing, in-flight refcounting, fairness by oldest waiting
// group, min-residency drain-before-switch, reservation-backed admission
// with minimal LRU eviction, slot reservation through shutdown, crash
// monitoring and per-slot idle-TTL unloading), the unbuffered SSE
// reverse proxy with client-cancellation propagation, the router
// telemetry (GET /metrics: Prometheus + JSON) and the atomic SIGHUP
// catalog hot-reload.
//
// Stdlib-only by contract: the package imports only the standard library
// and the frozen internal packages (adapters runtime contract, hwdetect
// snapshot types).
package router

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"slices"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
)

// Router serves the public catalog, inference routes, health and metrics.
type Router struct {
	cluster   *cluster
	shutdown  context.Context
	cancel    context.CancelFunc
	catalog   *Catalog
	sched     *scheduler
	limiter   *BodyLimiter
	transport *http.Transport
	apiKey    string
	mux       *http.ServeMux
	// Serialize verification publication with explicit catalog reloads.
	verifyMu           sync.Mutex
	cancelVerification context.CancelFunc
	verificationDone   chan struct{}
	// metrics is the shared thread-safe counter set (read by
	// MetricsSnapshot, incremented by the request handlers and the
	// scheduler).
	metrics *routerMetrics
}

// NewRouter validates the bind policy (ARCHITECTURE.md §9), applies the
// configuration defaults and wires the catalog, the multi-model residency
// scheduler over the given workload loader, and the body limiter.
func NewRouter(cfg Config, catalog *Catalog, loader adapters.WorkloadLoader) (*Router, error) {
	if catalog == nil {
		return nil, errors.New("router: catalog is required")
	}
	if loader == nil {
		return nil, errors.New("router: workload loader is required")
	}
	if err := ValidateBindPolicy(cfg.Host, cfg.APIKey); err != nil {
		return nil, err
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, err
	}
	c, err := newCluster(cfg.Cluster, cfg.Host, cfg.APIKey)
	if err != nil {
		return nil, err
	}
	metrics := &routerMetrics{}
	sched, err := newScheduler(cfg, loader, metrics)
	if err != nil {
		return nil, err
	}
	if c != nil {
		sched.changed = c.changed
	}
	shutdown, cancel := context.WithCancel(context.Background())
	rt := &Router{
		cluster:  c,
		shutdown: shutdown, cancel: cancel,
		catalog:   catalog,
		sched:     sched,
		limiter:   NewBodyLimiter(cfg.MaxRequestBodyBytes, cfg.MaxConcurrentBodyBytes),
		transport: newProxyTransport(),
		apiKey:    cfg.APIKey,
		mux:       http.NewServeMux(),
		metrics:   metrics,
	}
	// /healthz stays accessible independently of cold model state and is
	// never bearer-protected (ARCHITECTURE.md §9).
	rt.mux.HandleFunc("GET /healthz", rt.handleHealthz)
	// /metrics: router telemetry (Prometheus text + JSON), authenticated
	// like the rest of the protected surface (ARCHITECTURE.md §9).
	rt.mux.Handle("GET /metrics", rt.requireBearerAuth(http.HandlerFunc(rt.handleMetrics)))
	rt.mux.Handle("GET /models", rt.requireBearerAuth(http.HandlerFunc(rt.handleModels)))
	rt.mux.Handle("GET /v1/models", rt.requireBearerAuth(http.HandlerFunc(rt.handleModels)))
	// Single-model lookup (OpenAI GET /v1/models/{model}); the {id...}
	// multi-segment wildcard keeps slash-bearing public IDs such as
	// "unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl" addressable.
	rt.mux.Handle("GET /v1/models/{id...}", rt.requireBearerAuth(http.HandlerFunc(rt.handleModel)))
	rt.registerCluster()
	for i, route := range inferenceRoutes {
		rt.registerInference(i, route)
	}
	// Any other /v1/ route: OpenAI-shaped 404 (authenticated surface).
	rt.mux.Handle("/v1/", rt.requireBearerAuth(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		WriteOpenAIError(w, http.StatusNotFound, errTypeInvalidRequest, "not_found", "", "unknown router endpoint")
	})))
	return rt, nil
}

// Handler returns the router's http.Handler.
func (rt *Router) Handler() http.Handler { return rt.mux }

// Close gracefully stops any resident engine, rejects queued waiters and
// stops the background timers (ARCHITECTURE.md §9). It honors ctx
// cancellation.
func (rt *Router) Close(ctx context.Context) error {
	rt.cancel()
	rt.verifyMu.Lock()
	done := rt.verificationDone
	rt.verifyMu.Unlock()
	if done != nil {
		select {
		case <-done:
		case <-ctx.Done():
		}
	}
	err := rt.sched.Close(ctx)
	if rt.transport != nil {
		rt.transport.CloseIdleConnections()
	}
	return err
}

// ReloadCatalog atomically hot-reloads the catalog (SIGHUP workflow): every
// new entry is validated BEFORE the swap, so an invalid catalog (empty or
// duplicate public IDs, entries without a workload) fails cleanly and
// leaves the existing catalog 100% untouched. Active streams and
// still-cataloged resident slots continue undisturbed — the scheduler is
// not touched at all; only future catalog lookups see the new entries.
// Successful reloads increment CatalogReloadsTotal.
func (rt *Router) ReloadCatalog(entries ...CatalogEntry) error {
	return rt.ReloadCatalogWithSetup(entries, nil)
}

// ReloadCatalogWithSetup runs setup exactly once after validation and before
// the new workloads become visible. Use it to install their adapters. Setup
// must not block on verification or reenter the router.
func (rt *Router) ReloadCatalogWithSetup(entries []CatalogEntry, setup func()) error {
	rt.verifyMu.Lock()
	defer rt.verifyMu.Unlock()
	if err := rt.catalog.replace(entries, setup); err != nil {
		rt.RecordCatalogReloadFailure()
		return err
	}
	if rt.cancelVerification != nil {
		rt.cancelVerification()
	}
	rt.metrics.catalogReloads.Add(1)
	rt.sched.notifyChange()
	return nil
}

// RecordCatalogReloadFailure reports a rejected hot reload. Callers that
// fail while preparing entries must report it here. ReloadCatalog records
// its own validation errors.
func (rt *Router) RecordCatalogReloadFailure() {
	rt.metrics.catalogReloadFailures.Add(1)
}

// modelEntryJSON is one GET /v1/models data entry: the OpenAI list shape
// plus the availability status and the model's advertised modalities.
// It NEVER carries filesystem paths. The capabilities/architecture fields
// mirror what llama-server itself returns on its /v1/models: without them,
// OpenAI-compatible clients that discover model capabilities from the
// listing conclude a vision model is text-only and refuse to send images
// (llama-server advertises input_modalities [text image video] for a
// model with an mmproj projector; the router must not strip that).
type modelEntryJSON struct {
	ID        string      `json:"id"`
	Object    string      `json:"object"`
	Created   int64       `json:"created"`
	Status    ModelStatus `json:"status"`
	Verifying bool        `json:"verifying,omitempty"`
	// Capabilities are the compatibility capability slugs (the
	// llama.cpp /v1/models convention: "completion", plus "multimodal"
	// for vision models).
	Capabilities []string `json:"capabilities,omitempty"`
	Endpoints    []string `json:"endpoints,omitempty"`
	Operations   []string `json:"operations,omitempty"`
	// Architecture carries the input/output modalities (the
	// llama.cpp /v1/models convention).
	Architecture *modelArchitectureJSON `json:"architecture,omitempty"`
}

// modelArchitectureJSON advertises a model's input/output modalities.
type modelArchitectureJSON struct {
	InputModalities  []string `json:"input_modalities"`
	OutputModalities []string `json:"output_modalities"`
}

// visionAdvertised reports whether an entry should be advertised as
// image-capable: it is provisioned, and either it is a safetensors model
// served by a vision-capable external engine, or its workload carries a
// non-audio-only mmproj projector member with a vision-capable engine (or
// workload option). Unprovisioned stubs carry no members and stay text-only.
func visionAdvertised(e CatalogEntry) bool {
	if !e.Provisioned {
		return false
	}
	if e.Workload.ModelSet.Format == "safetensors" && e.Capabilities.SupportsVision && isExternalEntry(e) {
		return true
	}
	if e.AudioOnlyProjector {
		return false
	}
	if _, ok := e.Workload.MMProjPath(); !ok {
		return false
	}
	return e.Capabilities.SupportsVision || e.Workload.Options.Vision
}

func isExternalEntry(e CatalogEntry) bool {
	if e.Adapter != nil && external.IsExternalAdapter(e.Adapter.Name()) {
		return true
	}
	return external.IsExternalAdapter(e.Workload.Engine.Adapter)
}

// modelsResponseJSON is the OpenAI list envelope.
type modelsResponseJSON struct {
	Object string           `json:"object"`
	Data   []modelEntryJSON `json:"data"`
}

// handleHealthz reports router health independently of cold model state.
func (rt *Router) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

// modelEntryJSONFor builds one /v1/models entry for a catalog record.
// The advertisement mirrors what the engine actually serves:
//
//   - "completion" is advertised ONLY when the engine serves a text
//     generation endpoint (chat.completions or completions); a pure
//     image-generation engine (Capabilities.SupportsImageGeneration
//     without any text endpoint, e.g. stable-diffusion.cpp's sd-server)
//     advertises "image_generation" alone and outputs image only.
//   - "multimodal" + image INPUT modality when the workload carries an
//     mmproj projector on a vision-capable engine (visionAdvertised).
//   - "image_generation" + image OUTPUT modality when the engine
//     supports image generation; image INPUT modality additionally when
//     the engine also serves the image-edits endpoint (image edits take
//     an input image). An engine serving BOTH text generation and image
//     generation keeps "completion" + "image_generation" with text+image
//     modalities; "image" is never duplicated in either modality list.
func (rt *Router) modelEntryJSONFor(e CatalogEntry, now int64) modelEntryJSON {
	caps := e.Capabilities
	paths := e.InferenceEndpoints()
	servesTextGeneration := slices.Contains(paths, "/v1/chat/completions") || slices.Contains(paths, "/v1/completions")
	vision := visionAdvertised(e) && !e.AudioOnlyProjector && !e.RankingMode
	imageGeneration := caps.SupportsImageGeneration

	entry := modelEntryJSON{
		ID:         e.PublicID,
		Object:     "model",
		Created:    now,
		Status:     rt.sched.statusFor(e),
		Verifying:  e.Verifying,
		Endpoints:  paths,
		Operations: e.Operations(),
	}
	if servesTextGeneration {
		entry.Capabilities = append(entry.Capabilities, "completion")
	}
	if slices.Contains(paths, "/v1/embeddings") {
		entry.Capabilities = append(entry.Capabilities, "embeddings")
	}
	if vision {
		entry.Capabilities = append(entry.Capabilities, "multimodal")
	}
	if imageGeneration {
		entry.Capabilities = append(entry.Capabilities, "image_generation")
	}

	for _, route := range inferenceRoutes {
		if route.slug != "" && route.supported(e) {
			entry.Capabilities = append(entry.Capabilities, route.slug)
		}
	}
	// Input modalities: text always (the prompt); image when the engine
	// is vision-advertised OR serves image generation with the edits
	// endpoint. A single boolean guard keeps "image" from ever being
	// duplicated when both apply.
	inputModalities := []string{"text"}
	if vision || (imageGeneration && caps.SupportsEndpoint(adapters.EndpointImagesEdits)) {
		inputModalities = append(inputModalities, "image")
	}
	// Output modalities: text only for text-generation engines; image
	// for image-generation engines. A pure image-generation engine
	// outputs image only (never "text").
	outputModalities := []string{}
	if servesTextGeneration {
		outputModalities = append(outputModalities, "text")
	}
	if imageGeneration {
		outputModalities = append(outputModalities, "image")
	}
	if slices.Contains(paths, "/v1/audio/transcriptions") || slices.Contains(entry.Operations, "GET /v1/realtime") {
		inputModalities = append(inputModalities, "audio")
	}
	if slices.Contains(paths, "/v1/audio/speech") {
		outputModalities = append(outputModalities, "audio")
	}
	entry.Architecture = &modelArchitectureJSON{
		InputModalities:  inputModalities,
		OutputModalities: outputModalities,
	}
	return entry
}

// handleModels lists the configured public IDs with availability metadata.
func (rt *Router) handleModels(w http.ResponseWriter, _ *http.Request) {
	entries := rt.catalog.List()
	resp := modelsResponseJSON{
		Object: "list",
		Data:   make([]modelEntryJSON, 0, len(entries)),
	}
	if rt.cluster != nil && rt.cluster.cfg.aggregates() {
		resp.Data = rt.clusterModels(entries)
	} else {
		now := time.Now().Unix()
		for _, e := range entries {
			resp.Data = append(resp.Data, rt.modelEntryJSONFor(e, now))
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

func unknownModelMessage(id string) string {
	return "Unknown catalog ID " + id + ". Use an exact ID from GET /v1/models. Local import aliases require a router-exposed catalog entry with that ID."
}

// handleModel returns the single GET /v1/models/{id} entry, or an OpenAI-shaped 404.
func (rt *Router) handleModel(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if rt.cluster != nil && rt.cluster.cfg.aggregates() {
		for _, m := range rt.clusterModels(rt.catalog.List()) {
			if m.ID == id {
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(m)
				return
			}
		}
		WriteOpenAIError(w, 404, errTypeInvalidRequest, "model_not_found", "model", unknownModelMessage(id))
		return
	}
	entry, ok := rt.catalog.Get(id)
	if !ok {
		WriteOpenAIError(w, http.StatusNotFound, errTypeInvalidRequest,
			"model_not_found", "model",
			unknownModelMessage(id))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(rt.modelEntryJSONFor(entry, time.Now().Unix()))
}

// handleInference enforces endpoint capability before residency acquisition.
func (rt *Router) handleInference(route inferenceRoute, rec *statusRecorder, r *http.Request, forwarded bool) {
	// 1. Bounded body read (per-request AND global concurrent budget;
	//    oversized Content-Length or chunked bodies → 413).
	body, release, err := rt.limiter.Read(r)
	if err != nil {
		if errors.Is(err, ErrBodyTooLarge) {
			route.writeError(rec, http.StatusRequestEntityTooLarge, errTypeInvalidRequest,
				"request_too_large", "", "request body exceeds the configured limit")
		} else {
			route.writeError(rec, http.StatusBadRequest, errTypeInvalidRequest,
				"invalid_body", "", "could not read the request body")
		}
		return
	}
	defer release()

	// Telemetry (ARCHITECTURE.md §9 /metrics): one inference attempt
	// entered admission; classify it succeeded/failed by the response
	// status actually written.
	rt.metrics.requestsTotal.Add(1)
	rec.admitted = true

	// 2. Exact catalog lookup of the top-level "model" value: unknown
	//    IDs answer with a protocol-specific 404 and ZERO network fetch
	//    and ZERO loader invocation. JSON bodies carry "model" as a
	//    top-level field; multipart/form-data bodies (OpenAI image
	//    edits) carry it as a form field.
	var m modelSpan
	if route.api == Transcription {
		m.id, err = transcriptionModel(r, body)
		if err != nil {
			route.writeError(rec, 400, errTypeInvalidRequest, "invalid_body", "", "Expected one model and one file in a multipart transcription request.")
			return
		}
	} else if route.api != 0 && (isMultipartRequest(r) || len(r.Header.Values("Content-Encoding")) != 0) {
		err = errInvalidFields
	} else {
		m, err = extractModelForRequest(r, body)
	}
	if errors.Is(err, errInvalidFields) {
		route.writeError(rec, http.StatusBadRequest, errTypeInvalidRequest, "invalid_body", "", "expected an uncompressed JSON object")
		return
	}
	if err != nil {
		route.writeError(rec, http.StatusBadRequest, errTypeInvalidRequest,
			"missing_model", "model", `request body must carry a top-level string "model" field`)
		return
	}
	var entry CatalogEntry
	var hint affinityHint
	if !forwarded && rt.cluster != nil && rt.cluster.cfg.aggregates() && m.json {
		hint = sessionHint(r, m.id, body)
	}
	// Only a completed proxy response can establish affinity. A failed
	// dial writes no status, and an aborted stream can already have a 200.
	var completed bool
	finish := func(done func(affinityOutcome)) {
		if rec.clientCanceled(completed) {
			done(affinityNeutral)
			return
		}
		done(responseOutcome(rec.status, completed))
	}
	var failed *peer
	var localDone func(affinityOutcome)
	for {
		selected, remote, done, ok := rt.resolve(route, rec, r, m.id, failed, hint)
		if !ok {
			return
		}
		if remote == nil {
			localDone = done
			entry = selected
			break
		}
		if failed == nil {
			if _, _, err := validateNativeRoute(route, r, body); err != nil {
				done(affinityNeutral)
				route.writeError(rec, http.StatusBadRequest, errTypeInvalidRequest, "invalid_body", "", "Invalid or unsupported fields for "+route.path+".")
				return
			}
		}
		dest := remote.target(m.id)
		var forwarded io.Reader = bytes.NewReader(body)
		size := int64(len(body))
		if original := remote.localID(m.id); original != m.id {
			if m.json {
				forwarded, size = rewriteModelReader(body, m, original)
			} else {
				forwarded, size, err = stripMultipartPrefix(r, body, m.id, original)
				if err != nil {
					done(affinityNeutral)
					route.writeError(rec, 400, errTypeInvalidRequest, "invalid_body", "model", "Unable to translate multipart model.")
					return
				}
			}
		}
		// Release this assignment before resolving a fallback, including
		// when ReverseProxy aborts a stream with http.ErrAbortHandler.
		dialFailed := func() bool {
			defer finish(done)
			completed = !rt.proxyTo(route, rec, r, dest, forwarded, size, release, nil)
			return !completed
		}()
		if !dialFailed {
			return
		}
		if failed != nil {
			route.writeError(rec, 503, errTypeServer, "model_unavailable", "model", "Unable to reach the serving nodes.")
			return
		}
		failed = remote
	}
	if localDone != nil {
		defer finish(localDone)
	}

	// 3. Unprovisioned configured entries: actionable 503.
	if !entry.Provisioned {
		route.writeUnprovisioned(rec, entry)
		return
	}

	// 4. Endpoint capability gate BEFORE acquiring residency.
	if !route.supported(entry) {
		if route.api != 0 {
			route.writeError(rec, http.StatusBadRequest, errTypeInvalidRequest, "unsupported_endpoint", "model", "The selected model does not support POST "+route.path+".")
			return
		}
		route.writeError(rec, http.StatusBadRequest, errTypeInvalidRequest,
			"endpoint_unsupported", "model",
			"the engine for model "+entry.PublicID+" does not support "+string(route.endpoint))
		return
	}

	autoload, rank, err := validateNativeRoute(route, r, body)
	if err != nil {
		route.writeError(rec, http.StatusBadRequest, errTypeInvalidRequest, "invalid_body", "", "Invalid or unsupported fields for "+route.path+".")
		return
	}

	// 5. Admission: single-flight coalesced residency with a bounded
	//    queue. The lease is held for the ENTIRE response lifetime,
	//    including full SSE streams, and released on completion,
	//    error or client disconnect.
	started := time.Now()
	lease, err := rt.sched.acquire(r.Context(), entry, admissionOptions{noAutoload: !autoload, forwarded: forwarded, origin: r.Header.Get(originHeader)})
	if err != nil {
		route.writeAcquireError(rec, entry, err)
		return
	}
	rec.metrics.admission.observe(time.Since(started))
	defer lease.Release()
	if (route.api == LlamaCompletion || route.api == LlamaInfill) && lease.workload.PublicModelID != entry.PublicID {
		route.writeError(rec, http.StatusConflict, errTypeInvalidRequest, "model_alias_conflict", "model", "Resident engine uses another public alias.")
		return
	}

	// 6. Translate the public model ID only when the adapter requires
	//    a different engine-side identifier; the bounded body bytes
	//    are otherwise preserved verbatim for proxying. Translation
	//    splices JSON bodies zero-copy via io.MultiReader; a
	//    multipart/form-data body (image edits) is preserved verbatim.
	var outBody io.Reader = bytes.NewReader(body)
	outLen := int64(len(body))
	// New single-model handlers either echo the selector or report the
	// resident alias checked above. Preserve the caller's public ID.
	if entry.Adapter != nil && m.json && (route.endpoint != "" || route.api&AllNativeAPIs != 0) {
		if translated := entry.Adapter.TranslateModelID(entry.PublicID, lease.workload); translated != m.id {
			outBody, outLen = rewriteModelReader(body, m, translated)
		}
	}

	// 7. Unbuffered reverse proxy with client-cancellation
	//    propagation. release is called as soon as the request body
	//    has been transmitted upstream (and guarded by defer release()).
	dest := proxyTarget{address: lease.Endpoint(), resident: lease}
	// These cpp-httplib forks finish the last chunk, then return false
	// from the stream provider. The server closes the socket even when it
	// advertised keep-alive. Never pool it for another (non-replayable) POST.
	switch lease.workload.Engine.Name {
	case "llamAmpere", "ik_llama.cpp", "prism-llama.cpp", "llama-cpp-turboquant":
		dest.closeAfterStream = m.stream
	}
	// An engine shared by aliases may echo the ID used to start it.
	if lease.workload.PublicModelID != entry.PublicID {
		dest.publicID = entry.PublicID
	}
	if rank != nil && rank.returnDocuments {
		// Keep the request charged while original documents are used in the response.
		rt.proxyTo(route, rec, r, dest, outBody, outLen, nil, rank.attachDocuments)
	} else {
		rt.proxyTo(route, rec, r, dest, outBody, outLen, release, nil)
	}
	completed = true
}

func validateNativeRoute(route inferenceRoute, r *http.Request, body []byte) (autoload bool, rank *rankRequest, err error) {
	autoload = true
	switch route.api {
	case Rerank:
		rank, err = parseRankRequest(r, body)
	case Speech:
		err = validateSpeech(r, body)
	case LlamaCompletion, LlamaInfill:
		autoload, err = validateLlamaCompletion(r, body, route.api == LlamaInfill)
	case Txt2Img, Img2Img:
		err = validateSDRequest(r, body, route.api == Img2Img)
	}
	return autoload, rank, err
}

// writeAcquireError maps scheduler acquisition errors to protocol-specific
// responses: 400 validation, 429 queue full, 503 startup/unavailable/
// placement-impossible, 504 wait/load timeout.
func (route inferenceRoute) writeAcquireError(w http.ResponseWriter, entry CatalogEntry, err error) {
	publicID := entry.PublicID
	switch {
	case errors.Is(err, errNotLoaded):
		route.writeError(w, http.StatusServiceUnavailable, errTypeServer, "model_not_loaded", "model", "The requested model is not ready and autoload is disabled.")
	case errors.Is(err, ErrQueueFull):
		route.writeError(w, http.StatusTooManyRequests, errTypeServer, "queue_full", "",
			"the router admission queue is full; retry shortly")
	case errors.Is(err, ErrQueueTimeout):
		route.writeError(w, http.StatusGatewayTimeout, errTypeServer, "queue_timeout", "model",
			"timed out waiting for a free request slot for model "+publicID)
	case errors.Is(err, ErrLoadTimeout):
		route.writeError(w, http.StatusGatewayTimeout, errTypeServer, "load_timeout", "model",
			"timed out waiting for the engine for model "+publicID+" to become ready")
	case errors.Is(err, ErrModelVerification):
		route.writeError(w, http.StatusServiceUnavailable, errTypeServer, "model_unavailable", "model",
			"The linked files for model "+publicID+" failed verification before launch. Check the original files and reload the catalog.")
	case errors.Is(err, ErrRouterClosed):
		route.writeError(w, http.StatusServiceUnavailable, errTypeServer, "router_closing", "",
			"the router is shutting down")
	case errors.Is(err, ErrPlacementImpossible):
		// Demonstrable impossibility (ARCHITECTURE.md §8): the workload can
		// never fit the allowed devices — an actionable 503, never a wait
		// and never an eviction of healthy residents.
		route.writeError(w, http.StatusServiceUnavailable, errTypeServer,
			"insufficient_capacity", "model",
			"the engine for model "+publicID+" cannot fit the available device capacity; free memory or choose a smaller model")
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		// The client disconnected; there is nobody left to answer.
		return
	default:
		// Use only the classification and public catalog metadata. The
		// loader error, summary and stderr may include paths or secrets.
		message := "the engine for model " + publicID + " failed to start; consult the manager logs for details"
		var classified interface{ ErrorClass() adapters.ErrorClass }
		if errors.As(err, &classified) {
			switch classified.ErrorClass() {
			case adapters.ErrClassIncompatibleWeights:
				hint := adapters.ModelFileHint(entry.Workload.Engine.Name, entry.Capabilities.Formats)
				message = "The engine could not load the weights for " + publicID + ". Check that all model files are complete. " + hint
			case adapters.ErrClassInsufficientMemory:
				message = "The engine ran out of memory while loading " + publicID + ". "
				if layers := entry.Workload.Options.GPULayers; entry.Workload.Engine.Name == "llama.cpp" && layers != nil && *layers != 0 {
					message += "Clear gpu-layers in the preset to let llama.cpp choose how many layers to offload, or reduce the context size."
				} else {
					message += "Free RAM or VRAM, choose a smaller model, or reduce the context size for text models."
				}
			}
		}
		route.writeError(w, http.StatusServiceUnavailable, errTypeServer, "engine_start_failed", "model", message)
	}
}
