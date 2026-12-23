// Package router implements the OpenAI-compatible model router (workstream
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
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// Router is the OpenAI-compatible HTTP surface: GET /healthz (always open,
// independent of cold model state), GET /metrics (Prometheus + JSON
// telemetry, ARCHITECTURE.md §9), GET /v1/models and the inference
// endpoints POST /v1/chat/completions, POST /v1/completions,
// POST /v1/embeddings and the OpenAI-compatible image endpoints
// POST /v1/images/generations / POST /v1/images/edits, protected by
// bearer authentication when an API key is configured.
type Router struct {
	catalog   *Catalog
	sched     *scheduler
	limiter   *BodyLimiter
	transport *http.Transport
	apiKey    string
	mux       *http.ServeMux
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
	metrics := &routerMetrics{}
	sched, err := newScheduler(cfg, loader, metrics)
	if err != nil {
		return nil, err
	}
	rt := &Router{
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
	rt.mux.Handle("GET /v1/models", rt.requireBearerAuth(http.HandlerFunc(rt.handleModels)))
	// Single-model lookup (OpenAI GET /v1/models/{model}); the {id...}
	// multi-segment wildcard keeps slash-bearing public IDs such as
	// "unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl" addressable.
	rt.mux.Handle("GET /v1/models/{id...}", rt.requireBearerAuth(http.HandlerFunc(rt.handleModel)))
	rt.mux.Handle("POST /v1/chat/completions", rt.requireBearerAuth(rt.makeInferenceHandler(adapters.EndpointChatCompletions)))
	rt.mux.Handle("POST /v1/completions", rt.requireBearerAuth(rt.makeInferenceHandler(adapters.EndpointCompletions)))
	rt.mux.Handle("POST /v1/embeddings", rt.requireBearerAuth(rt.makeInferenceHandler(adapters.EndpointEmbeddings)))
	// OpenAI-compatible image endpoints (diffusion engines such as
	// stable-diffusion.cpp's sd-server). Same bearer auth, body limiter,
	// exact catalog lookup, capability gate, residency scheduler and
	// metrics as the inference endpoints above; /v1/images/edits bodies
	// may be multipart/form-data (the model is a form field).
	rt.mux.Handle("POST /v1/images/generations", rt.requireBearerAuth(rt.makeInferenceHandler(adapters.EndpointImagesGenerations)))
	rt.mux.Handle("POST /v1/images/edits", rt.requireBearerAuth(rt.makeInferenceHandler(adapters.EndpointImagesEdits)))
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
	if err := rt.catalog.Replace(entries...); err != nil {
		return err
	}
	rt.metrics.catalogReloads.Add(1)
	return nil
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
	ID      string      `json:"id"`
	Object  string      `json:"object"`
	Created int64       `json:"created"`
	Status  ModelStatus `json:"status"`
	// Capabilities are the compatibility capability slugs (the
	// llama.cpp /v1/models convention: "completion", plus "multimodal"
	// for vision models).
	Capabilities []string `json:"capabilities,omitempty"`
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
// image-capable: it is provisioned, its workload carries an mmproj
// projector member, and the selected engine (or the workload options)
// supports vision. Unprovisioned stubs carry no members and stay
// text-only.
func visionAdvertised(e CatalogEntry) bool {
	if !e.Provisioned {
		return false
	}
	if _, ok := e.Workload.MMProjPath(); !ok {
		return false
	}
	return e.Capabilities.SupportsVision || e.Workload.Options.Vision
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
	servesTextGeneration := caps.SupportsEndpoint(adapters.EndpointChatCompletions) ||
		caps.SupportsEndpoint(adapters.EndpointCompletions)
	vision := visionAdvertised(e)
	imageGeneration := caps.SupportsImageGeneration

	entry := modelEntryJSON{
		ID:      e.PublicID,
		Object:  "model",
		Created: now,
		Status:  rt.sched.statusFor(e),
	}
	if servesTextGeneration {
		entry.Capabilities = append(entry.Capabilities, "completion")
	}
	if vision {
		entry.Capabilities = append(entry.Capabilities, "multimodal")
	}
	if imageGeneration {
		entry.Capabilities = append(entry.Capabilities, "image_generation")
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
	var outputModalities []string
	if servesTextGeneration {
		outputModalities = append(outputModalities, "text")
	}
	if imageGeneration {
		outputModalities = append(outputModalities, "image")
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
	now := time.Now().Unix()
	for _, e := range entries {
		resp.Data = append(resp.Data, rt.modelEntryJSONFor(e, now))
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

// makeInferenceHandler builds the handler for one OpenAI inference
// endpoint, enforcing the endpoint capability BEFORE residency acquisition.
func (rt *Router) makeInferenceHandler(endpoint adapters.Endpoint) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// 1. Bounded body read (per-request AND global concurrent budget;
		//    oversized Content-Length or chunked bodies → 413).
		body, release, err := rt.limiter.Read(r)
		if err != nil {
			if errors.Is(err, ErrBodyTooLarge) {
				WriteOpenAIError(w, http.StatusRequestEntityTooLarge, errTypeInvalidRequest,
					"request_too_large", "", "request body exceeds the configured limit")
			} else {
				WriteOpenAIError(w, http.StatusBadRequest, errTypeInvalidRequest,
					"invalid_body", "", "could not read the request body")
			}
			return
		}
		defer release()

		// Telemetry (ARCHITECTURE.md §9 /metrics): one inference attempt
		// entered admission; classify it succeeded/failed by the response
		// status actually written.
		rt.metrics.requestsTotal.Add(1)
		rec := &statusRecorder{ResponseWriter: w}
		defer func() {
			if rec.status >= 200 && rec.status < 400 {
				rt.metrics.requestsSucceeded.Add(1)
			} else {
				rt.metrics.requestsFailed.Add(1)
			}
		}()

		// 2. Exact catalog lookup of the top-level "model" value: unknown
		//    IDs answer with an OpenAI-shaped 404 and ZERO network fetch
		//    and ZERO loader invocation. JSON bodies carry "model" as a
		//    top-level field; multipart/form-data bodies (OpenAI image
		//    edits) carry it as a form field.
		m, err := extractModelForRequest(r, body)
		if err != nil {
			WriteOpenAIError(rec, http.StatusBadRequest, errTypeInvalidRequest,
				"missing_model", "model", `request body must carry a top-level string "model" field`)
			return
		}
		entry, ok := rt.catalog.Get(m.id)
		if !ok {
			WriteOpenAIError(rec, http.StatusNotFound, errTypeInvalidRequest,
				"model_not_found", "model",
				unknownModelMessage(m.id))
			return
		}

		// 3. Unprovisioned configured entries: actionable 503.
		if !entry.Provisioned {
			detail := "the model is configured but not provisioned; provision the model and engine before serving"
			if entry.ProvisionError != "" {
				detail = entry.ProvisionError
			}
			WriteOpenAIError(rec, http.StatusServiceUnavailable, errTypeServer,
				"model_unavailable", "model", detail)
			return
		}

		// 4. Endpoint capability gate BEFORE acquiring residency.
		if !entry.Capabilities.SupportsEndpoint(endpoint) {
			WriteOpenAIError(rec, http.StatusBadRequest, errTypeInvalidRequest,
				"endpoint_unsupported", "model",
				"the engine for model "+entry.PublicID+" does not support "+string(endpoint))
			return
		}

		// 5. Admission: single-flight coalesced residency with a bounded
		//    queue. The lease is held for the ENTIRE response lifetime,
		//    including full SSE streams, and released on completion,
		//    error or client disconnect.
		lease, err := rt.sched.Acquire(r.Context(), entry)
		if err != nil {
			rt.writeAcquireError(rec, entry, err)
			return
		}
		defer lease.Release()

		// 6. Translate the public model ID only when the adapter requires
		//    a different engine-side identifier; the bounded body bytes
		//    are otherwise preserved verbatim for proxying. Translation
		//    splices JSON bodies zero-copy via io.MultiReader; a
		//    multipart/form-data body (image edits) is preserved verbatim.
		var outBody io.Reader = bytes.NewReader(body)
		outLen := int64(len(body))
		if entry.Adapter != nil && m.json {
			if translated := entry.Adapter.TranslateModelID(entry.PublicID, lease.workload); translated != m.id {
				outBody, outLen = rewriteModelReader(body, m, translated)
			}
		}

		// 7. Unbuffered reverse proxy with client-cancellation
		//    propagation. release is called as soon as the request body
		//    has been transmitted upstream (and guarded by defer release()).
		rt.proxyTo(rec, r, lease, outBody, outLen, release)
	})
}

// writeAcquireError maps scheduler acquisition errors to OpenAI-shaped
// responses: 400 validation, 429 queue full, 503 startup/unavailable/
// placement-impossible, 504 wait/load timeout.
func (rt *Router) writeAcquireError(w http.ResponseWriter, entry CatalogEntry, err error) {
	publicID := entry.PublicID
	var classified interface{ ErrorClass() adapters.ErrorClass }
	switch {
	case errors.Is(err, ErrQueueFull):
		WriteOpenAIError(w, http.StatusTooManyRequests, errTypeServer, "queue_full", "",
			"the router admission queue is full; retry shortly")
	case errors.Is(err, ErrLoadTimeout):
		WriteOpenAIError(w, http.StatusGatewayTimeout, errTypeServer, "load_timeout", "model",
			"timed out waiting for the engine for model "+publicID+" to become ready")
	case errors.Is(err, ErrRouterClosed):
		WriteOpenAIError(w, http.StatusServiceUnavailable, errTypeServer, "router_closing", "",
			"the router is shutting down")
	case errors.Is(err, ErrPlacementImpossible):
		// Demonstrable impossibility (ARCHITECTURE.md §8): the workload can
		// never fit the allowed devices — an actionable 503, never a wait
		// and never an eviction of healthy residents.
		WriteOpenAIError(w, http.StatusServiceUnavailable, errTypeServer,
			"insufficient_capacity", "model",
			"the engine for model "+publicID+" cannot fit the available device capacity; free memory or choose a smaller model")
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		// The client disconnected; there is nobody left to answer.
		return
	case errors.As(err, &classified) && classified.ErrorClass() == adapters.ErrClassIncompatibleWeights:
		// Only use catalog metadata. Stderr may include local paths or secrets.
		hint := adapters.ModelFileHint(entry.Workload.Engine.Name, entry.Capabilities.Formats)
		WriteOpenAIError(w, http.StatusServiceUnavailable, errTypeServer, "engine_start_failed", "model",
			"The engine could not load the weights for "+publicID+". Check that all model files are complete. "+hint)
	default:
		// Engine startup failure (spawn/readiness): actionable 503. The
		// loader error text may contain filesystem paths, so it stays in
		// the manager logs and never reaches the client.
		WriteOpenAIError(w, http.StatusServiceUnavailable, errTypeServer,
			"engine_start_failed", "model",
			"the engine for model "+publicID+" failed to start; consult the manager logs for details")
	}
}
