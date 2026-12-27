package router

import (
	"net/http"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// NativeAPIs is the set of additional protocols verified for a build.
// Each bit is independent, including token counting.
type NativeAPIs uint16

const (
	Responses NativeAPIs = 1 << iota
	Messages
	CountTokens
	Rerank
	Transcription
	Speech
	Realtime
	LlamaCompletion
	LlamaInfill
	Txt2Img
	Img2Img
	// Generation APIs shared by all the original reviewed builds.
	AllNativeAPIs = Responses | Messages | CountTokens
)

// A single allowlist drives registration, admission, discovery and metric
// labels. Exactly one of endpoint (v1 contract) and api is set.
type inferenceRoute struct {
	path     string
	get      bool
	endpoint adapters.Endpoint
	api      NativeAPIs
	slug     string
}

var inferenceRoutes = [...]inferenceRoute{
	{path: "/v1/chat/completions", endpoint: adapters.EndpointChatCompletions},
	{path: "/v1/completions", endpoint: adapters.EndpointCompletions},
	{path: "/v1/embeddings", endpoint: adapters.EndpointEmbeddings},
	{path: "/v1/images/generations", endpoint: adapters.EndpointImagesGenerations},
	{path: "/v1/images/edits", endpoint: adapters.EndpointImagesEdits},
	{path: "/v1/responses", api: Responses, slug: "responses"},
	{path: "/v1/messages", api: Messages, slug: "anthropic_messages"},
	{path: "/v1/messages/count_tokens", api: CountTokens, slug: "anthropic_count_tokens"},
	{path: "/v1/rerank", api: Rerank, slug: "rerank"},
	{path: "/rerank", api: Rerank},
	{path: "/reranking", api: Rerank},
	{path: "/v1/reranking", api: Rerank},
	{path: "/v1/audio/transcriptions", api: Transcription, slug: "transcription"},
	{path: "/v1/audio/speech", api: Speech, slug: "speech"},
	{path: "/v1/realtime", api: Realtime, slug: "realtime", get: true},
	{path: "/completion", api: LlamaCompletion, slug: "llama_completion"},
	{path: "/infill", api: LlamaInfill, slug: "llama_infill"},
	{path: "/sdapi/v1/txt2img", api: Txt2Img, slug: "txt2img"},
	{path: "/sdapi/v1/img2img", api: Img2Img, slug: "img2img"},
}

func (route inferenceRoute) method() string {
	if route.get {
		return http.MethodGet
	}
	return http.MethodPost
}

func (route inferenceRoute) anthropic() bool {
	return route.api == Messages || route.api == CountTokens
}

func (route inferenceRoute) aliasSensitive() bool {
	return route.api == LlamaCompletion || route.api == LlamaInfill || route.api == Realtime
}

func (route inferenceRoute) supported(e CatalogEntry) bool {
	if !e.Provisioned {
		return false
	}
	if e.RankingMode {
		return route.api == Rerank && e.NativeAPIs&Rerank != 0
	}
	if route.api == Rerank {
		return false
	}

	embeddings := e.EmbeddingMode || e.Workload.Options.Embeddings
	if route.api != 0 {
		return !embeddings && e.NativeAPIs&route.api != 0
	}
	if !e.Capabilities.SupportsEndpoint(route.endpoint) {
		return false
	}
	switch route.endpoint {
	case adapters.EndpointEmbeddings:
		return embeddings
	case adapters.EndpointChatCompletions, adapters.EndpointCompletions:
		return !embeddings
	default:
		return true
	}
}

// InferenceEndpoints lists resolved POST paths independently of operator tags.
func (e CatalogEntry) InferenceEndpoints() []string {
	return e.paths(false)
}

// Operations lists model-specific non-POST operations separately.
func (e CatalogEntry) Operations() []string { return e.paths(true) }

func (e CatalogEntry) paths(operations bool) []string {
	paths := []string{}
	for _, route := range inferenceRoutes {
		if route.get == operations && route.supported(e) {
			path := route.path
			if operations {
				path = route.method() + " " + path
			}
			paths = append(paths, path)
		}
	}
	return paths
}

func (rt *Router) registerInference(i int, route inferenceRoute) {
	m := &rt.metrics.routes[i]
	handler := func(w http.ResponseWriter, r *http.Request, forwarded bool) {
		start := time.Now()
		m.total.Add(1)
		m.active.Add(1)
		rec := &statusRecorder{ResponseWriter: w, ctx: r.Context(), metrics: m, started: start}
		completed := false
		defer func() {
			m.active.Add(-1)
			end := time.Now()
			m.duration.Add(uint64(end.Sub(start)))
			if !rec.streamStarted.IsZero() {
				m.stream.observe(end.Sub(rec.streamStarted))
			}
			canceled := rec.clientCanceled(completed)
			if canceled {
				m.canceled.Add(1)
			}
			streamFailed := rec.lostEngine || (rec.sse != nil && rec.sse.failed)
			failed := !completed || canceled || streamFailed || (route.get && rt.shutdown.Err() != nil) || (rec.status < 200 && rec.status != http.StatusSwitchingProtocols) || rec.status >= 400
			if failed {
				m.failed.Add(1)
			}
			if rec.admitted {
				if failed {
					rt.metrics.requestsFailed.Add(1)
				} else {
					rt.metrics.requestsSucceeded.Add(1)
				}
			}
		}()
		if forwarded || rt.authorized(route, rec, r) {
			if route.get {
				rt.handleRealtime(route, rec, r, forwarded)
			} else {
				rt.handleInference(route, rec, r, forwarded)
			}
		}
		completed = true
	}
	rt.mux.HandleFunc(route.method()+" "+route.path, func(w http.ResponseWriter, r *http.Request) {
		handler(w, r, false)
	})
	if c := rt.cluster; c != nil && !c.cfg.Master {
		rt.mux.HandleFunc(route.method()+" "+clusterPath+route.path, clusterAuth(c.session, func(w http.ResponseWriter, r *http.Request) { handler(w, r, true) }))
	}
}
