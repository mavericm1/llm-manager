package router

import (
	"net/http"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// NativeAPIs is the set of additional protocols verified for a build.
// Each bit is independent, including token counting.
type NativeAPIs uint8

const (
	Responses NativeAPIs = 1 << iota
	Messages
	CountTokens
	AllNativeAPIs = Responses | Messages | CountTokens
)

// A single allowlist drives registration, admission, discovery and metric
// labels. Exactly one of endpoint (v1 contract) and api is set.
type inferenceRoute struct {
	path     string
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
}

func (route inferenceRoute) anthropic() bool {
	return route.api == Messages || route.api == CountTokens
}

func (route inferenceRoute) supported(e CatalogEntry) bool {
	if !e.Provisioned {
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

// InferenceEndpoints lists resolved paths independently of operator tags.
func (e CatalogEntry) InferenceEndpoints() []string {
	paths := []string{}
	for _, route := range inferenceRoutes {
		if route.supported(e) {
			paths = append(paths, route.path)
		}
	}
	return paths
}

func (rt *Router) registerInference(i int, route inferenceRoute) {
	m := &rt.metrics.routes[i]
	rt.mux.HandleFunc("POST "+route.path, func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		m.total.Add(1)
		m.active.Add(1)
		rec := &statusRecorder{ResponseWriter: w, metrics: m}
		completed := false
		defer func() {
			m.active.Add(-1)
			m.duration.Add(uint64(time.Since(start)))
			canceled := r.Context().Err() != nil
			if canceled {
				m.canceled.Add(1)
			}
			failed := !completed || canceled || rec.status < 200 || rec.status >= 400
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
		if rt.authorized(route, rec, r) {
			rt.handleInference(route, rec, r)
		}
		completed = true
	})
}
