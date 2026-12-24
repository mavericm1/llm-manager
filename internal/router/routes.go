package router

import (
	"net/http"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/native"
)

// A single allowlist drives registration, admission, discovery and metric
// labels. Exactly one of endpoint (v1 contract) and api is set.
type inferenceRoute struct {
	path     string
	endpoint adapters.Endpoint
	api      native.Set
	slug     string
}

var inferenceRoutes = [...]inferenceRoute{
	{path: "/v1/chat/completions", endpoint: adapters.EndpointChatCompletions},
	{path: "/v1/completions", endpoint: adapters.EndpointCompletions},
	{path: "/v1/embeddings", endpoint: adapters.EndpointEmbeddings},
	{path: "/v1/images/generations", endpoint: adapters.EndpointImagesGenerations},
	{path: "/v1/images/edits", endpoint: adapters.EndpointImagesEdits},
	{path: "/v1/responses", api: native.Responses, slug: "responses"},
	{path: "/v1/messages", api: native.Messages, slug: "anthropic_messages"},
	{path: "/v1/messages/count_tokens", api: native.CountTokens, slug: "anthropic_count_tokens"},
}

func (route inferenceRoute) anthropic() bool {
	return route.api == native.Messages || route.api == native.CountTokens
}

func (route inferenceRoute) supported(e CatalogEntry) bool {
	if route.api != 0 {
		return native.ForWorkload(e.Adapter, e.Workload)&route.api != 0
	}
	return e.Capabilities.SupportsEndpoint(route.endpoint)
}

// InferenceEndpoints lists resolved paths independently of operator tags.
func (e CatalogEntry) InferenceEndpoints() []string {
	paths := []string{}
	if e.Provisioned {
		for _, route := range inferenceRoutes {
			// Embedding routes in the v1 record describe build support.
			// Only advertise them for a configured embedding workload.
			if route.endpoint == adapters.EndpointEmbeddings && !e.Workload.Options.Embeddings {
				continue
			}
			if e.Workload.Options.Embeddings && (route.endpoint == adapters.EndpointChatCompletions || route.endpoint == adapters.EndpointCompletions) {
				continue
			}
			if route.supported(e) {
				paths = append(paths, route.path)
			}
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
