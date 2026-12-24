// Package native describes optional HTTP protocols beyond the frozen v1
// runtime endpoint set. These are build properties, never catalog hints.
package native

import (
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

type Set uint8

const (
	Responses Set = 1 << iota
	Messages
	CountTokens
	All = Responses | Messages | CountTokens
)

// ForWorkload fails closed for adapters without reviewed native routes.
// See docs/engine-native-matrix.md for upstream sources and qualification levels.
func ForWorkload(a adapters.Adapter, w adapters.Workload) Set {
	provider, ok := a.(interface{ NativeAPIs(adapters.EngineRef) Set })
	e := w.Engine
	if !ok || e.Adapter != a.Name() || e.AdapterVersion != a.Version() ||
		e.Origin == adapters.OriginExternal || w.Options.Embeddings {
		return 0
	}
	for _, arg := range w.Options.ExtraArgs {
		flag, _, _ := strings.Cut(arg, "=")
		switch flag {
		case "--embedding", "--embeddings", "--reranking", "--rerank", "--api-prefix", "--no-endpoint-completion":
			return 0
		}
	}
	return provider.NativeAPIs(e)
}
