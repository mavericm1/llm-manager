package app

import (
	"slices"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/ikllama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// These are reviewed HTTP routes for resolved builds, not user-supplied
// catalog tags or changes to the frozen v1 adapter endpoint domain.
// Check each new pin against the sources in docs/engine-native-matrix.md.
var reviewedBuilds = map[string]struct {
	adapter  string
	versions []string
	apis     router.NativeAPIs
}{
	"llama.cpp": {llama.AdapterName, []string{
		"b13449-r1", "b13494-r1", "b13665-r1", "b13673-r1", "b13675-r1",
		"b13676-r1", "b13677-r1", "b13678-r1", "b13679-r1", "b13680-r1",
		"b13681-r1", "b13682-r1", "b13683-r1",
	}, router.AllNativeAPIs},
	"prism-llama.cpp": {llama.AdapterName, []string{
		"prism-b10831-9d9efea-r1", "prism-b12128-d7b2896-r1", "prism-b12178-03ec600-r1",
		"prism-b12220-41c86f7-r1", "prism-b12232-f702476-r1", "prism-b12303-ba8becb-r1",
		"prism-b12335-2a9effa-r1", "prism-b12368-cefef7c-r1", "prism-b12387-38ae4ab-r1",
		"prism-b12389-d9963a7-r1",
	}, router.AllNativeAPIs},
	"llamAmpere":           {llama.AdapterName, []string{"v0.9.2.4-r1", "v0.9.3-r1", "v0.9.3.2-r1"}, router.AllNativeAPIs},
	"llama-cpp-turboquant": {llama.AdapterName, []string{"tqp-v0.3.0-r1", "tqp-v0.4.0-r1"}, router.AllNativeAPIs},
	"ik_llama.cpp":         {ikllama.AdapterName, []string{"main-d3d432da-r1"}, router.AllNativeAPIs},
	"mistral.rs":           {mistralrs.AdapterName, []string{"v0.9.4-r1", "v0.9.5-r1"}, router.AllNativeAPIs},
	"seppia":               {seppia.AdapterName, []string{"v0.8.2-r1", "v0.8.3-r1", "v0.8.5-r1"}, router.AllNativeAPIs},
	"vllm":                 {vllm.AdapterName, []string{"v0.34.0-r1", "v0.35.0-r1", "v0.35.0-r2"}, router.AllNativeAPIs},
}

// Existing profiles can enable embeddings directly through llama-server flags.
// Preserve the original argv and residency key when deriving the route set.
func embeddingMode(w adapters.Workload) bool {
	if w.Options.Embeddings {
		return true
	}
	switch w.Engine.Adapter {
	case llama.AdapterName, ikllama.AdapterName:
		return slices.Contains(w.Options.ExtraArgs, "--embedding") || slices.Contains(w.Options.ExtraArgs, "--embeddings")
	}
	return false
}

// Newer official llama.cpp builds inherit the last reviewed route set.
// Keep historical gaps and unrecognized recipe revisions explicit.
func newerLlamaBuild(e adapters.EngineRef) bool {
	if e.Name != "llama.cpp" || (e.Origin != adapters.OriginRegistry && e.Origin != adapters.OriginPrebuiltUpstream) {
		return false
	}
	number, ok := strings.CutPrefix(e.Version, "b")
	if !ok {
		return false
	}
	number, ok = strings.CutSuffix(number, "-r1")
	if !ok || strings.HasPrefix(number, "0") {
		return false
	}
	build, err := strconv.ParseUint(number, 10, 32)
	return err == nil && build > 13683
}

func compatibleAPIs(a adapters.Adapter, e adapters.EngineRef) router.NativeAPIs {
	build, ok := reviewedBuilds[e.Name]
	if !ok || e.Adapter != build.adapter || e.AdapterVersion != 1 || (!slices.Contains(build.versions, e.Version) && !newerLlamaBuild(e)) {
		return 0
	}
	if a == nil || a.Name() != e.Adapter || a.Version() != e.AdapterVersion || e.Origin == adapters.OriginExternal {
		return 0
	}
	return build.apis
}

// Resolve once alongside the adapter capabilities, before catalog publication.
func nativeAPIs(a adapters.Adapter, w adapters.Workload) router.NativeAPIs {
	if extAdapter, ok := a.(*external.Adapter); ok {
		if embeddingMode(w) || extAdapter.EmbeddingsOnly() {
			return 0
		}
		var apis router.NativeAPIs
		resp, msg, count := extAdapter.DeclaredNativeAPIs()
		if resp {
			apis |= router.Responses
		}
		if msg {
			apis |= router.Messages
		}
		if count {
			apis |= router.CountTokens
		}
		return apis
	}
	e := w.Engine
	if embeddingMode(w) {
		return 0
	}
	switch e.Adapter {
	case vllm.AdapterName:
		if e.Linkage != store.LinkageManagedPython {
			return 0
		}
	case llama.AdapterName, ikllama.AdapterName:
		for _, arg := range w.Options.ExtraArgs {
			flag, _, _ := strings.Cut(arg, "=")
			switch flag {
			case "--reranking", "--rerank", "--api-prefix", "--no-endpoint-completion":
				return 0
			}
		}
	}
	return compatibleAPIs(a, e)
}

// Video is a chat input, independent of native route support. In particular,
// the v0.9.4 review covers video_url only. Other llama-server forks and
// engines with image support need their own evidence.
func supportsVideoInput(entry *router.CatalogEntry) bool {
	w := entry.Workload
	e := w.Engine
	if entry.EmbeddingMode || !entry.Capabilities.SupportsVision || e.Adapter != llama.AdapterName || e.AdapterVersion != llama.AdapterVersion ||
		entry.Adapter == nil || entry.Adapter.Name() != e.Adapter || entry.Adapter.Version() != e.AdapterVersion {
		return false
	}
	switch e.Origin {
	case adapters.OriginRegistry, adapters.OriginPrebuiltUpstream, adapters.OriginLocalBuild:
	default:
		return false
	}
	switch e.Name {
	case "llama.cpp":
		if !slices.Contains(reviewedBuilds[e.Name].versions, e.Version) && !newerLlamaBuild(e) {
			return false
		}
	case "llamAmpere":
		switch e.Version {
		case "v0.9.2.4-r1", "v0.9.3-r1", "v0.9.3.2-r1", "v0.9.4-r1":
		default:
			return false
		}
	default:
		return false
	}
	// Extra arguments may repeat the resolved projector or override it.
	projector, _ := w.MMProjPath()
	for i, arg := range w.Options.ExtraArgs {
		flag, value, inline := strings.Cut(arg, "=")
		switch flag {
		case "--no-mmproj", "--no-mmproj-auto", "-mmu", "--mmproj-url", "--api-prefix", "--no-endpoint-completion":
			return false
		case "-mm", "--mmproj":
			if !inline && i+1 < len(w.Options.ExtraArgs) {
				value = w.Options.ExtraArgs[i+1]
			}
			if value != projector {
				return false
			}
		}
	}
	return true
}

type readGGUF func(string) (gguf.Info, error)

func classifyGGUFProjector(w adapters.Workload, read readGGUF) (gguf.Info, bool) {
	if w.ModelSet.Format != "gguf" {
		return gguf.Info{}, false
	}
	projector, ok := w.MMProjPath()
	if !ok {
		return gguf.Info{}, false
	}
	meta, err := read(projector)
	if err != nil || meta.Architecture != "clip" {
		return gguf.Info{}, false
	}
	return meta, !meta.VisionInput && (meta.AudioInput || meta.AudioOutput)
}

// resolveAdditionalAPIs runs once per catalog load. Do not trust tags,
// filenames, or an mmproj member alone as evidence of a model capability.
func resolveAdditionalAPIs(entry *router.CatalogEntry, read readGGUF) {
	w := entry.Workload
	e := w.Engine
	mm, audioOnly := classifyGGUFProjector(w, read)
	if audioOnly {
		entry.AudioOnlyProjector = true
	}
	if external.IsExternalAdapter(e.Adapter) {
		return
	}
	if e.Adapter != llama.AdapterName && e.Adapter != ikllama.AdapterName {
		entry.NativeAPIs |= sdNativeAPIs(w)
		return
	}
	entry.RankingMode = llama.RankingMode(w)
	if entry.RankingMode {
		entry.NativeAPIs = 0
	}
	if w.ModelSet.Format != "gguf" {
		return
	}
	path, err := w.PrimaryWeightsPath()
	if err != nil {
		return
	}
	info, err := read(path)
	if err != nil || info.Architecture == "" || info.Architecture != w.ModelSet.Metadata.Architecture {
		return
	}
	if info.IsRanker || entry.RankingMode {
		entry.RankingMode = true
		entry.NativeAPIs = 0
		if compatibleAPIs(entry.Adapter, e) != 0 && e.Adapter == llama.AdapterName && info.IsRanker && info.Architecture == "qwen3" && llama.SupportsRanking(w) {
			entry.NativeAPIs = router.Rerank
		}
		return
	}
	entry.VideoInput = mm.VisionInput && !info.IsDecision && supportsVideoInput(entry)
	if info.IsDecision || entry.NativeAPIs == 0 || len(w.Options.ExtraArgs) != 0 || w.PublicModelID == "unknown" {
		return
	}
	entry.NativeAPIs |= router.LlamaCompletion
	if e.Adapter == ikllama.AdapterName {
		return
	}
	if info.HasFIM {
		entry.NativeAPIs |= router.LlamaInfill
	}
	if e.Name != "llama.cpp" || info.Architecture != "lfm3" {
		return
	}
	if mm.ProjectorType != "" {
		return
	}
	if mm.AudioInput && mm.AudioType == "lfm3a" {
		entry.NativeAPIs |= router.Transcription | router.Realtime
	}
	if mm.AudioOutput && mm.AudioGenType == "lfm3a_gen" {
		entry.NativeAPIs |= router.Speech
	}
}
