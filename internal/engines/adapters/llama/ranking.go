package llama

import (
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

// RankingMode also recognizes incomplete or conflicting profiles. They must
// never fall through to ordinary embedding or generation routes.
func RankingMode(w adapters.Workload) bool {
	args := w.Options.ExtraArgs
	for i, arg := range args {
		flag, value, inline := strings.Cut(arg, "=")
		switch flag {
		case "--rerank", "--reranking":
			return true
		case "--pooling":
			if !inline && i+1 < len(args) {
				value = args[i+1]
			}
			if value == "rank" {
				return true
			}
		}
	}
	return false
}

// SupportsRanking checks only the launch profile. The catalog separately
// verifies the build and the rank pooling declaration in the GGUF header.
// Limit extra arguments to known forms so a switch cannot be consumed as
// another option's value, or the model, pooling or URL prefix overridden.
func SupportsRanking(w adapters.Workload) bool {
	if _, projector := w.MMProjPath(); projector || w.Options.Vision {
		return false
	}
	embedding, rank := w.Options.Embeddings, false
	args := w.Options.ExtraArgs
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--rerank", "--reranking":
			embedding, rank = true, true
		case "--embedding", "--embeddings":
			embedding = true
		case "--pooling":
			i++
			if i >= len(args) || args[i] != "rank" {
				return false
			}
			rank = true
		default:
			return false
		}
	}
	return embedding && rank
}
