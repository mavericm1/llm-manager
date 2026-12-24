package llama

import (
	"slices"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

func TestRankProfileExcludesProjectors(t *testing.T) {
	w := testWorkload()
	w.Options.ExtraArgs = []string{"--rerank"}
	w.Members = append(w.Members, adapters.ResolvedMember{Role: adapters.RoleMMProj, AbsPath: "/models/projector.gguf"})
	if SupportsRanking(w) {
		t.Fatal("unexpected ranking support with an auto-loaded multimodal projector")
	}
}

func TestRankingProfiles(t *testing.T) {
	for _, tc := range []struct {
		name                       string
		args                       []string
		embedding, mode, supported bool
	}{
		{"generation", nil, false, false, false},
		{"embedding", nil, true, false, false},
		{"mean", []string{"--pooling", "mean"}, true, false, false},
		{"rerank", []string{"--rerank"}, false, true, true},
		{"reranking", []string{"--reranking"}, false, true, true},
		{"explicit pooling", []string{"--pooling", "rank"}, true, true, true},
		{"explicit flags", []string{"--embedding", "--pooling", "rank"}, false, true, true},
		{"rank without embeddings", []string{"--pooling", "rank"}, false, true, false},
		{"conflict", []string{"--rerank", "--pooling", "last"}, false, true, false},
		{"double pooling", []string{"--pooling", "mean", "--pooling", "rank"}, true, true, false},
		{"missing pooling", []string{"--reranking", "--pooling"}, false, true, false},
		{"invalid switch", []string{"--rerank=false"}, false, true, false},
		{"invalid syntax", []string{"--pooling=rank"}, true, true, false},
		{"url override", []string{"--rerank", "--api-prefix", "/other"}, false, true, false},
		{"model override", []string{"--rerank", "-m", "/other.gguf"}, false, true, false},
		{"consumed flag", []string{"--alias", "--rerank"}, false, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := testWorkload()
			w.Options.ExtraArgs = tc.args
			w.Options.Embeddings = tc.embedding
			if got := RankingMode(w); got != tc.mode {
				t.Errorf("RankingMode = %v, want %v", got, tc.mode)
			}
			if got := SupportsRanking(w); got != tc.supported {
				t.Errorf("SupportsRanking = %v, want %v", got, tc.supported)
			}
			if !tc.supported {
				return
			}
			cmd, err := NewAdapter(nil).BuildCmd(w, "127.0.0.1", 1234)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(cmd.Args[len(cmd.Args)-len(tc.args):], tc.args) || slices.Contains(cmd.Args, "--embeddings") != tc.embedding {
				t.Fatalf("unexpected argv %q", cmd.Args)
			}
			other := testWorkload()
			for _, emb := range []bool{true, false} {
				other.Options.Embeddings = emb
				if w.ResidencyKey() == other.ResidencyKey() {
					t.Fatal("ranking can reuse an embedding or generation resident")
				}
			}
		})
	}
}
