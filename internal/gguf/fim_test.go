package gguf

import (
	"bytes"
	"testing"
)

func TestFIMTokens(t *testing.T) {
	for _, tc := range []struct {
		name     string
		ids      []uint64
		elemType uint32
		want     bool
	}{
		{"explicit", []uint64{0, 2, 1}, TypeString, true},
		{"missing", []uint64{0, 1}, TypeString, false},
		{"duplicate", []uint64{1, 1, 2}, TypeString, false},
		{"out of range", []uint64{0, 1, 3}, TypeString, false},
		{"no vocabulary", []uint64{0, 1, 2}, TypeUInt32, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newBuilder(Version3, 1, uint64(len(tc.ids)+1))
			for i, id := range tc.ids {
				key := []string{"pre", "suf", "mid"}[i]
				b.kvUint("tokenizer.ggml.fim_"+key+"_token_id", TypeUInt32, id)
			}
			encode := encodeStringElem
			if tc.elemType == TypeUInt32 {
				encode = encodeUint32Elem
			}
			b.kvArray("tokenizer.ggml.tokens", tc.elemType, 3, encode)
			info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
			if err != nil || info.HasFIM != tc.want {
				t.Fatalf("HasFIM = %v, want %v, err = %v", info.HasFIM, tc.want, err)
			}
		})
	}
}

func TestFIMInVocabulary(t *testing.T) {
	for _, tc := range []struct {
		last string
		want bool
	}{
		{"<|fim_middle|>", true},
		{"<|fim_prefix|>", false},
		{"<|fim_middle|> ", false},
	} {
		b := newBuilder(Version3, 1, 1)
		b.kvArray("tokenizer.ggml.tokens", TypeString, 3, func(b *ggufBuilder, i uint64) {
			token := []string{"<|fim_prefix|>", "<|fim_suffix|>", tc.last}[i]
			putU64(b, uint64(len(token)))
			b.writeString(token)
		})
		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil || info.HasFIM != tc.want {
			t.Errorf("final token %q: HasFIM = %v, want %v, err = %v", tc.last, info.HasFIM, tc.want, err)
		}
	}
}

func TestDecisionMarker(t *testing.T) {
	b := newBuilder(Version3, 1, 2)
	b.kvString("qwen3.decision.type", "openjev")
	b.kvString("general.architecture", "qwen3")
	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil || !info.IsDecision {
		t.Fatalf("decision metadata: %v %v", info, err)
	}
}

func TestFIMRejectsAmbiguousMetadata(t *testing.T) {
	for _, duplicate := range []string{"id", "vocabulary"} {
		b := newBuilder(Version3, 1, 5)
		for i, name := range []string{"pre", "suf", "mid"} {
			b.kvUint("tokenizer.ggml.fim_"+name+"_token_id", TypeUInt32, uint64(i))
		}
		b.kvArray("tokenizer.ggml.tokens", TypeString, 4, encodeStringElem)
		if duplicate == "id" {
			b.kvUint("tokenizer.ggml.fim_pre_token_id", TypeUInt32, 3)
		} else {
			b.kvArray("tokenizer.ggml.tokens", TypeString, 3, encodeStringElem)
		}
		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil || info.HasFIM {
			t.Errorf("duplicate %s: HasFIM = %v, err = %v", duplicate, info.HasFIM, err)
		}
	}
}
