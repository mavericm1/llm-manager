package gguf

import (
	"bytes"
	"testing"
)

func TestRankPoolingEvidence(t *testing.T) {
	for _, tc := range []struct {
		name, key       string
		kind            uint32
		value           uint64
		duplicate, want bool
	}{
		{"rank", "qwen3.pooling_type", TypeUInt32, 4, false, true},
		{"mean", "qwen3.pooling_type", TypeUInt32, 1, false, false},
		{"different architecture", "bert.pooling_type", TypeUInt32, 4, false, false},
		{"wrong type", "qwen3.pooling_type", TypeInt32, 4, false, false},
		{"unrelated metadata", "qwen3.foo", TypeUInt32, 4, false, false},
		{"duplicate", "qwen3.pooling_type", TypeUInt32, 4, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			count := uint64(2)
			if tc.duplicate {
				count++
			}
			b := newBuilder(Version3, 32, count)
			b.kvUint(tc.key, tc.kind, tc.value)
			b.kvString("general.architecture", "qwen3")
			if tc.duplicate {
				b.kvUint(tc.key, tc.kind, 1)
			}
			info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
			if err != nil {
				t.Fatal(err)
			}
			if info.IsRanker != tc.want {
				t.Fatalf("IsRanker = %v, want %v", info.IsRanker, tc.want)
			}
		})
	}
}
