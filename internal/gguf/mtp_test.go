package gguf

import (
	"bytes"
	"testing"
)

func TestMissingMTPRequiresCompleteTensorDirectory(t *testing.T) {
	build := func(arch string, predictionLayers uint64, split bool, names ...string) []byte {
		fields := uint64(3)
		if split {
			fields++
		}
		b := newBuilder(Version3, uint64(len(names)), fields)
		b.kvUint(arch+".nextn_predict_layers", TypeUInt32, predictionLayers)
		b.kvUint(arch+".block_count", TypeUInt32, 41)
		b.kvString("general.architecture", arch)
		if split {
			b.kvUint("split.count", TypeUInt16, 2)
		}
		for _, name := range names {
			putU64(b, uint64(len(name)))
			b.writeString(name)
			putU32(b, 2)
			putU64(b, 8)
			putU64(b, 8)
			putU32(b, 0)
			putU64(b, 0)
		}
		return b.bytes()
	}
	const base = "blk.39.attn_norm.weight"
	missing := build("qwen4exp", 1, false, base, "output_norm.weight")
	for _, tc := range []struct {
		name  string
		data  []byte
		limit int64
		want  bool
	}{
		{"missing", missing, 0, true},
		{"last tensor is MTP", build("qwen4exp", 1, false, base, "blk.40.nextn.enorm.weight"), 0, false},
		{"different MTP placement", build("qwen4exp", 1, false, base, "blk.39.nextn.future.weight"), 0, false},
		{"unfamiliar final block", build("qwen4exp", 1, false, base, "blk.40.future.weight"), 0, false},
		{"unfamiliar layout", build("qwen4exp", 1, false, "other.weight"), 0, false},
		{"different architecture", build("qwen35", 1, false, base), 0, false},
		{"no prediction layer", build("qwen4exp", 0, false, base), 0, false},
		{"multiple prediction layers", build("qwen4exp", 2, false, base), 0, false},
		{"split", build("qwen4exp", 1, true, base), 0, false},
		{"truncated", missing[:len(missing)-1], 0, false},
		{"header budget", missing, int64(len(missing)) - 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			info, err := Parse(bytes.NewReader(tc.data), Limits{MaxHeaderBytes: tc.limit})
			if err != nil || info.MissingMTPBlock != tc.want {
				t.Fatalf("missing prediction block = %v, want %v, err = %v", info.MissingMTPBlock, tc.want, err)
			}
		})
	}
}
