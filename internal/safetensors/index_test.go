package safetensors

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseShardIndexThreeShards(t *testing.T) {
	t.Parallel()
	// 3-shard index: several weights map onto the same shards; Shards must
	// be the sorted unique set.
	doc := `{
	  "metadata": {"total_size": 300},
	  "weight_map": {
	    "model.layers.0.self_attn.q_proj.weight": "model-00002-of-00003.safetensors",
	    "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00003.safetensors",
	    "model.layers.1.mlp.gate_proj.weight": "model-00003-of-00003.safetensors",
	    "lm_head.weight": "model-00002-of-00003.safetensors"
	  }
	}`
	idx, err := ParseShardIndex(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseShardIndex: %v", err)
	}
	if idx.TotalSize != 300 {
		t.Errorf("TotalSize = %d, want 300", idx.TotalSize)
	}
	want := []string{
		"model-00001-of-00003.safetensors",
		"model-00002-of-00003.safetensors",
		"model-00003-of-00003.safetensors",
	}
	if len(idx.Shards) != 3 || idx.Shards[0] != want[0] || idx.Shards[1] != want[1] || idx.Shards[2] != want[2] {
		t.Errorf("Shards = %v, want %v", idx.Shards, want)
	}
	if len(idx.WeightMap) != 4 {
		t.Errorf("WeightMap has %d entries, want 4", len(idx.WeightMap))
	}
	if idx.WeightMap["lm_head.weight"] != "model-00002-of-00003.safetensors" {
		t.Errorf("WeightMap[lm_head.weight] = %q", idx.WeightMap["lm_head.weight"])
	}
}

func TestParseShardIndexNestedShardPath(t *testing.T) {
	t.Parallel()
	// A nested (but safe) relative shard path is preserved.
	doc := `{"weight_map": {"w": "weights/part-00001.safetensors"}}`
	idx, err := ParseShardIndex(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseShardIndex: %v", err)
	}
	if len(idx.Shards) != 1 || idx.Shards[0] != "weights/part-00001.safetensors" {
		t.Errorf("Shards = %v", idx.Shards)
	}
}

func TestParseShardIndexTraversalRejected(t *testing.T) {
	t.Parallel()
	for name, shard := range map[string]string{
		"parent traversal": "../model.safetensors",
		"nested traversal": "a/../../model.safetensors",
		"leading slash":    "/model.safetensors",
		"backslash":        `models\\shard.safetensors`,
		"empty segment":    "models//shard.safetensors",
		"dot segment":      "./model.safetensors",
		"trailing slash":   "models/",
		"space in name":    "my shard.safetensors",
		"non-canonical":    "models/../model.safetensors",
		"absolute windows": `C:\\models\\shard.safetensors`,
	} {
		doc := `{"weight_map": {"w": "` + shard + `"}}`
		if _, err := ParseShardIndex(strings.NewReader(doc)); !errors.Is(err, ErrInvalidIndex) {
			t.Errorf("ParseShardIndex(%s = %q) = %v, want ErrInvalidIndex", name, shard, err)
		}
	}
}

func TestParseShardIndexNULRejected(t *testing.T) {
	t.Parallel()
	doc := "{\"weight_map\": {\"w\": \"model\\u0000.safetensors\"}}"
	if _, err := ParseShardIndex(strings.NewReader(doc)); !errors.Is(err, ErrInvalidIndex) {
		t.Fatalf("ParseShardIndex(NUL) = %v, want ErrInvalidIndex", err)
	}
}

func TestParseShardIndexEmptyRejected(t *testing.T) {
	t.Parallel()
	for name, doc := range map[string]string{
		"empty weight_map":  `{"weight_map": {}}`,
		"absent weight_map": `{"metadata": {"total_size": 1}}`,
		"empty weight name": `{"weight_map": {"": "model.safetensors"}}`,
		"not json":          `nope`,
		"array":             `[]`,
	} {
		if _, err := ParseShardIndex(strings.NewReader(doc)); !errors.Is(err, ErrInvalidIndex) {
			t.Errorf("ParseShardIndex(%s) = %v, want ErrInvalidIndex", name, err)
		}
	}
}

func TestParseShardIndexOversizedRejected(t *testing.T) {
	t.Parallel()
	huge := `{"weight_map": {"` + strings.Repeat("w", MaxIndexBytes) + `": "model.safetensors"}}`
	if _, err := ParseShardIndex(strings.NewReader(huge)); !errors.Is(err, ErrInvalidIndex) {
		t.Fatalf("ParseShardIndex(oversized) = %v, want ErrInvalidIndex", err)
	}
}

func TestParseShardIndexFile(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors.index.json")
	doc := `{"weight_map": {"w": "model-00001-of-00002.safetensors"}}`
	if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	idx, err := ParseShardIndexFile(path)
	if err != nil {
		t.Fatalf("ParseShardIndexFile: %v", err)
	}
	if len(idx.Shards) != 1 {
		t.Errorf("Shards = %v", idx.Shards)
	}
	if _, err := ParseShardIndexFile(filepath.Join(dir, "missing.json")); err == nil {
		t.Error("ParseShardIndexFile(missing) succeeded, want error")
	}
}
