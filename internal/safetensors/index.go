package safetensors

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path"
	"sort"
	"strings"
)

// ShardIndex is the parsed, bounded view of a
// model.safetensors.index.json snapshot shard index.
type ShardIndex struct {
	// TotalSize is the optional "metadata.total_size" declared by the index
	// (0 when absent).
	TotalSize int64
	// WeightMap maps each tensor (weight) name to its shard relative path,
	// exactly as declared by "weight_map" (verified non-empty).
	WeightMap map[string]string
	// Shards lists the sorted unique shard relative filenames referenced by
	// WeightMap. Every shard filename passed the strict path validation in
	// validateShardPath.
	Shards []string
}

// rawShardIndex is the wire shape of model.safetensors.index.json. Unknown
// fields are ignored; the consumed fields are validated strictly.
type rawShardIndex struct {
	Metadata struct {
		TotalSize int64 `json:"total_size"`
	} `json:"metadata"`
	WeightMap map[string]string `json:"weight_map"`
}

// ParseShardIndex parses a model.safetensors.index.json from r with a bounded
// read (MaxIndexBytes). It requires a non-empty weight_map and STRICTLY
// rejects any shard filename containing "..", a leading "/", backslashes,
// NUL bytes, control characters, whitespace or any path segment that is
// empty, "." or ".." (nothing may escape the repository root). Malformed or
// oversized input fails with ErrInvalidIndex.
func ParseShardIndex(r io.Reader) (ShardIndex, error) {
	body, err := readBounded(r, MaxIndexBytes, "model.safetensors.index.json", ErrInvalidIndex)
	if err != nil {
		return ShardIndex{}, err
	}
	var raw rawShardIndex
	if err := json.Unmarshal(body, &raw); err != nil {
		return ShardIndex{}, fmt.Errorf("%w: %w", ErrInvalidIndex, err)
	}
	if raw.Metadata.TotalSize < 0 {
		return ShardIndex{}, fmt.Errorf("%w: metadata.total_size is negative (%d)", ErrInvalidIndex, raw.Metadata.TotalSize)
	}
	if len(raw.WeightMap) == 0 {
		return ShardIndex{}, fmt.Errorf("%w: weight_map is empty or absent", ErrInvalidIndex)
	}
	idx := ShardIndex{TotalSize: raw.Metadata.TotalSize, WeightMap: make(map[string]string, len(raw.WeightMap))}
	seen := map[string]bool{}
	for weight, shard := range raw.WeightMap {
		if strings.TrimSpace(weight) == "" {
			return ShardIndex{}, fmt.Errorf("%w: weight_map contains an empty weight name", ErrInvalidIndex)
		}
		if err := validateShardPath(shard); err != nil {
			return ShardIndex{}, fmt.Errorf("%w: shard %q (weight %q): %w", ErrInvalidIndex, shard, weight, err)
		}
		idx.WeightMap[weight] = shard
		if !seen[shard] {
			seen[shard] = true
			idx.Shards = append(idx.Shards, shard)
		}
	}
	sort.Strings(idx.Shards)
	return idx, nil
}

// ParseShardIndexFile reads and parses a model.safetensors.index.json from
// the file at path with the same bounds and rules as ParseShardIndex.
func ParseShardIndexFile(path string) (ShardIndex, error) {
	f, err := os.Open(path)
	if err != nil {
		return ShardIndex{}, fmt.Errorf("safetensors: open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	idx, perr := ParseShardIndex(f)
	if perr != nil {
		return ShardIndex{}, fmt.Errorf("safetensors: %s: %w", path, perr)
	}
	return idx, nil
}

// validateShardPath strictly validates one shard relative filename: it must
// be a clean relative path inside the repository root — no traversal (".."),
// no leading "/", no backslash, no NUL byte, no whitespace or control
// characters, no empty/"."/"".." segments.
func validateShardPath(p string) error {
	if p == "" {
		return fmt.Errorf("empty shard path")
	}
	if strings.HasPrefix(p, "/") {
		return fmt.Errorf("%q has a leading \"/\"", p)
	}
	if strings.Contains(p, `\`) {
		return fmt.Errorf("%q contains a backslash", p)
	}
	if strings.Contains(p, "\x00") {
		return fmt.Errorf("%q contains a NUL byte", p)
	}
	for i := 0; i < len(p); i++ {
		if p[i] <= ' ' || p[i] == 0x7f {
			return fmt.Errorf("%q contains whitespace or control characters", p)
		}
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("%q has an empty, \".\" or \"..\" segment", p)
		}
	}
	if path.Clean(p) != p {
		return fmt.Errorf("%q is not a canonical relative path", p)
	}
	return nil
}
