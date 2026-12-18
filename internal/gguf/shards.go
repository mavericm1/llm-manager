package gguf

import (
	"fmt"
	"math"
	"sort"
)

// ShardSetInfo is a verified split-GGUF shard set (ARCHITECTURE.md §3:
// "Require contiguous shard numbers, consistent totals and an unambiguous
// projector"; §3 pull transaction step 5: "Check shard consistency before
// publication").
type ShardSetInfo struct {
	// Primary is the shard with SplitNo == 0 (the set's representative
	// metadata), even when the caller passed the paths unsorted.
	Primary Info
	// Shards are all shard metadata sorted by SplitNo (0..N-1).
	Shards []Info
	// TotalTensors is the sum of TensorCount across all shards.
	TotalTensors uint64
}

// VerifyShardFiles parses the GGUF header of every path and verifies the
// resulting shard set. Parse errors are propagated as-is.
func VerifyShardFiles(paths []string) (ShardSetInfo, error) {
	if len(paths) == 0 {
		return ShardSetInfo{}, fmt.Errorf("%w: no shard files given", ErrInvalidShardSet)
	}
	shards := make([]Info, 0, len(paths))
	for _, path := range paths {
		info, err := ParseFile(path)
		if err != nil {
			return ShardSetInfo{}, err
		}
		shards = append(shards, info)
	}
	return VerifyShards(shards)
}

// VerifyShards validates shard metadata into a consistent shard set:
//
//   - An empty slice is rejected (ErrInvalidShardSet).
//   - A single shard is accepted when it is not marked as split, or when it
//     declares a complete trivial split (SplitCount <= 1 && SplitNo == 0);
//     a lone file claiming SplitCount > 1 is an incomplete split and is
//     rejected.
//   - Multiple shards require EVERY shard to declare HasSplit, an identical
//     SplitCount == len(shards), exact contiguous SplitNo values covering
//     0..N-1 (no gaps, no duplicates; the set is sorted by SplitNo so shard
//     0 is Primary even for unsorted input), a consistent non-empty
//     Architecture when any shard declares one, and — when shard 0 declares
//     SplitTensorCount > 0 — a total tensor count across all shards equal to
//     SplitTensorCount.
func VerifyShards(shards []Info) (ShardSetInfo, error) {
	if len(shards) == 0 {
		return ShardSetInfo{}, fmt.Errorf("%w: empty shard set", ErrInvalidShardSet)
	}

	if len(shards) == 1 {
		s := shards[0]
		if s.HasSplit && (s.SplitCount > 1 || s.SplitNo != 0) {
			return ShardSetInfo{}, fmt.Errorf("%w: single file declares incomplete split %d of %d", ErrInvalidShardSet, s.SplitNo, s.SplitCount)
		}
		return ShardSetInfo{Primary: s, Shards: []Info{s}, TotalTensors: s.TensorCount}, nil
	}

	n := len(shards)
	if n > math.MaxUint16 {
		return ShardSetInfo{}, fmt.Errorf("%w: %d shards exceed the uint16 split count range", ErrInvalidShardSet, n)
	}

	sorted := make([]Info, n)
	copy(sorted, shards)
	sort.SliceStable(sorted, func(i, j int) bool { return sorted[i].SplitNo < sorted[j].SplitNo })

	var total uint64
	arch := ""
	archSet := false
	for i := range sorted {
		s := &sorted[i]
		if !s.HasSplit {
			return ShardSetInfo{}, fmt.Errorf("%w: shard at position %d is not marked as split", ErrInvalidShardSet, i)
		}
		if s.SplitCount != uint16(n) {
			return ShardSetInfo{}, fmt.Errorf("%w: shard %d declares split.count %d, want %d", ErrInvalidShardSet, i, s.SplitCount, n)
		}
		if int(s.SplitNo) != i {
			return ShardSetInfo{}, fmt.Errorf("%w: split numbers are not contiguous 0..%d (shard %d declares split.no %d)", ErrInvalidShardSet, n-1, i, s.SplitNo)
		}
		if s.Architecture != "" {
			if !archSet {
				arch, archSet = s.Architecture, true
			} else if arch != s.Architecture {
				return ShardSetInfo{}, fmt.Errorf("%w: shard %d architecture %q conflicts with %q", ErrInvalidShardSet, i, s.Architecture, arch)
			}
		}
		sum := total + s.TensorCount
		if sum < total {
			return ShardSetInfo{}, fmt.Errorf("%w: tensor count sum overflows at shard %d", ErrInvalidShardSet, i)
		}
		total = sum
	}

	if expected := sorted[0].SplitTensorCount; expected > 0 && total != expected {
		return ShardSetInfo{}, fmt.Errorf("%w: shard tensor count sum %d does not match split.tensors.count %d", ErrInvalidShardSet, total, expected)
	}

	return ShardSetInfo{Primary: sorted[0], Shards: sorted, TotalTensors: total}, nil
}