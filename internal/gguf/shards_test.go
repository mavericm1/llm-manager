package gguf

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func shardInfo(no, count uint16, tensors uint64) Info {
	return Info{
		Version:          Version3,
		Architecture:     "llama",
		HasSplit:         true,
		SplitNo:          no,
		SplitCount:       count,
		SplitTensorCount: 0,
		TensorCount:      tensors,
	}
}

func TestVerifyShardsEmpty(t *testing.T) {
	_, err := VerifyShards(nil)
	if !errors.Is(err, ErrInvalidShardSet) {
		t.Fatalf("VerifyShards(nil) error = %v, want ErrInvalidShardSet", err)
	}
	_, err = VerifyShards([]Info{})
	if !errors.Is(err, ErrInvalidShardSet) {
		t.Fatalf("VerifyShards([]) error = %v, want ErrInvalidShardSet", err)
	}
}

func TestVerifyShardsSingleNonSplit(t *testing.T) {
	s := Info{Architecture: "llama", TensorCount: 10}
	set, err := VerifyShards([]Info{s})
	if err != nil {
		t.Fatalf("VerifyShards: %v", err)
	}
	if set.Primary != s || len(set.Shards) != 1 || set.TotalTensors != 10 {
		t.Errorf("set = %+v, want primary %+v", set, s)
	}
}

func TestVerifyShardsSingleTrivialSplit(t *testing.T) {
	s := shardInfo(0, 1, 10)
	if _, err := VerifyShards([]Info{s}); err != nil {
		t.Fatalf("VerifyShards(single trivial split): %v", err)
	}
}

func TestVerifyShardsSingleIncompleteSplit(t *testing.T) {
	s := shardInfo(0, 3, 10)
	_, err := VerifyShards([]Info{s})
	if !errors.Is(err, ErrInvalidShardSet) {
		t.Fatalf("VerifyShards(single file claiming split.count=3) error = %v, want ErrInvalidShardSet", err)
	}
}

func TestVerifyShardsThreeSorted(t *testing.T) {
	shards := []Info{shardInfo(0, 3, 10), shardInfo(1, 3, 20), shardInfo(2, 3, 30)}
	set, err := VerifyShards(shards)
	if err != nil {
		t.Fatalf("VerifyShards: %v", err)
	}
	if set.Primary.SplitNo != 0 {
		t.Errorf("Primary.SplitNo = %d, want 0", set.Primary.SplitNo)
	}
	if set.TotalTensors != 60 {
		t.Errorf("TotalTensors = %d, want 60", set.TotalTensors)
	}
	for i, s := range set.Shards {
		if s.SplitNo != uint16(i) {
			t.Errorf("Shards[%d].SplitNo = %d, want %d", i, s.SplitNo, i)
		}
	}
}

func TestVerifyShardsThreeUnsorted(t *testing.T) {
	// Caller passes shards 2, 0, 1: shard 0 must still be Primary and the
	// set must come back sorted by SplitNo.
	shards := []Info{shardInfo(2, 3, 30), shardInfo(0, 3, 10), shardInfo(1, 3, 20)}
	set, err := VerifyShards(shards)
	if err != nil {
		t.Fatalf("VerifyShards: %v", err)
	}
	if set.Primary.SplitNo != 0 || set.Primary.TensorCount != 10 {
		t.Errorf("Primary = %+v, want shard 0 with 10 tensors", set.Primary)
	}
	for i, s := range set.Shards {
		if s.SplitNo != uint16(i) {
			t.Errorf("Shards[%d].SplitNo = %d, want %d", i, s.SplitNo, i)
		}
	}
	if set.TotalTensors != 60 {
		t.Errorf("TotalTensors = %d, want 60", set.TotalTensors)
	}
}

func TestVerifyShardsMissingShard(t *testing.T) {
	// Two files claiming split.count=3 (numbers 0 and 2 of 3).
	shards := []Info{shardInfo(0, 3, 10), shardInfo(2, 3, 30)}
	_, err := VerifyShards(shards)
	if !errors.Is(err, ErrInvalidShardSet) {
		t.Fatalf("VerifyShards(missing shard) error = %v, want ErrInvalidShardSet", err)
	}
}

func TestVerifyShardsDuplicateSplitNo(t *testing.T) {
	shards := []Info{shardInfo(0, 3, 10), shardInfo(1, 3, 20), shardInfo(1, 3, 30)}
	_, err := VerifyShards(shards)
	if !errors.Is(err, ErrInvalidShardSet) {
		t.Fatalf("VerifyShards(duplicate split.no) error = %v, want ErrInvalidShardSet", err)
	}
}

func TestVerifyShardsMismatchedSplitCount(t *testing.T) {
	shards := []Info{shardInfo(0, 3, 10), shardInfo(1, 4, 20)}
	_, err := VerifyShards(shards)
	if !errors.Is(err, ErrInvalidShardSet) {
		t.Fatalf("VerifyShards(mismatched split.count) error = %v, want ErrInvalidShardSet", err)
	}
}

func TestVerifyShardsUnmarkedShard(t *testing.T) {
	a := shardInfo(0, 2, 10)
	b := Info{Architecture: "llama", TensorCount: 20} // no split markers
	_, err := VerifyShards([]Info{a, b})
	if !errors.Is(err, ErrInvalidShardSet) {
		t.Fatalf("VerifyShards(unmarked shard) error = %v, want ErrInvalidShardSet", err)
	}
}

func TestVerifyShardsTensorSum(t *testing.T) {
	t.Run("matching sum", func(t *testing.T) {
		a := shardInfo(0, 2, 50)
		a.SplitTensorCount = 100
		b := shardInfo(1, 2, 50)
		set, err := VerifyShards([]Info{a, b})
		if err != nil {
			t.Fatalf("VerifyShards: %v", err)
		}
		if set.TotalTensors != 100 {
			t.Errorf("TotalTensors = %d, want 100", set.TotalTensors)
		}
	})
	t.Run("mismatched sum", func(t *testing.T) {
		a := shardInfo(0, 2, 10)
		a.SplitTensorCount = 100
		b := shardInfo(1, 2, 20)
		_, err := VerifyShards([]Info{a, b})
		if !errors.Is(err, ErrInvalidShardSet) {
			t.Fatalf("VerifyShards(mismatched tensor sum) error = %v, want ErrInvalidShardSet", err)
		}
	})
	t.Run("zero split.tensors.count is not verified", func(t *testing.T) {
		a := shardInfo(0, 2, 10)
		b := shardInfo(1, 2, 20)
		if _, err := VerifyShards([]Info{a, b}); err != nil {
			t.Fatalf("VerifyShards: %v", err)
		}
	})
}

func TestVerifyShardsArchitectureConsistency(t *testing.T) {
	t.Run("mismatched architecture", func(t *testing.T) {
		a := shardInfo(0, 2, 10)
		b := shardInfo(1, 2, 20)
		b.Architecture = "qwen3"
		_, err := VerifyShards([]Info{a, b})
		if !errors.Is(err, ErrInvalidShardSet) {
			t.Fatalf("VerifyShards(mismatched architecture) error = %v, want ErrInvalidShardSet", err)
		}
	})
	t.Run("empty architecture on some shards is allowed", func(t *testing.T) {
		a := shardInfo(0, 2, 10)
		b := shardInfo(1, 2, 20)
		b.Architecture = ""
		if _, err := VerifyShards([]Info{a, b}); err != nil {
			t.Fatalf("VerifyShards: %v", err)
		}
	})
}

// writeShardFile writes a synthetic GGUF file with the given split metadata.
func writeShardFile(t *testing.T, dir, name string, splitNo, splitCount uint32, tensors uint64) string {
	t.Helper()
	b := newBuilder(Version3, tensors, 5)
	b.kvString("general.architecture", "llama")
	b.kvUint("split.no", TypeUInt32, uint64(splitNo))
	b.kvUint("split.count", TypeUInt32, uint64(splitCount))
	b.kvUint("split.tensors.count", TypeUInt64, 0)
	b.kvUint("llama.block_count", TypeUInt32, 2)
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, b.bytes(), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	return path
}

func TestVerifyShardFiles(t *testing.T) {
	dir := t.TempDir()

	t.Run("three shards out of order", func(t *testing.T) {
		p2 := writeShardFile(t, dir, "m-00003-of-00003.gguf", 2, 3, 30)
		p0 := writeShardFile(t, dir, "m-00001-of-00003.gguf", 0, 3, 10)
		p1 := writeShardFile(t, dir, "m-00002-of-00003.gguf", 1, 3, 20)
		set, err := VerifyShardFiles([]string{p2, p0, p1})
		if err != nil {
			t.Fatalf("VerifyShardFiles: %v", err)
		}
		if set.Primary.SplitNo != 0 || set.TotalTensors != 60 || len(set.Shards) != 3 {
			t.Errorf("set = %+v, want primary 0 / 60 tensors / 3 shards", set)
		}
	})

	t.Run("single non-split file", func(t *testing.T) {
		b := newBuilder(Version3, 5, 1)
		b.kvString("general.architecture", "llama")
		path := filepath.Join(dir, "single.gguf")
		if err := os.WriteFile(path, b.bytes(), 0o644); err != nil {
			t.Fatalf("write: %v", err)
		}
		set, err := VerifyShardFiles([]string{path})
		if err != nil {
			t.Fatalf("VerifyShardFiles(single): %v", err)
		}
		if set.TotalTensors != 5 {
			t.Errorf("TotalTensors = %d, want 5", set.TotalTensors)
		}
	})

	t.Run("empty paths", func(t *testing.T) {
		if _, err := VerifyShardFiles(nil); !errors.Is(err, ErrInvalidShardSet) {
			t.Fatalf("VerifyShardFiles(nil) error = %v, want ErrInvalidShardSet", err)
		}
	})

	t.Run("corrupt file propagates parse error", func(t *testing.T) {
		bad := filepath.Join(dir, "bad.gguf")
		if err := os.WriteFile(bad, []byte("not a gguf file at all"), 0o644); err != nil {
			t.Fatalf("write: %v", err)
		}
		_, err := VerifyShardFiles([]string{bad})
		if !errors.Is(err, ErrInvalidMagic) {
			t.Fatalf("VerifyShardFiles(corrupt) error = %v, want ErrInvalidMagic", err)
		}
	})

	t.Run("missing file", func(t *testing.T) {
		_, err := VerifyShardFiles([]string{filepath.Join(dir, "nope.gguf")})
		if err == nil {
			t.Fatal("VerifyShardFiles(missing) succeeded, want error")
		}
	})
}

func TestVerifyShardsDoesNotMutateInput(t *testing.T) {
	shards := []Info{shardInfo(2, 3, 30), shardInfo(0, 3, 10), shardInfo(1, 3, 20)}
	original := make([]Info, len(shards))
	copy(original, shards)
	if _, err := VerifyShards(shards); err != nil {
		t.Fatalf("VerifyShards: %v", err)
	}
	for i := range shards {
		if shards[i] != original[i] {
			t.Fatalf("VerifyShards mutated input at index %d: %+v != %+v", i, shards[i], original[i])
		}
	}
}

// TestVerifyShardsManyShards sanity-checks a larger contiguous set.
func TestVerifyShardsManyShards(t *testing.T) {
	const n = 17
	shards := make([]Info, n)
	for i := range shards {
		shards[i] = shardInfo(uint16((i*7)%n), uint16(n), uint64(i+1))
	}
	set, err := VerifyShards(shards)
	if err != nil {
		t.Fatalf("VerifyShards: %v", err)
	}
	if set.TotalTensors != uint64(n*(n+1)/2) {
		t.Errorf("TotalTensors = %d, want %d", set.TotalTensors, n*(n+1)/2)
	}
	for i, s := range set.Shards {
		if int(s.SplitNo) != i {
			t.Fatalf("Shards[%d].SplitNo = %d, want %d", i, s.SplitNo, i)
		}
	}
}