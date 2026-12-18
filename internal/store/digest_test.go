package store

import (
	"strings"
	"testing"
)

func TestComputeSetDigestDeterministic(t *testing.T) {
	members := []FileMember{
		{Role: "model", RelativePath: "Qwen3-8B-Q4_K_M-00001-of-00002.gguf", Size: 100, SHA256: strings.Repeat("a", 64)},
		{Role: "model", RelativePath: "Qwen3-8B-Q4_K_M-00002-of-00002.gguf", Size: 50, SHA256: strings.Repeat("b", 64)},
		{Role: "mmproj", RelativePath: "mmproj-F16.gguf", Size: 10, SHA256: strings.Repeat("c", 64)},
	}
	d1, err := ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("ComputeSetDigest: %v", err)
	}
	d2, err := ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("ComputeSetDigest: %v", err)
	}
	if d1 != d2 {
		t.Fatalf("digest not deterministic: %s vs %s", d1, d2)
	}
	if len(d1) != 64 {
		t.Errorf("digest %q is not 64 hex chars", d1)
	}

	// Order-independent: shuffled input yields the same digest.
	shuffled := []FileMember{members[2], members[0], members[1]}
	d3, err := ComputeSetDigest(shuffled)
	if err != nil {
		t.Fatalf("ComputeSetDigest shuffled: %v", err)
	}
	if d3 != d1 {
		t.Errorf("digest depends on member order: %s vs %s", d3, d1)
	}

	// Content-sensitive: changing any field changes the digest.
	changed := []FileMember{members[0], {Role: "model", RelativePath: members[1].RelativePath, Size: 51, SHA256: members[1].SHA256}, members[2]}
	d4, err := ComputeSetDigest(changed)
	if err != nil {
		t.Fatal(err)
	}
	if d4 == d1 {
		t.Error("digest did not change when a member size changed")
	}
	changedPath := []FileMember{members[0], {Role: "model", RelativePath: "other.gguf", Size: 50, SHA256: members[1].SHA256}, members[2]}
	d5, err := ComputeSetDigest(changedPath)
	if err != nil {
		t.Fatal(err)
	}
	if d5 == d1 {
		t.Error("digest did not change when a member path changed")
	}
	// Symlink target participates in the digest.
	withLink := []FileMember{{Role: "model", RelativePath: "m.gguf", Size: 1, SHA256: strings.Repeat("d", 64), SymlinkTarget: "/elsewhere/m.gguf"}}
	d6, err := ComputeSetDigest(withLink)
	if err != nil {
		t.Fatal(err)
	}
	withoutLink := []FileMember{{Role: "model", RelativePath: "m.gguf", Size: 1, SHA256: strings.Repeat("d", 64)}}
	d7, err := ComputeSetDigest(withoutLink)
	if err != nil {
		t.Fatal(err)
	}
	if d6 == d7 {
		t.Error("digest did not change when symlink_target changed")
	}
}

func TestComputeSetDigestRejectsBadInput(t *testing.T) {
	if _, err := ComputeSetDigest(nil); err == nil {
		t.Error("empty member list accepted")
	}
	dup := []FileMember{
		{Role: "model", RelativePath: "a.gguf", Size: 1, SHA256: strings.Repeat("a", 64)},
		{Role: "model", RelativePath: "a.gguf", Size: 2, SHA256: strings.Repeat("b", 64)},
	}
	if _, err := ComputeSetDigest(dup); err == nil {
		t.Error("duplicate (role, relative_path) accepted")
	}
	bad := []FileMember{{Role: "", RelativePath: "a.gguf", Size: 1, SHA256: strings.Repeat("a", 64)}}
	if _, err := ComputeSetDigest(bad); err == nil {
		t.Error("empty role accepted")
	}
	neg := []FileMember{{Role: "model", RelativePath: "a.gguf", Size: -1, SHA256: strings.Repeat("a", 64)}}
	if _, err := ComputeSetDigest(neg); err == nil {
		t.Error("negative size accepted")
	}
}

func TestSharedMemberRefCounts(t *testing.T) {
	mmproj := FileMember{Role: "mmproj", RelativePath: "mmproj-F16.gguf", Size: 10, SHA256: strings.Repeat("c", 64)}
	q4 := []FileMember{
		{Role: "model", RelativePath: "q4.gguf", Size: 100, SHA256: strings.Repeat("a", 64)},
		mmproj,
	}
	q8 := []FileMember{
		{Role: "model", RelativePath: "q8.gguf", Size: 200, SHA256: strings.Repeat("b", 64)},
		mmproj,
	}
	d4, err := ComputeSetDigest(q4)
	if err != nil {
		t.Fatal(err)
	}
	d8, err := ComputeSetDigest(q8)
	if err != nil {
		t.Fatal(err)
	}
	doc := NewModelInventoryDoc()
	doc.Sets[d4] = ModelSet{SetDigest: d4, Origin: OriginHub, Members: q4}
	doc.Sets[d8] = ModelSet{SetDigest: d8, Origin: OriginHub, Members: q8}

	counts := doc.SharedMemberRefCounts()
	if counts["mmproj-F16.gguf"] != 2 {
		t.Errorf("shared mmproj ref count = %d, want 2", counts["mmproj-F16.gguf"])
	}
	if counts["q4.gguf"] != 1 || counts["q8.gguf"] != 1 {
		t.Errorf("unshared member ref counts wrong: %v", counts)
	}
	// A member listed twice inside one set still counts once per set.
	dupSet := doc.Sets[d4]
	dupSet.Members = append(append([]FileMember{}, q4...), mmproj)
	doc.Sets[d4] = dupSet
	counts = doc.SharedMemberRefCounts()
	if counts["mmproj-F16.gguf"] != 2 {
		t.Errorf("duplicate member within a set double-counted: %d", counts["mmproj-F16.gguf"])
	}
}
