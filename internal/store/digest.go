package store

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strconv"
)

func memberLess(a, b *FileMember) bool {
	if a.Role != b.Role {
		return a.Role < b.Role
	}
	if a.RelativePath != b.RelativePath {
		return a.RelativePath < b.RelativePath
	}
	return a.SHA256 < b.SHA256
}

// ComputeSetDigest returns the deterministic set digest for a model file
// set: the lowercase hex SHA-256 of a canonical encoding of the member
// records (ARCHITECTURE.md §3: "Hash a canonical encoding of the member
// records for the set digest").
//
// The canonical encoding is order-independent: members are sorted by
// (role, relative_path, sha256), and each member contributes one record:
//
//	<role>\x00<relative_path>\x00<size-decimal>\x00<sha256>\x00<symlink_target>\n
//
// Empty role/path/sha256, negative sizes, duplicate (role, relative_path)
// pairs and an empty member list are rejected. The digest depends on member
// content only — not on set metadata, ordering or list position.
func ComputeSetDigest(members []FileMember) (string, error) {
	if len(members) == 0 {
		return "", errors.New("store: cannot compute set digest of an empty member list")
	}
	ordered := members
	needSort := false
	for i := 1; i < len(members); i++ {
		if memberLess(&members[i], &members[i-1]) {
			needSort = true
			break
		}
	}
	if needSort {
		ordered = make([]FileMember, len(members))
		copy(ordered, members)
		sort.Slice(ordered, func(i, j int) bool {
			return memberLess(&ordered[i], &ordered[j])
		})
	}
	h := sha256.New()
	var buf [256]byte
	for i := range ordered {
		m := &ordered[i]
		if m.Role == "" || m.RelativePath == "" || m.SHA256 == "" {
			return "", fmt.Errorf("store: member %d has empty role, relative_path or sha256", i)
		}
		if m.Size < 0 {
			return "", fmt.Errorf("store: member %q has negative size %d", m.RelativePath, m.Size)
		}
		if i > 0 && ordered[i-1].Role == m.Role && ordered[i-1].RelativePath == m.RelativePath {
			return "", fmt.Errorf("store: duplicate member (role=%q, relative_path=%q)", m.Role, m.RelativePath)
		}
		rec := buf[:0]
		rec = append(rec, m.Role...)
		rec = append(rec, 0)
		rec = append(rec, m.RelativePath...)
		rec = append(rec, 0)
		rec = strconv.AppendInt(rec, m.Size, 10)
		rec = append(rec, 0)
		rec = append(rec, m.SHA256...)
		rec = append(rec, 0)
		rec = append(rec, m.SymlinkTarget...)
		rec = append(rec, '\n')
		_, _ = h.Write(rec)
	}
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return hex.EncodeToString(sum[:]), nil
}
