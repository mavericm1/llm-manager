package store

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
)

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
	sorted := make([]FileMember, len(members))
	copy(sorted, members)
	sort.Slice(sorted, func(i, j int) bool {
		a, b := &sorted[i], &sorted[j]
		if a.Role != b.Role {
			return a.Role < b.Role
		}
		if a.RelativePath != b.RelativePath {
			return a.RelativePath < b.RelativePath
		}
		return a.SHA256 < b.SHA256
	})
	seen := make(map[[2]string]bool, len(sorted))
	h := sha256.New()
	for i := range sorted {
		m := &sorted[i]
		if m.Role == "" || m.RelativePath == "" || m.SHA256 == "" {
			return "", fmt.Errorf("store: member %d has empty role, relative_path or sha256", i)
		}
		if m.Size < 0 {
			return "", fmt.Errorf("store: member %q has negative size %d", m.RelativePath, m.Size)
		}
		key := [2]string{m.Role, m.RelativePath}
		if seen[key] {
			return "", fmt.Errorf("store: duplicate member (role=%q, relative_path=%q)", m.Role, m.RelativePath)
		}
		seen[key] = true
		if _, err := fmt.Fprintf(h, "%s\x00%s\x00%d\x00%s\x00%s\n", m.Role, m.RelativePath, m.Size, m.SHA256, m.SymlinkTarget); err != nil {
			return "", fmt.Errorf("store: hash member %q: %w", m.RelativePath, err)
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
