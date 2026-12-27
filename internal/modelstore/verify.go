package modelstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"

	"github.com/mavericm1/llm-manager/internal/store"
)

// Verification reports every member, even when an earlier shard failed.
// Only relative member names appear in the report.
type Verification struct {
	SetDigest string               `json:"set_digest"`
	OK        bool                 `json:"ok"`
	Members   []MemberVerification `json:"members"`
}

type MemberVerification struct {
	DefaultLink    bool   `json:"default_link,omitempty"`
	RelativePath   string `json:"relative_path"`
	Status         string `json:"status"`
	ExpectedSize   int64  `json:"expected_size"`
	ActualSize     *int64 `json:"actual_size,omitempty"`
	ExpectedSHA256 string `json:"expected_sha256"`
	ActualSHA256   string `json:"actual_sha256,omitempty"`
}

// Verify checks a published snapshot against disk without trusting the
// symlink cache, touching last-used times or attempting repairs. The model
// lock excludes concurrent pull/removal while the files are being read.
func (m *Manager) Verify(ctx context.Context, set store.ModelSet) (Verification, error) {
	lock, err := m.LockModel(ctx, set.Org, set.Repo, set.Revision)
	if err != nil {
		return Verification{}, err
	}
	defer lock.Unlock()
	base, baseErr := m.baseDirFor(set)
	report := Verification{SetDigest: set.SetDigest, OK: true}
	for _, mem := range set.Members {
		if err := ctx.Err(); err != nil {
			return Verification{}, err
		}
		row := MemberVerification{RelativePath: mem.RelativePath, ExpectedSize: mem.Size, ExpectedSHA256: mem.SHA256}
		if baseErr != nil {
			row.Status = "invalid_path"
		} else {
			row.Status = m.verifyMember(ctx, base, set, mem, &row)
		}
		if err := ctx.Err(); err != nil {
			return Verification{}, err
		}
		if row.Status != "ok" {
			report.OK = false
		}
		report.Members = append(report.Members, row)
	}
	return report, nil
}

func (m *Manager) verifyMember(ctx context.Context, base string, set store.ModelSet, mem store.FileMember, row *MemberVerification) string {
	path, err := managedMemberPath(base, mem.RelativePath)
	if err != nil {
		return "invalid_path"
	}
	fi, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) && m.hasDefaultLink(set, mem) {
		row.DefaultLink = true
	} else if err != nil {
		return verificationReadStatus(err)
	}
	if set.Origin == store.OriginImportSymlink {
		if !row.DefaultLink {
			target, err := os.Readlink(path)
			if err != nil || !filepath.IsAbs(target) || target != mem.SymlinkTarget {
				return "link_mismatch"
			}
		}
		path = mem.SymlinkTarget
		// A discovered split GGUF sibling may itself be a symlink.
		// Follow the recorded target just as launch validation does.
		fi, err = os.Stat(path)
		if err != nil {
			return verificationReadStatus(err)
		}
	}
	if !fi.Mode().IsRegular() {
		return "not_regular"
	}
	size := fi.Size()
	row.ActualSize = &size
	if size != mem.Size {
		return "size_mismatch"
	}
	digest, hashedSize, err := hashFileCtx(ctx, path)
	if err != nil {
		return verificationReadStatus(err)
	}
	if hashedSize != mem.Size {
		size = hashedSize
		return "size_mismatch"
	}
	row.ActualSHA256 = digest
	if row.ActualSHA256 != mem.SHA256 {
		return "digest_mismatch"
	}
	return "ok"
}

func verificationReadStatus(err error) string {
	if errors.Is(err, os.ErrNotExist) {
		return "missing"
	}
	return "unreadable"
}
