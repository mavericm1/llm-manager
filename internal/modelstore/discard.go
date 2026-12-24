package modelstore

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
)

// DiscardableMembers finds completed files belonging to the selected interrupted
// pull. Only consider exact paths from the pull, never neighboring files. The
// selected map links partial destinations to the journal paths from the UI.
// The caller repeats this check under LockModel after the user confirms.
func (m *Manager) DiscardableMembers(ctx context.Context, org, repo, rev string, selected map[string]string) (map[string]fs.FileInfo, error) {
	if !aliases.IsCommitSHA(rev) || len(selected) == 0 {
		return nil, nil
	}
	root, err := m.paths.ModelDir(org, repo, rev)
	if err != nil {
		return nil, err
	}
	records, err := download.ListActivityRecords(download.ActivityDir(m.paths.CacheHome()))
	if err != nil {
		return nil, err
	}
	// A resume checks every member again. Its journal may point to a file
	// downloaded by an earlier interrupted attempt, even by a different
	// quant that shared this projector.
	candidates := make(map[string]bool)
	protected := make(map[string]bool)
	rootPrefix := root + string(filepath.Separator)
	for _, rec := range records {
		if rec.Status == download.ActivityComplete {
			// Protect companion files (which are omitted from modelInventory.json)
			// referenced by any completed pull under this repository revision.
			for _, dest := range rec.DestPaths {
				if strings.HasPrefix(dest, rootPrefix) {
					protected[dest] = true
				}
			}
			if strings.HasPrefix(rec.DestPath, rootPrefix) {
				protected[rec.DestPath] = true
			}
			continue
		}
		if !strings.HasPrefix(rec.DestPath, rootPrefix) {
			continue
		}
		ours, shared := false, false
		for _, dest := range rec.DestPaths {
			if journal, ok := selected[dest]; ok {
				ours = ours || journal == rec.Path
			} else if _, err := os.Lstat(dest + ".partial"); !errors.Is(err, fs.ErrNotExist) {
				shared = true
			}
		}
		for _, dest := range rec.DestPaths {
			if ours {
				candidates[dest] = true
			}
			if shared {
				protected[dest] = true
			}
		}
	}
	if len(candidates) == 0 {
		return nil, nil
	}
	doc, err := m.stores.ModelInventory().Read(ctx)
	if err != nil {
		return nil, err
	}
	for _, set := range doc.Sets {
		base, err := m.baseDirFor(set)
		if err != nil {
			return nil, err
		}
		for _, member := range set.Members {
			protected[filepath.Join(base, member.RelativePath)] = true
			if member.SymlinkTarget != "" {
				protected[member.SymlinkTarget] = true
			}
		}
	}
	realModels, err := filepath.EvalSymlinks(m.paths.ModelsDir())
	if err != nil {
		return nil, err
	}
	out := make(map[string]fs.FileInfo)
	for dest := range candidates {
		if protected[dest] || strings.HasSuffix(dest, ".partial") || dest != filepath.Clean(dest) {
			continue
		}
		if _, err := config.EnsureWithinRoot(root, dest); err != nil {
			continue
		}
		// Reject aliases through interior symlinks as well. They could name
		// a published member under a different relative path.
		rel, err := filepath.Rel(m.paths.ModelsDir(), dest)
		if err != nil || !filepath.IsLocal(rel) {
			continue
		}
		resolved, err := filepath.EvalSymlinks(dest)
		if err != nil || protected[resolved] || resolved != filepath.Join(realModels, rel) {
			continue
		}
		info, err := os.Lstat(dest)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, fmt.Errorf("inspect completed member: %w", err)
		}
		if !info.Mode().IsRegular() {
			continue
		}
		for _, rec := range records {
			if rec.Status != download.ActivityComplete && downloadedBy(rec, dest, info) {
				out[dest] = info
				break
			}
		}
	}
	return out, nil
}

func downloadedBy(rec download.ActivityRecord, dest string, info fs.FileInfo) bool {
	if rec.Downloaded != nil {
		f, ok := rec.Downloaded[dest]
		return ok && f.Size == info.Size() && f.ModifiedAt.Equal(info.ModTime())
	}
	// Legacy journals only recorded visited paths. Exclude files predating
	// the attempt (reused) and files replaced after it ended.
	if rec.StartedAt.IsZero() || info.ModTime().Before(rec.StartedAt) || info.ModTime().After(rec.UpdatedAt) {
		return false
	}
	for _, path := range rec.DestPaths {
		if path == dest {
			return true
		}
	}
	return false
}
