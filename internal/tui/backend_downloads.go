package tui

// Downloads backend: interrupted-transfer scanning (staged .partial files
// plus their resume bookkeeping) and the read-only model revision (update)
// checks of the Downloads tab. The revision checks NEVER update anything:
// they only resolve the Hub's current main commit and compare it with the
// locally pinned revision.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

// updateCheckConcurrency bounds the parallel Hub revision resolutions of
// CheckModelUpdates.
const updateCheckConcurrency = 4

// ---------------------------------------------------------------------------
// Model revision (update) checks — read-only.
// ---------------------------------------------------------------------------

// ModelUpdateReport is the read-only revision check of one local model set.
type ModelUpdateReport struct {
	// DisplayID is the ModelDisplayID of the checked set.
	DisplayID string
	// Org / Repo are the repository components (per-model filtering).
	Org  string
	Repo string
	// LocalRev / RemoteRev are 12-character shortened commit SHAs.
	LocalRev  string
	RemoteRev string
	// PullRef keeps the complete checked commit, not the display abbreviation.
	PullRef   string
	GGUFFile  string
	Unchanged bool
	MMProj    string
	LocalSet  store.ModelSet
	Catalog   []store.DownloadableModel
	Installed bool
	// Newer reports whether the Hub's main branch moved past LocalRev.
	Newer bool
	// Err is the resolution error, when any.
	Err string
}

// CheckModelUpdates checks every local model set whose source is a pinned
// Hub reference (hf:… with a 40-hex commit revision) for a newer upstream
// revision: it resolves "main" once per repository (bounded concurrency)
// and compares with the locally pinned revision. It is strictly READ-ONLY —
// nothing is ever updated automatically; the report explains how to update.
func (s *Service) CheckModelUpdates(ctx context.Context) ([]ModelUpdateReport, error) {
	sets, err := s.ListModels(ctx)
	if err != nil {
		return nil, err
	}
	hub, err := s.HubClient()
	if err != nil {
		return nil, err
	}

	// Collect the pinned Hub sets, deduplicated per repository (one Hub
	// resolution per org/repo regardless of how many quants are local).
	type repoTarget struct{ org, repo string }
	var targets []repoTarget
	seen := map[repoTarget]bool{}
	for _, set := range sets {
		if !isPinnedHubSet(set) {
			continue
		}
		t := repoTarget{org: set.Org, repo: set.Repo}
		if !seen[t] {
			seen[t] = true
			targets = append(targets, t)
		}
	}

	// Resolve every repository's main commit with bounded concurrency.
	remote := make(map[repoTarget]string, len(targets))
	trees := make(map[repoTarget][]aliases.TreeEntry)
	previous := make(map[repoTarget]map[string]map[string]string)
	remoteErr := make(map[repoTarget]string, len(targets))
	var mu sync.Mutex
	var wg sync.WaitGroup
	sem := make(chan struct{}, updateCheckConcurrency)
	for _, t := range targets {
		wg.Add(1)
		go func(t repoTarget) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			sha, rerr := hub.ResolveCommit(ctx, t.org, t.repo, "main")
			var tree []aliases.TreeEntry
			prior := make(map[string]map[string]string)
			for _, set := range sets {
				if rerr != nil || !isPinnedHubSet(set) || set.Org != t.org || set.Repo != t.repo ||
					set.Format != aliases.FormatGGUF || set.Revision == sha {
					continue
				}
				if tree == nil {
					tree, rerr = hub.ListTree(ctx, t.org, t.repo, sha)
					if rerr != nil {
						break
					}
				}
				// A different variant may already have existed at the local
				// revision. Do not advertise it as an upgrade on a README edit.
				choices, err := aliases.GGUFChoices(tree, set.Quant)
				if err != nil {
					rerr = err
					break
				}
				if len(choices) > 1 && prior[set.Revision] == nil {
					if old, err := hub.ListTree(ctx, t.org, t.repo, set.Revision); err == nil {
						prior[set.Revision] = treeHashes(old)
					} else {
						// Do not fail the entire repository when one historical
						// local commit is unreachable; mark empty so other sets
						// from this repo still get checked.
						prior[set.Revision] = map[string]string{}
					}
				}
			}
			mu.Lock()
			if rerr != nil {
				remoteErr[t] = rerr.Error()
			} else {
				remote[t] = sha
				trees[t] = tree
				previous[t] = prior
			}
			mu.Unlock()
		}(t)
	}
	wg.Wait()

	linked, err := s.modelUpdateCatalog(ctx)
	if err != nil {
		return nil, err
	}
	installed := make(map[string]bool)
	for _, set := range sets {
		if isPinnedHubSet(set) {
			installed[updateRef(set, set.Revision)+"|"+setProjector(set)] = true
		}
	}
	// Distinct changed variants can share one pinned set and quant.
	sort.Slice(sets, func(i, j int) bool { return ModelDisplayID(sets[i]) < ModelDisplayID(sets[j]) })
	reports := make([]ModelUpdateReport, 0, len(sets))
	for _, set := range sets {
		if !isPinnedHubSet(set) {
			continue
		}
		t := repoTarget{org: set.Org, repo: set.Repo}
		r := ModelUpdateReport{
			LocalSet:  set,
			MMProj:    setProjector(set),
			DisplayID: ModelDisplayID(set),
			Org:       set.Org,
			Repo:      set.Repo,
			LocalRev:  shortRev(set.Revision),
		}
		if e, ok := remoteErr[t]; ok {
			r.Err = e
		} else if sha := remote[t]; sha != "" {
			r.RemoteRev = shortRev(sha)
			if sha != set.Revision {
				r.PullRef = updateRef(set, sha)
				r.Catalog = linked[set.SetDigest]
				r.Installed = installed[r.PullRef+"|"+r.MMProj]
				r.Newer = !r.Installed || len(r.Catalog) > 0
				if set.Format == aliases.FormatGGUF {
					reports = append(reports, ggufUpdates(r, trees[t], previous[t][set.Revision], sets)...)
					continue
				}
			}
		}
		reports = append(reports, r)
	}
	return reports, nil
}

// isPinnedHubSet reports whether a model set is a Hub-pulled set pinned to
// an exact commit (the only sets a revision check can meaningfully compare).
func isPinnedHubSet(set store.ModelSet) bool {
	return strings.HasPrefix(set.Source, store.RefPrefixHub) && aliases.IsCommitSHA(set.Revision)
}

// shortRev shortens a commit SHA for display (12 characters).
func shortRev(rev string) string {
	if len(rev) > 12 {
		return rev[:12]
	}
	return rev
}

// formatModelUpdateReports describes the checked revisions before any pull.
func formatModelUpdateReports(reports []ModelUpdateReport) string {
	var b strings.Builder
	if len(reports) == 0 {
		b.WriteString("No local models pinned to a Hub commit were found.\n")
		return b.String()
	}
	newer := 0
	for _, r := range reports {
		status := fmt.Sprintf("up to date (%s)", orDash(r.LocalRev))
		switch {
		case r.Err != "":
			status = "check failed: " + r.Err
		case r.Unchanged:
			status = "model files unchanged"
		case r.Installed:
			status = "latest already installed (" + r.RemoteRev + ")"
			if r.Newer {
				status += " · catalog update available"
				newer++
			}
		case r.Newer:
			status = "NEWER — remote main is at " + r.RemoteRev
			newer++
		}
		if r.GGUFFile != "" {
			fmt.Fprintf(&b, "GGUF: %s\n", r.GGUFFile)
		}
		fmt.Fprintf(&b, "%s\n  local %s → remote %s · %s\n", r.DisplayID, orDash(r.LocalRev), orDash(r.RemoteRev), status)
	}
	fmt.Fprintf(&b, "\n%d model set(s) checked · %d with a newer revision.\n", len(reports), newer)
	if newer > 0 {
		b.WriteString("\nPress p to choose an update and review its catalog entries.\n")
		b.WriteString("Only the selected model is updated after confirmation.\n")
	}
	return b.String()
}

// ---------------------------------------------------------------------------
// Interrupted / resumable transfers (staged .partial files).
// ---------------------------------------------------------------------------

// Old activity records only identify the last file. Match its siblings by
// directory, weight name, shard count and format, never by repository alone.
var shardSuffix = regexp.MustCompile(`(?i)-[0-9]{5}(-of-[0-9]{5}\.(gguf|safetensors))$`)

func partialFamily(dest string) string {
	return shardSuffix.ReplaceAllString(filepath.Clean(dest), "-*$1")
}

// PartialTransfer is one interrupted/resumable staged transfer found on
// disk: a <dest>.partial file, optionally with its resume-identity
// bookkeeping entry in the downloads cache directory.
type PartialTransfer struct {
	Companions     []string
	CompanionsOnly bool
	GGUFFile       string
	UpdateFrom     string
	// Quant is the original selection for this exact destination, when known.
	Quant  string
	MMProj string
	// JournalPath links files from the same pull, including non-sharded files.
	JournalPath string
	// PartialPath is the .partial file path.
	PartialPath string
	// DestPath is the final destination the partial stages for.
	DestPath string
	// Size is the current .partial size in bytes.
	Size int64
	// ModifiedAt is the .partial file's last write time.
	ModifiedAt time.Time
	// Age is how long ago the partial was last written.
	Age time.Duration
	// BookkeepingPath is the resume-identity file ("" when none exists).
	BookkeepingPath string
	// ExpectedSize is the bookkeeping-recorded total size (0 = unknown).
	ExpectedSize int64
}

// Older journals recorded the projector as a transfer destination only.
// Recover it from this pull's own members, never from nearby files on disk.
func journalProjector(rec download.ActivityRecord, modelsDir string) string {
	if rec.MMProj != "" {
		return rec.MMProj
	}
	org, repo, rev := partialOrgRepoRev(modelsDir, rec.DestPath)
	if !aliases.IsCommitSHA(rev) {
		return ""
	}
	root := filepath.Join(modelsDir, org, repo, rev)
	dests := rec.DestPaths
	if len(dests) == 0 {
		dests = []string{rec.DestPath}
	}
	var found string
	for _, dest := range dests {
		name := strings.ToLower(filepath.Base(dest))
		if !strings.HasSuffix(name, ".gguf") || !strings.Contains(name, "mmproj") {
			continue
		}
		rel, err := filepath.Rel(root, dest)
		if err != nil || !filepath.IsLocal(rel) || found != "" {
			return ""
		}
		found = filepath.ToSlash(rel)
	}
	return found
}

// ListPartialTransfers scans the model store for staged .partial files and
// joins them with the resume-identity bookkeeping entries of the downloads
// cache directory (dest, size and age). It is strictly read-only.
func (s *Service) ListPartialTransfers() ([]PartialTransfer, error) {
	paths := s.effPaths()
	bkByDest, bkSizes := s.partialBookkeepingIndex()
	// Include interrupted writers. ListExternalDownloads intentionally hides
	// those records, but they still identify the quant for a staged file.
	records, _ := download.ListActivityRecords(download.ActivityDir(paths.CacheHome()))
	type selection struct {
		companions     []string
		companionsOnly bool
		ref            aliases.Ref
		journal        string
		updateFrom     string
		ggufFile       string
		mmproj         string
	}
	byFamily := make(map[string]selection)
	for _, rec := range records { // newest first
		if rec.DestPath == "" || rec.Status == download.ActivityComplete {
			continue
		}
		ref, err := aliases.ParseRef(rec.CanonicalRef)
		if err != nil {
			ref, err = aliases.ParseRef(rec.Ref)
		}
		if err != nil {
			continue
		}
		dests := rec.DestPaths
		if len(dests) == 0 {
			dests = []string{rec.DestPath}
		}
		sel := selection{companions: rec.Companions, companionsOnly: rec.CompanionsOnly, ref: ref, journal: rec.Path, updateFrom: rec.UpdateFrom, ggufFile: rec.GGUFFile, mmproj: journalProjector(rec, paths.ModelsDir())}
		for _, dest := range dests {
			key := partialFamily(dest)
			if _, ok := byFamily[key]; !ok {
				byFamily[key] = sel
			}
		}
	}

	var out []PartialTransfer
	_ = filepath.WalkDir(paths.ModelsDir(), func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(p, ".partial") {
			return nil
		}
		fi, serr := d.Info()
		if serr != nil {
			return nil
		}
		pt := PartialTransfer{
			PartialPath: p,
			DestPath:    strings.TrimSuffix(p, ".partial"),
			Size:        fi.Size(),
			ModifiedAt:  fi.ModTime(),
			Age:         time.Since(fi.ModTime()),
		}
		if sel, ok := byFamily[partialFamily(pt.DestPath)]; ok {
			ref := sel.ref
			org, repo, rev := partialOrgRepoRev(paths.ModelsDir(), pt.DestPath)
			if ref.Org == org && ref.Repo == repo && aliases.IsCommitSHA(rev) && (!aliases.IsCommitSHA(ref.Rev) || ref.Rev == rev) {
				pt.Quant = ref.Quant
				pt.MMProj = sel.mmproj
				pt.UpdateFrom = sel.updateFrom
				pt.GGUFFile = sel.ggufFile
				pt.Companions = sel.companions
				pt.CompanionsOnly = sel.companionsOnly
				pt.JournalPath = sel.journal
			}
		}
		if bk, ok := bkByDest[pt.DestPath]; ok {
			pt.BookkeepingPath = bk
			pt.ExpectedSize = bkSizes[pt.DestPath]
		}
		out = append(out, pt)
		return nil
	})
	// Newest partials first.
	sort.Slice(out, func(i, j int) bool { return out[i].ModifiedAt.After(out[j].ModifiedAt) })
	return out, nil
}

// partialBookkeeping is the wire shape of one downloads-cache bookkeeping
// file (mirrors the frozen internal/download bookkeeping record).
type partialBookkeeping struct {
	ExpectedSHA256 string `json:"expected_sha256"`
	ExpectedSize   int64  `json:"expected_size"`
	DestPath       string `json:"dest_path"`
}

// partialBookkeepingIndex reads every bookkeeping entry of the downloads
// cache directory, keyed by its destination path (unreadable files are
// skipped — the scan is best-effort and read-only).
func (s *Service) partialBookkeepingIndex() (map[string]string, map[string]int64) {
	byDest := map[string]string{}
	sizes := map[string]int64{}
	dir := s.effPaths().DownloadsCacheDir()
	entries, err := os.ReadDir(dir)
	if err != nil {
		return byDest, sizes
	}
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		data, rerr := os.ReadFile(filepath.Join(dir, e.Name()))
		if rerr != nil {
			continue
		}
		var bk partialBookkeeping
		if json.Unmarshal(data, &bk) != nil || bk.DestPath == "" {
			continue
		}
		byDest[bk.DestPath] = filepath.Join(dir, e.Name())
		sizes[bk.DestPath] = bk.ExpectedSize
	}
	return byDest, sizes
}

func (s *Service) completedForDiscard(ctx context.Context, files []PartialTransfer) (map[string]fs.FileInfo, error) {
	paths := s.effPaths()
	org, repo, rev := partialOrgRepoRev(paths.ModelsDir(), files[0].DestPath)
	selected := make(map[string]string)
	for _, pt := range files {
		if pt.JournalPath != "" {
			selected[pt.DestPath] = pt.JournalPath
		}
	}
	return modelstore.NewManager(paths, s.Stores(), nil, nil).DiscardableMembers(ctx, org, repo, rev, selected)
}

// Recheck every selected member after confirmation, before removing any files.
// A pull may have resumed in another terminal while the picker was open.
func (s *Service) discardPartials(ctx context.Context, files []PartialTransfer, completed map[string]fs.FileInfo) error {
	active := make(map[string]bool)
	for _, tr := range s.DownloadTracker().Snapshot() {
		active[partialFamily(tr.DestPath)] = true
	}
	for _, rec := range s.ListExternalDownloads() {
		if rec.Status == download.ActivityActive {
			active[partialFamily(rec.DestPath)] = true
			for _, dest := range rec.DestPaths {
				active[partialFamily(dest)] = true
			}
		}
	}
	for _, pt := range files {
		if active[partialFamily(pt.DestPath)] {
			return fmt.Errorf("download is active, stop it before discarding files")
		}
	}
	for dest := range completed {
		if active[partialFamily(dest)] {
			return fmt.Errorf("download is active, stop it before discarding files")
		}
	}
	paths := s.effPaths()
	org, repo, rev := partialOrgRepoRev(paths.ModelsDir(), files[0].DestPath)
	if aliases.IsCommitSHA(rev) {
		lockCtx, cancel := context.WithTimeout(ctx, time.Second)
		defer cancel()
		lock, err := modelstore.NewManager(paths, s.Stores(), nil, nil).LockModel(lockCtx, org, repo, rev)
		if err != nil {
			return fmt.Errorf("cannot lock model for discard: %w", err)
		}
		defer lock.Unlock()
	}
	for _, pt := range files {
		info, err := os.Lstat(pt.PartialPath)
		if err != nil || !info.Mode().IsRegular() || info.Size() != pt.Size || !info.ModTime().Equal(pt.ModifiedAt) {
			return fmt.Errorf("%s changed, refresh and try again", filepath.Base(pt.PartialPath))
		}
	}
	if len(completed) > 0 {
		current, err := s.completedForDiscard(ctx, files)
		if err != nil {
			return err
		}
		for path, old := range completed {
			fi := current[path]
			if fi == nil || !os.SameFile(old, fi) || old.Size() != fi.Size() || !old.ModTime().Equal(fi.ModTime()) {
				return fmt.Errorf("%s changed or is in use, refresh and try again", filepath.Base(path))
			}
		}
		// Leave the resumable row intact if removing a completed member fails.
		for path := range completed {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := os.Remove(path); err != nil {
				return fmt.Errorf("discard completed member: %w", err)
			}
		}
	}
	for i, pt := range files {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := s.DiscardPartialTransfer(pt.PartialPath); err != nil {
			return fmt.Errorf("discarded %d of %d files: %w", i, len(files), err)
		}
	}
	return nil
}

// DiscardPartialTransfer deletes one staged .partial file and its resume-
// bookkeeping entry (the final destination is NEVER touched). The path must
// be a .partial file inside the model store directory.
func (s *Service) DiscardPartialTransfer(partialPath string) error {
	partialPath = filepath.Clean(partialPath)
	if !strings.HasSuffix(partialPath, ".partial") {
		return fmt.Errorf("tui: discard: %q is not a .partial file", partialPath)
	}
	modelsDir := s.effPaths().ModelsDir()
	if _, err := config.EnsureWithinRoot(modelsDir, partialPath); err != nil {
		return fmt.Errorf("tui: discard: %w", err)
	}
	if err := os.Remove(partialPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("tui: discard %s: %w", partialPath, err)
	}
	// Use the same destination key as the downloader instead of rescanning
	// the entire cache for every shard.
	dest := strings.TrimSuffix(partialPath, ".partial")
	bk := bookkeepingPathFor(s.effPaths().DownloadsCacheDir(), dest)
	if err := os.Remove(bk); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("tui: discard resume data for %s: %w", dest, err)
	}
	return nil
}

// ---------------------------------------------------------------------------
// Cross-process pull activity (CLI-started downloads).
// ---------------------------------------------------------------------------

// activityRecordRetention bounds how long terminal journal records (and
// dead active records) are kept for the Downloads tab's recent history.
const activityRecordRetention = 7 * 24 * time.Hour

// Preserve the manifest for as long as a download can be resumed or discarded.
func expiredActivity(rec download.ActivityRecord, cutoff time.Time) bool {
	if !rec.UpdatedAt.Before(cutoff) {
		return false
	}
	if rec.Status != download.ActivityComplete {
		for _, dest := range rec.DestPaths {
			if _, err := os.Lstat(dest + ".partial"); err == nil {
				return false
			}
		}
		if rec.DestPath != "" {
			if _, err := os.Lstat(rec.DestPath + ".partial"); err == nil {
				return false
			}
		}
	}
	return true
}

// ListExternalDownloads returns the pull-activity journal records written
// by model pulls in OTHER processes (CLI `llmmgr pull` / `run`), plus this
// process's own terminal records (the tab deduplicates against its live
// jobs and in-memory history). Active records are included only while
// their writing process is verifiably alive (PID + process start time — a
// recycled PID never counts); a dead active record is an interrupted pull
// whose .partial row already represents it. Terminal records are kept for
// activityRecordRetention (older files are pruned best-effort). Newest
// activity first.
func (s *Service) ListExternalDownloads() []download.ActivityRecord {
	dir := download.ActivityDir(s.effPaths().CacheHome())
	if dir == "" {
		return nil
	}
	recs, err := download.ListActivityRecords(dir)
	if err != nil {
		return nil
	}
	cutoff := time.Now().Add(-activityRecordRetention)
	out := make([]download.ActivityRecord, 0, len(recs))
	for _, rec := range recs {
		switch rec.Status {
		case download.ActivityActive:
			if activityAlive(rec) {
				out = append(out, rec)
			} else if expiredActivity(rec, cutoff) && rec.Path != "" {
				_ = os.Remove(rec.Path)
			}
		case download.ActivityComplete, download.ActivityFailed, download.ActivityStopped:
			if expiredActivity(rec, cutoff) {
				if rec.Path != "" {
					_ = os.Remove(rec.Path)
				}
				continue
			}
			// The partial row represents a stopped pull. Older journals
			// stored cancellations as failed with a wrapped context error.
			if rec.Status == download.ActivityStopped || (rec.Status == download.ActivityFailed &&
				(rec.Err == context.Canceled.Error() || strings.HasSuffix(rec.Err, ": "+context.Canceled.Error()))) {
				continue
			}
			out = append(out, rec)
		}
	}
	return out
}

// activityAlive reports whether the process that wrote rec is still the
// same live process (PID + start time verified via /proc). Records
// without a start time fall back to a recency check on UpdatedAt.
func activityAlive(rec download.ActivityRecord) bool {
	if rec.ProcStartTime == 0 {
		return time.Since(rec.UpdatedAt) < 30*time.Second
	}
	st, err := store.ReadProcStartTime(rec.PID)
	if err != nil {
		return false
	}
	return st == rec.ProcStartTime
}

// bookkeepingPathFor mirrors the frozen internal/download bookkeeping file
// naming (SHA-256 of the cleaned destination path) — used by tests and any
// caller that needs the exact entry path of one destination.
func bookkeepingPathFor(dir, dest string) string {
	sum := sha256.Sum256([]byte(dest))
	return filepath.Join(dir, hex.EncodeToString(sum[:])+".json")
}
