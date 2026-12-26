package modelstore

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/store"
)

// PullPhase identifies a stage of the pull transaction (PullProgress.Phase).
type PullPhase string

const (
	// PullPhaseResolving marks reference resolution (alias expansion, commit
	// pinning, tree enumeration).
	PullPhaseResolving PullPhase = "resolving"
	// PullPhaseProbing marks resolution of missing trusted size/digest
	// metadata for a remote member (Hub probe).
	PullPhaseProbing PullPhase = "probing"
	// PullPhaseChecking marks the on-disk completeness check of one member
	// (idempotent re-pull and interrupted-pull recovery).
	PullPhaseChecking PullPhase = "checking"
	// PullPhaseReused marks a member file already on disk whose size and
	// SHA-256 match the expected identity: it is kept, not re-downloaded.
	PullPhaseReused PullPhase = "reused"
	// PullPhaseDownloading marks streaming progress of one member download.
	PullPhaseDownloading PullPhase = "downloading"
	// PullPhaseVerifying marks the full-file SHA-256 verification pass.
	PullPhaseVerifying PullPhase = "verifying"
	// PullPhaseParsingGGUF marks the bounded GGUF header parse and shard
	// consistency check (pull step 5).
	PullPhaseParsingGGUF PullPhase = "parse-gguf"
	// PullPhaseParsingSnapshot marks the safetensors snapshot validation
	// (config.json parse, shard index cross-check, per-shard header
	// validation) before publication (pull step 5, workstream 3A).
	PullPhaseParsingSnapshot PullPhase = "parse-safetensors"
	// PullPhaseCommitting marks the atomic modelInventory.json commit.
	PullPhaseCommitting PullPhase = "committing"
	// PullPhaseComplete marks successful publication of the complete set.
	PullPhaseComplete PullPhase = "complete"
)

// PullProgress is one pull progress notification (aggregate and per-file).
type PullProgress struct {
	// MMProj is known as soon as the plan resolves, even if its transfer is queued.
	MMProj string
	// Phase is the current pull stage.
	Phase PullPhase
	// RelativePath is the member relative path, or "" for set-level events.
	RelativePath string
	// DestPath is the on-disk destination of RelativePath ("" until the
	// plan is resolved; set-level events carry "").
	DestPath string
	// CanonicalRef is the resolved canonical reference ("" until the plan
	// is resolved).
	CanonicalRef string
	// BytesTransferred is the bytes now held by the member's .partial file.
	BytesTransferred int64
	// ResumedFrom is the byte offset the current attempt resumed from.
	ResumedFrom int64
	// TotalBytes is the expected total size, or 0 when unknown.
	TotalBytes int64
	// SetBytesTransferred includes reused files and resumed prefixes across
	// all members. SetTotalBytes is zero until every size is known.
	SetBytesTransferred int64
	SetTotalBytes       int64
	// MembersDone is the number of members fully on disk and verified.
	MembersDone int
	// MembersTotal is the total number of members in the plan.
	MembersTotal int
}

// OverallPhase keeps individual workers from reporting a completed model while
// other files are still downloading.
func (p PullProgress) OverallPhase() PullPhase {
	if p.RelativePath != "" && p.MembersTotal > 0 {
		switch p.Phase {
		case PullPhaseReused:
			return PullPhaseChecking
		case PullPhaseProbing, PullPhaseDownloading, PullPhaseVerifying, PullPhaseComplete:
			if p.SetTotalBytes > 0 && p.SetBytesTransferred == p.SetTotalBytes {
				return PullPhaseVerifying
			}
			return PullPhaseDownloading
		}
	}
	return p.Phase
}

// withSetProgress is called after metadata probes. pullRevision serializes
// callbacks from parallel workers. Each file reports an absolute offset,
// including any resumed prefix, so replace its previous contribution.
func withSetProgress(members []aliases.PlannedMember, emit func(PullProgress)) func(PullProgress) {
	var total, held int64
	for _, member := range members {
		if member.ExpectedSize <= 0 {
			total = 0
			break
		}
		total += member.ExpectedSize
	}
	offsets := make(map[string]int64, len(members))
	return func(p PullProgress) {
		if p.RelativePath != "" {
			offset := p.BytesTransferred
			if p.Phase == PullPhaseProbing {
				offset = p.ResumedFrom
			}
			held += offset - offsets[p.RelativePath]
			offsets[p.RelativePath] = offset
		}
		p.SetBytesTransferred = held
		// Cross-repository reuse verifies a whole set without individual
		// downloads. Its completion still accounts for every member.
		if p.Phase == PullPhaseComplete && p.RelativePath == "" && p.MembersDone == len(members) && total > 0 {
			p.SetBytesTransferred = total
		}
		p.SetTotalBytes = total
		emit(p)
	}
}

// PullOptions controls one pull.
type PullOptions struct {
	Preview        *aliases.PullPreview
	Companions     []string
	CompanionsOnly bool
	// GGUFFile selects a specific weight set when a quant is shared.
	GGUFFile string
	// UpdateFrom is the original set digest for the activity journal only.
	UpdateFrom string
	// Quant is an explicit CLI quantization override (merged with the
	// reference/alias quant by 1C; conflicting values are rejected there).
	Quant string
	// IncludeVision requests the vision projector (mmproj) member.
	IncludeVision bool
	// MMProjSelector disambiguates when the repository has more than one
	// projector (exact repo path or unique substring of the basename).
	MMProjSelector string
	// Refresh forces the full pipeline even when a pinned-commit reference
	// could be reused offline (ARCHITECTURE.md §2: "refreshing a moving
	// reference is explicit via pull"). Without it, a fully verified pinned
	// set already on disk is reused without any Hub access.
	Refresh bool
	// Label is the optional human-readable transfer label recorded in the
	// download tracker (additive: it never influences resolution, resume or
	// verification; empty derives the label from the member file name).
	Label string
	// OnProgress, when non-nil, receives aggregate and per-file progress.
	OnProgress func(PullProgress)
}

// PreviewPull discovers optional downloads before a user-initiated pull.
// Keep offline reuse available when the pinned set is already installed.
func (m *Manager) PreviewPull(ctx context.Context, input string, opts PullOptions) (*aliases.PullPreview, error) {
	if m.resolver == nil {
		return nil, nil
	}
	if !opts.Refresh && !opts.CompanionsOnly {
		if _, ok, err := m.findPinnedSet(ctx, input, opts); err != nil || ok {
			return nil, err
		}
	}
	return m.resolver.PreviewPull(ctx, input, opts.Quant)
}

// Pull performs the full 6-step pull transaction (ARCHITECTURE.md §3) for a
// user reference (alias name or "hf:<org>/<repo>[:<quant>][@<rev>]") and
// publishes the complete model file set into modelInventory.json.
//
// Steps:
//
//  1. Resolve the reference via 1C into a MemberPlan with a pinned commit;
//     validate every member destination inside the model directory.
//  2. Resolve missing trusted size/SHA-256 metadata via 1D ProbeMetadata;
//     fail with ErrMissingTrustedDigest when a remote weight/mmproj member
//     still lacks a trusted 64-hex SHA-256. The single exception (workstream
//     3A): small safetensors config/tokenizer members (< 16 MiB) served as
//     plain Git blobs — their actual SHA-256 is computed and recorded after
//     download instead. Weight members NEVER relax this rule.
//  3. Check existing files on disk (idempotent re-pull AND interrupted-pull
//     recovery): a member whose size + SHA-256 match is kept; a corrupt or
//     mismatched member is removed and re-downloaded.
//  4. Download missing members via 1D (RequireSHA256, downloads cache
//     bookkeeping), emitting aggregate and per-file progress.
//  5. Validate the set content BEFORE touching the inventory: GGUF sets
//     parse GGUF headers via 1E (shard consistency for "model" members,
//     valid header for "mmproj"); safetensors sets (workstream 3A) parse
//     config.json, cross-check the shard index against the downloaded
//     files and validate every .safetensors shard header.
//  6. Compute the canonical set digest (1A ComputeSetDigest) and commit the
//     complete set atomically into modelInventory.json.
//
// The per-model flock is held for filesystem mutations and released on
// every exit path; the modelInventory store lock is only held for the short
// read/commit transactions — never across Hub queries, downloads or hashing.
//
// With CompanionsOnly, Pull returns the source and pinned revision only.
// No model digest is created and the inventory is unchanged.
//
// Pull is the journaling wrapper around pullInternal: it records one
// cross-process activity-journal entry (internal/download) for the whole
// invocation — updated from every progress event, finalized with the
// terminal outcome — so a TUI in another process can list CLI-started
// pulls as live downloads and keep their completions as recent history.
// Journaling is best-effort and never influences the pull itself.
func (m *Manager) Pull(ctx context.Context, input string, opts PullOptions) (store.ModelSet, error) {
	var rec *download.ActivityWriter
	if strings.TrimSpace(input) != "" {
		var procStart uint64
		if st, serr := store.ReadProcStartTime(os.Getpid()); serr == nil {
			procStart = st
		}
		if w, werr := download.NewActivityWriter(
			download.ActivityDir(m.paths.CacheHome()),
			input, opts.Label, os.Getpid(), procStart); werr == nil {
			rec = w
		}
	}
	if rec != nil {
		orig := opts.OnProgress
		opts.OnProgress = func(p PullProgress) {
			rec.Update(download.ActivityUpdate{
				CanonicalRef:   p.CanonicalRef,
				Downloaded:     p.Phase == PullPhaseComplete && p.RelativePath != "",
				UpdateFrom:     opts.UpdateFrom,
				GGUFFile:       opts.GGUFFile,
				Companions:     opts.Companions,
				CompanionsOnly: opts.CompanionsOnly,
				MMProj:         p.MMProj,
				Phase:          string(p.OverallPhase()),
				Detail:         p.RelativePath,
				DestPath:       p.DestPath,
				BytesDone:      p.SetBytesTransferred,
				TotalBytes:     p.SetTotalBytes,
				ResumedFrom:    p.ResumedFrom,
				MembersDone:    p.MembersDone,
				MembersTotal:   p.MembersTotal,
			})
			if orig != nil {
				orig(p)
			}
		}
	}
	set, err := m.pullInternal(ctx, input, opts)
	if rec != nil {
		if errors.Is(err, context.Canceled) {
			rec.Finalize(download.ActivityStopped, "", nil)
		} else if err != nil {
			rec.Finalize(download.ActivityFailed, "", err)
		} else {
			rec.Finalize(download.ActivityComplete, pullActivityDisplay(set), nil)
		}
	}
	return set, err
}

// pullActivityDisplay renders the published-set identity recorded in the
// activity journal on completion ("<org>/<repo>@<short-rev>").
func pullActivityDisplay(set store.ModelSet) string {
	if set.Org != "" && set.Repo != "" {
		d := set.Org + "/" + set.Repo
		if rev := set.Revision; rev != "" {
			if len(rev) > 12 {
				rev = rev[:12]
			}
			d += "@" + rev
		}
		return d
	}
	return set.Source
}

func (m *Manager) pullInternal(ctx context.Context, input string, opts PullOptions) (store.ModelSet, error) {
	if strings.TrimSpace(input) == "" {
		return store.ModelSet{}, errors.New("modelstore: pull: input reference must not be empty")
	}
	// Enrichment captured for progress events once the plan is resolved
	// (canonical ref + per-member destination paths).
	var destByRel map[string]string
	var canonicalRef, mmproj string
	emit := func(p PullProgress) {
		if p.RelativePath != "" && destByRel != nil {
			p.DestPath = destByRel[p.RelativePath]
		}
		if canonicalRef != "" {
			p.CanonicalRef = canonicalRef
			p.MMProj = mmproj
		}
		if opts.OnProgress != nil {
			opts.OnProgress(p)
		}
	}

	// Offline fast path: a pinned 40-hex commit reference whose set is
	// already published and fully verified on disk is reused without any
	// Hub access (ARCHITECTURE.md §2). Refresh forces the full pipeline.
	if !opts.Refresh && len(opts.Companions) == 0 && !opts.CompanionsOnly {
		set, ok, err := m.reusePinnedSet(ctx, input, opts)
		if err != nil {
			return store.ModelSet{}, err
		}
		if ok {
			return set, nil
		}
	}

	if m.resolver == nil {
		return store.ModelSet{}, errors.New("modelstore: pull requires an alias resolver (offline-only manager)")
	}
	if m.download == nil {
		return store.ModelSet{}, errors.New("modelstore: pull requires a download client (offline-only manager)")
	}

	// Step 1: resolve the reference (Hub queries; no locks held).
	emit(PullProgress{Phase: PullPhaseResolving})
	plan, err := m.resolver.Resolve(ctx, input, opts.Quant, aliases.PlanOptions{
		Preview:        opts.Preview,
		Companions:     opts.Companions,
		CompanionsOnly: opts.CompanionsOnly,
		GGUFFile:       opts.GGUFFile,
		IncludeVision:  opts.IncludeVision,
		MMProjSelector: opts.MMProjSelector,
	})
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %w", input, err)
	}
	canonicalRef = plan.CanonicalRef

	// Validate every member destination inside the model directory
	// (traversal, absolute paths, escaping symlinks, duplicates rejected).
	modelDir, err := m.paths.ModelDir(plan.Org, plan.Repo, plan.ResolvedCommit)
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: model dir: %w", input, err)
	}
	dests := make([]string, len(plan.Members))
	seenDest := make(map[string]bool, len(plan.Members))
	for i, mem := range plan.Members {
		if mem.Role != aliases.RoleModel && mem.Role != aliases.RoleMMProj &&
			mem.Role != aliases.RoleCompanion && mem.Role != aliases.RoleConfig && mem.Role != aliases.RoleTokenizer {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: member %q has role %q, want model|mmproj|companion|config|tokenizer",
				input, mem.RelativePath, mem.Role)
		}
		dest, derr := config.SafeJoin(modelDir, strings.Split(mem.RelativePath, "/")...)
		if derr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: member %q: %w", input, mem.RelativePath, derr)
		}
		if seenDest[dest] {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: duplicate member destination %q", input, mem.RelativePath)
		}
		seenDest[dest] = true
		dests[i] = dest
	}

	destByRel = make(map[string]string, len(plan.Members))
	for i, mem := range plan.Members {
		destByRel[mem.RelativePath] = dests[i]
		if mem.Role == aliases.RoleMMProj {
			mmproj = mem.RelativePath
		}
	}

	// Step 2: resolve missing trusted metadata via 1D probe (Hub queries;
	// no locks held). A Git object ID or generic ETag is never a SHA-256.
	// When multiple members require probing, run bounded concurrent probes
	// capped by m.concurrency().
	var probeIdx []int
	for i, mem := range plan.Members {
		if !isSHA256Hex(mem.ExpectedSHA256) || mem.ExpectedSize <= 0 {
			probeIdx = append(probeIdx, i)
		}
	}
	if len(probeIdx) > 0 {
		if err := m.probeMissingMetadata(ctx, input, &plan, probeIdx, emit); err != nil {
			return store.ModelSet{}, err
		}
	}

	return m.pullPlanned(ctx, input, plan, dests, withSetProgress(plan.Members, emit), opts.Label)
}

func (m *Manager) probeMissingMetadata(ctx context.Context, input string, plan *aliases.MemberPlan, indices []int, emit func(PullProgress)) error {
	workers := m.concurrency()
	if workers > len(indices) {
		workers = len(indices)
	}
	probeCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	var (
		mu       sync.Mutex
		firstErr error
		emitMu   sync.Mutex
	)
	jobs := make(chan int, len(indices))
	for _, idx := range indices {
		jobs <- idx
	}
	close(jobs)

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if probeCtx.Err() != nil {
					return
				}
				mem := plan.Members[i]
				needsSHA := !isSHA256Hex(mem.ExpectedSHA256)
				needsSize := mem.ExpectedSize <= 0
				emitMu.Lock()
				emit(PullProgress{Phase: PullPhaseProbing, RelativePath: mem.RelativePath})
				emitMu.Unlock()

				meta, perr := m.download.ProbeMetadata(probeCtx, mem.ResolveURL)
				if perr != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("modelstore: pull %q: probe %q: %w", input, mem.RelativePath, perr)
						cancel()
					}
					mu.Unlock()
					return
				}
				if needsSHA && isSHA256Hex(meta.SHA256) {
					mem.ExpectedSHA256 = meta.SHA256
				}
				if needsSize && meta.Size >= 0 {
					mem.ExpectedSize = meta.Size
				}
				if !isSHA256Hex(mem.ExpectedSHA256) && !plainBlobMember(*plan, mem) {
					mu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf(
							"%w: member %q of %s/%s@%s has no trusted 64-hex SHA-256 (a Git object ID or generic ETag is not a SHA-256)",
							ErrMissingTrustedDigest, mem.RelativePath, plan.Org, plan.Repo, plan.ResolvedCommit)
						cancel()
					}
					mu.Unlock()
					return
				}
				plan.Members[i] = mem
			}
		}()
	}
	wg.Wait()
	return firstErr
}

// Each verified member keeps the file identity observed at verification.
// Reused files participate in the publication check but never in cleanup.
type pullMemberState struct {
	sha256     string
	size       int64
	verified   os.FileInfo
	downloaded bool
}

// pullRevision runs transaction steps 3–6 under the per-model flock.
// A different owner is a candidate only. pullPlanned verifies it after
// both locks have been released.
func (m *Manager) pullRevision(ctx context.Context, input string, plan aliases.MemberPlan, dests []string, emit func(PullProgress), label string) (store.ModelSet, error) {
	// Step 1 (cont.): acquire the per-model flock; released on EVERY exit
	// path. It serializes Pull/Remove mutations of shared members.
	lock, err := acquireModelLock(ctx, m.paths.LocksDir(), ModelLockKey(plan.Org, plan.Repo, plan.ResolvedCommit))
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %w", input, err)
	}
	defer lock.Unlock()

	// Recheck directory identities under the lock after metadata probes.
	base, err := managedDirectory(m.paths.ModelsDir(), filepath.Join(plan.Org, plan.Repo, plan.ResolvedCommit))
	if err != nil {
		return store.ModelSet{}, err
	}
	for i, mem := range plan.Members {
		dest, err := managedMemberPath(base, mem.RelativePath)
		if err != nil {
			return store.ModelSet{}, err
		}
		if dest != dests[i] {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: destination changed for %q", input, mem.RelativePath)
		}
	}
	total := len(plan.Members)

	// Step 3: check existing files on disk — idempotent re-pull AND
	// recovery after an interrupted pull. Valid members are kept (no
	// download); corrupt/mismatched members are removed and queued for
	// download.
	states := make(map[string]pullMemberState, total)
	done := 0
	var missing []int
	var missingBytes int64
	for i, mem := range plan.Members {
		dest := dests[i]
		emit(PullProgress{Phase: PullPhaseChecking, RelativePath: mem.RelativePath, MembersDone: done, MembersTotal: total})
		if fi, lerr := os.Lstat(dest); lerr == nil {
			if fi.Mode().IsRegular() {
				sha, size, herr := hashFileCtx(ctx, dest)
				if herr != nil {
					return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: hash existing %q: %w", input, mem.RelativePath, herr)
				}
				if size == mem.ExpectedSize && sha == mem.ExpectedSHA256 {
					// Existing file matches the expected identity: keep it.
					states[mem.RelativePath] = pullMemberState{sha256: sha, size: size, verified: fi}
					done++
					emit(PullProgress{
						Phase:            PullPhaseReused,
						RelativePath:     mem.RelativePath,
						BytesTransferred: size,
						TotalBytes:       mem.ExpectedSize,
						MembersDone:      done,
						MembersTotal:     total,
					})
					continue
				}
				if plainBlobMember(plan, mem) && size == mem.ExpectedSize {
					// A plain Git blob with no trusted digest anywhere: keep
					// the file when its size matches; the recorded SHA-256
					// is recomputed here and structured files are revalidated
					// in step 5 before publication.
					states[mem.RelativePath] = pullMemberState{sha256: sha, size: size, verified: fi}
					done++
					emit(PullProgress{
						Phase:            PullPhaseReused,
						RelativePath:     mem.RelativePath,
						BytesTransferred: size,
						TotalBytes:       mem.ExpectedSize,
						MembersDone:      done,
						MembersTotal:     total,
					})
					continue
				}
				// Corrupt or mismatched: remove and re-download.
				if rerr := os.Remove(dest); rerr != nil {
					return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: remove corrupt %q: %w", input, mem.RelativePath, rerr)
				}
			} else if fi.Mode()&os.ModeSymlink != 0 {
				// A stale symlink at a managed path is garbage: replace it.
				if rerr := os.Remove(dest); rerr != nil {
					return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: remove stale symlink %q: %w", input, mem.RelativePath, rerr)
				}
			} else {
				return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %q exists and is not a regular file or symlink", input, mem.RelativePath)
			}
		} else if !errors.Is(lerr, os.ErrNotExist) {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: stat %q: %w", input, mem.RelativePath, lerr)
		}

		if derr := os.MkdirAll(filepath.Dir(dest), 0o755); derr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: create dir for %q: %w", input, mem.RelativePath, derr)
		}
		missing = append(missing, i)
		if mem.ExpectedSize > 0 {
			rem := mem.ExpectedSize
			if pfi, perr := os.Lstat(dest + ".partial"); perr == nil && pfi.Mode().IsRegular() && pfi.Size() > 0 && pfi.Size() <= rem {
				rem -= pfi.Size()
			}
			missingBytes += rem
		}
	}

	// Step 4: download missing members (1D, verified, resumable) with
	// bounded concurrency honored from config.Download.Concurrent. When
	// multiple shards are queued, check aggregate free space up front so
	// concurrent workers cannot collectively overcommit the filesystem.
	if len(missing) > 0 {
		if len(missing) > 1 && missingBytes > 0 {
			if serr := download.CheckDiskSpace(dests[missing[0]], missingBytes); serr != nil {
				return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %w", input, serr)
			}
		}
		workers := m.concurrency()
		if workers > len(missing) {
			workers = len(missing)
		}
		dlCtx, cancelDL := context.WithCancel(ctx)
		defer cancelDL()

		var (
			mu       sync.Mutex
			firstErr error
		)
		jobs := make(chan int, len(missing))
		for _, idx := range missing {
			jobs <- idx
		}
		close(jobs)

		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range jobs {
					if dlCtx.Err() != nil {
						return
					}
					mem := plan.Members[i]
					dest := dests[i]
					var (
						res  download.Result
						derr error
					)
					if len(mem.InlineBytes) > 0 {
						res, derr = writeInlineMember(dest, mem.InlineBytes, mem.ExpectedSHA256)
					} else {
						requireSHA := true
						if plainBlobMember(plan, mem) && mem.ExpectedSHA256 == "" {
							requireSHA = false
						}
						res, derr = m.download.Download(dlCtx, download.Request{
							URLs:           []string{mem.ResolveURL},
							DestPath:       dest,
							BookkeepingDir: m.paths.DownloadsCacheDir(),
							ExpectedSHA256: mem.ExpectedSHA256,
							ExpectedSize:   mem.ExpectedSize,
							RequireSHA256:  requireSHA,
							Label:          label,
							OnProgress: func(ev download.ProgressEvent) {
								mu.Lock()
								curDone := done
								emit(PullProgress{
									Phase:            mapPullPhase(ev.Phase),
									RelativePath:     mem.RelativePath,
									BytesTransferred: ev.BytesTransferred,
									ResumedFrom:      ev.ResumedFrom,
									TotalBytes:       ev.TotalBytes,
									MembersDone:      curDone,
									MembersTotal:     total,
								})
								mu.Unlock()
							},
						})
					}
					if derr != nil {
						mu.Lock()
						if firstErr == nil {
							firstErr = fmt.Errorf("modelstore: pull %q: download %q: %w", input, mem.RelativePath, derr)
							cancelDL()
						}
						mu.Unlock()
						return
					}
					mu.Lock()
					states[mem.RelativePath] = pullMemberState{
						sha256: res.SHA256, size: res.Size, verified: res.PromotedFile, downloaded: true,
					}
					done++
					emit(PullProgress{
						Phase:            PullPhaseComplete,
						RelativePath:     mem.RelativePath,
						BytesTransferred: res.Size,
						ResumedFrom:      res.ResumedFrom,
						TotalBytes:       mem.ExpectedSize,
						MembersDone:      done,
						MembersTotal:     total,
					})
					mu.Unlock()
				}
			}()
		}
		wg.Wait()
		if firstErr != nil {
			return store.ModelSet{}, firstErr
		}
	}

	// Step 5: format-specific content validation BEFORE touching
	// modelInventory.json. GGUF: shard consistency + header parse (1E).
	// Safetensors (workstream 3A): config.json parse, shard index
	// cross-check and per-shard header validation.
	var metadata store.GGUFMetadata
	if plan.Format == aliases.FormatSafetensors {
		emit(PullProgress{Phase: PullPhaseParsingSnapshot, MembersDone: done, MembersTotal: total})
		md, verr := m.validateSafetensorsSet(input, plan, dests)
		if verr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: safetensors verification failed: %w", input, verr)
		}
		metadata = md
	} else {
		emit(PullProgress{Phase: PullPhaseParsingGGUF, MembersDone: done, MembersTotal: total})
		var modelPaths []string
		for i, mem := range plan.Members {
			if mem.Role == aliases.RoleModel {
				modelPaths = append(modelPaths, dests[i])
			}
		}
		for i, mem := range plan.Members {
			if mem.Role != aliases.RoleMMProj && mem.Role != aliases.RoleCompanion {
				continue
			}
			if mem.Role == aliases.RoleCompanion && aliases.SupportFileKind(mem.RelativePath) != "" {
				continue
			}
			if _, perr := gguf.ParseFile(dests[i]); perr != nil {
				return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %s %q: %w", input, mem.Role, mem.RelativePath, perr)
			}
		}
		if len(modelPaths) == 0 {
			// Standalone companion repositories have no runnable set to publish.
			emit(PullProgress{Phase: PullPhaseComplete, MembersDone: done, MembersTotal: total})
			return store.ModelSet{Source: plan.CanonicalRef, Org: plan.Org, Repo: plan.Repo, Revision: plan.ResolvedCommit}, nil
		}
		shardInfo, gerr := gguf.VerifyShardFiles(modelPaths)
		if gerr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: GGUF verification failed: %w", input, gerr)
		}
		metadata = shardInfo.Primary.ToStoreMetadata()
	}

	// Step 6: build the canonical member records, compute the set digest
	// with 1A ComputeSetDigest (never re-derived) and commit atomically.
	members := make([]store.FileMember, 0, total)
	for _, mem := range plan.Members {
		// Optional downloads can be shared by many quants. Adding one must
		// not change the catalog identity or pass it to an engine as weights.
		if mem.Role == aliases.RoleCompanion {
			continue
		}
		state := states[mem.RelativePath]
		members = append(members, store.FileMember{
			Role:         mem.Role,
			RelativePath: mem.RelativePath,
			Size:         state.size,
			SHA256:       state.sha256,
		})
	}
	setDigest, derr := store.ComputeSetDigest(members)
	if derr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %w", input, derr)
	}
	now := nowRFC3339()
	set := store.ModelSet{
		SetDigest:      setDigest,
		Source:         plan.CanonicalRef,
		Org:            plan.Org,
		Repo:           plan.Repo,
		Revision:       plan.ResolvedCommit,
		Quant:          plan.Quant,
		Format:         plan.Format,
		Origin:         store.OriginHub,
		BaseDir:        filepath.Join("models", plan.Org, plan.Repo, plan.ResolvedCommit),
		Members:        members,
		Metadata:       metadata,
		Aliases:        recordedAliases(plan.InputSpelling, plan.CanonicalRef),
		VerifiedOrigin: VerifiedOriginHubAPI,
		CreatedAt:      now,
		LastUsedAt:     now,
	}

	publication, err := m.lockPublication(ctx, setDigest)
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: lock publication: %w", input, err)
	}
	defer publication.Unlock()

	// Short store transactions only: read, then commit (or no-op when the
	// identical set is already published — idempotent re-pull).
	doc, rerr := m.stores.ModelInventory().Read(ctx)
	if rerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: read inventory: %w", input, rerr)
	}
	existing, published := doc.Sets[setDigest]
	if published && existing.BaseDir != set.BaseDir {
		if err := m.discardDuplicate(ctx, set, states); err != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: clean up duplicate: %w", input, err)
		}
		return existing, nil
	}
	if !published {
		emit(PullProgress{Phase: PullPhaseCommitting, MembersDone: done, MembersTotal: total})
	}
	// Recheck after parsing, lock waits and progress callbacks, including
	// repairs of a set already owned by this revision.
	if err := m.checkPullFiles(ctx, set, states); err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: %w", input, err)
	}
	if published {
		return existing, nil
	}
	if uerr := m.stores.ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		d.Sets[setDigest] = set
		return nil
	}); uerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: pull %q: commit inventory: %w", input, uerr)
	}
	emit(PullProgress{Phase: PullPhaseComplete, MembersDone: done, MembersTotal: total})
	return set, nil
}

// reusePinnedSet implements the offline fast path: when the input is a
// canonical reference pinned to a 40-hex commit and exactly one published
// set matches that identity with every member file verified on disk, the
// set is reused without any Hub access.
func (m *Manager) reusePinnedSet(ctx context.Context, input string, opts PullOptions) (store.ModelSet, bool, error) {
	match, ok, err := m.findPinnedSet(ctx, input, opts)
	if !ok || err != nil {
		return store.ModelSet{}, false, err
	}
	// A pull or removal may have completed while waiting. Only trust a
	// fresh lookup under the same pinned repository and revision lock.
	lock, err := m.LockModel(ctx, match.Org, match.Repo, match.Revision)
	if err != nil {
		return store.ModelSet{}, false, err
	}
	defer lock.Unlock()
	match, ok, err = m.findPinnedSet(ctx, input, opts)
	if !ok || err != nil {
		return store.ModelSet{}, false, err
	}
	absBase, berr := m.baseDirFor(match)
	if berr != nil {
		return store.ModelSet{}, false, berr
	}
	for _, mem := range match.Members {
		path, fi, err := statManagedFile(absBase, mem.RelativePath)
		if errors.Is(err, config.ErrPathEscape) {
			return store.ModelSet{}, false, err
		}
		if err != nil || !fi.Mode().IsRegular() || fi.Size() != mem.Size {
			return store.ModelSet{}, false, nil
		}
		sha, size, herr := hashFileCtx(ctx, path)
		if ctx.Err() != nil {
			return store.ModelSet{}, false, ctx.Err()
		}
		if herr != nil || sha != mem.SHA256 || size != mem.Size {
			return store.ModelSet{}, false, nil
		}
	}
	return match, true, nil
}

// findPinnedSet checks inventory identity only. The pull itself hashes
// the files once, after the interactive preview.
func (m *Manager) findPinnedSet(ctx context.Context, input string, opts PullOptions) (store.ModelSet, bool, error) {
	expanded, err := aliases.Expand(input, nil, opts.Quant)
	ref := expanded.Ref
	if err != nil || !aliases.IsCommitSHA(ref.Rev) {
		return store.ModelSet{}, false, nil
	}
	doc, rerr := m.stores.ModelInventory().Read(ctx)
	if rerr != nil {
		return store.ModelSet{}, false, rerr
	}
	var match store.ModelSet
	found := false
	for _, s := range doc.Sets {
		if s.Origin != store.OriginHub || s.Org != ref.Org || s.Repo != ref.Repo || s.Revision != ref.Rev {
			continue
		}
		if ref.Quant != "" && !strings.EqualFold(s.Quant, ref.Quant) {
			continue
		}
		projector := ""
		matchesFile := opts.GGUFFile == ""
		for _, mem := range s.Members {
			if mem.Role == aliases.RoleModel && s.Format == aliases.FormatGGUF && mem.RelativePath == opts.GGUFFile {
				matchesFile = true
			}
			if mem.Role == aliases.RoleMMProj {
				projector = mem.RelativePath
			}
		}
		if !matchesFile || (projector != "") != opts.IncludeVision {
			continue
		}
		if sel := opts.MMProjSelector; opts.IncludeVision && sel != "" && projector != sel {
			// A saved path must not reuse a different projector with the same basename.
			if strings.HasSuffix(strings.ToLower(sel), ".gguf") ||
				!strings.Contains(strings.ToLower(filepath.Base(projector)), strings.ToLower(sel)) {
				continue
			}
		}
		if found {
			return store.ModelSet{}, false, nil // ambiguous: run the full pipeline
		}
		match, found = s, true
	}
	if !found {
		return store.ModelSet{}, false, nil
	}
	return match, true, nil
}

// recordedAliases records the user's input spelling when it differs from
// the expanded canonical reference (ARCHITECTURE.md §2: "Record the resolved
// set identity separately from the user's input spelling").
func recordedAliases(inputSpelling, canonicalRef string) []string {
	if inputSpelling == "" || inputSpelling == canonicalRef {
		return nil
	}
	return []string{inputSpelling}
}

// writeInlineMember atomically writes already-fetched, digest-verified small
// support bytes (e.g. Git-blob config.json/params/template) without a second
// HTTP fetch.
func writeInlineMember(dest string, data []byte, expectedSHA256 string) (download.Result, error) {
	got := fmt.Sprintf("%x", sha256.Sum256(data))
	if expectedSHA256 != "" && got != expectedSHA256 {
		return download.Result{}, fmt.Errorf("inline digest mismatch: expected %s, got %s", expectedSHA256, got)
	}
	if err := config.WriteFileAtomic("modelstore", dest, data); err != nil {
		return download.Result{}, err
	}
	return download.Result{DestPath: dest, SHA256: got, Size: int64(len(data))}, nil
}

// mapPullPhase maps a 1D transfer phase onto a pull phase.
func mapPullPhase(p download.Phase) PullPhase {
	switch p {
	case download.PhaseProbing:
		return PullPhaseProbing
	case download.PhaseDownloading:
		return PullPhaseDownloading
	case download.PhaseVerifying:
		return PullPhaseVerifying
	case download.PhaseComplete:
		return PullPhaseComplete
	default:
		return PullPhase(p)
	}
}
