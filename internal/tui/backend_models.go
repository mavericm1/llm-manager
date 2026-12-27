package tui

// Model acquisition & inspection and Hugging Face hub operations for the
// TUI: the exact command logic of llmmgr pull / import / list / inspect /
// rm / search / quants, composed from the frozen internal packages.

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

// nowRFC3339 returns the current UTC time in RFC3339 form (store timestamps).
func nowRFC3339() string { return time.Now().UTC().Format(time.RFC3339) }

// PullOpts controls one PullModel call.
type PullOpts struct {
	preview        *aliases.PullPreview
	offered        bool
	Companions     []string
	CompanionsOnly bool
	GGUFFile       string
	update         *ModelUpdateReport
	Quant          string
	IncludeVision  bool
	MMProj         string
	Refresh        bool
	// Label is the human-readable transfer label recorded in the shared
	// download tracker (the Downloads tab matches pull jobs on it).
	Label      string
	OnProgress func(modelstore.PullProgress)
}

// ListModels returns every locally published model set.
func (s *Service) ListModels(ctx context.Context) ([]store.ModelSet, error) {
	models, err := s.ModelManager()
	if err != nil {
		return nil, err
	}
	return models.List(ctx)
}

// InspectModel returns the full inspection report of one model query.
func (s *Service) InspectModel(ctx context.Context, query string) (modelstore.InspectReport, error) {
	models, err := s.ModelManager()
	if err != nil {
		return modelstore.InspectReport{}, err
	}
	return models.Inspect(ctx, query)
}

// PullModel downloads one model reference (alias or hf: ref) with live
// progress.
func (s *Service) PullModel(ctx context.Context, ref string, opts PullOpts) (store.ModelSet, error) {
	models, err := s.ModelManager()
	if err != nil {
		return store.ModelSet{}, err
	}
	var updateFrom string
	if opts.update != nil {
		updateFrom = opts.update.LocalSet.SetDigest
	}
	return models.Pull(ctx, ref, opts.storeOptions(updateFrom))
}

func (opts PullOpts) storeOptions(updateFrom string) modelstore.PullOptions {
	return modelstore.PullOptions{
		Preview:        opts.preview,
		UpdateFrom:     updateFrom,
		Companions:     opts.Companions,
		CompanionsOnly: opts.CompanionsOnly,
		GGUFFile:       opts.GGUFFile,
		Quant:          opts.Quant,
		IncludeVision:  opts.IncludeVision,
		MMProjSelector: opts.MMProj,
		Refresh:        opts.Refresh,
		Label:          opts.Label,
		OnProgress:     opts.OnProgress,
	}
}

// ImportOpts controls one ImportModel call.
type ImportOpts struct {
	Name       string
	Quant      string
	MMProjPath string
	Copy       bool
	Aliases    []string
	// RegisterCatalog also registers the imported set as a router-exposed
	// downloadableModels.json entry.
	RegisterCatalog bool
	// CatalogID overrides the auto-derived catalog ID for registration.
	CatalogID string
}

// ImportModel registers a local GGUF file or safetensors snapshot dir
// (auto-detected) in the model inventory, optionally registering it as a
// catalog entry.
func (s *Service) ImportModel(ctx context.Context, src string, opts ImportOpts) (store.ModelSet, error) {
	models, err := s.ModelManager()
	if err != nil {
		return store.ModelSet{}, err
	}
	st, err := os.Stat(src)
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("tui: import %s: %w", src, err)
	}
	var set store.ModelSet
	if st.IsDir() {
		set, err = models.ImportSnapshotDir(ctx, src, modelstore.ImportOptions{
			Name:    opts.Name,
			Quant:   opts.Quant,
			Copy:    opts.Copy,
			Aliases: opts.Aliases,
		})
		if err != nil {
			// A directory of loose GGUF files is NOT a safetensors
			// snapshot: point the user at the scan-import flow, which
			// discovers GGUFs (shards + mmproj) recursively.
			if gguf, _ := filepath.Glob(filepath.Join(src, "*.gguf")); len(gguf) > 0 {
				return store.ModelSet{}, fmt.Errorf("tui: import %s: %w (this directory contains GGUF files — use scan-import ([I] on the Models tab) to bulk-import them)", src, err)
			}
			return store.ModelSet{}, fmt.Errorf("tui: import %s: %w", src, err)
		}
	} else {
		set, err = models.Import(ctx, src, modelstore.ImportOptions{
			Name:       opts.Name,
			Quant:      opts.Quant,
			MMProjPath: opts.MMProjPath,
			Copy:       opts.Copy,
			Aliases:    opts.Aliases,
		})
	}
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("tui: import %s: %w", src, err)
	}
	if opts.RegisterCatalog {
		id := strings.TrimSpace(opts.CatalogID)
		if id == "" {
			id = CatalogIDForSet(set)
		}
		if cerr := s.registerCatalogEntryForSet(ctx, id, set); cerr != nil {
			return set, fmt.Errorf("tui: import %s (registered but catalog entry failed): %w", src, cerr)
		}
	}
	return set, nil
}

// CatalogIDForSet derives the default catalog ID of one model set
// ("<org>/<repo>" — the CLI's registration convention).
func CatalogIDForSet(set store.ModelSet) string {
	id := set.Org + "/" + set.Repo
	if set.Quant != "" {
		id += ":" + strings.ToLower(set.Quant)
	}
	return id
}

// registerCatalogEntryForSet registers one imported set as a
// router-exposed catalog entry (the CLI's scan-import registration).
func (s *Service) registerCatalogEntryForSet(ctx context.Context, id string, set store.ModelSet) error {
	ref := set.Source
	if !strings.HasPrefix(ref, store.RefPrefixHub) && !strings.HasPrefix(ref, store.RefPrefixLocal) {
		ref = store.RefPrefixSetDigest + set.SetDigest
	}
	quant := strings.ToLower(set.Quant)
	return s.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		d.Models[id] = store.DownloadableModel{
			ID:            id,
			HFRef:         ref,
			Quant:         quant,
			Description:   "imported via the TUI",
			EnginePolicy:  "auto",
			RouterExposed: true,
			UpdatedAt:     nowRFC3339(),
		}
		return nil
	})
}

// ScanDirectory scans a directory tree for importable local models
// (dry-run preview; no store mutation).
func (s *Service) ScanDirectory(dir string) (modelstore.ScanResult, error) {
	return modelstore.ScanDirectory(dir)
}

// BulkImportSummary reports one bulk scan-import run.
type BulkImportSummary struct {
	// Imported counts the successfully imported candidates.
	Imported int
	// AlreadyPresent counts the imported candidates whose set digest was
	// already published before the run (the CLI's "already-present").
	AlreadyPresent int
	// Failed counts the candidates that failed to import.
	Failed int
	// Results lists the imported sets.
	Results []store.ModelSet
	// Errors lists per-candidate failure messages.
	Errors []string
}

// BulkImportScan imports every scanned candidate of dir (the CLI's
// `import --scan` flow, verbatim): safetensors candidates import from
// their snapshot DIRECTORY (quant defaults to "safetensors" inside the
// store), GGUF candidates import from their primary file with the detected
// quant and mmproj; every candidate is registered under its clean alias
// (Name + Aliases) and optionally registered as a catalog entry (id =
// alias). onProgress receives (done, total, candidateAlias) after every
// candidate.
func (s *Service) BulkImportScan(ctx context.Context, dir string, copyMode, registerCatalog bool, onProgress func(done, total int, name string)) (BulkImportSummary, error) {
	models, err := s.ModelManager()
	if err != nil {
		return BulkImportSummary{}, err
	}
	scan, serr := modelstore.ScanDirectory(dir)
	if serr != nil {
		return BulkImportSummary{}, fmt.Errorf("tui: scan %s: %w", dir, serr)
	}
	// Sets already published are detected via the inventory snapshot
	// taken before the first import (the CLI's rule).
	existingDigests := map[string]bool{}
	if doc, rerr := s.Stores().ModelInventory().Read(ctx); rerr == nil {
		for dg := range doc.Sets {
			existingDigests[dg] = true
		}
	}
	summary := BulkImportSummary{}
	total := len(scan.Candidates)
	for i, cand := range scan.Candidates {
		if cerr := ctx.Err(); cerr != nil {
			return summary, cerr
		}
		var set store.ModelSet
		var ierr error
		if cand.Format == aliases.FormatSafetensors {
			// Snapshot directories import from their directory; the
			// quant defaults to "safetensors" inside the store.
			set, ierr = models.ImportSnapshotDir(ctx, filepath.Dir(cand.PrimaryPath), modelstore.ImportOptions{
				Name:    cand.Alias,
				Copy:    copyMode,
				Aliases: []string{cand.Alias},
			})
		} else {
			set, ierr = models.Import(ctx, cand.PrimaryPath, modelstore.ImportOptions{
				Name:       cand.Alias,
				Quant:      cand.Quant,
				MMProjPath: cand.MMProjPath,
				Copy:       copyMode,
				Aliases:    []string{cand.Alias},
			})
		}
		if ierr != nil {
			summary.Failed++
			summary.Errors = append(summary.Errors, fmt.Sprintf("%s: %v", cand.Alias, ierr))
			if onProgress != nil {
				onProgress(i+1, total, cand.Alias)
			}
			continue
		}
		alreadyPresent := existingDigests[set.SetDigest]
		existingDigests[set.SetDigest] = true
		summary.Results = append(summary.Results, set)
		if registerCatalog {
			if cerr := s.registerCatalogEntryForSet(ctx, cand.Alias, set); cerr != nil {
				summary.Failed++
				summary.Errors = append(summary.Errors, fmt.Sprintf("%s: imported but catalog registration failed: %v", cand.Alias, cerr))
				if onProgress != nil {
					onProgress(i+1, total, cand.Alias)
				}
				continue
			}
		}
		if alreadyPresent {
			summary.AlreadyPresent++
		} else {
			summary.Imported++
		}
		if onProgress != nil {
			onProgress(i+1, total, cand.Alias)
		}
	}
	return summary, nil
}

// RemoveResult re-exports the modelstore removal outcome.
type RemoveResult = modelstore.RemoveResult

// RemoveModel removes one model set (lease-safe).
func (s *Service) RemoveModel(ctx context.Context, query string) (RemoveResult, error) {
	models, err := s.ModelManager()
	if err != nil {
		return RemoveResult{}, err
	}
	return models.Remove(ctx, query)
}

// SetModelAliases replaces the alias list of one model set in
// modelInventory.json (atomic, under the store lock).
func (s *Service) SetModelAliases(ctx context.Context, setDigest string, newAliases []string) (store.ModelSet, error) {
	models, err := s.ModelManager()
	if err != nil {
		return store.ModelSet{}, err
	}
	return models.SetAliases(ctx, setDigest, newAliases)
}

// ---------------------------------------------------------------------------
// Hugging Face hub.
// ---------------------------------------------------------------------------

// SearchOptions re-exports the frozen hub search options.
type SearchOptions = aliases.SearchOptions

// SearchResult re-exports the frozen hub search result.
type SearchResult = aliases.SearchResult

// SearchHub searches Hugging Face model repositories.
func (s *Service) SearchHub(ctx context.Context, opts aliases.SearchOptions) ([]aliases.SearchResult, error) {
	hub, err := s.HubClient()
	if err != nil {
		return nil, err
	}
	return hub.SearchModels(ctx, opts)
}

// QuantListing is the quant browser payload: the frozen repository report
// plus the advisory host-fit tag of every quant and the probed host memory
// evidence (the exact cmd_hf.go thresholds).
type QuantListing struct {
	// Report is the frozen repository quant report.
	Report aliases.RepoQuantsReport
	// HostFit lists the advisory fit tag per quant (parallel to
	// Report.Quants).
	HostFit []string
	// GPUVRAMBytes is the largest detected NVIDIA GPU VRAM total.
	GPUVRAMBytes uint64
	// HostRAMBytes is the system MemTotal.
	HostRAMBytes uint64
}

func (s *Service) repoFiles(ctx context.Context, input string) (aliases.RepoQuantsReport, error) {
	hub, err := s.HubClient()
	if err != nil {
		return aliases.RepoQuantsReport{}, err
	}
	s.mu.RLock()
	al := s.cfg.Aliases
	s.mu.RUnlock()
	resolver := aliases.NewResolver(al, hub)
	report, err := resolver.ListRepoQuants(ctx, input)
	// An empty listing is distinct from a manual pull with no lookup yet.
	if err == nil && report.Companions == nil {
		report.Companions = []aliases.FileSummary{}
	}
	return report, err
}

// ListRepoQuants inventories one repository's quants and vision
// projectors with advisory HOST FIT tags derived from the probed hardware
// (the exact cmd_hf.go hostFitTag thresholds).
func (s *Service) ListRepoQuants(ctx context.Context, input string) (QuantListing, error) {
	report, err := s.repoFiles(ctx, input)
	if err != nil {
		return QuantListing{}, err
	}
	snap, err := s.prober.Detect(ctx)
	if err != nil {
		return QuantListing{}, fmt.Errorf("quants: hardware probe: %w", err)
	}
	gpuVRAM := bestGPUVRAMBytes(snap)
	hostRAM := snap.Memory.TotalBytes
	out := QuantListing{
		Report:       report,
		HostFit:      make([]string, 0, len(report.Quants)),
		GPUVRAMBytes: gpuVRAM,
		HostRAMBytes: hostRAM,
	}
	for _, q := range report.Quants {
		out.HostFit = append(out.HostFit, HostFitTag(q.TotalBytes, gpuVRAM, hostRAM))
	}
	return out, nil
}

// Advisory HOST FIT labels of the quant browser (cmd_hf.go constants).
const (
	HostFitVRAM    = "vram"
	HostFitRAM     = "ram"
	HostFitTight   = "tight"
	HostFitNo      = "no"
	HostFitUnknown = "unknown"
)

// HostFitTag computes the advisory HOST FIT label of a quant set: "vram"
// when it fits 90% of the best GPU VRAM, "ram" within 85% of system RAM,
// "tight" within system RAM, "no" beyond it, "unknown" when host memory is
// unknown (never fabricated into a verdict).
func HostFitTag(totalBytes int64, gpuVRAM, hostRAM uint64) string {
	if hostRAM == 0 {
		return HostFitUnknown
	}
	size := float64(totalBytes)
	if gpuVRAM > 0 && size <= float64(gpuVRAM)*0.90 {
		return HostFitVRAM
	}
	if size <= float64(hostRAM)*0.85 {
		return HostFitRAM
	}
	if size <= float64(hostRAM) {
		return HostFitTight
	}
	return HostFitNo
}

// BestGPUVRAMBytes returns the largest total VRAM across the detected
// NVIDIA GPUs (0 when none).
func BestGPUVRAMBytes(snap hwdetect.Snapshot) uint64 {
	return bestGPUVRAMBytes(snap)
}

func bestGPUVRAMBytes(snap hwdetect.Snapshot) uint64 {
	var best uint64
	for _, g := range snap.CUDA.GPUs {
		if g.TotalVRAMBytes > best {
			best = g.TotalVRAMBytes
		}
	}
	return best
}

// HumanBytes renders a byte count with binary units (the CLI's humanBytes).
func HumanBytes(n int64) string {
	if n < 0 {
		return fmt.Sprintf("%d B", n)
	}
	const unit = 1024.0
	v := float64(n)
	units := []string{"B", "KiB", "MiB", "GiB", "TiB"}
	i := 0
	for v >= unit && i < len(units)-1 {
		v /= unit
		i++
	}
	if i == 0 {
		return fmt.Sprintf("%d B", n)
	}
	return fmt.Sprintf("%.1f %s", v, units[i])
}

// ModelDisplayID renders the canonical user-facing identity of a model set
// (the CLI's modelDisplayID).
func ModelDisplayID(set store.ModelSet) string {
	id := set.Org + "/" + set.Repo
	if set.Revision != "" {
		rev := set.Revision
		if len(rev) > 12 {
			rev = rev[:12]
		}
		id += "@" + rev
	}
	if set.Quant != "" {
		id += ":" + set.Quant
	}
	return id
}

// ModelQueryLabel is the compact list-row label of a model set.
func ModelQueryLabel(set store.ModelSet) string {
	if set.Quant != "" {
		return set.Org + "/" + set.Repo + ":" + set.Quant
	}
	return set.Org + "/" + set.Repo
}

// LocalMMProj describes one local vision projector (mmproj) file discovered
// for a model set.
type LocalMMProj struct {
	// AbsPath is the absolute filesystem path passed to --mmproj.
	AbsPath string
	// Filename is the base filename displayed to the user.
	Filename string
	// Size is the file size in bytes (0 when stat fails).
	Size int64
	// IsDefault reports whether this file is recorded as a RoleMMProj member
	// of the model set (the projector loaded automatically when --mmproj is
	// not overridden).
	IsDefault bool
}

// ListModelMMProjs discovers all local vision projector (*mmproj*.gguf) files
// available for a model reference: any mmproj member recorded in the model
// set plus any sibling *mmproj*.gguf files residing in the model's directory
// (and, for symlinked imports, the symlink target's directory). Results are
// deduplicated and sorted by filename ascending.
func (s *Service) ListModelMMProjs(ctx context.Context, modelRef string) []LocalMMProj {
	if strings.TrimSpace(modelRef) == "" {
		return nil
	}
	s.mu.RLock()
	al := s.cfg.Aliases
	paths := s.paths
	s.mu.RUnlock()
	models := modelstore.NewManager(paths, s.Stores(), aliases.NewResolver(al, nil), nil)
	report, err := models.Inspect(ctx, modelRef)
	if err != nil {
		return nil
	}
	seen := map[string]bool{}
	recorded := map[string]bool{}
	for _, mem := range report.Members {
		if mem.Role == "mmproj" && mem.AbsPath != "" {
			recorded[filepath.Clean(mem.AbsPath)] = true
		}
	}
	var out []LocalMMProj
	addFile := func(p string) {
		p = filepath.Clean(p)
		if p == "" || seen[p] {
			return
		}
		info, serr := os.Stat(p)
		if serr != nil || info.IsDir() {
			return
		}
		seen[p] = true
		out = append(out, LocalMMProj{
			AbsPath:   p,
			Filename:  filepath.Base(p),
			Size:      info.Size(),
			IsDefault: recorded[p],
		})
	}
	scanDir := func(dir string) {
		if dir == "" {
			return
		}
		entries, rerr := os.ReadDir(dir)
		if rerr != nil {
			return
		}
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			low := strings.ToLower(e.Name())
			if strings.HasSuffix(low, ".gguf") && strings.Contains(low, "mmproj") {
				addFile(filepath.Join(dir, e.Name()))
			}
		}
	}

	dirs := map[string]bool{}
	if report.BaseDir != "" {
		dirs[filepath.Clean(report.BaseDir)] = true
	}
	for _, mem := range report.Members {
		if mem.Role == "mmproj" && mem.AbsPath != "" {
			addFile(mem.AbsPath)
		}
		if mem.AbsPath != "" {
			dirs[filepath.Dir(mem.AbsPath)] = true
		}
		if mem.SymlinkTarget != "" {
			dirs[filepath.Dir(mem.SymlinkTarget)] = true
		}
	}
	for dir := range dirs {
		scanDir(dir)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Filename != out[j].Filename {
			return out[i].Filename < out[j].Filename
		}
		return out[i].AbsPath < out[j].AbsPath
	})
	return out
}
