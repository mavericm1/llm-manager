package app

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/fileidentity"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

// CatalogPreview holds one TUI session's display results. It cannot supply
// a workload to the router or a launch. Those always use fresh batches.
type CatalogPreview struct {
	mu            sync.Mutex
	paths         config.Paths
	channel       string
	registry      os.FileInfo
	provenance    map[string]os.FileInfo
	localBench    os.FileInfo
	commBench     os.FileInfo
	inputs        map[string]os.FileInfo
	catalog       [32]byte
	selection     [32]byte
	hardware      previewHost
	retryHardware bool
	rows          map[string]previewRow
	engines       map[string]previewEngine
}

// PreviewEntry contains only what the catalog table and detail view show.
type PreviewEntry struct {
	Engine, Version                       string
	Endpoints, Operations                 []string
	Provisioned, ModelMismatch, Verifying bool
	ProvisionError                        string
}

type previewRow struct {
	entry     PreviewEntry
	key       [32]byte
	engine    string
	files     []previewFile
	ram, vram uint64
}

type previewEngine struct {
	exec    cachedExec
	file    previewFile
	runtime []previewFile
	install [32]byte
}

type previewFile struct {
	path   string
	info   os.FileInfo
	header *gguf.Info
}

// The index exists only during a scan. Only files referenced by a current
// row survive it. Rows sharing a model or projector share the same header.
type previewHeaders map[string]previewFile

func (h previewHeaders) read(path string) (gguf.Info, error) {
	if f, ok := h[path]; ok && f.unchanged() {
		return *f.header, nil
	}
	delete(h, path)
	file := previewFile{path: path, info: previewStat(path)}
	meta, err := gguf.ParseFile(path)
	// Skip unusually long metadata. A display cache must never retain
	// arbitrary model names or multi-megabyte GGUF strings.
	if err == nil && len(meta.Architecture)+len(meta.AudioType)+len(meta.AudioGenType)+len(meta.ProjectorType) <= 256 {
		meta.Name = ""
		file.header = &meta
		h[path] = file
	}
	return meta, err
}

func previewStat(path string) os.FileInfo {
	info, _ := os.Stat(path)
	return info
}

func samePreviewFile(a, b os.FileInfo) bool {
	if a == nil || b == nil {
		return a == b
	}
	return fileidentity.SameVersion(a, b)
}

func (f previewFile) unchanged() bool {
	return f.info != nil && samePreviewFile(f.info, previewStat(f.path))
}

func (r previewRow) unchanged() bool {
	for _, f := range r.files {
		if !f.unchanged() {
			return false
		}
	}
	return true
}

// Take identities before the installer verifies the digest, so a later
// replacement cannot acquire the verified result of an earlier version.
func previewRuntimeFiles(in store.EngineInstall) []previewFile {
	paths, err := installer.VLLMRuntimeFiles(in.InstallDir, in.Backend)
	if err != nil {
		return nil
	}
	files := make([]previewFile, len(paths))
	for i, path := range paths {
		files[i] = previewFile{path: path, info: previewStat(path)}
	}
	return files
}

func (e previewEngine) unchanged(in store.EngineInstall) bool {
	if in.Linkage != store.LinkageManagedPython {
		return e.file.unchanged()
	}
	// Recheck containment and the exact set of paths, including a possible
	// interpreter version change on ROCm.
	paths, err := installer.VLLMRuntimeFiles(in.InstallDir, in.Backend)
	if err != nil || len(paths) != len(e.runtime) {
		return false
	}
	for i, file := range e.runtime {
		if file.path != paths[i] || !file.unchanged() {
			return false
		}
	}
	return true
}

// FilesUnchanged checks whether a router reload can reuse the displayed
// results. Equal counts alone miss one model disappearing as another returns.
// A scan in progress or an uncacheable workload requires a fresh preview.
func (p *CatalogPreview) FilesUnchanged(ctx context.Context, svc *Service) bool {
	if !p.mu.TryLock() {
		return false
	}
	defer p.mu.Unlock()
	return p.filesUnchanged(ctx, svc, nil)
}

// The caller holds p.mu. Reuse the inventory if the scan already read it.
func (p *CatalogPreview) filesUnchanged(ctx context.Context, svc *Service, inv *store.EngineInventoryDoc) bool {
	if p.inputs == nil || p.paths != svc.Paths || p.channel != svc.ChannelOrDefault() || !p.provenanceUnchanged() {
		return false
	}
	var current previewHost
	if p.hardware.key != [32]byte{} {
		host, ok := svc.Prober.Latest()
		if !ok {
			return false
		}
		current = previewHardware(host)
		if current.key != p.hardware.key {
			return false
		}
	}
	// Process lease maintenance rewrites the inventory even when no
	// installed engine or active version changed.
	if inv == nil {
		var err error
		inv, err = svc.Stores().EngineInventory().Read(ctx)
		if err != nil {
			return false
		}
	}
	if p.selection == [32]byte{} || previewKey(inv.Installs, inv.Pointers) != p.selection {
		return false
	}
	for path, before := range p.inputs {
		now, err := os.Stat(path)
		if (err != nil && !os.IsNotExist(err)) || !samePreviewFile(before, now) {
			return false
		}
	}
	for digest, e := range p.engines {
		if !e.unchanged(inv.Installs[digest]) {
			return false
		}
	}
	for _, row := range p.rows {
		if !row.sameBudget(p.hardware, current) || !row.unchanged() {
			return false
		}
	}
	return true
}

// A provenance check can exclude a candidate as well as confirm the
// selected engine. Watch those inputs once per scan, including optional
// records that were absent and may appear before the next visit.
func previewProvenance(inv *store.EngineInventoryDoc) map[string]os.FileInfo {
	files := make(map[string]os.FileInfo)
	for _, in := range inv.Installs {
		inputs, loader := installer.ProvenanceFiles(in)
		for _, file := range []string{inputs, loader} {
			if file == "" {
				continue
			}
			path := filepath.Join(in.InstallDir, file)
			files[path], _ = os.Lstat(path)
		}
	}
	return files
}

func (p *CatalogPreview) provenanceUnchanged() bool {
	for path, info := range p.provenance {
		current, err := os.Lstat(path)
		if (err != nil && !os.IsNotExist(err)) || !samePreviewFile(info, current) {
			return false
		}
	}
	return true
}

// Fingerprint only small, JSON-backed settings and inventory records. Never
// retain model bytes, an adapter, a complete workload or old generations.
func previewKey(parts ...any) [32]byte {
	data, err := json.Marshal(parts)
	if err != nil {
		return [32]byte{}
	}
	return sha256.Sum256(data)
}

type previewHost struct {
	key  [32]byte
	ram  uint64
	vram []uint64
}

// Preserve probe outcomes, including unknown versus measured-zero VRAM.
// Notes and MemFree are only displayed in explanations. Compare the actual
// budgets per workload so a busy host doesn't invalidate every row.
func previewHardware(host hwdetect.Snapshot) previewHost {
	h := previewHost{ram: host.Memory.AvailableBytes}
	host.CapturedAt = time.Time{}
	host.Memory.FreeBytes, host.Memory.AvailableBytes = 0, 0
	host.Memory.Notes, host.CPU.Notes, host.Glibc.Notes = nil, nil, nil
	host.CUDA.Notes, host.Vulkan.Notes, host.Metal.Notes = nil, nil, nil
	host.ROCM.Notes, host.SYCL.Notes = nil, nil
	host.CUDA.GPUs = slices.Clone(host.CUDA.GPUs)
	for i, gpu := range host.CUDA.GPUs {
		budget, _ := gpu.VRAMBudget()
		h.vram = append(h.vram, budget)
		host.CUDA.GPUs[i].FreeVRAMBytes = 0
	}
	h.key = previewKey(host)
	return h
}

// Above the full-fit estimate, extra bytes cannot improve a candidate's
// rank. Below it keep byte-exact changes, including partial offload and
// weights-only thresholds. Consider alternatives, not just the winner.
func (r *previewRow) setBudget(w adapters.Workload, host *hwdetect.Snapshot) {
	var weights uint64
	for _, m := range w.ModelSet.Members {
		if m.Size > 0 {
			weights += uint64(m.Size)
		}
	}
	estimate := func(backend string) uint64 {
		return hwdetect.EstimateWorkloadMemory(weights, w.ModelSet.Metadata, w.Options, backend).TotalBytes
	}
	r.ram = estimate("cpu")
	if host.Metal.Available {
		r.ram = max(r.ram, estimate("metal"))
	}
	if len(host.CUDA.GPUs) > 0 {
		r.vram = estimate("cuda")
	}
}

func (r previewRow) sameBudget(before, after previewHost) bool {
	if min(before.ram, r.ram) != min(after.ram, r.ram) || len(before.vram) != len(after.vram) {
		return false
	}
	for i, v := range before.vram {
		if min(v, r.vram) != min(after.vram[i], r.vram) {
			return false
		}
	}
	return true
}

// A lease change cannot affect provisioning. A different installed engine
// can affect automatic selection, or an explicit policy that matches it
// (including retained registry variants whose pointer key carries a version
// suffix while installs record the base variant).
func previewPolicy(s *Service, inv *store.EngineInventoryDoc, policy string) [32]byte {
	if name, ok := config.ParseExternalEnginePolicy(policy); ok {
		if s.ExternalEnginesConfig == nil {
			return [32]byte{}
		}
		return previewKey(policy, s.ExternalEnginesConfig.Engines[name])
	}
	family, _ := ParseEnginePolicy(policy)
	if family == "auto" {
		return previewKey(policy, inv.Installs, inv.Pointers)
	}
	installs := make(map[string]store.EngineInstall)
	for digest, in := range inv.Installs {
		if in.Name == family {
			installs[digest] = in
		}
	}
	pointers := make(map[string]store.EnginePointer)
	prefix := family + "/"
	for key, ptr := range inv.Pointers {
		if strings.HasPrefix(key, prefix) {
			pointers[key] = ptr
		}
	}
	return previewKey(policy, installs, pointers)
}

// Resolve serializes background display scans. The cache is replaced by the
// current catalog on each successful pass and discarded on explicit refresh.
func (p *CatalogPreview) Resolve(ctx context.Context, svc *Service, models *modelstore.Manager, items []store.DownloadableModel, force bool) ([]PreviewEntry, error) {
	return p.resolve(ctx, svc, models, items, force, false)
}

// ResolveCached lets the TUI show a pending row while the cache is warming.
func (p *CatalogPreview) ResolveCached(ctx context.Context, svc *Service, models *modelstore.Manager, items []store.DownloadableModel, force bool) ([]PreviewEntry, error) {
	return p.resolve(ctx, svc, models, items, force, true)
}

func (p *CatalogPreview) resolve(ctx context.Context, svc *Service, models *modelstore.Manager, items []store.DownloadableModel, force, cacheOnly bool) ([]PreviewEntry, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(items) == 0 {
		p.rows, p.engines, p.provenance, p.inputs = nil, nil, nil, nil
		p.hardware, p.retryHardware = previewHost{}, false
		return nil, nil
	}
	b := svc.withBatch()
	b.batch.cacheOnly = cacheOnly
	inputs := make(map[string]os.FileInfo, 5)
	track := func(path string) os.FileInfo {
		info := previewStat(path)
		inputs[path] = info
		return info
	}
	track(b.Paths.ModelInventoryPath())
	track(b.Paths.ExternalEnginesFile())
	inv, err := b.Stores().EngineInventory().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("read engine inventory: %w", err)
	}
	// Reopening an unchanged display needs no new placement decision. A
	// display hit neither probes hardware nor renews the workload cache.
	catalog := previewKey(items, b.ExternalEnginesConfig)
	if !force && catalog != [32]byte{} && catalog == p.catalog &&
		len(items) == len(p.rows) && p.filesUnchanged(ctx, b, inv) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		result := make([]PreviewEntry, len(items))
		for i, item := range items {
			result[i] = p.rows[item.ID].entry
		}
		return result, nil
	}
	sets, err := models.Stores().ModelInventory().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("read model inventory: %w", err)
	}
	b.batch.inventory = inv
	b.batch.previewRuntime = make(map[string][]previewFile)
	b.batch.forceHardware = force
	b.batch.retryHardware = !cacheOnly && p.retryHardware
	channel := b.ChannelOrDefault()
	registry := track(b.Paths.EngineListPath())
	localBench := track(bench.NewStore(b.Paths).RecordsPath())
	commBench := track(bench.NewCommunityStore(b.Paths).Path())
	sameSession := !force && p.paths == b.Paths
	reuseEngines := sameSession && p.channel == channel && samePreviewFile(p.registry, registry) && p.provenanceUnchanged()
	reuseRows := reuseEngines && samePreviewFile(p.localBench, localBench) && samePreviewFile(p.commBench, commBench)
	var current previewHost
	if reuseRows && p.hardware.key != [32]byte{} {
		// Pin the same host for cached and newly resolved rows. A recovered
		// GPU may change auto selection without changing any file or count.
		host, err := b.selectionHardware(ctx, inv)
		if err != nil {
			return nil, err
		}
		current = previewHardware(host)
		reuseRows = !p.retryHardware && p.hardware.key == current.key
	}
	// Separate unchanged executables from this scan's new checks. Those
	// checks can include a failed verification for a previously cached ID.
	unchanged := make(map[string]previewEngine)
	headers := b.batch.headers
	if sameSession {
		for _, row := range p.rows {
			for _, f := range row.files {
				if f.header != nil {
					headers[f.path] = f
				}
			}
		}
	}
	if reuseEngines {
		for digest, engine := range p.engines {
			in, ok := inv.Installs[digest]
			if ok && engine.install == previewKey(in) && engine.unchanged(in) {
				unchanged[digest] = engine
				b.batch.execByDigest[digest] = engine.exec
				b.batch.previewRuntime[digest] = engine.runtime
			}
		}
	}

	result := make([]PreviewEntry, len(items))
	rows := make(map[string]previewRow, len(items))
	engines := make(map[string]previewEngine)
	policies := make(map[string][32]byte)
	for i, m := range items {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		ref := CatalogModelRef(m)
		set, lookupErr := modelstore.LookupInDoc(*sets, ref)
		if lookupErr != nil {
			inputs = nil
			result[i].ProvisionError = catalogLookupError(m, ref, lookupErr).ProvisionError
			continue
		}
		// Usage and aliases are irrelevant once the reference has resolved.
		input := set
		input.LastUsedAt, input.Aliases = "", nil
		policy, ok := policies[m.EnginePolicy]
		if !ok {
			policy = previewPolicy(b, inv, m.EnginePolicy)
			policies[m.EnginePolicy] = policy
		}
		key := previewKey(ref, input, policy, m.RuntimeOptions)
		prev, found := p.rows[m.ID]
		verifiedEngine, verified := unchanged[prev.engine]
		cacheable := key != [32]byte{} && policy != [32]byte{}
		if reuseRows && cacheable && found && key == prev.key && (prev.engine == "" || verified) && prev.sameBudget(p.hardware, current) && prev.unchanged() {
			result[i], rows[m.ID] = prev.entry, prev
			if prev.engine != "" {
				engines[prev.engine] = verifiedEngine
			}
			continue
		}

		entry := b.resolveCatalogSet(ctx, models, m, set)
		if !entry.Provisioned {
			// Retry failures on the next visit, including missing or repaired files.
			inputs = nil
			result[i] = PreviewEntry{ProvisionError: entry.ProvisionError, ModelMismatch: entry.ModelMismatch, Verifying: entry.Verifying}
			continue
		}
		engine := entry.Workload.Engine
		result[i] = PreviewEntry{Provisioned: true, Engine: engine.Name + "/" + engine.Variant,
			Version: engine.Version, Endpoints: entry.InferenceEndpoints(), Operations: entry.Operations()}
		if !cacheable {
			inputs = nil
			continue
		}
		row := previewRow{key: key, entry: result[i]}
		if exec, managed := b.batch.execByDigest[engine.Digest]; managed && exec.err == nil && engine.Origin != adapters.OriginExternal {
			row.engine = engine.Digest
			row.setBudget(entry.Workload, b.batch.host)
			if _, exists := engines[row.engine]; !exists {
				engines[row.engine] = previewEngine{exec: exec, install: previewKey(inv.Installs[row.engine]),
					runtime: b.batch.previewRuntime[row.engine],
					file:    previewFile{path: engine.ExecutablePath, info: previewStat(engine.ExecutablePath)}}
			}
		} else {
			row.files = append(row.files, previewFile{path: engine.ExecutablePath, info: previewStat(engine.ExecutablePath)})
		}
		if ext, ok := entry.Adapter.(*external.Adapter); ok {
			if dir := ext.ExternalConfig().WorkingDirectory; dir != "" {
				row.files = append(row.files, previewFile{path: dir, info: previewStat(dir)})
			}
		}
		for _, member := range entry.Workload.Members {
			f, ok := headers[member.AbsPath]
			if !ok {
				f = previewFile{path: member.AbsPath, info: previewStat(member.AbsPath)}
			}
			row.files = append(row.files, f)
		}
		rows[m.ID] = row
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p.paths, p.channel, p.registry = b.Paths, channel, registry
	if view, checked := b.batch.views[channel]; checked || !reuseEngines {
		p.provenance = nil
		if len(view.Revocations.Digests) > 0 {
			p.provenance = previewProvenance(inv)
		}
	}
	p.localBench, p.commBench = localBench, commBench
	p.hardware, p.retryHardware = previewHost{}, false
	if host := b.batch.host; host != nil {
		if current.key == [32]byte{} {
			current = previewHardware(*host)
		}
		p.hardware = current
		p.retryHardware = catalogProbeIncomplete(*host, inv)
		if p.retryHardware || p.hardware.key == [32]byte{} {
			inputs = nil
		}
	}
	p.inputs = inputs
	p.catalog = catalog
	p.selection = previewKey(inv.Installs, inv.Pointers)
	p.rows, p.engines = rows, engines
	return result, nil
}
