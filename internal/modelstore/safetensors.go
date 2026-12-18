package modelstore

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/llm-manager/llm-manager/internal/catalog/aliases"
	"github.com/llm-manager/llm-manager/internal/safetensors"
	"github.com/llm-manager/llm-manager/internal/store"
)

// maxPlainBlobBytes bounds the plain-Git-blob relaxation (workstream 3A):
// only small non-weight safetensors config/tokenizer members (< 16 MiB)
// that the Hub serves WITHOUT any trusted SHA-256 (plain Git blobs) may be
// pulled without a trusted expected digest. Weight ("model") members always
// require the trusted 64-hex LFS SHA-256 (ARCHITECTURE.md §3 pull step 2).
const maxPlainBlobBytes = 16 << 20

// plainBlobMember reports whether a planned member is a safetensors
// config/tokenizer file the Hub serves as a plain Git blob: no trusted
// SHA-256 anywhere (tree LFS block absent AND probe found nothing), small
// enough (< maxPlainBlobBytes) and NOT a weight. Weight members and GGUF
// plans never take this path.
func plainBlobMember(plan aliases.MemberPlan, mem aliases.PlannedMember) bool {
	if plan.Format != aliases.FormatSafetensors {
		return false
	}
	if mem.Role != aliases.RoleConfig && mem.Role != aliases.RoleTokenizer {
		return false
	}
	if mem.ExpectedSHA256 != "" {
		// A trusted digest IS available for this member: require it like
		// any other member.
		return false
	}
	return mem.ExpectedSize >= 0 && mem.ExpectedSize < maxPlainBlobBytes
}

// validateSafetensorsSet performs the safetensors pull step-5 validation
// BEFORE anything is committed to modelInventory.json:
//
//   - the root config.json must be a planned member and parse via
//     safetensors.ParseConfigFile (its dimensions feed the frozen
//     store.GGUFMetadata shape used by the VRAM/KV memory estimation);
//   - when model.safetensors.index.json is planned, it must parse and every
//     shard it references must be a planned member that is present on disk;
//   - EVERY .safetensors weight member must pass safetensors.ValidateFile
//     (bounded header read, tensor data_offsets within the payload).
//
// It returns the parsed metadata for the published set.
func (m *Manager) validateSafetensorsSet(input string, plan aliases.MemberPlan, dests []string) (store.GGUFMetadata, error) {
	destOf := make(map[string]string, len(plan.Members))
	for i, mem := range plan.Members {
		destOf[mem.RelativePath] = dests[i]
	}

	// config.json: required, bounded parse.
	configDest, ok := destOf[aliases.ConfigFileName]
	if !ok {
		return store.GGUFMetadata{}, fmt.Errorf("plan for %s/%s has no %s member", plan.Org, plan.Repo, aliases.ConfigFileName)
	}
	info, err := safetensors.ParseConfigFile(configDest)
	if err != nil {
		return store.GGUFMetadata{}, fmt.Errorf("%s: %w", aliases.ConfigFileName, err)
	}

	// Shard index (when present): every referenced shard must be planned
	// and present on disk.
	if idxDest, ok := destOf[aliases.ShardIndexFileName]; ok {
		idx, ierr := safetensors.ParseShardIndexFile(idxDest)
		if ierr != nil {
			return store.GGUFMetadata{}, fmt.Errorf("%s: %w", aliases.ShardIndexFileName, ierr)
		}
		for _, shard := range idx.Shards {
			shardDest, ok := destOf[shard]
			if !ok {
				return store.GGUFMetadata{}, fmt.Errorf("%s references shard %q which is not a planned member", aliases.ShardIndexFileName, shard)
			}
			if _, serr := os.Stat(shardDest); serr != nil {
				return store.GGUFMetadata{}, fmt.Errorf("shard %q referenced by %s: %w", shard, aliases.ShardIndexFileName, serr)
			}
		}
	}

	// Every weight shard header must validate (bounded, pre-publication).
	for i, mem := range plan.Members {
		if mem.Role != aliases.RoleModel {
			continue
		}
		if _, verr := safetensors.ValidateFile(dests[i]); verr != nil {
			return store.GGUFMetadata{}, fmt.Errorf("%s: %w", mem.RelativePath, verr)
		}
	}
	return info.ToStoreMetadata(), nil
}

// ImportSnapshotDir imports a local safetensors snapshot directory into the
// reserved local namespace (workstream 3A, ARCHITECTURE.md §3: local imports
// get a reserved namespace and a content-based revision).
//
// The directory must be a complete safetensors snapshot set:
//
//   - a root config.json (parsed and validated via safetensors.ParseConfigFile);
//   - at least one recognized tokenizer file;
//   - weights: either a single model.safetensors or a
//     model.safetensors.index.json whose every referenced shard exists
//     (relative directory layout preserved);
//   - every .safetensors weight passes safetensors.ValidateFile.
//
// opts.Copy selects the managed-copy mode (content streamed atomically into
// the model directory, relative layout preserved); otherwise managed
// symlinks to the canonical source files are created and their targets
// recorded (the explicit exception to managed-file ownership; removal
// unlinks only the link). The set digest is computed with 1A
// ComputeSetDigest and committed atomically to modelInventory.json under
// the per-model flock. Imported hashes describe local content, never Hub
// authentication (VerifiedOrigin "local-import").
func (m *Manager) ImportSnapshotDir(ctx context.Context, dirPath string, opts ImportOptions) (store.ModelSet, error) {
	if strings.TrimSpace(dirPath) == "" {
		return store.ModelSet{}, errors.New("modelstore: import snapshot: directory path must not be empty")
	}
	dirAbs, err := filepath.Abs(dirPath)
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %w", dirPath, err)
	}
	if fi, serr := os.Stat(dirAbs); serr != nil || !fi.IsDir() {
		if serr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %w", dirPath, serr)
		}
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: not a directory", dirPath)
	}

	// 1. Root config.json: required and valid.
	configSrc, cerr := canonicalRegularFile(filepath.Join(dirAbs, aliases.ConfigFileName))
	if cerr != nil {
		return store.ModelSet{}, fmt.Errorf("%w: %s has no root %s: %w",
			aliases.ErrIncompleteSnapshot, dirAbs, aliases.ConfigFileName, cerr)
	}
	configInfo, perr := safetensors.ParseConfigFile(configSrc)
	if perr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %w", dirPath, perr)
	}

	// 2. At least one recognized tokenizer file.
	type snapshotFile struct {
		rel   string
		canon string
	}
	var tokenizerFiles []snapshotFile
	for _, name := range aliases.SnapshotTokenizerFileNames() {
		canon, rerr := canonicalRegularFile(filepath.Join(dirAbs, name))
		if errors.Is(rerr, os.ErrNotExist) {
			continue
		}
		if rerr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %s: %w", dirPath, name, rerr)
		}
		tokenizerFiles = append(tokenizerFiles, snapshotFile{rel: name, canon: canon})
	}
	if len(tokenizerFiles) == 0 {
		return store.ModelSet{}, fmt.Errorf("%w: %s has no tokenizer file (want one of: %s)",
			aliases.ErrIncompleteSnapshot, dirAbs, strings.Join(aliases.SnapshotTokenizerFileNames(), ", "))
	}

	// 3. Weights: sharded (index) or single-file.
	var weights []snapshotFile
	indexSrc := ""
	indexRel := ""
	if _, ierr := os.Stat(filepath.Join(dirAbs, aliases.ShardIndexFileName)); ierr == nil {
		indexCanon, rerr := canonicalRegularFile(filepath.Join(dirAbs, aliases.ShardIndexFileName))
		if rerr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %s: %w", dirPath, aliases.ShardIndexFileName, rerr)
		}
		idx, xerr := safetensors.ParseShardIndexFile(indexCanon)
		if xerr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %s: %w", dirPath, aliases.ShardIndexFileName, xerr)
		}
		indexSrc, indexRel = indexCanon, aliases.ShardIndexFileName
		var missing []string
		for _, shard := range idx.Shards {
			canon, serr := canonicalRegularFile(filepath.Join(dirAbs, filepath.FromSlash(shard)))
			if serr != nil {
				missing = append(missing, shard)
				continue
			}
			weights = append(weights, snapshotFile{rel: shard, canon: canon})
		}
		if len(missing) > 0 {
			sort.Strings(missing)
			return store.ModelSet{}, fmt.Errorf("%w: %d shard file(s) listed in %s are missing from %s: %s",
				aliases.ErrIncompleteShards, len(missing), aliases.ShardIndexFileName, dirAbs, strings.Join(missing, ", "))
		}
	} else {
		singleCanon, serr := canonicalRegularFile(filepath.Join(dirAbs, aliases.SingleWeightsFileName))
		if serr != nil {
			return store.ModelSet{}, fmt.Errorf("%w: %s has neither %s nor %s",
				aliases.ErrIncompleteSnapshot, dirAbs, aliases.SingleWeightsFileName, aliases.ShardIndexFileName)
		}
		weights = append(weights, snapshotFile{rel: aliases.SingleWeightsFileName, canon: singleCanon})
	}
	sort.Slice(weights, func(i, j int) bool { return weights[i].rel < weights[j].rel })

	// 4. Validate every weight header BEFORE anything is published.
	for _, w := range weights {
		if _, verr := safetensors.ValidateFile(w.canon); verr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %s: %w", dirPath, w.rel, verr)
		}
	}

	// 5. Build the canonical member records (hashing local content) and the
	//    content-based set identity.
	origin := store.OriginImportSymlink
	if opts.Copy {
		origin = store.OriginImportCopy
	}
	var members []store.FileMember
	var sources []string
	addMember := func(role, rel, canon string) error {
		sha, size, herr := hashFile(canon)
		if herr != nil {
			return fmt.Errorf("modelstore: import snapshot %q: hash %s: %w", dirPath, rel, herr)
		}
		target := ""
		if origin == store.OriginImportSymlink {
			target = canon
		}
		members = append(members, store.FileMember{
			Role:          role,
			RelativePath:  rel,
			Size:          size,
			SHA256:        sha,
			SymlinkTarget: target,
		})
		sources = append(sources, canon)
		return nil
	}
	for _, w := range weights {
		if err := addMember(aliases.RoleModel, w.rel, w.canon); err != nil {
			return store.ModelSet{}, err
		}
	}
	if err := addMember(aliases.RoleConfig, aliases.ConfigFileName, configSrc); err != nil {
		return store.ModelSet{}, err
	}
	if genCanon, gerr := canonicalRegularFile(filepath.Join(dirAbs, aliases.GenerationConfigFileName)); gerr == nil {
		if err := addMember(aliases.RoleConfig, aliases.GenerationConfigFileName, genCanon); err != nil {
			return store.ModelSet{}, err
		}
	}
	if indexSrc != "" {
		if err := addMember(aliases.RoleConfig, indexRel, indexSrc); err != nil {
			return store.ModelSet{}, err
		}
	}
	for _, tf := range tokenizerFiles {
		if err := addMember(aliases.RoleTokenizer, tf.rel, tf.canon); err != nil {
			return store.ModelSet{}, err
		}
	}

	setDigest, derr := store.ComputeSetDigest(members)
	if derr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %w", dirPath, derr)
	}
	repo := opts.Name
	if strings.TrimSpace(repo) == "" {
		repo = filepath.Base(dirAbs)
	}
	repo = sanitizeRepoName(repo)
	rev := "sha256-" + setDigest[:12]
	quant := aliases.NormalizeQuant(opts.Quant)
	if quant == "" {
		quant = aliases.FormatSafetensors
	}

	// Fast path: the identical set is already published — nothing to do.
	doc, rerr := m.stores.ModelInventory().Read(ctx)
	if rerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: read inventory: %w", dirPath, rerr)
	}
	if existing, ok := doc.Sets[setDigest]; ok {
		m.seedSymlinkCache(existing)
		return existing, nil
	}

	// Per-model flock for the local identity; released on every exit path.
	lock, lerr := acquireModelLock(ctx, m.paths.LocksDir(), ModelLockKey(LocalOrg, repo, rev))
	if lerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %w", dirPath, lerr)
	}
	defer lock.Unlock()

	baseDir := filepath.Join("models", LocalOrg, repo, rev)
	baseAbs, berr := m.baseDirFor(store.ModelSet{SetDigest: setDigest, BaseDir: baseDir})
	if berr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %w", dirPath, berr)
	}

	// Re-check under the lock: a concurrent import may have published the
	// identical set while we were hashing.
	doc, rerr = m.stores.ModelInventory().Read(ctx)
	if rerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: read inventory: %w", dirPath, rerr)
	}
	if existing, ok := doc.Sets[setDigest]; ok {
		m.seedSymlinkCache(existing)
		return existing, nil
	}

	// Materialize the managed files: copies or managed symlinks, preserving
	// the relative directory layout.
	for i, mem := range members {
		dest := filepath.Join(baseAbs, filepath.FromSlash(mem.RelativePath))
		if derr := os.MkdirAll(filepath.Dir(dest), 0o755); derr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: create dir for %s: %w", dirPath, mem.RelativePath, derr)
		}
		if merr := m.materializeImportMember(ctx, sources[i], dest, mem, origin); merr != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: %s: %w", dirPath, mem.RelativePath, merr)
		}
	}

	now := nowRFC3339()
	set := store.ModelSet{
		SetDigest:      setDigest,
		Source:         "local:" + repo + "@" + rev,
		Org:            LocalOrg,
		Repo:           repo,
		Revision:       rev,
		Quant:          quant,
		Format:         aliases.FormatSafetensors,
		Origin:         origin,
		BaseDir:        baseDir,
		Members:        members,
		Metadata:       configInfo.ToStoreMetadata(),
		Aliases:        append([]string(nil), opts.Aliases...),
		VerifiedOrigin: VerifiedOriginLocalImport,
		CreatedAt:      now,
		LastUsedAt:     now,
	}
	if uerr := m.stores.ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
		d.Sets[setDigest] = set
		return nil
	}); uerr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: import snapshot %q: commit inventory: %w", dirPath, uerr)
	}
	// Seed the disposable symlink verification cache (symlink mode only).
	m.seedSymlinkCache(set)
	return set, nil
}
