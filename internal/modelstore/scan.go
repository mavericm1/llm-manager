package modelstore

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/gguf"
)

// ScannedCandidate is one discovered importable model set: a single GGUF
// file, a complete split-GGUF shard group (ShardPaths in index order) or a
// safetensors snapshot directory. PrimaryPath is the set's representative
// file (the first shard, the single GGUF or model.safetensors); importing
// it via Import/ImportSnapshotDir materializes the whole set.
type ScannedCandidate struct {
	// PrimaryPath is the representative file of the set.
	PrimaryPath string `json:"primary_path"`
	// ShardPaths lists every weight file of the set in index order (a
	// single GGUF or safetensors file has exactly one entry).
	ShardPaths []string `json:"shard_paths"`
	// MMProjPath is the auto-paired vision projector, when unambiguous.
	MMProjPath string `json:"mmproj_path,omitempty"`
	// DisplayName is the human-readable name (filename stem or parent
	// folder name), unmodified.
	DisplayName string `json:"display_name"`
	// Alias is the clean, unique, router-safe lookup name (lowercase
	// [a-z0-9._-], globally unique across the scan).
	Alias string `json:"alias"`
	// Quant is the detected quantization label ("" when none is
	// identifiable); for safetensors sets it is "safetensors".
	Quant string `json:"quant"`
	// TotalBytes is the summed size of every weight file plus the paired
	// mmproj.
	TotalBytes int64 `json:"total_bytes"`
	// Format is "gguf" or "safetensors".
	Format string `json:"format"`
}

// ScannedFile is one file the scanner deliberately did NOT turn into a
// candidate, with the clear reason why.
type ScannedFile struct {
	Path   string `json:"path"`
	Reason string `json:"reason"`
}

// ScanResult is the outcome of ScanDirectory: the discovered candidates in
// deterministic (alias) order plus every skipped file.
type ScanResult struct {
	Candidates []ScannedCandidate `json:"candidates"`
	Skipped    []ScannedFile      `json:"skipped"`
}

// Scan patterns (all case-insensitive, matching the aliases planner
// conventions).
var (
	// scanShardPattern matches split GGUF shard names: "<prefix>-NNNNN-
	// of-MMMMM.gguf".
	scanShardPattern = regexp.MustCompile(`(?i)^(.+)-(\d{5})-of-(\d{5})\.gguf$`)
	// scanBpwPattern matches "4.6bpw" / "3.7bpw" style quant labels.
	scanBpwPattern = regexp.MustCompile(`(?i)(\d+(?:\.\d+)?)bpw`)
	// scanQuantTokenPattern matches quant-like filename tokens (Q4_K_M,
	// IQ4_XS, Q8_0, MXFP4, MXFP4_MOE, NVFP4, TQ1_0, TQ2_0, F8_E4M3,
	// PTQ1_0, F16, BF16, F32, ...).
	scanQuantTokenPattern = regexp.MustCompile(`(?i)^(?:iq[0-9][a-z0-9_]*|q[0-9][a-z0-9_]*|bf16|f16|f32|mxfp4_moe|mxfp4|nvfp4|tq[12]_0|f8_e4m3|ptq1_0)$`)
)

// ScanDirectory recursively scans rootDir for importable local models:
// standalone and split GGUF weight sets (with auto-paired mmproj
// companions) and safetensors snapshot directories. Hidden directories
// (".cache", ".git", ...) are skipped; non-standalone auxiliary GGUF files
// (imatrix calibration data, MTP / dflash draft heads — by name or by the
// GGUF header's dflash architecture, LoRA adapters, incomplete split sets)
// are recorded in Skipped with a clear reason instead of crashing the scan.
//
// An mmproj projector pairs with the weight group of its own directory;
// when its directory holds no weight group it instead pairs with the
// unambiguous weight group strictly BELOW it (the Hugging Face
// "<org>/<repo>-GGUF/<commit>/mmproj-*.gguf" layout around quantization
// subdirectories), and only projectors left without any partner are
// skipped.
//
// The top-level rootDir may itself be a symlink (it is followed); nested
// symlinks are not traversed. Candidates are returned in deterministic
// (alias) order with globally unique, router-safe aliases.
func ScanDirectory(rootDir string) (ScanResult, error) {
	if strings.TrimSpace(rootDir) == "" {
		return ScanResult{}, fmt.Errorf("modelstore: scan: directory path must not be empty")
	}
	abs, err := filepath.Abs(rootDir)
	if err != nil {
		return ScanResult{}, fmt.Errorf("modelstore: scan %q: %w", rootDir, err)
	}
	// Follow the top-level root symlink if needed.
	root, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return ScanResult{}, fmt.Errorf("modelstore: scan %q: %w", rootDir, err)
	}
	fi, err := os.Stat(root)
	if err != nil {
		return ScanResult{}, fmt.Errorf("modelstore: scan %q: %w", rootDir, err)
	}
	if !fi.IsDir() {
		return ScanResult{}, fmt.Errorf("modelstore: scan %q: not a directory", rootDir)
	}

	res := ScanResult{}
	run := &scanRun{root: root, res: &res}
	scanDirTree(root, run)
	// Ancestor pairing pass: projectors without a weight group in their own
	// directory pair with the unambiguous weight group strictly below them
	// (the Hugging Face "<org>/<repo>-GGUF/<commit>/mmproj-*.gguf" layout
	// around quantization subdirectories).
	run.pairPendingMMProjs()

	// Deterministic order + unique aliases.
	sort.Slice(res.Candidates, func(i, j int) bool {
		return res.Candidates[i].PrimaryPath < res.Candidates[j].PrimaryPath
	})
	disambiguateAliases(root, res.Candidates)
	sort.Slice(res.Candidates, func(i, j int) bool {
		return res.Candidates[i].Alias < res.Candidates[j].Alias
	})
	sort.Slice(res.Skipped, func(i, j int) bool { return res.Skipped[i].Path < res.Skipped[j].Path })
	return res, nil
}

// scanRun is one ScanDirectory walk: the result under construction plus the
// projector files that had no weight group in their own directory and are
// deferred to the ancestor pairing pass.
type scanRun struct {
	root    string
	res     *ScanResult
	pending []pendingMMProj
}

// pendingMMProj is one unpaired projector file awaiting the ancestor
// pairing pass, with the directory it was found in.
type pendingMMProj struct {
	path string
	dir  string
}

// scanDirTree scans one directory and recurses into its non-hidden
// subdirectories.
func scanDirTree(dir string, run *scanRun) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		run.res.Skipped = append(run.res.Skipped, ScannedFile{Path: dir, Reason: fmt.Sprintf("unreadable directory: %v", err)})
		return
	}
	scanOneDir(dir, entries, run)
	for _, e := range entries {
		if !e.IsDir() || isHiddenName(e.Name()) {
			continue
		}
		scanDirTree(filepath.Join(dir, e.Name()), run)
	}
}

// isHiddenName reports whether a directory or file name is hidden (starts
// with ".").
func isHiddenName(name string) bool {
	return strings.HasPrefix(name, ".")
}

// dirScan is one directory's classified contents.
type dirScan struct {
	// dir is the scanned directory's path (the ancestor pairing pass
	// needs it for projectors deferred out of this directory).
	dir string
	// weightGroups are the standalone/split GGUF weight groups, each with
	// its ordered shard paths and detected quant.
	weightGroups []scanWeightGroup
	// mmprojs are the projector GGUF files (never standalone weights).
	mmprojs []string
	// stWeights are the safetensors weight files present in the directory.
	stWeights []string
	// snapshot markers.
	hasConfig    bool
	hasTokenizer bool
}

// scanWeightGroup is one GGUF weight group: a single file or a complete
// split-shard set.
type scanWeightGroup struct {
	shardPaths []string
	quant      string
	// mmproj is the auto-paired projector file, when unambiguous.
	mmproj string
}

// scanOneDir classifies one directory's files into weight groups, projector
// files and safetensors snapshot markers, emitting candidates and skipped
// records.
func scanOneDir(dir string, entries []os.DirEntry, run *scanRun) {
	res := run.res
	ds := dirScan{dir: dir}
	for _, e := range entries {
		if e.IsDir() || isHiddenName(e.Name()) {
			continue
		}
		full := filepath.Join(dir, e.Name())
		// Accept symlinks that resolve to regular files (the import
		// canonicalizes them anyway); reject everything else.
		fi, serr := os.Stat(full)
		if serr != nil || !fi.Mode().IsRegular() {
			continue
		}
		name := e.Name()
		lower := strings.ToLower(name)
		switch {
		case strings.HasSuffix(lower, ".gguf"):
			// Keep optional downloads in immediate dflash/ and mtp/ directories
			// out of the standalone model list without misclassifying weights
			// stored under an unrelated ancestor folder name.
			kind := aliases.CompanionKind(name)
			if kind == "" && filepath.Dir(full) != run.root {
				parent := filepath.Base(filepath.Dir(full))
				if strings.EqualFold(parent, "dflash") || strings.EqualFold(parent, "mtp") {
					kind = aliases.CompanionKind(parent + "/" + name)
				}
			}
			switch {
			case strings.Contains(lower, "mmproj"):
				ds.mmprojs = append(ds.mmprojs, full)
			case kind == "imatrix":
				res.Skipped = append(res.Skipped, ScannedFile{Path: full, Reason: "calibration imatrix (not standalone weights)"})
			case kind == "mtp" || kind == "dflash":
				res.Skipped = append(res.Skipped, ScannedFile{Path: full, Reason: "MTP / speculative-decoding draft head (not standalone weights)"})
			case kind == "lora":
				res.Skipped = append(res.Skipped, ScannedFile{Path: full, Reason: "LoRA adapter (not standalone weights)"})
			default:
				if m := scanShardPattern.FindStringSubmatch(name); m != nil {
					// Collected into shard groups below.
					ds.weightGroups = append(ds.weightGroups, scanWeightGroup{shardPaths: []string{full}})
				} else {
					// Standalone GGUF: bounded header peek for projector
					// detection and metadata quant.
					info, perr := gguf.ParseFile(full)
					if perr != nil {
						res.Skipped = append(res.Skipped, ScannedFile{Path: full, Reason: fmt.Sprintf("invalid GGUF header: %v", perr)})
						continue
					}
					if info.IsProjector {
						res.Skipped = append(res.Skipped, ScannedFile{Path: full, Reason: "vision projector (GGUF header IsProjector)"})
						continue
					}
					if info.IsDrafter {
						// Speculative-decoding drafter (e.g. the Muse
						// Glimmer 1.5 DFlash-2 files) whose filename does
						// not say "dflash"/"mtp": still not standalone
						// weights.
						res.Skipped = append(res.Skipped, ScannedFile{Path: full, Reason: "speculative-decoding draft model (GGUF header IsDrafter)"})
						continue
					}
					ds.weightGroups = append(ds.weightGroups, scanWeightGroup{
						shardPaths: []string{full},
						quant:      detectQuant(name, info),
					})
				}
			}
		case strings.HasSuffix(lower, ".safetensors"):
			ds.stWeights = append(ds.stWeights, full)
		case name == aliases.ConfigFileName:
			ds.hasConfig = true
		case isTokenizerFileName(name):
			ds.hasTokenizer = true
		}
	}

	// Group split GGUF shards by (directory, prefix) and validate
	// completeness; incomplete groups are skipped, never fatal.
	ds.groupSplitShards(res)

	// Auto-pair the mmproj companion(s).
	ds.pairMMProj(run)

	// Emit one candidate per complete GGUF weight group.
	for _, g := range ds.weightGroups {
		stem := weightStem(g.shardPaths[0])
		var total int64
		for _, p := range append(append([]string(nil), g.shardPaths...), g.mmproj) {
			if p == "" {
				continue
			}
			if fi, serr := os.Stat(p); serr == nil {
				total += fi.Size()
			}
		}
		res.Candidates = append(res.Candidates, ScannedCandidate{
			PrimaryPath: g.shardPaths[0],
			ShardPaths:  append([]string(nil), g.shardPaths...),
			MMProjPath:  g.mmproj,
			DisplayName: stem,
			Alias:       sanitizeRepoName(stem),
			Quant:       g.quant,
			TotalBytes:  total,
			Format:      aliases.FormatGGUF,
		})
	}

	// Safetensors snapshot directory (only when no GGUF weight exists).
	if len(ds.weightGroups) == 0 && len(ds.stWeights) > 0 {
		if ds.hasConfig && ds.hasTokenizer {
			emitSafetensorsCandidate(dir, &ds, res)
		} else {
			for _, w := range ds.stWeights {
				res.Skipped = append(res.Skipped, ScannedFile{Path: w, Reason: "incomplete safetensors snapshot directory (missing config.json and/or tokenizer file)"})
			}
		}
	}
}

// isTokenizerFileName reports whether name is a recognized safetensors
// snapshot tokenizer file.
func isTokenizerFileName(name string) bool {
	for _, t := range aliases.SnapshotTokenizerFileNames() {
		if name == t {
			return true
		}
	}
	return false
}

// groupSplitShards merges same-prefix shard entries into complete groups
// and skips incomplete ones. Single-file groups pass through untouched.
func (ds *dirScan) groupSplitShards(res *ScanResult) {
	type groupKey struct{ prefix string }
	groups := map[groupKey][]string{}
	var singles []scanWeightGroup
	for _, g := range ds.weightGroups {
		p := g.shardPaths[0]
		if m := scanShardPattern.FindStringSubmatch(filepath.Base(p)); m != nil {
			key := groupKey{prefix: m[1]}
			groups[key] = append(groups[key], p)
			continue
		}
		singles = append(singles, g)
	}

	out := singles
	for _, paths := range groups {
		sort.Strings(paths)
		// Parse index/total of every present part; require identical
		// totals (>= 2) and contiguous 1..N with no gaps.
		totals := map[int]bool{}
		seen := map[int]bool{}
		valid := len(paths) >= 1
		for _, p := range paths {
			m := scanShardPattern.FindStringSubmatch(filepath.Base(p))
			idx, _ := strconv.Atoi(m[2])
			total, _ := strconv.Atoi(m[3])
			if total < 2 {
				valid = false
				break
			}
			totals[total] = true
			seen[idx] = true
		}
		if len(totals) != 1 {
			valid = false
		}
		var total int
		for t := range totals {
			total = t
		}
		if valid {
			for i := 1; i <= total; i++ {
				if !seen[i] {
					valid = false
					break
				}
			}
		}
		if valid && len(seen) != total {
			valid = false
		}
		if !valid {
			for _, p := range paths {
				res.Skipped = append(res.Skipped, ScannedFile{Path: p, Reason: "incomplete split GGUF shards"})
			}
			continue
		}
		// Ordered by shard index; peek the first shard's header for the
		// projector check and metadata quant.
		sort.Slice(paths, func(i, j int) bool {
			return shardIndexOfName(paths[i]) < shardIndexOfName(paths[j])
		})
		quant := ""
		if info, perr := gguf.ParseFile(paths[0]); perr == nil {
			if info.IsProjector {
				for _, p := range paths {
					res.Skipped = append(res.Skipped, ScannedFile{Path: p, Reason: "vision projector (GGUF header IsProjector)"})
				}
				continue
			}
			if info.IsDrafter {
				// Speculative-decoding drafter shard set (e.g. the Muse
				// Glimmer 1.5 DFlash-2 files) whose filenames do not say
				// "dflash"/"mtp": still not standalone weights.
				for _, p := range paths {
					res.Skipped = append(res.Skipped, ScannedFile{Path: p, Reason: "speculative-decoding draft model (GGUF header IsDrafter)"})
				}
				continue
			}
			quant = detectQuant(filepath.Base(paths[0]), info)
		}
		out = append(out, scanWeightGroup{shardPaths: paths, quant: quant})
	}
	ds.weightGroups = out
}

// pairMMProj attaches the projector file to a weight group: exactly one
// mmproj with exactly one weight group pairs unconditionally; with multiple
// weight groups it pairs only when the stem prefixes match exactly one
// group; anything else (no weight group, several projectors, ambiguous
// stems) is deferred or skipped with a clear reason — a wrong projector is
// NEVER attached. A projector with no weight group in its own directory is
// DEFERRED to the ancestor pairing pass (a projector in a parent directory
// may still own the unambiguous weight group below it, as in the Hugging
// Face "<org>/<repo>-GGUF/<commit>/mmproj-*.gguf" + quant-subdirectory
// layout); everything else is skipped here.
func (ds *dirScan) pairMMProj(run *scanRun) {
	if len(ds.mmprojs) == 0 {
		return
	}
	if len(ds.mmprojs) > 1 {
		for _, mm := range ds.mmprojs {
			run.res.Skipped = append(run.res.Skipped, ScannedFile{Path: mm, Reason: "multiple projector files in this directory (cannot auto-pair unambiguously)"})
		}
		ds.mmprojs = nil
		return
	}
	mm := ds.mmprojs[0]
	switch len(ds.weightGroups) {
	case 0:
		// Deferred: the ancestor pairing pass looks for an unambiguous
		// weight group strictly below this directory.
		run.pending = append(run.pending, pendingMMProj{path: mm, dir: ds.dir})
	case 1:
		ds.weightGroups[0].mmproj = mm
	default:
		core := mmprojCoreStem(filepath.Base(mm))
		matched, matches := -1, 0
		for i := range ds.weightGroups {
			if stemPrefixMatch(core, groupStem(ds.weightGroups[i].shardPaths[0])) {
				matched, matches = i, matches+1
			}
		}
		if matches == 1 {
			ds.weightGroups[matched].mmproj = mm
		} else {
			run.res.Skipped = append(run.res.Skipped, ScannedFile{Path: mm, Reason: "vision projector without an unambiguous weight model in this directory"})
		}
	}
	ds.mmprojs = nil
}

// pairPendingMMProjs runs the ancestor pairing pass over the whole scanned
// tree: every projector deferred because its own directory held no weight
// group is paired with the unpaired GGUF weight candidates strictly BELOW
// its directory. Exactly one candidate pairs unconditionally (the
// "<org>/<repo>-GGUF/<commit>/mmproj-*.gguf" + quant-subdirectory layout);
// several candidates pair only when the projector's stem prefixes match
// exactly one group; anything else is skipped with a clear reason — a wrong
// projector is NEVER attached. Projectors are processed deepest-directory
// first so the closest projector claims a candidate before any ancestor.
func (run *scanRun) pairPendingMMProjs() {
	if len(run.pending) == 0 {
		return
	}
	sort.Slice(run.pending, func(i, j int) bool {
		di := strings.Count(run.pending[i].dir, string(os.PathSeparator))
		dj := strings.Count(run.pending[j].dir, string(os.PathSeparator))
		if di != dj {
			return di > dj // deepest first
		}
		return run.pending[i].path < run.pending[j].path
	})
	for _, p := range run.pending {
		matches := run.unpairedCandidatesUnder(p.dir)
		switch len(matches) {
		case 0:
			run.res.Skipped = append(run.res.Skipped, ScannedFile{Path: p.path, Reason: "vision projector without a weight model in this directory"})
			continue
		case 1:
			run.attachMMProj(p.path, matches[0])
			continue
		}
		core := mmprojCoreStem(filepath.Base(p.path))
		sel, count := -1, 0
		for _, i := range matches {
			if stemPrefixMatch(core, groupStem(run.res.Candidates[i].PrimaryPath)) {
				sel, count = i, count+1
			}
		}
		if count == 1 {
			run.attachMMProj(p.path, sel)
		} else {
			run.res.Skipped = append(run.res.Skipped, ScannedFile{Path: p.path, Reason: "vision projector without an unambiguous weight model below this directory"})
		}
	}
}

// unpairedCandidatesUnder returns the indices of the GGUF weight candidates
// strictly inside dir that have no mmproj yet.
func (run *scanRun) unpairedCandidatesUnder(dir string) []int {
	var out []int
	for i := range run.res.Candidates {
		c := &run.res.Candidates[i]
		if c.Format != aliases.FormatGGUF || c.MMProjPath != "" {
			continue
		}
		if isUnderDir(dir, c.PrimaryPath) {
			out = append(out, i)
		}
	}
	return out
}

// attachMMProj pairs the projector file with one weight candidate and adds
// the projector's size to the candidate's total.
func (run *scanRun) attachMMProj(mmProjPath string, candidateIdx int) {
	c := &run.res.Candidates[candidateIdx]
	c.MMProjPath = mmProjPath
	if fi, err := os.Stat(mmProjPath); err == nil {
		c.TotalBytes += fi.Size()
	}
}

// isUnderDir reports whether path lies strictly inside dir (dir itself and
// anything above or beside it are excluded).
func isUnderDir(dir, path string) bool {
	rel, err := filepath.Rel(dir, filepath.Dir(path))
	if err != nil {
		return false
	}
	return rel != "." && rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator))
}

// emitSafetensorsCandidate emits one safetensors snapshot candidate for a
// complete snapshot directory.
func emitSafetensorsCandidate(dir string, ds *dirScan, res *ScanResult) {
	sort.Strings(ds.stWeights)
	primary := ""
	for _, w := range ds.stWeights {
		if filepath.Base(w) == aliases.SingleWeightsFileName {
			primary = w
			break
		}
	}
	if primary == "" {
		primary = ds.stWeights[0]
	}
	var total int64
	for _, w := range ds.stWeights {
		if fi, err := os.Stat(w); err == nil {
			total += fi.Size()
		}
	}
	name := filepath.Base(dir)
	res.Candidates = append(res.Candidates, ScannedCandidate{
		PrimaryPath: primary,
		ShardPaths:  append([]string(nil), ds.stWeights...),
		DisplayName: name,
		Alias:       sanitizeRepoName(name),
		Quant:       aliases.FormatSafetensors,
		TotalBytes:  total,
		Format:      aliases.FormatSafetensors,
	})
}

// weightStem returns the display stem of a weight group's first path: the
// shard prefix or the single-file basename without its ".gguf" extension
// (original spelling, never lowercased).
func weightStem(p string) string {
	b := filepath.Base(p)
	if m := scanShardPattern.FindStringSubmatch(b); m != nil {
		return m[1]
	}
	return strings.TrimSuffix(b, filepath.Ext(b))
}

// groupStem returns the lowercased weight stem of a group's first path.
func groupStem(p string) string {
	b := filepath.Base(p)
	if m := scanShardPattern.FindStringSubmatch(b); m != nil {
		return strings.ToLower(m[1])
	}
	return strings.ToLower(strings.TrimSuffix(b, filepath.Ext(b)))
}

// mmprojCoreStem strips the "mmproj" token from a projector basename so the
// remaining stem tokens can be matched against weight group stems.
func mmprojCoreStem(b string) string {
	stem := strings.ToLower(strings.TrimSuffix(b, filepath.Ext(b)))
	var tokens []string
	for _, t := range strings.FieldsFunc(stem, func(r rune) bool { return r == '-' || r == '_' || r == '.' }) {
		if t != "mmproj" {
			tokens = append(tokens, t)
		}
	}
	return strings.Join(tokens, "-")
}

// stemPrefixMatch reports whether two stems share a common prefix covering
// at least one full "-"-delimited token of the shorter stem (so
// "qwen3-8b-f16" matches "qwen3-8b-q4_k_m" but bare "f16" never does).
func stemPrefixMatch(a, b string) bool {
	if a == "" || b == "" {
		return false
	}
	i := 0
	for i < len(a) && i < len(b) && a[i] == b[i] {
		i++
	}
	prefix := a[:i]
	prefix = strings.TrimRight(prefix, "-_.")
	if prefix == "" {
		return false
	}
	// The shared prefix must cover at least one complete token.
	return strings.Contains(prefix, "-") || len(prefix) >= 3
}

// detectQuant extracts the quantization label of a GGUF weight file: the
// "N.Nbpw" label from the filename when present, else the first quant-like
// "-"-delimited filename token, else the parsed header's file type (only
// when the header actually declares general.file_type).
func detectQuant(fileName string, info gguf.Info) string {
	if m := scanBpwPattern.FindStringSubmatch(fileName); m != nil {
		return strings.ToLower(m[1]) + "bpw"
	}
	stem := strings.TrimSuffix(fileName, filepath.Ext(fileName))
	if m := scanShardPattern.FindStringSubmatch(filepath.Base(fileName)); m != nil {
		stem = m[1]
	}
	for _, tok := range strings.Split(stem, "-") {
		if tok != "" && scanQuantTokenPattern.MatchString(tok) {
			return strings.ToUpper(tok)
		}
	}
	if info.HasFileType {
		return info.QuantType
	}
	return ""
}

// disambiguateAliases guarantees globally unique aliases: a colliding alias
// is re-derived with the directory segment(s) above the file prefixed. The
// immediate parent directory is the normal choice ("<parent>-<alias>");
// when the parent directory name already contains the alias stem — the
// Hugging Face "<org>/<repo>-GGUF/<repo>.gguf" layout, where the folder
// just repeats the repo name — one more segment up (stopping strictly
// below root) yields the distinct org prefix ("<org>-<alias>") instead of
// repeating the repo name twice. A still-colliding alias gets a numeric
// suffix. Processing order is the (already sorted) candidate order, so the
// result is deterministic.
func disambiguateAliases(root string, candidates []ScannedCandidate) {
	counts := map[string]int{}
	for _, c := range candidates {
		counts[c.Alias]++
	}
	used := map[string]bool{}
	for i := range candidates {
		c := &candidates[i]
		desired := c.Alias
		if counts[desired] > 1 {
			desired = prefixedAlias(root, c.PrimaryPath, desired)
		}
		for used[desired] {
			desired += "-2"
		}
		used[desired] = true
		c.Alias = desired
	}
}

// prefixedAlias derives the directory-prefixed alias of one colliding
// candidate: "<parent>-<alias>" normally, or "<org>-<alias>" when the
// parent directory name already contains the alias stem (a "<repo>-GGUF"
// folder around "<repo>.gguf") and a distinct org segment exists strictly
// below root.
func prefixedAlias(root, primaryPath, alias string) string {
	dir := filepath.Dir(primaryPath)
	parent := sanitizeRepoName(filepath.Base(dir))
	if parent != alias && strings.Contains(parent, alias) {
		// The parent folder just repeats the repo name; prefer the org
		// segment above it when there is one below root.
		if orgDir := filepath.Dir(dir); belowRoot(root, orgDir) {
			if org := sanitizeRepoName(filepath.Base(orgDir)); org != "" && org != parent {
				return org + "-" + alias
			}
		}
	}
	if parent == alias {
		return alias
	}
	return parent + "-" + alias
}

// belowRoot reports whether path is strictly inside root (root itself and
// anything above it are excluded).
func belowRoot(root, path string) bool {
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	return rel != "." && rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator))
}
