// Package adapters defines the frozen runtime contract between the
// llm-manager control plane and inference engines (ARCHITECTURE.md §7,
// §9; docs/contracts/runtime-adapter.md).
//
// The contract covers the normalized workload handed to an adapter, the
// engine capability record used for pre-spawn validation, the narrow
// Adapter interface (argv construction, health polling, stderr error
// classification), the instance lifecycle (states, events, exit results),
// the ProcessHandle / WorkloadLoader seams consumed by the CLI (1L), the
// supervisor (1M) and the router (1N), and deterministic residency keys so
// incompatible profiles never share a process.
//
// This package is stdlib-only and dependency-free by contract: it imports
// only the standard library and internal/store (the frozen 1A model-set
// types).
package adapters

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/store"
)

// Engine origins (EngineRef.Origin). "external" identifies a user-managed
// executable (--engine-bin, ARCHITECTURE.md §2/§5); it can never appear on
// a registry artifact. "prebuilt-upstream" identifies an engine installed
// directly from a verified official upstream release (mode = "prebuilt",
// owner-approved Option 1 amendment, ARCHITECTURE.md §1/§4/§5).
const (
	OriginRegistry         = "registry"
	OriginLocalBuild       = "local-build"
	OriginExternal         = "external"
	OriginPrebuiltUpstream = "prebuilt-upstream"
)

// Engine linkage classes (ARCHITECTURE.md §5). "external" is an
// import-side classification with no static guarantee; registry artifacts
// are only "fully-static" or "driver-dependent". "prebuilt-upstream"
// (owner-approved Option 1 amendment) classifies verified official
// upstream Linux release binaries consumed directly: host glibc/C/C++
// runtime + the per-backend OS GPU driver + self-contained upstream .so
// files strictly inside the immutable install directory.
const (
	LinkageFullyStatic      = "fully-static"
	LinkageDriverDependent  = "driver-dependent"
	LinkageExternal         = "external"
	LinkagePrebuiltUpstream = "prebuilt-upstream"
)

// Member roles for resolved workload members. Workstream 1L maps the
// store-level roles ("model", "mmproj", store-layout.md §3.3) onto these
// adapter roles when building a Workload: a single store "model" member
// becomes RoleWeights, split shards become RoleWeightsShard, and "mmproj"
// stays RoleMMProj. RoleConfig / RoleTokenizer are reserved for later
// safetensors snapshot sets (ARCHITECTURE.md §11, 3A).
const (
	RoleWeights      = "weights"
	RoleWeightsShard = "weights-shard"
	RoleMMProj       = "mmproj"
	RoleConfig       = "config"
	RoleTokenizer    = "tokenizer"
)

// validMemberRoles is the closed set of resolved-member roles.
var validMemberRoles = map[string]bool{
	RoleWeights:      true,
	RoleWeightsShard: true,
	RoleMMProj:       true,
	RoleConfig:       true,
	RoleTokenizer:    true,
}

// EngineRef identifies the engine executable a workload runs with. It is
// the adapter-side projection of a verified registry artifact (0B) or an
// installed engine package (1A engineInventory.json), plus the external
// --engine-bin classification.
type EngineRef struct {
	// Digest is the archive/install digest identifying the verified
	// package (registry artifact sha256, local-build digest, or the
	// content digest of an external binary). 64-char lowercase hex.
	Digest string `json:"digest"`
	// ExecutableSHA256 is the SHA-256 of the engine executable binary.
	ExecutableSHA256 string `json:"executable_sha256"`
	// ExecutablePath is the validated absolute path of the engine
	// executable to spawn.
	ExecutablePath string `json:"executable_path"`
	// Name is the engine family identifier (e.g. "llama.cpp").
	Name string `json:"name"`
	// Variant is the variant slug (e.g. "cpu-generic", "cuda12").
	Variant string `json:"variant"`
	// Version identifies upstream plus recipe revision (e.g. "b13449-r1").
	Version string `json:"version"`
	// Adapter is the adapter identifier (e.g. "llama-server").
	Adapter string `json:"adapter"`
	// AdapterVersion is the adapter contract version (1 in v1).
	AdapterVersion int `json:"adapter_version"`
	// Backend is "cpu", "cuda", "vulkan", "sycl", "rocm" or "metal" for registry/local-build/
	// prebuilt-upstream engines; may be empty for external binaries with
	// unknown backend.
	Backend string `json:"backend"`
	// Linkage is one of the ARCHITECTURE.md §5 classes.
	Linkage string `json:"linkage"`
	// Origin is "registry", "local-build", "prebuilt-upstream" or
	// "external".
	Origin string `json:"origin"`
	// Features are the engine-advertised capability feature slugs
	// (registry-schema.md §4.3, e.g. "chat", "embeddings").
	Features []string `json:"features"`
	// SupportedArchitectures carries the 0B/1A distinction: nil =
	// compatibility UNKNOWN (no tested model architectures reported),
	// empty non-nil slice = tested, no model architectures verified as
	// supported (negative evidence). Never conflate the two.
	SupportedArchitectures []string `json:"supported_architectures"`
}

// RuntimeOptions is the normalized runtime profile of a workload. The
// manager owns option semantics (ARCHITECTURE.md §7): adapters translate
// these fields into engine-specific argv, never the other way around.
//
// Pointer fields distinguish "unset" from an explicit value:
//   - GPULayers: nil = auto (engine default), 0 = CPU only, -1 = all
//     layers, n > 0 = exactly n layers offloaded.
//   - FlashAttention: nil = engine default, false = off, true = on.
type RuntimeOptions struct {
	// ContextSize is the context window in tokens (0 = engine default).
	ContextSize int `json:"context_size"`
	// Threads is the CPU thread count (0 = engine default).
	Threads int `json:"threads"`
	// GPULayers controls layer offload: nil = auto, 0 = CPU only,
	// -1 = all layers, n > 0 = n layers.
	GPULayers *int `json:"gpu_layers"`
	// ParallelSlots is the number of parallel request slots
	// (0 = engine default).
	ParallelSlots int `json:"parallel_slots"`
	// BatchSize is the logical batch size (0 = engine default).
	BatchSize int `json:"batch_size"`
	// FlashAttention enables flash attention when explicitly true.
	FlashAttention *bool `json:"flash_attention"`
	// KVCacheTypeK is the K-cache quantization type ("" = engine
	// default; "f16"/"bf16" mean unquantized).
	KVCacheTypeK string `json:"kv_cache_type_k"`
	// KVCacheTypeV is the V-cache quantization type ("" = engine
	// default; "f16"/"bf16" mean unquantized).
	KVCacheTypeV string `json:"kv_cache_type_v"`
	// Embeddings requests an embeddings-capable workload.
	Embeddings bool `json:"embeddings"`
	// Vision requests a vision workload (requires an mmproj member).
	Vision bool `json:"vision"`
	// ExtraArgs are additional engine arguments appended verbatim to
	// the argv. Validated: no NUL bytes.
	ExtraArgs []string `json:"extra_args"`
}

// ResolvedMember is one materialized model file member with its resolved
// absolute path, ready for the engine to consume.
type ResolvedMember struct {
	// Role is one of RoleWeights, RoleWeightsShard, RoleMMProj,
	// RoleConfig, RoleTokenizer.
	Role string `json:"role"`
	// RelativePath is the member path relative to the model set base
	// directory (preserved so engines can discover siblings by
	// convention, ARCHITECTURE.md §3).
	RelativePath string `json:"relative_path"`
	// AbsPath is the validated absolute path of the member file.
	AbsPath string `json:"abs_path"`
	// Size is the file size in bytes.
	Size int64 `json:"size"`
	// SHA256 is the content digest of the member file.
	SHA256 string `json:"sha256"`
}

// Workload is one fully resolved, spawn-ready unit of work: a model file
// set, its resolved members, the selected engine and the normalized runtime
// options. Adapters, the supervisor and the router all consume Workload;
// nothing downstream re-resolves references or guesses paths.
type Workload struct {
	// ID uniquely identifies this workload instance request.
	ID string `json:"id"`
	// ModelSet is the immutable model file set the workload runs
	// (store-layout.md §3.3). Its SetDigest is the model identity.
	ModelSet store.ModelSet `json:"model_set"`
	// Members are the resolved members with absolute paths.
	Members []ResolvedMember `json:"members"`
	// Engine is the selected engine executable reference.
	Engine EngineRef `json:"engine"`
	// Options is the normalized runtime profile.
	Options RuntimeOptions `json:"options"`
	// PublicModelID is the router-facing model ID (downloadableModels
	// catalog ID) this workload serves, when started by the router. It
	// is deliberately NOT part of the residency key: one resident engine
	// may serve several public IDs via TranslateModelID.
	PublicModelID string `json:"public_model_id"`
}

// shardPattern matches split GGUF shard naming such as
// "model-00001-of-00004.gguf" (ARCHITECTURE.md §3).
var shardPattern = regexp.MustCompile(`-(\d{5})-of-(\d{5})`)

// shardInfo extracts the (number, total) pair from a shard member relative
// path, e.g. "model-00001-of-00004.gguf" → (1, 4, true).
func shardInfo(relativePath string) (int, int, bool) {
	m := shardPattern.FindStringSubmatch(filepath.Base(relativePath))
	if m == nil {
		return 0, 0, false
	}
	num, err1 := strconv.Atoi(m[1])
	total, err2 := strconv.Atoi(m[2])
	if err1 != nil || err2 != nil || total < 1 {
		return 0, 0, false
	}
	return num, total, true
}

// Validate checks the full workload contract: identity fields, engine
// reference, resolved members, option ranges and argv sanity. It is the
// gate every consumer (adapter BuildCmd, supervisor spawn, loader Start)
// must pass before use; ValidateWorkload layers capability checks on top.
func (w Workload) Validate() error {
	if w.ID == "" {
		return fmt.Errorf("adapters: workload id is empty")
	}
	if !isSHA256Hex(w.ModelSet.SetDigest) {
		return fmt.Errorf("adapters: workload %q: model set digest %q is not 64-char lowercase hex", w.ID, w.ModelSet.SetDigest)
	}
	if err := w.Engine.validate(); err != nil {
		return fmt.Errorf("adapters: workload %q: engine: %w", w.ID, err)
	}
	if len(w.Members) == 0 {
		return fmt.Errorf("adapters: workload %q: no resolved members", w.ID)
	}
	seenRel := make(map[string]bool, len(w.Members))
	seenAbs := make(map[string]bool, len(w.Members))
	for i, m := range w.Members {
		if !validMemberRoles[m.Role] {
			return fmt.Errorf("adapters: workload %q: member %d has invalid role %q", w.ID, i, m.Role)
		}
		if m.RelativePath == "" {
			return fmt.Errorf("adapters: workload %q: member %d has empty relative path", w.ID, i)
		}
		if filepath.IsAbs(m.RelativePath) {
			return fmt.Errorf("adapters: workload %q: member %q has absolute relative path", w.ID, m.RelativePath)
		}
		for _, seg := range strings.Split(m.RelativePath, "/") {
			if seg == "" || seg == "." || seg == ".." {
				return fmt.Errorf("adapters: workload %q: member %q has unsafe path segment", w.ID, m.RelativePath)
			}
		}
		if strings.Contains(m.RelativePath, `\`) {
			return fmt.Errorf("adapters: workload %q: member %q contains backslash", w.ID, m.RelativePath)
		}
		if hasControlChars(m.RelativePath) {
			return fmt.Errorf("adapters: workload %q: member %q contains control characters", w.ID, m.RelativePath)
		}
		if err := validateAbsPath(m.AbsPath); err != nil {
			return fmt.Errorf("adapters: workload %q: member %q: %w", w.ID, m.RelativePath, err)
		}
		if m.Size < 0 {
			return fmt.Errorf("adapters: workload %q: member %q has negative size %d", w.ID, m.RelativePath, m.Size)
		}
		if !isSHA256Hex(m.SHA256) {
			return fmt.Errorf("adapters: workload %q: member %q sha256 %q is not 64-char lowercase hex", w.ID, m.RelativePath, m.SHA256)
		}
		relKey := m.Role + "\x00" + m.RelativePath
		if seenRel[relKey] {
			return fmt.Errorf("adapters: workload %q: duplicate member (role=%q, relative_path=%q)", w.ID, m.Role, m.RelativePath)
		}
		seenRel[relKey] = true
		if seenAbs[m.AbsPath] {
			return fmt.Errorf("adapters: workload %q: duplicate member absolute path %q", w.ID, m.AbsPath)
		}
		seenAbs[m.AbsPath] = true
	}
	if err := w.Options.validate(); err != nil {
		return fmt.Errorf("adapters: workload %q: options: %w", w.ID, err)
	}
	if w.Options.Vision && w.ModelSet.Format != "safetensors" {
		if _, ok := w.MMProjPath(); !ok {
			return fmt.Errorf("adapters: workload %q: vision workload has no mmproj member", w.ID)
		}
	}
	return nil
}

// validate checks the engine reference invariants.
func (e EngineRef) validate() error {
	if e.Name == "" {
		return fmt.Errorf("engine name is empty")
	}
	if !isSHA256Hex(e.Digest) {
		return fmt.Errorf("engine digest %q is not 64-char lowercase hex", e.Digest)
	}
	if e.ExecutableSHA256 != "" && !isSHA256Hex(e.ExecutableSHA256) {
		return fmt.Errorf("engine executable_sha256 %q is not 64-char lowercase hex", e.ExecutableSHA256)
	}
	if err := validateAbsPath(e.ExecutablePath); err != nil {
		return fmt.Errorf("executable path: %w", err)
	}
	if e.Adapter == "" {
		return fmt.Errorf("adapter name is empty")
	}
	if e.AdapterVersion < 1 {
		return fmt.Errorf("adapter version %d must be >= 1", e.AdapterVersion)
	}
	switch e.Origin {
	case OriginRegistry, OriginLocalBuild, OriginExternal, OriginPrebuiltUpstream:
	default:
		return fmt.Errorf("origin %q must be \"registry\", \"local-build\", \"prebuilt-upstream\" or \"external\"", e.Origin)
	}
	switch e.Linkage {
	case store.LinkageManagedPython:
		if e.Name != "vllm" || e.Adapter != "vllm" || (e.Backend != "cuda" && e.Backend != "cpu" && e.Backend != "metal" && e.Backend != "sycl" && e.Backend != "rocm") || (e.Origin != OriginPrebuiltUpstream && e.Origin != OriginRegistry) {
			return fmt.Errorf("unsupported managed Python engine %q", e.Name)
		}
	case LinkageFullyStatic, LinkageDriverDependent, LinkageExternal, LinkagePrebuiltUpstream:
	default:
		return fmt.Errorf("linkage %q must be \"fully-static\", \"driver-dependent\", \"prebuilt-upstream\", \"managed-python\" or \"external\"", e.Linkage)
	}
	if e.Origin != OriginExternal {
		switch e.Backend {
		case "cpu", "cuda", "vulkan", "sycl", "rocm", "metal":
		default:
			return fmt.Errorf("backend %q must be \"cpu\", \"cuda\", \"vulkan\", \"sycl\", \"rocm\" or \"metal\" for origin %q", e.Backend, e.Origin)
		}
	}
	if hasControlChars(e.Name) || hasControlChars(e.Variant) || hasControlChars(e.Version) {
		return fmt.Errorf("engine name, variant or version contains control characters")
	}
	return nil
}

// validate checks the normalized option ranges and argv sanity.
func (o RuntimeOptions) validate() error {
	if o.ContextSize < 0 {
		return fmt.Errorf("context size %d must be >= 0", o.ContextSize)
	}
	if o.Threads < 0 {
		return fmt.Errorf("threads %d must be >= 0", o.Threads)
	}
	if o.GPULayers != nil && *o.GPULayers < -1 {
		return fmt.Errorf("gpu layers %d must be >= -1", *o.GPULayers)
	}
	if o.ParallelSlots < 0 {
		return fmt.Errorf("parallel slots %d must be >= 0", o.ParallelSlots)
	}
	if o.BatchSize < 0 {
		return fmt.Errorf("batch size %d must be >= 0", o.BatchSize)
	}
	if hasControlChars(o.KVCacheTypeK) {
		return fmt.Errorf("kv cache type k %q contains control characters", o.KVCacheTypeK)
	}
	if hasControlChars(o.KVCacheTypeV) {
		return fmt.Errorf("kv cache type v %q contains control characters", o.KVCacheTypeV)
	}
	for i, arg := range o.ExtraArgs {
		if strings.ContainsRune(arg, 0) {
			return fmt.Errorf("extra arg %d contains a NUL byte", i)
		}
	}
	return nil
}

// PrimaryWeightsPath returns the absolute path of the primary weights file:
// the single RoleWeights member, or the first shard (00001-of-*) of a split
// set. Engines discover the remaining shards by convention from that path
// (ARCHITECTURE.md §3: "Preserve directory names so engines can discover
// siblings by convention").
func (w Workload) PrimaryWeightsPath() (string, error) {
	var single []string
	var firstShard string
	shards := 0
	for _, m := range w.Members {
		switch m.Role {
		case RoleWeights:
			single = append(single, m.AbsPath)
		case RoleWeightsShard:
			num, _, ok := shardInfo(m.RelativePath)
			if !ok {
				return "", fmt.Errorf("adapters: workload %q: weights shard %q does not match -NNNNN-of-MMMMM naming", w.ID, m.RelativePath)
			}
			shards++
			if num == 1 {
				firstShard = m.AbsPath
			}
		}
	}
	switch {
	case len(single) == 1:
		return single[0], nil
	case len(single) > 1:
		return "", fmt.Errorf("adapters: workload %q: %d weights members, expected exactly one", w.ID, len(single))
	case firstShard != "":
		return firstShard, nil
	case shards > 0:
		return "", fmt.Errorf("adapters: workload %q: split set has no 00001-of-* first shard", w.ID)
	default:
		return "", fmt.Errorf("adapters: workload %q: no weights member", w.ID)
	}
}

// MMProjPath returns the absolute path of the vision projector member, if
// the workload has one.
func (w Workload) MMProjPath() (string, bool) {
	for _, m := range w.Members {
		if m.Role == RoleMMProj {
			return m.AbsPath, true
		}
	}
	return "", false
}

// ResidencyKey returns the deterministic residency key of the workload: the
// lowercase hex SHA-256 of a canonical encoding over the model set digest,
// the engine digest and executable path, and the normalized runtime options
// (ARCHITECTURE.md §9: "Key residency by model digest, engine digest and
// effective options so incompatible profiles never share a process").
//
// The canonical encoding is injective: every string field is
// length-prefixed, nil-vs-set pointer options are distinguished, and the
// extra-args list is count-prefixed. The same workload always yields the
// same key; any change to the set digest, engine digest, executable path or
// one option field yields a different key. PublicModelID is deliberately
// excluded: one resident engine may serve several public IDs.
func (w Workload) ResidencyKey() string {
	h := sha256.New()
	writeKeyString(h, "set", w.ModelSet.SetDigest)
	writeKeyString(h, "engine", w.Engine.Digest)
	writeKeyString(h, "exe", w.Engine.ExecutablePath)
	o := &w.Options
	keyPrintf(h, "ctx=%d\n", o.ContextSize)
	keyPrintf(h, "threads=%d\n", o.Threads)
	keyPrintf(h, "slots=%d\n", o.ParallelSlots)
	keyPrintf(h, "batch=%d\n", o.BatchSize)
	if o.GPULayers == nil {
		keyPrintf(h, "gpu=auto\n")
	} else {
		keyPrintf(h, "gpu=%d\n", *o.GPULayers)
	}
	switch {
	case o.FlashAttention == nil:
		keyPrintf(h, "flash=unset\n")
	case !*o.FlashAttention:
		keyPrintf(h, "flash=off\n")
	default:
		keyPrintf(h, "flash=on\n")
	}
	writeKeyString(h, "kvc", o.KVCacheTypeK)
	writeKeyString(h, "kvv", o.KVCacheTypeV)
	writeKeyBool(h, "emb", o.Embeddings)
	writeKeyBool(h, "vis", o.Vision)
	keyPrintf(h, "extra=%d\n", len(o.ExtraArgs))
	for i, arg := range o.ExtraArgs {
		writeKeyString(h, fmt.Sprintf("arg%d", i), arg)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// keyPrintf writes one canonical residency-key line. hash.Hash writes never
// fail, so the error is intentionally discarded.
func keyPrintf(h io.Writer, format string, args ...any) {
	_, _ = fmt.Fprintf(h, format, args...)
}

// writeKeyString writes one length-prefixed string line: <key>=<len>:<raw>\n.
func writeKeyString(h io.Writer, key, value string) {
	keyPrintf(h, "%s=%d:%s\n", key, len(value), value)
}

// writeKeyBool writes one boolean line: <key>=0|1\n.
func writeKeyBool(h io.Writer, key string, value bool) {
	if value {
		keyPrintf(h, "%s=1\n", key)
		return
	}
	keyPrintf(h, "%s=0\n", key)
}

// validateAbsPath checks that p is a clean absolute path without NUL or
// control characters.
func validateAbsPath(p string) error {
	if p == "" {
		return fmt.Errorf("path is empty")
	}
	if !filepath.IsAbs(p) {
		return fmt.Errorf("path %q is not absolute", p)
	}
	if filepath.Clean(p) != p {
		return fmt.Errorf("path %q is not canonical", p)
	}
	if hasControlChars(p) {
		return fmt.Errorf("path %q contains control characters", p)
	}
	return nil
}

// hasControlChars reports whether s contains any C0 control character or
// DEL (bytes 0x00–0x1F, 0x7F).
func hasControlChars(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return true
		}
	}
	return false
}

// isSHA256Hex reports whether s is a 64-character lowercase hex SHA-256.
func isSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
