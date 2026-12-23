package installer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

// This file implements workstream 2B: local staged build ingestion
// (ARCHITECTURE.md §11 phase 2, 2B: "Container-backed engine build → locally
// identified package with provenance, distinct from signed releases").
//
// A local build produces the staged output layout of the frozen build
// harness (recipe-schema.md §10):
//
//	<stagedDir>/
//	  <executable>              # [package].executable, e.g. llama-server
//	  licenses/                 # copies of every [package].license_files entry
//	  meta.json                 # provenance record (recipe-schema.md §10)
//	  manifest.unsigned.json    # unsigned release manifest (recipe-schema.md §10)
//
// InstallLocalBuild strictly validates that layout (schema, identity,
// conditional compatibility fields, safe paths, executable size + SHA-256
// re-hash, license presence), computes a deterministic domain-separated
// local digest, stages and atomically promotes the package under
// engines/<name>/<variant>/<version>/<localDigest>/, and commits
// knownRecipes.json → engineInventory.json in the canonical lock order.
// The resulting install carries Origin "local-build" and is strictly
// distinct from signed registry archives: it is never authorized by the
// registry index (nothing about it is signed) and its digest is
// domain-separated so it can never collide with a registry archive digest.

// LocalBuildOptions controls one InstallLocalBuild call.
type LocalBuildOptions struct {
	// Activate promotes the new install to the family's active pointer
	// after installation. The FIRST install for a (name, variant) family
	// activates automatically when no active pointer exists yet; later
	// installs stage alongside the active engine unless Activate is true
	// — the exact same pin/activation rules as registry Install
	// (ARCHITECTURE.md §6).
	Activate bool
	// Force overrides a pin on a different digest during activation.
	Force bool
	// LocallyOptimized records that this build was compiled with local
	// native tuning (host-native code generation, e.g. -march=native or
	// GGML_NATIVE=ON). When true — or when the staged meta.json build
	// arguments reveal native tuning — the immutable install records the
	// distinction (local-build.json) so a locally optimized package is
	// clearly distinguished from a portable build.
	LocallyOptimized bool
}

// LocalBuildProvenanceName is the additional provenance file inside every
// local-build install directory.
const LocalBuildProvenanceName = "local-build.json"

// LocalBuildProvenance is the additional provenance record carried by every
// local-build install. The frozen engineInventory/knownRecipes schemas carry
// no field for the native-tuning distinction, so it is recorded here, inside
// the immutable install directory, beside the staged provenance files
// (meta.json / manifest.unsigned.json).
type LocalBuildProvenance struct {
	Schema           int    `json:"schema"`
	Name             string `json:"name"`
	Variant          string `json:"variant"`
	Version          string `json:"version"`
	Digest           string `json:"digest"`
	ExecutableSHA256 string `json:"executable_sha256"`
	LocallyOptimized bool   `json:"locally_optimized"`
	RecordedAt       string `json:"recorded_at"`
}

// ReadLocalBuildProvenance reads the local-build provenance record from an
// install directory.
func ReadLocalBuildProvenance(installDir string) (LocalBuildProvenance, error) {
	var prov LocalBuildProvenance
	data, err := os.ReadFile(filepath.Join(installDir, LocalBuildProvenanceName))
	if err != nil {
		return prov, fmt.Errorf("installer: read local-build provenance %s: %w", installDir, err)
	}
	if err := json.Unmarshal(data, &prov); err != nil {
		return prov, fmt.Errorf("installer: parse local-build provenance %s: %w", installDir, err)
	}
	return prov, nil
}

// LocalBuildDigest returns the deterministic immutable local-build digest:
// the 64-hex SHA-256 over the canonical encoding
// "local-build\x00" + executable_sha256 + "\x00" + meta_sha256. The
// "local-build" domain prefix makes local digests strictly distinct from
// signed registry archive digests even for byte-identical content.
func LocalBuildDigest(executableSHA256, metaSHA256 string) string {
	h := sha256.New()
	_, _ = h.Write([]byte("local-build\x00"))
	_, _ = h.Write([]byte(executableSHA256))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(metaSHA256))
	return hex.EncodeToString(h.Sum(nil))
}

// stagedManifest is the frozen staged output manifest
// (recipe-schema.md §10, manifest.unsigned.json). It carries exactly the
// shared compatibility vocabulary so the local-build → store mapping is
// mechanical; unknown fields are rejected (strict staged-output contract).
type stagedManifest struct {
	Schema           int               `json:"schema"`
	Name             string            `json:"name"`
	Variant          string            `json:"variant"`
	UpstreamVersion  string            `json:"upstream_version"`
	Commit           string            `json:"commit"`
	RecipeRevision   int               `json:"recipe_revision"`
	Mode             string            `json:"mode"`
	Adapter          string            `json:"adapter"`
	AdapterVersion   int               `json:"adapter_version"`
	Executable       string            `json:"executable"`
	OS               string            `json:"os"`
	Arch             string            `json:"arch"`
	Backend          string            `json:"backend"`
	Linkage          string            `json:"linkage"`
	CPUFeatures      []string          `json:"cpu_features"`
	Formats          []string          `json:"formats"`
	GlibcMin         string            `json:"glibc_min,omitempty"`
	CUDA             *store.CudaInfo   `json:"cuda,omitempty"`
	Vulkan           *store.VulkanInfo `json:"vulkan,omitempty"`
	SYCL             *store.SYCLInfo   `json:"sycl,omitempty"`
	ROCM             *store.ROCmInfo   `json:"rocm,omitempty"`
	ExecutableSHA256 string            `json:"executable_sha256"`
	ExecutableSize   int64             `json:"executable_size"`
	LicenseFiles     []string          `json:"license_files"`
}

// compatibility projects the manifest onto the shared compatibility
// vocabulary (frozen identically across recipe schema v1 §8 and registry
// schema v1 §4), whose Validate enforces the conditional glibc_min / cuda /
// vulkan rules.
func (m *stagedManifest) compatibility() store.CompatibilitySummary {
	return store.CompatibilitySummary{
		OS:          m.OS,
		Arch:        m.Arch,
		Backend:     m.Backend,
		Linkage:     m.Linkage,
		CPUFeatures: m.CPUFeatures,
		Formats:     m.Formats,
		GlibcMin:    m.GlibcMin,
		CUDA:        m.CUDA,
		Vulkan:      m.Vulkan,
		SYCL:        m.SYCL,
		ROCM:        m.ROCM,
	}
}

// validate checks the manifest against the frozen staged-output contract.
func (m *stagedManifest) validate() error {
	if m.Schema != 1 {
		return fmt.Errorf("installer: manifest schema is %d, want 1", m.Schema)
	}
	if m.Name == "" || m.Variant == "" {
		return errors.New("installer: manifest name and variant must be non-empty")
	}
	if m.UpstreamVersion == "" {
		return errors.New("installer: manifest upstream_version must be non-empty")
	}
	if !isHex40(m.Commit) {
		return fmt.Errorf("installer: manifest commit %q must be a full 40-character lowercase hex SHA", m.Commit)
	}
	if m.RecipeRevision < 1 {
		return fmt.Errorf("installer: manifest recipe_revision %d must be >= 1", m.RecipeRevision)
	}
	if m.Mode != store.ModeBuild && m.Mode != store.ModePrebuilt {
		return fmt.Errorf("installer: manifest mode %q must be \"build\" or \"prebuilt\"", m.Mode)
	}
	if m.Adapter == "" {
		return errors.New("installer: manifest adapter must be non-empty")
	}
	if m.AdapterVersion < 1 {
		return fmt.Errorf("installer: manifest adapter_version %d must be >= 1", m.AdapterVersion)
	}
	if err := validateSafeBasename(m.Executable); err != nil {
		return fmt.Errorf("installer: manifest executable: %w", err)
	}
	if len(m.LicenseFiles) == 0 {
		return errors.New("installer: manifest license_files must be non-empty")
	}
	seenBases := make(map[string]bool, len(m.LicenseFiles))
	for _, lf := range m.LicenseFiles {
		if err := validateSafeRelPath(lf); err != nil {
			return fmt.Errorf("installer: manifest license_files entry %q: %w", lf, err)
		}
		// The staged licenses/ directory is flat and basenames are unique
		// by the recipe schema rule (recipe-schema.md §5.4).
		base := filepath.Base(filepath.FromSlash(lf))
		if seenBases[base] {
			return fmt.Errorf("installer: manifest license_files: duplicate basename %q", base)
		}
		seenBases[base] = true
	}
	if !isHex64(m.ExecutableSHA256) {
		return errors.New("installer: manifest executable_sha256 must be 64-character lowercase hex")
	}
	if m.ExecutableSize < 1 {
		return fmt.Errorf("installer: manifest executable_size %d must be >= 1", m.ExecutableSize)
	}
	if m.Linkage == store.LinkageManagedPython {
		return errors.New("installer: managed Python requires direct prebuilt installation")
	}
	compat := m.compatibility()
	if err := compat.Validate(); err != nil {
		return fmt.Errorf("installer: manifest compatibility: %w", err)
	}
	return nil
}

// stagedMeta is the provenance record (recipe-schema.md §10, meta.json). The
// contract says it records "at minimum" the listed fields, so unknown fields
// are tolerated (unlike the manifest, which is the exact mapping surface).
type stagedMeta struct {
	Schema          int                    `json:"schema"`
	Name            string                 `json:"name"`
	Variant         string                 `json:"variant"`
	RecipeRevision  int                    `json:"recipe_revision"`
	Mode            string                 `json:"mode"`
	RecipeSHA256    string                 `json:"recipe_sha256"`
	UpstreamVersion string                 `json:"upstream_version"`
	Commit          string                 `json:"commit"`
	Driver          *string                `json:"driver"`
	Toolchain       *string                `json:"toolchain"`
	Image           *string                `json:"image"`
	Args            []string               `json:"args"`
	Targets         []string               `json:"targets"`
	Environment     *stagedMetaEnvironment `json:"environment"`
	Outputs         []stagedMetaOutput     `json:"outputs"`
	Prebuilt        json.RawMessage        `json:"prebuilt"`
}

// stagedMetaEnvironment is the build environment provenance block.
type stagedMetaEnvironment struct {
	FlakeLockDigest string  `json:"flake_lock_digest"`
	Compiler        string  `json:"compiler"`
	CMakeVersion    string  `json:"cmake_version"`
	CUDAVersion     *string `json:"cuda_version"`
	ROCmVersion     *string `json:"rocm_version"`
	ContainerDigest *string `json:"container_digest"`
	SourceDateEpoch int64   `json:"source_date_epoch"`
}

// stagedMetaOutput is one recorded build output.
type stagedMetaOutput struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
}

// stagedBuild is the fully validated content of one 0C staged output
// directory (recipe-schema.md §10).
type stagedBuild struct {
	// stagedDir is the original staged directory (source of the copies).
	stagedDir string
	// manifest is the validated manifest.unsigned.json.
	manifest *stagedManifest
	// meta is the validated meta.json provenance record.
	meta *stagedMeta
	// metaSHA256 is the SHA-256 of the exact meta.json bytes.
	metaSHA256 string
	// digest is the deterministic local-build digest (LocalBuildDigest).
	digest string
	// version is the immutable install version identifier
	// "<upstream_version>-r<recipe_revision>".
	version string
	// locallyOptimized records whether the build used local native tuning.
	locallyOptimized bool
}

// loadStagedBuild parses and strictly validates one 0C staged output
// directory (recipe-schema.md §10): the manifest, the provenance meta, the
// executable (regular file, exact size + SHA-256 re-hash) and every listed
// license file (regular files under licenses/). Nothing is written anywhere.
func loadStagedBuild(stagedDir string) (*stagedBuild, error) {
	st, err := os.Stat(stagedDir)
	if err != nil {
		return nil, fmt.Errorf("installer: staged dir %s: %w", stagedDir, err)
	}
	if !st.IsDir() {
		return nil, fmt.Errorf("installer: staged dir %s is not a directory", stagedDir)
	}

	manifest, err := parseStagedManifest(filepath.Join(stagedDir, "manifest.unsigned.json"))
	if err != nil {
		return nil, err
	}
	metaData, meta, err := parseStagedMeta(filepath.Join(stagedDir, "meta.json"))
	if err != nil {
		return nil, err
	}
	if err := crossCheckStaged(meta, manifest); err != nil {
		return nil, err
	}

	// The staged executable must be a regular file of the exact recorded
	// size that re-hashes to the recorded executable_sha256.
	execPath := filepath.Join(stagedDir, manifest.Executable)
	fi, err := os.Lstat(execPath)
	if err != nil {
		return nil, fmt.Errorf("installer: staged executable %s: %w", execPath, err)
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("installer: staged executable %s is not a regular file", execPath)
	}
	if fi.Size() != manifest.ExecutableSize {
		return nil, fmt.Errorf("%w: %s: manifest size %d, on-disk %d",
			ErrExecutableDigestMismatch, execPath, manifest.ExecutableSize, fi.Size())
	}
	got, err := hashFileSHA256(execPath)
	if err != nil {
		return nil, fmt.Errorf("installer: hash staged executable %s: %w", execPath, err)
	}
	if got != manifest.ExecutableSHA256 {
		return nil, fmt.Errorf("%w: %s: manifest %s, on-disk %s",
			ErrExecutableDigestMismatch, execPath, manifest.ExecutableSHA256, got)
	}

	// Every listed license file must be present under licenses/ as a regular
	// file (no symlinks, no escaping paths).
	for _, lf := range manifest.LicenseFiles {
		licPath := filepath.Join(stagedDir, "licenses", filepath.Base(filepath.FromSlash(lf)))
		lfi, err := os.Lstat(licPath)
		if err != nil {
			return nil, fmt.Errorf("installer: staged license %s: %w", licPath, err)
		}
		if !lfi.Mode().IsRegular() {
			return nil, fmt.Errorf("installer: staged license %s is not a regular file", licPath)
		}
	}

	metaSHA256 := sha256.Sum256(metaData)
	metaHex := hex.EncodeToString(metaSHA256[:])
	locallyOptimized := detectLocallyOptimized(meta)
	return &stagedBuild{
		stagedDir:        stagedDir,
		manifest:         manifest,
		meta:             meta,
		metaSHA256:       metaHex,
		digest:           LocalBuildDigest(manifest.ExecutableSHA256, metaHex),
		version:          VersionString(store.RegistryArtifact{UpstreamVersion: manifest.UpstreamVersion, RecipeRevision: manifest.RecipeRevision}),
		locallyOptimized: locallyOptimized,
	}, nil
}

// parseStagedManifest reads and strictly decodes manifest.unsigned.json.
func parseStagedManifest(path string) (*stagedManifest, error) {
	data, err := readStagedFile(path, "manifest")
	if err != nil {
		return nil, err
	}
	var m stagedManifest
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("installer: parse %s: %w", path, err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("installer: %s: trailing data after JSON document", path)
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

// parseStagedMeta reads and decodes meta.json, returning the exact bytes
// (the local digest is computed over them).
func parseStagedMeta(path string) ([]byte, *stagedMeta, error) {
	data, err := readStagedFile(path, "meta")
	if err != nil {
		return nil, nil, err
	}
	var m stagedMeta
	dec := json.NewDecoder(bytes.NewReader(data))
	if err := dec.Decode(&m); err != nil {
		return nil, nil, fmt.Errorf("installer: parse %s: %w", path, err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, nil, fmt.Errorf("installer: %s: trailing data after JSON document", path)
	}
	if m.Schema != 1 {
		return nil, nil, fmt.Errorf("installer: meta schema is %d, want 1", m.Schema)
	}
	if !isHex64(m.RecipeSHA256) {
		return nil, nil, fmt.Errorf("installer: meta recipe_sha256 %q must be 64-character lowercase hex", m.RecipeSHA256)
	}
	if len(m.Outputs) == 0 {
		return nil, nil, errors.New("installer: meta outputs must record at least one build output")
	}
	if m.Mode == store.ModeBuild && m.Environment == nil {
		return nil, nil, errors.New("installer: meta environment provenance is required for mode \"build\"")
	}
	if m.Mode == store.ModePrebuilt {
		raw := strings.TrimSpace(string(m.Prebuilt))
		if raw == "" || raw == "null" {
			return nil, nil, errors.New("installer: meta prebuilt provenance is required for mode \"prebuilt\"")
		}
	}
	return data, &m, nil
}

// readStagedFile reads one staged output file, requiring it to be a regular
// file (no directories, no symlinks).
func readStagedFile(path, kind string) ([]byte, error) {
	fi, err := os.Lstat(path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("installer: staged %s %s is missing", kind, path)
		}
		return nil, fmt.Errorf("installer: staged %s %s: %w", kind, path, err)
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("installer: staged %s %s is not a regular file", kind, path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("installer: read %s: %w", path, err)
	}
	return data, nil
}

// crossCheckStaged verifies the meta.json provenance agrees with the
// manifest on every identity field and records the executable output with
// the exact manifest digest and size.
func crossCheckStaged(meta *stagedMeta, m *stagedManifest) error {
	if meta.Name != m.Name {
		return fmt.Errorf("installer: meta name %q does not match manifest name %q", meta.Name, m.Name)
	}
	if meta.Variant != m.Variant {
		return fmt.Errorf("installer: meta variant %q does not match manifest variant %q", meta.Variant, m.Variant)
	}
	if meta.RecipeRevision != m.RecipeRevision {
		return fmt.Errorf("installer: meta recipe_revision %d does not match manifest recipe_revision %d", meta.RecipeRevision, m.RecipeRevision)
	}
	if meta.Mode != m.Mode {
		return fmt.Errorf("installer: meta mode %q does not match manifest mode %q", meta.Mode, m.Mode)
	}
	if meta.UpstreamVersion != m.UpstreamVersion {
		return fmt.Errorf("installer: meta upstream_version %q does not match manifest upstream_version %q", meta.UpstreamVersion, m.UpstreamVersion)
	}
	if meta.Commit != m.Commit {
		return fmt.Errorf("installer: meta commit %q does not match manifest commit %q", meta.Commit, m.Commit)
	}
	var found bool
	for _, out := range meta.Outputs {
		if out.Path != m.Executable {
			continue
		}
		if out.SHA256 != m.ExecutableSHA256 {
			return fmt.Errorf("%w: meta output %s: recorded executable_sha256 %s, manifest %s",
				ErrExecutableDigestMismatch, out.Path, out.SHA256, m.ExecutableSHA256)
		}
		if out.Size != m.ExecutableSize {
			return fmt.Errorf("%w: meta output %s: recorded size %d, manifest %d",
				ErrExecutableDigestMismatch, out.Path, out.Size, m.ExecutableSize)
		}
		found = true
	}
	if !found {
		return fmt.Errorf("installer: meta outputs do not record the staged executable %q", m.Executable)
	}
	return nil
}

// detectLocallyOptimized reports whether a staged build was compiled with
// local native tuning (host-native code generation): any build argument
// containing -march=native (substring match — the same rule as the recipe
// validator's prohibition, recipe-schema.md §5.2) or GGML_NATIVE set to a
// truthy value. Published recipes forbid both; local experiments may use
// them, and the resulting package must be clearly distinguished from a
// portable build.
func detectLocallyOptimized(meta *stagedMeta) bool {
	for _, arg := range meta.Args {
		if strings.Contains(arg, "-march=native") {
			return true
		}
		flag := strings.TrimPrefix(arg, "-D")
		name, value, ok := strings.Cut(flag, "=")
		if !ok || name != "GGML_NATIVE" {
			continue
		}
		switch strings.ToUpper(strings.TrimSpace(value)) {
		case "ON", "TRUE", "1", "YES", "Y":
			return true
		}
	}
	return false
}

// validateSafeBasename rejects anything that is not a single plain file
// name: no path separators, no leading "/", no "..", no NUL bytes.
func validateSafeBasename(name string) error {
	if name == "" {
		return errors.New("empty name")
	}
	if name == "." || name == ".." {
		return fmt.Errorf("%q is not a plain file name", name)
	}
	if strings.Contains(name, "/") || strings.Contains(name, `\`) {
		return fmt.Errorf("%q contains a path separator", name)
	}
	if strings.Contains(name, "\x00") {
		return fmt.Errorf("%q contains a NUL byte", name)
	}
	return nil
}

// validateSafeRelPath validates a relative path from staged metadata: no
// leading "/", no ".." or empty components, no NUL bytes, no backslashes.
func validateSafeRelPath(p string) error {
	if p == "" {
		return errors.New("empty path")
	}
	if strings.Contains(p, "\x00") {
		return fmt.Errorf("%q contains a NUL byte", p)
	}
	if strings.Contains(p, `\`) {
		return fmt.Errorf("%q contains a backslash", p)
	}
	if strings.HasPrefix(p, "/") {
		return fmt.Errorf("%q is an absolute path", p)
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("%q contains an unsafe path segment", p)
		}
	}
	return nil
}

// isHex40 reports whether s is a 40-character lowercase hex git commit SHA.
func isHex40(s string) bool {
	if len(s) != 40 {
		return false
	}
	for _, c := range s {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// InstallLocalBuild ingests one 0C staged output directory
// (recipe-schema.md §10) as an immutable local-build install:
//
//  1. strictly validate the staged layout (manifest + meta + executable
//     size/digest re-hash + license presence),
//  2. refuse known-revoked digests (the local digest AND the executable
//     digest — the same gate as registry Install),
//  3. serialize per-family installs under the installation flock,
//  4. fast-fail on a pin blocking activation and reuse an already-installed,
//     on-disk-verified build idempotently,
//  5. copy the executable (mode 0755), meta.json, manifest.unsigned.json and
//     licenses/* into a sibling temp staging directory under engines/ (same
//     filesystem for atomic promotion) plus the local-build provenance
//     record, re-verifying the copied executable digest,
//  6. atomically promote to engines/<name>/<variant>/<version>/<localDigest>/,
//  7. commit knownRecipes.json (recipe upsert) → engineInventory.json
//     (immutable install with Origin "local-build" + the exact pin/activation
//     rules of registry Install) in the canonical lock order.
//
// No network I/O happens here and no registry trust state is consulted
// beyond the persisted known revocations: a local build is identified by its
// own domain-separated digest, never by a signed registry entry.
func (in *Installer) InstallLocalBuild(ctx context.Context, stagedDir string, opts LocalBuildOptions) (store.EngineInstall, error) {
	build, err := loadStagedBuild(stagedDir)
	if err != nil {
		return store.EngineInstall{}, err
	}
	m := build.manifest

	// Revocation gate: neither the local digest nor the executable digest
	// may be a known-revoked digest (ARCHITECTURE.md §6 step 3). The check
	// reads only the persisted engineList state — no network I/O.
	if err := in.checkNotRevoked(ctx, build.digest, m.ExecutableSHA256); err != nil {
		return store.EngineInstall{}, err
	}

	// Per-engine installation flock, keyed by "<name>/<variant>" — the same
	// lock the registry install path takes. Store locks are never held
	// across the staging below (ARCHITECTURE.md §3).
	release, err := acquireInstallLock(ctx, in.Paths.LocksDir(), m.Name, m.Variant)
	if err != nil {
		return store.EngineInstall{}, err
	}
	defer release()

	// Pin fast-fail BEFORE any staging: a pin on a different digest blocks
	// unforced activation (the authoritative check re-runs inside the
	// engineInventory transaction).
	if opts.Activate && !opts.Force {
		doc, rerr := in.Stores.EngineInventory().Read(ctx)
		if rerr != nil {
			return store.EngineInstall{}, fmt.Errorf("installer: read engineInventory: %w", rerr)
		}
		if ptr, ok := doc.Pointers[m.Name+"/"+m.Variant]; ok &&
			ptr.PinnedDigest != "" && ptr.PinnedDigest != build.digest && ptr.ActiveDigest != "" {
			return store.EngineInstall{}, fmt.Errorf("%w: %s/%s is pinned to %s", ErrPinnedConflict, m.Name, m.Variant, ptr.PinnedDigest)
		}
	}

	// Idempotent reuse of an already-installed, on-disk-verified build.
	if existing, done, ierr := in.localBuildIdempotent(ctx, build, opts); ierr != nil || done {
		return existing, ierr
	}

	// Stage the package into a sibling temp directory under engines/ and
	// verify the copied executable once more.
	staged, err := in.stageLocalBuild(build, opts)
	if err != nil {
		return store.EngineInstall{}, err
	}

	// Atomic promotion into the immutable install path.
	installDir, err := in.Paths.EngineInstallDir(m.Name, m.Variant, build.version, build.digest)
	if err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: resolve local install dir: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(installDir), 0o755); err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: create parent of %s: %w", installDir, err)
	}
	promoted := false
	if _, statErr := os.Stat(installDir); statErr == nil {
		// A concurrent/prior run already published this exact digest:
		// drop the staging copy and reuse the published install.
		_ = os.RemoveAll(staged)
	} else if err := os.Rename(staged, installDir); err != nil {
		_ = os.RemoveAll(staged)
		return store.EngineInstall{}, fmt.Errorf("installer: promote staged local build to %s: %w", installDir, err)
	} else {
		promoted = true
	}

	// Commit knownRecipes → engineInventory in the canonical lock order.
	// If the commit refuses, undo this call's promotion so no unrecorded
	// install directory survives.
	record, err := in.commitLocalBuild(ctx, build, installDir, opts)
	if err != nil {
		if promoted {
			_ = os.RemoveAll(installDir)
		}
		return store.EngineInstall{}, err
	}
	return record, nil
}

// localBuildIdempotent returns the existing record when this exact local
// build (same local digest) is already installed and verified on disk,
// optionally applying the activation rules. It reports done=true when the
// caller can return immediately.
func (in *Installer) localBuildIdempotent(ctx context.Context, build *stagedBuild, opts LocalBuildOptions) (store.EngineInstall, bool, error) {
	doc, err := in.Stores.EngineInventory().Read(ctx)
	if err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: read engineInventory: %w", err)
	}
	existing, ok := doc.Installs[build.digest]
	if !ok {
		return store.EngineInstall{}, false, nil
	}
	if err := verifyInstalledExecutable(existing); err != nil {
		return store.EngineInstall{}, false, fmt.Errorf("installer: existing local build %s failed verification: %w", build.digest, err)
	}
	if !opts.Activate {
		return existing, true, nil
	}
	if err := in.activateDigest(ctx, existing.Name, existing.Variant, build.digest, InstallOptions{Force: opts.Force}); err != nil {
		return store.EngineInstall{}, false, err
	}
	return existing, true, nil
}

// stageLocalBuild copies the validated staged package into a fresh staging
// directory under engines/ (same filesystem as the final install dir) and
// writes the local-build provenance record. On ANY error the staging
// directory is removed.
func (in *Installer) stageLocalBuild(build *stagedBuild, opts LocalBuildOptions) (string, error) {
	enginesDir := in.Paths.EnginesDir()
	if err := os.MkdirAll(enginesDir, 0o755); err != nil {
		return "", fmt.Errorf("installer: create engines dir: %w", err)
	}
	staged, err := os.MkdirTemp(enginesDir, ".staging-")
	if err != nil {
		return "", fmt.Errorf("installer: create staging dir: %w", err)
	}
	m := build.manifest

	// The executable is copied with mode 0755 and re-hashed before
	// promotion (the copy itself must still match the manifest digest).
	execSrc := filepath.Join(build.stagedDir, m.Executable)
	execDst := filepath.Join(staged, m.Executable)
	if err := copyFile(execSrc, execDst, 0o755); err != nil {
		_ = os.RemoveAll(staged)
		return "", fmt.Errorf("installer: stage executable: %w", err)
	}
	got, err := hashFileSHA256(execDst)
	if err != nil {
		_ = os.RemoveAll(staged)
		return "", fmt.Errorf("installer: hash staged executable copy: %w", err)
	}
	if got != m.ExecutableSHA256 {
		_ = os.RemoveAll(staged)
		return "", fmt.Errorf("%w: staged copy %s: expected %s, got %s", ErrExecutableDigestMismatch, execDst, m.ExecutableSHA256, got)
	}

	// The provenance files are copied byte-identical.
	for _, name := range []string{"meta.json", "manifest.unsigned.json"} {
		if err := copyFile(filepath.Join(build.stagedDir, name), filepath.Join(staged, name), 0o644); err != nil {
			_ = os.RemoveAll(staged)
			return "", fmt.Errorf("installer: stage %s: %w", name, err)
		}
	}

	// licenses/ keeps the flat staged layout (unique basenames by recipe
	// schema rule).
	if err := os.MkdirAll(filepath.Join(staged, "licenses"), 0o755); err != nil {
		_ = os.RemoveAll(staged)
		return "", fmt.Errorf("installer: create staged licenses dir: %w", err)
	}
	for _, lf := range m.LicenseFiles {
		base := filepath.Base(filepath.FromSlash(lf))
		if err := copyFile(filepath.Join(build.stagedDir, "licenses", base), filepath.Join(staged, "licenses", base), 0o644); err != nil {
			_ = os.RemoveAll(staged)
			return "", fmt.Errorf("installer: stage license %s: %w", base, err)
		}
	}

	// The additional local-build provenance record: the frozen store
	// schemas carry no native-tuning field, so the distinction is recorded
	// inside the immutable install directory.
	locallyOptimized := opts.LocallyOptimized || build.locallyOptimized
	now := time.Now().UTC()
	if in.Now != nil {
		now = in.Now().UTC()
	}
	prov := LocalBuildProvenance{
		Schema:           1,
		Name:             m.Name,
		Variant:          m.Variant,
		Version:          build.version,
		Digest:           build.digest,
		ExecutableSHA256: m.ExecutableSHA256,
		LocallyOptimized: locallyOptimized,
		RecordedAt:       now.Format(time.RFC3339),
	}
	provData, err := json.MarshalIndent(&prov, "", "  ")
	if err != nil {
		_ = os.RemoveAll(staged)
		return "", fmt.Errorf("installer: marshal local-build provenance: %w", err)
	}
	provData = append(provData, '\n')
	if err := os.WriteFile(filepath.Join(staged, LocalBuildProvenanceName), provData, 0o644); err != nil {
		_ = os.RemoveAll(staged)
		return "", fmt.Errorf("installer: write local-build provenance: %w", err)
	}
	return staged, nil
}

// commitLocalBuild commits the local build to the two state stores in the
// canonical lock order (knownRecipes → engineInventory, ARCHITECTURE.md §3):
//
//  1. knownRecipes.json upserts the recipe projection (name, variant, mode,
//     revision, upstream_version, commit, recipe_sha256, compatibility,
//     updated_at) under the "<name>/<variant>" key.
//  2. engineInventory.json records the immutable install with Origin
//     "local-build" and applies the exact pin/activation rules of registry
//     commitInstall: the first install for a family activates automatically;
//     later installs only activate with opts.Activate (blocked by a pin on a
//     different digest unless Force), shifting the previous active digest to
//     last-known-good.
func (in *Installer) commitLocalBuild(ctx context.Context, build *stagedBuild, installDir string, opts LocalBuildOptions) (store.EngineInstall, error) {
	now := time.Now().UTC()
	if in.Now != nil {
		now = in.Now().UTC()
	}
	m := build.manifest

	// 1. knownRecipes upsert (canonical order: knownRecipes first).
	err := in.Stores.KnownRecipes().Update(ctx, func(doc *store.KnownRecipesDoc) error {
		if doc.Recipes == nil {
			doc.Recipes = map[string]store.KnownRecipe{}
		}
		doc.Recipes[m.Name+"/"+m.Variant] = store.KnownRecipe{
			Name:            m.Name,
			Variant:         m.Variant,
			Mode:            m.Mode,
			Revision:        m.RecipeRevision,
			UpstreamVersion: m.UpstreamVersion,
			Commit:          m.Commit,
			RecipeSHA256:    build.meta.RecipeSHA256,
			Compatibility:   m.compatibility(),
			UpdatedAt:       now.Format(time.RFC3339),
		}
		return nil
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: commit knownRecipes: %w", err)
	}

	// 2. engineInventory: immutable install record + pointer rules.
	compat := m.compatibility()
	record := store.EngineInstall{
		Compatibility:    &compat,
		Digest:           build.digest,
		ExecutableSHA256: m.ExecutableSHA256,
		Name:             m.Name,
		Variant:          m.Variant,
		Version:          build.version,
		UpstreamVersion:  m.UpstreamVersion,
		Commit:           m.Commit,
		RecipeRevision:   m.RecipeRevision,
		Adapter:          m.Adapter,
		AdapterVersion:   m.AdapterVersion,
		Executable:       m.Executable,
		InstallDir:       installDir,
		Origin:           store.OriginLocalBuild,
		Linkage:          m.Linkage,
		Backend:          m.Backend,
		InstalledAt:      now.Format(time.RFC3339),
	}
	err = in.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		if doc.Installs == nil {
			doc.Installs = map[string]store.EngineInstall{}
		}
		doc.Installs[build.digest] = record
		key := m.Name + "/" + m.Variant
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		ptr := doc.Pointers[key]
		if ptr.ActiveDigest == "" {
			// First install for this family: it becomes active.
			ptr.ActiveDigest = build.digest
		} else if opts.Activate {
			if ptr.PinnedDigest != "" && ptr.PinnedDigest != build.digest && !opts.Force {
				return fmt.Errorf("%w: %s is pinned to %s", ErrPinnedConflict, key, ptr.PinnedDigest)
			}
			if ptr.ActiveDigest != build.digest {
				ptr.LastKnownGoodDigest = ptr.ActiveDigest
			}
			ptr.ActiveDigest = build.digest
		}
		doc.Pointers[key] = ptr
		return nil
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("installer: commit engineInventory: %w", err)
	}
	return record, nil
}

// copyFile copies src to dst with the given mode, creating dst's parent
// directory. It streams the content (no whole-file buffering).
func copyFile(src, dst string, mode os.FileMode) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer func() { _ = in.Close() }()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		return err
	}
	if err := out.Close(); err != nil {
		return err
	}
	return os.Chmod(dst, mode)
}
