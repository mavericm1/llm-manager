package installer

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

// This file implements the NixOS interpreter compatibility patch for
// prebuilt-upstream installs (owner-approved Option 1 amendment,
// ARCHITECTURE.md §5): official upstream Linux release binaries carry a
// standard "/lib64/ld-linux-x86-64.so.2" PT_INTERP. On NixOS that path is
// a stub-ld placeholder that cannot load a foreign glibc binary, so the
// staged executable is repointed at the real Nix glibc linker and its
// library search path is extended so "$ORIGIN"-relative loading keeps
// working for the companion runtime libraries extracted beside the
// executable — AND so the transitive dependencies of those bundled
// upstream .so files (libstdc++.so.6, libgcc_s.so.1, the Vulkan loader)
// resolve without any LD_LIBRARY_PATH.
//
// An rpath tag applies per object to THAT object's own direct
// dependencies only (verified empirically on this host's glibc 2.44:
// neither DT_RPATH nor DT_RUNPATH of an executable resolves a library
// needed by one of its dependency .so files). The patch therefore has
// two parts:
//
//   - the executable gets DT_RPATH (patchelf --force-rpath, which takes
//     precedence over LD_LIBRARY_PATH) covering its own direct
//     dependencies, and
//   - EVERY bundled .so file with a non-local DT_NEEDED gets its own
//     rpath extended with the same host directories, so the transitive
//     host dependencies of upstream bundles (llama-server →
//     libllama-server-impl.so → libllama-common.so → libssl.so.3, and
//     every bundle .so's libstdc++.so.6 / libgcc_s.so.1 / libgomp.so.1)
//     resolve with ZERO LD_LIBRARY_PATH.
//
// Beyond the fixed discoveries (glibc, gcc-lib, vulkan-loader,
// /run/opengl-driver/lib) the patch resolves the package's TRANSITIVE
// dependency closure generically: every DT_NEEDED of the executable and
// of the bundled .so files that resolves neither inside the package tree
// nor in a discovered directory is probed against /nix/store (lib/ and
// lib64/ of every store path) and the matching lib directories join the
// DT_RPATH. This covers host libraries an upstream release bundle needs
// that no fixed probe knows about — the upstream llama.cpp b13465
// release bundles, for example, need OpenSSL's libssl.so.3 /
// libcrypto.so.3 transitively through libllama-common.so.
//
// The patch is applied ONLY when ALL of these hold:
//
//   - the artifact linkage is "prebuilt-upstream",
//   - the host actually runs the NixOS stub-ld (the loader path is a
//     symlink whose target contains "stub-ld"),
//   - patchelf and readelf are available on PATH,
//   - the caller did not request --no-nixos-patch.
//
// On every other host it is a documented NO-OP. The original upstream
// digest is preserved in nixos-compat.json inside the immutable install
// directory; engineInventory records the POST-patch executable digest
// (the on-disk truth that ResolveExecutable re-verifies).

// NixOSCompatFileName is the additional provenance file inside every
// prebuilt-upstream install directory whose executable was patched for
// NixOS (beside the extracted archive contents).
const NixOSCompatFileName = "nixos-compat.json"

// nixOSLoaderPath returns the standard glibc loader path for the current
// Linux architecture whose NixOS stub-ld replacement triggers patching.
func nixOSLoaderPath() string {
	if runtime.GOARCH == "arm64" {
		return "/lib/ld-linux-aarch64.so.1"
	}
	return "/lib64/ld-linux-x86-64.so.2"
}

func nixOSLoaderName() string {
	if runtime.GOARCH == "arm64" {
		return "ld-linux-aarch64.so.1"
	}
	return "ld-linux-x86-64.so.2"
}

// NixOSCompatRecord is the audit record of one applied NixOS
// compatibility patch. It lives inside the immutable install directory
// (nixos-compat.json) and preserves the ORIGINAL upstream executable
// digest next to the post-patch digest, the discovered Nix glibc linker
// and the final RUNPATH.
type NixOSCompatRecord struct {
	Schema                   int                `json:"schema"`
	OriginalExecutableSHA256 string             `json:"original_executable_sha256"`
	PatchedExecutableSHA256  string             `json:"patched_executable_sha256"`
	Interpreter              string             `json:"interpreter"`
	RunPath                  string             `json:"runpath"`
	PatchedAt                string             `json:"patched_at"`
	DiscoveredHostLibraries  []HostLibraryEntry `json:"discovered_host_libraries,omitempty"`
	PatchedSharedObjects     []string           `json:"patched_shared_objects,omitempty"`
}

// HostLibraryEntry records one transitive host dependency that no fixed
// discovery covered but that the /nix/store probe resolved during the
// patch (owner-approved Option 1 amendment, 2026-12-18), with the lib
// directories added to the DT_RPATH for it.
type HostLibraryEntry struct {
	Library string   `json:"library"`
	Dirs    []string `json:"dirs"`
}

// ReadNixOSCompatRecord reads the NixOS compatibility record from an
// install directory.
func ReadNixOSCompatRecord(installDir string) (NixOSCompatRecord, error) {
	var rec NixOSCompatRecord
	data, err := os.ReadFile(filepath.Join(installDir, NixOSCompatFileName))
	if err != nil {
		return rec, fmt.Errorf("installer: read NixOS compat record %s: %w", installDir, err)
	}
	if err := json.Unmarshal(data, &rec); err != nil {
		return rec, fmt.Errorf("installer: parse NixOS compat record %s: %w", installDir, err)
	}
	return rec, nil
}

// writeNixOSCompatRecord writes the record as indented JSON with a
// trailing newline into dir.
func writeNixOSCompatRecord(dir string, rec NixOSCompatRecord) error {
	data, err := json.MarshalIndent(&rec, "", "  ")
	if err != nil {
		return fmt.Errorf("installer: marshal NixOS compat record: %w", err)
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(dir, NixOSCompatFileName), data, 0o644); err != nil {
		return fmt.Errorf("installer: write NixOS compat record: %w", err)
	}
	return nil
}

// isNixOSStubLD reports whether the host runs the NixOS stub-ld: the
// x86_64 loader path exists, is a symlink and its target contains
// "stub-ld". Any other state (no file, a real ELF loader, a non-stub
// symlink) is a plain "no".
func isNixOSStubLD() (bool, error) {
	loaderPath := nixOSLoaderPath()
	fi, err := os.Lstat(loaderPath)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return false, nil
		}
		return false, fmt.Errorf("installer: inspect %s: %w", loaderPath, err)
	}
	if fi.Mode()&os.ModeSymlink == 0 {
		return false, nil
	}
	target, err := os.Readlink(loaderPath)
	if err != nil {
		return false, fmt.Errorf("installer: readlink %s: %w", loaderPath, err)
	}
	return strings.Contains(target, "stub-ld"), nil
}

// discoverNixGLibcLinker finds the real Nix glibc dynamic linker to use
// as the patched PT_INTERP:
//
//  1. $NIX_LD — the explicit loader path, when it names a regular file.
//  2. $NIX_GLIBC_LIB — a glibc lib directory containing the arch loader.
//  3. The PT_INTERP of a NixOS system binary (readelf -l), which is the
//     nix store glibc loader the system itself uses.
func discoverNixGLibcLinker(ctx context.Context) (string, error) {
	if v := strings.TrimSpace(os.Getenv("NIX_LD")); v != "" {
		if fi, err := os.Stat(v); err == nil && !fi.IsDir() {
			return v, nil
		}
	}
	if v := strings.TrimSpace(os.Getenv("NIX_GLIBC_LIB")); v != "" {
		cand := filepath.Join(v, nixOSLoaderName())
		if fi, err := os.Stat(cand); err == nil && !fi.IsDir() {
			return cand, nil
		}
	}
	for _, probe := range []string{"/run/current-system/sw/bin/env", "/run/current-system/sw/bin/bash"} {
		interp, err := elfProgramInterpreter(ctx, probe)
		if err != nil {
			continue
		}
		if strings.HasPrefix(interp, "/nix/store/") && strings.Contains(interp, "ld-linux") {
			return interp, nil
		}
	}
	return "", errors.New("installer: NixOS stub-ld detected but no Nix glibc linker could be discovered (set NIX_LD or NIX_GLIBC_LIB, or use a host with /run/current-system)")
}

// elfProgramInterpreter returns the PT_INTERP path of an ELF executable
// directly via Go's stdlib debug/elf (zero subprocess forks).
func elfProgramInterpreter(_ context.Context, path string) (string, error) {
	ef, err := elf.Open(path)
	if err != nil {
		return "", fmt.Errorf("installer: open elf %s: %w", path, err)
	}
	defer func() { _ = ef.Close() }()
	for _, p := range ef.Progs {
		if p.Type != elf.PT_INTERP {
			continue
		}
		raw, rerr := io.ReadAll(io.LimitReader(p.Open(), 4096))
		if rerr != nil {
			return "", fmt.Errorf("installer: read PT_INTERP of %s: %w", path, rerr)
		}
		interp := strings.TrimSpace(string(bytes.TrimRight(raw, "\x00")))
		if interp != "" {
			return interp, nil
		}
	}
	return "", fmt.Errorf("installer: %s has no PT_INTERP", path)
}

// elfDynamicInfo parses DT_NEEDED and RUNPATH/RPATH of one ELF file in a
// single debug/elf open (zero readelf subprocess forks).
func elfDynamicInfo(path string) (needed []string, runpath string, err error) {
	ef, err := elf.Open(path)
	if err != nil {
		return nil, "", fmt.Errorf("installer: open elf %s: %w", path, err)
	}
	defer func() { _ = ef.Close() }()
	needed, err = ef.DynString(elf.DT_NEEDED)
	if err != nil && !errors.Is(err, elf.ErrNoSymbols) {
		return nil, "", fmt.Errorf("installer: read DT_NEEDED of %s: %w", path, err)
	}
	if rp, rerr := ef.DynString(elf.DT_RUNPATH); rerr == nil && len(rp) > 0 {
		return needed, strings.Join(rp, ":"), nil
	}
	if rp, rerr := ef.DynString(elf.DT_RPATH); rerr == nil && len(rp) > 0 {
		return needed, strings.Join(rp, ":"), nil
	}
	return needed, "", nil
}

// elfRunPath returns the current RUNPATH of an ELF executable (falling
// back to RPATH when no RUNPATH tag is present), or "" when neither tag
// exists. The value keeps its original colon-separated form.
func elfRunPath(_ context.Context, path string) (string, error) {
	_, rp, err := elfDynamicInfo(path)
	return rp, err
}

// openglDriverLib is the NixOS graphics-driver interface directory: it
// carries libcuda.so.1 / libvulkan.so.1 and the driver's other libraries
// for every GPU backend (present only on NixOS hosts with the driver
// stack configured).
const openglDriverLib = "/run/opengl-driver/lib"

// dirContainsAny reports whether dir holds at least one of the named
// regular files.
func dirContainsAny(dir string, names ...string) bool {
	for _, name := range names {
		fi, err := os.Stat(filepath.Join(dir, name))
		if err == nil && !fi.IsDir() {
			return true
		}
	}
	return false
}

// nixStoreLibraryDirs returns the /nix/store/-prefixed entries of a
// colon-separated library search path, in order.
func nixStoreLibraryDirs(runPath string) []string {
	var dirs []string
	for _, dir := range strings.Split(runPath, ":") {
		if strings.HasPrefix(dir, "/nix/store/") {
			dirs = append(dirs, dir)
		}
	}
	return dirs
}

// discoverNixGCCLib finds the Nix store lib directory carrying the host
// C++ runtime (libstdc++.so.6 / libgcc_s.so.1) that prebuilt-upstream
// executables and their bundled .so files need at runtime. It returns ""
// when no directory could be discovered (best effort: the patch proceeds
// with the other discovered directories).
//
// Discovery order:
//
//  1. $NIX_GCC_LIB — an explicit lib directory containing libstdc++.so.6
//     or libgcc_s.so.1.
//  2. readelf -d on real C/C++ binaries found on PATH: patchelf itself is
//     a C++ binary whose RUNPATH points at its Nix store
//     glibc/gcc-lib/lib directories; g++ and cmake are fallback probes.
//     The first /nix/store entry that actually holds libstdc++.so.6 or
//     libgcc_s.so.1 wins.
func discoverNixGCCLib(ctx context.Context) string {
	if v := strings.TrimSpace(os.Getenv("NIX_GCC_LIB")); v != "" {
		if dirContainsAny(v, "libstdc++.so.6", "libgcc_s.so.1") {
			return v
		}
	}
	for _, probe := range []string{"patchelf", "g++", "cmake"} {
		bin, err := exec.LookPath(probe)
		if err != nil {
			continue
		}
		runPath, err := elfRunPath(ctx, bin)
		if err != nil {
			continue // a shell wrapper or a non-ELF: try the next probe
		}
		for _, dir := range nixStoreLibraryDirs(runPath) {
			if dirContainsAny(dir, "libstdc++.so.6", "libgcc_s.so.1") {
				return dir
			}
		}
	}
	return ""
}

// discoverNixVulkanLib finds the Nix store vulkan-loader lib directory
// (holding libvulkan.so.1) so prebuilt-upstream Vulkan engines resolve
// the loader on NixOS. It returns "" when no directory could be
// discovered (best effort).
//
// Discovery order:
//
//  1. $NIX_VULKAN_LIB — an explicit lib directory containing
//     libvulkan.so.1.
//  2. readelf -d on vulkaninfo when it is on PATH: its RUNPATH points at
//     the vulkan-loader lib directory it is linked against.
func discoverNixVulkanLib(ctx context.Context) string {
	if v := strings.TrimSpace(os.Getenv("NIX_VULKAN_LIB")); v != "" {
		if dirContainsAny(v, "libvulkan.so.1") {
			return v
		}
	}
	bin, err := exec.LookPath("vulkaninfo")
	if err != nil {
		return ""
	}
	runPath, err := elfRunPath(ctx, bin)
	if err != nil {
		return ""
	}
	for _, dir := range nixStoreLibraryDirs(runPath) {
		if dirContainsAny(dir, "libvulkan.so.1") {
			return dir
		}
	}
	return ""
}

// maxDependencyProbes bounds how many ELF files one package tree
// contributes to the transitive dependency scan (best effort beyond it).
const maxDependencyProbes = 512

// maxStoreLibMatches caps how many /nix/store lib directories are added
// per unresolved dependency, keeping the DT_RPATH bounded when the store
// carries several versions of the same library.
const maxStoreLibMatches = 8

// packageELF is one parseable ELF file found in a staged package tree.
type packageELF struct {
	path   string   // absolute path on disk
	rel    string   // slash-separated path relative to the scan root
	needed []string // DT_NEEDED entries
	rpath  string   // existing RUNPATH/RPATH value ("" when neither tag exists)
}

// scanPackageELFs scans the staged package tree of one install: the
// executable itself plus every file whose name contains ".so". For every
// parseable ELF it records the DT_NEEDED entries and the current
// rpath in a single debug/elf pass; symlinks and non-ELF files are skipped
// (best effort — the version-chain symlinks of upstream bundles point at real
// files that are scanned themselves), and at most maxDependencyProbes
// files are probed. The second return value is the set of base names the
// tree provides locally. root is the immutable package root (falling back
// to filepath.Dir(execPath) when empty), so flat bundles, lib/-subdir
// layouts (mistral.rs CUDA), and bin/ + sibling lib/ layouts (seppia) are
// all covered — companion libraries extracted into the tree are present
// when the patch runs.
func scanPackageELFs(_ context.Context, root, execPath string) ([]packageELF, map[string]bool, error) {
	if root == "" {
		root = filepath.Dir(execPath)
	}
	local := map[string]bool{}
	var elfs []packageELF
	probes := 0
	werr := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil // unreadable corner: best effort
		}
		if d.IsDir() {
			return nil
		}
		name := d.Name()
		isExe := path == execPath
		if !isExe && !strings.Contains(name, ".so") {
			return nil
		}
		local[name] = true
		if probes >= maxDependencyProbes {
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 {
			return nil // never patched: patchelf would replace the symlink
		}
		probes++
		needed, rpath, rerr := elfDynamicInfo(path)
		if rerr != nil {
			return nil // not a parseable ELF: skip
		}
		rel, relErr := filepath.Rel(root, path)
		if relErr != nil {
			rel = name
		}
		elfs = append(elfs, packageELF{path: path, rel: filepath.ToSlash(rel), needed: needed, rpath: rpath})
		return nil
	})
	if werr != nil {
		return nil, nil, fmt.Errorf("installer: walk package tree %s: %w", root, werr)
	}
	return elfs, local, nil
}

// unionNeededLibraries returns the sorted union of the DT_NEEDED names
// of every scanned ELF.
func unionNeededLibraries(elfs []packageELF) []string {
	set := map[string]bool{}
	for _, e := range elfs {
		for _, n := range e.needed {
			set[n] = true
		}
	}
	out := make([]string, 0, len(set))
	for n := range set {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// unresolvedDependencyNames filters the needed library names down to the
// ones that resolve NEITHER inside the package tree NOR in any of the
// already-discovered host directories — the transitive host dependencies
// the /nix/store probe must cover. Empty covered dirs are ignored.
func unresolvedDependencyNames(needed []string, local map[string]bool, coveredDirs []string) []string {
	var out []string
	for _, name := range needed {
		if local[name] {
			continue
		}
		covered := false
		for _, dir := range coveredDirs {
			if dir == "" {
				continue
			}
			if dirContainsAny(dir, name) {
				covered = true
				break
			}
		}
		if !covered {
			out = append(out, name)
		}
	}
	return out
}

// discoverNixStoreLibraries finds the /nix/store (and Nix profile) lib
// directories that provide the named libraries — the generic last resort for
// transitive host dependencies no fixed discovery covers (OpenSSL's
// libssl.so.3 / libcrypto.so.3 for the upstream llama.cpp release bundles,
// for example). Fast known Nix library directories are probed first; only
// still-unresolved names fall back to scanning directory entries in
// /nix/store (skipping non-directory .drv/file entries with zero extra stat
// syscalls and stopping once every remaining name reaches maxStoreLibMatches).
func discoverNixStoreLibraries(names []string) map[string][]string {
	found := map[string][]string{}
	if len(names) == 0 {
		return found
	}

	// Fast path: check active Nix profile and loader env directories first.
	var fastDirs []string
	for _, envName := range []string{"NIX_LD_LIBRARY_PATH", "LD_LIBRARY_PATH"} {
		for _, d := range strings.Split(os.Getenv(envName), ":") {
			if d = strings.TrimSpace(d); d != "" {
				fastDirs = append(fastDirs, d)
			}
		}
	}
	fastDirs = append(fastDirs, "/run/current-system/sw/lib", "/nix/var/nix/profiles/default/lib")

	matches := map[string][]string{}
	seenDir := map[string]map[string]bool{}
	addMatch := func(name, dir string) {
		if seenDir[name] == nil {
			seenDir[name] = map[string]bool{}
		}
		if seenDir[name][dir] {
			return
		}
		seenDir[name][dir] = true
		matches[name] = append(matches[name], dir)
	}
	for _, dir := range fastDirs {
		fi, err := os.Stat(dir)
		if err != nil || !fi.IsDir() {
			continue
		}
		for _, name := range names {
			if _, serr := os.Stat(filepath.Join(dir, name)); serr == nil {
				addMatch(name, dir)
			}
		}
	}

	// Only scan /nix/store for libraries not yet found in the fast paths.
	var pending []string
	for _, name := range names {
		if len(matches[name]) == 0 {
			pending = append(pending, name)
		}
	}
	if len(pending) > 0 {
		if entries, err := os.ReadDir("/nix/store"); err == nil {
			for _, e := range entries {
				// Skip .drv files and regular store files without a stat syscall.
				if !e.IsDir() {
					continue
				}
				base := filepath.Join("/nix/store", e.Name())
				for _, sub := range []string{"lib", "lib64"} {
					dir := filepath.Join(base, sub)
					fi, serr := os.Stat(dir)
					if serr != nil || !fi.IsDir() {
						continue
					}
					for _, name := range pending {
						if len(matches[name]) >= maxStoreLibMatches {
							continue
						}
						if _, nerr := os.Stat(filepath.Join(dir, name)); nerr != nil {
							continue
						}
						addMatch(name, dir)
					}
				}
				// Stop scanning once every pending library has hit its match cap.
				allFull := true
				for _, name := range pending {
					if len(matches[name]) < maxStoreLibMatches {
						allFull = false
						break
					}
				}
				if allFull {
					break
				}
			}
		}
	}

	for name, dirs := range matches {
		sort.Strings(dirs)
		if len(dirs) > maxStoreLibMatches {
			dirs = dirs[:maxStoreLibMatches]
		}
		found[name] = dirs
	}
	return found
}

// combineRunPath builds the patched library search path: "$ORIGIN" and
// "$ORIGIN/lib" at the FRONT (so companion runtime libraries extracted
// beside the executable and in its lib/ subdirectory are found first),
// then the original RUNPATH/RPATH entries preserved verbatim, then the
// discovered NixOS compatibility directories (extras: the Nix glibc lib
// dir, the gcc-lib dir, the vulkan-loader dir for Vulkan backends and
// /run/opengl-driver/lib when it exists on the host). Empty entries and
// duplicates are dropped while preserving order.
func combineRunPath(current string, extras ...string) string {
	parts := []string{"$ORIGIN", "$ORIGIN/lib"}
	if current != "" {
		parts = append(parts, strings.Split(current, ":")...)
	}
	parts = append(parts, extras...)
	seen := make(map[string]bool, len(parts))
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" || seen[part] {
			continue
		}
		seen[part] = true
		out = append(out, part)
	}
	return strings.Join(out, ":")
}

// applyNixOSCompat patches one staged prebuilt-upstream executable for
// NixOS hosts and returns the audit record plus applied=true. backend is
// the engine backend ("cpu", "cuda" or "vulkan"); only "vulkan" pulls in
// the vulkan-loader discovery. It is a NO-OP (applied=false, zero record)
// when the linkage is not "prebuilt-upstream", the host does not run the
// NixOS stub-ld, or skip is set; on a NixOS host with the stub-ld it
// FAILS LOUDLY when patchelf/readelf or a Nix glibc linker cannot be
// found — installing a binary that cannot run is never silently accepted.
//
// The patch is a set of patchelf invocations on the staged files
// (exec.CommandContext with explicit argv, never a shell):
//
//	patchelf --set-interpreter <NIX_LD> --force-rpath --set-rpath <combined> <exec>
//	patchelf --force-rpath --set-rpath <so-combined> <each bundled .so with host deps>
//
// <combined> is built by combineRunPath: "$ORIGIN:$ORIGIN/lib" at the
// FRONT (companion runtime libraries beside the executable and in its
// lib/ subdirectory), then the original RUNPATH/RPATH verbatim, then the
// discovered NixOS compatibility directories: the glibc lib dir holding
// <NIX_LD>, the discovered gcc-lib dir (libstdc++/libgcc_s/libgomp), the
// vulkan-loader dir for the vulkan backend, /run/opengl-driver/lib when
// present, and the /nix/store dirs resolved for the package's unresolved
// transitive host dependencies (e.g. OpenSSL). --force-rpath writes
// DT_RPATH (precedence over LD_LIBRARY_PATH). Because an rpath tag
// applies per object to its OWN direct dependencies only, every bundled
// .so file with a non-local DT_NEEDED gets its own rpath extended with
// the same host dirs — that is what makes the transitive host
// dependencies of upstream bundles resolve with zero LD_LIBRARY_PATH.
func applyNixOSCompat(ctx context.Context, packageRoot, execPath, linkage, backend string, skip bool, now time.Time) (NixOSCompatRecord, bool, error) {
	if skip {
		return NixOSCompatRecord{}, false, nil
	}
	if linkage != store.LinkagePrebuiltUpstream && linkage != store.LinkageManagedPython {
		return NixOSCompatRecord{}, false, nil
	}
	stub, err := isNixOSStubLD()
	if err != nil {
		return NixOSCompatRecord{}, false, err
	}
	if !stub {
		return NixOSCompatRecord{}, false, nil
	}
	if _, err := exec.LookPath("patchelf"); err != nil {
		return NixOSCompatRecord{}, false, errors.New("installer: NixOS stub-ld detected: patchelf is required to make prebuilt-upstream executables runnable on this host (install patchelf, or pass --no-nixos-patch to skip)")
	}
	original, err := hashFileSHA256(execPath)
	if err != nil {
		return NixOSCompatRecord{}, false, fmt.Errorf("installer: hash executable before NixOS patch: %w", err)
	}
	nixLD, err := discoverNixGLibcLinker(ctx)
	if err != nil {
		return NixOSCompatRecord{}, false, err
	}
	// The glibc lib directory holding the discovered loader: its
	// ld-linux-x86-64.so.2 sibling libraries (libc.so.6, libm.so.6, ...)
	// must be discoverable through the patched search path too.
	nixGLibcLib := filepath.Dir(nixLD)
	nixGCCLib := discoverNixGCCLib(ctx)
	var nixVulkanLib string
	if backend == "vulkan" {
		nixVulkanLib = discoverNixVulkanLib(ctx)
	}
	current, err := elfRunPath(ctx, execPath)
	if err != nil {
		return NixOSCompatRecord{}, false, err
	}
	var extras []string
	extras = append(extras, nixGLibcLib, nixGCCLib)
	if backend == "vulkan" {
		extras = append(extras, nixVulkanLib)
	}
	if dirContainsAny(openglDriverLib, "libcuda.so.1", "libvulkan.so.1", "libGL.so.1", "libze_loader.so.1") {
		extras = append(extras, openglDriverLib)
	}
	// Generic transitive host-dependency resolution. An rpath tag applies
	// per object to THAT object's own direct dependencies only (verified
	// empirically: an executable's DT_RPATH does NOT resolve a library
	// needed by one of its dependency .so files). So the package tree is
	// scanned and two things happen:
	//
	//   1. every DT_NEEDED of the tree that resolves neither locally nor
	//      in a discovered directory is probed against /nix/store (the
	//      upstream llama.cpp b13465 bundles need OpenSSL's
	//      libssl.so.3 / libcrypto.so.3 transitively through
	//      libllama-common.so), and the matching store lib dirs join the
	//      host search path;
	//   2. EVERY bundled .so file with a non-local DT_NEEDED gets its OWN
	//      rpath extended with those host dirs, so the transitive host
	//      dependencies of upstream bundles (each bundle .so's
	//      libstdc++.so.6 / libgcc_s.so.1 / libgomp.so.1, and
	//      libllama-common.so's libssl.so.3) resolve with zero
	//      LD_LIBRARY_PATH.
	elfs, localNames, derr := scanPackageELFs(ctx, packageRoot, execPath)
	if derr != nil {
		return NixOSCompatRecord{}, false, derr
	}
	var coveredDirs []string
	for _, dir := range extras {
		if dir != "" {
			coveredDirs = append(coveredDirs, dir)
		}
	}
	unresolved := unresolvedDependencyNames(unionNeededLibraries(elfs), localNames, coveredDirs)
	if linkage == store.LinkageManagedPython {
		// NumPy wheels load libz after the interpreter has been staged.
		unresolved = append(unresolved, "libz.so.1")
	}
	discovered := discoverNixStoreLibraries(unresolved)
	var discoveredEntries []HostLibraryEntry
	for _, name := range unresolved {
		dirs := discovered[name]
		if len(dirs) == 0 {
			continue
		}
		extras = append(extras, dirs...)
		discoveredEntries = append(discoveredEntries, HostLibraryEntry{Library: name, Dirs: dirs})
	}
	combined := combineRunPath(current, extras...)
	args := []string{"--set-interpreter", nixLD, "--force-rpath", "--set-rpath", combined}
	if linkage == store.LinkageManagedPython && nixGCCLib != "" {
		// CPU Torch extensions use their own RUNPATH. Load the host C++ runtime
		// from the interpreter's verified search path before Python imports them.
		args = append(args, "--add-needed", "libstdc++.so.6")
	}
	patch := exec.CommandContext(ctx, "patchelf", append(args, execPath)...)
	if out, perr := patch.CombinedOutput(); perr != nil {
		return NixOSCompatRecord{}, false, fmt.Errorf("installer: patchelf %s: %w: %s", execPath, perr, strings.TrimSpace(string(out)))
	}
	// patchelf rewrites the file; make sure it stays executable.
	if err := os.Chmod(execPath, 0o755); err != nil {
		return NixOSCompatRecord{}, false, fmt.Errorf("installer: chmod %s after patch: %w", execPath, err)
	}
	// Extend the rpath of every bundled shared object that carries a
	// non-local DT_NEEDED (its host dependencies). Symlinks are skipped
	// (scanPackageELFs never lists them: patchelf would replace the
	// symlink with a real file and break the version chain); the real
	// file behind each symlink is patched itself. Each .so keeps its
	// existing rpath entries (usually "$ORIGIN") and gains the host dirs.
	var patchedSOs []string
	for _, e := range elfs {
		if e.path == execPath {
			continue
		}
		hasNonLocal := false
		for _, n := range e.needed {
			if !localNames[n] {
				hasNonLocal = true
				break
			}
		}
		if !hasNonLocal {
			continue // every dependency is a bundled sibling: $ORIGIN covers it
		}
		mode := os.FileMode(0o755)
		if fi, serr := os.Stat(e.path); serr == nil {
			mode = fi.Mode().Perm()
		}
		soRpath := combineRunPath(e.rpath, extras...)
		soPatch := exec.CommandContext(ctx, "patchelf", "--force-rpath", "--set-rpath", soRpath, e.path)
		if out, perr := soPatch.CombinedOutput(); perr != nil {
			return NixOSCompatRecord{}, false, fmt.Errorf("installer: patchelf %s: %w: %s", e.path, perr, strings.TrimSpace(string(out)))
		}
		if err := os.Chmod(e.path, mode); err != nil {
			return NixOSCompatRecord{}, false, fmt.Errorf("installer: chmod %s after patch: %w", e.path, err)
		}
		patchedSOs = append(patchedSOs, e.rel)
	}
	patched, err := hashFileSHA256(execPath)
	if err != nil {
		return NixOSCompatRecord{}, false, fmt.Errorf("installer: hash executable after NixOS patch: %w", err)
	}
	rec := NixOSCompatRecord{
		Schema:                   1,
		OriginalExecutableSHA256: original,
		PatchedExecutableSHA256:  patched,
		Interpreter:              nixLD,
		RunPath:                  combined,
		PatchedAt:                now.UTC().Format(time.RFC3339),
		DiscoveredHostLibraries:  discoveredEntries,
		PatchedSharedObjects:     patchedSOs,
	}
	return rec, true, nil
}
