package installer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/llm-manager/llm-manager/internal/store"
)

// This file implements the NixOS interpreter compatibility patch for
// prebuilt-upstream installs (owner-approved Option 1 amendment,
// ARCHITECTURE.md §5): official upstream Linux release binaries carry a
// standard "/lib64/ld-linux-x86-64.so.2" PT_INTERP. On NixOS that path is
// a stub-ld placeholder that cannot load a foreign glibc binary, so the
// staged executable is repointed at the real Nix glibc linker and its
// RUNPATH is extended to keep "$ORIGIN"-relative loading working for the
// companion runtime libraries extracted beside the executable.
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

// nixOSLoaderPath is the x86_64 glibc loader path whose NixOS stub-ld
// replacement triggers the compatibility patch.
const nixOSLoaderPath = "/lib64/ld-linux-x86-64.so.2"

// NixOSCompatRecord is the audit record of one applied NixOS
// compatibility patch. It lives inside the immutable install directory
// (nixos-compat.json) and preserves the ORIGINAL upstream executable
// digest next to the post-patch digest, the discovered Nix glibc linker
// and the final RUNPATH.
type NixOSCompatRecord struct {
	Schema                   int    `json:"schema"`
	OriginalExecutableSHA256 string `json:"original_executable_sha256"`
	PatchedExecutableSHA256  string `json:"patched_executable_sha256"`
	Interpreter              string `json:"interpreter"`
	RunPath                  string `json:"runpath"`
	PatchedAt                string `json:"patched_at"`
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
	fi, err := os.Lstat(nixOSLoaderPath)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return false, nil
		}
		return false, fmt.Errorf("installer: inspect %s: %w", nixOSLoaderPath, err)
	}
	if fi.Mode()&os.ModeSymlink == 0 {
		return false, nil
	}
	target, err := os.Readlink(nixOSLoaderPath)
	if err != nil {
		return false, fmt.Errorf("installer: readlink %s: %w", nixOSLoaderPath, err)
	}
	return strings.Contains(target, "stub-ld"), nil
}

// discoverNixGLibcLinker finds the real Nix glibc dynamic linker to use
// as the patched PT_INTERP:
//
//  1. $NIX_LD — the explicit loader path, when it names a regular file.
//  2. $NIX_GLIBC_LIB — a glibc lib directory containing
//     ld-linux-x86-64.so.2.
//  3. The PT_INTERP of a NixOS system binary (readelf -l), which is the
//     nix store glibc loader the system itself uses.
func discoverNixGLibcLinker(ctx context.Context) (string, error) {
	if v := strings.TrimSpace(os.Getenv("NIX_LD")); v != "" {
		if fi, err := os.Stat(v); err == nil && !fi.IsDir() {
			return v, nil
		}
	}
	if v := strings.TrimSpace(os.Getenv("NIX_GLIBC_LIB")); v != "" {
		cand := filepath.Join(v, "ld-linux-x86-64.so.2")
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
// by parsing "readelf -l" output. The command runs with explicit argv —
// never through a shell (AGENTGUIDE.md §4).
func elfProgramInterpreter(ctx context.Context, path string) (string, error) {
	out, err := exec.CommandContext(ctx, "readelf", "-l", path).Output()
	if err != nil {
		return "", fmt.Errorf("installer: readelf -l %s: %w", path, err)
	}
	for _, line := range strings.Split(string(out), "\n") {
		_, rest, ok := strings.Cut(line, "[Requesting program interpreter:")
		if !ok {
			continue
		}
		interp, _, ok := strings.Cut(rest, "]")
		if !ok {
			continue
		}
		interp = strings.TrimSpace(interp)
		if interp != "" {
			return interp, nil
		}
	}
	return "", fmt.Errorf("installer: %s has no PT_INTERP", path)
}

// elfRunPath returns the current RUNPATH of an ELF executable (falling
// back to RPATH when no RUNPATH tag is present), or "" when neither tag
// exists. The value keeps its original colon-separated form.
func elfRunPath(ctx context.Context, path string) (string, error) {
	out, err := exec.CommandContext(ctx, "readelf", "-d", path).Output()
	if err != nil {
		return "", fmt.Errorf("installer: readelf -d %s: %w", path, err)
	}
	runpath, rpath := "", ""
	for _, line := range strings.Split(string(out), "\n") {
		value, ok := bracketedValue(line)
		if !ok {
			continue
		}
		switch {
		case strings.Contains(line, "(RUNPATH)"):
			runpath = value
		case strings.Contains(line, "(RPATH)"):
			rpath = value
		}
	}
	if runpath != "" {
		return runpath, nil
	}
	return rpath, nil
}

// combineRunPath builds the patched RUNPATH: "$ORIGIN:$ORIGIN/lib" at the
// FRONT (so companion runtime libraries extracted beside the executable
// and in its lib/ subdirectory are found first), then the original RUNPATH
// preserved verbatim behind them.
func combineRunPath(current string) string {
	combined := "$ORIGIN:$ORIGIN/lib"
	if current != "" {
		combined += ":" + current
	}
	return combined
}

// bracketedValue extracts the content between the first "[" and the last
// "]" of a readelf -d line (the library runpath value).
func bracketedValue(line string) (string, bool) {
	start := strings.IndexByte(line, '[')
	end := strings.LastIndexByte(line, ']')
	if start < 0 || end <= start {
		return "", false
	}
	return line[start+1 : end], true
}

// applyNixOSCompat patches one staged prebuilt-upstream executable for
// NixOS hosts and returns the audit record plus applied=true. It is a
// NO-OP (applied=false, zero record) when the linkage is not
// "prebuilt-upstream", the host does not run the NixOS stub-ld, or skip
// is set; on a NixOS host with the stub-ld it FAILS LOUDLY when
// patchelf/readelf or a Nix glibc linker cannot be found — installing a
// binary that cannot run is never silently accepted.
//
// The patch itself is exactly two patchelf operations on the staged file
// (exec.CommandContext with explicit argv, never a shell):
//
//	patchelf --set-interpreter <NIX_LD> --set-rpath "$ORIGIN:$ORIGIN/lib:<existing>" <exec>
//
// "$ORIGIN:$ORIGIN/lib" is placed at the FRONT of the RUNPATH so the
// companion runtime libraries extracted beside the executable (and in
// its lib/ subdirectory) are found first, then the original RUNPATH is
// preserved verbatim behind them.
func applyNixOSCompat(ctx context.Context, execPath, linkage string, skip bool, now time.Time) (NixOSCompatRecord, bool, error) {
	if skip {
		return NixOSCompatRecord{}, false, nil
	}
	if linkage != store.LinkagePrebuiltUpstream {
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
	if _, err := exec.LookPath("readelf"); err != nil {
		return NixOSCompatRecord{}, false, errors.New("installer: NixOS stub-ld detected: readelf is required to inspect prebuilt-upstream executables on this host (install binutils, or pass --no-nixos-patch to skip)")
	}
	original, err := hashFileSHA256(execPath)
	if err != nil {
		return NixOSCompatRecord{}, false, fmt.Errorf("installer: hash executable before NixOS patch: %w", err)
	}
	nixLD, err := discoverNixGLibcLinker(ctx)
	if err != nil {
		return NixOSCompatRecord{}, false, err
	}
	current, err := elfRunPath(ctx, execPath)
	if err != nil {
		return NixOSCompatRecord{}, false, err
	}
	combined := combineRunPath(current)
	patch := exec.CommandContext(ctx, "patchelf", "--set-interpreter", nixLD, "--set-rpath", combined, execPath)
	if out, perr := patch.CombinedOutput(); perr != nil {
		return NixOSCompatRecord{}, false, fmt.Errorf("installer: patchelf %s: %w: %s", execPath, perr, strings.TrimSpace(string(out)))
	}
	// patchelf rewrites the file; make sure it stays executable.
	if err := os.Chmod(execPath, 0o755); err != nil {
		return NixOSCompatRecord{}, false, fmt.Errorf("installer: chmod %s after patch: %w", execPath, err)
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
	}
	return rec, true, nil
}
