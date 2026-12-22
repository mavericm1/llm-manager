package installer

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment: the NixOS interpreter/RUNPATH
// compatibility patch. The pure pieces are unit-tested everywhere; the
// full patch runs only on hosts that actually run the NixOS stub-ld (this
// repository's development host is NixOS) and skips elsewhere.
// ---------------------------------------------------------------------------

func TestCombineRunPath(t *testing.T) {
	if got := combineRunPath(""); got != "$ORIGIN:$ORIGIN/lib" {
		t.Errorf("combineRunPath(\"\") = %q", got)
	}
	if got := combineRunPath("/opt/libs:/usr/lib"); got != "$ORIGIN:$ORIGIN/lib:/opt/libs:/usr/lib" {
		t.Errorf("combineRunPath with existing = %q", got)
	}
	// Extras are appended behind the original path; empty entries are
	// dropped and duplicates (including against $ORIGIN and earlier
	// extras) are removed while preserving order.
	got := combineRunPath("/opt/libs:/nix/store/glibc/lib", "/nix/store/glibc/lib", "/nix/store/gcc-lib/lib", "", "/run/opengl-driver/lib")
	want := "$ORIGIN:$ORIGIN/lib:/opt/libs:/nix/store/glibc/lib:/nix/store/gcc-lib/lib:/run/opengl-driver/lib"
	if got != want {
		t.Errorf("combineRunPath with extras = %q, want %q", got, want)
	}
	// An extra duplicating $ORIGIN is dropped.
	if got := combineRunPath("", "$ORIGIN", "$ORIGIN/lib"); got != "$ORIGIN:$ORIGIN/lib" {
		t.Errorf("combineRunPath dedup vs $ORIGIN = %q", got)
	}
}

func TestBracketedValue(t *testing.T) {
	line := "\t0x000000000000000f (RUNPATH)        Library runpath: [$ORIGIN:/opt/lib]"
	got, ok := bracketedValue(line)
	if !ok || got != "$ORIGIN:/opt/lib" {
		t.Errorf("bracketedValue = %q, %v", got, ok)
	}
	if _, ok := bracketedValue("no brackets here"); ok {
		t.Error("bracketedValue on plain line = ok, want false")
	}
	if _, ok := bracketedValue("[unbalanced"); ok {
		t.Error("bracketedValue on unbalanced line = ok, want false")
	}
}

func TestNixOSCompatRecordRoundTrip(t *testing.T) {
	dir := t.TempDir()
	rec := NixOSCompatRecord{
		Schema:                   1,
		OriginalExecutableSHA256: strings.Repeat("a", 64),
		PatchedExecutableSHA256:  strings.Repeat("b", 64),
		Interpreter:              "/nix/store/abc-glibc-2.39/lib/ld-linux-x86-64.so.2",
		RunPath:                  "$ORIGIN:$ORIGIN/lib",
		PatchedAt:                "2026-12-18T00:00:00Z",
	}
	if err := writeNixOSCompatRecord(dir, rec); err != nil {
		t.Fatalf("writeNixOSCompatRecord: %v", err)
	}
	got, err := ReadNixOSCompatRecord(dir)
	if err != nil {
		t.Fatalf("ReadNixOSCompatRecord: %v", err)
	}
	if !reflect.DeepEqual(got, rec) {
		t.Errorf("round trip = %+v, want %+v", got, rec)
	}
	if _, err := ReadNixOSCompatRecord(t.TempDir()); err == nil {
		t.Error("missing record: err = nil, want error")
	}
}

func TestApplyNixOSCompatNoops(t *testing.T) {
	ctx := context.Background()
	now := time.Now().UTC()
	execPath := filepath.Join(t.TempDir(), "exe")
	if err := os.WriteFile(execPath, []byte("not an elf"), 0o755); err != nil {
		t.Fatal(err)
	}

	// --no-nixos-patch is always a no-op (even on a NixOS host).
	rec, applied, err := applyNixOSCompat(ctx, filepath.Dir(execPath), execPath, store.LinkagePrebuiltUpstream, "cpu", true, now)
	if err != nil || applied || rec.Schema != 0 {
		t.Errorf("skip: rec = %+v, applied = %v, err = %v", rec, applied, err)
	}
	// Only prebuilt-upstream linkage is patched.
	for _, linkage := range []string{store.LinkageFullyStatic, store.LinkageDriverDependent, store.LinkageExternal, ""} {
		_, applied, err := applyNixOSCompat(ctx, filepath.Dir(execPath), execPath, linkage, "cpu", false, now)
		if err != nil || applied {
			t.Errorf("linkage %q: applied = %v, err = %v, want no-op", linkage, applied, err)
		}
	}
	// The executable was never touched.
	data, _ := os.ReadFile(execPath)
	if string(data) != "not an elf" {
		t.Error("executable was modified by a no-op patch")
	}
}

func TestDiscoverNixGLibcLinkerFromEnv(t *testing.T) {
	ctx := context.Background()
	t.Setenv("NIX_LD", "")
	t.Setenv("NIX_GLIBC_LIB", "")

	// NIX_LD names a regular file: used verbatim.
	ld := filepath.Join(t.TempDir(), "ld-linux-x86-64.so.2")
	if err := os.WriteFile(ld, []byte("fake loader"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("NIX_LD", ld)
	got, err := discoverNixGLibcLinker(ctx)
	if err != nil || got != ld {
		t.Errorf("NIX_LD discovery = %q, %v", got, err)
	}

	// NIX_LD wins over NIX_GLIBC_LIB.
	libDir := t.TempDir()
	libPath := filepath.Join(libDir, "ld-linux-x86-64.so.2")
	if err := os.WriteFile(libPath, []byte("fake loader"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("NIX_GLIBC_LIB", libDir)
	got, err = discoverNixGLibcLinker(ctx)
	if err != nil || got != ld {
		t.Errorf("NIX_LD precedence = %q, %v", got, err)
	}

	// Without NIX_LD, NIX_GLIBC_LIB provides <dir>/ld-linux-x86-64.so.2.
	t.Setenv("NIX_LD", "")
	got, err = discoverNixGLibcLinker(ctx)
	if err != nil || got != libPath {
		t.Errorf("NIX_GLIBC_LIB discovery = %q, %v", got, err)
	}
}

func TestDirContainsAny(t *testing.T) {
	dir := t.TempDir()
	if dirContainsAny(dir, "libstdc++.so.6") {
		t.Error("empty dir contains libstdc++.so.6")
	}
	if err := os.WriteFile(filepath.Join(dir, "libgcc_s.so.1"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !dirContainsAny(dir, "libstdc++.so.6", "libgcc_s.so.1") {
		t.Error("dir with libgcc_s.so.1 does not contain it")
	}
	// A directory named like a library never counts.
	if err := os.Mkdir(filepath.Join(dir, "libvulkan.so.1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if dirContainsAny(dir, "libvulkan.so.1") {
		t.Error("directory entry counts as a library")
	}
}

func TestNixStoreLibraryDirs(t *testing.T) {
	got := nixStoreLibraryDirs("/nix/store/abc-glibc/lib:/opt/libs:/nix/store/def-gcc-lib/lib:")
	want := []string{"/nix/store/abc-glibc/lib", "/nix/store/def-gcc-lib/lib"}
	if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("nixStoreLibraryDirs = %v, want %v", got, want)
	}
	if dirs := nixStoreLibraryDirs(""); len(dirs) != 0 {
		t.Errorf("nixStoreLibraryDirs(\"\") = %v, want empty", dirs)
	}
}

func TestDiscoverNixGCCLibFromEnv(t *testing.T) {
	ctx := context.Background()
	t.Setenv("NIX_GCC_LIB", "")

	// NIX_GCC_LIB naming a dir with libstdc++.so.6 wins verbatim.
	libDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(libDir, "libstdc++.so.6"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("NIX_GCC_LIB", libDir)
	if got := discoverNixGCCLib(ctx); got != libDir {
		t.Errorf("NIX_GCC_LIB discovery = %q, want %q", got, libDir)
	}

	// NIX_GCC_LIB without a C++ runtime is rejected: discovery falls
	// through to the PATH probes (which may or may not succeed depending
	// on the host, so only "not the invalid dir" is asserted here).
	empty := t.TempDir()
	t.Setenv("NIX_GCC_LIB", empty)
	if got := discoverNixGCCLib(ctx); got == empty {
		t.Error("NIX_GCC_LIB pointing at a dir without libstdc++/libgcc_s was accepted")
	}
}

func TestDiscoverNixVulkanLibFromEnv(t *testing.T) {
	ctx := context.Background()
	t.Setenv("NIX_VULKAN_LIB", "")

	libDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(libDir, "libvulkan.so.1"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("NIX_VULKAN_LIB", libDir)
	if got := discoverNixVulkanLib(ctx); got != libDir {
		t.Errorf("NIX_VULKAN_LIB discovery = %q, want %q", got, libDir)
	}

	empty := t.TempDir()
	t.Setenv("NIX_VULKAN_LIB", empty)
	if got := discoverNixVulkanLib(ctx); got == empty {
		t.Error("NIX_VULKAN_LIB pointing at a dir without libvulkan.so.1 was accepted")
	}
}

// TestApplyNixOSCompatFullPatchOnNixOS runs the REAL patch against a copy
// of a live system ELF, but only on hosts that run the NixOS stub-ld (the
// only hosts where the patch triggers). Elsewhere it skips: the no-op
// behaviour is covered by TestApplyNixOSCompatNoops.
func TestApplyNixOSCompatFullPatchOnNixOS(t *testing.T) {
	stub, err := isNixOSStubLD()
	if err != nil {
		t.Fatalf("isNixOSStubLD: %v", err)
	}
	if !stub {
		t.Skip("host does not run the NixOS stub-ld: the patch is a no-op here (covered by TestApplyNixOSCompatNoops)")
	}
	const systemBinary = "/run/current-system/sw/bin/env"
	if _, err := os.Stat(systemBinary); err != nil {
		t.Skipf("%s unavailable: %v", systemBinary, err)
	}
	if _, err := exec.LookPath("patchelf"); err != nil {
		t.Skipf("patchelf unavailable: %v", err)
	}

	// Patch a WRITABLE COPY of a real system ELF. The copy keeps the
	// basename "env": NixOS coreutils is a multicall binary that
	// dispatches on argv[0], so only the name "env" still runs.
	original := filepath.Join(t.TempDir(), "env-original")
	data, err := os.ReadFile(systemBinary)
	if err != nil {
		t.Fatalf("read %s: %v", systemBinary, err)
	}
	if err := os.WriteFile(original, data, 0o755); err != nil {
		t.Fatal(err)
	}
	execPath := filepath.Join(t.TempDir(), "env")
	if err := os.WriteFile(execPath, data, 0o755); err != nil {
		t.Fatal(err)
	}
	// A bundled shared object beside the executable: a copy of the same
	// system ELF under a ".so" name. Its DT_NEEDED (libc.so.6 & co.) are
	// non-local, so the patch must extend ITS OWN rpath with the host
	// dirs (an executable's rpath does not cover a dependency's own
	// dependencies — the per-object rule this amendment fixes).
	soPath := filepath.Join(filepath.Dir(execPath), "libhostdep.so")
	if err := os.WriteFile(soPath, data, 0o644); err != nil {
		t.Fatal(err)
	}

	rec, applied, err := applyNixOSCompat(context.Background(), filepath.Dir(execPath), execPath, store.LinkagePrebuiltUpstream, "cpu", false, time.Now().UTC())
	if err != nil {
		t.Fatalf("applyNixOSCompat: %v", err)
	}
	if !applied {
		t.Fatal("applied = false on a NixOS stub-ld host, want true")
	}
	if rec.Schema != 1 || rec.OriginalExecutableSHA256 == "" || rec.PatchedExecutableSHA256 == "" {
		t.Fatalf("record incomplete: %+v", rec)
	}
	if rec.OriginalExecutableSHA256 == rec.PatchedExecutableSHA256 {
		t.Error("patched digest equals the original: patchelf did not rewrite the file")
	}
	if !strings.HasPrefix(rec.Interpreter, "/nix/store/") || !strings.Contains(rec.Interpreter, "ld-linux") {
		t.Errorf("interpreter = %q, want a /nix/store glibc linker", rec.Interpreter)
	}
	if !strings.HasPrefix(rec.RunPath, "$ORIGIN:$ORIGIN/lib") {
		t.Errorf("runpath = %q, want $ORIGIN first", rec.RunPath)
	}
	// The glibc lib dir holding the discovered interpreter is part of the
	// patched search path (its libc.so.6 & co. resolve through it).
	glibcLib := filepath.Dir(rec.Interpreter)
	if !strings.Contains(rec.RunPath, glibcLib) {
		t.Errorf("runpath = %q, want it to contain the glibc lib dir %q", rec.RunPath, glibcLib)
	}
	// --force-rpath: the executable carries DT_RPATH (which takes
	// precedence over LD_LIBRARY_PATH for its own direct dependencies),
	// NOT DT_RUNPATH. The transitive host dependencies of bundled .so
	// files are covered by patching each .so's own rpath (below).
	dyn, derr := exec.CommandContext(context.Background(), "readelf", "-d", execPath).Output()
	if derr != nil {
		t.Fatalf("readelf -d: %v", derr)
	}
	if !strings.Contains(string(dyn), "(RPATH)") {
		t.Error("patched binary has no DT_RPATH tag: --force-rpath was not applied")
	}
	if strings.Contains(string(dyn), "(RUNPATH)") {
		t.Error("patched binary carries DT_RUNPATH: the design writes DT_RPATH")
	}
	// The record is readable back from the directory.
	if err := writeNixOSCompatRecord(filepath.Dir(execPath), rec); err != nil {
		t.Fatal(err)
	}
	got, err := ReadNixOSCompatRecord(filepath.Dir(execPath))
	if err != nil || !reflect.DeepEqual(got, rec) {
		t.Fatalf("record round trip = %+v, want %+v (%v)", got, rec, err)
	}
	// The bundled .so beside the executable had its OWN rpath extended
	// with the host dirs (the per-object rule this amendment fixes): it
	// is recorded, and its DT_RPATH now carries the glibc lib dir.
	foundSO := false
	for _, p := range rec.PatchedSharedObjects {
		if p == "libhostdep.so" {
			foundSO = true
		}
	}
	if !foundSO {
		t.Errorf("PatchedSharedObjects = %v, want it to include libhostdep.so", rec.PatchedSharedObjects)
	}
	soDyn, serr := exec.CommandContext(context.Background(), "readelf", "-d", soPath).Output()
	if serr != nil {
		t.Fatalf("readelf -d %s: %v", soPath, serr)
	}
	if !strings.Contains(string(soDyn), "(RPATH)") || !strings.Contains(string(soDyn), glibcLib) {
		t.Errorf("patched .so rpath missing DT_RPATH or the glibc lib dir %q", glibcLib)
	}
	// The patched binary still RUNS (the whole point of the patch: the
	// stub-ld cannot load a foreign glibc binary, the real linker can).
	out, err := exec.CommandContext(context.Background(), execPath, "--version").CombinedOutput()
	if err != nil {
		t.Fatalf("patched binary does not run (%v): %s", err, out)
	}
}

// TestApplyNixOSCompatSiblingLib verifies the seppia-style bin/<exe> +
// sibling lib/*.so layout: scanning from packageRoot discovers and patches
// shared objects in the sibling lib/ directory that filepath.Dir(execPath)
// (<root>/bin) would otherwise miss.
func TestApplyNixOSCompatSiblingLib(t *testing.T) {
	stub, err := isNixOSStubLD()
	if err != nil {
		t.Fatalf("isNixOSStubLD: %v", err)
	}
	if !stub {
		t.Skip("host does not run the NixOS stub-ld")
	}
	const systemBinary = "/run/current-system/sw/bin/env"
	if _, err := os.Stat(systemBinary); err != nil {
		t.Skipf("%s unavailable: %v", systemBinary, err)
	}
	if _, err := exec.LookPath("patchelf"); err != nil {
		t.Skipf("patchelf unavailable: %v", err)
	}

	data, err := os.ReadFile(systemBinary)
	if err != nil {
		t.Fatalf("read %s: %v", systemBinary, err)
	}
	pkgRoot := t.TempDir()
	binDir := filepath.Join(pkgRoot, "bin")
	libDir := filepath.Join(pkgRoot, "lib")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(libDir, 0o755); err != nil {
		t.Fatal(err)
	}
	execPath := filepath.Join(binDir, "env")
	if err := os.WriteFile(execPath, data, 0o755); err != nil {
		t.Fatal(err)
	}
	soPath := filepath.Join(libDir, "libhostdep.so")
	if err := os.WriteFile(soPath, data, 0o644); err != nil {
		t.Fatal(err)
	}

	rec, applied, err := applyNixOSCompat(context.Background(), pkgRoot, execPath, store.LinkagePrebuiltUpstream, "cpu", false, time.Now().UTC())
	if err != nil {
		t.Fatalf("applyNixOSCompat: %v", err)
	}
	if !applied {
		t.Fatal("applied = false on a NixOS stub-ld host, want true")
	}
	foundSO := false
	for _, p := range rec.PatchedSharedObjects {
		if p == "lib/libhostdep.so" {
			foundSO = true
		}
	}
	if !foundSO {
		t.Errorf("PatchedSharedObjects = %v, want it to include lib/libhostdep.so", rec.PatchedSharedObjects)
	}
	glibcLib := filepath.Dir(rec.Interpreter)
	soDyn, serr := exec.CommandContext(context.Background(), "readelf", "-d", soPath).Output()
	if serr != nil {
		t.Fatalf("readelf -d %s: %v", soPath, serr)
	}
	if !strings.Contains(string(soDyn), "(RPATH)") || !strings.Contains(string(soDyn), glibcLib) {
		t.Errorf("patched sibling .so rpath missing DT_RPATH or glibc lib dir %q", glibcLib)
	}
}

// ---------------------------------------------------------------------------
// Generic transitive host-dependency resolution (owner-approved Option 1
// amendment, 2026-12-18): the package DT_NEEDED closure is scanned and
// anything the discovered directories do not cover is probed against
// /nix/store (the upstream llama.cpp b13465 bundles need OpenSSL's
// libssl.so.3 / libcrypto.so.3 transitively through libllama-common.so).
// ---------------------------------------------------------------------------

func TestUnresolvedDependencyNames(t *testing.T) {
	covered := t.TempDir()
	if err := os.WriteFile(filepath.Join(covered, "libstdc++.so.6"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	local := map[string]bool{"libggml.so.1": true}
	got := unresolvedDependencyNames(
		[]string{"ld-linux-x86-64.so.2", "libggml.so.1", "libssl.so.3", "libstdc++.so.6"},
		local,
		[]string{"", covered},
	)
	// libggml.so.1 is local, libstdc++.so.6 is covered by the discovered
	// dir, empty dirs are ignored: only libssl.so.3 and the loader stay.
	want := []string{"ld-linux-x86-64.so.2", "libssl.so.3"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("unresolved = %v, want %v", got, want)
	}
}

func TestScanPackageELFs(t *testing.T) {
	if _, err := exec.LookPath("readelf"); err != nil {
		t.Skip("readelf unavailable")
	}
	const systemBinary = "/run/current-system/sw/bin/env"
	data, err := os.ReadFile(systemBinary)
	if err != nil {
		t.Skipf("%s unavailable: %v", systemBinary, err)
	}
	root := t.TempDir()
	execPath := filepath.Join(root, "env")
	if err := os.WriteFile(execPath, data, 0o755); err != nil {
		t.Fatal(err)
	}
	// A bundled .so stand-in (plain text: readelf fails on it, the scan
	// skips it as an ELF but still records it as a local name) and a
	// subdirectory .so (the mistral.rs lib/ layout).
	if err := os.WriteFile(filepath.Join(root, "libfake.so"), []byte("not an elf"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "lib"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "lib", "libnested.so.1"), []byte("not an elf"), 0o644); err != nil {
		t.Fatal(err)
	}

	elfs, local, err := scanPackageELFs(context.Background(), root, execPath)
	if err != nil {
		t.Fatalf("scanPackageELFs: %v", err)
	}
	// The real ELF (env) is scanned; its dependencies (libc.so.6 at
	// minimum) land in the union. The plain-text .so files are local
	// names but contribute no parseable ELF.
	needed := unionNeededLibraries(elfs)
	found := false
	for _, n := range needed {
		if n == "libc.so.6" {
			found = true
		}
	}
	if !found {
		t.Errorf("needed = %v, want it to include libc.so.6", needed)
	}
	for _, name := range []string{"env", "libfake.so", "libnested.so.1"} {
		if !local[name] {
			t.Errorf("local set missing %q (have %v)", name, local)
		}
	}
	// Only the real ELF is listed (the two plain-text .so files are not).
	if len(elfs) != 1 {
		t.Errorf("elfs = %d, want 1 (only the real ELF parses)", len(elfs))
	}
}

func TestDiscoverNixStoreLibraries(t *testing.T) {
	if _, err := os.Stat("/nix/store"); err != nil {
		t.Skip("/nix/store unavailable on this host")
	}
	// glibc is present in every Nix store: its lib dir must be found.
	found := discoverNixStoreLibraries([]string{"libc.so.6"})
	dirs := found["libc.so.6"]
	if len(dirs) == 0 {
		t.Fatal("discoverNixStoreLibraries(libc.so.6) = empty on a Nix store host")
	}
	for _, dir := range dirs {
		if _, err := os.Stat(filepath.Join(dir, "libc.so.6")); err != nil {
			t.Fatalf("returned dir %q does not hold libc.so.6: %v", dir, err)
		}
	}
	if len(dirs) > maxStoreLibMatches {
		t.Fatalf("returned %d dirs, want at most %d", len(dirs), maxStoreLibMatches)
	}
	// No names in, no work done.
	if got := discoverNixStoreLibraries(nil); len(got) != 0 {
		t.Fatalf("empty input = %v, want empty", got)
	}
}
