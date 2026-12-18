package installer

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/store"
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
	if got != rec {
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
	rec, applied, err := applyNixOSCompat(ctx, execPath, store.LinkagePrebuiltUpstream, true, now)
	if err != nil || applied || rec.Schema != 0 {
		t.Errorf("skip: rec = %+v, applied = %v, err = %v", rec, applied, err)
	}
	// Only prebuilt-upstream linkage is patched.
	for _, linkage := range []string{store.LinkageFullyStatic, store.LinkageDriverDependent, store.LinkageExternal, ""} {
		_, applied, err := applyNixOSCompat(ctx, execPath, linkage, false, now)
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

	rec, applied, err := applyNixOSCompat(context.Background(), execPath, store.LinkagePrebuiltUpstream, false, time.Now().UTC())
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
	// The record is readable back from the directory.
	if err := writeNixOSCompatRecord(filepath.Dir(execPath), rec); err != nil {
		t.Fatal(err)
	}
	got, err := ReadNixOSCompatRecord(filepath.Dir(execPath))
	if err != nil || got != rec {
		t.Fatalf("record round trip = %+v, %v", got, err)
	}
	// The patched binary still RUNS (the whole point of the patch: the
	// stub-ld cannot load a foreign glibc binary, the real linker can).
	out, err := exec.CommandContext(context.Background(), execPath, "--version").CombinedOutput()
	if err != nil {
		t.Fatalf("patched binary does not run (%v): %s", err, out)
	}
}
