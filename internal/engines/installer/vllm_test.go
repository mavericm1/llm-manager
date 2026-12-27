package installer

import (
	"archive/tar"
	"bytes"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestRegistryVLLMInstall(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("Linux CPython layout fixture")
	}
	sh, err := exec.LookPath("sh")
	if err != nil {
		t.Fatal(err)
	}
	uv := []byte("#!" + sh + "\ncase \" $* \" in *' --no-build --require-hashes '*) exit 0;; *) exit 1;; esac\n")
	py := []byte("#!" + sh + "\n[ \"$*\" = '-IB -m vllm.entrypoints.cli.main serve --help' ]\n")
	var comps []store.CompanionArchive
	for _, data := range [][]byte{
		buildTarGz(t, []tarEntry{{name: "bin/uv", body: uv}}),
		buildTarGz(t, []tarEntry{{name: "python/bin/python", typeflag: tar.TypeSymlink, linkname: "python3.12"}, {name: vllmPython, body: py}, {name: vllmEntry, body: []byte("entry")}}),
	} {
		srv := newArchiveServer(t, data, http.StatusOK)
		comps = append(comps, store.CompanionArchive{URLs: []string{srv.primaryU}, Size: int64(len(data)), SHA256: sha256Hex(data), ArchiveFormat: FormatTarGz})
	}
	lock := []byte(fmt.Sprintf("# llmmgr vllm v1 prebuilt-cpu r1 %s %s\n", comps[0].SHA256, comps[1].SHA256))
	srv := newArchiveServer(t, lock, http.StatusOK)
	a := makeArtifact(lock, sha256Hex(uv), []string{srv.primaryU}, "v1", 1, "python-lock", "bin/uv")
	a.Name, a.Adapter, a.Variant = "vllm", "vllm", "prebuilt-cpu"
	a.Linkage, a.GlibcMin, a.Formats, a.Companions = store.LinkageManagedPython, "2.39", []string{"safetensors"}, comps
	if runtime.GOARCH == "arm64" {
		a.Arch = "aarch64"
	}
	in, _ := testInstaller(t)
	ctx := t.Context()
	seedStableChannel(ctx, t, in.Stores, nil, a)
	opts := InstallOptions{Activate: true, SkipNixOSPatch: true, SkipFreshnessCheck: true}
	changed := a
	changed.RecipeRevision++
	if _, err := in.Install(ctx, changed, opts); err == nil || srv.hitCount() != 0 {
		t.Fatalf("unsigned metadata accepted: %v", err)
	}
	path := t.TempDir() + "/lock"
	if err := os.WriteFile(path, lock, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifiedVLLMLock(changed, path); err == nil {
		t.Fatal("wrong version accepted")
	}
	changed = a
	changed.Companions = []store.CompanionArchive{comps[1], comps[0]}
	if _, err := verifiedVLLMLock(changed, path); err == nil {
		t.Fatal("swapped archives accepted")
	}
	rec, err := in.Install(ctx, a, opts)
	if err != nil {
		t.Fatal(err)
	}
	if rec.Digest != a.SHA256 || rec.Origin != store.OriginRegistry || rec.ExecutablePath != vllmPython || rec.ExecutableSHA256 != sha256Hex(py) {
		t.Fatal(rec)
	}
	if _, err := os.Stat(filepath.Join(rec.InstallDir, "bin/uv")); !os.IsNotExist(err) {
		t.Fatalf("leftover bootstrap uv binary in install dir: %v", err)
	}
	srv.resetHits()
	if _, err := in.Install(ctx, a, opts); err != nil || srv.hitCount() != 0 {
		t.Fatalf("reuse failed: %v", err)
	}
	ref, err := in.ResolveExecutable(ctx, rec.Digest)
	if err != nil {
		t.Fatal(err)
	}
	seedStableChannel(ctx, t, in.Stores, []string{comps[1].SHA256}, a)
	if err := CheckLaunchRevocations(ctx, in.Stores, ref); !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("cached workload with revoked interpreter: %v", err)
	}
	if _, err := in.ResolveExecutable(ctx, rec.Digest); !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("revoked interpreter: %v", err)
	}
}

func TestVLLMLocksArchiveMatchesDisk(t *testing.T) {
	files, err := filepath.Glob("vllm-*-requirements.txt")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatal("no vllm-*-requirements.txt files found on disk")
	}
	digests := loadVLLMLockDigests()
	if len(digests) != len(files) {
		t.Fatalf("archive entries = %d, disk files = %d", len(digests), len(files))
	}
	for _, name := range files {
		want, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		got, ok := readVLLMLockFromArchive(name)
		if !ok {
			t.Fatalf("archive missing %s", name)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("archive entry %s differs from disk file", name)
		}
		if digests[name] != sha256Hex(want) {
			t.Fatalf("cached digest for %s = %s, want %s", name, digests[name], sha256Hex(want))
		}
	}
	if got := vllmRecipeFamily("prebuilt-vulkan"); got != "recipes/vllm" {
		t.Fatalf("vllmRecipeFamily(prebuilt-vulkan) = %q, want recipes/vllm", got)
	}
	if got := vllmRecipeFamily("prebuilt-rocm-v0.34.0"); got != "recipes/vllm-v0.34.0" {
		t.Fatalf("vllmRecipeFamily(prebuilt-rocm-v0.34.0) = %q, want recipes/vllm-v0.34.0", got)
	}
}
