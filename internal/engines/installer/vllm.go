package installer

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/klauspost/compress/zstd"
	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/store"
)

const vllmPython = "python/bin/python3.12"
const vllmEntry = "python/lib/python3.12/site-packages/vllm/entrypoints/cli/main.py"
const vllmMetalEntry = "python/lib/python3.12/site-packages/vllm_metal/__init__.py"

//go:embed vllm-locks.tar.zst
var vllmLocksArchive []byte

var (
	vllmLockDigestsOnce sync.Once
	vllmLockDigests     map[string]string
)

func loadVLLMLockDigests() map[string]string {
	vllmLockDigestsOnce.Do(func() {
		vllmLockDigests = map[string]string{}
		zr, err := zstd.NewReader(bytes.NewReader(vllmLocksArchive), zstd.WithDecoderConcurrency(1))
		if err != nil {
			return
		}
		defer zr.Close()
		tr := tar.NewReader(zr)
		h := sha256.New()
		for {
			hdr, err := tr.Next()
			if err != nil {
				break
			}
			if hdr.Typeflag != tar.TypeReg {
				continue
			}
			h.Reset()
			if _, err := io.Copy(h, tr); err != nil {
				continue
			}
			vllmLockDigests[hdr.Name] = fmt.Sprintf("%x", h.Sum(nil))
		}
	})
	return vllmLockDigests
}

func readVLLMLockFromArchive(name string) ([]byte, bool) {
	zr, err := zstd.NewReader(bytes.NewReader(vllmLocksArchive), zstd.WithDecoderConcurrency(1))
	if err != nil {
		return nil, false
	}
	defer zr.Close()
	tr := tar.NewReader(zr)
	for {
		hdr, err := tr.Next()
		if err != nil {
			return nil, false
		}
		if hdr.Typeflag == tar.TypeReg && hdr.Name == name {
			data, err := io.ReadAll(tr)
			return data, err == nil
		}
	}
}

func vllmRecipeFamily(variant string) string {
	family := "recipes/vllm"
	for i := len(variant) - 2; i >= 0; i-- {
		if variant[i] == '-' && variant[i+1] == 'v' && i+2 < len(variant) && variant[i+2] >= '0' && variant[i+2] <= '9' {
			return family + variant[i:]
		}
	}
	return family
}

func vllmLockDigest(variant, recipeSHA string) (name, digest string, ok bool) {
	if !strings.HasPrefix(variant, "prebuilt-") {
		return "", "", false
	}
	family := vllmRecipeFamily(variant)
	src, err := llmmanager.EmbeddedRecipes.ReadFile(family + "/source.toml")
	if err != nil {
		return "", "", false
	}
	doc, err := llmmanager.EmbeddedRecipes.ReadFile(family + "/" + variant + ".toml")
	if err != nil || PrebuiltRecipeSHA256(src, doc) != recipeSHA {
		return "", "", false
	}
	name = "vllm-" + strings.TrimPrefix(variant, "prebuilt-") + "-requirements.txt"
	digest, ok = loadVLLMLockDigests()[name]
	if !ok || !bytes.Contains(doc, []byte(digest)) {
		return "", "", false
	}
	return name, digest, true
}

func hasVLLMLock(variant, recipeSHA string) bool {
	_, _, ok := vllmLockDigest(variant, recipeSHA)
	return ok
}

// Only byte-identical shipped recipes may bootstrap a direct installation.
func vllmLock(variant, recipeSHA string) []byte {
	name, digest, ok := vllmLockDigest(variant, recipeSHA)
	if !ok {
		return nil
	}
	lock, ok := readVLLMLockFromArchive(name)
	if !ok || fmt.Sprintf("%x", sha256.Sum256(lock)) != digest {
		return nil
	}
	return lock
}

// ROCm wheels span two CPython ABIs. Use the interpreter shipped by the
// verified companion archive for this release, including during inventory checks.
func vllmPath(root, path, backend string) string {
	if backend == "rocm" {
		if _, err := os.Lstat(filepath.Join(root, "python/bin/python3.14")); err == nil {
			return strings.Replace(path, "python3.12", "python3.14", 1)
		}
	}
	return path
}

func vllmInterpreter(root, backend string) string { return vllmPath(root, vllmPython, backend) }

func checkVLLMRecipe(ctx context.Context, recipe *parsedPrebuiltRecipe, skipPatch bool) error {
	a := recipe.artifact
	if !hasVLLMLock(a.Variant, recipe.recipeSHA256) || len(recipe.companions) != a.ManagedCompanionCount()-1 {
		return errNoPythonAdapter
	}
	return checkVLLMHost(ctx, a, skipPatch)
}

func checkVLLMHost(ctx context.Context, a store.RegistryArtifact, skipPatch bool) error {
	hostArch := map[string]string{"amd64": "x86_64", "arm64": "aarch64"}[runtime.GOARCH]
	if runtime.GOOS != a.OS || hostArch == "" || hostArch != a.Arch {
		return fmt.Errorf("vllm %s requires %s %s", a.Backend, a.OS, a.Arch)
	}
	if a.OS == "darwin" {
		out, err := exec.CommandContext(ctx, "/usr/bin/sw_vers", "-productVersion").Output()
		major, _, _ := strings.Cut(strings.TrimSpace(string(out)), ".")
		if n, e := strconv.Atoi(major); err == nil && e == nil && n >= 15 {
			return nil
		}
		return fmt.Errorf("vllm requires Apple Silicon and macOS 15 or later")
	}
	if stub, err := isNixOSStubLD(); err != nil {
		return err
	} else if stub && !skipPatch {
		if _, err := exec.LookPath("patchelf"); err != nil {
			return fmt.Errorf("vllm on NixOS requires patchelf: %w", err)
		}
	}
	return nil
}

// Install into a relocatable private CPython prefix. Launch with -m rather
// than a console script whose shebang would point at the staging directory.
func prepareVLLM(ctx context.Context, root, uv string, archives []string, backend string, lock []byte, skip bool, now time.Time) (string, bool, error) {
	run := func(exe string, args ...string) error {
		cmd := exec.CommandContext(ctx, exe, args...)
		cmd.Dir = root
		cmd.Env = []string{"PATH=/usr/bin:/bin:/run/current-system/sw/bin", "HF_HUB_OFFLINE=1", "VLLM_NO_USAGE_STATS=1", "DO_NOT_TRACK=1"}
		for _, k := range []string{"HOME", "TMPDIR", "XDG_CACHE_HOME", "SSL_CERT_FILE", "HTTPS_PROXY", "NO_PROXY"} {
			if v := os.Getenv(k); v != "" {
				cmd.Env = append(cmd.Env, k+"="+v)
			}
		}
		if _, err := cmd.Output(); err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if e, ok := err.(*exec.ExitError); ok && exe != uv && len(e.Stderr) > 0 {
				return fmt.Errorf("%w: %.1024s", err, e.Stderr)
			}
			return err
		}
		return nil
	}
	temp, err := os.MkdirTemp(root, ".cpython-")
	if err != nil {
		return "", false, err
	}
	defer func() { _ = os.RemoveAll(temp) }()
	limits := ExtractLimits{AllowInRootSymlinks: true, MaxEntries: 10000, MaxTotalBytes: 512 << 20}
	if err := Extract(ctx, FormatTarGz, archives[0], temp, "", limits); err != nil {
		return "", false, fmt.Errorf("vllm: extract CPython: %w", err)
	}
	prefix := filepath.Join(root, "python")
	if err := os.Rename(filepath.Join(temp, "python"), prefix); err != nil {
		return "", false, err
	}
	py := filepath.Join(root, vllmInterpreter(root, backend))
	if err := os.Chmod(py, 0755); err != nil {
		return "", false, err
	}
	rec, patched, err := applyNixOSCompat(ctx, prefix, py, store.LinkageManagedPython, backend, skip, now)
	if err != nil {
		return "", false, err
	}
	if patched {
		if err := writeNixOSCompatRecord(root, rec); err != nil {
			return "", false, err
		}
	}
	if err := os.WriteFile(filepath.Join(root, "requirements.txt"), lock, 0644); err != nil {
		return "", false, err
	}
	args := []string{"--no-config", "pip", "install",
		"--python", py, "--target", vllmPath(root, "python/lib/python3.12/site-packages", backend),
		"--no-build", "--require-hashes", "--link-mode", "copy", "-r", "requirements.txt"}
	// The Metal lock replaces upstream MLX Git dependencies with pinned wheels.
	if backend == "metal" || backend == "rocm" {
		args = append(args, "--no-deps")
	}
	// The PyTorch indexes also contain stale copies of common dependencies.
	// Only exact versions matching the lock hashes can be installed.
	if backend == "cpu" || backend == "sycl" {
		args = append(args, "--index-strategy", "unsafe-best-match")
	}
	if err := run(uv, args...); err != nil {
		return "", false, fmt.Errorf("vllm: install locked wheels: %w", err)
	}
	if backend == "rocm" {
		// AMD publishes the rocm_sdk Python module only inside an sdist.
		// Extract the module alone. Never execute setup.py or resolve build dependencies.
		sdk := filepath.Join(temp, "sdk")
		if err := os.Mkdir(sdk, 0755); err != nil {
			return "", false, err
		}
		if err := Extract(ctx, FormatTarGz, archives[1], sdk, "", ExtractLimits{MaxTotalBytes: 16 << 20}); err != nil {
			return "", false, err
		}
		matches, err := filepath.Glob(filepath.Join(sdk, "rocm-*/src/rocm_sdk"))
		if err != nil || len(matches) != 1 {
			return "", false, fmt.Errorf("vllm: invalid ROCm SDK module archive")
		}
		if err := os.Rename(matches[0], filepath.Join(root, vllmPath(root, "python/lib/python3.12/site-packages/rocm_sdk", backend))); err != nil {
			return "", false, err
		}
	}
	if patched && backend == "cuda" {
		// Triton invokes its bundled CUDA tools as separate executables.
		// They need the same host loader as the private interpreter.
		for _, tool := range []string{"ptxas", "ptxas-blackwell", "cuobjdump", "nvdisasm"} {
			binary := filepath.Join(prefix, "lib/python3.12/site-packages/triton/backends/nvidia/bin", tool)
			if _, err := os.Stat(binary); os.IsNotExist(err) {
				continue
			}
			if err := run("patchelf", "--force-rpath", "--set-interpreter", rec.Interpreter, "--set-rpath", rec.RunPath, binary); err != nil {
				return "", false, fmt.Errorf("vllm: patch %s: %w", tool, err)
			}
		}
	}
	if backend == "metal" {
		if err := run(py, "-IB", "-c", "import vllm_metal, mlx_lm"); err != nil {
			return "", false, fmt.Errorf("vllm: verify Metal plugin: %w", err)
		}
	}
	if err := run(py, "-IB", "-m", "vllm.entrypoints.cli.main", "serve", "--help"); err != nil {
		return "", false, fmt.Errorf("vllm: verify server: %w", err)
	}
	digest, err := hashFileSHA256(py)
	return digest, patched, err
}

// VLLMRuntimeFiles returns the checked paths in digest order. Recompute
// them before reusing a display result: ROCm installs can switch Python
// versions, and a link inside the package can change its target.
func VLLMRuntimeFiles(root, backend string) ([]string, error) {
	files := []string{vllmInterpreter(root, backend), vllmPath(root, vllmEntry, backend), "requirements.txt"}
	if backend == "rocm" {
		files = append(files, vllmPath(root, "python/lib/python3.12/site-packages/rocm_sdk/__init__.py", backend))
	}
	if backend == "metal" {
		files = append(files, vllmMetalEntry)
	}
	for i, rel := range files {
		path, err := withinRoot(root, filepath.Join(root, rel))
		if err != nil {
			return nil, err
		}
		files[i] = path
	}
	return files, nil
}

func vllmRuntimeDigest(root, backend string) (string, error) {
	files, err := VLLMRuntimeFiles(root, backend)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	for _, path := range files {
		digest, err := hashFileSHA256(path)
		if err != nil {
			return "", err
		}
		h.Write([]byte(digest))
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

func verifiedVLLMLock(a store.RegistryArtifact, path string) ([]byte, error) {
	if err := a.ValidateManagedPython(); err != nil {
		return nil, err
	}
	lock, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	header := fmt.Sprintf("# llmmgr vllm %s %s r%d", a.UpstreamVersion, a.Variant, a.RecipeRevision)
	for _, comp := range a.Companions {
		header += " " + comp.SHA256
	}
	header += "\n"
	if int64(len(lock)) != a.Size || fmt.Sprintf("%x", sha256.Sum256(lock)) != a.SHA256 || !bytes.HasPrefix(lock, []byte(header)) {
		return nil, fmt.Errorf("vllm: invalid version or archive binding in signed lock")
	}
	return lock, nil
}
