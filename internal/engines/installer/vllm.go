package installer

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

// Only this exact recipe can execute a bootstrap program during staging.
// Its identity covers uv, CPython and the SHA-256 of the wheel lock.
const vllmRecipeSHA = "b2d15a57516734c833c1d072e4913bd2a77a1bdf34c4a99aade912eb40cb95ac"
const vllmPython = "python/bin/python3.12"
const vllmEntry = "python/lib/python3.12/site-packages/vllm/entrypoints/cli/main.py"

//go:embed vllm-requirements.txt
var vllmRequirements []byte

func checkVLLMRecipe(recipe *parsedPrebuiltRecipe, skipPatch bool) error {
	if recipe.recipeSHA256 != vllmRecipeSHA {
		return errNoPythonAdapter
	}
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" {
		return fmt.Errorf("vllm requires Linux x86_64")
	}
	if !strings.Contains(string(recipe.variantBytes), fmt.Sprintf("%x", sha256.Sum256(vllmRequirements))) {
		return fmt.Errorf("vllm dependency lock does not match recipe")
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
func prepareVLLM(ctx context.Context, root, uv string, skip bool, now time.Time) (string, bool, error) {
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
	if err := run(uv, "--no-config", "python", "install", "--install-dir", "runtime", "--no-bin", "3.12.16"); err != nil {
		return "", false, fmt.Errorf("vllm: provision Python: %w", err)
	}
	prefix := filepath.Join(root, "python")
	if err := os.Rename(filepath.Join(root, "runtime/cpython-3.12.16-linux-x86_64-gnu"), prefix); err != nil {
		return "", false, err
	}
	if err := os.RemoveAll(filepath.Join(root, "runtime")); err != nil {
		return "", false, err
	}
	py := filepath.Join(root, vllmPython)
	rec, patched, err := applyNixOSCompat(ctx, prefix, py, store.LinkageManagedPython, "cuda", skip, now)
	if err != nil {
		return "", false, err
	}
	if patched {
		if err := writeNixOSCompatRecord(root, rec); err != nil {
			return "", false, err
		}
	}
	if err := os.WriteFile(filepath.Join(root, "requirements.txt"), vllmRequirements, 0644); err != nil {
		return "", false, err
	}
	if err := run(uv, "--no-config", "pip", "install",
		"--python", py, "--target", "python/lib/python3.12/site-packages",
		"--no-build", "--require-hashes", "--link-mode", "copy", "-r", "requirements.txt"); err != nil {
		return "", false, fmt.Errorf("vllm: install locked wheels: %w", err)
	}
	if patched {
		// Triton invokes its bundled CUDA tools as separate executables.
		// They need the same host loader as the private interpreter.
		for _, tool := range []string{"ptxas", "ptxas-blackwell", "cuobjdump", "nvdisasm"} {
			binary := filepath.Join(prefix, "lib/python3.12/site-packages/triton/backends/nvidia/bin", tool)
			if err := run("patchelf", "--set-interpreter", rec.Interpreter, "--set-rpath", rec.RunPath, binary); err != nil {
				return "", false, fmt.Errorf("vllm: patch %s: %w", tool, err)
			}
		}
	}
	if err := run(py, "-IB", "-m", "vllm.entrypoints.cli.main", "serve", "--help"); err != nil {
		return "", false, fmt.Errorf("vllm: verify server: %w", err)
	}
	digest, err := hashFileSHA256(py)
	return digest, patched, err
}

func vllmRuntimeDigest(root string) (string, error) {
	h := sha256.New()
	for _, rel := range []string{vllmPython, vllmEntry, "requirements.txt"} {
		path, err := withinRoot(root, filepath.Join(root, rel))
		if err != nil {
			return "", err
		}
		digest, err := hashFileSHA256(path)
		if err != nil {
			return "", err
		}
		h.Write([]byte(digest))
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}
