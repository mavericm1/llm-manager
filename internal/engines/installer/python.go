package installer

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

func checkPythonPrerequisites(ctx context.Context, a store.RegistryArtifact) error {
	arch := map[string]string{"amd64": "x86_64", "arm64": "aarch64"}[runtime.GOARCH]
	if runtime.GOOS != a.OS || arch != a.Arch || !store.ValidPythonPlatform(a.Name, a.OS, a.Arch, a.Backend) || a.Name != a.Adapter || len(a.Formats) != 1 || a.Formats[0] != a.Adapter {
		return fmt.Errorf("managed-python requires a matching host and supported pack recipe (target %s/%s %s)", a.OS, a.Arch, a.Backend)
	}
	switch a.Adapter {
	case "basalt":
		if filepath.Base(filepath.Dir(a.ExecutablePath)) != "bin" || len(a.Companions) != 0 {
			return fmt.Errorf("invalid Basalt bundle layout")
		}
		probe, cancel := context.WithTimeout(ctx, 5*time.Second)
		defer cancel()
		out, err := exec.CommandContext(probe, "uv", "--version").Output()
		if err != nil || !strings.HasPrefix(string(out), "uv ") {
			return fmt.Errorf("installer: Basalt requires uv on PATH before installation. Install uv and verify 'uv --version' (https://docs.astral.sh/uv/)")
		}
	case "strata":
		if a.ExecutablePath != "strata" || len(a.Companions) != 1 {
			return fmt.Errorf("installer: Strata requires the native worker and one control bundle")
		}
	default:
		return fmt.Errorf("unsupported managed Python adapter %q", a.Adapter)
	}
	return nil
}

func preparePython(ctx context.Context, a store.RegistryArtifact, exe string, skip bool, now time.Time) error {
	root := filepath.Dir(exe)
	if a.Adapter == "strata" {
		if a.Backend == "metal" {
			root = filepath.Join(root, "control")
		}
		python := filepath.Join(root, "python/bin/python3.12")
		if err := os.Chmod(python, 0755); err != nil {
			return fmt.Errorf("installer: Strata bundled Python: %w", err)
		}
		if _, _, err := applyNixOSCompat(ctx, filepath.Join(root, "python"), python, a.Linkage, a.Backend, skip, now); err != nil {
			return fmt.Errorf("installer: Strata bundled Python: %w", err)
		}
	} else {
		root = filepath.Dir(root)
		// Never inherit UV_PROJECT_ENVIRONMENT: sync may remove packages in the target.
		cmd := exec.CommandContext(ctx, "uv", "sync", "--no-config", "--frozen", "--no-build", "--no-install-project")
		cmd.Dir = root
		cmd.Env = []string{"UV_PROJECT_ENVIRONMENT=" + filepath.Join(root, ".venv")}
		for _, key := range []string{"PATH", "HOME", "TMPDIR", "XDG_CACHE_HOME", "XDG_DATA_HOME", "SSL_CERT_FILE", "HTTPS_PROXY", "NO_PROXY"} {
			if value, ok := os.LookupEnv(key); ok {
				cmd.Env = append(cmd.Env, key+"="+value)
			}
		}
		if err := cmd.Run(); err != nil {
			return fmt.Errorf("installer: Basalt uv sync failed (requires Python 3.12–3.14 and access to the locked wheels): %w", err)
		}
		if _, err := os.Stat(filepath.Join(root, ".venv/bin/python")); err != nil {
			return fmt.Errorf("installer: Basalt virtual environment: %w", err)
		}
	}
	if _, err := os.Stat(filepath.Join(root, "serve/server.py")); err != nil {
		return fmt.Errorf("%s server: %w", a.Name, err)
	}
	return nil
}

// The native worker digest alone cannot verify the process serving HTTP.
// Record both the actual interpreter (including a uv environment's symlink
// target) and the upstream server entry point after any NixOS patch.
func pythonRuntimeDigest(adapter, backend, exe string) (string, error) {
	root := filepath.Dir(exe)
	if backend == "metal" {
		root = filepath.Join(root, "control")
	}
	python := "python/bin/python3.12"
	if adapter == "basalt" {
		root = filepath.Dir(root)
		python = ".venv/bin/python"
	}
	h := sha256.New()
	for _, rel := range []string{python, "serve/server.py"} {
		digest, err := hashFileSHA256(filepath.Join(root, rel))
		if err != nil {
			return "", fmt.Errorf("installer: hash %s: %w", rel, err)
		}
		_, _ = io.WriteString(h, digest)
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}
