package hwdetect

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/mavericm1/llm-manager/internal/store"
)

// These are host dependencies of the pinned Linux packages, including
// dependencies of dynamically loaded backend modules. Never rely on an
// inherited LD_LIBRARY_PATH: the engine process deliberately drops it.
var (
	openssl3    = []string{"libssl.so.3", "libcrypto.so.3"}
	intelCommon = []string{"libdnnl.so.3", "libtbb.so.12", "libiomp5.so", "libimf.so", "libsvml.so", "libirng.so", "libintlc.so.5"}
	intel2025   = []string{"libsycl.so.8", "libmkl_sycl_blas.so.5", "libmkl_intel_ilp64.so.2", "libmkl_tbb_thread.so.2", "libmkl_core.so.2", "libOpenCL.so.1"}
	intel2026   = []string{"libsycl.so.9", "libmkl_sycl_blas.so.6", "libmkl_intel_ilp64.so.3", "libmkl_intel_thread.so.3", "libmkl_core.so.3"}
	amd6        = []string{"libamdhip64.so.6", "libhipblas.so.2"}
	amd7        = []string{"libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"}
)

func prismCUDA(major string) []string {
	return []string{"libcudart.so." + major, "libcublas.so." + major, "libcublasLt.so." + major}
}

// CheckGPURuntime applies the same library and code-object checks to the
// embedded catalog, registry candidates and saved offline installations.
func (s Snapshot) CheckGPURuntime(name, backend string, cuda *store.CudaInfo, sycl *store.SYCLInfo, rocm *store.ROCmInfo) error {
	var required []string
	switch backend {
	case "cuda":
		if name != "prism-llama.cpp" {
			return nil
		}
		if cuda == nil {
			return fmt.Errorf("missing Prism CUDA requirements")
		}
		major, _, _ := strings.Cut(cuda.ToolkitVersion, ".")
		required = slices.Concat(openssl3, prismCUDA(major))
	case "sycl":
		if sycl == nil {
			return fmt.Errorf("missing SYCL requirements")
		}
		if name == "vllm" {
			return nil
		}
		switch sycl.RuntimeVersion {
		case "2025.3.3":
			required = slices.Concat(intelCommon, intel2025)
		case "2026.2":
			required = slices.Concat(intelCommon, intel2026, openssl3)
		default:
			return fmt.Errorf("unverified oneAPI runtime %s", sycl.RuntimeVersion)
		}
	case "rocm":
		if rocm == nil {
			return fmt.Errorf("missing ROCm requirements")
		}
		if len(rocm.GFXTargets) > 0 && !slices.ContainsFunc(s.ROCM.GPUs, func(g ROCmGPU) bool { return slices.Contains(rocm.GFXTargets, g.Name) }) {
			return fmt.Errorf("no AMD GPU matches the compiled ROCm targets %v", rocm.GFXTargets)
		}
		if name == "vllm" {
			return nil
		}
		switch rocm.RuntimeVersion {
		case "6.4.4":
			required = amd6
		case "7.2":
			required = amd7
		case "10.1.0":
			required = slices.Concat(amd7, []string{"libhipblaslt.so.1"})
		default:
			return fmt.Errorf("unverified ROCm runtime %s", rocm.RuntimeVersion)
		}
		if name == "prism-llama.cpp" {
			required = slices.Concat(required, openssl3)
		}
	default:
		return nil
	}
	var missing []string
	for _, lib := range required {
		if !slices.Contains(s.GPULibraries, lib) {
			missing = append(missing, lib)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("%s host libraries not found by the system loader: %s", backend, strings.Join(missing, ", "))
	}
	return nil
}

func probeGPULibraries(ctx context.Context, runner CommandRunner, stat StatFunc, s Snapshot) []string {
	var names []string
	if s.CUDA.Available {
		names = slices.Concat(names, openssl3, prismCUDA("12"), prismCUDA("13"))
	}
	if s.SYCL.Available {
		names = slices.Concat(names, openssl3, intelCommon, intel2025, intel2026)
	}
	if s.ROCM.Available {
		names = slices.Concat(names, openssl3, amd6, amd7, []string{"libhipblaslt.so.1"})
	}
	if len(names) == 0 {
		return nil
	}
	slices.Sort(names)
	names = slices.Compact(names)
	found := map[string]bool{}
	// Include non-default paths only when registered with the system loader.
	if out, _, err := runner.Run(ctx, "ldconfig", "-p"); err == nil {
		for line := range strings.SplitSeq(string(out), "\n") {
			fields := strings.Fields(line)
			if len(fields) < 4 || !strings.Contains(line, "x86-64") || !slices.Contains(names, fields[0]) {
				continue
			}
			path := fields[len(fields)-1]
			if filepath.IsAbs(path) {
				if _, err := stat(path); err == nil {
					found[fields[0]] = true
				}
			}
		}
	}
	dirs := []string{"/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/lib64", "/usr/lib", "/lib"}
	// The NixOS installer discovers and patches matching store libraries into
	// the package's RPATH. Limit probing to relevant packages on those hosts.
	if _, err := stat("/etc/NIXOS"); err == nil {
		dirs = append(dirs, "/run/opengl-driver/lib")
		entries, _ := os.ReadDir("/nix/store")
		for _, entry := range entries {
			if !entry.IsDir() {
				continue
			}
			for _, pkg := range []string{"-openssl-", "-cuda", "-libcublas", "-rocm", "-hip", "-rocblas", "-intel-", "-oneapi", "-tbb", "-mkl", "-ocl-icd"} {
				if strings.Contains(entry.Name(), pkg) {
					dirs = append(dirs, filepath.Join("/nix/store", entry.Name(), "lib"), filepath.Join("/nix/store", entry.Name(), "lib64"))
					break
				}
			}
		}
	}
	var result []string
	for _, name := range names {
		for _, dir := range dirs {
			if found[name] || ctx.Err() != nil {
				break
			}
			if _, err := stat(filepath.Join(dir, name)); err == nil {
				found[name] = true
			}
		}
		if found[name] {
			result = append(result, name)
		}
	}
	return result
}
