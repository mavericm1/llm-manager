package hwdetect

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
)

// syclLoaderPaths are the standard Level Zero loader locations stat-checked
// for LoaderPresent, including the NixOS driver path and the oneAPI install
// root (ARCHITECTURE.md §5: the engine links the loader directly, so its
// presence is a hard runtime requirement). The list is a fast path only: a
// successful sycl-ls run that enumerates Level Zero GPU devices also proves
// the loader + driver stack functional — see ProbeSYCL.
var syclLoaderPaths = []string{
	"/lib64/libze_loader.so.1",
	"/usr/lib64/libze_loader.so.1",
	"/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
	"/usr/lib/aarch64-linux-gnu/libze_loader.so.1",
	"/opt/intel/oneapi/level_zero/latest/lib/libze_loader.so.1",
	"/run/opengl-driver/lib/libze_loader.so.1", // NixOS
}

// syclClassicRE matches the classic sycl-ls device line:
// "[backend:type:index] rest", e.g.
// "[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Iris(R) Xe
// Graphics 1.3 [1.3.28044]".
var syclClassicRE = regexp.MustCompile(`^\[([A-Za-z0-9_]+):([A-Za-z0-9_]+):(\d+)\]\s*(.*)$`)

// syclUnifiedRE matches the unified-runtime sycl-ls device line
// (oneAPI 2025+ runtimes, as documented in llama.cpp docs/backend/SYCL.md):
// "[backend:type][backend:index] rest", e.g.
// "[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over
// Level-Zero, Intel(R) Arc(TM) A770 Graphics 12.55.8 [1.3.29735+27]".
var syclUnifiedRE = regexp.MustCompile(`^\[([A-Za-z0-9_]+):([A-Za-z0-9_]+)\]\[[A-Za-z0-9_]+:(\d+)\]\s*(.*)$`)

// ProbeSYCL probes Intel SYCL (Level Zero) capability in two steps:
//
//  1. Loader presence: stat the standard Level Zero loader paths for
//     LoaderPresent; a clean "sycl-ls" run that enumerates Level Zero GPU
//     devices also proves the loader + driver stack functional (the tool
//     cannot enumerate those devices without them).
//  2. Device enumeration: run "sycl-ls" under the strict deadline and keep
//     the Level Zero GPU lines. sycl-ls also lists non-Level-Zero backends
//     (OpenCL, CUDA, HIP); those lines are ignored: llama.cpp's SYCL backend
//     runs exclusively on [ext_oneapi_level_zero:gpu:N]-class devices
//     (upstream README-sycl.md).
//
// A missing sycl-ls (exec.ErrNotFound), a deadline exceeded or a failing
// exit yields ConfidenceUnknown with a note — the loader may still be
// present, so device capability stays unknown rather than absent
// (ARCHITECTURE.md §8). A clean run that enumerates no Level Zero GPU
// devices is verified absence (ConfidenceVerified, Available false).
func ProbeSYCL(ctx context.Context, runner CommandRunner, stat StatFunc) SYCLInfo {
	info := SYCLInfo{Confidence: ConfidenceUnknown}
	if stat == nil {
		stat = os.Stat
	}
	for _, p := range syclLoaderPaths {
		if _, err := stat(p); err == nil {
			info.LoaderPresent = true
			break
		}
	}
	if err := ctx.Err(); err != nil {
		info.Notes = append(info.Notes, fmt.Sprintf("SYCL probe skipped: %v", err))
		return info
	}
	if runner == nil {
		info.Notes = append(info.Notes, "SYCL probe skipped: no command runner configured")
		return info
	}

	stdout, stderr, err := runner.Run(ctx, "sycl-ls")
	if err != nil {
		switch {
		case errors.Is(err, exec.ErrNotFound):
			info.Notes = append(info.Notes, "sycl-ls not found: SYCL device capability unknown (a missing tool does not prove absent hardware)")
		case errors.Is(err, context.DeadlineExceeded), errors.Is(err, context.Canceled), ctx.Err() != nil:
			info.Notes = append(info.Notes, fmt.Sprintf("sycl-ls probe deadline exceeded: %v", err))
		default:
			info.Notes = append(info.Notes, fmt.Sprintf("sycl-ls failed: %v: %s", err, truncateNote(string(stderr))))
		}
		return info
	}

	devices := parseSYCLLs(string(stdout))
	info.Devices = devices
	if len(devices) == 0 {
		// The tool ran cleanly and enumerated no Level Zero GPU devices:
		// verified absence.
		info.Notes = append(info.Notes, "sycl-ls ran cleanly but enumerated no Level Zero GPU devices")
		info.Available = false
		info.Confidence = ConfidenceVerified
		return info
	}
	// A clean run that enumerated Level Zero GPU devices is positive proof
	// the Level Zero loader + driver stack is functional (mirrors the
	// vulkaninfo reasoning in ProbeVulkan).
	info.LoaderPresent = true
	info.Available = true
	info.Confidence = ConfidenceVerified
	return info
}

// parseSYCLLs parses "sycl-ls" output and keeps the Level Zero GPU lines in
// both layouts the tool is known to emit (verified 2026-12-19 against the
// Intel oneAPI docs and llama.cpp docs/backend/SYCL.md):
//
//   - classic:  "[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero,
//     Intel(R) Iris(R) Xe Graphics 1.3 [1.3.28044]"
//   - unified:  "[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified
//     Runtime over Level-Zero, Intel(R) Arc(TM) A770 Graphics 12.55.8
//     [1.3.29735+27]"  (oneAPI 2025+ runtimes)
//
// Backend tokens "ext_oneapi_level_zero" and "level_zero" with type "gpu"
// are kept; every other line (OpenCL, CUDA, HIP, host, CPU devices, header
// lines, unparsable lines) is ignored. The device count is bounded.
func parseSYCLLs(output string) []SYCLDevice {
	var devices []SYCLDevice
	for _, line := range strings.Split(output, "\n") {
		line = strings.TrimSpace(strings.TrimSuffix(line, "\r"))
		if line == "" {
			continue
		}
		if len(devices) >= maxGPUsReported {
			break
		}
		dev, ok := parseSYCLLine(line)
		if ok {
			devices = append(devices, dev)
		}
	}
	return devices
}

// parseSYCLLine parses one sycl-ls device line (either layout) and reports
// whether it is a Level Zero GPU device.
func parseSYCLLine(line string) (SYCLDevice, bool) {
	var (
		dev      SYCLDevice
		indexStr string
		rest     string
		ok       bool
	)
	if m := syclClassicRE.FindStringSubmatch(line); m != nil {
		dev.Backend, dev.Type = m[1], m[2]
		indexStr, rest = m[3], m[4]
		ok = true
	} else if m := syclUnifiedRE.FindStringSubmatch(line); m != nil {
		dev.Backend, dev.Type = m[1], m[2]
		indexStr, rest = m[3], m[4]
		ok = true
	}
	if !ok {
		return dev, false
	}
	if dev.Type != "gpu" {
		return dev, false
	}
	if dev.Backend != "ext_oneapi_level_zero" && dev.Backend != "level_zero" {
		return dev, false
	}
	idx, err := strconv.Atoi(indexStr)
	if err != nil {
		return dev, false
	}
	dev.Index = idx
	dev.Name, dev.DriverVersion = parseSYCLDeviceRest(rest)
	return dev, true
}

// parseSYCLDeviceRest splits the part after the "[backend:type:index]"
// prefix: "Platform, DeviceName ver [drv]". It extracts the driver version
// from the trailing bracket group and strips the trailing device version
// token from the name when it is purely numeric/dotted. Both steps are
// best-effort: an unparsable remainder is kept verbatim as the name
// (versions are never guessed).
func parseSYCLDeviceRest(rest string) (name, driverVersion string) {
	rest = strings.TrimSpace(rest)
	// Trailing "[drv]" group → driver version.
	if strings.HasSuffix(rest, "]") {
		if bracket := strings.LastIndex(rest, "["); bracket != -1 {
			driverVersion = strings.TrimSuffix(rest[bracket+1:], "]")
			rest = strings.TrimSpace(rest[:bracket])
		}
	}
	// "Platform, DeviceName ver" → keep the device part after the first
	// ", " separator.
	if _, after, ok := strings.Cut(rest, ", "); ok {
		rest = strings.TrimSpace(after)
	}
	// Strip a trailing purely-numeric device version token ("... 1.3.30931").
	if fields := strings.Fields(rest); len(fields) >= 2 {
		last := fields[len(fields)-1]
		if isNumericVersionToken(last) {
			rest = strings.Join(fields[:len(fields)-1], " ")
		}
	}
	return rest, driverVersion
}

// isNumericVersionToken reports whether s is a dotted numeric version token
// like "1.3.30931.37" (never a word like "Graphics").
func isNumericVersionToken(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && r != '.' {
			return false
		}
	}
	return strings.Contains(s, ".")
}
