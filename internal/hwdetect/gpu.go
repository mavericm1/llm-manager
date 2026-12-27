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
	"time"
)

// DefaultProbeTimeout bounds external tools such as nvidia-smi and ldd.
const DefaultProbeTimeout = 1500 * time.Millisecond

// DefaultVulkanProbeTimeout allows for driver enumeration that serializes
// across concurrent vulkaninfo processes, even on a healthy GPU.
const DefaultVulkanProbeTimeout = 8 * time.Second

// Bounded-output guards: probe output is external data and must not be
// allowed to grow the snapshot without limit (ARCHITECTURE.md §8: bounded
// snapshot).
const (
	maxCUDAProbeLines = 64
	maxGPUsReported   = 16
	maxVulkanProbeDev = 16
	maxNoteRunes      = 240
)

// mib is the MiB→bytes factor; nvidia-smi reports memory in MiB with
// --format=...,nounits.
const mib = 1024 * 1024

// CommandRunner runs one external command with explicit argv and returns
// its stdout/stderr. Implementations must never route through a shell
// (AGENTGUIDE.md §4: no sh -c) and must honour ctx cancellation. The
// production implementation is ExecRunner; tests inject fakes.
type CommandRunner interface {
	Run(ctx context.Context, name string, args ...string) (stdout, stderr []byte, err error)
}

// ExecRunner is the production CommandRunner: exec.CommandContext with
// explicit argv (never a shell) and an optional strict per-command deadline
// on top of the caller's context.
type ExecRunner struct {
	// Timeout is the strict per-command deadline. Zero or negative means
	// no extra deadline beyond the caller's context.
	Timeout time.Duration
}

// Run implements CommandRunner.
func (r ExecRunner) Run(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
	if r.Timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, r.Timeout)
		defer cancel()
	}
	cmd := exec.CommandContext(ctx, name, args...)
	stdout, err := cmd.Output()
	if err != nil {
		var stderr []byte
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			stderr = exitErr.Stderr
		}
		// CommandContext can report only "signal: killed" when its own
		// deadline expires. Make the actual cause visible to the probes.
		if cause := ctx.Err(); cause != nil {
			err = cause
		}
		return stdout, stderr, err
	}
	return stdout, nil, nil
}

// nvidiaSMIQueryFields is the fixed CSV projection requested from
// nvidia-smi; the argument list is explicit (never a shell string).
const nvidiaSMIQueryFields = "index,name,driver_version,compute_cap,memory.total,memory.free,uuid"

// ProbeCUDA probes NVIDIA GPUs via nvidia-smi:
//
//	nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total,memory.free,uuid --format=csv,noheader,nounits
//
// Memory values are MiB and converted to exact bytes; compute capability
// "8.6" normalizes to SM "86"; "[N/A]" free memory yields FreeVRAMKnown
// false. A missing nvidia-smi (exec.ErrNotFound), a deadline exceeded or a
// failing exit all yield ConfidenceUnknown with a note — never fabricated
// absence or fabricated support (ARCHITECTURE.md §8). Only a clean probe
// with parsable rows yields ConfidenceVerified.
func ProbeCUDA(ctx context.Context, runner CommandRunner) CUDAInfo {
	info := CUDAInfo{Confidence: ConfidenceUnknown}
	if err := ctx.Err(); err != nil {
		info.Notes = append(info.Notes, fmt.Sprintf("CUDA probe skipped: %v", err))
		return info
	}
	if runner == nil {
		info.Notes = append(info.Notes, "CUDA probe skipped: no command runner configured")
		return info
	}

	stdout, stderr, err := runner.Run(ctx, "nvidia-smi",
		"--query-gpu="+nvidiaSMIQueryFields,
		"--format=csv,noheader,nounits")
	if err != nil {
		switch {
		case errors.Is(err, exec.ErrNotFound):
			info.Notes = append(info.Notes, "nvidia-smi not found: CUDA capability unknown (a missing tool does not prove absent hardware)")
		case errors.Is(err, context.DeadlineExceeded), errors.Is(err, context.Canceled), ctx.Err() != nil:
			info.Notes = append(info.Notes, fmt.Sprintf("nvidia-smi probe deadline exceeded: %v", err))
		default:
			info.Notes = append(info.Notes, fmt.Sprintf("nvidia-smi failed: %v: %s", err, truncateNote(string(stderr))))
		}
		return info
	}

	gpus, driverVersion, notes := parseNvidiaSMICSV(string(stdout))
	info.Notes = append(info.Notes, notes...)
	if len(gpus) == 0 {
		info.Notes = append(info.Notes, "nvidia-smi returned no parsable GPU rows; CUDA capability unknown")
		return info
	}
	info.GPUs = gpus
	info.Available = true
	info.Confidence = ConfidenceVerified
	info.DriverVersion = driverVersion
	return info
}

// parseNvidiaSMICSV parses nvidia-smi CSV rows (comma-separated,
// noheader,nounits: memory values are MiB). Bounded line and GPU counts
// guard against adversarial output; malformed rows are skipped with notes.
// driverVersion is the driver_version field of the first parsable row.
func parseNvidiaSMICSV(output string) (gpus []CUDAGPU, driverVersion string, notes []string) {
	lines := 0
	for _, line := range strings.Split(output, "\n") {
		line = strings.TrimSpace(strings.TrimSuffix(line, "\r"))
		if line == "" {
			continue
		}
		lines++
		if lines > maxCUDAProbeLines {
			notes = append(notes, fmt.Sprintf("nvidia-smi output truncated after %d lines", maxCUDAProbeLines))
			break
		}
		if len(gpus) >= maxGPUsReported {
			notes = append(notes, fmt.Sprintf("nvidia-smi output truncated after %d GPUs", maxGPUsReported))
			break
		}
		fields := strings.Split(line, ",")
		if len(fields) != 7 {
			notes = append(notes, fmt.Sprintf("skipping malformed nvidia-smi row: %q", truncateNote(line)))
			continue
		}
		for i := range fields {
			fields[i] = strings.TrimSpace(fields[i])
		}
		index, err := strconv.Atoi(fields[0])
		if err != nil {
			notes = append(notes, fmt.Sprintf("skipping nvidia-smi row with non-numeric index %q", fields[0]))
			continue
		}
		gpu := CUDAGPU{
			Index: index,
			Name:  fields[1],
			UUID:  fields[6],
		}
		if driverVersion == "" {
			driverVersion = fields[2]
		}
		gpu.ComputeCap = cleanNA(fields[3])
		gpu.SM = normalizeSM(gpu.ComputeCap)
		if total, ok := parseMiB(fields[4]); ok {
			gpu.TotalVRAMBytes = total
		} else {
			notes = append(notes, fmt.Sprintf("GPU %d: memory.total %q is not a number; TotalVRAMBytes left 0", index, fields[4]))
		}
		if fields[5] == "[N/A]" || fields[5] == "" {
			// Free VRAM is a changing snapshot; "[N/A]" means unknown,
			// never zero (ARCHITECTURE.md §8).
			gpu.FreeVRAMKnown = false
		} else if free, ok := parseMiB(fields[5]); ok {
			gpu.FreeVRAMBytes = free
			gpu.FreeVRAMKnown = true
		} else {
			notes = append(notes, fmt.Sprintf("GPU %d: memory.free %q is not a number; FreeVRAMKnown left false", index, fields[5]))
		}
		gpus = append(gpus, gpu)
	}
	return gpus, driverVersion, notes
}

// smPattern matches a well-formed compute capability "major.minor".
var smPattern = regexp.MustCompile(`^\d+\.\d+$`)

// normalizeSM converts a compute capability like "8.6" to the SM target
// "86" (2–3 digits: "86", "89", "90", "100", ...). "[N/A]", empty or
// malformed input yields "" — never a guessed SM.
func normalizeSM(computeCap string) string {
	if !smPattern.MatchString(computeCap) {
		return ""
	}
	return strings.ReplaceAll(computeCap, ".", "")
}

// cleanNA maps the nvidia-smi "[N/A]" placeholder to the empty string.
func cleanNA(s string) string {
	if s == "[N/A]" {
		return ""
	}
	return s
}

// parseMiB parses a MiB value and converts it to exact bytes.
func parseMiB(s string) (uint64, bool) {
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil {
		return 0, false
	}
	return v * mib, true
}

// vulkanLoaderPaths are the standard Vulkan loader locations stat-checked for
// LoaderPresent, including the NixOS driver path (ARCHITECTURE.md §5:
// volk-style dynamic discovery of the Vulkan loader). The list is a fast
// path only: Nix-store loader locations cannot be enumerated statically, so
// a successful vulkaninfo run (which DT_NEEDEDs libvulkan.so.1 directly)
// also proves loader presence — see ProbeVulkan.
var vulkanLoaderPaths = []string{
	"/lib64/libvulkan.so.1",
	"/usr/lib64/libvulkan.so.1",
	"/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
	"/run/opengl-driver/lib/libvulkan.so.1", // NixOS
}

// StatFunc has the signature of os.Stat and is injected into ProbeVulkan
// for testability.
type StatFunc func(name string) (os.FileInfo, error)

// ProbeVulkan probes Vulkan capability in two steps:
//
//  1. Loader presence: stat the standard loader paths (including the NixOS
//     /run/opengl-driver path) for LoaderPresent; a successful vulkaninfo
//     run also proves loader presence (the tool DT_NEEDEDs libvulkan.so.1,
//     so the dynamic linker must have loaded it) — covering Nix-store
//     loader locations the static path list cannot enumerate.
//  2. Device enumeration: run "vulkaninfo --summary" under the strict
//     deadline and parse deviceName / deviceType / apiVersion / driverInfo
//     blocks.
//
// A missing vulkaninfo (exec.ErrNotFound), a deadline exceeded or a failing
// exit yields ConfidenceUnknown with a note — the loader may still be
// present, so device capability stays unknown rather than absent
// (ARCHITECTURE.md §8). A clean run that enumerates no devices is verified
// absence (ConfidenceVerified, Available false).
func ProbeVulkan(ctx context.Context, runner CommandRunner, stat StatFunc) VulkanInfo {
	info := VulkanInfo{Confidence: ConfidenceUnknown}
	if stat == nil {
		stat = os.Stat
	}
	for _, p := range vulkanLoaderPaths {
		if _, err := stat(p); err == nil {
			info.LoaderPresent = true
			break
		}
	}
	if err := ctx.Err(); err != nil {
		info.ProbeFailure = VulkanProbeCanceled
		if errors.Is(err, context.DeadlineExceeded) {
			info.ProbeFailure = VulkanProbeTimeout
		}
		info.Notes = append(info.Notes, fmt.Sprintf("Vulkan probe skipped: %v", err))
		return info
	}
	if runner == nil {
		info.Notes = append(info.Notes, "Vulkan probe skipped: no command runner configured")
		return info
	}

	stdout, stderr, err := runner.Run(ctx, "vulkaninfo", "--summary")
	if err != nil {
		switch {
		case errors.Is(err, exec.ErrNotFound):
			info.ToolMissing = true
			info.Notes = append(info.Notes, "vulkaninfo not found: Vulkan device capability unknown (a missing tool does not prove absent hardware)")
		case errors.Is(err, context.DeadlineExceeded), errors.Is(ctx.Err(), context.DeadlineExceeded):
			info.ProbeFailure = VulkanProbeTimeout
			info.Notes = append(info.Notes, "vulkaninfo probe deadline exceeded")
		case errors.Is(err, context.Canceled), errors.Is(ctx.Err(), context.Canceled):
			info.ProbeFailure = VulkanProbeCanceled
			info.Notes = append(info.Notes, "vulkaninfo probe canceled")
		default:
			info.ProbeFailure = VulkanProbeFailed
			info.Notes = append(info.Notes, fmt.Sprintf("vulkaninfo failed: %v: %s", err, truncateNote(string(stderr))))
		}
		return info
	}

	// A successful vulkaninfo run is positive proof the loader is present:
	// vulkaninfo carries a direct DT_NEEDED on libvulkan.so.1, so the dynamic
	// linker must have resolved and loaded it for the process to start at all.
	// The static path list above cannot see Nix-store loader locations (e.g.
	// NixOS hosts where the loader lives in a vulkan-loader store path and
	// /run/opengl-driver/lib carries only the ICD driver libraries), so
	// inferring loader presence from a clean run closes that gap.
	// (2I finding, Intel Arc B390 qualification on mavlap-x7: vulkaninfo
	// enumerated the GPU while LoaderPresent stayed false, wrongly gating
	// out linked Vulkan engines at resolver compatibility.)
	info.LoaderPresent = true

	devices := parseVulkanSummary(string(stdout))
	info.Devices = devices
	if len(devices) == 0 {
		// The tool ran cleanly and enumerated nothing: verified absence.
		info.Notes = append(info.Notes, "vulkaninfo ran cleanly but enumerated no Vulkan devices")
		info.Available = false
		info.Confidence = ConfidenceVerified
		return info
	}
	info.Available = true
	info.Confidence = ConfidenceVerified
	return info
}

// parseVulkanSummary parses "vulkaninfo --summary" device blocks: a
// "GPU<n>:" header line starts a block, and indented "key = value" lines
// fill VulkanDevice fields. Blocks without a name or type are dropped; the
// device count is bounded.
func parseVulkanSummary(output string) []VulkanDevice {
	var (
		devices []VulkanDevice
		cur     *VulkanDevice
	)
	flush := func() {
		if cur != nil && (cur.Name != "" || cur.DeviceType != "") {
			devices = append(devices, *cur)
		}
		cur = nil
	}
	for _, line := range strings.Split(output, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "GPU") && strings.HasSuffix(trimmed, ":") {
			flush()
			if len(devices) >= maxVulkanProbeDev {
				break
			}
			cur = &VulkanDevice{}
			continue
		}
		if cur == nil {
			continue
		}
		key, value, ok := strings.Cut(trimmed, "=")
		if !ok {
			continue
		}
		switch strings.TrimSpace(key) {
		case "deviceName":
			cur.Name = strings.TrimSpace(value)
		case "deviceType":
			cur.DeviceType = strings.TrimSpace(value)
		case "apiVersion":
			cur.APIVersion = strings.TrimSpace(value)
		case "driverInfo":
			cur.DriverInfo = strings.TrimSpace(value)
		}
	}
	flush()
	return devices
}

// truncateNote bounds an error/stderr fragment embedded in a note.
func truncateNote(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "(no stderr)"
	}
	r := []rune(s)
	if len(r) <= maxNoteRunes {
		return s
	}
	return string(r[:maxNoteRunes]) + "…"
}
