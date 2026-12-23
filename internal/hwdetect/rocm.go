package hwdetect

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
)

// rocmRuntimeDirs are the standard HIP runtime library locations stat-
// checked for RuntimePresent. /dev/kfd (the kfd kernel driver interface) is
// stat-checked separately for KernelInterfacePresent; rocminfo device
// enumeration is the primary capability signal.
var rocmRuntimeDirs = []string{
	"/usr/lib/x86_64-linux-gnu",
	"/usr/lib/aarch64-linux-gnu",
	"/usr/lib64",
	"/usr/lib",
	"/opt/rocm/lib",
	"/opt/rocm/latest/lib",
}

// ProbeROCm probes AMD ROCm / HIP capability in three steps:
//
//  1. Kernel interface: stat /dev/kfd for KernelInterfacePresent (the ROCm
//     user stack is inert without the kfd kernel driver).
//  2. Runtime presence: stat the standard libamdhip64.so.6 and .7 paths for
//     RuntimePresent.
//  3. Device enumeration: run "rocminfo" under the strict deadline and keep
//     the GPU agents (Device Type: GPU). rocminfo exits 0 and prints only a
//     "ROCk module is NOT loaded" warning when the kernel driver is absent;
//     that is parsed as zero GPU agents, not an error.
//
// A missing rocminfo (exec.ErrNotFound), a deadline exceeded or a failing
// exit yields ConfidenceUnknown with a note — a missing tool does not prove
// absent hardware (ARCHITECTURE.md §8). A clean run that enumerates no GPU
// agents is verified absence of ROCm capability: even if AMD hardware were
// present, the ROCm backend cannot use it without the kfd interface and a
// loaded driver, and the note records which of the two was missing.
func ProbeROCm(ctx context.Context, runner CommandRunner, stat StatFunc) ROCmInfo {
	info := ROCmInfo{Confidence: ConfidenceUnknown}
	if stat == nil {
		stat = os.Stat
	}
	if _, err := stat("/dev/kfd"); err == nil {
		info.KernelInterfacePresent = true
	}
	info.RuntimePresent = slices.ContainsFunc(rocmRuntimeDirs, func(dir string) bool {
		for _, lib := range []string{"libamdhip64.so.6", "libamdhip64.so.7"} {
			if _, err := stat(filepath.Join(dir, lib)); err == nil {
				return true
			}
		}
		return false
	})
	if err := ctx.Err(); err != nil {
		info.Notes = append(info.Notes, fmt.Sprintf("ROCm probe skipped: %v", err))
		return info
	}
	if runner == nil {
		info.Notes = append(info.Notes, "ROCm probe skipped: no command runner configured")
		return info
	}

	stdout, stderr, err := runner.Run(ctx, "rocminfo")
	if err != nil {
		switch {
		case errors.Is(err, exec.ErrNotFound):
			info.Notes = append(info.Notes, "rocminfo not found: ROCm device capability unknown (a missing tool does not prove absent hardware)")
		case errors.Is(err, context.DeadlineExceeded), errors.Is(err, context.Canceled), ctx.Err() != nil:
			info.Notes = append(info.Notes, fmt.Sprintf("rocminfo probe deadline exceeded: %v", err))
		default:
			info.Notes = append(info.Notes, fmt.Sprintf("rocminfo failed: %v: %s", err, truncateNote(string(stderr))))
		}
		return info
	}

	gpus := parseROCmInfo(string(stdout))
	info.GPUs = gpus
	if len(gpus) == 0 {
		// The tool ran cleanly and enumerated no GPU agents. With no /dev/kfd
		// this is expected (rocminfo cannot enumerate without the kernel
		// driver); with /dev/kfd present but no agents, the host simply has
		// no ROCm-capable GPU. Either way the ROCm backend cannot run here:
		// verified absence of capability, with the reason recorded.
		if !info.KernelInterfacePresent {
			info.Notes = append(info.Notes, "rocminfo enumerated no GPU agents and /dev/kfd is absent (kernel driver not loaded)")
		} else {
			info.Notes = append(info.Notes, "rocminfo ran cleanly but enumerated no GPU agents")
		}
		info.Available = false
		info.Confidence = ConfidenceVerified
		return info
	}
	info.Available = true
	info.Confidence = ConfidenceVerified
	return info
}

// parseROCmInfo parses "rocminfo" agent blocks. Each agent starts with an
// "Agent N" header line; indented "key: value" lines fill the block. GPU
// agents (Device Type: GPU) are kept as ROCmGPU{Name, MarketingName}; CPU
// agents and blocks without a name are dropped. The GPU count is bounded.
func parseROCmInfo(output string) []ROCmGPU {
	var (
		gpus []ROCmGPU
		name string
		mkt  string
		dev  string
	)
	flush := func() {
		if dev == "GPU" && name != "" {
			if len(gpus) < maxGPUsReported {
				gpus = append(gpus, ROCmGPU{Name: name, MarketingName: mkt})
			}
		}
		name, mkt, dev = "", "", ""
	}
	for _, line := range strings.Split(output, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "Agent ") {
			flush()
			continue
		}
		// Keep the agent name. Nested ISA entries also have a Name field.
		switch {
		case strings.HasPrefix(trimmed, "Marketing Name:"):
			mkt = strings.TrimSpace(strings.TrimPrefix(trimmed, "Marketing Name:"))
		case name == "" && strings.HasPrefix(trimmed, "Name:"):
			name = strings.TrimSpace(strings.TrimPrefix(trimmed, "Name:"))
		case strings.HasPrefix(trimmed, "Device Type:"):
			dev = strings.TrimSpace(strings.TrimPrefix(trimmed, "Device Type:"))
		}
	}
	flush()
	return gpus
}
