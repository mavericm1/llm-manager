package hwdetect

import (
	"context"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// AcceleratorInfo records the device targets reported by ROCm or Level Zero.
// A failed or missing tool cannot establish that a usable device exists.
type AcceleratorInfo struct {
	Confidence Confidence `json:"confidence"`
	Targets    []string   `json:"targets,omitempty"`
}

var amdTarget = regexp.MustCompile(`^gfx[0-9a-f]+$`)

var intelArc = regexp.MustCompile(`\bintel\b.*\barc\b`)

func probeAccelerators(ctx context.Context, runner CommandRunner, tool string) AcceleratorInfo {
	info := AcceleratorInfo{Confidence: ConfidenceUnknown}
	out, _, err := runner.Run(ctx, tool)
	if err != nil {
		return info
	}
	for line := range strings.SplitSeq(string(out), "\n") {
		line = strings.ToLower(strings.TrimSpace(line))
		var target string
		switch tool {
		case "rocminfo":
			// Use the agent Name field, never the list of compatible ISAs.
			fields := strings.Fields(line)
			if len(fields) == 2 && fields[0] == "name:" && amdTarget.MatchString(fields[1]) {
				target = fields[1]
			}
		case "sycl-ls":
			if strings.HasPrefix(line, "[level_zero:gpu") && intelArc.MatchString(line) {
				target = "intel-arc"
			}
		}
		if target != "" && !slices.Contains(info.Targets, target) {
			info.Confidence = ConfidenceVerified
			info.Targets = append(info.Targets, target)
			if len(info.Targets) >= maxGPUsReported {
				break
			}
		}
	}
	return info
}

// CheckAccelerator is shared by recipe discovery and offline resolution.
func (s Snapshot) CheckAccelerator(backend string, targets []string) (bool, string) {
	var info AcceleratorInfo
	var tool string
	switch backend {
	case "hip":
		info, tool = s.HIP, "rocminfo"
	case "sycl":
		info, tool = s.SYCL, "sycl-ls"
	default:
		return false, "unsupported accelerator backend"
	}
	if info.Confidence != ConfidenceVerified {
		return false, fmt.Sprintf("%s GPU unverified. Check %s for a supported device", backend, tool)
	}
	for _, target := range targets {
		if slices.Contains(info.Targets, target) {
			return true, ""
		}
	}
	return false, fmt.Sprintf("%s requires %v, detected %v", backend, targets, info.Targets)
}
