package hwdetect

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
)

var darwinVMStatPageSizeRE = regexp.MustCompile(`page size of (\d+) bytes`)

// ProbeDarwinCPU queries macOS sysctl for CPU brand, logical/physical core
// counts and ARM64/NEON feature flags. Missing or failing sysctl calls
// degrade to ConfidenceUnknown rather than fabricating values.
func ProbeDarwinCPU(ctx context.Context, runner CommandRunner) CPUInfo {
	info := CPUInfo{
		Features:   map[string]bool{},
		Confidence: ConfidenceUnknown,
	}
	if runner == nil {
		info.Notes = append(info.Notes, "no command runner configured for darwin CPU probe")
		return info
	}

	if out, _, err := runner.Run(ctx, "sysctl", "-n", "machdep.cpu.brand_string"); err == nil {
		info.ModelName = strings.TrimSpace(string(out))
	} else {
		info.Notes = append(info.Notes, fmt.Sprintf("sysctl machdep.cpu.brand_string: %v", err))
	}

	if out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.logicalcpu"); err == nil {
		if n, perr := strconv.Atoi(strings.TrimSpace(string(out))); perr == nil && n > 0 {
			info.LogicalCores = n
		}
	} else {
		info.Notes = append(info.Notes, fmt.Sprintf("sysctl hw.logicalcpu: %v", err))
	}

	if out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.physicalcpu"); err == nil {
		if n, perr := strconv.Atoi(strings.TrimSpace(string(out))); perr == nil && n > 0 {
			info.PhysicalCores = n
		}
	}
	if info.PhysicalCores == 0 && info.LogicalCores > 0 {
		info.PhysicalCores = info.LogicalCores
		info.Notes = append(info.Notes, "physical core count unavailable; fell back to logical core count")
	}

	if out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.optional.neon"); err == nil {
		if strings.TrimSpace(string(out)) == "1" {
			info.Features["neon"] = true
			info.Features["asimd"] = true
		}
	}
	if out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.optional.arm.FEAT_FP16"); err == nil {
		if strings.TrimSpace(string(out)) == "1" {
			info.Features["fphp"] = true
			info.Features["asimdhp"] = true
		}
	}
	if out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.optional.arm.FEAT_BF16"); err == nil {
		if strings.TrimSpace(string(out)) == "1" {
			info.Features["bf16"] = true
		}
	}
	if out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.optional.arm.FEAT_DotProd"); err == nil {
		if strings.TrimSpace(string(out)) == "1" {
			info.Features["asimddp"] = true
		}
	}
	if out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.optional.arm.FEAT_I8MM"); err == nil {
		if strings.TrimSpace(string(out)) == "1" {
			info.Features["i8mm"] = true
		}
	}

	if info.LogicalCores > 0 {
		info.Confidence = ConfidenceVerified
	}
	return info
}

// ProbeDarwinMemory queries macOS sysctl (hw.memsize) and vm_stat for total,
// free and conservatively available (free + inactive + speculative + purgeable)
// unified system memory.
func ProbeDarwinMemory(ctx context.Context, runner CommandRunner) MemoryInfo {
	info := MemoryInfo{Confidence: ConfidenceUnknown}
	if runner == nil {
		info.Notes = append(info.Notes, "no command runner configured for darwin memory probe")
		return info
	}
	out, _, err := runner.Run(ctx, "sysctl", "-n", "hw.memsize")
	if err != nil {
		info.Notes = append(info.Notes, fmt.Sprintf("sysctl hw.memsize: %v", err))
		return info
	}
	total, err := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64)
	if err != nil || total == 0 {
		info.Notes = append(info.Notes, fmt.Sprintf("parse hw.memsize %q: %v", strings.TrimSpace(string(out)), err))
		return info
	}
	info.TotalBytes = total
	info.Confidence = ConfidenceVerified

	vmOut, _, vmErr := runner.Run(ctx, "vm_stat")
	if vmErr != nil {
		info.Notes = append(info.Notes, fmt.Sprintf("vm_stat: %v (available memory unknown)", vmErr))
		return info
	}
	_, freeBytes, availBytes, ok := ParseDarwinVMStat(bytes.NewReader(vmOut))
	if !ok {
		info.Notes = append(info.Notes, "vm_stat output could not be parsed (available memory unknown)")
		return info
	}
	info.FreeBytes = freeBytes
	if availBytes > total {
		availBytes = total
	}
	info.AvailableBytes = availBytes
	info.Notes = append(info.Notes, "available memory estimated from vm_stat free + inactive + speculative + purgeable pages")
	return info
}

// ParseDarwinVMStat parses macOS `vm_stat` output into page size, free bytes,
// and conservatively reclaimable available bytes.
func ParseDarwinVMStat(r io.Reader) (pageSize, freeBytes, availableBytes uint64, ok bool) {
	scanner := bufio.NewScanner(r)
	var pagesFree, pagesInactive, pagesSpeculative, pagesPurgeable uint64
	var sawFree bool
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if pageSize == 0 {
			if m := darwinVMStatPageSizeRE.FindStringSubmatch(line); len(m) == 2 {
				if ps, err := strconv.ParseUint(m[1], 10, 64); err == nil && ps > 0 {
					pageSize = ps
				}
			}
			continue
		}
		key, val, found := strings.Cut(line, ":")
		if !found {
			continue
		}
		val = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(val), "."))
		n, err := strconv.ParseUint(val, 10, 64)
		if err != nil {
			continue
		}
		switch strings.TrimSpace(key) {
		case "Pages free":
			pagesFree = n
			sawFree = true
		case "Pages inactive":
			pagesInactive = n
		case "Pages speculative":
			pagesSpeculative = n
		case "Pages purgeable":
			pagesPurgeable = n
		}
	}
	if pageSize == 0 || !sawFree {
		return 0, 0, 0, false
	}
	freeBytes = pagesFree * pageSize
	availableBytes = (pagesFree + pagesInactive + pagesSpeculative + pagesPurgeable) * pageSize
	return pageSize, freeBytes, availableBytes, true
}

// ProbeMetal probes macOS Metal GPU availability via
// `system_profiler SPDisplaysDataType -json`. Missing or failing probes
// yield ConfidenceUnknown (never fabricated absence).
func ProbeMetal(ctx context.Context, runner CommandRunner) MetalInfo {
	if runner == nil {
		return MetalInfo{
			Confidence: ConfidenceUnknown,
			Notes:      []string{"no command runner configured for Metal probe"},
		}
	}
	out, _, err := runner.Run(ctx, "system_profiler", "SPDisplaysDataType", "-json")
	if err != nil {
		return MetalInfo{
			Confidence: ConfidenceUnknown,
			Notes:      []string{fmt.Sprintf("system_profiler SPDisplaysDataType: %v", err)},
		}
	}
	return ParseDarwinDisplaysJSON(out)
}

type spDisplaysDoc struct {
	SPDisplaysDataType []spDisplayEntry `json:"SPDisplaysDataType"`
}

type spDisplayEntry struct {
	Name        string `json:"_name"`
	Vendor      string `json:"spdisplays_vendor"`
	Bus         string `json:"sppci_bus"`
	Cores       string `json:"sppci_cores"`
	DeviceType  string `json:"sppci_device_type"`
	MetalFamily string `json:"spdisplays_mtlgpufamilysupport"`
	Metal       string `json:"spdisplays_metal"`
}

// ParseDarwinDisplaysJSON parses `system_profiler SPDisplaysDataType -json`
// output into a MetalInfo capability record.
func ParseDarwinDisplaysJSON(data []byte) MetalInfo {
	var doc spDisplaysDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		return MetalInfo{
			Confidence: ConfidenceUnknown,
			Notes:      []string{fmt.Sprintf("parse SPDisplaysDataType JSON: %v", err)},
		}
	}
	for _, d := range doc.SPDisplaysDataType {
		family := strings.TrimSpace(d.MetalFamily)
		if family == "" {
			family = strings.TrimSpace(d.Metal)
		}
		if family == "" || strings.Contains(strings.ToLower(family), "unsupported") {
			continue
		}
		cores, _ := strconv.Atoi(strings.TrimSpace(d.Cores))
		unified := strings.Contains(strings.ToLower(d.Vendor), "apple") ||
			strings.Contains(strings.ToLower(d.Bus), "builtin")
		info := MetalInfo{
			Available:     true,
			Confidence:    ConfidenceVerified,
			DeviceName:    strings.TrimSpace(d.Name),
			GPUCores:      cores,
			Family:        family,
			UnifiedMemory: unified,
		}
		if unified {
			info.Notes = append(info.Notes, "Apple Silicon unified memory shared between CPU and Metal GPU")
		}
		return info
	}
	return MetalInfo{
		Available:  false,
		Confidence: ConfidenceVerified,
		Notes:      []string{"system_profiler reported no Metal-capable GPU"},
	}
}
