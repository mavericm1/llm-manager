package hwdetect

import (
	"bufio"
	"io"
	"strings"
)

// ParseCPUInfo parses /proc/cpuinfo content into a CPUInfo.
//
// It understands the x86 "flags" and ARM "Features" feature lines (feature
// names are normalized to exact lowercase), counts logical processors via
// "processor" entries, and derives the physical core count from unique
// (physical id, core id) pairs. Platforms that report neither field (most
// ARM boards, some VMs) fall back to physical == logical with an explicit
// note. Empty or unparsable input yields ConfidenceUnknown — never a
// fabricated zero-core claim.
func ParseCPUInfo(r io.Reader) CPUInfo {
	info := CPUInfo{Features: map[string]bool{}, Confidence: ConfidenceUnknown}
	var (
		logical   int
		pairs     = map[[2]string]struct{}{}
		modelName string
		physID    string
		coreID    string
	)
	// flushBlock records the (physical id, core id) pair of the processor
	// block that just ended.
	flushBlock := func() {
		if physID != "" && coreID != "" {
			pairs[[2]string{physID, coreID}] = struct{}{}
		}
		physID, coreID = "", ""
	}
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		key, value, ok := splitProcKV(sc.Text())
		if !ok {
			continue // malformed line: skip, do not guess
		}
		switch key {
		case "processor":
			flushBlock()
			logical++
		case "model name":
			if modelName == "" {
				modelName = value
			}
		case "flags", "features":
			for _, f := range strings.Fields(value) {
				info.Features[strings.ToLower(f)] = true
			}
		case "physical id":
			physID = value
		case "core id":
			coreID = value
		}
	}
	flushBlock()

	info.ModelName = modelName
	info.LogicalCores = logical
	switch {
	case len(pairs) > 0:
		info.PhysicalCores = len(pairs)
	case logical > 0:
		info.PhysicalCores = logical
		info.Notes = append(info.Notes, "no (physical id, core id) pairs reported; physical core count assumed equal to logical core count")
	}
	if logical > 0 {
		info.Confidence = ConfidenceVerified
		if modelName == "" {
			info.Notes = append(info.Notes, "model name not reported by this platform")
		}
	} else {
		info.Notes = append(info.Notes, "no processor entries found in cpuinfo")
	}
	return info
}

// splitProcKV splits one "key : value" /proc line. The key is trimmed and
// lowercased so "flags" (x86) and "Features" (ARM) match uniformly; the
// value keeps its original case. ok is false for lines without a colon or
// with an empty key.
func splitProcKV(line string) (key, value string, ok bool) {
	idx := strings.IndexByte(line, ':')
	if idx < 0 {
		return "", "", false
	}
	key = strings.ToLower(strings.TrimSpace(line[:idx]))
	value = strings.TrimSpace(line[idx+1:])
	if key == "" {
		return "", "", false
	}
	return key, value, true
}
