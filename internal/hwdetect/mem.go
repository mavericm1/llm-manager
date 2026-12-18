package hwdetect

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// ParseMemInfo parses /proc/meminfo content into a MemoryInfo.
//
// MemTotal, MemFree and MemAvailable are reported in kB and converted to
// exact bytes (× 1024). Kernels older than 4.5 do not report MemAvailable:
// AvailableBytes then stays 0 and an explicit note records the gap —
// consumers must never read 0 as "no memory available" (ARCHITECTURE.md
// §8: unknown is not fabricated absence). Unparsable lines are skipped and
// counted in Notes. Empty or unparsable input yields ConfidenceUnknown.
func ParseMemInfo(r io.Reader) MemoryInfo {
	info := MemoryInfo{Confidence: ConfidenceUnknown}
	var (
		seenTotal     bool
		seenAvailable bool
		skipped       int
	)
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		key, rest, ok := strings.Cut(sc.Text(), ":")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		switch key {
		case "MemTotal", "MemFree", "MemAvailable":
		default:
			continue // every other meminfo field is irrelevant here
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			skipped++
			continue
		}
		value, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			skipped++
			continue
		}
		switch key {
		case "MemTotal":
			info.TotalBytes = value * 1024 // /proc/meminfo reports kB
			seenTotal = true
		case "MemFree":
			info.FreeBytes = value * 1024
		case "MemAvailable":
			info.AvailableBytes = value * 1024
			seenAvailable = true
		}
	}
	if skipped > 0 {
		info.Notes = append(info.Notes, fmt.Sprintf("ignored %d malformed meminfo line(s)", skipped))
	}
	switch {
	case seenTotal:
		info.Confidence = ConfidenceVerified
		if !seenAvailable {
			info.Notes = append(info.Notes, "MemAvailable not reported by this kernel; AvailableBytes left 0 — do not treat it as zero available memory")
		}
	default:
		info.Notes = append(info.Notes, "no MemTotal field found in meminfo")
	}
	return info
}
