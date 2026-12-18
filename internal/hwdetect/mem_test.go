package hwdetect

import (
	"strings"
	"testing"
)

const standardMemInfo = `MemTotal:       32694236 kB
MemFree:         1234568 kB
MemAvailable:   28543216 kB
Buffers:          543210 kB
Cached:          8765432 kB
SwapCached:            0 kB
Active:         12345678 kB
Inactive:        2345678 kB
SwapTotal:       2097148 kB
SwapFree:        2097148 kB
Dirty:               123 kB
Writeback:             0 kB
AnonPages:      12345678 kB
Shmem:            2345678 kB
CommitLimit:    18444264 kB
Committed_AS:    12345678 kB
VmallocTotal:   34359738367 kB
HugePages_Total:       0
HugePages_Free:        0
`

func TestParseMemInfoStandardLinux(t *testing.T) {
	info := ParseMemInfo(strings.NewReader(standardMemInfo))
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
	wantTotal := uint64(32694236) * 1024
	wantFree := uint64(1234568) * 1024
	wantAvail := uint64(28543216) * 1024
	if info.TotalBytes != wantTotal {
		t.Errorf("TotalBytes = %d, want %d", info.TotalBytes, wantTotal)
	}
	if info.FreeBytes != wantFree {
		t.Errorf("FreeBytes = %d, want %d", info.FreeBytes, wantFree)
	}
	if info.AvailableBytes != wantAvail {
		t.Errorf("AvailableBytes = %d, want %d", info.AvailableBytes, wantAvail)
	}
	if len(info.Notes) != 0 {
		t.Errorf("unexpected notes on a clean parse: %v", info.Notes)
	}
}

func TestParseMemInfoMissingMemAvailable(t *testing.T) {
	// Kernel < 4.5 style: no MemAvailable line at all.
	const input = `MemTotal:        2048000 kB
MemFree:          512000 kB
Buffers:          102400 kB
Cached:           512000 kB
`
	info := ParseMemInfo(strings.NewReader(input))
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q (meminfo was read)", info.Confidence, ConfidenceVerified)
	}
	if info.TotalBytes != 2048000*1024 || info.FreeBytes != 512000*1024 {
		t.Errorf("total/free = %d/%d, want exact kB→bytes conversion", info.TotalBytes, info.FreeBytes)
	}
	if info.AvailableBytes != 0 {
		t.Errorf("AvailableBytes = %d, want 0 (unknown, never guessed)", info.AvailableBytes)
	}
	if !joinedNotesContain(info.Notes, "MemAvailable not reported") {
		t.Errorf("missing MemAvailable note, got %v", info.Notes)
	}
	if !joinedNotesContain(info.Notes, "do not treat it as zero available memory") {
		t.Errorf("note must warn against reading 0 as absent memory, got %v", info.Notes)
	}
}

func TestParseMemInfoMalformedLines(t *testing.T) {
	const input = `MemTotal:       notanumber kB
MemFree:         1024 kB
garbage without colon
MemAvailable:
MemTotal:        4096 kB
`
	info := ParseMemInfo(strings.NewReader(input))
	// The malformed MemTotal line is skipped; the second one parses.
	if info.TotalBytes != 4096*1024 {
		t.Errorf("TotalBytes = %d, want %d", info.TotalBytes, 4096*1024)
	}
	if info.FreeBytes != 1024*1024 {
		t.Errorf("FreeBytes = %d, want %d", info.FreeBytes, 1024*1024)
	}
	if info.AvailableBytes != 0 {
		t.Errorf("AvailableBytes = %d, want 0 (empty value skipped)", info.AvailableBytes)
	}
	if !joinedNotesContain(info.Notes, "malformed meminfo line") {
		t.Errorf("missing malformed-line note, got %v", info.Notes)
	}
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
}

func TestParseMemInfoEmpty(t *testing.T) {
	info := ParseMemInfo(strings.NewReader(""))
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.TotalBytes != 0 {
		t.Errorf("TotalBytes = %d, want 0", info.TotalBytes)
	}
	if len(info.Notes) == 0 {
		t.Error("empty meminfo must carry an explanatory note")
	}
}
