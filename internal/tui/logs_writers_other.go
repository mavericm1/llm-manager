//go:build !linux

package tui

// logWriterInfo describes an OS process that currently holds a log file open
// for writing.
type logWriterInfo struct {
	PID     int
	Process string
}

// findOpenLogWriters is a no-op on non-Linux hosts; active log detection
// still uses RuntimeManager instances and persisted engine leases.
func findOpenLogWriters(_ string) map[string]logWriterInfo {
	return nil
}
