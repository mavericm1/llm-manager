package hwdetect

import (
	"context"
	"os"
	"os/exec"
	"sync"
	"time"
)

// fakeCall records one CommandRunner invocation for argv assertions
// (explicit argv, never a shell).
type fakeCall struct {
	Name string
	Args []string
}

// fakeRunner is a programmable, thread-safe CommandRunner for tests. With
// resp == nil every command reports exec.ErrNotFound, mimicking the Nix
// build sandbox where nvidia-smi / vulkaninfo / ldd are absent.
type fakeRunner struct {
	mu    sync.Mutex
	calls []fakeCall
	resp  func(name string, args []string) ([]byte, []byte, error)
}

// newNotFoundRunner returns a runner where every command is missing.
func newNotFoundRunner() *fakeRunner { return &fakeRunner{} }

// newStubRunner returns a runner whose responses are produced by resp.
func newStubRunner(resp func(name string, args []string) ([]byte, []byte, error)) *fakeRunner {
	return &fakeRunner{resp: resp}
}

// Run implements CommandRunner.
func (f *fakeRunner) Run(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
	f.mu.Lock()
	f.calls = append(f.calls, fakeCall{Name: name, Args: append([]string(nil), args...)})
	f.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if f.resp == nil {
		return nil, nil, &exec.Error{Name: name, Err: exec.ErrNotFound}
	}
	return f.resp(name, args)
}

// callCount returns the number of invocations so far.
func (f *fakeRunner) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

// call returns the i-th recorded invocation.
func (f *fakeRunner) call(i int) fakeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	if i >= len(f.calls) {
		return fakeCall{}
	}
	return f.calls[i]
}

// blockingRunner never returns until the context is done; it feeds
// deadline-exceeded tests without real subprocesses.
type blockingRunner struct{}

// Run implements CommandRunner.
func (blockingRunner) Run(ctx context.Context, _ string, _ ...string) ([]byte, []byte, error) {
	<-ctx.Done()
	return nil, nil, ctx.Err()
}

// fakeClock is a thread-safe deterministic clock for TTL tests.
type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{t: time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)}
}

// Now implements the Prober.Clock field.
func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

// Advance moves the clock forward.
func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

// fakeStat builds a StatFunc where only the listed paths exist.
func fakeStat(existing ...string) StatFunc {
	set := make(map[string]bool, len(existing))
	for _, p := range existing {
		set[p] = true
	}
	return func(name string) (os.FileInfo, error) {
		if set[name] {
			return fakeFileInfo{name: name}, nil
		}
		return nil, os.ErrNotExist
	}
}

// fakeFileInfo is the minimal os.FileInfo used by fakeStat.
type fakeFileInfo struct {
	name string
}

func (f fakeFileInfo) Name() string       { return f.name }
func (f fakeFileInfo) Size() int64        { return 0 }
func (f fakeFileInfo) Mode() os.FileMode  { return 0o444 }
func (f fakeFileInfo) ModTime() time.Time { return time.Time{} }
func (f fakeFileInfo) IsDir() bool        { return false }
func (f fakeFileInfo) Sys() any           { return nil }

// cannedProcFiles returns ReadFile/Stat stubs for a deterministic host.
func cannedProcFiles() (readFile func(string) ([]byte, error), stat StatFunc) {
	cpu := "processor\t: 0\nmodel name\t: Test CPU Model\nphysical id\t: 0\ncore id\t\t: 0\nflags\t\t: fpu vme sse sse2 avx2\n"
	mem := "MemTotal:       16384 kB\nMemFree:         8192 kB\nMemAvailable:   12288 kB\n"
	readFile = func(path string) ([]byte, error) {
		switch path {
		case "/proc/cpuinfo":
			return []byte(cpu), nil
		case "/proc/meminfo":
			return []byte(mem), nil
		default:
			return nil, os.ErrNotExist
		}
	}
	stat = fakeStat("/run/opengl-driver/lib/libvulkan.so.1")
	return readFile, stat
}
