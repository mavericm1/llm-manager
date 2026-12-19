package hwdetect

import (
	"context"
	"errors"
	"strings"
	"testing"
)

const sampleDarwinVMStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     6267.
Pages active:                                 280099.
Pages inactive:                               278386.
Pages speculative:                               130.
Pages throttled:                                   0.
Pages wired down:                             264673.
Pages purgeable:                                1000.
`

const sampleDarwinDisplaysJSON = `{
  "SPDisplaysDataType" : [
    {
      "_name" : "Apple M4 Pro",
      "spdisplays_mtlgpufamilysupport" : "spdisplays_metal4",
      "spdisplays_vendor" : "sppci_vendor_Apple",
      "sppci_bus" : "spdisplays_builtin",
      "sppci_cores" : "20",
      "sppci_device_type" : "spdisplays_gpu"
    }
  ]
}`

func TestParseDarwinVMStat(t *testing.T) {
	pageSize, freeBytes, availBytes, ok := ParseDarwinVMStat(strings.NewReader(sampleDarwinVMStat))
	if !ok {
		t.Fatal("ParseDarwinVMStat returned ok=false, want true")
	}
	if pageSize != 16384 {
		t.Errorf("pageSize = %d, want 16384", pageSize)
	}
	wantFree := uint64(6267) * 16384
	if freeBytes != wantFree {
		t.Errorf("freeBytes = %d, want %d", freeBytes, wantFree)
	}
	wantAvail := uint64(6267+278386+130+1000) * 16384
	if availBytes != wantAvail {
		t.Errorf("availBytes = %d, want %d", availBytes, wantAvail)
	}
}

func TestParseDarwinDisplaysJSON(t *testing.T) {
	info := ParseDarwinDisplaysJSON([]byte(sampleDarwinDisplaysJSON))
	if info.Confidence != ConfidenceVerified || !info.Available {
		t.Fatalf("got Available=%v Confidence=%q, want true/verified", info.Available, info.Confidence)
	}
	if info.DeviceName != "Apple M4 Pro" {
		t.Errorf("DeviceName = %q, want Apple M4 Pro", info.DeviceName)
	}
	if info.GPUCores != 20 {
		t.Errorf("GPUCores = %d, want 20", info.GPUCores)
	}
	if info.Family != "spdisplays_metal4" {
		t.Errorf("Family = %q, want spdisplays_metal4", info.Family)
	}
	if !info.UnifiedMemory {
		t.Error("UnifiedMemory = false, want true")
	}
}

func TestParseDarwinDisplaysJSON_NoMetal(t *testing.T) {
	info := ParseDarwinDisplaysJSON([]byte(`{"SPDisplaysDataType": [{"_name": "Basic Display"}]}`))
	if info.Confidence != ConfidenceVerified || info.Available {
		t.Fatalf("got Available=%v Confidence=%q, want false/verified", info.Available, info.Confidence)
	}
}

func TestProbeMetal_CommandFailureYieldsUnknown(t *testing.T) {
	runner := fakeRunnerFunc(func(_ context.Context, _ string, _ ...string) ([]byte, []byte, error) {
		return nil, nil, errors.New("tool missing")
	})
	info := ProbeMetal(context.Background(), runner)
	if info.Confidence != ConfidenceUnknown || info.Available {
		t.Fatalf("got Available=%v Confidence=%q, want false/unknown", info.Available, info.Confidence)
	}
}

func TestProbeDarwinCPUAndMemory(t *testing.T) {
	runner := fakeRunnerFunc(func(_ context.Context, name string, args ...string) ([]byte, []byte, error) {
		key := strings.TrimSpace(name + " " + strings.Join(args, " "))
		switch key {
		case "sysctl -n machdep.cpu.brand_string":
			return []byte("Apple M4 Pro\n"), nil, nil
		case "sysctl -n hw.logicalcpu":
			return []byte("14\n"), nil, nil
		case "sysctl -n hw.physicalcpu":
			return []byte("14\n"), nil, nil
		case "sysctl -n hw.optional.neon":
			return []byte("1\n"), nil, nil
		case "sysctl -n hw.optional.arm.FEAT_BF16":
			return []byte("1\n"), nil, nil
		case "sysctl -n hw.memsize":
			return []byte("25769803776\n"), nil, nil
		case "vm_stat":
			return []byte(sampleDarwinVMStat), nil, nil
		default:
			return nil, nil, errors.New("unsupported sysctl")
		}
	})

	cpu := ProbeDarwinCPU(context.Background(), runner)
	if cpu.Confidence != ConfidenceVerified {
		t.Fatalf("CPU Confidence = %q, want verified", cpu.Confidence)
	}
	if cpu.ModelName != "Apple M4 Pro" || cpu.LogicalCores != 14 || cpu.PhysicalCores != 14 {
		t.Errorf("unexpected CPU info: %+v", cpu)
	}
	if !cpu.Features["neon"] || !cpu.Features["bf16"] {
		t.Errorf("expected neon and bf16 features, got %v", cpu.Features)
	}

	mem := ProbeDarwinMemory(context.Background(), runner)
	if mem.Confidence != ConfidenceVerified {
		t.Fatalf("Memory Confidence = %q, want verified", mem.Confidence)
	}
	if mem.TotalBytes != 25769803776 {
		t.Errorf("TotalBytes = %d, want 25769803776", mem.TotalBytes)
	}
	if mem.AvailableBytes == 0 || mem.FreeBytes == 0 {
		t.Errorf("expected non-zero FreeBytes/AvailableBytes, got %+v", mem)
	}
}

type fakeRunnerFunc func(ctx context.Context, name string, args ...string) ([]byte, []byte, error)

func (f fakeRunnerFunc) Run(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
	return f(ctx, name, args...)
}
