package app

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

type previewBackend struct {
	*testAppBackend
	verifications int
	managers      int
	channel       string
}

func (b *previewBackend) ModelManager() (*modelstore.Manager, error) {
	b.managers++
	return b.models, nil
}

func (b *previewBackend) ChannelOrDefault() string {
	if b.channel != "" {
		return b.channel
	}
	return b.testAppBackend.ChannelOrDefault()
}

func (b *previewBackend) Installer() (*installer.Installer, error) {
	b.verifications++
	return b.inst, nil
}

func (b *previewBackend) activate(t *testing.T, version string) string {
	t.Helper()
	return b.activateBackend(t, version, "cpu", "cpu-generic", nil)
}

func (b *previewBackend) activateBackend(t *testing.T, version, backend, variant string, compat *store.CompatibilitySummary) string {
	t.Helper()
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(version)))
	in := store.EngineInstall{
		Name: "llama.cpp", Variant: variant, Digest: digest, Version: version + "-r1", UpstreamVersion: version,
		RecipeRevision: 1, Adapter: "llama-server", AdapterVersion: 1, Executable: "llama-server",
		ExecutableSHA256: digest, InstallDir: t.TempDir(), Origin: "registry", Backend: backend, Linkage: "fully-static",
		Compatibility: compat,
	}
	path := filepath.Join(in.InstallDir, in.Executable)
	if err := os.WriteFile(path, []byte(version), 0755); err != nil {
		t.Fatal(err)
	}
	if err := b.stores.EngineInventory().Update(t.Context(), func(doc *store.EngineInventoryDoc) error {
		doc.Installs[digest] = in
		doc.Pointers[in.Name+"/"+in.Variant] = store.EnginePointer{ActiveDigest: digest, PinnedDigest: digest}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return path
}

func newPreviewFixture(t *testing.T) (*Service, *previewBackend, []store.DownloadableModel) {
	t.Helper()
	svc, base, set := newTestExternalService(t)
	b := &previewBackend{testAppBackend: base}
	idx, err := b.IndexClient()
	if err != nil {
		t.Fatal(err)
	}
	b.idx, b.idxHits = idx, 0
	b.inst = &installer.Installer{Paths: b.paths, Stores: b.stores, Index: idx}
	svc.Backend = b
	svc.Prober.ReadFile, svc.Prober.Runner = os.ReadFile, previewCPURunner{}
	ref := store.RefPrefixSetDigest + set.SetDigest
	return svc, b, []store.DownloadableModel{
		{ID: "first", HFRef: ref, EnginePolicy: "llama.cpp/cpu-generic", RouterExposed: true},
		{ID: "second", HFRef: ref, EnginePolicy: "llama.cpp/cpu-generic"},
	}
}

func TestCatalogPreviewKeepsOnlyCurrentDisplayResults(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	b.activate(t, "b10")
	var preview CatalogPreview
	check := func(force bool, wantScans, wantVerifications int) {
		t.Helper()
		got, err := preview.Resolve(t.Context(), svc, b.models, items, force)
		if err != nil || len(got) != len(items) {
			t.Fatalf("preview: %v, %v", got, err)
		}
		for _, row := range got {
			if !row.Provisioned || row.Version != "b10-r1" || !slices.Contains(row.Endpoints, "/v1/chat/completions") {
				t.Fatalf("bad preview: %+v", row)
			}
		}
		if len(preview.rows) != len(items) || len(preview.engines) != min(1, len(items)) || b.idxHits != wantScans || b.verifications != wantVerifications {
			t.Fatalf("rows=%d engines=%d scans=%d verifications=%d", len(preview.rows), len(preview.engines), b.idxHits, b.verifications)
		}
	}
	check(false, 1, 1)
	if b.managers != 0 {
		t.Fatalf("preview constructed %d managers despite receiving one", b.managers)
	}
	header := preview.rows["first"].files[0].header
	if header == nil || header != preview.rows["second"].files[0].header {
		t.Fatal("two profiles read the same model header twice")
	}
	for i := range 50 {
		items[0].RouterExposed = !items[0].RouterExposed
		items[1].Description = fmt.Sprint(i)
		check(false, 1, 1)
	}
	items[1].RuntimeOptions = map[string]any{"context_size": 512}
	check(false, 2, 1)
	if header != preview.rows["second"].files[0].header {
		t.Fatal("runtime settings change reread unchanged model data")
	}
	items = items[1:]
	check(false, 2, 1)
	check(true, 3, 2)
	if header == preview.rows["second"].files[0].header {
		t.Fatal("explicit refresh reused old model data")
	}
	if row := svc.ResolveCatalogEntry(t.Context(), b.models, items[0]); !row.Provisioned || b.verifications != 3 {
		t.Fatalf("normal resolution reused a display result: %+v", row)
	}
	items = nil
	check(false, 4, 3)
}

func TestPreviewHardwarePreservesExactFitThresholds(t *testing.T) {
	host := hwdetect.Snapshot{
		Memory: hwdetect.MemoryInfo{AvailableBytes: 1000, FreeBytes: 15},
		CUDA: hwdetect.CUDAInfo{GPUs: []hwdetect.CUDAGPU{
			{FreeVRAMBytes: 2000, FreeVRAMKnown: true},
			{FreeVRAMBytes: 3000, FreeVRAMKnown: true},
		}},
	}
	before := previewHardware(host)
	row := previewRow{ram: 1000, vram: 2000}
	if host.CUDA.GPUs[0].FreeVRAMBytes != 2000 {
		t.Fatal("preview modified caller-owned GPU data")
	}
	host.Memory.FreeBytes++
	host.Memory.Notes = []string{"irrelevant diagnostic"}
	host.CPU.Notes, host.Glibc.Notes, host.CUDA.Notes = host.Memory.Notes, host.Memory.Notes, host.Memory.Notes
	host.Vulkan.Notes, host.SYCL.Notes, host.ROCM.Notes, host.Metal.Notes = host.Memory.Notes, host.Memory.Notes, host.Memory.Notes, host.Memory.Notes
	host.Memory.AvailableBytes++
	host.CUDA.GPUs[0].FreeVRAMBytes++
	if after := previewHardware(host); before.key != after.key || !row.sameBudget(before, after) {
		t.Fatal("diagnostics or spare memory invalidated a full fit")
	}
	host.Memory.AvailableBytes = row.ram - 1
	if row.sameBudget(before, previewHardware(host)) {
		t.Fatal("missed a one-byte RAM threshold crossing")
	}
	host.Memory.AvailableBytes = row.ram
	host.CUDA.GPUs[1].FreeVRAMBytes = row.vram - 1
	if row.sameBudget(before, previewHardware(host)) {
		t.Fatal("missed a one-byte VRAM threshold crossing on GPU 1")
	}
	smaller := previewRow{ram: 500, vram: 1000}
	if !smaller.sameBudget(before, previewHardware(host)) {
		t.Fatal("a larger model's fit change invalidated a smaller model")
	}
	host.CUDA.GPUs[1].FreeVRAMKnown = false
	if before.key == previewHardware(host).key {
		t.Fatal("failed to distinguish known and unreported free VRAM")
	}
}

type budgetRunner struct{ free int }

func (r *budgetRunner) Run(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
	if name == "nvidia-smi" {
		return fmt.Appendf(nil, "0, NVIDIA RTX 3090, 580.22, 8.6, 24576, %d, GPU-001\n1, NVIDIA RTX 4090, 580.22, 8.9, 24576, 20480, GPU-002\n", r.free), nil, nil
	}
	return previewCPURunner{}.Run(ctx, name, args...)
}

func TestCatalogPreviewReranksOnlyWhenMemoryGetsTight(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	runner := &budgetRunner{free: 20480}
	svc.Prober.Runner = runner
	svc.Prober.ReadFile = func(path string) ([]byte, error) {
		if path == "/proc/meminfo" {
			return fmt.Appendf(nil, "MemTotal: 67108864 kB\nMemFree: %d kB\nMemAvailable: %d kB\n", runner.free, 32000000+runner.free), nil
		}
		return os.ReadFile(path)
	}
	host, err := svc.Prober.Detect(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	b.activate(t, "b10")
	b.activateBackend(t, "b11", "cuda", "prebuilt-cuda", &store.CompatibilitySummary{
		OS: host.OS, Arch: host.Arch, Backend: "cuda", Linkage: "fully-static", Formats: []string{"gguf"},
		CUDA: &store.CudaInfo{ToolkitVersion: "12.8", MinDriverVersion: "570.0", SMTargets: []string{"86"}},
	})
	b.activateBackend(t, "b12", "cuda", "prebuilt-cuda89", &store.CompatibilitySummary{
		OS: host.OS, Arch: host.Arch, Backend: "cuda", Linkage: "fully-static", Formats: []string{"gguf"},
		CUDA: &store.CudaInfo{ToolkitVersion: "12.8", MinDriverVersion: "570.0", SMTargets: []string{"89"}},
	})
	items[0].EnginePolicy = "auto"
	var preview CatalogPreview
	for _, tc := range []struct {
		free, scans int
		unchanged   bool
		engine      string
	}{
		{20480, 1, false, "prebuilt-cuda"},
		{20479, 1, true, "prebuilt-cuda"},
		{1, 2, false, "prebuilt-cuda89"},
		{20479, 3, false, "prebuilt-cuda"},
	} {
		runner.free = tc.free
		if _, err := svc.Prober.DetectFresh(t.Context()); err != nil {
			t.Fatal(err)
		}
		if got := preview.FilesUnchanged(t.Context(), svc); got != tc.unchanged {
			t.Fatalf("%d MiB: unchanged = %t", tc.free, got)
		}
		rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
		if err != nil || len(rows) != 2 || rows[0].Engine != "llama.cpp/"+tc.engine || b.idxHits != tc.scans {
			t.Fatalf("%d MiB: rows = %+v, scans = %d, err = %v", tc.free, rows, b.idxHits, err)
		}
	}
}

func TestForcedCatalogPreviewProbesHardwareOncePerBatch(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	b.activate(t, "b10")
	svc.Prober.Runner = previewCPURunner{}
	now := time.Now()
	svc.Prober.Clock = func() time.Time { return now }
	probes := 0
	svc.Prober.ReadFile = func(path string) ([]byte, error) {
		if path == "/proc/cpuinfo" {
			probes++
		}
		return os.ReadFile(path)
	}
	var preview CatalogPreview
	for i, want := range []int{1, 1, 2, 3} {
		force := i >= 2
		if _, err := preview.Resolve(t.Context(), svc, b.models, items, force); err != nil {
			t.Fatal(err)
		}
		if probes != want {
			t.Fatalf("scan %d (force=%t): %d probes, want %d", i, force, probes, want)
		}
	}
}

func TestCatalogPreviewReopenAfterHardwareExpiry(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	b.activate(t, "b10")
	now := time.Now()
	svc.Prober.Clock = func() time.Time { return now }
	runner := &recoveringVulkanRunner{}
	svc.Prober.Runner = runner
	var preview CatalogPreview
	check := func(want int, force bool) {
		t.Helper()
		rows, err := preview.ResolveCached(t.Context(), svc, b.models, items, force)
		if err != nil || len(rows) != 2 || !rows[0].Provisioned || !rows[1].Provisioned {
			t.Fatalf("preview: %+v, %v", rows, err)
		}
		if runner.calls != want {
			t.Fatalf("vulkaninfo ran %d times, want %d", runner.calls, want)
		}
	}
	check(1, true) // initial timeout
	check(2, true) // successful forced refresh
	now = now.Add(time.Hour)
	check(2, false)
	// A display hit must not extend the prober TTL for real workloads.
	if row := svc.ResolveCatalogEntry(t.Context(), b.models, items[0]); !row.Provisioned || runner.calls != 3 {
		t.Fatalf("workload skipped the expired hardware check: %+v, %d calls", row, runner.calls)
	}
	now = now.Add(time.Hour)
	items[0].RuntimeOptions = map[string]any{"context_size": 1024}
	check(4, false)
	check(5, true)
}

type recoveringVulkanRunner struct{ calls int }

func (r *recoveringVulkanRunner) Run(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
	if name != "vulkaninfo" {
		return previewCPURunner{}.Run(ctx, name, args...)
	}
	r.calls++
	if r.calls == 1 {
		return nil, nil, context.DeadlineExceeded
	}
	return []byte("Devices:\nGPU0:\n    deviceName = Recovered GPU\n"), nil, nil
}

func TestServeCatalogRetriesFailedVulkanButCachesSuccess(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	b.activate(t, "b10")
	if err := b.stores.DownloadableModels().Update(t.Context(), func(doc *store.DownloadableModelsDoc) error {
		for _, item := range items {
			item.RouterExposed = true
			doc.Models[item.ID] = item
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	runner := &recoveringVulkanRunner{}
	svc.Prober.Runner = runner
	svc.Prober.ReadFile = os.ReadFile // exercise the Linux probes on every platform
	now := time.Now()
	svc.Prober.Clock = func() time.Time { return now }
	for i, want := range []int{1, 2, 2} {
		plan, err := svc.PrepareServeCatalog(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if plan.Provisioned != len(items) || runner.calls != want {
			t.Fatalf("pass %d: %d provisioned, %d probes, want %d and %d", i, plan.Provisioned, runner.calls, len(items), want)
		}
	}
}

type recoveringCUDARunner struct{ calls int }

func (r *recoveringCUDARunner) Run(ctx context.Context, name string, args ...string) ([]byte, []byte, error) {
	if name != "nvidia-smi" {
		return previewCPURunner{}.Run(ctx, name, args...)
	}
	r.calls++
	if r.calls == 1 {
		return nil, nil, context.DeadlineExceeded
	}
	return []byte("0, NVIDIA RTX 3090, 580.22, 8.6, 24576, 20480, GPU-001\n"), nil, nil
}

func TestCatalogRetriesAutoAfterCUDATimeout(t *testing.T) {
	for _, mode := range []string{"preview", "router"} {
		t.Run(mode, func(t *testing.T) {
			svc, b, items := newPreviewFixture(t)
			items[0].EnginePolicy = "auto"
			b.activate(t, "b10")
			host, err := svc.Prober.Detect(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			b.activateBackend(t, "b11", "cuda", "prebuilt-cuda", &store.CompatibilitySummary{
				OS: host.OS, Arch: host.Arch, Backend: "cuda", Linkage: "fully-static", Formats: []string{"gguf"},
				CUDA: &store.CudaInfo{ToolkitVersion: "12.8", MinDriverVersion: "570.0", SMTargets: []string{"86"}},
			})
			if err := b.stores.DownloadableModels().Update(t.Context(), func(doc *store.DownloadableModelsDoc) error {
				doc.Models[items[0].ID] = items[0]
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			runner := &recoveringCUDARunner{}
			now := time.Now()
			svc.Prober = &hwdetect.Prober{Runner: runner, ReadFile: os.ReadFile, Clock: func() time.Time { return now }}
			var preview CatalogPreview
			for i, want := range []string{"cpu-generic", "prebuilt-cuda", "prebuilt-cuda"} {
				if mode == "router" {
					plan, err := svc.PrepareServeCatalog(t.Context())
					if err != nil || plan.Provisioned != 1 || plan.Entries[0].Workload.Engine.Variant != want {
						t.Fatalf("reload %d: want %s, got %+v, %v", i, want, plan, err)
					}
				} else {
					rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
					if err != nil || len(rows) != 2 || rows[0].Engine != "llama.cpp/"+want {
						t.Fatalf("preview %d: want %s, got %+v, %v", i, want, rows, err)
					}
					if preview.FilesUnchanged(t.Context(), svc) != (i > 0) {
						t.Fatalf("preview %d: only recovered rows should be reusable", i)
					}
				}
				if runner.calls != min(i+1, 2) {
					t.Fatalf("pass %d: expected one scan and at most one retry, got %d", i, runner.calls)
				}
			}
		})
	}
}

func TestCatalogProbeIncompleteOnlyForInstalledBackends(t *testing.T) {
	var host hwdetect.Snapshot
	for backend, confidence := range map[string]*hwdetect.Confidence{
		"cuda": &host.CUDA.Confidence, "rocm": &host.ROCM.Confidence,
		"sycl": &host.SYCL.Confidence, "metal": &host.Metal.Confidence,
	} {
		inv := &store.EngineInventoryDoc{Installs: map[string]store.EngineInstall{"cpu": {Backend: "cpu"}}}
		*confidence = hwdetect.ConfidenceUnknown
		if catalogProbeIncomplete(host, inv) {
			t.Fatalf("missing optional %s tools invalidated a CPU catalog", backend)
		}
		inv.Installs["gpu"] = store.EngineInstall{Backend: backend}
		if !catalogProbeIncomplete(host, inv) {
			t.Fatalf("ignored unknown %s capability", backend)
		}
		*confidence = hwdetect.ConfidenceVerified
		if catalogProbeIncomplete(host, inv) {
			t.Fatalf("verified absence of %s devices triggered another scan", backend)
		}
	}
}

func TestCatalogPreviewRetriesAutoAfterVulkanRecovery(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	b.activate(t, "b10")
	items[0].EnginePolicy = "auto"
	runner := &recoveringVulkanRunner{}
	svc.Prober.Runner = runner
	host, err := svc.Prober.Detect(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	b.activateBackend(t, "b11", "vulkan", "prebuilt-vulkan", &store.CompatibilitySummary{
		OS: host.OS, Arch: host.Arch, Backend: "vulkan", Linkage: "fully-static", Formats: []string{"gguf"},
		Vulkan: &store.VulkanInfo{MinAPIVersion: "1.2", LoaderDiscovery: "volk"},
	})
	var preview CatalogPreview
	check := func(want string) {
		t.Helper()
		rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
		if err != nil || len(rows) != 2 || !rows[0].Provisioned || rows[0].Engine != "llama.cpp/"+want {
			t.Fatalf("want %s, got %+v, %v", want, rows, err)
		}
	}
	check("cpu-generic")
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Error("auto CPU fallback after a timeout wrongly survived reload")
	}
	check("prebuilt-vulkan")
	if !preview.FilesUnchanged(t.Context(), svc) {
		t.Error("recovered Vulkan row not reusable")
	}
	// A different job has now published a verified absence, with the
	// same engines, settings and number of provisioned models.
	svc.Prober.Runner = previewCPURunner{}
	if _, err := svc.Prober.DetectFresh(t.Context()); err != nil {
		t.Fatal(err)
	}
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Error("display ignored a different hardware snapshot")
	}
	check("cpu-generic")
	if runner.calls != 2 {
		t.Fatalf("want one failed scan and one retry, got %d", runner.calls)
	}
}

func TestCatalogPreviewRejectsChangedSessionOrFailedHiddenRow(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	b.activate(t, "b10")
	var preview CatalogPreview
	check := func(ready bool) {
		t.Helper()
		rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
		if err != nil || len(rows) != 2 || !rows[0].Provisioned || rows[1].Provisioned != ready {
			t.Fatalf("want hidden ready=%t, got %+v, %v", ready, rows, err)
		}
	}
	check(true)
	base := svc.Paths
	svc.Paths = config.PathsFromRoot(t.TempDir())
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Error("reused the old storage paths")
	}
	svc.Paths = base
	b.channel = "experimental"
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Error("reused the old channel")
	}
	b.channel = ""
	path := b.activateBackend(t, "b11", "cpu", "cpu-other", nil)
	items[1].EnginePolicy = "llama.cpp/cpu-other"
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	check(false)
	if err := os.WriteFile(path, []byte("b11"), 0755); err != nil {
		t.Fatal(err)
	}
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Error("repair of a hidden engine could not be seen on reload")
	}
	check(true)
}

func TestCatalogPreviewRechecksExecutableContainment(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	path := b.activate(t, "b10")
	bin := filepath.Join(filepath.Dir(path), "bin")
	if err := os.Mkdir(bin, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path, filepath.Join(bin, "llama-server")); err != nil {
		t.Fatal(err)
	}
	if err := b.stores.EngineInventory().Update(t.Context(), func(doc *store.EngineInventoryDoc) error {
		for digest, in := range doc.Installs {
			in.ExecutablePath = "bin/llama-server"
			doc.Installs[digest] = in
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	var preview CatalogPreview
	rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
	if err != nil || !rows[0].Provisioned || !preview.FilesUnchanged(t.Context(), svc) {
		t.Fatalf("initial preview: %+v, %v", rows, err)
	}
	// Moving the parent preserves the executable's own file identity.
	outside := filepath.Join(t.TempDir(), "bin")
	if err := os.Rename(bin, outside); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, bin); err != nil {
		t.Fatal(err)
	}
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Error("cached executable now resolves outside its installation")
	}
	rows, err = preview.Resolve(t.Context(), svc, b.models, items, false)
	if err != nil || rows[0].Provisioned || !strings.Contains(rows[0].ProvisionError, config.ErrPathEscape.Error()) {
		t.Fatalf("expected the installer path error: %+v, %v", rows, err)
	}
}

func TestCatalogPreviewInvalidatesSharedEngine(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	path := b.activate(t, "b10")
	var preview CatalogPreview
	check := func(version string) {
		t.Helper()
		rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
		if err != nil {
			t.Fatal(err)
		}
		for i, row := range rows {
			if row.Provisioned != (version != "") || row.Version != version {
				t.Fatalf("row %d expected version %q, got %+v", i, version, row)
			}
		}
	}
	check("b10-r1")
	if err := b.stores.EngineInventory().Update(t.Context(), func(*store.EngineInventoryDoc) error { return nil }); err != nil {
		t.Fatal(err)
	}
	if !preview.FilesUnchanged(t.Context(), svc) {
		t.Fatal("unchanged catalog requires a second preview")
	}
	// A same-size edit can leave the inode, permissions and mtime intact.
	// Both rows must still discard their cached executable verification.
	before, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("b20"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, before.ModTime(), before.ModTime()); err != nil {
		t.Fatal(err)
	}
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Fatal("reload missed a replaced engine")
	}
	check("")
	if len(preview.engines) != 0 || len(preview.rows) != 0 {
		t.Fatal("retained results for a failed verification")
	}
	if err := os.WriteFile(path, []byte("b10"), 0755); err != nil {
		t.Fatal(err)
	}
	check("b10-r1")
	b.activate(t, "b11")
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Fatal("reload missed an engine inventory change")
	}
	check("b11-r1")
	if len(preview.engines) != 1 {
		t.Fatal("retained the old engine")
	}
	header := preview.rows["first"].files[0].header
	if err := b.stores.EngineList().Update(t.Context(), func(*store.EngineListDoc) error { return nil }); err != nil {
		t.Fatal(err)
	}
	check("b11-r1")
	if b.verifications != 5 {
		t.Fatalf("expected fresh verification after registry update, got %d total checks", b.verifications)
	}
	if header == nil || header != preview.rows["first"].files[0].header {
		t.Fatal("a registry update should not invalidate model file metadata")
	}
}

type previewCPURunner struct{}

func (previewCPURunner) Run(_ context.Context, name string, _ ...string) ([]byte, []byte, error) {
	if name == "ldd" {
		return []byte("ldd (GNU libc) 2.39"), nil, nil
	}
	if name == "vulkaninfo" {
		return []byte("Devices:\n"), nil, nil
	}
	return nil, nil, os.ErrNotExist
}

func TestCatalogPreviewRechecksPackageProvenance(t *testing.T) {
	for _, linkage := range []string{store.LinkagePrebuiltUpstream, store.LinkageFullyStatic, store.LinkageDriverDependent} {
		t.Run(linkage, func(t *testing.T) {
			testCatalogPreviewProvenance(t, linkage)
		})
	}
}

func testCatalogPreviewProvenance(t *testing.T, linkage string) {
	svc, b, items := newPreviewFixture(t)
	svc.Prober.Runner = previewCPURunner{}
	path := b.activate(t, "b10")
	if err := b.stores.EngineInventory().Update(t.Context(), func(doc *store.EngineInventoryDoc) error {
		for digest, in := range doc.Installs {
			in.Linkage = linkage
			doc.Installs[digest] = in
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := b.stores.EngineList().Update(t.Context(), func(doc *store.EngineListDoc) error {
		doc.Channels[store.ChannelExperimental] = store.ChannelState{KnownRevokedSHA256: []string{strings.Repeat("f", 64)}}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	var preview CatalogPreview
	check := func(want bool) {
		t.Helper()
		rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
		if err != nil || len(rows) != 2 || rows[0].Provisioned != want || rows[1].Provisioned != want {
			t.Fatalf("want both rows provisioned=%t, got %+v, %v", want, rows, err)
		}
	}
	check(true)
	check(true)
	if b.verifications != 1 {
		t.Fatalf("checked the same engine %d times with unchanged inputs", b.verifications)
	}
	for _, name := range []string{installer.NixOSCompatFileName, installer.RegistryCompanionsName} {
		// A newly present but damaged optional record invalidates both rows.
		record := filepath.Join(filepath.Dir(path), name)
		if err := os.WriteFile(record, []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
		// Loader patch metadata only applies to prebuilt-upstream.
		check(name == installer.NixOSCompatFileName && linkage != store.LinkagePrebuiltUpstream)
		if err := os.Remove(record); err != nil {
			t.Fatal(err)
		}
		check(true)
	}
}

func TestCatalogPreviewRechecksManagedPythonRuntime(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	svc.Prober.ReadFile, svc.Prober.Runner = os.ReadFile, previewCPURunner{}
	host, err := svc.Prober.Detect(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	write := func(root, name string, data []byte) {
		t.Helper()
		path := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0755); err != nil {
			t.Fatal(err)
		}
	}
	model := t.TempDir()
	header := []byte(`{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`)
	buf := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	write(model, "model.safetensors", append(append(buf, header...), 0, 0, 0, 0))
	write(model, "config.json", []byte(`{"model_type":"llama"}`))
	write(model, "tokenizer.json", []byte("{}"))
	set, err := b.models.ImportSnapshotDir(t.Context(), model, modelstore.ImportOptions{Copy: true})
	if err != nil {
		t.Fatal(err)
	}

	// The interpreter, vLLM entry point and package lock are verified together.
	const exe = "python/bin/python3.12"
	const entry = "python/lib/python3.12/site-packages/vllm/entrypoints/cli/main.py"
	root := t.TempDir()
	sum := func(s string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(s))) }
	write(root, exe, []byte(exe))
	write(root, "requirements.txt", []byte("requirements"))
	in := store.EngineInstall{
		Name: "vllm", Variant: "prebuilt-cpu", Version: "v0.35.0-r1", Digest: sum("install"),
		Adapter: "vllm", AdapterVersion: 1, Executable: "python3.12", ExecutablePath: exe,
		ExecutableSHA256: sum(exe), PythonRuntimeSHA256: sum(sum(exe) + sum(entry) + sum("requirements")), InstallDir: root,
		Backend: "cpu", Linkage: store.LinkageManagedPython, Origin: store.OriginRegistry,
		Compatibility: &store.CompatibilitySummary{OS: host.OS, Arch: host.Arch, GlibcMin: "2.35",
			Backend: "cpu", Linkage: store.LinkageManagedPython, Formats: []string{"safetensors"}},
	}
	if err := b.stores.EngineInventory().Update(t.Context(), func(doc *store.EngineInventoryDoc) error {
		doc.Installs[in.Digest] = in
		doc.Pointers["vllm/prebuilt-cpu"] = store.EnginePointer{ActiveDigest: in.Digest}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	for i := range items {
		items[i].HFRef, items[i].EnginePolicy = store.RefPrefixSetDigest+set.SetDigest, "vllm/prebuilt-cpu"
	}
	var preview CatalogPreview
	for i, contents := range []string{entry, "changed", entry} {
		write(root, entry, []byte(contents))
		want := contents == entry
		rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != 2 || rows[0].Provisioned != want || rows[1].Provisioned != want || b.verifications != i+1 {
			t.Fatalf("scan %d, %d verifications, want provisioned=%t: %+v", i, b.verifications, want, rows)
		}
		if preview.FilesUnchanged(t.Context(), svc) != want {
			t.Fatal("only intact managed Python runtimes should be reusable")
		}
		if want {
			if _, err := preview.Resolve(t.Context(), svc, b.models, items, false); err != nil || b.verifications != i+1 {
				t.Fatalf("unchanged runtime was reverified: %v, checks = %d", err, b.verifications)
			}
		}
	}
	write(root, "requirements.txt", []byte("changed"))
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Fatal("ignored a changed package lock")
	}
	rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
	if err != nil || rows[0].Provisioned || rows[1].Provisioned || b.verifications != 4 {
		t.Fatalf("lock change did not reverify both rows once: %+v, %v, checks = %d", rows, err, b.verifications)
	}
}

func TestPreviewManagedRuntimeFiles(t *testing.T) {
	for _, tc := range []struct{ backend, python, extra string }{
		{"cpu", "python3.12", ""},
		{"cuda", "python3.12", ""},
		{"sycl", "python3.12", ""},
		{"metal", "python3.12", "vllm_metal"},
		{"rocm", "python3.12", "rocm_sdk"},
		{"rocm", "python3.14", "rocm_sdk"},
	} {
		t.Run(tc.backend+"/"+tc.python, func(t *testing.T) {
			root := t.TempDir()
			in := store.EngineInstall{Linkage: store.LinkageManagedPython, Backend: tc.backend, InstallDir: root}
			lib := "python/lib/" + tc.python + "/site-packages/"
			names := []string{"python/bin/" + tc.python, lib + "vllm/entrypoints/cli/main.py", "requirements.txt"}
			if tc.extra != "" {
				names = append(names, lib+tc.extra+"/__init__.py")
			}
			for _, name := range names {
				path := filepath.Join(root, name)
				if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte(name), 0644); err != nil {
					t.Fatal(err)
				}
			}
			engine := previewEngine{runtime: previewRuntimeFiles(in)}
			if len(engine.runtime) != len(names) || !engine.unchanged(in) {
				t.Fatalf("incorrect runtime files: %+v", engine.runtime)
			}
			if tc.backend == "rocm" && tc.python == "python3.12" {
				upgrade := filepath.Join(root, "python/bin/python3.14")
				if err := os.WriteFile(upgrade, nil, 0644); err != nil {
					t.Fatal(err)
				}
				if engine.unchanged(in) {
					t.Fatal("missed a new interpreter selected by the installer")
				}
				if err := os.Remove(upgrade); err != nil {
					t.Fatal(err)
				}
			}
			last := filepath.Join(root, names[len(names)-1])
			if err := os.WriteFile(last, []byte("changed"), 0644); err != nil {
				t.Fatal(err)
			}
			if engine.unchanged(in) {
				t.Fatal("ignored a changed runtime dependency")
			}
			outside := filepath.Join(t.TempDir(), "outside")
			if err := os.Rename(last, outside); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(outside, last); err != nil {
				t.Fatal(err)
			}
			if _, err := installer.RuntimeFiles(in); !errors.Is(err, config.ErrPathEscape) {
				t.Fatalf("escaped runtime path: %v", err)
			}
		})
	}
}

func TestCatalogPreviewExternalAndModelChanges(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	items = items[:1]
	items[0].EnginePolicy = "external:local"
	bin := writeFakeExternalBinary(t, t.TempDir(), "bin", filepath.Join(t.TempDir(), "unused"))
	cfg := config.ExternalEngineConfig{
		Executable: bin, WorkingDirectory: t.TempDir(), Formats: []string{"gguf"}, Backend: "cpu",
		Args:         []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
		Capabilities: config.ExternalCapabilitiesConfig{ChatCompletions: true},
	}
	svc.ExternalEnginesConfig = &config.ExternalEnginesConfig{Schema: config.ExternalEnginesSchemaVersion, Engines: map[string]config.ExternalEngineConfig{"local": cfg}}
	var preview CatalogPreview
	resolve := func() PreviewEntry {
		t.Helper()
		rows, err := preview.Resolve(t.Context(), svc, b.models, items, false)
		if err != nil {
			t.Fatal(err)
		}
		return rows[0]
	}
	if row := resolve(); !slices.Contains(row.Endpoints, "/v1/chat/completions") {
		t.Fatalf("initial: %+v", row)
	}
	if err := os.Remove(cfg.WorkingDirectory); err != nil {
		t.Fatal(err)
	}
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Fatal("reload missed an external engine's missing working directory")
	}
	if row := resolve(); row.Provisioned || !strings.Contains(row.ProvisionError, "working_directory") {
		t.Fatalf("missing working directory: %+v", row)
	}
	if err := os.Mkdir(cfg.WorkingDirectory, 0700); err != nil {
		t.Fatal(err)
	}
	if row := resolve(); !row.Provisioned {
		t.Fatalf("restored working directory: %+v", row)
	}
	cfg.Capabilities = config.ExternalCapabilitiesConfig{Embeddings: true}
	svc.ExternalEnginesConfig.Engines["local"] = cfg
	if row := resolve(); !slices.Contains(row.Endpoints, "/v1/embeddings") || slices.Contains(row.Endpoints, "/v1/chat/completions") {
		t.Fatalf("after edit: %+v", row)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := preview.Resolve(ctx, svc, b.models, nil, true); !errors.Is(err, context.Canceled) || len(preview.rows) != 1 {
		t.Fatalf("canceled preview discarded state: %v", err)
	}
	files := preview.rows[items[0].ID].files
	if len(files) < 2 {
		t.Fatalf("missing model dependency: %+v", files)
	}
	if err := os.Remove(files[len(files)-1].path); err != nil {
		t.Fatal(err)
	}
	if preview.FilesUnchanged(t.Context(), svc) {
		t.Fatal("reload missed a removed model file")
	}
	if row := resolve(); row.Provisioned {
		t.Fatalf("missing model still usable: %+v", row)
	}
}

func TestPreviewHeadersRecheckReplacedFilesAndLimitStrings(t *testing.T) {
	h := make(previewHeaders)
	path := endpointFixture(t, map[string]any{"general.architecture": "llama", "general.name": strings.Repeat("x", 4096)})
	first, err := h.read(path)
	if err != nil || first.Architecture != "llama" || h[path].header == nil || h[path].header.Name != "" {
		t.Fatalf("missing header or retained unneeded name: %v", err)
	}
	fresh := endpointFixture(t, map[string]any{"general.architecture": "qwen3"})
	if err := os.Rename(fresh, path); err != nil {
		t.Fatal(err)
	}
	if info, err := h.read(path); err != nil || info.Architecture != "qwen3" {
		t.Fatalf("replaced file still has old header: %v, %v", info, err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if _, err := h.read(path); err == nil || len(h) != 0 {
		t.Fatal("stale header retained after deletion")
	}
	unusual := endpointFixture(t, map[string]any{"general.architecture": strings.Repeat("a", 512)})
	if _, err := h.read(unusual); err != nil || len(h) != 0 {
		t.Fatalf("large metadata retained or rejected: %v", err)
	}
}

func TestCatalogPreviewInvalidatesRetainedVariantAndBenchmarks(t *testing.T) {
	svc, b, items := newPreviewFixture(t)
	b.activate(t, "b10")

	// Retained registry variants have policy "<family>/<base>-<ver>" while
	// EngineInstall.Variant stores "<base>" and EngineInventoryDoc.Pointers
	// keys the retained variant name.
	inv, err := b.stores.EngineInventory().Read(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	const retainedPolicy = "llama.cpp/cpu-generic-b10"
	before := previewPolicy(svc, inv, retainedPolicy)
	inv.Pointers[retainedPolicy] = store.EnginePointer{ActiveDigest: "deadbeef"}
	afterPtr := previewPolicy(svc, inv, retainedPolicy)
	if before == afterPtr {
		t.Fatal("previewPolicy ignored retained variant pointer change")
	}

	// Benchmark file creation/updates must invalidate cached rows without
	// forcing engine binary re-verification or re-parsing unchanged GGUF headers.
	var preview CatalogPreview
	if _, err := preview.Resolve(t.Context(), svc, b.models, items, false); err != nil {
		t.Fatal(err)
	}
	header := preview.rows["first"].files[0].header
	if b.idxHits != 1 || b.verifications != 1 || header == nil {
		t.Fatalf("initial: scans=%d verifications=%d header=%v", b.idxHits, b.verifications, header)
	}
	recordsPath := bench.NewStore(b.paths).RecordsPath()
	if err := os.MkdirAll(filepath.Dir(recordsPath), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(recordsPath, []byte(`{"schema":1,"records":[]}`), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := preview.Resolve(t.Context(), svc, b.models, items, false); err != nil {
		t.Fatal(err)
	}
	if b.idxHits != 2 || b.verifications != 1 || preview.rows["first"].files[0].header != header {
		t.Fatalf("after local bench update: scans=%d verifications=%d sameHeader=%v", b.idxHits, b.verifications, preview.rows["first"].files[0].header == header)
	}
	commPath := bench.NewCommunityStore(b.paths).Path()
	if err := os.MkdirAll(filepath.Dir(commPath), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(commPath, []byte(`{"schema":1,"submissions":[]}`), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := preview.Resolve(t.Context(), svc, b.models, items, false); err != nil {
		t.Fatal(err)
	}
	if b.idxHits != 3 || b.verifications != 1 || preview.rows["first"].files[0].header != header {
		t.Fatalf("after community bench update: scans=%d verifications=%d sameHeader=%v", b.idxHits, b.verifications, preview.rows["first"].files[0].header == header)
	}
}
