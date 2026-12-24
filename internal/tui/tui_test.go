package tui

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestSplitBind(t *testing.T) {
	tests := []struct {
		bind string
		host string
		port int
	}{
		{"", "127.0.0.1", 8080},
		{"garbage", "127.0.0.1", 8080},
		{"0.0.0.0:9090", "0.0.0.0", 9090},
		{"127.0.0.1:0", "127.0.0.1", 0},
		{"localhost:70000", "127.0.0.1", 8080},
	}
	for _, tt := range tests {
		host, port := splitBind(tt.bind)
		if host != tt.host || port != tt.port {
			t.Errorf("splitBind(%q) = %q, %d; want %q, %d", tt.bind, host, port, tt.host, tt.port)
		}
	}
}

func TestDefaultRunAlias(t *testing.T) {
	set := store.ModelSet{Org: "org", Repo: "repo-x", Quant: "Q4_K_M"}
	if got := DefaultRunAlias("hf:org/repo-x", set); got != "org/repo-x" {
		t.Errorf("DefaultRunAlias = %q, want %q", got, "org/repo-x")
	}
	if got := DefaultRunAlias("local:my model", set); got != "mymodel" {
		t.Errorf("DefaultRunAlias = %q, want %q", got, "mymodel")
	}
	// An empty query falls back to the sanitized repo name.
	if got := DefaultRunAlias("", set); got != "repo-x" {
		t.Errorf("DefaultRunAlias(empty) = %q, want %q", got, "repo-x")
	}
}

func TestHostFitTag(t *testing.T) {
	const GiB = 1024 * 1024 * 1024
	// Unknown host memory never fabricates a verdict.
	if got := HostFitTag(10*GiB, 24*GiB, 0); got != HostFitUnknown {
		t.Errorf("HostFitTag with unknown RAM = %q, want %q", got, HostFitUnknown)
	}
	// 90% of 24 GiB VRAM = 21.6 GiB.
	if got := HostFitTag(20*GiB, 24*GiB, 64*GiB); got != HostFitVRAM {
		t.Errorf("HostFitTag(20GiB, 24GiB VRAM) = %q, want %q", got, HostFitVRAM)
	}
	// Beyond VRAM but within 85% of 64 GiB RAM (54.4 GiB).
	if got := HostFitTag(40*GiB, 24*GiB, 64*GiB); got != HostFitRAM {
		t.Errorf("HostFitTag(40GiB, 64GiB RAM) = %q, want %q", got, HostFitRAM)
	}
	// Within RAM but beyond 85%.
	if got := HostFitTag(60*GiB, 24*GiB, 64*GiB); got != HostFitTight {
		t.Errorf("HostFitTag(60GiB, 64GiB RAM) = %q, want %q", got, HostFitTight)
	}
	// Beyond RAM.
	if got := HostFitTag(70*GiB, 24*GiB, 64*GiB); got != HostFitNo {
		t.Errorf("HostFitTag(70GiB, 64GiB RAM) = %q, want %q", got, HostFitNo)
	}
	// No GPU at all: RAM thresholds only.
	if got := HostFitTag(40*GiB, 0, 64*GiB); got != HostFitRAM {
		t.Errorf("HostFitTag(no GPU) = %q, want %q", got, HostFitRAM)
	}
}

func TestHumanBytes(t *testing.T) {
	tests := []struct {
		n    int64
		want string
	}{
		{0, "0 B"},
		{512, "512 B"},
		{1024, "1.0 KiB"},
		{1536, "1.5 KiB"},
		{-5, "-5 B"},
	}
	for _, tt := range tests {
		if got := HumanBytes(tt.n); got != tt.want {
			t.Errorf("HumanBytes(%d) = %q, want %q", tt.n, got, tt.want)
		}
	}
}

func TestTabFromNameAll(t *testing.T) {
	names := []string{"dashboard", "models", "hub", "engines", "catalog", "aliases", "profiles", "logs", "bench", "config"}
	seen := map[Tab]bool{}
	for _, name := range names {
		tab, ok := TabFromName(name)
		if !ok {
			t.Errorf("TabFromName(%q) not ok", name)
			continue
		}
		seen[tab] = true
	}
	if len(seen) != 9 {
		t.Errorf("TabFromName resolved %d distinct tabs, want 9 (aliases+profiles share)", len(seen))
	}
}

func TestRuntimeOptionsFromForm(t *testing.T) {
	values := map[string]string{
		"ctx":             "8192",
		"threads":         "",
		"gpu-layers":      "-1",
		"flash-attention": "on",
		"slots":           "4",
		"batch":           "",
		"kv-cache-type-k": "q8_0",
		"kv-cache-type-v": "default",
		"extra-arg":       "--no-mmap, --mlock",
	}
	checks := map[string]bool{"embeddings": true, "vision": false}
	opts, err := runtimeOptionsFromForm(values, checks)
	if err != nil {
		t.Fatalf("runtimeOptionsFromForm: %v", err)
	}
	if opts.ContextSize != 8192 || opts.Threads != 0 || opts.ParallelSlots != 4 {
		t.Errorf("int fields = %+v", opts)
	}
	if opts.GPULayers == nil || *opts.GPULayers != -1 {
		t.Errorf("GPULayers = %v, want -1", opts.GPULayers)
	}
	if opts.FlashAttention == nil || !*opts.FlashAttention {
		t.Errorf("FlashAttention = %v, want true", opts.FlashAttention)
	}
	if opts.KVCacheTypeK != "q8_0" || opts.KVCacheTypeV != "" {
		t.Errorf("kv cache = %q/%q", opts.KVCacheTypeK, opts.KVCacheTypeV)
	}
	if !opts.Embeddings || opts.Vision {
		t.Errorf("bool fields = %+v", opts)
	}
	if len(opts.ExtraArgs) != 2 || opts.ExtraArgs[0] != "--no-mmap" || opts.ExtraArgs[1] != "--mlock" {
		t.Errorf("ExtraArgs = %v", opts.ExtraArgs)
	}
}

func TestRuntimeIntentPresent(t *testing.T) {
	base := map[string]string{
		"ctx": "", "threads": "", "gpu-layers": "", "slots": "", "batch": "",
		"extra-arg": "", "flash-attention": "engine default",
		"kv-cache-type-k": "default", "kv-cache-type-v": "default",
	}
	if runtimeIntentPresent(base, map[string]bool{}) {
		t.Errorf("empty form reports intent")
	}
	base["ctx"] = "4096"
	if !runtimeIntentPresent(base, map[string]bool{}) {
		t.Errorf("ctx set does not report intent")
	}
}

func TestServiceSetRegistryOverrides(t *testing.T) {
	svc, err := NewService(ServiceConfig{Paths: config.PathsFromRoot(t.TempDir())})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	svc.SetRegistryOverrides("https://example.invalid/v1", "experimental", []string{"key-a"})
	if svc.ResolvedRegistryURL() != "https://example.invalid/v1" {
		t.Errorf("registry URL = %q", svc.ResolvedRegistryURL())
	}
	if svc.ChannelOrDefault() != "experimental" {
		t.Errorf("channel = %q", svc.ChannelOrDefault())
	}
	if len(svc.pubkeysSnapshot()) != 1 {
		t.Errorf("pubkeys = %v", svc.pubkeysSnapshot())
	}
	// Empty values never clobber.
	svc.SetRegistryOverrides("", "", nil)
	if svc.ResolvedRegistryURL() != "https://example.invalid/v1" {
		t.Errorf("empty override clobbered URL")
	}
}

func TestServiceEmbedsTrustedRegistryKeys(t *testing.T) {
	t.Setenv("LLMMGR_TRUSTED_PUBKEY", "")
	// Production default embeds registry/keys/release-trusted.pub and points
	// at config.DefaultRegistryURL.
	svc, err := NewService(ServiceConfig{Paths: config.PathsFromRoot(t.TempDir())})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	if got := svc.ResolvedRegistryURL(); got != config.DefaultRegistryURL {
		t.Errorf("default ResolvedRegistryURL() = %q, want %q", got, config.DefaultRegistryURL)
	}
	keys, err := svc.TrustedKeys()
	if err != nil {
		t.Fatalf("TrustedKeys: %v", err)
	}
	if len(keys) == 0 || svc.EmbeddedPubkeyCount() == 0 {
		t.Fatalf("expected embedded production registry key(s), got len=%d embedded=%d", len(keys), svc.EmbeddedPubkeyCount())
	}

	// Hermetic tests can opt out via DisableEmbeddedKeys.
	isolated, err := NewService(ServiceConfig{
		Paths:               config.PathsFromRoot(t.TempDir()),
		DisableEmbeddedKeys: true,
	})
	if err != nil {
		t.Fatalf("NewService(isolated): %v", err)
	}
	isoKeys, err := isolated.TrustedKeys()
	if err != nil {
		t.Fatalf("isolated TrustedKeys: %v", err)
	}
	if len(isoKeys) != 0 || isolated.EmbeddedPubkeyCount() != 0 {
		t.Errorf("DisableEmbeddedKeys returned %d key(s) (embedded=%d), want 0", len(isoKeys), isolated.EmbeddedPubkeyCount())
	}
}

func TestClampColumnWidths(t *testing.T) {
	// maxWidth <= 0 disables clamping.
	w := []int{50, 50}
	clampColumnWidths(w, 0)
	if w[0] != 50 || w[1] != 50 {
		t.Errorf("maxWidth 0 clamped: %v", w)
	}
	// A table already within budget is untouched.
	w = []int{10, 10}
	clampColumnWidths(w, 40)
	if w[0] != 10 || w[1] != 10 {
		t.Errorf("fitting table was clamped: %v", w)
	}
	// Shrinking always takes from the widest column above the floor and
	// keeps the total within the budget (one decrement per pass: 94 → 85
	// shaves exactly 9 off the widest column).
	w = []int{80, 10}
	clampColumnWidths(w, 85)
	if w[0] != 71 || w[1] != 10 {
		t.Errorf("widths = %v, want [71 10]", w)
	}
	// A heavily over-budget table lands within the budget without any
	// column dropping below the floor.
	w = []int{80, 7, 9}
	clampColumnWidths(w, 30)
	if total := tableTotalWidth(w); total > 30 {
		t.Errorf("total %d still exceeds 30 (widths %v)", total, w)
	}
	for _, x := range w {
		if x < tableMinColWidthTight {
			t.Errorf("column shrank below the tight floor: %v", w)
		}
	}
	// The tight floor kicks in when the readable floor still overflows.
	w = []int{100, 8, 8, 8, 8}
	clampColumnWidths(w, 30)
	if total := tableTotalWidth(w); total > 30 {
		t.Errorf("tight-floor total %d still exceeds 30 (widths %v)", total, w)
	}
	for _, x := range w {
		if x < tableMinColWidthTight {
			t.Errorf("column shrank below the tight floor: %v", w)
		}
	}
}

func TestClipCellANSIResetsStyle(t *testing.T) {
	styled := "\x1b[32mcatalog\x1b[0m " + strings.Repeat("y", 40)
	got := clipCellANSI(styled, 12)
	if w := lipglossWidth(got); w != 12 {
		t.Errorf("clipped width = %d, want 12", w)
	}
	if !strings.HasSuffix(got, "…\x1b[0m") {
		t.Errorf("clipped styled cell does not reset ANSI after the ellipsis: %q", got)
	}
	plain := strings.Repeat("y", 40)
	got = clipCellANSI(plain, 12)
	if w := lipglossWidth(got); w != 12 {
		t.Errorf("plain clipped width = %d, want 12", w)
	}
	if strings.Contains(got, "\x1b[") {
		t.Error("plain cell gained ANSI styling")
	}
}

func TestFormatCatalogEntryDetail(t *testing.T) {
	entry := store.DownloadableModel{
		ID:            "qwen4-atx-4.6bpw-ct256k",
		HFRef:         "hf:org/repo",
		Quant:         "4.6bpw",
		EnginePolicy:  "llamAmpere",
		RouterExposed: true,
		Capabilities:  []string{"chat"},
		Description:   "desc",
		RuntimeOptions: map[string]any{
			profiles.KeyContextSize: 256000,
			profiles.KeyExtraArgs:   []string{"--ple", "/tmp/ple.gguf"},
		},
	}
	out := formatCatalogEntryDetail(entry, "provisioned")
	for _, want := range []string{
		"id:             qwen4-atx-4.6bpw-ct256k",
		"hf_ref:         hf:org/repo",
		"quant:          4.6bpw",
		"engine_policy:  llamAmpere",
		"router_exposed: yes",
		"status:         provisioned",
		"capabilities:   chat",
		"description:    desc",
		"ctx:             256000",
		"extra-arg:       --ple /tmp/ple.gguf",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("detail missing %q:\n%s", want, out)
		}
	}
}

func TestProgressFitsNarrowTerminals(t *testing.T) {
	j := jobProgress{
		Label: "install-prebuilt " + strings.Repeat("引擎", 64),
		Phase: "download", Detail: "file\n" + strings.Repeat("x", 200),
	}
	for _, percent := range []float64{-1, 0, 100} {
		j.Percent = percent
		for _, width := range []int{1, 4, 12, 24, 40, 80, 120} {
			row := formatProgress(j, width)
			if lipglossWidth(row) > width || strings.Contains(row, "\n") {
				t.Errorf("row exceeds %d columns: %q", width, row)
			}
			if percent == 100 && width >= 12 && (!strings.Contains(row, "100%") || !strings.Contains(row, "█")) {
				t.Errorf("missing transfer progress at width %d: %q", width, row)
			}
			if width >= 40 && (!strings.Contains(row, "install") || !strings.Contains(row, "[download]")) {
				t.Errorf("missing label or phase at width %d: %q", width, row)
			}
		}
	}
}
