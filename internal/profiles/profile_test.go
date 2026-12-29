package profiles

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

func intPtr(n int) *int    { return &n }
func boolPtr(b bool) *bool { return &b }

// TestFingerprintDeterministic verifies the same normalized options always
// yield the same 64-hex fingerprint.
func TestFingerprintDeterministic(t *testing.T) {
	opts := adapters.RuntimeOptions{
		ContextSize:    4096,
		Threads:        8,
		GPULayers:      intPtr(-1),
		ParallelSlots:  2,
		BatchSize:      512,
		FlashAttention: boolPtr(true),
		KVCacheTypeK:   "q8_0",
		KVCacheTypeV:   "f16",
		Embeddings:     true,
		ExtraArgs:      []string{"--no-mmap", "--mlock"},
	}
	a := Fingerprint(opts)
	b := Fingerprint(opts)
	if a != b {
		t.Fatalf("fingerprint not deterministic: %s != %s", a, b)
	}
	if len(a) != 64 {
		t.Fatalf("fingerprint length = %d, want 64", len(a))
	}
	if strings.TrimLeft(a, "0123456789abcdef") != "" {
		t.Fatalf("fingerprint %q is not lowercase hex", a)
	}
}

// TestFingerprintKVCasing verifies KV-cache types fingerprint identically
// regardless of case or surrounding whitespace (normalized form).
func TestFingerprintKVCasing(t *testing.T) {
	base := adapters.RuntimeOptions{ContextSize: 1024}
	upper := base
	upper.KVCacheTypeK = "Q8_0"
	upper.KVCacheTypeV = " F16 "
	lower := base
	lower.KVCacheTypeK = "q8_0"
	lower.KVCacheTypeV = "f16"
	if Fingerprint(upper) != Fingerprint(lower) {
		t.Fatalf("KV casing changed the fingerprint: %s != %s", Fingerprint(upper), Fingerprint(lower))
	}
}

// TestFingerprintTriState verifies the tri-state pointer options produce
// distinct fingerprints: GPULayers nil-vs-0-vs--1 and FlashAttention
// nil-vs-false-vs-true.
func TestFingerprintTriState(t *testing.T) {
	seen := map[string]string{}
	for _, tc := range []struct {
		name string
		opts adapters.RuntimeOptions
	}{
		// The GPU group varies GPULayers with flash attention pinned;
		// the flash group varies FlashAttention with a distinct context
		// size, so all seven cases are distinct option records and only
		// the tri-state pointer semantics separate them.
		{"gpu-nil", adapters.RuntimeOptions{ContextSize: 1024, GPULayers: nil, FlashAttention: boolPtr(false)}},
		{"gpu-0", adapters.RuntimeOptions{ContextSize: 1024, GPULayers: intPtr(0), FlashAttention: boolPtr(false)}},
		{"gpu--1", adapters.RuntimeOptions{ContextSize: 1024, GPULayers: intPtr(-1), FlashAttention: boolPtr(false)}},
		{"gpu-8", adapters.RuntimeOptions{ContextSize: 1024, GPULayers: intPtr(8), FlashAttention: boolPtr(false)}},
		{"flash-nil", adapters.RuntimeOptions{ContextSize: 2048, GPULayers: intPtr(8), FlashAttention: nil}},
		{"flash-false", adapters.RuntimeOptions{ContextSize: 2048, GPULayers: intPtr(8), FlashAttention: boolPtr(false)}},
		{"flash-true", adapters.RuntimeOptions{ContextSize: 2048, GPULayers: intPtr(8), FlashAttention: boolPtr(true)}},
	} {
		fp := Fingerprint(tc.opts)
		if prev, ok := seen[fp]; ok {
			t.Fatalf("fingerprint collision: %s and %s both = %s", prev, tc.name, fp)
		}
		seen[fp] = tc.name
	}
}

// TestFingerprintExtraArgsInjective verifies the extra-args list is
// count-prefixed and each element length-prefixed, so distinct lists never
// collide (["a","b"] != ["ab"] != ["a b"]).
func TestFingerprintExtraArgsInjective(t *testing.T) {
	a := adapters.RuntimeOptions{ExtraArgs: []string{"a", "b"}}
	b := adapters.RuntimeOptions{ExtraArgs: []string{"ab"}}
	c := adapters.RuntimeOptions{ExtraArgs: []string{"a b"}}
	d := adapters.RuntimeOptions{ExtraArgs: []string{"a", "b", "c"}}
	fps := map[string]string{
		Fingerprint(a): "a|b",
		Fingerprint(b): "ab",
		Fingerprint(c): "a b",
		Fingerprint(d): "a|b|c",
	}
	if len(fps) != 4 {
		t.Fatalf("extra-args fingerprints collided: %v", fps)
	}
}

// TestFingerprintFieldSensitivity verifies changing any single field changes
// the fingerprint.
func TestFingerprintFieldSensitivity(t *testing.T) {
	base := adapters.RuntimeOptions{
		ContextSize:   1024,
		Threads:       4,
		GPULayers:     intPtr(8),
		ParallelSlots: 1,
		BatchSize:     256,
		KVCacheTypeK:  "f16",
		KVCacheTypeV:  "f16",
		Embeddings:    false,
		Vision:        false,
	}
	baseFP := Fingerprint(base)
	mutators := map[string]func(*adapters.RuntimeOptions){
		"context_size":   func(o *adapters.RuntimeOptions) { o.ContextSize = 2048 },
		"threads":        func(o *adapters.RuntimeOptions) { o.Threads = 8 },
		"gpu_layers":     func(o *adapters.RuntimeOptions) { o.GPULayers = intPtr(16) },
		"parallel_slots": func(o *adapters.RuntimeOptions) { o.ParallelSlots = 2 },
		"batch_size":     func(o *adapters.RuntimeOptions) { o.BatchSize = 512 },
		"kv_cache_type_k": func(o *adapters.RuntimeOptions) { o.KVCacheTypeK = "q8_0" },
		"kv_cache_type_v": func(o *adapters.RuntimeOptions) { o.KVCacheTypeV = "q8_0" },
		"embeddings":     func(o *adapters.RuntimeOptions) { o.Embeddings = true },
		"vision":         func(o *adapters.RuntimeOptions) { o.Vision = true },
		"extra_args":     func(o *adapters.RuntimeOptions) { o.ExtraArgs = []string{"--x"} },
	}
	for name, mutate := range mutators {
		o := base
		mutate(&o)
		if Fingerprint(o) == baseFP {
			t.Errorf("changing %s did not change the fingerprint", name)
		}
	}
}

// TestNormalizeOptions verifies canonical shaping and validation.
func TestNormalizeOptions(t *testing.T) {
	// KV types are trimmed and lowercased.
	o := adapters.RuntimeOptions{KVCacheTypeK: " Q8_0 ", KVCacheTypeV: "BF16"}
	got, err := NormalizeOptions(o)
	if err != nil {
		t.Fatalf("NormalizeOptions: %v", err)
	}
	if got.KVCacheTypeK != "q8_0" || got.KVCacheTypeV != "bf16" {
		t.Errorf("KV types not normalized: k=%q v=%q", got.KVCacheTypeK, got.KVCacheTypeV)
	}

	// Unknown KV type is rejected.
	if _, err := NormalizeOptions(adapters.RuntimeOptions{KVCacheTypeK: "q9_9"}); err == nil {
		t.Error("unknown KV cache type accepted")
	}
	// Empty KV type is allowed (engine default).
	if _, err := NormalizeOptions(adapters.RuntimeOptions{KVCacheTypeK: ""}); err != nil {
		t.Errorf("empty KV cache type rejected: %v", err)
	}
	// llamAmpere sjkvarn4 KV cache type is allowed and normalized.
	sj, err := NormalizeOptions(adapters.RuntimeOptions{KVCacheTypeK: " SJKVARN4 ", KVCacheTypeV: "sjkvarn4"})
	if err != nil {
		t.Fatalf("sjkvarn4 KV cache type rejected: %v", err)
	}
	if sj.KVCacheTypeK != "sjkvarn4" || sj.KVCacheTypeV != "sjkvarn4" {
		t.Errorf("sjkvarn4 not normalized: k=%q v=%q", sj.KVCacheTypeK, sj.KVCacheTypeV)
	}

	// Negative ranges rejected.
	for _, tc := range []adapters.RuntimeOptions{
		{ContextSize: -1},
		{Threads: -1},
		{ParallelSlots: -1},
		{BatchSize: -1},
		{GPULayers: intPtr(-2)},
	} {
		if _, err := NormalizeOptions(tc); err == nil {
			t.Errorf("option %+v accepted a negative value", tc)
		}
	}

	// NUL in extra args rejected.
	if _, err := NormalizeOptions(adapters.RuntimeOptions{ExtraArgs: []string{"a\x00b"}}); err == nil {
		t.Error("NUL byte in extra arg accepted")
	}

	// ExtraArgs are copied, not aliased.
	orig := []string{"--x"}
	norm, err := NormalizeOptions(adapters.RuntimeOptions{ExtraArgs: orig})
	if err != nil {
		t.Fatalf("NormalizeOptions: %v", err)
	}
	orig[0] = "--mutated"
	if norm.ExtraArgs[0] != "--x" {
		t.Error("NormalizeOptions aliased the ExtraArgs slice")
	}
}

// TestMergeOptions verifies layer precedence: 0/""/nil means unset and the
// last layer with a value wins; Embeddings/Vision use OR semantics;
// ExtraArgs concatenate in layer order; pointers are copied.
func TestMergeOptions(t *testing.T) {
	low := adapters.RuntimeOptions{
		ContextSize:    4096,
		Threads:        4,
		GPULayers:      intPtr(8),
		ParallelSlots:  1,
		BatchSize:      256,
		FlashAttention: boolPtr(false),
		KVCacheTypeK:   "f16",
		Embeddings:     false,
		Vision:         true,
		ExtraArgs:      []string{"--low"},
	}
	high := adapters.RuntimeOptions{
		ContextSize:   8192, // overrides
		Threads:       0,    // unset -> keep low
		GPULayers:     nil,  // unset -> keep low
		KVCacheTypeK:  "",   // unset -> keep low
		Embeddings:    true, // OR -> true
		Vision:        false,
		ExtraArgs:     []string{"--high"},
	}
	merged := MergeOptions(low, high)
	if merged.ContextSize != 8192 {
		t.Errorf("ContextSize = %d, want 8192", merged.ContextSize)
	}
	if merged.Threads != 4 {
		t.Errorf("Threads = %d, want 4 (low preserved)", merged.Threads)
	}
	if merged.GPULayers == nil || *merged.GPULayers != 8 {
		t.Errorf("GPULayers = %v, want 8 (low preserved)", merged.GPULayers)
	}
	if merged.ParallelSlots != 1 || merged.BatchSize != 256 {
		t.Errorf("slots/batch = %d/%d, want 1/256", merged.ParallelSlots, merged.BatchSize)
	}
	if merged.FlashAttention == nil || *merged.FlashAttention != false {
		t.Errorf("FlashAttention = %v, want false (low preserved)", merged.FlashAttention)
	}
	if merged.KVCacheTypeK != "f16" {
		t.Errorf("KVCacheTypeK = %q, want f16 (low preserved)", merged.KVCacheTypeK)
	}
	if !merged.Embeddings {
		t.Error("Embeddings = false, want true (OR semantics)")
	}
	if !merged.Vision {
		t.Error("Vision = false, want true (OR semantics)")
	}
	if strings.Join(merged.ExtraArgs, ",") != "--low,--high" {
		t.Errorf("ExtraArgs = %v, want [--low --high]", merged.ExtraArgs)
	}

	// Pointer values are copied, not aliased: mutating the low layer's
	// GPULayers target must not change the merged result.
	lowGPU := 8
	low2 := adapters.RuntimeOptions{GPULayers: &lowGPU}
	merged2 := MergeOptions(low2)
	lowGPU = 99
	if *merged2.GPULayers != 8 {
		t.Errorf("MergeOptions aliased GPULayers: got %d, want 8", *merged2.GPULayers)
	}
}

// TestToMapFromMapRoundTrip verifies the typed map round-trips every field,
// preserving nil-vs-empty ExtraArgs and tri-state pointers.
func TestToMapFromMapRoundTrip(t *testing.T) {
	cases := []adapters.RuntimeOptions{
		{}, // all defaults
		{ContextSize: 4096, Threads: 8, GPULayers: intPtr(-1)},
		{FlashAttention: boolPtr(false), KVCacheTypeK: "q8_0", KVCacheTypeV: "q4_0"},
		{Embeddings: true, Vision: true},
		{ExtraArgs: []string{}},          // empty but non-nil
		{ExtraArgs: []string{"--a"}},     // populated
		{GPULayers: intPtr(0)},           // explicit zero
		{FlashAttention: boolPtr(true)},  // explicit true
	}
	for i, want := range cases {
		m := ToMap(want)
		got, err := FromMap(m)
		if err != nil {
			t.Fatalf("case %d: FromMap: %v", i, err)
		}
		if got.ContextSize != want.ContextSize || got.Threads != want.Threads {
			t.Errorf("case %d: int fields differ: %+v", i, got)
		}
		if !ptrIntEqual(got.GPULayers, want.GPULayers) {
			t.Errorf("case %d: GPULayers differ", i)
		}
		if !ptrBoolEqual(got.FlashAttention, want.FlashAttention) {
			t.Errorf("case %d: FlashAttention differ", i)
		}
		if got.KVCacheTypeK != want.KVCacheTypeK || got.KVCacheTypeV != want.KVCacheTypeV {
			t.Errorf("case %d: KV types differ", i)
		}
		if got.Embeddings != want.Embeddings || got.Vision != want.Vision {
			t.Errorf("case %d: bool flags differ", i)
		}
		if (got.ExtraArgs == nil) != (want.ExtraArgs == nil) {
			t.Errorf("case %d: ExtraArgs nil-ness differ: got %v want %v", i, got.ExtraArgs, want.ExtraArgs)
		} else if got.ExtraArgs != nil && strings.Join(got.ExtraArgs, ",") != strings.Join(want.ExtraArgs, ",") {
			t.Errorf("case %d: ExtraArgs differ: %v", i, got.ExtraArgs)
		}
	}
}

// TestToMapFromMapViaJSON verifies the round-trip survives an actual JSON
// marshal/unmarshal (the downloadableModels.json path), where integers
// arrive as float64.
func TestToMapFromMapViaJSON(t *testing.T) {
	want := adapters.RuntimeOptions{
		ContextSize:    2048,
		GPULayers:      intPtr(4),
		FlashAttention: boolPtr(true),
		KVCacheTypeK:   "q8_0",
		Embeddings:     true,
		ExtraArgs:      []string{"--mlock"},
	}
	m := ToMap(want)
	m[FingerprintKey] = Fingerprint(want)
	data, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var back map[string]any
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	got, err := FromMap(back)
	if err != nil {
		t.Fatalf("FromMap: %v", err)
	}
	if got.ContextSize != want.ContextSize || got.GPULayers == nil || *got.GPULayers != 4 {
		t.Errorf("round-trip via JSON lost fields: %+v", got)
	}
	if got.FlashAttention == nil || !*got.FlashAttention {
		t.Errorf("round-trip via JSON lost flash attention: %+v", got)
	}
}

// TestFromMapRejectsUnknownKeyAndBadTypes verifies strictness.
func TestFromMapRejectsUnknownKeyAndBadTypes(t *testing.T) {
	if _, err := FromMap(map[string]any{"bogus_key": 1}); err == nil {
		t.Error("unknown key accepted")
	}
	if _, err := FromMap(map[string]any{KeyContextSize: "not-an-int"}); err == nil {
		t.Error("non-integer context_size accepted")
	}
	if _, err := FromMap(map[string]any{KeyGPULayers: "not-an-int"}); err == nil {
		t.Error("non-integer gpu_layers accepted")
	}
	if _, err := FromMap(map[string]any{KeyFlashAttention: "not-a-bool"}); err == nil {
		t.Error("non-boolean flash_attention accepted")
	}
	if _, err := FromMap(map[string]any{KeyExtraArgs: "not-a-list"}); err == nil {
		t.Error("non-list extra_args accepted")
	}
	// A malformed fingerprint digest is rejected.
	if _, err := FromMap(map[string]any{FingerprintKey: "not-hex"}); err == nil {
		t.Error("malformed fingerprint accepted")
	}
}

func ptrIntEqual(a, b *int) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return *a == *b
}

func ptrBoolEqual(a, b *bool) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return *a == *b
}