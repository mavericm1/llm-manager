package app

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/bench"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/resolver"
)

// TestExternalAdapterName locks in the external binary → adapter mapping
// of ExternalEngineRef: stable-diffusion.cpp's sd-server (case-insensitive,
// path-bearing) resolves to the sdcpp adapter; every other binary keeps
// the v1 default llama-server adapter (ARCHITECTURE.md §2).
func TestExternalAdapterName(t *testing.T) {
	cases := []struct {
		bin  string
		want string
	}{
		// sd-server in every shape resolves to the sdcpp adapter.
		{"sd-server", sdcpp.AdapterName},
		{"/nix/store/abc123stable-diffusion/bin/sd-server", sdcpp.AdapterName},
		{"SD-Server", sdcpp.AdapterName},
		{"./sd-server", sdcpp.AdapterName},
		// seppia resolves to the seppia adapter.
		{"seppia", seppia.AdapterName},
		{"/opt/seppia/bin/seppia", seppia.AdapterName},
		{"Seppia", seppia.AdapterName},
		// Every other binary keeps the v1 default llama-server adapter.
		{"llama-server", "llama-server"},
		{"/usr/bin/llama-server", "llama-server"},
		{"ik_llama-server", "llama-server"},
		{"mistralrs", "llama-server"},
		{"/usr/local/bin/some-custom-engine", "llama-server"},
		// A name merely CONTAINING "sd-server" is not a match: only the
		// exact base name selects the diffusion adapter.
		{"not-sd-server", "llama-server"},
		{"sd-server-tools", "llama-server"},
	}
	for _, c := range cases {
		if got := externalAdapterName(c.bin); got != c.want {
			t.Errorf("externalAdapterName(%q) = %q, want %q", c.bin, got, c.want)
		}
	}
	// The premise of the mapping: the diffusion adapter name differs from
	// the default, so the branch is meaningful.
	if sdcpp.AdapterName == "llama-server" {
		t.Fatal("sdcpp.AdapterName must differ from the llama-server default")
	}
}

func TestLocalBenchmarkEvidenceExcludesLegacyServerRuns(t *testing.T) {
	svc, _, model := newTestExternalService(t)
	cache := bench.NewStore(svc.Paths)
	hw := strings.Repeat("a", 64)
	for _, tc := range []struct {
		method  string
		version int
		ttft    float64
	}{
		{bench.MethodServerAPI, 1, 10},
		{bench.MethodServerAPI, bench.ServerProtocolVersion, 0},
		{bench.MethodServerAPI, bench.ServerProtocolVersion, 20},
		{bench.MethodLlamaBench, bench.ProtocolVersion, 0},
	} {
		key := bench.BenchmarkKey{
			ModelSetDigest: model.SetDigest, HardwareFingerprint: hw,
			Method: tc.method, ProtocolVersion: tc.version,
			PromptTokens: 128, GenTokens: 16, BatchSize: 256, DriverVersion: "570.124.04",
			EngineDigest: tc.method,
		}
		record := bench.Record{
			Schema: bench.SchemaVersion, Key: key, KeyHash: key.KeyHash(),
			Metrics:    bench.Metrics{TTFTMs: tc.ttft, GenTokensPerSec: 100},
			MeasuredAt: "2026-12-01T00:00:00Z",
		}
		if err := cache.Save(t.Context(), record); err != nil {
			t.Fatal(err)
		}
	}
	if all, err := cache.List(t.Context(), bench.QueryFilter{}); err != nil || len(all) != 4 {
		t.Fatalf("history: %d records, %v", len(all), err)
	}
	for _, s := range []*Service{svc, svc.withBatch()} {
		got := s.localBenchmarkEvidence(t.Context(), model.SetDigest, hw)
		byEngine := make(map[string]float64)
		for _, ev := range got {
			byEngine[ev.EngineDigest] = ev.TTFTMs
			want := resolver.BenchmarkShape{
				Method: ev.EngineDigest, ProtocolVersion: bench.ProtocolVersion,
				PromptTokens: 128, GenTokens: 16, BatchSize: 256, DriverVersion: "570.124.04",
			}
			if ev.EngineDigest == bench.MethodServerAPI {
				want.ProtocolVersion = bench.ServerProtocolVersion
			}
			if ev.Shape != want {
				t.Errorf("benchmark shape = %+v, want %+v", ev.Shape, want)
			}
		}
		if len(got) != 2 || len(byEngine) != 2 || byEngine[bench.MethodServerAPI] != 20 {
			t.Fatalf("unexpected ranking evidence: %+v", got)
		}
	}
}
