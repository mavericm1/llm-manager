package main

import (
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
)

// TestExternalAdapterName locks in the external binary → adapter mapping
// of externalEngineRef: stable-diffusion.cpp's sd-server (case-insensitive,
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
