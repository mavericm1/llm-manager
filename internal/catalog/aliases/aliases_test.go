package aliases

import (
	"errors"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/config"
)

func TestExpandDirectReference(t *testing.T) {
	t.Parallel()
	got, err := Expand("hf:Qwen/Qwen3-8B-GGUF:q4_k_m", nil, "")
	if err != nil {
		t.Fatalf("Expand unexpected error: %v", err)
	}
	if got.InputSpelling != "hf:Qwen/Qwen3-8B-GGUF:q4_k_m" {
		t.Errorf("InputSpelling = %q, want the verbatim input", got.InputSpelling)
	}
	want := Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Quant: "Q4_K_M", Rev: "main"}
	if got.Ref != want {
		t.Errorf("Ref = %+v, want %+v", got.Ref, want)
	}
	if len(got.Chain) != 0 {
		t.Errorf("Chain = %v, want empty for direct references", got.Chain)
	}
}

func TestExpandSimpleAlias(t *testing.T) {
	t.Parallel()
	aliases := map[string]config.AliasEntry{
		"qwen3:8b": {HFRef: "hf:Qwen/Qwen3-8B-GGUF"},
	}
	got, err := Expand("qwen3:8b", aliases, "")
	if err != nil {
		t.Fatalf("Expand unexpected error: %v", err)
	}
	if got.InputSpelling != "qwen3:8b" {
		t.Errorf("InputSpelling = %q, want %q", got.InputSpelling, "qwen3:8b")
	}
	want := Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Rev: "main"}
	if got.Ref != want {
		t.Errorf("Ref = %+v, want %+v", got.Ref, want)
	}
}

func TestExpandAliasWithQuant(t *testing.T) {
	t.Parallel()
	aliases := map[string]config.AliasEntry{
		"qwen3:8b-q4": {HFRef: "hf:Qwen/Qwen3-8B-GGUF", Quant: "q4_k_m"},
	}
	got, err := Expand("qwen3:8b-q4", aliases, "")
	if err != nil {
		t.Fatalf("Expand unexpected error: %v", err)
	}
	if got.Ref.Quant != "Q4_K_M" {
		t.Errorf("Ref.Quant = %q, want normalized %q", got.Ref.Quant, "Q4_K_M")
	}
}

func TestExpandMultiHop(t *testing.T) {
	t.Parallel()
	aliases := map[string]config.AliasEntry{
		"a": {HFRef: "hf:b"},
		"b": {HFRef: "hf:c", Quant: "q4_k_m"},
		"c": {HFRef: "hf:Z/Llama-3-8B-GGUF"},
	}
	got, err := Expand("a", aliases, "")
	if err != nil {
		t.Fatalf("Expand unexpected error: %v", err)
	}
	want := Ref{Org: "Z", Repo: "Llama-3-8B-GGUF", Quant: "Q4_K_M", Rev: "main"}
	if got.Ref != want {
		t.Errorf("Ref = %+v, want %+v", got.Ref, want)
	}
	wantChain := []string{"a", "b", "c"}
	if strings.Join(got.Chain, ",") != strings.Join(wantChain, ",") {
		t.Errorf("Chain = %v, want %v", got.Chain, wantChain)
	}
	if got.InputSpelling != "a" {
		t.Errorf("InputSpelling = %q, want %q", got.InputSpelling, "a")
	}
}

func TestExpandBareNameChainTarget(t *testing.T) {
	t.Parallel()
	// A target that is a bare alias name (no hf: prefix) is a chain hop.
	aliases := map[string]config.AliasEntry{
		"a": {HFRef: "b"},
		"b": {HFRef: "hf:Z/Repo"},
	}
	got, err := Expand("a", aliases, "")
	if err != nil {
		t.Fatalf("Expand unexpected error: %v", err)
	}
	want := Ref{Org: "Z", Repo: "Repo", Rev: "main"}
	if got.Ref != want {
		t.Errorf("Ref = %+v, want %+v", got.Ref, want)
	}
}

func TestExpandAliasCycles(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		aliases map[string]config.AliasEntry
		input   string
	}{
		{
			name: "direct self cycle a -> a",
			aliases: map[string]config.AliasEntry{
				"a": {HFRef: "hf:a"},
			},
			input: "a",
		},
		{
			name: "direct self cycle via bare target",
			aliases: map[string]config.AliasEntry{
				"a": {HFRef: "a"},
			},
			input: "a",
		},
		{
			name: "multi-hop cycle a -> b -> c -> a",
			aliases: map[string]config.AliasEntry{
				"a": {HFRef: "hf:b"},
				"b": {HFRef: "hf:c"},
				"c": {HFRef: "hf:a"},
			},
			input: "a",
		},
		{
			name: "two-hop cycle a -> b -> a",
			aliases: map[string]config.AliasEntry{
				"a": {HFRef: "hf:b"},
				"b": {HFRef: "hf:a"},
			},
			input: "a",
		},
		{
			name: "cycle entered mid-chain",
			aliases: map[string]config.AliasEntry{
				"x": {HFRef: "hf:a"},
				"a": {HFRef: "hf:b"},
				"b": {HFRef: "hf:a"},
			},
			input: "x",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := Expand(tc.input, tc.aliases, "")
			if err == nil {
				t.Fatalf("Expand(%q) succeeded, want ErrAliasCycle", tc.input)
			}
			if !errors.Is(err, ErrAliasCycle) {
				t.Errorf("Expand(%q) error = %v, want ErrAliasCycle", tc.input, err)
			}
		})
	}
}

func TestExpandQuantMerging(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		aliases  map[string]config.AliasEntry
		input    string
		cliQuant string
		wantQ    string
		wantErr  error
	}{
		{
			name:     "CLI quant matches alias quant case-insensitively",
			aliases:  map[string]config.AliasEntry{"q": {HFRef: "hf:o/r", Quant: "q4_k_m"}},
			input:    "q",
			cliQuant: "Q4_K_M",
			wantQ:    "Q4_K_M",
		},
		{
			name:     "CLI quant matches reference quant case-insensitively",
			aliases:  nil,
			input:    "hf:o/r:Q4_K_M",
			cliQuant: "q4_k_m",
			wantQ:    "Q4_K_M",
		},
		{
			name:     "CLI quant fills an unset quant",
			aliases:  nil,
			input:    "hf:o/r",
			cliQuant: "q8_0",
			wantQ:    "Q8_0",
		},
		{
			name:     "CLI quant matches alias ref quant",
			aliases:  map[string]config.AliasEntry{"q": {HFRef: "hf:o/r:Q8_0"}},
			input:    "q",
			cliQuant: "q8_0",
			wantQ:    "Q8_0",
		},
		{
			name:     "conflicting CLI quant vs alias quant",
			aliases:  map[string]config.AliasEntry{"q": {HFRef: "hf:o/r", Quant: "q4_k_m"}},
			input:    "q",
			cliQuant: "Q8_0",
			wantErr:  ErrConflictingQuant,
		},
		{
			name:    "conflicting CLI quant vs reference quant",
			aliases: nil,
			input:   "hf:o/r:Q4_K_M",
			// differing only in case must still merge; differing in name conflicts
			cliQuant: "q8_0",
			wantErr:  ErrConflictingQuant,
		},
		{
			name:    "conflicting alias quant vs its own reference quant",
			aliases: map[string]config.AliasEntry{"q": {HFRef: "hf:o/r:Q8_0", Quant: "q4_k_m"}},
			input:   "q",
			wantErr: ErrConflictingQuant,
		},
		{
			name:    "conflicting multi-hop quants",
			aliases: map[string]config.AliasEntry{"a": {HFRef: "hf:b", Quant: "q4_k_m"}, "b": {HFRef: "hf:o/r", Quant: "q8_0"}},
			input:   "a",
			wantErr: ErrConflictingQuant,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := Expand(tc.input, tc.aliases, tc.cliQuant)
			if tc.wantErr != nil {
				if err == nil {
					t.Fatalf("Expand(%q, cli=%q) succeeded, want %v", tc.input, tc.cliQuant, tc.wantErr)
				}
				if !errors.Is(err, tc.wantErr) {
					t.Errorf("Expand(%q, cli=%q) error = %v, want %v", tc.input, tc.cliQuant, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Expand(%q, cli=%q) unexpected error: %v", tc.input, tc.cliQuant, err)
			}
			if got.Ref.Quant != tc.wantQ {
				t.Errorf("Expand(%q, cli=%q) Ref.Quant = %q, want %q", tc.input, tc.cliQuant, got.Ref.Quant, tc.wantQ)
			}
		})
	}
}

func TestExpandUnknownAlias(t *testing.T) {
	t.Parallel()
	aliases := map[string]config.AliasEntry{
		"qwen3:8b": {HFRef: "hf:Qwen/Qwen3-8B-GGUF"},
	}
	for _, input := range []string{"nope", "qwen3:9b", "hf-ish-name"} {
		_, err := Expand(input, aliases, "")
		if err == nil {
			t.Fatalf("Expand(%q) succeeded, want ErrUnknownAlias", input)
		}
		if !errors.Is(err, ErrUnknownAlias) {
			t.Errorf("Expand(%q) error = %v, want ErrUnknownAlias", input, err)
		}
	}
}

func TestExpandNilAliases(t *testing.T) {
	t.Parallel()
	// With a nil alias table, hf: references still resolve.
	got, err := Expand("hf:o/r", nil, "")
	if err != nil {
		t.Fatalf("Expand unexpected error: %v", err)
	}
	if got.Ref.Org != "o" || got.Ref.Repo != "r" {
		t.Errorf("Ref = %+v, want o/r", got.Ref)
	}
	_, err = Expand("anything", nil, "")
	if !errors.Is(err, ErrUnknownAlias) {
		t.Errorf("Expand with nil aliases error = %v, want ErrUnknownAlias", err)
	}
}

func TestExpandAliasTargetNotAliasNotRef(t *testing.T) {
	t.Parallel()
	// A bare-name target that is not a known alias is an error.
	aliases := map[string]config.AliasEntry{
		"a": {HFRef: "nope"},
	}
	_, err := Expand("a", aliases, "")
	if !errors.Is(err, ErrUnknownAlias) {
		t.Errorf("Expand error = %v, want ErrUnknownAlias", err)
	}
}

func TestExpandInvalidReferenceAfterAlias(t *testing.T) {
	t.Parallel()
	// The alias target must still be a well-formed hf: reference.
	aliases := map[string]config.AliasEntry{
		"bad": {HFRef: "hf:not-valid"},
	}
	_, err := Expand("bad", aliases, "")
	if err == nil {
		t.Fatal("Expand succeeded, want error")
	}
	if !errors.Is(err, ErrInvalidRef) {
		t.Errorf("Expand error = %v, want ErrInvalidRef", err)
	}
}
