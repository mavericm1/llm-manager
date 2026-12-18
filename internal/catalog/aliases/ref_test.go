package aliases

import (
	"errors"
	"strings"
	"testing"
)

func TestParseRefValid(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		input string
		want  Ref
	}{
		{
			name:  "org/repo only defaults rev to main",
			input: "hf:Qwen/Qwen3-8B-GGUF",
			want:  Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Rev: "main"},
		},
		{
			name:  "org/repo with quant normalizes case",
			input: "hf:Qwen/Qwen3-8B-GGUF:Q4_K_M",
			want:  Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Quant: "Q4_K_M", Rev: "main"},
		},
		{
			name:  "lowercase quant is normalized",
			input: "hf:Qwen/Qwen3-8B-GGUF:q4_k_m",
			want:  Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Quant: "Q4_K_M", Rev: "main"},
		},
		{
			name:  "quant with rev",
			input: "hf:Qwen/Qwen3-8B-GGUF:q4_k_m@main",
			want:  Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Quant: "Q4_K_M", Rev: "main"},
		},
		{
			name:  "rev only",
			input: "hf:Qwen/Qwen3-8B-GGUF@v1.0.0",
			want:  Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Rev: "v1.0.0"},
		},
		{
			name:  "rev may be a 40-hex commit",
			input: "hf:Qwen/Qwen3-8B-GGUF@0123456789abcdef0123456789abcdef01234567",
			want:  Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Rev: "0123456789abcdef0123456789abcdef01234567"},
		},
		{
			name:  "rev may contain slashes (git refs)",
			input: "hf:Qwen/Qwen3-8B-GGUF@refs/heads/main",
			want:  Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Rev: "refs/heads/main"},
		},
		{
			name:  "dots are allowed inside org/repo segments",
			input: "hf:TheBloke/Mistral-7B-Instruct-v0.1-GGUF:IQ4_XS@stable",
			want:  Ref{Org: "TheBloke", Repo: "Mistral-7B-Instruct-v0.1-GGUF", Quant: "IQ4_XS", Rev: "stable"},
		},
		{
			name:  "quant may contain underscores and digits",
			input: "hf:o/r:Q2_K_S@dev",
			want:  Ref{Org: "o", Repo: "r", Quant: "Q2_K_S", Rev: "dev"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := ParseRef(tc.input)
			if err != nil {
				t.Fatalf("ParseRef(%q) unexpected error: %v", tc.input, err)
			}
			if got != tc.want {
				t.Errorf("ParseRef(%q) = %+v, want %+v", tc.input, got, tc.want)
			}
		})
	}
}

func TestParseRefInvalid(t *testing.T) {
	t.Parallel()
	invalid := []string{
		"",
		"Qwen/Qwen3-8B-GGUF",           // missing hf: prefix
		"hf:",                          // empty remainder
		"hf:Qwen",                      // no slash
		"hf:Qwen/",                     // empty repo
		"hf:/Qwen3-8B-GGUF",            // empty org
		"hf:Qwen/Qwen3/extra",          // extra slash
		"hf:Qwen//Qwen3",               // empty segment
		"hf:../etc",                    // traversal as org
		"hf:org/..",                    // traversal as repo
		"hf:org/.",                     // dot as repo
		"hf:or g/repo",                 // whitespace in org
		"hf:org/re po",                 // whitespace in repo
		"hf:org/repo@main extra",       // whitespace in rev
		"hf:org/re po@main",            // whitespace in repo with rev
		"hf:org/repo@ma in",            // whitespace in rev with space
		"hf:org/repo:Q4 K_M",           // whitespace in quant
		"hf:org\x00/repo",              // NUL in org
		"hf:org/re po\x00",             // NUL in repo
		"hf:org/repo@ma in\x00",        // NUL in rev
		"hf:org\\repo",                 // backslash, no slash
		"hf:org/re po\\x",              // backslash in repo
		"hf:org/repo@",                 // empty rev
		"hf:org/repo@..",               // traversal rev
		"hf:org/repo@../x",             // traversal rev segment
		"hf:org/repo@./x",              // dot rev segment
		"hf:org/repo@refs/heads/",      // empty rev segment
		"hf:org/repo@refs//heads",      // empty rev segment (double slash)
		"hf:org/repo:",                 // empty quant
		"hf:org/repo:Q4_K_M:",          // colon inside quant
		"hf:org/repo:Q4_K_M@rev:extra", // colon inside rev
		"hf:org/repo@rev@other",        // double @ (second @ ends up in rev)
		"hf:org/repo:q:Q4_K_M",         // double : (second : ends up in quant)
		"hf:org/repo\t",                // tab in repo
		"hf:org/repo\n",                // newline in repo
		"hf:org/re po@main",            // space in repo
	}
	for _, input := range invalid {
		t.Run(strings.ReplaceAll(input, "\x00", "<NUL>"), func(t *testing.T) {
			t.Parallel()
			got, err := ParseRef(input)
			if err == nil {
				t.Fatalf("ParseRef(%q) = %+v, want error", input, got)
			}
			if !errors.Is(err, ErrInvalidRef) {
				t.Errorf("ParseRef(%q) error = %v, want ErrInvalidRef", input, err)
			}
		})
	}
}

func TestRefString(t *testing.T) {
	t.Parallel()
	tests := []struct {
		ref  Ref
		want string
	}{
		{Ref{Org: "o", Repo: "r", Rev: "main"}, "hf:o/r@main"},
		{Ref{Org: "o", Repo: "r", Quant: "Q4_K_M", Rev: "main"}, "hf:o/r:Q4_K_M@main"},
		{Ref{Org: "Qwen", Repo: "Qwen3-8B-GGUF", Rev: "v1"}, "hf:Qwen/Qwen3-8B-GGUF@v1"},
		// Empty Rev renders with the default revision.
		{Ref{Org: "o", Repo: "r"}, "hf:o/r@main"},
	}
	for _, tc := range tests {
		if got := tc.ref.String(); got != tc.want {
			t.Errorf("Ref%+v.String() = %q, want %q", tc.ref, got, tc.want)
		}
	}
}

func TestParseRefStringRoundTrip(t *testing.T) {
	t.Parallel()
	inputs := []string{
		"hf:Qwen/Qwen3-8B-GGUF",
		"hf:Qwen/Qwen3-8B-GGUF:Q4_K_M",
		"hf:Qwen/Qwen3-8B-GGUF:Q4_K_M@main",
		"hf:o/r@refs/heads/main",
	}
	for _, input := range inputs {
		ref, err := ParseRef(input)
		if err != nil {
			t.Fatalf("ParseRef(%q): %v", input, err)
		}
		got := ref.String()
		// Re-parsing the canonical form yields the identical Ref.
		ref2, err := ParseRef(got)
		if err != nil {
			t.Fatalf("ParseRef(%q) re-parse: %v", got, err)
		}
		if ref2 != ref {
			t.Errorf("round trip of %q: %+v != %+v", got, ref2, ref)
		}
	}
}

func TestNormalizeQuant(t *testing.T) {
	t.Parallel()
	tests := []struct {
		in, want string
	}{
		{"q4_k_m", "Q4_K_M"},
		{"Q4_K_M", "Q4_K_M"},
		{"Q4_K", "Q4_K"},
		{"iq4_xs", "IQ4_XS"},
		{"f16", "F16"},
		{"", ""},
	}
	for _, tc := range tests {
		if got := NormalizeQuant(tc.in); got != tc.want {
			t.Errorf("NormalizeQuant(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestIsCommitSHA(t *testing.T) {
	t.Parallel()
	valid := []string{
		"0123456789abcdef0123456789abcdef01234567",
		"ffffffffffffffffffffffffffffffffffffffff",
		"0000000000000000000000000000000000000000",
	}
	for _, s := range valid {
		if !IsCommitSHA(s) {
			t.Errorf("IsCommitSHA(%q) = false, want true", s)
		}
	}
	invalid := []string{
		"",
		"main",
		"0123456789abcdef0123456789abcdef0123456",          // 39 chars
		"0123456789abcdef0123456789abcdef012345678",        // 41 chars
		"0123456789ABCDEF0123456789abcdef01234567",         // uppercase
		"0123456789abcdef0123456789abcdef0123456g",         // non-hex
		"64hex0123456789abcdef0123456789abcdef0123456789a", // 64 chars (SHA-256, not a commit)
	}
	for _, s := range invalid {
		if IsCommitSHA(s) {
			t.Errorf("IsCommitSHA(%q) = true, want false", s)
		}
	}
}
