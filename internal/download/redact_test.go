package download

import (
	"strings"
	"testing"
)

func TestRedactURL(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "strips signed query string",
			in:   "https://cdn.example/obj?X-Amz-Signature=SECRET",
			want: "https://cdn.example/obj",
		},
		{
			name: "strips fragment",
			in:   "https://cdn.example/obj#section",
			want: "https://cdn.example/obj",
		},
		{
			name: "strips userinfo",
			in:   "https://user:pass@cdn.example/obj",
			want: "https://cdn.example/obj",
		},
		{
			name: "strips userinfo, query and fragment together",
			in:   "https://user:pass@cdn.example/obj?X-Amz-Signature=SECRET&X-Amz-Expires=9#frag",
			want: "https://cdn.example/obj",
		},
		{
			name: "keeps port and path",
			in:   "https://cdn.example:8443/a/b.bin?token=SECRET",
			want: "https://cdn.example:8443/a/b.bin",
		},
		{
			name: "plain URL unchanged",
			in:   "https://huggingface.co/org/repo/resolve/commit/model.gguf",
			want: "https://huggingface.co/org/repo/resolve/commit/model.gguf",
		},
		{
			name: "http URL with token query",
			in:   "http://127.0.0.1:8080/file?access_token=SUPERSECRET",
			want: "http://127.0.0.1:8080/file",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := RedactURL(tc.in)
			if got != tc.want {
				t.Errorf("RedactURL(%q) = %q, want %q", tc.in, got, tc.want)
			}
			if strings.Contains(got, "SECRET") {
				t.Errorf("RedactURL(%q) leaked a secret: %q", tc.in, got)
			}
		})
	}
}

func TestRedactURLUnparseable(t *testing.T) {
	t.Parallel()
	// An unparseable URL is never echoed back (it may carry credentials).
	got := RedactURL("https://cdn.example/\x7fobj?sig=SECRET")
	if got != "<unparseable URL>" {
		t.Errorf("RedactURL(unparseable) = %q, want %q", got, "<unparseable URL>")
	}
	if strings.Contains(got, "SECRET") {
		t.Errorf("RedactURL leaked a secret: %q", got)
	}
}
