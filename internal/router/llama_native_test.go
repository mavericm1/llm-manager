package router

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func TestLlamaCompletionValidation(t *testing.T) {
	const complete = `{"model":"coder","prompt":"hello","stream":true,"n_predict":24,"temperature":0.5,"seed":-1,"cache_prompt":true,"stop":["\n"]}`
	const infill = `{"model":"coder","input_prefix":"def f():","input_suffix":"","n_predict":1}`
	for _, tc := range []struct {
		body, query             string
		infill, valid, autoload bool
	}{
		{complete, "", false, true, true},
		{strings.Replace(complete, "-1", "4294967295", 1), "", false, true, true},
		{complete, "?autoload=0", false, true, false},
		{infill, "?autoload=false", true, true, false},
		{infill, "?autoload=1", true, true, true},
		{infill, "?autoload=true", true, true, true},
		{`{"model":"coder","input_prefix":"x","input_suffix":"","input_extra":[{"text":"x","filename":"main.go"}]}`, "", true, true, true},
		{`{"model":"coder","input_prefix":"x","input_suffix":"","input_extra":[{"url":"file:///private"}]}`, "", true, false, false},
		{complete, "?autoload=true&autoload=false", false, false, false},
		{complete, "?autoload=bad", false, false, false},
		{complete, "?model=elsewhere", false, false, false},
		{infill, "", false, false, false},
		{complete, "", true, false, false},
		{`{"model":"coder","input_prefix":"value"}`, "", true, false, false},
		{`{"model":"coder","input_prefix":"x","input_suffix":null}`, "", true, false, false},
		{`{"model":"coder","prompt":"hi","pr\u006fmpt":"bye"}`, "", false, false, false},
		{`{"model":"coder","prompt":"hi","n_predict":1.5}`, "", false, false, false},
		{`{"model":"coder","prompt":"hi","stream":"true"}`, "", false, false, false},
		{`{"model":"coder","prompt":"hi","stop":[null]}`, "", false, false, false},
		{`{"model":"coder","prompt":"hi","n_cmpl":1000000}`, "", false, false, false},
		{`{"model":"coder","prompt":"hi","lora":[{"path":"file:///tmp/a"}]}`, "", false, false, false},
		{`{"model":"coder","prompt":{"image_url":"https://example.com"}}`, "", false, false, false},
	} {
		r := httptest.NewRequest("POST", "/completion"+tc.query, nil)
		r.Header.Set("Content-Type", "application/json; charset=utf-8")
		autoload, err := validateLlamaCompletion(r, []byte(tc.body), tc.infill)
		if (err == nil) != tc.valid || tc.valid && autoload != tc.autoload {
			t.Errorf("%s %s: autoload %t, err %v", tc.query, tc.body, autoload, err)
		}
	}
	for _, hd := range []http.Header{
		{"Content-Type": {"text/plain"}},
		{"Content-Type": {"application/json", "text/plain"}},
		{"Content-Type": {"application/json"}, "Content-Encoding": {"gzip"}},
	} {
		r := httptest.NewRequest("POST", "/completion", nil)
		r.Header = hd
		if _, err := validateLlamaCompletion(r, []byte(complete), false); err == nil {
			t.Errorf("invalid headers accepted: %v", hd)
		}
	}
}

func TestLlamaNativeAdmission(t *testing.T) {
	const prompt = `{"model":"coder","prompt":"hello","n_predict":3}`
	const infill = `{"model":"coder","input_prefix":"a","input_suffix":"b","stream":true}`
	const sse = "data: {\"content\":\"x\",\"stop\":false}\n\ndata: {\"model\":\"coder\",\"stop\":true}\n\n"
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil || r.Header.Get("Authorization") != "" {
			t.Errorf("unsafe forwarding: %v", err)
		}
		switch r.URL.Path {
		case "/completion":
			if string(body) != prompt {
				t.Errorf("unexpected completion: %s", body)
			}
			_, _ = io.WriteString(w, `{"content":"hi","model":"coder","stop":true}`)
		case "/infill":
			if string(body) != infill {
				t.Errorf("unexpected infill: %s", body)
			}
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, sse)
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
		}
	}))
	defer upstream.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	coder := nativeEntry(t, "coder", LlamaCompletion|LlamaInfill)
	alias := coder
	alias.PublicID, alias.Workload.PublicModelID = "other", "other"
	_, srv := testRouter(t, Config{APIKey: "secret"}, nativeLoader{loader, upstream.URL}, coder, alias, nativeEntry(t, "plain", LlamaCompletion))
	auth := http.Header{"Authorization": {"Bearer secret"}}
	for _, tc := range []struct {
		path, body string
		headers    http.Header
		want       int
	}{
		{"/completion", prompt, nil, 401},
		{"/infill", strings.Replace(infill, "coder", "plain", 1), auth, 400},
		{"/completion", infill, auth, 400},
		{"/completion?autoload=false", prompt, auth, 503},
	} {
		code, _ := nativePost(t, srv, tc.path, tc.body, tc.headers)
		if code != tc.want {
			t.Errorf("%s: %d", tc.path, code)
		}
	}
	if loader.startCount() != 0 {
		t.Fatal("invalid requests started an engine")
	}
	if code, body := nativePost(t, srv, "/completion", prompt, auth); code != 200 || body != `{"content":"hi","model":"coder","stop":true}` {
		t.Fatalf("completion %d %s", code, body)
	}
	if code, body := nativePost(t, srv, "/infill?autoload=false", infill, auth); code != 200 || body != sse {
		t.Fatalf("infill %d %s", code, body)
	}
	if code, body := nativePost(t, srv, "/completion", strings.Replace(prompt, "coder", "other", 1), auth); code != 409 {
		t.Fatalf("resident alias conflict %d %s", code, body)
	}
	if loader.startCount() != 1 {
		t.Fatal("ready model not reused")
	}
}
