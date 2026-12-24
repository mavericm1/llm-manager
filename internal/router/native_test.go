package router

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func nativeEntry(t *testing.T, id string, apis NativeAPIs) CatalogEntry {
	t.Helper()
	w := newTestWorkload(t, id, id)
	a := fake.NewAdapter(fake.AdapterConfig{})
	return CatalogEntry{PublicID: id, Workload: w, Capabilities: a.Capabilities(w.Engine), Adapter: a, NativeAPIs: apis, Provisioned: true}
}

// Keep the fake loader's supervision and lifecycle, substituting only its
// HTTP endpoint so the test can inspect the exact wire representation.
type nativeLoader struct {
	adapters.WorkloadLoader
	endpoint string
}
type nativeHandle struct {
	adapters.ProcessHandle
	endpoint string
}

func (h nativeHandle) Endpoint() string { return h.endpoint }
func (l nativeLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	h, err := l.WorkloadLoader.Start(ctx, w)
	if err != nil {
		return nil, err
	}
	return nativeHandle{ProcessHandle: h, endpoint: l.endpoint}, nil
}

func nativePost(t *testing.T, srv *httptest.Server, path, body string, headers http.Header) (int, string) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, srv.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	for k, values := range headers {
		for _, v := range values {
			req.Header.Add(k, v)
		}
	}
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, string(b)
}

func TestNativeForwarding(t *testing.T) {
	t.Parallel()
	const structured = `{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,QUJD"}]},{"type":"function_call_output","call_id":"c","output":"ok"}],
 "m\u006fdel" : "public", "tools":[{"type":"function","name":"lookup"}],"reasoning":{"effort":"low"},"store":true,"previous_response_id":"r","future":{"model":"public","n":9007199254740993,"text":"\\\u0041\"\/"}}`
	const messages = `{"model":"public","system":"test","messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"test"},{"type":"tool_use","id":"c","name":"lookup","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":"ok"},{"type":"image","source":{"type":"base64","data":"QUJD","media_type":"image/png"}}]}],"tools":[{"name":"lookup","input_schema":{"type":"object"}}],"max_tokens":20,"thinking":{"type":"adaptive"},"future":1.2300e+14}`
	for _, tc := range []struct {
		name, path     string
		api            NativeAPIs
		request, reply string
		status         int
		key            bool
	}{
		{"structured", "/v1/responses", Responses, structured, `{"id":"r","output":[{"type":"reasoning"},{"type":"function_call","name":"lookup"}],"status":"completed","usage":{"input_tokens":9}}`, 200, false},
		{"string", "/v1/responses", Responses, `{"model":"public","input":"hello"}`, `{"output":[],"id":"id"}`, 200, false},
		{"messages", "/v1/messages", Messages, messages, `{"type":"message","content":[{"type":"tool_use"}],"stop_reason":"tool_use"}`, 200, true},
		{"count", "/v1/messages/count_tokens", CountTokens, messages, `{ "input_tokens" : 8349 }`, 200, true},
		{"bearer", "/v1/messages", Messages, messages, `{"type":"error","error":{"type":"invalid_request_error","message":"engine validation"}}`, 422, false},
		{"upstreamError", "/v1/responses", Responses, structured, `{"error":{"type":"bad_input","message":"engine validation"}}`, 400, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const q = "?beta=true&field=a%2Bb&field=b"
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != "POST" || r.RequestURI != tc.path+q {
					t.Errorf("unexpected upstream route %s %s", r.Method, r.RequestURI)
				}
				if r.Header.Get("Content-Type") != "application/json; charset=utf-8" || r.Header.Get("Accept") != "application/json" {
					t.Error("lost content negotiation headers")
				}
				for _, k := range []string{"Authorization", "X-Api-Key", "Cookie", "Proxy-Authorization", "X-Forwarded-Host", "X-Original-URL", "X-HTTP-Method-Override", "X-Unrecognized"} {
					if r.Header.Get(k) != "" {
						t.Errorf("unexpected upstream header %s", k)
					}
				}
				if tc.api != Responses {
					if r.Header.Get("Anthropic-Version") != "2023-06-01" || !slices.Equal(r.Header.Values("Anthropic-Beta"), []string{"one", "two"}) {
						t.Error("lost Anthropic protocol headers")
					}
				} else if r.Header.Get("Anthropic-Version") != "" || r.Header.Get("Anthropic-Beta") != "" {
					t.Error("Anthropic headers sent on Responses")
				}
				data, err := io.ReadAll(r.Body)
				want := strings.Replace(tc.request, `"public"`, `"public.gguf"`, 1)
				if err != nil || string(data) != want || r.ContentLength != int64(len(want)) {
					t.Errorf("body changed beyond model ID: %s, length %d, error %v", data, r.ContentLength, err)
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.reply)
			}))
			t.Cleanup(upstream.Close)
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
			_, srv := testRouter(t, Config{APIKey: "local"}, nativeLoader{loader, upstream.URL}, nativeEntry(t, "public", tc.api))
			headers := http.Header{
				"Accept": {"application/json"}, "Anthropic-Version": {"2023-06-01"}, "Anthropic-Beta": {"one", "two"},
				"Cookie": {"session=private"}, "Proxy-Authorization": {"Basic example"}, "X-Forwarded-Host": {"invalid"}, "X-Original-URL": {"/admin"}, "X-HTTP-Method-Override": {"DELETE"}, "X-Unrecognized": {"test"},
			}
			if tc.key {
				headers.Set("X-Api-Key", "local")
			} else {
				headers.Set("Authorization", "Bearer local")
			}
			status, body := nativePost(t, srv, tc.path+q, tc.request, headers)
			if status != tc.status || body != tc.reply {
				t.Fatalf("upstream reply changed: %d %q", status, body)
			}
			if loader.startCount() != 1 {
				t.Fatalf("starts = %d, want 1", loader.startCount())
			}
		})
	}
}

func TestNativeAuthRejections(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, srv := testRouter(t, Config{APIKey: "local", Host: "0.0.0.0"}, loader, nativeEntry(t, "public", AllNativeAPIs))
	for _, path := range []string{"/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/chat/completions"} {
		t.Run(path, func(t *testing.T) {
			anthropic := strings.HasPrefix(path, "/v1/messages")
			cases := []http.Header{
				nil, {"X-Api-Key": {"bad"}}, {"Authorization": {"Basic local"}}, {"Authorization": {"Bearer invalid"}},
				{"X-Api-Key": {"local"}, "Authorization": {"Bearer invalid"}},
				{"X-Api-Key": {"invalid"}, "Authorization": {"Bearer local"}},
				{"X-Api-Key": {"local"}, "Authorization": {"Bearer local"}},
				{"X-Api-Key": {"local", "local"}}, {"Authorization": {"Bearer local", "Bearer local"}},
				{"X-Api-Key": {"local,local"}}, {"Authorization": {"Bearer local, Bearer local"}},
			}
			if !anthropic {
				cases = append(cases, http.Header{"X-Api-Key": {"local"}})
			}
			for i, headers := range cases {
				status, body := nativePost(t, srv, path, `{"model":"public"}`, headers)
				if status != 401 || strings.Contains(body, "local") {
					t.Fatalf("case %d expected safe 401, got %d", i, status)
				}
				checkNativeError(t, body, anthropic, errTypeAuth)
			}
		})
	}
	if loader.startCount() != 0 {
		t.Fatal("unauthorized request started an engine")
	}
}

func checkNativeError(t *testing.T, body string, anthropic bool, kind string) {
	t.Helper()
	var envelope struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(body), &envelope); err != nil || envelope.Error.Type != kind || envelope.Error.Message == "" || (envelope.Type == "error") != anthropic {
		t.Fatalf("wrong error envelope, expected %s: %s", kind, body)
	}
}

func TestNativeBeforeAdmission(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	missing := nativeEntry(t, "missing", AllNativeAPIs)
	missing.Provisioned = false
	missing.ProvisionError = "failed to load /private/unavailable"
	rt, srv := testRouter(t, Config{MaxRequestBodyBytes: 128}, loader,
		nativeEntry(t, "public", AllNativeAPIs), nativeEntry(t, "messages", Messages), nativeEntry(t, "count", CountTokens), missing)
	for _, tc := range []struct {
		path, request string
		status        int
		kind          string
	}{
		{"/v1/messages", `{"model":"public"} garbage`, 400, errTypeInvalidRequest},
		{"/v1/messages", `{"model":"public","m\u006fdel":"other"}`, 400, errTypeInvalidRequest},
		{"/v1/messages", `{"model":null}`, 400, errTypeInvalidRequest},
		{"/v1/messages", `{"model":"unknown"}`, 404, "not_found_error"},
		{"/v1/messages", `{"model":"missing"}`, 503, "overloaded_error"},
		{"/v1/chat/completions", `{"model":"missing"}`, 503, errTypeServer},
		{"/v1/messages", `{"model":"count"}`, 400, errTypeInvalidRequest},
		{"/v1/messages/count_tokens", `{"model":"messages"}`, 400, errTypeInvalidRequest},
		{"/v1/messages/count_tokens", strings.Repeat("x", 129), 413, "request_too_large"},
		{"/v1/messages/count_tokens", `{"messages":[{"model":"public"}]}`, 400, errTypeInvalidRequest},
		{"/v1/responses", `{"model":"public","model":"other"}`, 400, errTypeInvalidRequest},
		{"/v1/responses", `{"model":"messages"}`, 400, errTypeInvalidRequest},
		{"/v1/responses", `{"model":"missing"}`, 503, errTypeServer},
		{"/v1/responses", `{"model":"unknown"}`, 404, errTypeInvalidRequest},
		{"/v1/responses", `{}`, 400, errTypeInvalidRequest},
		{"/v1/responses/id/cancel", `{"model":"public"}`, 404, errTypeInvalidRequest},
	} {
		status, body := nativePost(t, srv, tc.path, tc.request, nil)
		if status != tc.status || strings.Contains(body, "/private") {
			t.Fatalf("%s: got %d %s, want safe %d", tc.path, status, body, tc.status)
		}
		checkNativeError(t, body, strings.HasPrefix(tc.path, "/v1/messages"), tc.kind)
		if tc.path == "/v1/responses" && tc.request == `{"model":"messages"}` {
			detail := decodeError(t, []byte(body)).Error
			if detail.Code == nil || *detail.Code != "unsupported_endpoint" || detail.Param == nil || *detail.Param != "model" {
				t.Fatalf("wrong capability error: %s", body)
			}
		}
	}
	if loader.startCount() != 0 || rt.limiter.Reserved() != 0 {
		t.Fatalf("rejected requests: starts=%d, retained body bytes=%d", loader.startCount(), rt.limiter.Reserved())
	}
}

func TestNativeModelDiscovery(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, srv := testRouter(t, Config{}, loader, nativeEntry(t, "public", Responses|Messages))
	for _, path := range []string{"/v1/models", "/v1/models/public"} {
		resp, err := srv.Client().Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil || resp.StatusCode != 200 {
			t.Fatalf("%s: %v, status %d", path, err, resp.StatusCode)
		}
		var entry modelEntryJSON
		if path == "/v1/models" {
			var list modelsResponseJSON
			if err := json.Unmarshal(data, &list); err != nil || len(list.Data) != 1 {
				t.Fatalf("invalid model list: %s", data)
			}
			entry = list.Data[0]
		} else if err := json.Unmarshal(data, &entry); err != nil {
			t.Fatal(err)
		}
		for _, slug := range []string{"completion", "responses", "anthropic_messages"} {
			if !slices.Contains(entry.Capabilities, slug) {
				t.Errorf("%s missing %s: %s", path, slug, data)
			}
		}
		for _, endpoint := range []string{"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"} {
			if !slices.Contains(entry.Endpoints, endpoint) {
				t.Errorf("%s missing %s: %s", path, endpoint, data)
			}
		}
		if slices.Contains(entry.Capabilities, "anthropic_count_tokens") || slices.Contains(entry.Endpoints, "/v1/messages/count_tokens") {
			t.Errorf("advertised unsupported count_tokens: %s", data)
		}
	}
	if loader.startCount() != 0 {
		t.Fatal("discovery started an engine")
	}
}

func TestNativeRejectionPreservesIdleResident(t *testing.T) {
	t.Parallel()
	const body = `{ "model" : "resident", "input": "abc", "future":1.000e+03 }`
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil || string(b) != body {
			t.Errorf("untranslated body changed: %q, %v", b, err)
		}
		w.Header().Set("Set-Cookie", "private=value")
		w.Header().Set("Location", "http://127.0.0.1/private")
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(upstream.Close)
	l, _ := newRecordingLoader(t, fake.LoaderConfig{})
	resident := nativeEntry(t, "resident", Responses)
	resident.Adapter = echoAdapter{Adapter: fake.NewAdapter(fake.AdapterConfig{})}
	rt, srv := testRouter(t, Config{MaxLoaded: 1, MinResidency: time.Nanosecond}, nativeLoader{l, upstream.URL}, resident, nativeEntry(t, "other", Messages))
	resp := postJSON(t, srv, "/v1/responses", body)
	_ = resp.Body.Close()
	if resp.StatusCode != 200 || resp.Header.Get("Set-Cookie") != "" || resp.Header.Get("Location") != "" {
		t.Fatalf("unexpected proxy response %d or unsafe headers", resp.StatusCode)
	}
	waitMetrics(t, rt, "resident idle", func(s MetricsSnapshot) bool { return s.ActiveResidents == 1 && s.InFlightRequests == 0 })
	if status, _ := nativePost(t, srv, "/v1/messages/count_tokens", `{"model":"other"}`, nil); status != 400 {
		t.Fatalf("count status %d", status)
	}
	if s := rt.MetricsSnapshot(); s.ActiveResidents != 1 || s.EvictionsTotal != 0 || l.startCount() != 1 {
		t.Fatalf("unsupported request disturbed resident: %+v", s)
	}
}

func TestDiscoveryMatchesAdmissionForEmbeddingWorkloads(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	generation := nativeEntry(t, "generate", AllNativeAPIs)
	embedding := nativeEntry(t, "embed", AllNativeAPIs)
	embedding.Workload.Options.Embeddings = true
	embedding.Capabilities.Endpoints = []adapters.Endpoint{adapters.EndpointChatCompletions, adapters.EndpointCompletions, adapters.EndpointEmbeddings}
	rt, srv := testRouter(t, Config{}, loader, generation, embedding)
	listing := rt.modelEntryJSONFor(embedding, 0)
	if !slices.Equal(listing.Endpoints, []string{"/v1/embeddings"}) || !slices.Equal(listing.Capabilities, []string{"embeddings"}) || len(listing.Architecture.OutputModalities) != 0 {
		t.Fatalf("embedding-only listing: %+v, architecture %+v", listing, listing.Architecture)
	}
	for _, path := range []string{"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"} {
		if status, _ := nativePost(t, srv, path, `{"model":"embed"}`, nil); status != 400 {
			t.Fatalf("%s on embedding workload returned %d", path, status)
		}
	}
	if status, _ := nativePost(t, srv, "/v1/embeddings", `{"model":"generate"}`, nil); status != 400 {
		t.Fatalf("embeddings on generation workload returned %d", status)
	}
	if loader.startCount() != 0 {
		t.Fatal("incompatible request started an engine")
	}
	if status, body := nativePost(t, srv, "/v1/embeddings", `{"model":"embed","input":"hello"}`, nil); status != 200 {
		t.Fatalf("embedding request returned %d: %s", status, body)
	}
}

func TestNativeOptionalAuthRejectsMalformedHeaders(t *testing.T) {
	t.Parallel()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, srv := testRouter(t, Config{}, loader, nativeEntry(t, "x", AllNativeAPIs))
	for _, header := range []http.Header{
		{"Authorization": {"Basic example"}}, {"Authorization": {"Bearer key,other"}}, {"X-Api-Key": {"a,b"}}, {"X-Api-Key": {""}},
	} {
		status, body := nativePost(t, srv, "/v1/messages", `{"model":"x"}`, header)
		if status != 401 {
			t.Fatalf("malformed credential returned %d", status)
		}
		checkNativeError(t, body, true, "authentication_error")
	}
	if loader.startCount() != 0 {
		t.Fatal("malformed headers caused a cold load")
	}
}
