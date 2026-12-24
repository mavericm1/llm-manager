package router

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func TestEndpointNamespace(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, Config{APIKey: "k"}, loader, nativeEntry(t, "org/repo", 0))
	for _, tc := range []struct {
		method, path string
		auth         bool
		status       int
	}{
		{"GET", "/models", true, 200}, {"HEAD", "/models", false, 401}, {"POST", "/models", true, 405},
		{"HEAD", "/v1/models/org/repo", true, 200}, {"GET", "/v1/models/org%2Frepo", true, 200},
		{"GET", "/v1/models/", true, 404}, {"POST", "/v1/models/org/repo", true, 404},
		{"POST", "/rerank", false, 401}, {"POST", "/r%65rank", false, 401}, {"HEAD", "/rerank", false, 405},
		{"POST", "/rerank/", true, 404}, {"GET", "/v1/rerank", false, 401}, {"GET", "/v1/rerank", true, 404},
		{"POST", "/v1%2Frerank", true, 404}, {"POST", "/v1/rerank/", true, 404}, {"GET", "/v1/models/rerank", true, 404},
		{"POST", "/v1/videos", true, 404}, {"GET", "/props", true, 404}, {"GET", "/upstream/a", true, 404},
	} {
		r := httptest.NewRequest(tc.method, tc.path, nil)
		if tc.auth {
			r.Header.Set("Authorization", "Bearer k")
		}
		w := httptest.NewRecorder()
		rt.Handler().ServeHTTP(w, r)
		if w.Code != tc.status {
			t.Errorf("%s %s = %d, want %d", tc.method, tc.path, w.Code, tc.status)
		}
	}
	if loader.startCount() != 0 {
		t.Fatal("namespace probes started engine")
	}
}

func TestRerank(t *testing.T) {
	const payload = `{"model":"rank","query":"fruit","documents":["stone","pear","apple"],"top_n":2,"return_documents":true}`
	paths := []string{"/v1/rerank", "/rerank", "/reranking", "/v1/reranking"}
	calls := make(chan string, 4)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if string(b) != payload || r.Header.Get("Authorization") != "" {
			t.Errorf("unsafe forwarding %s", b)
		}
		calls <- r.RequestURI
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"model":"rank","results":[{"index":2,"relevance_score":0.9},{"index":1,"relevance_score":0.8}]}`)
	}))
	defer upstream.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rank := nativeEntry(t, "rank", Rerank)
	rank.RankingMode = true
	rank.Workload.Options.Embeddings = true
	rt, srv := testRouter(t, Config{}, nativeLoader{loader, upstream.URL}, rank, nativeEntry(t, "chat", Responses))
	listing := rt.modelEntryJSONFor(rank, 0)
	if !slices.Equal(listing.Endpoints, paths) || !slices.Equal(listing.Capabilities, []string{"rerank"}) {
		t.Fatal(listing)
	}
	for _, bad := range []string{
		strings.Replace(payload, "rank", "chat", 1), strings.Replace(payload, "2", "-1", 1),
		strings.Replace(payload, `"pear"`, `{"image":"file:///private"}`, 1),
		strings.Replace(payload, `"stone"`, `null`, 1), strings.Replace(payload, `"query"`, `"texts"`, 1),
		strings.Replace(payload, `"query"`, `"query":{},"query"`, 1), strings.Replace(payload, `"model"`, `"model":"other","model"`, 1),
	} {
		if status, _ := nativePost(t, srv, paths[0], bad, nil); status != 400 {
			t.Errorf("accepted %s: %d", bad, status)
		}
	}
	if loader.startCount() != 0 {
		t.Fatal("bad input started engine")
	}
	for _, path := range paths {
		status, body := nativePost(t, srv, path, payload, http.Header{"Authorization": {"Bearer local"}})
		var out struct {
			Results []struct {
				Index    int
				Score    float64 `json:"relevance_score"`
				Document struct{ Text string }
			}
		}
		if status != 200 || json.Unmarshal([]byte(body), &out) != nil || len(out.Results) != 2 || out.Results[0].Index != 2 || out.Results[0].Score != 0.9 || out.Results[0].Document.Text != "apple" || out.Results[1].Document.Text != "pear" {
			t.Fatalf("%s %d %s", path, status, body)
		}
		if got := <-calls; got != path {
			t.Errorf("upstream %s want %s", got, path)
		}
	}
	if loader.startCount() != 1 {
		t.Fatal("ranker not reused")
	}
}

func TestAudioRoutes(t *testing.T) {
	var upload bytes.Buffer
	form := multipart.NewWriter(&upload)
	_ = form.WriteField("model", "asr")
	part, _ := form.CreateFormFile("file", "sample.wav")
	_, _ = part.Write([]byte{1, 0, 255})
	_ = form.Close()
	const speech = `{"model":"tts","input":"test","voice":"af_heart","response_format":"wav","stream_format":"audio"}`
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if r.URL.Path == "/v1/audio/transcriptions" {
			if !bytes.Equal(b, upload.Bytes()) || r.Header.Get("Content-Type") != form.FormDataContentType() {
				t.Error("changed multipart")
			}
			_, _ = io.WriteString(w, `{"text":"ok"}`)
			return
		}
		if r.URL.Path != "/v1/audio/speech" || string(b) != speech {
			t.Errorf("unexpected %s %s", r.URL, b)
		}
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = w.Write([]byte{0, 255})
		w.(http.Flusher).Flush()
		_, _ = w.Write([]byte{1})
	}))
	defer upstream.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, srv := testRouter(t, Config{MaxLoaded: 2, MaxRequestBodyBytes: 1024}, nativeLoader{loader, upstream.URL}, nativeEntry(t, "asr", Transcription), nativeEntry(t, "tts", Speech))
	for _, tc := range []struct {
		body string
		want int
	}{
		{strings.Repeat("x", 1025), 413},
		{strings.Replace(upload.String(), "sample.wav", "../../private.wav", 1), 400},
		{strings.Replace(upload.String(), "sample.wav", "..", 1), 400},
		{strings.Replace(upload.String(), "Content-Type:", "Content-Encoding: gzip\r\nContent-Type:", 1), 400},
		{"preamble\r\n" + upload.String(), 400}, {upload.String() + "junk", 400},
		{strings.Replace(upload.String(), "name=\"file\"", "name=\"model\"", 1), 400},
		{strings.Replace(upload.String(), "name=\"model\"", "name=\"file\"", 1), 400},
		{upload.String()[:upload.Len()-10], 400}, {upload.String(), 200},
	} {
		resp, err := srv.Client().Post(srv.URL+"/v1/audio/transcriptions", form.FormDataContentType(), strings.NewReader(tc.body))
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != tc.want {
			t.Errorf("upload %d want %d %s", resp.StatusCode, tc.want, b)
		}
	}
	for _, bad := range []string{strings.Replace(speech, "tts", "asr", 1), strings.Replace(speech, "af_heart", "..", 1), strings.Replace(speech, "wav", "mp3", 1), strings.Replace(speech, "input", "speaker_ref", 1)} {
		if code, _ := nativePost(t, srv, "/v1/audio/speech", bad, nil); code != 400 {
			t.Errorf("accepted %s", bad)
		}
	}
	if loader.startCount() != 1 {
		t.Fatal("invalid requests loaded model")
	}
	resp, err := srv.Client().Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(speech))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.Header.Get("Content-Type") != "audio/wav" || !bytes.Equal(b, []byte{0, 255, 1}) {
		t.Fatalf("speech %s %v", resp.Header, b)
	}
}

func TestRerankResponseBounds(t *testing.T) {
	req := rankRequest{documents: []string{"alpha", "beta"}, limit: 2, returnDocuments: true}
	for _, body := range []string{
		`{"results":[{"index":0,"relevance_score":1}]}`,
		`{"results":[{"index":0,"relevance_score":1},{"index":0,"relevance_score":0}]}`,
		`{"results":[{"index":0,"relevance_score":1},{"index":2,"relevance_score":0}]}`,
		`{"results":[{"index":0,"relevance_score":1},{"index":-1,"relevance_score":0}]}`,
		`{"results":[{"index":0,"relevance_score":1},{"index":1}]}`,
		strings.Repeat(" ", 1<<20) + `{}`,
	} {
		resp := &http.Response{Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(body))}
		if err := req.attachDocuments(resp); err == nil {
			t.Fatal("accepted invalid upstream result")
		}
	}
}

func TestAudioCancelAndBackendError(t *testing.T) {
	canceled := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if r.Header.Get("Accept") == "application/json" {
			w.WriteHeader(422)
			_, _ = io.WriteString(w, `{"error":"unknown voice"}`)
			return
		}
		w.Header().Set("Content-Type", "audio/wav")
		_, _ = io.WriteString(w, "RIFF")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		close(canceled)
	}))
	defer upstream.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, srv := testRouter(t, Config{}, nativeLoader{loader, upstream.URL}, nativeEntry(t, "tts", Speech))
	const path = "/v1/audio/speech"
	const speech = `{"model":"tts","input":"hello","voice":"female","stream_format":"audio"}`
	if code, body := nativePost(t, srv, path, speech, http.Header{"Accept": {"application/json"}}); code != 422 || body != `{"error":"unknown voice"}` {
		t.Fatalf("%d %q", code, body)
	}
	resp, err := srv.Client().Post(srv.URL+path, "application/json", strings.NewReader(speech))
	if err != nil {
		t.Fatal(err)
	}
	var b [4]byte
	_, err = io.ReadFull(resp.Body, b[:])
	_ = resp.Body.Close()
	if err != nil || string(b[:]) != "RIFF" {
		t.Fatal(err)
	}
	select {
	case <-canceled:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream audio request still active")
	}
	waitMetrics(t, rt, "speech lease released", func(s MetricsSnapshot) bool { return s.InFlightRequests == 0 && rt.limiter.Reserved() == 0 })
}
