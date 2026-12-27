package router

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func prefixedWorkerModelID(t *testing.T, workerSrv *httptest.Server, localID string) string {
	t.Helper()
	host, _ := os.Hostname()
	return workerPrefix(host, workerSrv.URL) + localID
}

func TestClusterPrefixedResponseOpenAIAndNative(t *testing.T) {
	const localID = "org/model"
	const decoy = `keep "model":"org/model" in text`

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/v1/chat/completions":
			if strings.Contains(string(body), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
				_, _ = fmt.Fprintf(w, "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":%q}}]}\n\n", localID, decoy)
				_, _ = fmt.Fprintf(w, "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n", localID)
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"id":"c1","object":"chat.completion","model":%q,"choices":[{"index":0,"message":{"role":"assistant","content":%q}}],"big":9007199254740993}`, localID, decoy)
		case "/v1/completions":
			if strings.Contains(string(body), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprintf(w, "data: {\"id\":\"t1\",\"object\":\"text_completion.chunk\",\"model\":%q,\"choices\":[{\"index\":0,\"text\":%q}]}\n\n", localID, decoy)
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				return
			}
			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			_, _ = fmt.Fprintf(w, `{"id":"t1","object":"text_completion","model":%q,"choices":[{"index":0,"text":%q}]}`, localID, decoy)
		case "/completion":
			if strings.Contains(string(body), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprintf(w, "data: {\"content\":%q,\"stop\":false}\n\n", decoy)
				_, _ = fmt.Fprintf(w, "data: {\"content\":\"\",\"model\":%q,\"stop\":true}\n\n", localID)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"content":%q,"model":%q,"stop":true}`, decoy, localID)
		case "/infill":
			if strings.Contains(string(body), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprintf(w, "data: {\"content\":%q,\"stop\":false}\n\n", decoy)
				_, _ = fmt.Fprintf(w, "data: {\"model\":%q,\"stop\":true}\n\n", localID)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"content":%q,"model":%q,"stop":true}`, decoy, localID)
		case "/v1/responses":
			if strings.Contains(string(body), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprintf(w, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"model\":%q,\"status\":\"in_progress\"}}\n\n", localID)
				_, _ = fmt.Fprintf(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":%q}\n\n", decoy)
				_, _ = fmt.Fprintf(w, "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":%q,\"status\":\"completed\",\"output\":[{\"text\":%q}]}}\n\n", localID, decoy)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"id":"r1","object":"response","model":%q,"output":[{"text":%q}]}`, localID, decoy)
		case "/v1/messages":
			if strings.Contains(string(body), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprintf(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":%q,\"content\":[]}}\n\n", localID)
				_, _ = fmt.Fprintf(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":%q}}\n\n", decoy)
				_, _ = io.WriteString(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"id":"m1","type":"message","role":"assistant","model":%q,"content":[{"type":"text","text":%q}]}`, localID, decoy)
		case "/v1/embeddings":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"model":%q}`, "org/embed")
		case "/v1/rerank":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"model":%q,"results":[{"index":0,"relevance_score":0.95}]}`, "org/rank")
		case "/v1/audio/transcriptions":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"text":%q,"model":%q}`, decoy, localID)
		default:
			http.NotFound(w, r)
		}
	}))
	defer upstream.Close()

	masterCfg := masterConfig()
	masterCfg.Cluster.PrefixWorkerModels = true
	localLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, masterCfg, localLoader)

	workerCfg := workerConfig(front)
	workerCfg.MaxLoaded = 4
	workerLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	gen := nativeEntry(t, localID, Responses|Messages|LlamaCompletion|LlamaInfill|Transcription)
	gen.Adapter = echoAdapter{}
	emb := nativeEntry(t, "org/embed", 0)
	emb.EmbeddingMode = true
	emb.Workload.Options.Embeddings = true
	emb.Adapter = echoAdapter{}
	rank := nativeEntry(t, "org/rank", Rerank)
	rank.RankingMode = true
	rank.Workload.Options.Embeddings = true
	rank.Adapter = echoAdapter{}

	worker, back := testRouter(t, workerCfg, nativeLoader{workerLoader, upstream.URL}, gen, emb, rank)
	joinWorker(t, worker, back)

	pubGen := prefixedWorkerModelID(t, back, localID)
	pubEmb := prefixedWorkerModelID(t, back, "org/embed")
	pubRank := prefixedWorkerModelID(t, back, "org/rank")

	t.Run("chat_json", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/chat/completions", chatBody(pubGen, false), nil)
		if code != 200 {
			t.Fatalf("status=%d body=%s", code, raw)
		}
		var out struct {
			Model   string `json:"model"`
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(raw), &out); err != nil {
			t.Fatalf("unmarshal %s: %v", raw, err)
		}
		if out.Model != pubGen {
			t.Fatalf("model = %q, want %q", out.Model, pubGen)
		}
		if out.Choices[0].Message.Content != decoy {
			t.Fatalf("content modified: got %q, want %q", out.Choices[0].Message.Content, decoy)
		}
		if !strings.Contains(raw, "9007199254740993") {
			t.Fatalf("large integer corrupted: %s", raw)
		}
	})

	t.Run("chat_sse", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/chat/completions", chatBody(pubGen, true), nil)
		if code != 200 {
			t.Fatalf("status=%d body=%s", code, raw)
		}
		var chunks int
		var sawDone bool
		for _, line := range strings.Split(raw, "\n") {
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			payload := strings.TrimPrefix(line, "data: ")
			if payload == "[DONE]" {
				sawDone = true
				continue
			}
			var chunk struct {
				Model   string `json:"model"`
				Choices []struct {
					Delta struct {
						Content string `json:"content"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
				t.Fatalf("bad chunk %q: %v", payload, err)
			}
			if chunk.Model != pubGen {
				t.Fatalf("chunk %d model = %q, want %q", chunks, chunk.Model, pubGen)
			}
			if chunks == 0 && chunk.Choices[0].Delta.Content != decoy {
				t.Fatalf("delta content modified: %q", chunk.Choices[0].Delta.Content)
			}
			chunks++
		}
		if chunks != 2 || !sawDone {
			t.Fatalf("chunks=%d sawDone=%v raw=%q", chunks, sawDone, raw)
		}
	})

	t.Run("completions_json_and_sse", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/completions", fmt.Sprintf(`{"model":%q,"prompt":"hi"}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("json status=%d body=%s", code, raw)
		}
		var j struct {
			Model   string `json:"model"`
			Choices []struct {
				Text string `json:"text"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(raw), &j); err != nil || j.Model != pubGen || j.Choices[0].Text != decoy {
			t.Fatalf("json got %+v err=%v raw=%s", j, err, raw)
		}

		code, raw = nativePost(t, front, "/v1/completions", fmt.Sprintf(`{"model":%q,"prompt":"hi","stream":true}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("sse status=%d body=%s", code, raw)
		}
		if !strings.Contains(raw, fmt.Sprintf(`"model":%q`, pubGen)) || !strings.Contains(raw, "data: [DONE]\n\n") {
			t.Fatalf("unexpected sse: %q", raw)
		}
		if !strings.Contains(raw, `"text":"keep \"model\":\"org/model\" in text"`) {
			t.Fatalf("sse text modified: %q", raw)
		}
	})

	t.Run("llama_completion_and_infill", func(t *testing.T) {
		code, raw := nativePost(t, front, "/completion", fmt.Sprintf(`{"model":%q,"prompt":"hi"}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("completion json status=%d body=%s", code, raw)
		}
		var out struct {
			Content string `json:"content"`
			Model   string `json:"model"`
		}
		if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Model != pubGen || out.Content != decoy {
			t.Fatalf("completion json got %+v err=%v", out, err)
		}

		code, raw = nativePost(t, front, "/completion", fmt.Sprintf(`{"model":%q,"prompt":"hi","stream":true}`, pubGen), nil)
		if code != 200 || !strings.Contains(raw, fmt.Sprintf(`"model":%q`, pubGen)) {
			t.Fatalf("completion sse status=%d body=%s", code, raw)
		}
		if !strings.Contains(raw, `"content":"keep \"model\":\"org/model\" in text"`) {
			t.Fatalf("completion sse content modified: %s", raw)
		}

		code, raw = nativePost(t, front, "/infill", fmt.Sprintf(`{"model":%q,"input_prefix":"a","input_suffix":"b"}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("infill json status=%d body=%s", code, raw)
		}
		if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Model != pubGen || out.Content != decoy {
			t.Fatalf("infill json got %+v err=%v", out, err)
		}

		code, raw = nativePost(t, front, "/infill", fmt.Sprintf(`{"model":%q,"input_prefix":"a","input_suffix":"b","stream":true}`, pubGen), nil)
		if code != 200 || !strings.Contains(raw, fmt.Sprintf(`"model":%q`, pubGen)) {
			t.Fatalf("infill sse status=%d body=%s", code, raw)
		}
	})

	t.Run("responses_json_and_sse", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/responses", fmt.Sprintf(`{"model":%q,"input":"hi"}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("responses json status=%d body=%s", code, raw)
		}
		var out struct {
			Model  string `json:"model"`
			Output []struct{ Text string }
		}
		if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Model != pubGen || out.Output[0].Text != decoy {
			t.Fatalf("responses json got %+v err=%v", out, err)
		}

		code, raw = nativePost(t, front, "/v1/responses", fmt.Sprintf(`{"model":%q,"input":"hi","stream":true}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("responses sse status=%d body=%s", code, raw)
		}
		var checked int
		for _, line := range strings.Split(raw, "\n") {
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			var ev struct {
				Type     string `json:"type"`
				Delta    string `json:"delta"`
				Response struct {
					Model string `json:"model"`
				} `json:"response"`
			}
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
				t.Fatalf("bad event %q: %v", line, err)
			}
			switch ev.Type {
			case "response.created", "response.completed":
				if ev.Response.Model != pubGen {
					t.Fatalf("%s model = %q, want %q", ev.Type, ev.Response.Model, pubGen)
				}
				checked++
			case "response.output_text.delta":
				if ev.Delta != decoy {
					t.Fatalf("delta modified: %q", ev.Delta)
				}
			}
		}
		if checked != 2 {
			t.Fatalf("checked=%d raw=%s", checked, raw)
		}
	})

	t.Run("messages_json_and_sse", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/messages", fmt.Sprintf(`{"model":%q,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("messages json status=%d body=%s", code, raw)
		}
		var out struct {
			Model   string `json:"model"`
			Content []struct{ Text string }
		}
		if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Model != pubGen || out.Content[0].Text != decoy {
			t.Fatalf("messages json got %+v err=%v", out, err)
		}

		code, raw = nativePost(t, front, "/v1/messages", fmt.Sprintf(`{"model":%q,"max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, pubGen), nil)
		if code != 200 {
			t.Fatalf("messages sse status=%d body=%s", code, raw)
		}
		var sawStart bool
		for _, line := range strings.Split(raw, "\n") {
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			var ev struct {
				Type    string `json:"type"`
				Message struct {
					Model string `json:"model"`
				} `json:"message"`
				Delta struct {
					Text string `json:"text"`
				} `json:"delta"`
			}
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
				t.Fatalf("bad event %q: %v", line, err)
			}
			if ev.Type == "message_start" {
				sawStart = true
				if ev.Message.Model != pubGen {
					t.Fatalf("message_start model = %q, want %q", ev.Message.Model, pubGen)
				}
			}
			if ev.Type == "content_block_delta" && ev.Delta.Text != decoy {
				t.Fatalf("delta modified: %q", ev.Delta.Text)
			}
		}
		if !sawStart {
			t.Fatalf("missing message_start in %s", raw)
		}
	})

	t.Run("embeddings", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/embeddings", fmt.Sprintf(`{"model":%q,"input":"hello"}`, pubEmb), nil)
		if code != 200 {
			t.Fatalf("embeddings status=%d body=%s", code, raw)
		}
		var out struct{ Model string }
		if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Model != pubEmb {
			t.Fatalf("embeddings model = %q, want %q (err=%v)", out.Model, pubEmb, err)
		}
	})

	t.Run("rerank_with_documents", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/rerank", fmt.Sprintf(`{"model":%q,"query":"q","documents":[%q],"top_n":1,"return_documents":true}`, pubRank, decoy), nil)
		if code != 200 {
			t.Fatalf("rerank status=%d body=%s", code, raw)
		}
		var out struct {
			Model   string `json:"model"`
			Results []struct {
				Document struct{ Text string } `json:"document"`
			} `json:"results"`
		}
		if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Model != pubRank || len(out.Results) != 1 || out.Results[0].Document.Text != decoy {
			t.Fatalf("rerank got %+v err=%v raw=%s", out, err, raw)
		}
	})

	t.Run("transcription", func(t *testing.T) {
		var buf bytes.Buffer
		mw := multipart.NewWriter(&buf)
		_ = mw.WriteField("model", pubGen)
		part, _ := mw.CreateFormFile("file", "clip.wav")
		_, _ = part.Write([]byte("RIFF"))
		_ = mw.Close()

		req, _ := http.NewRequest(http.MethodPost, front.URL+"/v1/audio/transcriptions", &buf)
		req.Header.Set("Content-Type", mw.FormDataContentType())
		resp, err := front.Client().Do(req)
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		var out struct {
			Text  string `json:"text"`
			Model string `json:"model"`
		}
		if resp.StatusCode != 200 || json.Unmarshal(raw, &out) != nil || out.Model != pubGen || out.Text != decoy {
			t.Fatalf("transcription status=%d out=%+v raw=%s", resp.StatusCode, out, raw)
		}
	})
}

func TestClusterPrefixedResponseFakeAdapterTranslatedModel(t *testing.T) {
	// Fake adapter translates "org/model" to "model.gguf" on the worker; the
	// master must still return the worker-prefixed public ID to the client.
	masterCfg := masterConfig()
	masterCfg.Cluster.PrefixWorkerModels = true
	localLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, masterCfg, localLoader)

	workerLoader, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "hello world"}})
	entry := nativeEntry(t, "org/model", 0)
	worker, back := testRouter(t, workerConfig(front), workerLoader, entry)
	joinWorker(t, worker, back)

	pubID := prefixedWorkerModelID(t, back, "org/model")

	for _, tc := range []struct {
		name   string
		path   string
		body   string
		stream bool
	}{
		{"chat_json", "/v1/chat/completions", chatBody(pubID, false), false},
		{"chat_sse", "/v1/chat/completions", chatBody(pubID, true), true},
		{"completions_json", "/v1/completions", fmt.Sprintf(`{"model":%q,"prompt":"hi"}`, pubID), false},
		{"completions_sse", "/v1/completions", fmt.Sprintf(`{"model":%q,"prompt":"hi","stream":true}`, pubID), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			code, raw := nativePost(t, front, tc.path, tc.body, nil)
			if code != 200 {
				t.Fatalf("status=%d body=%s", code, raw)
			}
			if !tc.stream {
				var out struct{ Model string }
				if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Model != pubID {
					t.Fatalf("model=%q want %q (err=%v raw=%s)", out.Model, pubID, err, raw)
				}
				return
			}
			var chunks int
			for _, line := range strings.Split(raw, "\n") {
				if !strings.HasPrefix(line, "data: ") {
					continue
				}
				payload := strings.TrimPrefix(line, "data: ")
				if payload == "[DONE]" {
					continue
				}
				var out struct{ Model string }
				if err := json.Unmarshal([]byte(payload), &out); err != nil || out.Model != pubID {
					t.Fatalf("chunk %d model=%q want %q (err=%v)", chunks, out.Model, pubID, err)
				}
				chunks++
			}
			if chunks == 0 {
				t.Fatalf("expected SSE chunks in %q", raw)
			}
		})
	}
}

func TestClusterPrefixedResponseStreamingFlushAndCancel(t *testing.T) {
	const localID = "org/stream"
	releaseSecond := make(chan struct{})
	canceled := make(chan struct{}, 1)

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqBody, _ := io.ReadAll(r.Body)
		flusher := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprintf(w, "data: {\"id\":\"s1\",\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"one\"}}]}\n\n", localID)
		flusher.Flush()
		if strings.Contains(string(reqBody), "cancel-me") {
			<-r.Context().Done()
			select {
			case canceled <- struct{}{}:
			default:
			}
			return
		}
		select {
		case <-releaseSecond:
		case <-r.Context().Done():
			return
		}
		_, _ = fmt.Fprintf(w, "data: {\"id\":\"s1\",\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"two\"}}]}\n\n", localID)
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	}))
	defer upstream.Close()

	masterCfg := masterConfig()
	masterCfg.Cluster.PrefixWorkerModels = true
	localLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, masterCfg, localLoader)

	workerLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := nativeEntry(t, localID, 0)
	entry.Adapter = echoAdapter{}
	worker, back := testRouter(t, workerConfig(front), nativeLoader{workerLoader, upstream.URL}, entry)
	joinWorker(t, worker, back)

	pubID := prefixedWorkerModelID(t, back, localID)

	// 1. Verify chunk 1 flushes immediately BEFORE upstream sends chunk 2.
	resp := postJSON(t, front, "/v1/chat/completions", chatBody(pubID, true))
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != 200 {
		t.Fatalf("status=%d", resp.StatusCode)
	}
	br := bufio.NewReader(resp.Body)
	firstLineCh := make(chan string, 1)
	go func() {
		line, _ := br.ReadString('\n')
		firstLineCh <- line
	}()
	select {
	case line := <-firstLineCh:
		var chunk struct{ Model string }
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data: "))
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil || chunk.Model != pubID {
			t.Fatalf("first chunk = %q (err=%v), want model %q", line, err, pubID)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("first SSE chunk was buffered instead of flushed immediately")
	}
	close(releaseSecond)
	rest, err := io.ReadAll(br)
	if err != nil || !strings.Contains(string(rest), fmt.Sprintf(`"model":%q`, pubID)) || !strings.Contains(string(rest), "data: [DONE]") {
		t.Fatalf("rest=%q err=%v", rest, err)
	}

	// 2. Verify mid-stream client cancellation propagates upstream.
	ctx, cancel := context.WithCancel(context.Background())
	cancelBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"cancel-me"}],"stream":true}`, pubID)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, front.URL+"/v1/chat/completions", strings.NewReader(cancelBody))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp2, err := front.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	br2 := bufio.NewReader(resp2.Body)
	line, err := br2.ReadString('\n')
	if err != nil || !strings.Contains(line, fmt.Sprintf(`"model":%q`, pubID)) {
		t.Fatalf("first cancel chunk = %q err=%v", line, err)
	}
	cancel()
	_ = resp2.Body.Close()

	select {
	case <-canceled:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream did not observe client cancellation")
	}
}

func TestClusterPrefixedWebUIModels(t *testing.T) {
	const localID = "org/image"
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil || !bytes.Contains(body, []byte(`"model":"org/image"`)) {
			t.Errorf("worker did not receive its local selector: %s (%v)", body, err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"images":["%s"],"parameters":%s,"info":"{}"}`, sdTestPNG, body)
	}))
	defer upstream.Close()

	cfg := masterConfig()
	cfg.Cluster.PrefixWorkerModels = true
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, cfg, local)
	remote, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := nativeEntry(t, localID, Txt2Img|Img2Img)
	worker, back := testRouter(t, workerConfig(front), nativeLoader{remote, upstream.URL}, entry)
	joinWorker(t, worker, back)
	publicID := prefixedWorkerModelID(t, back, localID)
	for path, extra := range map[string]string{
		"/sdapi/v1/txt2img": "",
		"/sdapi/v1/img2img": `,"init_images":["` + sdTestPNG + `"]`,
	} {
		// The prompt resembles the selector but must remain byte-for-byte intact.
		body := fmt.Sprintf(`{"model":%q,"prompt":"org/image","seed":9007199254740993%s}`, publicID, extra)
		code, raw := nativePost(t, front, path, body, nil)
		want := fmt.Sprintf(`{"images":["%s"],"parameters":%s,"info":"{}"}`, sdTestPNG, body)
		if code != http.StatusOK || raw != want {
			t.Errorf("%s returned %d %s, want 200 %s", path, code, raw, want)
		}
	}
}

func TestPrefixedWebUILargeResponse(t *testing.T) {
	t.Parallel()
	const pubID = "gpu-12345678/org/image"
	// Exceeds defaultMaxPrefixedJSONBytes (4 MiB) while staying well under the
	// 64 MiB WebUI response budget used by scrubSDResponse.
	bigImage := strings.Repeat("A", defaultMaxPrefixedJSONBytes+1024)
	payload := fmt.Sprintf(`{"images":["%s"],"parameters":{"model":"org/image","prompt":"big"},"info":"{}"}`, bigImage)
	resp := &http.Response{
		StatusCode:    http.StatusOK,
		Header:        http.Header{"Content-Type": {"application/json"}},
		ContentLength: int64(len(payload)),
		Body:          io.NopCloser(strings.NewReader(payload)),
	}
	if err := rewritePrefixedResponse(inferenceRoute{path: "/sdapi/v1/txt2img", api: Txt2Img}, resp, pubID); err != nil {
		t.Fatalf("rewritePrefixedResponse: %v", err)
	}
	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(got, []byte(fmt.Sprintf(`"parameters":{"model":%q,"prompt":"big"}`, pubID))) {
		t.Fatalf("large WebUI response did not rewrite parameters.model (len=%d)", len(got))
	}
}

func TestLocalAliasSharedWebUIRewritesModel(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"images":["%s"],"parameters":{"model":"sd-primary","prompt":"cat"},"info":"{\"prompt\":\"cat\",\"model_path\":\"/secret/model.safetensors\"}"}`, sdTestPNG)
	}))
	defer upstream.Close()

	primary := nativeEntry(t, "sd-primary", Txt2Img|Img2Img)
	alias := primary
	alias.PublicID, alias.Workload.PublicModelID = "sd-alias", "sd-alias"
	if primary.Workload.ResidencyKey() != alias.Workload.ResidencyKey() {
		t.Fatal("test setup requires shared ResidencyKey across primary and alias")
	}

	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, srv := testRouter(t, Config{}, nativeLoader{loader, upstream.URL}, primary, alias)

	code, _ := nativePost(t, srv, "/sdapi/v1/txt2img", `{"model":"sd-primary","prompt":"cat"}`, nil)
	if code != http.StatusOK {
		t.Fatalf("primary status = %d", code)
	}
	code, raw := nativePost(t, srv, "/sdapi/v1/txt2img", `{"model":"sd-alias","prompt":"cat"}`, nil)
	if code != http.StatusOK {
		t.Fatalf("alias status = %d body=%s", code, raw)
	}
	if strings.Contains(raw, "/secret/model.safetensors") {
		t.Fatalf("SD response was not scrubbed: %s", raw)
	}
	var out struct {
		Parameters struct {
			Model string `json:"model"`
		} `json:"parameters"`
	}
	if err := json.Unmarshal([]byte(raw), &out); err != nil || out.Parameters.Model != "sd-alias" {
		t.Fatalf("alias parameters.model = %q, want sd-alias (err=%v raw=%s)", out.Parameters.Model, err, raw)
	}
}

func TestClusterPrefixedResponseUntouchedCases(t *testing.T) {
	const rawModel = "upstream-raw-id"
	binaryPayload := append([]byte{0x52, 0x49, 0x46, 0x46, 0x00, 0xff}, []byte(`{"model":"org/model"}`)...)
	const errorPayload = `{"error":{"message":"bad input","type":"invalid_request_error"},"model":"org/model"}`
	const imagePayload = `{"created":1,"model":"org/model","data":[{"b64_json":"QUJD"}]}`

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		switch r.URL.Path {
		case "/v1/chat/completions":
			if strings.Contains(string(body), "trigger-error") {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, errorPayload)
				return
			}
			if strings.Contains(string(body), "trigger-plain") {
				w.Header().Set("Content-Type", "text/plain")
				_, _ = io.WriteString(w, `{"model":"org/model"}`)
				return
			}
			if strings.Contains(string(body), "trigger-gzip") {
				var gz bytes.Buffer
				zw := gzip.NewWriter(&gz)
				_, _ = io.WriteString(zw, `{"model":"org/model"}`)
				_ = zw.Close()
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Content-Encoding", "gzip")
				_, _ = w.Write(gz.Bytes())
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"id":"c1","object":"chat.completion","model":%q,"choices":[]}`, rawModel)
		case "/v1/audio/speech":
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = w.Write(binaryPayload)
		case "/v1/images/generations":
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, imagePayload)
		default:
			http.NotFound(w, r)
		}
	}))
	defer upstream.Close()

	// Part A: Prefixed master with both a local model and a prefixed worker model.
	masterCfg := masterConfig()
	masterCfg.Cluster.PrefixWorkerModels = true
	masterCfg.MaxLoaded = 4
	localLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	localEntry := nativeEntry(t, "org/model", Speech)
	localEntry.Adapter = echoAdapter{}
	_, front := testRouter(t, masterCfg, nativeLoader{localLoader, upstream.URL}, localEntry)

	workerCfg := workerConfig(front)
	workerCfg.MaxLoaded = 4
	workerLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	workerEntry := nativeEntry(t, "org/model", Speech)
	workerEntry.Adapter = echoAdapter{}
	workerEntry.Capabilities.Endpoints = append(workerEntry.Capabilities.Endpoints, adapters.EndpointImagesGenerations)
	worker, back := testRouter(t, workerCfg, nativeLoader{workerLoader, upstream.URL}, workerEntry)
	joinWorker(t, worker, back)

	pubWorker := prefixedWorkerModelID(t, back, "org/model")

	t.Run("local_unprefixed_untouched", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/chat/completions", chatBody("org/model", false), nil)
		if code != 200 || !strings.Contains(raw, fmt.Sprintf(`"model":%q`, rawModel)) {
			t.Fatalf("local model modified: %d %s", code, raw)
		}
	})

	t.Run("error_response_untouched", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/chat/completions", fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"trigger-error"}]}`, pubWorker), nil)
		if code != 400 || raw != errorPayload {
			t.Fatalf("error response modified: %d %q", code, raw)
		}
	})

	t.Run("binary_speech_untouched", func(t *testing.T) {
		resp := postJSON(t, front, "/v1/audio/speech", fmt.Sprintf(`{"model":%q,"input":"hi","voice":"alloy","response_format":"wav","stream_format":"audio"}`, pubWorker))
		defer func() { _ = resp.Body.Close() }()
		got, err := io.ReadAll(resp.Body)
		if err != nil || resp.StatusCode != 200 || !bytes.Equal(got, binaryPayload) {
			t.Fatalf("binary modified: status=%d err=%v got=%x want=%x", resp.StatusCode, err, got, binaryPayload)
		}
	})

	t.Run("image_generation_untouched", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/images/generations", fmt.Sprintf(`{"model":%q,"prompt":"a cat"}`, pubWorker), nil)
		if code != 200 || raw != imagePayload {
			t.Fatalf("image response modified: %d %q", code, raw)
		}
	})

	t.Run("plain_text_and_encoded_untouched", func(t *testing.T) {
		code, raw := nativePost(t, front, "/v1/chat/completions", fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"trigger-plain"}]}`, pubWorker), nil)
		if code != 200 || raw != `{"model":"org/model"}` {
			t.Fatalf("text/plain modified: %d %q", code, raw)
		}
		code, raw = nativePost(t, front, "/v1/chat/completions", fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"trigger-gzip"}]}`, pubWorker), nil)
		if code != 200 || raw != `{"model":"org/model"}` {
			t.Fatalf("gzipped body modified: %d %q", code, raw)
		}
	})

	// Part B: Non-prefixed cluster worker traffic must not be rewritten.
	t.Run("non_prefixed_cluster_worker_untouched", func(t *testing.T) {
		plainMasterCfg := masterConfig()
		plainMasterCfg.Cluster.PrefixWorkerModels = false
		l1, _ := newRecordingLoader(t, fake.LoaderConfig{})
		_, plainFront := testRouter(t, plainMasterCfg, l1)

		l2, _ := newRecordingLoader(t, fake.LoaderConfig{})
		we := nativeEntry(t, "org/model", 0)
		we.Adapter = echoAdapter{}
		w2, b2 := testRouter(t, workerConfig(plainFront), nativeLoader{l2, upstream.URL}, we)
		joinWorker(t, w2, b2)

		code, raw := nativePost(t, plainFront, "/v1/chat/completions", chatBody("org/model", false), nil)
		if code != 200 || !strings.Contains(raw, fmt.Sprintf(`"model":%q`, rawModel)) {
			t.Fatalf("non-prefixed cluster modified: %d %s", code, raw)
		}
	})
}

type chunkedReader struct {
	chunks [][]byte
	err    error
}

func (c *chunkedReader) Read(p []byte) (int, error) {
	if len(c.chunks) == 0 {
		if c.err != nil {
			return 0, c.err
		}
		return 0, io.EOF
	}
	n := copy(p, c.chunks[0])
	c.chunks[0] = c.chunks[0][n:]
	if len(c.chunks[0]) == 0 {
		c.chunks = c.chunks[1:]
	}
	if len(c.chunks) == 0 && c.err != nil {
		return n, c.err
	}
	return n, nil
}

func (c *chunkedReader) Close() error { return nil }

func TestPrefixedResponseBoundedMemoryAndEdgeCases(t *testing.T) {
	t.Parallel()
	const pubID = "gpu-12345678/org/model"
	quoted, err := marshalJSONString(pubID)
	if err != nil {
		t.Fatal(err)
	}
	chatRoute := inferenceRoute{path: "/v1/chat/completions", endpoint: adapters.EndpointChatCompletions}

	t.Run("json_edge_cases", func(t *testing.T) {
		cases := []struct {
			name      string
			in        string
			nestedKey string
			want      string
			changed   bool
		}{
			{
				name:    "escaped_model_key",
				in:      `{"m\u006fdel":"local","content":"{\"model\":\"local\"}"}`,
				want:    fmt.Sprintf(`{"m\u006fdel":%s,"content":"{\"model\":\"local\"}"}`, quoted),
				changed: true,
			},
			{
				name:    "non_string_model_untouched",
				in:      `{"model":null,"other":123}`,
				want:    `{"model":null,"other":123}`,
				changed: false,
			},
			{
				name:    "nested_model_ignored_without_nested_key",
				in:      `{"response":{"model":"local"},"message":{"model":"local"}}`,
				want:    `{"response":{"model":"local"},"message":{"model":"local"}}`,
				changed: false,
			},
			{
				name:      "responses_nested_only",
				in:        `{"response":{"model":"local"},"message":{"model":"keep"}}`,
				nestedKey: "response",
				want:      fmt.Sprintf(`{"response":{"model":%s},"message":{"model":"keep"}}`, quoted),
				changed:   true,
			},
			{
				name:      "messages_nested_only",
				in:        `{"response":{"model":"keep"},"message":{"model":"local"}}`,
				nestedKey: "message",
				want:      fmt.Sprintf(`{"response":{"model":"keep"},"message":{"model":%s}}`, quoted),
				changed:   true,
			},
			{
				name:    "already_prefixed_noop",
				in:      fmt.Sprintf(`{"model":%s,"ok":true}`, quoted),
				want:    fmt.Sprintf(`{"model":%s,"ok":true}`, quoted),
				changed: false,
			},
			{
				name:    "invalid_json_untouched",
				in:      `{"model":"local",`,
				want:    `{"model":"local",`,
				changed: false,
			},
			{
				name:    "array_untouched",
				in:      `[{"model":"local"}]`,
				want:    `[{"model":"local"}]`,
				changed: false,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, changed := rewriteModelInJSON([]byte(tc.in), quoted, tc.nestedKey)
				if changed != tc.changed || string(got) != tc.want {
					t.Fatalf("got (%q, %v), want (%q, %v)", got, changed, tc.want, tc.changed)
				}
			})
		}
	})

	t.Run("json_over_cap_passthrough", func(t *testing.T) {
		big := fmt.Sprintf(`{"model":"local","pad":%q}`, strings.Repeat("a", 256))
		for _, declaredCL := range []int64{int64(len(big)), -1} {
			resp := &http.Response{
				StatusCode:    http.StatusOK,
				Header:        http.Header{"Content-Type": {"application/json"}},
				ContentLength: declaredCL,
				Body:          io.NopCloser(strings.NewReader(big)),
			}
			if err := rewritePrefixedResponseWithLimits(chatRoute, resp, pubID, 64, 64); err != nil {
				t.Fatalf("CL=%d: %v", declaredCL, err)
			}
			got, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if err != nil || string(got) != big {
				t.Fatalf("CL=%d: passthrough altered body: err=%v len=%d", declaredCL, err, len(got))
			}
		}
	})

	t.Run("sse_opening_bom", func(t *testing.T) {
		const local = "data: {\"model\":\"local\",\"text\":\"local\"}\r\n\r\n"
		public := fmt.Sprintf("data: {\"model\":%s,\"text\":\"local\"}\r\n\r\n", quoted)
		for _, tc := range []struct{ input, want string }{
			{"\ufeff" + local, "\ufeff" + public},
			{"\ufeff\ufeff" + local, "\ufeff\ufeff" + local},
			{": ping\n\n\ufeff" + local, ": ping\n\n\ufeff" + local},
		} {
			resp := &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body: &chunkedReader{chunks: [][]byte{
					[]byte(tc.input[:1]), []byte(tc.input[1:2]), []byte(tc.input[2:] + local),
				}},
			}
			if err := rewritePrefixedResponse(chatRoute, resp, pubID); err != nil {
				t.Fatal(err)
			}
			got, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if err != nil || string(got) != tc.want+public {
				t.Errorf("got %q, %v, want %q", got, err, tc.want+public)
			}
		}
	})

	t.Run("sse_multiline_and_crlf_and_no_space", func(t *testing.T) {
		input := strings.Join([]string{
			": keepalive\n",
			"data:{\"id\":\"1\",\"model\":\"local\"}\r\n",
			"\r\n",
			"data: {\"id\":\"2\",\n",
			": interleaved comment\n",
			"data: \"model\":\"local\"}\n",
			"\n",
			"data: [DONE]\n\n",
		}, "")
		r := newSSEModelRewriter(&chunkedReader{chunks: [][]byte{
			[]byte(input[:20]),
			[]byte(input[20:45]),
			[]byte(input[45:]),
		}}, quoted, "", 1024)
		got, err := io.ReadAll(r)
		if err != nil {
			t.Fatal(err)
		}
		want := strings.Join([]string{
			": keepalive\n",
			fmt.Sprintf("data:{\"id\":\"1\",\"model\":%s}\r\n", quoted),
			"\r\n",
			"data: {\"id\":\"2\",\n",
			": interleaved comment\n",
			fmt.Sprintf("data: \"model\":%s}\n", quoted),
			"\n",
			"data: [DONE]\n\n",
		}, "")
		if string(got) != want {
			t.Fatalf("got:\n%q\nwant:\n%q", got, want)
		}
	})

	t.Run("sse_oversized_line_and_event_bounded_then_recovers", func(t *testing.T) {
		hugeLine := fmt.Sprintf("data: {\"model\":\"local\",\"pad\":%q}\n\n", strings.Repeat("x", 200))
		normalLine := "data: {\"model\":\"local\",\"ok\":true}\n\n"
		hugeMulti := fmt.Sprintf("data: {\"pad\":%q,\n", strings.Repeat("y", 60)) +
			fmt.Sprintf("data: \"pad2\":%q,\n", strings.Repeat("z", 60)) +
			"data: \"model\":\"local\"}\n\n"

		stream := hugeLine + normalLine + hugeMulti + normalLine
		r := newSSEModelRewriter(&chunkedReader{chunks: [][]byte{
			[]byte(stream[:40]),
			[]byte(stream[40:120]),
			[]byte(stream[120:]),
		}}, quoted, "", 80)

		got, err := io.ReadAll(r)
		if err != nil {
			t.Fatal(err)
		}
		wantNormal := fmt.Sprintf("data: {\"model\":%s,\"ok\":true}\n\n", quoted)
		want := hugeLine + wantNormal + hugeMulti + wantNormal
		if string(got) != want {
			t.Fatalf("got:\n%q\nwant:\n%q", got, want)
		}
	})

	t.Run("sse_midstream_error_and_trailing_eof_without_newline", func(t *testing.T) {
		sentinel := errors.New("stream reset")
		r := newSSEModelRewriter(&chunkedReader{
			chunks: [][]byte{[]byte(`data: {"model":"local"}`)},
			err:    sentinel,
		}, quoted, "", 1024)
		var out bytes.Buffer
		buf := make([]byte, 16)
		var gotErr error
		for {
			n, err := r.Read(buf)
			if n > 0 {
				out.Write(buf[:n])
			}
			if err != nil {
				gotErr = err
				break
			}
		}
		if !errors.Is(gotErr, sentinel) {
			t.Fatalf("err=%v, want %v", gotErr, sentinel)
		}
		want := fmt.Sprintf(`data: {"model":%s}`, quoted)
		if out.String() != want {
			t.Fatalf("out=%q want %q", out.String(), want)
		}
	})

	t.Run("sse_clears_content_length_and_flushes_keepalive", func(t *testing.T) {
		pr, pw := io.Pipe()
		resp := &http.Response{
			StatusCode:    http.StatusOK,
			Header:        http.Header{"Content-Type": {"text/event-stream"}, "Content-Length": {"25"}},
			ContentLength: 25,
			Body:          pr,
		}
		if err := rewritePrefixedResponseWithLimits(chatRoute, resp, pubID, 1024, 1024); err != nil {
			t.Fatal(err)
		}
		if resp.ContentLength != -1 || resp.Header.Get("Content-Length") != "" {
			t.Fatalf("stale Content-Length kept: CL=%d header=%q", resp.ContentLength, resp.Header.Get("Content-Length"))
		}
		go func() {
			_, _ = io.WriteString(pw, ": keepalive\n")
		}()
		buf := make([]byte, 64)
		gotCh := make(chan string, 1)
		go func() {
			n, _ := resp.Body.Read(buf)
			gotCh <- string(buf[:n])
		}()
		select {
		case got := <-gotCh:
			if got != ": keepalive\n" {
				t.Fatalf("keepalive = %q", got)
			}
		case <-time.After(time.Second):
			t.Fatal("keepalive comment was buffered")
		}
		_ = pw.Close()
		_ = resp.Body.Close()
	})
}

func TestSSEModelRewriterBufferReuseNoAliasing(t *testing.T) {
	t.Parallel()
	quoted := []byte(`"node/m"`)
	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "unchanged_then_expanded",
			in: "data: {\"model\":\"node/m\",\"text\":\"padding\"}\n\n" +
				"data: {\"model\":\"m\",\"text\":\"ok\"}\n\n",
			want: "data: {\"model\":\"node/m\",\"text\":\"padding\"}\n\n" +
				"data: {\"model\":\"node/m\",\"text\":\"ok\"}\n\n",
		},
		{
			name: "malformed_then_valid",
			in: "data: {not-valid-json-padding}\n\n" +
				"data: {\"model\":\"m\",\"text\":\"ok\"}\n\n",
			want: "data: {not-valid-json-padding}\n\n" +
				"data: {\"model\":\"node/m\",\"text\":\"ok\"}\n\n",
		},
		{
			name: "escaped_key_then_unchanged_then_changed",
			in: "data: {\"m\\u006fdel\":\"m\",\"text\":\"first\"}\n\n" +
				"data: {\"model\":\"node/m\",\"text\":\"second-with-longer-padding\"}\n\n" +
				"data: {\"model\":\"m\",\"text\":\"third\"}\n\n",
			want: "data: {\"m\\u006fdel\":\"node/m\",\"text\":\"first\"}\n\n" +
				"data: {\"model\":\"node/m\",\"text\":\"second-with-longer-padding\"}\n\n" +
				"data: {\"model\":\"node/m\",\"text\":\"third\"}\n\n",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rw := newSSEModelRewriter(io.NopCloser(strings.NewReader(tc.in)), quoted, "", defaultMaxPrefixedSSEEventBytes)
			got, err := io.ReadAll(rw)
			_ = rw.Close()
			if err != nil {
				t.Fatalf("ReadAll: %v", err)
			}
			if string(got) != tc.want {
				t.Fatalf("got:\n%s\nwant:\n%s", got, tc.want)
			}
		})
	}
}
