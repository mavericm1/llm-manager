package router

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

func TestClusterSessionQueue(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.ReplicateOnBusy = true
	cfg.MaxQueueDepth = 1
	a := nativeEntry(t, "a", 0)
	a.Workload.Options.ParallelSlots = 1
	local, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "home"}})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "away"}})
	master, front := testRouter(t, cfg, local, a)
	wcfg := workerConfig(front)
	wcfg.MaxQueueDepth = 1
	worker, back := testRouter(t, wcfg, other, a)
	joinWorker(t, worker, back)

	chat := func(session string, stream bool) *httptest.ResponseRecorder {
		req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(chatBody("a", stream)))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Session-ID", session)
		rec := httptest.NewRecorder()
		master.Handler().ServeHTTP(rec, req)
		return rec
	}
	if r := chat("one", true); r.Code != 200 || !strings.Contains(r.Body.String(), "[DONE]") {
		t.Fatal(r.Body.String())
	}
	for _, tc := range []struct {
		host           *Router
		session, reply string
	}{{master, "one", "home"}, {worker, "two", "away"}} {
		active := awaitLease(t, acquireAsync(t, tc.host, a, true))
		defer active.Release()
		done := make(chan *httptest.ResponseRecorder, 1)
		go func() { done <- chat(tc.session, false) }()
		waitMetrics(t, tc.host, "session queue", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })
		if r := chat(tc.session, false); r.Code != 429 || !strings.Contains(r.Body.String(), "queue_full") {
			t.Fatalf("escaped bounded queue: %d %s", r.Code, r.Body.String())
		}
		if tc.host == master {
			if r := chat("two", false); r.Code != 200 || !strings.Contains(r.Body.String(), "away") {
				t.Fatalf("independent session: %d %s", r.Code, r.Body.String())
			}
		}
		active.Release()
		if r := <-done; r.Code != 200 || !strings.Contains(r.Body.String(), tc.reply) {
			t.Fatalf("wrong host: %d %s", r.Code, r.Body.String())
		}
	}
}

func TestClusterHistoryAffinity(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.ReplicateOnBusy = true
	cfg.LoadTimeout = 250 * time.Millisecond
	a := nativeEntry(t, "a", 0)
	a.Workload.Options.ParallelSlots = 1
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "away"}})
	master, front := testRouter(t, cfg, local, a)
	clusterChat(t, front, "a", 200)
	worker, back := testRouter(t, workerConfig(front), other, a)
	joinWorker(t, worker, back)
	active := awaitLease(t, acquireAsync(t, master, a, true))
	defer active.Release()

	const history = `{"model":"a","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"},{"role":"user","content":"next"}]}`
	resp := postJSON(t, front, "/v1/chat/completions", history)
	_ = resp.Body.Close()
	if resp.StatusCode != 504 || other.startCount() != 0 {
		t.Fatalf("follow-up escaped busy host: %s", resp.Status)
	}
	if reply := clusterChat(t, front, "a", 200); !strings.Contains(reply, "away") {
		t.Fatal("independent identical opening failed to replicate", reply)
	}
}

func TestSessionHint(t *testing.T) {
	req := httptest.NewRequest("POST", "/", nil)
	req.Header.Set("X-Session-ID", "one")
	req.Header.Set("X-Conversation-ID", "two")
	explicit := sessionHint(req, "a", []byte(`{"session_id":"two"}`))
	if explicit == (affinityHint{}) || explicit == sessionHint(req, "b", nil) {
		t.Fatal("missing model scope")
	}
	req.Header.Del("X-Session-ID")
	if explicit == sessionHint(req, "a", nil) {
		t.Fatal("header precedence")
	}
	req.Header.Del("X-Conversation-ID")
	for _, field := range []string{"session_id", "conversation_id", "prompt_cache_key"} {
		if explicit != sessionHint(req, "a", []byte(fmt.Sprintf(`{"%s":"one"}`, field))) {
			t.Fatal(field)
		}
	}
	if explicit != sessionHint(req, "a", []byte(`{"metadata":{"session_id":"one"}}`)) {
		t.Fatal("metadata session")
	}
	first := sessionHint(req, "a", []byte(chatBody("a", false)))
	next := sessionHint(req, "a", []byte(`{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"},{"role":"user","content":"again"}]}`))
	if !first.opening || next.opening || next.key != first.key || next == (affinityHint{}) {
		t.Fatal("history did not match first user message")
	}
	large := strings.Repeat("a", 256<<10)
	for _, field := range []string{`"session_id":"one"`, `"conversation":"one"`, `"conversation":{"id":"one"}`, `"metadata":{"conversation_id":"one"}`} {
		if got := sessionHint(req, "a", []byte(`{"tools":["`+large+`"],`+field+`}`)); got != explicit {
			t.Fatal("missing late session field", field)
		}
	}
	for _, body := range []string{
		`{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]},{"role":"assistant","content":"` + large + `"}]}`,
		`{"instructions":"","input":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`,
		`{"system":"","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`,
		`{"system":[{"type":"text","text":""}],"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`,
		`{"system":[ ],"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`,
		`{"messages":[{"role":"system","content":""},{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`,
		`{"instructions":null,"input":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`,
		`{"system":null,"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`,
		`{"input":[{"role":"user","content":[{"type":"input_text","text":"hello"}]},{"role":"assistant","content":"hi"}]}`,
	} {
		if sessionHint(req, "a", []byte(body)) != next {
			t.Fatal("structured history mismatch")
		}
	}
	for _, body := range []string{
		`{"messages":[{"role":"user","content":[{"type":"text","text":""}]}]}`,
		`{"input":""}`,
		`{"messages":[{"role":"user","content":[]}]}`,
		`{"system":[{"type":"image_url"}],"input":"hello"}`,
		`{"messages":[{"role":"system"},{"role":"user","content":"hello"}]}`,
	} {
		if sessionHint(req, "a", []byte(body)) != (affinityHint{}) {
			t.Fatal("unexpected hint for empty user or unsupported system content")
		}
	}
	if sessionHint(req, "a", []byte(`{"input":"hello"}`)) != first {
		t.Fatal("Responses opening")
	}
	system := sessionHint(req, "a", []byte(`{"system":"special","messages":[{"role":"user","content":"hello"}]}`))
	withHistory := sessionHint(req, "a", []byte(`{"messages":[{"role":"system","content":"special"},{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`))
	if mixed := sessionHint(req, "a", []byte(`{"instructions":[{"type":"input_text","text":""},{"type":"input_text","text":"special"}],"input":"hello"}`)); mixed != system {
		t.Fatal("empty instruction block changed system scope")
	}
	if system.key == first.key || system.key != withHistory.key || !system.opening || withHistory.opening {
		t.Fatal("system scope")
	}
	for _, body := range []string{`{"user":"shared"}`, `{"messages":[{"role":"system","content":"common"}]}`, `{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}`} {
		if sessionHint(req, "a", []byte(body)) != (affinityHint{}) {
			t.Fatal("unexpected fallback")
		}
	}
}

func TestAffinityLifecycle(t *testing.T) {
	var c affinityCache
	now := time.Now()
	p := provider{node: &peer{address: "worker", session: "original", observed: now}, offer: offer{Digest: "a"}}
	p.offer.Model.Status = StatusReady
	h := affinityHint{key: [32]byte{1}}
	b := c.start(h, p, now)
	if !p.matchesBinding(c.lookup(h, now), preferQueue, true) {
		t.Fatal("missing in-flight binding")
	}
	c.finish(b, affinitySuccess)
	if p.matchesBinding(b, preferDraining, true) || p.matchesBinding(b, preferAliasConflict, true) {
		t.Fatal("ineligible host")
	}
	p.node.session = "restarted"
	if p.matchesBinding(b, preferReady, true) {
		t.Fatal("reused worker address")
	}
	p.node.session = "original"
	p.offer.Digest = "b"
	if p.matchesBinding(b, preferReady, true) {
		t.Fatal("changed digest")
	}
	p.offer.Digest = "a"
	p.offer.Model.Status = StatusUnloaded
	if !p.matchesBinding(b, preferEmpty, true) || p.matchesBinding(b, preferEmpty, false) {
		t.Fatal("stale pre-load snapshot")
	}
	p.node.observed = b.last.Add(time.Second)
	if p.matchesBinding(b, preferEmpty, true) {
		t.Fatal("evicted model")
	}
	if c.lookup(h, b.last.Add(bindingTTL)) != nil {
		t.Fatal("expired binding")
	}
	old := c.start(h, p, now)
	p.node.session = "new"
	fresh := c.start(h, p, now)
	c.finish(fresh, affinitySuccess)
	c.finish(old, affinityFailed)
	if c.lookup(h, now) != fresh {
		t.Fatal("late failure removed replacement")
	}
	c.finish(c.start(h, p, now), affinityFailed)
	if c.lookup(h, now) != nil {
		t.Fatal("failed host still bound")
	}
	c.finish(c.start(h, p, now), affinityFailed)
	if c.lookup(h, now) != nil {
		t.Fatal("failed dial established binding")
	}
	for i := range maxBindings + 1 {
		h.key = [32]byte{byte(i >> 8), byte(i), 1}
		c.finish(c.start(h, p, now), affinitySuccess)
	}
	if len(c.entries) != maxBindings || c.lru.Len() != maxBindings || c.entries[[32]byte{0, 0, 1}] != nil {
		t.Fatal("LRU bound")
	}
}

func TestClusterAffinityWorkerFailure(t *testing.T) {
	for _, scenario := range []string{"abort", "missing", "dial", "eviction"} {
		t.Run(scenario, func(t *testing.T) {
			a := nativeEntry(t, "a", 0)
			local, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "home"}})
			master, front := testRouter(t, masterConfig(), local, a)
			var calls atomic.Int32
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if calls.Add(1) == 1 {
					_, _ = io.WriteString(w, "worker")
					return
				}
				if scenario == "abort" {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "data: partial\n\n")
					w.(http.Flusher).Flush()
					panic(http.ErrAbortHandler)
				}
				w.WriteHeader(404)
			}))
			defer worker.Close()
			if scenario == "dial" {
				// Force a new TCP dial. A stale keep-alive connection can
				// instead fail after delivery, when replay would be unsafe.
				worker.Config.SetKeepAlivesEnabled(false)
			}
			c := master.cluster
			publish := func(status ModelStatus) {
				state := master.localState([]CatalogEntry{a})
				o := state.Models["a"]
				o.Model.Status = status
				o.residency = ""
				state.Models["a"] = o
				c.mu.Lock()
				defer c.mu.Unlock()
				c.peers[worker.URL] = &peer{address: worker.URL, session: "worker", state: state, observed: time.Now(), expires: time.Now().Add(peerLifetime)}
			}
			publish(StatusReady)
			chat := func(want int, text string, aborted bool) {
				t.Helper()
				req, err := http.NewRequestWithContext(t.Context(), "POST", front.URL+"/v1/chat/completions", strings.NewReader(chatBody("a", aborted)))
				if err != nil {
					t.Fatal(err)
				}
				req.Header.Set("X-Session-ID", "one")
				req.Header.Set("Content-Type", "application/json")
				resp, err := front.Client().Do(req)
				if err != nil {
					t.Fatal(err)
				}
				body, err := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				if (err != nil) != aborted || resp.StatusCode != want || !strings.Contains(string(body), text) {
					t.Fatalf("status %d, body %q, error %v", resp.StatusCode, body, err)
				}
			}
			chat(200, "worker", false)
			waitMetrics(t, master, "first turn", func(s MetricsSnapshot) bool { return s.RequestsSucceeded == 1 })
			// With both hosts warm, ordinary placement favors local. Only
			// a confirmed binding should send a follow-up back to the worker.
			awaitLease(t, acquireAsync(t, master, a, true)).Release()
			switch scenario {
			case "dial":
				worker.Close()
			case "eviction":
				publish(StatusUnloaded)
			case "missing", "abort":
				if scenario == "abort" {
					chat(200, "partial", true)
				} else {
					chat(404, "", false)
				}
				waitMetrics(t, master, "worker failure", func(s MetricsSnapshot) bool { return s.RequestsFailed == 1 })
				if calls.Load() != 2 {
					t.Fatal("unexpected worker replay")
				}
			}
			chat(200, "home", false)
			waitMetrics(t, master, "local completion", func(s MetricsSnapshot) bool { return s.RequestsSucceeded == 2 })
			want := (provider{node: &peer{}, offer: master.localState([]CatalogEntry{a}).Models["a"]}).affinityTarget()
			c.mu.Lock()
			defer c.mu.Unlock()
			if scenario == "dial" && c.peers[worker.URL] != nil {
				t.Fatal("expected a failed dial before local fallback")
			}
			b := c.affinity.lookup(explicitHint("a", "one"), time.Now())
			if b == nil || b.outcome != affinitySuccess || b.target != want || len(c.pending) != 0 {
				t.Fatal("failed to rebind or release pending work")
			}
		})
	}
}

func TestClusterAffinityLocalAdmissionFailure(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, masterConfig(), loader, nativeEntry(t, "a", 0))
	chat := func(want int) {
		t.Helper()
		req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(chatBody("a", false)))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Session-ID", "one")
		rec := httptest.NewRecorder()
		rt.Handler().ServeHTTP(rec, req)
		if rec.Code != want {
			t.Fatalf("got %d, want %d", rec.Code, want)
		}
	}
	chat(200)
	if err := rt.sched.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	chat(503)
	rt.cluster.mu.Lock()
	defer rt.cluster.mu.Unlock()
	if len(rt.cluster.affinity.entries) != 0 || len(rt.cluster.pending) != 0 {
		t.Fatal("local failure retained binding or pending assignment")
	}
}

func TestAffinityAfterOverlappingStreamFailure(t *testing.T) {
	var cache affinityCache
	h := explicitHint("a", "s")
	p := provider{node: &peer{address: "a"}}
	now := time.Now()
	first := cache.start(h, p, now)
	queued := cache.start(h, p, now)
	cache.finish(first, responseOutcome(200, false))
	if cache.lookup(h, now) != nil {
		t.Fatal("aborted stream still steers placement")
	}
	cache.finish(queued, responseOutcome(200, true))
	if b := cache.lookup(h, now); b == nil || b.outcome != affinitySuccess || b.target != p.affinityTarget() {
		t.Fatal("successful queued turn lost affinity")
	}

	first = cache.start(h, p, now)
	queued = cache.start(h, p, now)
	cache.finish(first, affinityFailed)
	replacement := cache.start(h, provider{node: &peer{address: "b"}}, now)
	cache.finish(replacement, affinitySuccess)
	cache.finish(queued, affinitySuccess)
	if cache.lookup(h, now) != replacement {
		t.Fatal("late success overwrote replacement")
	}
}
