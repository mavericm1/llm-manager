package router

import (
	"fmt"
	"net/http/httptest"
	"strings"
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
	next := sessionHint(req, "a", []byte(`{"messages":[{"role":"system","content":"common"},{"role":"user","content":"hello"},{"role":"assistant","content":"hi"},{"role":"user","content":"again"}]}`))
	if !first.opening || next.opening || next.key != first.key || next == (affinityHint{}) {
		t.Fatal("history did not match first user message")
	}
	for _, body := range []string{`{"user":"shared"}`, `{"messages":[{"role":"system","content":"common"}]}`, strings.Repeat(" ", 128<<10) + chatBody("a", false)} {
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
	if !c.lookup(h, now).prefers(p, preferQueue, true) {
		t.Fatal("missing in-flight binding")
	}
	c.finish(b, 200)
	if b.prefers(p, preferDraining, true) || b.prefers(p, preferAliasConflict, true) {
		t.Fatal("ineligible host")
	}
	p.node.session = "restarted"
	if b.prefers(p, preferReady, true) {
		t.Fatal("reused worker address")
	}
	p.node.session = "original"
	p.offer.Digest = "b"
	if b.prefers(p, preferReady, true) {
		t.Fatal("changed digest")
	}
	p.offer.Digest = "a"
	p.offer.Model.Status = StatusUnloaded
	if !b.prefers(p, preferEmpty, true) || b.prefers(p, preferEmpty, false) {
		t.Fatal("stale pre-load snapshot")
	}
	p.node.observed = b.last.Add(time.Second)
	if b.prefers(p, preferEmpty, true) {
		t.Fatal("evicted model")
	}
	if c.lookup(h, b.last.Add(bindingTTL)) != nil {
		t.Fatal("expired binding")
	}
	old := c.start(h, p, now)
	p.node.session = "new"
	fresh := c.start(h, p, now)
	c.finish(fresh, 200)
	c.finish(old, 503)
	if c.lookup(h, now) != fresh {
		t.Fatal("late failure removed replacement")
	}
	c.finish(c.start(h, p, now), 503)
	if c.lookup(h, now) != nil {
		t.Fatal("failed host still bound")
	}
	c.finish(c.start(h, p, now), 0)
	if c.lookup(h, now) != nil {
		t.Fatal("failed dial established binding")
	}
	for i := range maxBindings + 1 {
		h.key = [32]byte{byte(i >> 8), byte(i), 1}
		c.finish(c.start(h, p, now), 200)
	}
	if len(c.entries) != maxBindings || c.lru.Len() != maxBindings || c.entries[[32]byte{0, 0, 1}] != nil {
		t.Fatal("LRU bound")
	}
}
