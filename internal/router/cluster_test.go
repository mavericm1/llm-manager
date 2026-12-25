package router

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/store"
)

const joinSecret = "test-group-key"

func masterConfig() Config {
	return Config{Cluster: ClusterConfig{Master: true, Token: joinSecret}}
}

func workerConfig(master *httptest.Server) Config {
	return Config{APIKey: "private-worker-key", Cluster: ClusterConfig{Join: master.URL, Token: joinSecret}}
}

func joinWorker(t *testing.T, rt *Router, srv *httptest.Server) func() {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	registered := make(chan bool, 1)
	done := make(chan struct{})
	go func() {
		defer close(done)
		rt.RunWorker(ctx, srv.Listener.Addr().(*net.TCPAddr).Port, func(ok bool) {
			select {
			case registered <- ok:
			default:
			}
		})
	}()
	stop := sync.OnceFunc(func() { cancel(); <-done })
	t.Cleanup(stop)
	select {
	case ok := <-registered:
		if !ok {
			t.Fatal("worker failed to register")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("registration timeout")
	}
	return stop
}

func clusterList(t *testing.T, srv *httptest.Server) []modelEntryJSON {
	t.Helper()
	resp, err := srv.Client().Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil || strings.Contains(string(data), "/models/") || strings.Contains(string(data), "digest") || strings.Contains(string(data), "session") {
		t.Fatalf("unexpected public catalog %s (%v)", data, err)
	}
	var list modelsResponseJSON
	if err := json.Unmarshal(data, &list); err != nil {
		t.Fatal(err)
	}
	return list.Data
}

func clusterChat(t *testing.T, srv *httptest.Server, id string, status int) string {
	t.Helper()
	resp := postJSON(t, srv, "/v1/chat/completions", chatBody(id, false))
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(resp.Body)
	if err != nil || resp.StatusCode != status {
		t.Fatalf("%s: %v want %d, got %d: %s", id, err, status, resp.StatusCode, data)
	}
	return string(data)
}

func TestClusterWarmFirstAndIdleWorker(t *testing.T) {
	local, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "home"}})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "away"}})
	a, b, c := nativeEntry(t, "a", 0), nativeEntry(t, "b", 0), nativeEntry(t, "org/c", 0)
	missing := c
	missing.Provisioned = false
	master, front := testRouter(t, masterConfig(), local, a, b, missing)
	clusterChat(t, front, "a", 200)
	worker, back := testRouter(t, workerConfig(front), other, a, b, c)
	leave := joinWorker(t, worker, back)
	if got := clusterList(t, front); len(got) != 3 || got[0].Status != StatusReady || got[2].ID != "org/c" {
		t.Fatal(got)
	}
	if reply := clusterChat(t, front, "b", 200); !strings.Contains(reply, "away") {
		t.Fatal(reply)
	}
	if reply := clusterChat(t, front, "a", 200); !strings.Contains(reply, "home") {
		t.Fatal(reply)
	}
	if local.startCount() != 1 || other.startCount() != 1 || master.sched.statusFor(a) != StatusReady {
		t.Fatal("unnecessary swap")
	}
	resp, err := front.Client().Get(front.URL + "/v1/models/org/c")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatal(resp.Status)
	}
	leave()
	if got := clusterList(t, front); len(got) != 2 || got[1].Status != StatusUnloaded {
		t.Fatal(got)
	}
	clusterChat(t, front, "org/c", 404)
	joinWorker(t, worker, back)
	if got := clusterList(t, front); len(got) != 3 || got[1].Status != StatusReady {
		t.Fatal(got)
	}
	// A warm worker should continue to serve b.
	if err := master.ReloadCatalog(b); err != nil {
		t.Fatal(err)
	}
	if reply := clusterChat(t, front, "b", 200); !strings.Contains(reply, "away") {
		t.Fatal(reply)
	}
}

func TestClusterRemoteStreamAndExpiry(t *testing.T) {
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "worker response"}})
	model := nativeEntry(t, "remote", 0)
	master, front := testRouter(t, masterConfig(), local)
	worker, back := testRouter(t, workerConfig(front), other, model)
	joinWorker(t, worker, back)
	resp := postJSON(t, front, "/v1/chat/completions", chatBody("remote", true))
	data, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err != nil || !strings.Contains(string(data), "[DONE]") || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("stream: %v %s", err, data)
	}
	if local.startCount() != 0 || other.startCount() != 1 {
		t.Fatal("wrong serving node")
	}
	if err := worker.ReloadCatalog(nativeEntry(t, "new", 0)); err != nil {
		t.Fatal(err)
	}
	until := time.Now().Add(3 * time.Second)
	for {
		got := clusterList(t, front)
		if len(got) == 1 && got[0].ID == "new" {
			break
		}
		if time.Now().After(until) {
			t.Fatal(got)
		}
		time.Sleep(10 * time.Millisecond)
	}
	master.cluster.mu.Lock()
	master.cluster.expireLocked(time.Now().Add(2 * peerLifetime))
	master.cluster.mu.Unlock()
	if got := clusterList(t, front); len(got) != 0 {
		t.Fatal(got)
	}
	clusterChat(t, front, "new", 404)
}

func TestClusterCredentialsAndStaleDigest(t *testing.T) {
	for _, cfg := range []ClusterConfig{{Master: true}, {Master: true, Token: "api"}, {Join: "http://bad:secret@localhost", Token: joinSecret}, {Master: true, Join: "http://localhost", Token: joinSecret}} {
		if _, err := newCluster(cfg, "0.0.0.0", "api"); err == nil {
			t.Fatal("accepted invalid configuration")
		}
	}
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, masterConfig(), loader)
	worker, back := testRouter(t, workerConfig(front), loader, nativeEntry(t, "a", 0))
	for _, tc := range []struct {
		url, token string
		want       int
	}{
		{front.URL + clusterPath + "/heartbeat", "private-worker-key", 401},
		{back.URL + clusterPath + "/v1/chat/completions", "private-worker-key", 401},
		{back.URL + clusterPath + "/v1/chat/completions", joinSecret, 401},
		{back.URL + clusterPath + "/v1/chat/completions", worker.cluster.session, 409},
	} {
		req, _ := http.NewRequest("POST", tc.url, strings.NewReader(chatBody("a", false)))
		req.Header.Set("Authorization", "Bearer "+tc.token)
		req.Header.Set(digestHeader, strings.Repeat("0", 64))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != tc.want {
			t.Fatalf("%s: %s", tc.url, resp.Status)
		}
	}
	if loader.startCount() != 0 {
		t.Fatal("unauthorized load")
	}
}

func TestClusterConflictsAndEndpointSelection(t *testing.T) {
	l, _ := newRecordingLoader(t, fake.LoaderConfig{})
	a := nativeEntry(t, "same", 0)
	b := a
	b.Workload = newTestWorkload(t, "different", "same")
	b.NativeAPIs = Messages
	master, front := testRouter(t, masterConfig(), l, a)
	worker1, s1 := testRouter(t, workerConfig(front), l, a)
	worker2, s2 := testRouter(t, workerConfig(front), l, b)
	joinWorker(t, worker1, s1)
	joinWorker(t, worker2, s2)
	if got := clusterList(t, front); len(got) != 1 {
		t.Fatal(got)
	}
	resp := postJSON(t, front, "/v1/messages", chatBody("same", false))
	_ = resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("incompatible worker used for Messages: %s", resp.Status)
	}
	if err := master.ReloadCatalog(); err != nil {
		t.Fatal(err)
	}
	if got := clusterList(t, front); len(got) != 0 {
		t.Fatalf("ambiguous weights offered %v", got)
	}
	clusterChat(t, front, "same", 404)
	models := master.ClusterStatus().Models
	if len(models) != 1 || models[0].Status != StatusConflict || len(models[0].Conflicts) != 2 || len(models[0].Providers) != 0 {
		t.Fatalf("missing operator conflict details: %+v", models)
	}
}

func TestClusterDialFailureFallsBackToLocal(t *testing.T) {
	model := nativeEntry(t, "same", 0)
	local, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "local fallback"}})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "warm worker"}})
	master, front := testRouter(t, masterConfig(), local, model)
	worker, back := testRouter(t, workerConfig(front), other, model, nativeEntry(t, "worker-only", 0))
	lease, err := worker.sched.Acquire(t.Context(), model)
	if err != nil {
		t.Fatal(err)
	}
	lease.Release()
	joinWorker(t, worker, back)
	if reply := clusterChat(t, front, "same", 200); !strings.Contains(reply, "warm worker") || local.startCount() != 0 {
		t.Fatal(reply)
	}
	back.Close()
	// Force a fresh dial. Writing to a stale pooled connection instead
	// would make delivery ambiguous and must never trigger a replay.
	master.transport.CloseIdleConnections()
	if reply := clusterChat(t, front, "same", 200); !strings.Contains(reply, "local fallback") {
		t.Fatal(reply)
	}
	clusterChat(t, front, "worker-only", 404)
	master.cluster.mu.Lock()
	defer master.cluster.mu.Unlock()
	if len(master.cluster.pending) != 0 || len(master.cluster.peers) != 0 {
		t.Fatal("stale peer or request")
	}
}

func TestClusterConcurrentColdRequests(t *testing.T) {
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, masterConfig(), local)
	model := nativeEntry(t, "cold", 0)
	var loaders []*recordingLoader
	for range 2 {
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
		loaders = append(loaders, loader)
		worker, back := testRouter(t, workerConfig(front), loader, model)
		joinWorker(t, worker, back)
	}
	var wg sync.WaitGroup
	for range 20 {
		wg.Go(func() {
			resp, err := front.Client().Post(front.URL+"/v1/chat/completions", "application/json", strings.NewReader(chatBody("cold", false)))
			if err != nil {
				t.Error(err)
				return
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != 200 {
				t.Error(resp.Status)
			}
		})
	}
	wg.Wait()
	if loaders[0].startCount()+loaders[1].startCount() != 1 {
		t.Fatal("cold requests split across workers")
	}
}

func TestClusterRealtime(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" || r.Header.Get(digestHeader) != "" || r.URL.Path != "/v1/realtime" {
			t.Error("internal metadata leaked")
		}
		c, b, err := http.NewResponseController(w).Hijack()
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = c.Close() }()
		_, _ = b.WriteString("HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n")
		_ = b.Flush()
		_, _ = io.CopyN(c, b, 2)
	}))
	defer up.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	cfg := masterConfig()
	cfg.APIKey = "test"
	_, front := testRouter(t, cfg, loader)
	worker, back := testRouter(t, workerConfig(front), nativeLoader{loader, up.URL}, nativeEntry(t, "org/voice", Realtime))
	joinWorker(t, worker, back)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	resp, err := front.Client().Do(realtimeRequest(front.URL).WithContext(ctx))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	stream, ok := resp.Body.(io.ReadWriteCloser)
	if !ok || resp.StatusCode != 101 {
		t.Fatal(resp.Status)
	}
	if _, err := stream.Write([]byte("hi")); err != nil {
		t.Fatal(err)
	}
	var reply [2]byte
	if _, err := io.ReadFull(stream, reply[:]); err != nil || string(reply[:]) != "hi" {
		t.Fatal(err, reply)
	}
}

func TestClusterNoReplayAfterDelivery(t *testing.T) {
	model := nativeEntry(t, "same", 0)
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, front := testRouter(t, masterConfig(), local, model)
	received := make(chan struct{}, 1)
	broken := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		received <- struct{}{}
		panic(http.ErrAbortHandler)
	}))
	defer broken.Close()
	state := master.localState([]CatalogEntry{model})
	o := state.Models["same"]
	o.Model.Status = StatusReady
	state.Models["same"] = o
	master.cluster.mu.Lock()
	master.cluster.peers[broken.URL] = &peer{address: broken.URL, session: "test", state: state, expires: time.Now().Add(peerLifetime)}
	master.cluster.mu.Unlock()
	clusterChat(t, front, "same", 502)
	if len(received) != 1 || local.startCount() != 0 {
		t.Fatal("request replayed or misrouted")
	}
	clusterChat(t, front, "same", 200)
	if local.startCount() != 1 {
		t.Fatal("unreachable worker remained eligible")
	}
}

func TestClusterOperatorStatus(t *testing.T) {
	a := nativeEntry(t, "demo", 0)
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, front := testRouter(t, masterConfig(), local, a)
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	worker, back := testRouter(t, workerConfig(front), other, a)
	lease, err := worker.sched.Acquire(t.Context(), a)
	if err != nil {
		t.Fatal(err)
	}
	defer lease.Release()
	leave := joinWorker(t, worker, back)
	get := func(path string) MetricsSnapshot {
		t.Helper()
		resp, err := front.Client().Get(front.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = resp.Body.Close() }()
		data, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range []string{worker.cluster.session, joinSecret, a.Workload.ModelSet.SetDigest, "/models/"} {
			if strings.Contains(string(data), s) {
				t.Fatal("private worker metadata in metrics")
			}
		}
		var metrics MetricsSnapshot
		if err := json.Unmarshal(data, &metrics); err != nil {
			t.Fatal(err)
		}
		return metrics
	}
	if get("/metrics?format=json").Cluster != nil {
		t.Fatal("topology exposed by default")
	}
	c := get("/metrics?format=json&cluster=1").Cluster
	address := strings.TrimPrefix(back.URL, "http://")
	if c == nil || len(c.Nodes) != 2 || c.Nodes[1].Active != 1 || c.Nodes[1].Occupied != 1 || len(c.Models) != 1 || len(c.Models[0].Providers) != 2 || len(c.Models[0].Ready) != 1 || c.Models[0].Ready[0] != address {
		t.Fatal(c)
	}
	req := httptest.NewRequest("GET", "http://localhost/metrics?format=json&cluster=1", nil)
	req = req.WithContext(context.WithValue(req.Context(), http.LocalAddrContextKey, &net.TCPAddr{IP: net.ParseIP("127.0.0.1")}))
	req.RemoteAddr = "192.0.2.5:1234"
	rec := httptest.NewRecorder()
	master.Handler().ServeHTTP(rec, req)
	if strings.Contains(rec.Body.String(), address) {
		t.Fatal("remote client received worker topology")
	}
	leave()
	if got := master.ClusterStatus(); len(got.Nodes) != 1 || got.Models[0].Status != StatusUnloaded {
		t.Fatal(got)
	}
}

func TestClusterWithoutCredentialsIsLoopbackOnly(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, Config{Cluster: ClusterConfig{Master: true}}, loader)
	worker, back := testRouter(t, Config{Cluster: ClusterConfig{Join: front.URL}}, loader, nativeEntry(t, "local", 0))
	joinWorker(t, worker, back)
	if len(clusterList(t, front)) != 1 {
		t.Fatal("loopback worker unavailable")
	}
	for _, remote := range []string{"192.0.2.1:8111", "[2001:db8::1]:8000"} {
		req := httptest.NewRequest("POST", "/", nil)
		req.RemoteAddr = remote
		w := httptest.NewRecorder()
		clusterAuth("", func(http.ResponseWriter, *http.Request) { t.Fatal("remote heartbeat accepted") })(w, req)
		if w.Code != http.StatusUnauthorized {
			t.Fatal(w.Code)
		}
	}
	for _, cfg := range []ClusterConfig{{Master: true}, {Join: "http://127.0.0.1:8080"}} {
		if cfg.Validate("::", "api") == nil {
			t.Fatal("wildcard requires token")
		}
		if err := cfg.Validate("::1", ""); err != nil {
			t.Fatal(err)
		}
	}
	if err := (ClusterConfig{Join: "http://192.0.2.1:8080"}).Validate("localhost", ""); err == nil {
		t.Fatal("remote master requires token")
	}
}

func TestClusterLocalSpareSlotDuringActiveRequest(t *testing.T) {
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	cfg := masterConfig()
	cfg.MaxLoaded = 2
	a, b, c := nativeEntry(t, "a", 0), nativeEntry(t, "b", 0), nativeEntry(t, "c", 0)
	master, front := testRouter(t, cfg, local, a, b)
	worker, back := testRouter(t, workerConfig(front), other, b, c)
	lease, err := worker.sched.Acquire(t.Context(), c)
	if err != nil {
		t.Fatal(err)
	}
	lease.Release()
	joinWorker(t, worker, back)
	_, remote, done, ok := master.resolve(inferenceRoutes[0], httptest.NewRecorder(), httptest.NewRequest("POST", "/", nil), "a", "")
	if !ok || remote != nil {
		t.Fatal("expected local assignment")
	}
	defer done()
	active, err := master.sched.Acquire(t.Context(), a)
	if err != nil {
		t.Fatal(err)
	}
	defer active.Release()
	clusterChat(t, front, "b", 200)
	if local.startCount() != 2 || other.startCount() != 1 {
		t.Fatal("evicted worker despite spare local slot")
	}
}

func TestClusterLeaveSupersedesHeartbeat(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, _ := testRouter(t, masterConfig(), loader)
	started, resume := make(chan struct{}), make(chan struct{})
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(started)
		<-resume
		_ = json.NewEncoder(w).Encode(nodeState{Models: map[string]offer{}, MaxLoaded: 1})
	}))
	defer worker.Close()
	unblock := sync.OnceFunc(func() { close(resume) })
	defer unblock()
	body, _ := json.Marshal(heartbeat{Port: worker.Listener.Addr().(*net.TCPAddr).Port, Session: strings.Repeat("a", 32)})
	send := func(method string) int {
		req := httptest.NewRequest(method, clusterPath+"/heartbeat", strings.NewReader(string(body)))
		req.RemoteAddr = "127.0.0.1:12345"
		w := httptest.NewRecorder()
		master.acceptHeartbeat(w, req)
		return w.Code
	}
	done := make(chan int, 1)
	go func() { done <- send("POST") }()
	select {
	case <-started:
	case <-time.After(3 * time.Second):
		t.Fatal("missing worker callback")
	}
	if send("DELETE") != 204 {
		t.Fatal("leave failed")
	}
	unblock()
	if <-done != 409 || len(master.ClusterStatus().Nodes) != 1 {
		t.Fatal("late callback resurrected worker")
	}
}

func TestClusterRealtimeFailure(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	cfg := masterConfig()
	cfg.APIKey = "test"
	master, front := testRouter(t, cfg, loader)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "private diagnostics", http.StatusTooManyRequests)
	}))
	defer worker.Close()
	state := master.localState([]CatalogEntry{nativeEntry(t, "org/voice", Realtime)})
	master.cluster.peers[worker.URL] = &peer{address: worker.URL, session: "example", expires: time.Now().Add(peerLifetime), state: state}
	for _, want := range []int{429, 502, 404} {
		resp, err := front.Client().Do(realtimeRequest(front.URL))
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil || resp.StatusCode != want || strings.Contains(string(data), "private diagnostics") {
			t.Fatalf("expected %d, got %s %s", want, resp.Status, data)
		}
		worker.Close()
	}
}

func TestClusterDialFailureReleasesBeforeFallback(t *testing.T) {
	gate, _ := newGateLoader(t)
	model := nativeEntry(t, "same", 0)
	master, front := testRouter(t, masterConfig(), gate, model)
	unblock := sync.OnceFunc(gate.open)
	defer unblock()
	remoteModel := model
	remoteModel.NativeAPIs = Messages
	state := master.localState([]CatalogEntry{remoteModel})
	o := state.Models["same"]
	o.Model.Status = StatusReady
	state.Models["same"] = o
	dead := httptest.NewServer(http.NotFoundHandler())
	dead.Close()
	add := func() {
		master.cluster.mu.Lock()
		defer master.cluster.mu.Unlock()
		master.cluster.peers[dead.URL] = &peer{address: dead.URL, state: state, session: "test", expires: time.Now().Add(peerLifetime)}
	}
	add()
	resp := postJSON(t, front, "/v1/messages", chatBody("same", false))
	_ = resp.Body.Close()
	if resp.StatusCode != 503 {
		t.Fatalf("retry lacked endpoint: %s", resp.Status)
	}
	add()
	done := make(chan int, 1)
	go func() {
		resp, err := front.Client().Post(front.URL+"/v1/chat/completions", "application/json", strings.NewReader(chatBody("same", false)))
		if err != nil {
			done <- 0
			return
		}
		_ = resp.Body.Close()
		done <- resp.StatusCode
	}()
	until := time.Now().Add(3 * time.Second)
	for gate.startCount() == 0 {
		if time.Now().After(until) {
			t.Fatal("fallback never started")
		}
		time.Sleep(5 * time.Millisecond)
	}
	master.cluster.mu.Lock()
	for key := range master.cluster.pending {
		if key.address != "" {
			t.Error("dead worker still has pending request")
		}
	}
	master.cluster.mu.Unlock()
	unblock()
	if <-done != 200 {
		t.Fatal("fallback failed")
	}
}

func TestClusterDrainNotification(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	cfg := Config{Cluster: ClusterConfig{Join: "http://localhost:8000"}, MinResidency: time.Nanosecond}
	a := nativeEntry(t, "a", 0)
	worker, _ := testRouter(t, cfg, loader, a)
	active, err := worker.sched.Acquire(t.Context(), a)
	if err != nil {
		t.Fatal(err)
	}
	defer active.Release()
	select {
	case <-worker.cluster.changed:
	default:
	}
	worker.sched.mu.Lock()
	marked := worker.sched.makeRoomLocked()
	worker.sched.mu.Unlock()
	if !marked {
		t.Fatal("expected active slot to drain")
	}
	select {
	case <-worker.cluster.changed:
	default:
		t.Fatal("no drain notification")
	}
	state := worker.localState([]CatalogEntry{a})
	p := provider{node: &peer{state: state}, offer: state.Models["a"]}
	if priority, _ := worker.cluster.score(p); priority != 6 {
		t.Fatal("draining replica still preferred")
	}
}

func TestClusterDigestMatchesAcrossSymlinkPaths(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	sha := strings.Repeat("c", 64)
	makeSymlinkEntry := func(publicID, relPath, symlinkTarget string) CatalogEntry {
		e := nativeEntry(t, publicID, 0)
		members := []store.FileMember{{
			Role:          "model",
			RelativePath:  relPath,
			Size:          12345,
			SHA256:        sha,
			SymlinkTarget: symlinkTarget,
		}}
		d, err := store.ComputeSetDigest(members)
		if err != nil {
			t.Fatal(err)
		}
		e.Workload.ModelSet.Format = "gguf"
		e.Workload.ModelSet.Members = members
		e.Workload.ModelSet.SetDigest = d
		return e
	}
	masterEntry := makeSymlinkEntry("shared", "model.gguf", "/mnt/storage/models/model.gguf")
	workerEntry := makeSymlinkEntry("shared", "Q4_K_M/model.gguf", "/home/user/models/model.gguf")
	if masterEntry.Workload.ModelSet.SetDigest == workerEntry.Workload.ModelSet.SetDigest {
		t.Fatal("expected distinct local store SetDigests for different symlink targets")
	}
	master, front := testRouter(t, masterConfig(), loader, masterEntry, nativeEntry(t, "busy", 0))
	worker, back := testRouter(t, workerConfig(front), loader, workerEntry)
	joinWorker(t, worker, back)
	st := master.ClusterStatus()
	foundTwo := false
	for _, m := range st.Models {
		if m.ID == "shared" && len(m.Providers) == 2 {
			foundTwo = true
		}
	}
	if !foundTwo {
		t.Fatalf("expected 2 providers for shared symlink replica, got %+v", st.Models)
	}
	// Occupy master so "shared" must route to the idle worker and pass digest check.
	clusterChat(t, front, "busy", http.StatusOK)
	clusterChat(t, front, "shared", http.StatusOK)
	if worker.sched.statusFor(workerEntry) != StatusReady {
		t.Fatal("expected shared request to load on the idle worker")
	}
	if master.sched.statusFor(masterEntry) == StatusReady {
		t.Fatal("master unexpectedly evicted busy model for shared")
	}
}
