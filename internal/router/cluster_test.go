package router

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"os"
	"regexp"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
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

func TestClusterHeartbeatOmitsLocalConstraints(t *testing.T) {
	t.Parallel()
	verify := pendingEntry(t, "a")
	failed := pendingEntry(t, "b")
	failed.Verifying, failed.ProvisionError = false, "unavailable"
	missing := pendingEntry(t, "c")
	missing.Verifying = false
	ready := provisionedEntry(t, "d")
	rt, _ := testRouter(t, masterConfig(), &benchLoader{}, ready, missing, failed, verify)
	for _, origin := range []string{"", "peer"} {
		st := rt.advertisedState(origin)
		if !st.valid() || st.expected != nil || st.resident != nil || len(st.Models) != 1 || st.Models["d"].Model.ID != "d" {
			t.Fatalf("unexpected heartbeat for origin %q: %+v", origin, st)
		}
	}
	models := rt.clusterModels([]CatalogEntry{ready, missing, failed, verify})
	if len(models) != 3 || models[0].ID != "a" || !models[0].Verifying ||
		models[1].ID != "b" || models[1].Status != StatusFailed || models[2].ID != "d" {
		t.Fatalf("wrong local status after building heartbeat: %+v", models)
	}
}

func TestClusterForwardedDigestAfterReload(t *testing.T) {
	t.Parallel()
	entry := provisionedEntry(t, "same")
	entry.Workload.ModelSet.Members = []store.FileMember{
		{Role: "weights", RelativePath: "model.gguf", Size: 1024, SHA256: strings.Repeat("a", 64)},
	}
	rt, _ := testRouter(t, Config{}, &benchLoader{}, entry)
	before, _ := rt.catalog.Get(entry.PublicID)
	oldDigest := clusterDigest(before.Workload)
	// Reuse both the public ID and local set digest. The portable identity
	// must still be validated against the specific request's members.
	entry.Workload.ModelSet.Members[0].SHA256 = strings.Repeat("b", 64)
	if err := rt.ReloadCatalog(entry); err != nil {
		t.Fatal(err)
	}
	newDigest := clusterDigest(entry.Workload)
	if newDigest == oldDigest || rt.catalog.clusterDigestFor(before) != oldDigest {
		t.Fatal("reload changed the digest of an already resolved workload")
	}
	route := inferenceRoutes[0]
	req := httptest.NewRequest(route.method(), clusterPath+route.path, nil)
	req.Pattern = route.method() + " " + clusterPath + route.path
	for _, digest := range []string{oldDigest, newDigest} {
		req.Header.Set(digestHeader, digest)
		rec := httptest.NewRecorder()
		_, _, _, ok := rt.resolve(route, rec, req, entry.PublicID, nil, affinityHint{})
		if ok != (digest == newDigest) || !ok && rec.Code != http.StatusConflict {
			t.Fatalf("wrong forwarded identity decision: accepted=%v status=%d", ok, rec.Code)
		}
	}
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
	// Register once so no concurrent renewal can supersede the snapshot
	// whose removal is asserted below. The next test covers that race.
	payload, _ := json.Marshal(heartbeat{Session: worker.cluster.session, Port: back.Listener.Addr().(*net.TCPAddr).Port})
	req := httptest.NewRequest("POST", clusterPath+"/heartbeat", bytes.NewReader(payload))
	req.RemoteAddr = back.Listener.Addr().String()
	rec := httptest.NewRecorder()
	master.acceptHeartbeat(rec, req)
	if rec.Code != http.StatusNoContent {
		t.Fatal(rec.Body.String())
	}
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

func TestClusterDialFailureSkipsRenewedAddress(t *testing.T) {
	model := nativeEntry(t, "same", 0)
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "local fallback"}})
	master, front := testRouter(t, masterConfig(), loader, model)
	state := master.localState([]CatalogEntry{model})
	o := state.Models["same"]
	o.Model.Status = StatusReady
	state.Models["same"] = o
	const addr = "127.0.0.1:1"
	warm := &peer{address: "http://" + addr, session: "test", expires: time.Now().Add(peerLifetime), state: state}
	master.cluster.peers[warm.address] = warm
	// Publish a fresh snapshot while the original dial is in flight.
	// Other requests may use it, but this one must try a different host.
	var attempts atomic.Int32
	dialer := &net.Dialer{}
	master.transport.DialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		if address != addr {
			return dialer.DialContext(ctx, network, address)
		}
		attempts.Add(1)
		renewed := *warm
		master.cluster.mu.Lock()
		master.cluster.peers[warm.address] = &renewed
		master.cluster.mu.Unlock()
		return nil, &net.OpError{Op: "dial", Net: network, Err: io.ErrClosedPipe}
	}
	if reply := clusterChat(t, front, "same", 200); !strings.Contains(reply, "local fallback") || attempts.Load() != 1 {
		t.Fatalf("dials=%d reply=%s", attempts.Load(), reply)
	}
	master.cluster.mu.Lock()
	defer master.cluster.mu.Unlock()
	if master.cluster.peers[warm.address] == nil {
		t.Fatal("lost the newer registration")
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
	t.Run("grouped", func(t *testing.T) { testClusterRealtime(t, false) })
	t.Run("prefixed", func(t *testing.T) { testClusterRealtime(t, true) })
}
func testClusterRealtime(t *testing.T, prefix bool) {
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
	cfg.Cluster.PrefixWorkerModels = prefix
	_, front := testRouter(t, cfg, loader)
	worker, back := testRouter(t, workerConfig(front), nativeLoader{loader, up.URL}, nativeEntry(t, "org/voice", Realtime))
	joinWorker(t, worker, back)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	req := realtimeRequest(front.URL).WithContext(ctx)
	if prefix {
		host, _ := os.Hostname()
		q := req.URL.Query()
		q.Set("model", workerPrefix(host, back.URL)+"org/voice")
		req.URL.RawQuery = q.Encode()
	}
	resp, err := front.Client().Do(req)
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
	body := clusterChat(t, front, "same", 502)
	if !strings.Contains(body, "serving node closed the connection") || strings.Contains(body, broken.URL) {
		t.Fatalf("unexpected peer disconnect diagnostic: %s", body)
	}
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
	_, remote, done, ok := master.resolve(inferenceRoutes[0], httptest.NewRecorder(), httptest.NewRequest("POST", "/", nil), "a", nil, affinityHint{})
	if !ok || remote != nil {
		t.Fatal("expected local assignment")
	}
	defer done(affinityNeutral)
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
	if priority, _ := worker.cluster.score(p, false, false); priority != preferDraining {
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

func TestClusterDigestDuplicateGGUFBasenamesAndSafetensors(t *testing.T) {
	shaA := strings.Repeat("a", 64)
	shaB := strings.Repeat("b", 64)
	shaProj := strings.Repeat("p", 64)

	makeSet := func(format string, members []store.FileMember) CatalogEntry {
		e := nativeEntry(t, "m", 0)
		d, err := store.ComputeSetDigest(members)
		if err != nil {
			t.Fatal(err)
		}
		e.Workload.ModelSet.Format = format
		e.Workload.ModelSet.Members = members
		e.Workload.ModelSet.SetDigest = d
		return e
	}

	// Colliding GGUF basenames must still strip SymlinkTarget by falling back
	// to original RelativePath instead of host-specific SetDigest.
	m1 := makeSet("gguf", []store.FileMember{
		{Role: "model", RelativePath: "a/model.gguf", Size: 10, SHA256: shaA, SymlinkTarget: "/host1/a/model.gguf"},
		{Role: "model", RelativePath: "b/model.gguf", Size: 20, SHA256: shaB, SymlinkTarget: "/host1/b/model.gguf"},
	})
	m2 := makeSet("gguf", []store.FileMember{
		{Role: "model", RelativePath: "a/model.gguf", Size: 10, SHA256: shaA, SymlinkTarget: "/host2/a/model.gguf"},
		{Role: "model", RelativePath: "b/model.gguf", Size: 20, SHA256: shaB, SymlinkTarget: "/host2/b/model.gguf"},
	})
	if m1.Workload.ModelSet.SetDigest == m2.Workload.ModelSet.SetDigest {
		t.Fatal("expected distinct local SetDigests for different symlink targets")
	}
	if clusterDigest(m1.Workload) != clusterDigest(m2.Workload) {
		t.Fatalf("expected colliding GGUF basenames to match across symlink targets: %s != %s", clusterDigest(m1.Workload), clusterDigest(m2.Workload))
	}

	// Changing projector hash must produce a distinct cluster digest.
	withProj1 := makeSet("gguf", []store.FileMember{
		{Role: "model", RelativePath: "model.gguf", Size: 10, SHA256: shaA},
		{Role: "mmproj", RelativePath: "proj.gguf", Size: 5, SHA256: shaProj},
	})
	withProj2 := makeSet("gguf", []store.FileMember{
		{Role: "model", RelativePath: "model.gguf", Size: 10, SHA256: shaA},
		{Role: "mmproj", RelativePath: "proj.gguf", Size: 5, SHA256: strings.Repeat("q", 64)},
	})
	if clusterDigest(withProj1.Workload) == clusterDigest(withProj2.Workload) {
		t.Fatal("expected changed projector SHA256 to change clusterDigest")
	}

	// Safetensors preserves RelativePath while still stripping SymlinkTarget.
	st1 := makeSet("safetensors", []store.FileMember{
		{Role: "weights", RelativePath: "sub/model.safetensors", Size: 10, SHA256: shaA, SymlinkTarget: "/host1/sub/model.safetensors"},
	})
	st2 := makeSet("safetensors", []store.FileMember{
		{Role: "weights", RelativePath: "sub/model.safetensors", Size: 10, SHA256: shaA, SymlinkTarget: "/host2/sub/model.safetensors"},
	})
	stOtherPath := makeSet("safetensors", []store.FileMember{
		{Role: "weights", RelativePath: "other/model.safetensors", Size: 10, SHA256: shaA},
	})
	if clusterDigest(st1.Workload) != clusterDigest(st2.Workload) {
		t.Fatal("expected safetensors replicas with different symlink targets to match")
	}
	if clusterDigest(st1.Workload) == clusterDigest(stOtherPath.Workload) {
		t.Fatal("expected safetensors relative path difference to remain distinct")
	}
}

func TestClusterForwardedHeaderTimeoutAndBodyBudget(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "local-ok"}})
	localModel := nativeEntry(t, "local-ok", 0)
	hungModel := nativeEntry(t, "hung-remote", 0)

	cfg := masterConfig()
	cfg.LoadTimeout = 120 * time.Millisecond
	cfg.MaxRequestBodyBytes = 256
	cfg.MaxConcurrentBodyBytes = 256
	master, front := testRouter(t, cfg, loader, localModel)

	hungCat, err := NewCatalog(hungModel)
	if err != nil {
		t.Fatal(err)
	}
	worker, err := NewRouter(workerConfig(front), hungCat, loader)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = worker.Close(context.Background()) })

	entered := make(chan struct{}, 1)
	releaseHung := make(chan struct{})
	defer close(releaseHung)
	var hits atomic.Int32
	hungSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == clusterPath+"/v1/chat/completions" {
			hits.Add(1)
			_, _ = io.Copy(io.Discard, r.Body)
			select {
			case entered <- struct{}{}:
			default:
			}
			select {
			case <-releaseHung:
			case <-r.Context().Done():
			}
			return
		}
		worker.Handler().ServeHTTP(w, r)
	}))
	t.Cleanup(hungSrv.Close)
	joinWorker(t, worker, hungSrv)

	pad := strings.Repeat("x", 160)
	hungBody := `{"model":"hung-remote","messages":[{"role":"user","content":"` + pad + `"}]}`
	okBody := `{"model":"local-ok","messages":[{"role":"user","content":"` + pad + `"}]}`

	hungRes := make(chan int, 1)
	go func() {
		resp := postJSON(t, front, "/v1/chat/completions", hungBody)
		_ = resp.Body.Close()
		hungRes <- resp.StatusCode
	}()

	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("hung worker never received forwarded request")
	}

	// Body budget must already be released once the remote request body was
	// transmitted, so another >50%-budget request to a healthy node succeeds
	// while the hung worker is still waiting for response headers.
	resp := postJSON(t, front, "/v1/chat/completions", okBody)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("healthy request while remote worker hung = %d, want 200 (body budget pinned)", resp.StatusCode)
	}

	select {
	case code := <-hungRes:
		if code != http.StatusGatewayTimeout {
			t.Fatalf("hung remote request = %d, want 504", code)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("hung remote request did not time out")
	}
	if hits.Load() != 1 {
		t.Fatalf("hung remote request hits = %d, want 1 (must not replay)", hits.Load())
	}
	if len(master.ClusterStatus().Nodes) != 1 {
		t.Fatalf("expected timed-out worker to be evicted, nodes=%+v", master.ClusterStatus().Nodes)
	}
}

func TestClusterAliasConflictAvoidedOnAliasSensitiveRoutes(t *testing.T) {
	makeUpstream := func(tag string) *httptest.Server {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch r.URL.Path {
			case "/completion":
				_, _ = io.WriteString(w, `{"content":"`+tag+`","stop":true}`)
			case "/v1/chat/completions":
				_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"`+tag+`"}}]}`)
			default:
				http.NotFound(w, r)
			}
		}))
		t.Cleanup(srv.Close)
		return srv
	}
	loaderA, _ := newRecordingLoader(t, fake.LoaderConfig{})
	loaderB, _ := newRecordingLoader(t, fake.LoaderConfig{})
	upA, upB := makeUpstream("w1"), makeUpstream("w2")

	sharedA := nativeEntry(t, "alias-a", LlamaCompletion)
	sharedB := sharedA
	sharedB.PublicID = "alias-b"
	sharedB.Workload.PublicModelID = "alias-b"
	if sharedA.Workload.ResidencyKey() != sharedB.Workload.ResidencyKey() {
		t.Fatal("test setup requires shared ResidencyKey across alias-a and alias-b")
	}

	master, front := testRouter(t, masterConfig(), loaderA, nativeEntry(t, "master-only", 0))
	worker1, back1 := testRouter(t, workerConfig(front), nativeLoader{loaderA, upA.URL}, sharedA, sharedB)
	worker2, back2 := testRouter(t, workerConfig(front), nativeLoader{loaderB, upB.URL}, sharedB)
	joinWorker(t, worker1, back1)
	joinWorker(t, worker2, back2)

	// Load alias-a on worker1 (only provider of alias-a).
	respA := postJSON(t, front, "/completion", `{"model":"alias-a","prompt":"hi"}`)
	_ = respA.Body.Close()
	if respA.StatusCode != http.StatusOK {
		t.Fatalf("alias-a /completion = %d, want 200", respA.StatusCode)
	}
	// Wait for worker1's batched residency snapshot (50ms) to reach master.
	deadline := time.Now().Add(2 * time.Second)
	for {
		ready := false
		for _, m := range master.ClusterStatus().Models {
			if m.ID == "alias-a" && m.Status == StatusReady {
				ready = true
				break
			}
		}
		if ready {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("timed out waiting for master to observe alias-a ready on worker1")
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Non-alias-sensitive /v1/chat/completions for alias-b should still reuse
	// warm worker1 without loading worker2.
	if reply := clusterChat(t, front, "alias-b", http.StatusOK); !strings.Contains(reply, "w1") {
		t.Fatalf("expected chat for alias-b to reuse warm worker1, got %q", reply)
	}
	if worker2.sched.statusFor(sharedB) == StatusReady {
		t.Fatal("chat request unnecessarily loaded worker2")
	}

	// Alias-sensitive /completion for alias-b must avoid worker1 (which would
	// 409 due to resident alias-a) and route cleanly to worker2.
	respB := postJSON(t, front, "/completion", `{"model":"alias-b","prompt":"hi"}`)
	bodyB, _ := io.ReadAll(respB.Body)
	_ = respB.Body.Close()
	if respB.StatusCode != http.StatusOK || !strings.Contains(string(bodyB), "w2") {
		t.Fatalf("alias-b /completion = %d (%s), want 200 via worker2", respB.StatusCode, bodyB)
	}
	if worker2.sched.statusFor(sharedB) != StatusReady {
		t.Fatal("expected alias-b /completion to load on worker2")
	}
}

func TestClusterMalformedNativeQueryRejectedBeforeForwarding(t *testing.T) {
	localLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	remoteLoader, _ := newRecordingLoader(t, fake.LoaderConfig{})

	localEntry := nativeEntry(t, "local-comp", LlamaCompletion)
	remoteEntry := nativeEntry(t, "remote-comp", LlamaCompletion)

	_, front := testRouter(t, masterConfig(), localLoader, localEntry)
	worker, back := testRouter(t, workerConfig(front), remoteLoader, remoteEntry)
	joinWorker(t, worker, back)

	for _, id := range []string{"local-comp", "remote-comp"} {
		resp := postJSON(t, front, "/completion?autoload=false;invalid", `{"model":"`+id+`","prompt":"hi"}`)
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("%s malformed query = %d (%s), want 400", id, resp.StatusCode, body)
		}
	}
	if localLoader.startCount() != 0 || remoteLoader.startCount() != 0 {
		t.Fatalf("malformed query triggered load: local=%d remote=%d", localLoader.startCount(), remoteLoader.startCount())
	}
}

func TestClusterPrefixWorkerModels(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.PrefixWorkerModels = true
	local, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "home"}})
	model := nativeEntry(t, "org/model", 0)
	master, front := testRouter(t, cfg, local, model)
	expected := map[string]string{"org/model": "home"}
	for _, reply := range []string{"first-worker", "second-worker"} {
		loader, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: reply}})
		worker, back := testRouter(t, workerConfig(front), loader, model)
		joinWorker(t, worker, back)
		host, _ := os.Hostname()
		expected[workerPrefix(host, back.URL)+model.PublicID] = reply
	}
	list := clusterList(t, front)
	status := master.ClusterStatus()
	if len(list) != 3 || len(status.Models) != 3 {
		t.Fatal(list, status)
	}
	for i, m := range list {
		if status.Models[i].ID != m.ID || len(status.Models[i].Providers) != 1 {
			t.Fatal(status.Models[i])
		}
		resp, err := front.Client().Get(front.URL + "/v1/models/" + m.ID)
		if err != nil {
			t.Fatal(err)
		}
		var single modelEntryJSON
		err = json.NewDecoder(resp.Body).Decode(&single)
		_ = resp.Body.Close()
		if err != nil || resp.StatusCode != 200 || single.ID != m.ID {
			t.Fatal(resp.Status, err, single.ID)
		}
		if want := expected[m.ID]; want == "" || !strings.Contains(clusterChat(t, front, m.ID, 200), want) {
			t.Fatalf("wrong provider for %q, want %q", m.ID, want)
		}
	}
}

func TestWorkerPrefix(t *testing.T) {
	addr := "http://127.0.0.1:8080"
	prefix := workerPrefix("GPU_1.example.com", addr)
	if !regexp.MustCompile(`^gpu-1-[a-f0-9]{8}/$`).MatchString(prefix) || prefix != workerPrefix("gpu-1", addr) || prefix == workerPrefix("gpu-1", addr+"1") || !strings.HasPrefix(workerPrefix("", addr), "worker-") {
		t.Fatal(prefix)
	}
}

func TestClusterMultipartPrefix(t *testing.T) {
	const prefix = "gpu-12345678/"
	const id = prefix + "org/model"
	var b bytes.Buffer
	mw := multipart.NewWriter(&b)
	if err := mw.WriteField("prompt", id); err != nil {
		t.Fatal(err)
	}
	if err := mw.WriteField("model", id); err != nil {
		t.Fatal(err)
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest("POST", "/", nil)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	reader, n, err := stripMultipartPrefix(req, b.Bytes(), id, "org/model")
	if err != nil {
		t.Fatal(err)
	}
	got, err := io.ReadAll(reader)
	pos := strings.LastIndex(b.String(), id)
	if err != nil || int64(len(got)) != n || string(got) != b.String()[:pos]+b.String()[pos+len(prefix):] {
		t.Fatal(err, string(got))
	}
}

func TestClusterPrefixedUploads(t *testing.T) {
	for _, tc := range []struct {
		name, path, field string
		encoded           bool
	}{
		{"image", "/v1/images/edits", "image", false},
		{"quoted-printable image", "/v1/images/edits", "image", true},
		{"transcription", "/v1/audio/transcriptions", "file", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const id = "org/model"
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := r.ParseMultipartForm(1024); err != nil {
					t.Error(err)
					return
				}
				if r.URL.Path != tc.path || r.FormValue("model") != id {
					t.Errorf("unexpected %s model %q", r.URL, r.FormValue("model"))
				}
				file, _, err := r.FormFile(tc.field)
				if err != nil {
					t.Error(err)
					return
				}
				defer func() { _ = file.Close() }()
				data, err := io.ReadAll(file)
				if err != nil || string(data) != "\x00\xffbinary" {
					t.Error("upload changed", err)
				}
				w.WriteHeader(200)
			}))
			defer upstream.Close()
			cfg := masterConfig()
			cfg.Cluster.PrefixWorkerModels = true
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
			_, front := testRouter(t, cfg, loader)
			entry := nativeEntry(t, id, Transcription)
			if tc.field == "image" {
				entry.Capabilities = imageCapabilities()
				entry.NativeAPIs = 0
			}
			worker, back := testRouter(t, workerConfig(front), nativeLoader{loader, upstream.URL}, entry)
			joinWorker(t, worker, back)
			models := clusterList(t, front)
			if len(models) != 1 || models[0].ID == id {
				t.Fatal(models)
			}
			var upload bytes.Buffer
			form := multipart.NewWriter(&upload)
			file, err := form.CreateFormFile(tc.field, "sample.wav")
			if err != nil {
				t.Fatal(err)
			}
			_, _ = io.WriteString(file, "\x00\xffbinary")
			if tc.encoded {
				part, err := form.CreatePart(textproto.MIMEHeader{"Content-Disposition": {`form-data; name="model"`}, "Content-Transfer-Encoding": {"quoted-printable"}})
				if err != nil {
					t.Fatal(err)
				}
				_, _ = io.WriteString(part, strings.Replace(models[0].ID, "/", "=2F=\r\n", 1))
			} else if err := form.WriteField("model", models[0].ID); err != nil {
				t.Fatal(err)
			}
			if err := form.Close(); err != nil {
				t.Fatal(err)
			}
			resp := postMultipart(t, front, tc.path, upload.Bytes(), form.FormDataContentType())
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != 200 {
				b, _ := io.ReadAll(resp.Body)
				t.Fatalf("%d %s", resp.StatusCode, b)
			}
		})
	}
}

func TestClusterPrefixLocalPrecedence(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.PrefixWorkerModels = true
	home, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "home"}})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, front := testRouter(t, cfg, home)
	model := nativeEntry(t, "org/model", 0)
	worker, back := testRouter(t, workerConfig(front), other, model)
	joinWorker(t, worker, back)
	models := clusterList(t, front)
	if len(models) != 1 {
		t.Fatal(models)
	}
	// Keep the digest identical so replica matching cannot mask a collision.
	model.PublicID = models[0].ID
	model.Workload.PublicModelID = model.PublicID
	if err := master.ReloadCatalog(model); err != nil {
		t.Fatal(err)
	}
	status := master.ClusterStatus()
	if len(status.Models) != 1 || strings.Join(status.Models[0].Providers, ",") != "local" {
		t.Fatal(status.Models)
	}
	if !strings.Contains(clusterChat(t, front, model.PublicID, 200), "home") {
		t.Fatal("expected local model")
	}
}

func TestClusterRejectsDuplicateWorkerPrefix(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.PrefixWorkerModels = true
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, _ := testRouter(t, cfg, loader)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(nodeState{Models: map[string]offer{}})
	}))
	defer worker.Close()
	h := heartbeat{Hostname: "gpu", Port: worker.Listener.Addr().(*net.TCPAddr).Port, Session: strings.Repeat("a", 32)}
	// Simulate a live peer with the same short tag.
	const addr = "http://127.0.0.1:1"
	master.cluster.mu.Lock()
	master.cluster.peers[addr] = &peer{address: addr, prefix: workerPrefix(h.Hostname, worker.URL), expires: time.Now().Add(peerLifetime)}
	master.cluster.mu.Unlock()
	data, _ := json.Marshal(h)
	req := httptest.NewRequest("POST", clusterPath+"/heartbeat", bytes.NewReader(data))
	req.RemoteAddr = "127.0.0.1:12345"
	w := httptest.NewRecorder()
	master.acceptHeartbeat(w, req)
	if w.Code != http.StatusConflict || len(master.ClusterStatus().Nodes) != 2 {
		t.Fatal(w.Code, w.Body.String())
	}
}

func TestClusterParallelSlotQueue(t *testing.T) {
	entry := nativeEntry(t, "demo", 0)
	entry.Workload.Options.ParallelSlots = 1
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, masterConfig(), loader, entry)
	first, err := rt.sched.Acquire(t.Context(), entry)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Release()
	second := acquireAsync(t, rt, entry, true)
	waitMetrics(t, rt, "parallel slot waiter", func(s MetricsSnapshot) bool {
		return s.QueuedWaiters == 1 && s.InFlightRequests == 1
	})
	if n := rt.ClusterStatus().Nodes[0]; n.Queued != 1 || n.Active != 1 {
		t.Fatalf("cluster node = %+v", n)
	}
	first.Release()
	awaitLease(t, second).Release()
	if n := rt.ClusterStatus().Nodes[0]; n.Queued != 0 || n.Active != 0 {
		t.Fatalf("after release: %+v", n)
	}
}

func TestClusterReplicateOnBusy(t *testing.T) {
	for _, tc := range []struct {
		name                                          string
		enable                                        bool
		slots                                         int
		cold, workerBusy, occupied, spare, wantRemote bool
	}{
		{name: "default queues", slots: 1},
		{name: "busy master", enable: true, slots: 1, wantRemote: true},
		{name: "busy worker", enable: true, slots: 1, workerBusy: true},
		{name: "free parallel slot", enable: true, slots: 2},
		{name: "engine managed", enable: true},
		{name: "cold default coalesces", cold: true, slots: 1},
		{name: "cold reservation", cold: true, enable: true, slots: 1, wantRemote: true},
		{name: "cold spare parallel slot", cold: true, enable: true, slots: 2},
		{name: "avoid eviction", enable: true, slots: 1, occupied: true},
		{name: "spare residency", enable: true, slots: 1, occupied: true, spare: true, wantRemote: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := masterConfig()
			cfg.Cluster.ReplicateOnBusy = tc.enable
			a, b := nativeEntry(t, "a", 0), nativeEntry(t, "b", 0)
			a.Workload.Options.ParallelSlots = tc.slots
			local, _ := newRecordingLoader(t, fake.LoaderConfig{})
			other, _ := newRecordingLoader(t, fake.LoaderConfig{})
			master, front := testRouter(t, cfg, local, a)
			wcfg := workerConfig(front)
			if tc.spare {
				wcfg.MaxLoaded = 2
			}
			worker, back := testRouter(t, wcfg, other, a, b)
			if tc.occupied {
				awaitLease(t, acquireAsync(t, worker, b, true)).Release()
			}
			if !tc.cold {
				host := master
				if tc.workerBusy {
					host = worker
				}
				active := awaitLease(t, acquireAsync(t, host, a, true))
				defer active.Release()
			}
			joinWorker(t, worker, back)
			choose := func() (bool, func(affinityOutcome)) {
				t.Helper()
				_, remote, release, ok := master.resolve(inferenceRoutes[0], httptest.NewRecorder(), httptest.NewRequest("POST", "/", nil), "a", nil, affinityHint{})
				if !ok {
					t.Fatal("no placement")
				}
				return remote != nil, release
			}
			if tc.cold {
				remote, release := choose()
				defer release(affinityNeutral)
				if remote {
					t.Fatal("expected local first assignment")
				}
			}
			remote, release := choose()
			defer release(affinityNeutral)
			if remote != tc.wantRemote {
				t.Fatalf("remote=%v, want %v", remote, tc.wantRemote)
			}
		})
	}
}

func TestClusterReplicateOnBusyHTTP(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.ReplicateOnBusy = true
	cfg.LoadTimeout = time.Second
	a := nativeEntry(t, "a", 0)
	a.Workload.Options.ParallelSlots = 1
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "worker reply"}})
	master, front := testRouter(t, cfg, local, a)
	worker, back := testRouter(t, workerConfig(front), other, a)
	joinWorker(t, worker, back)
	active := awaitLease(t, acquireAsync(t, master, a, true))
	defer active.Release()
	if reply := clusterChat(t, front, "a", 200); !strings.Contains(reply, "worker reply") {
		t.Fatal(reply)
	}
	if local.startCount() != 1 || other.startCount() != 1 {
		t.Fatal("expected one replica on each host")
	}
}

func TestClusterWorkerParallelSlotUpdates(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.ReplicateOnBusy = true
	a := nativeEntry(t, "a", 0)
	a.Workload.Options.ParallelSlots = 1
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, front := testRouter(t, cfg, local, a)
	worker, back := testRouter(t, workerConfig(front), other, a)
	awaitLease(t, acquireAsync(t, worker, a, true)).Release()
	joinWorker(t, worker, back)
	check := func(active, queued int, wantRemote bool) {
		t.Helper()
		deadline := time.Now().Add(2 * time.Second)
		for {
			node := master.ClusterStatus().Nodes[1]
			if node.Active == active && node.Queued == queued {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("worker state before heartbeat: %+v, want %d active and %d queued", node, active, queued)
			}
			time.Sleep(5 * time.Millisecond)
		}
		_, remote, release, ok := master.resolve(inferenceRoutes[0], httptest.NewRecorder(), httptest.NewRequest("POST", "/", nil), "a", nil, affinityHint{})
		if !ok {
			t.Fatal("no placement")
		}
		defer release(affinityNeutral)
		if (remote != nil) != wantRemote {
			t.Fatalf("expected remote=%v", wantRemote)
		}
	}
	check(0, 0, true)
	active := awaitLease(t, acquireAsync(t, worker, a, true))
	defer active.Release()
	check(1, 0, false)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		lease, err := worker.sched.Acquire(ctx, a)
		if err == nil {
			lease.Release()
		}
		done <- err
	}()
	check(1, 1, false)
	cancel()
	if err := <-done; err != context.Canceled {
		t.Fatalf("cancel: %v", err)
	}
	check(1, 0, false)
	active.Release()
	check(0, 0, true)
}

func TestClusterResidentOnlyWaiterOnDrain(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.ReplicateOnBusy = true
	cfg.MinResidency = time.Nanosecond
	cfg.LoadTimeout = 3 * time.Second
	a, b := nativeEntry(t, "a", LlamaCompletion), nativeEntry(t, "b", 0)
	a.Workload.Options.ParallelSlots = 1
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, front := testRouter(t, cfg, local, a, b)
	worker, back := testRouter(t, workerConfig(front), other, a)
	joinWorker(t, worker, back)
	active := awaitLease(t, acquireAsync(t, master, a, true))
	defer active.Release()

	// A resident-only request must wait locally even with an idle replica host.
	req := httptest.NewRequest("POST", "/completion?autoload=false", strings.NewReader(`{"model":"a","prompt":"hello"}`))
	req.Header.Set("Content-Type", "application/json")
	result := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		rec := httptest.NewRecorder()
		master.Handler().ServeHTTP(rec, req)
		result <- rec
	}()
	waitMetrics(t, master, "resident-only waiter", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })
	next := acquireAsync(t, master, b, true)
	select {
	case rec := <-result:
		if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "model_not_loaded") {
			t.Fatalf("drain returned %d: %s", rec.Code, rec.Body.String())
		}
	case <-time.After(time.Second):
		t.Fatal("resident-only request still waiting for the active stream to end")
	}
	if s := master.MetricsSnapshot(); s.InFlightRequests != 1 || s.QueuedWaiters != 1 || other.startCount() != 0 {
		t.Fatalf("active=%d queued=%d worker starts=%d", s.InFlightRequests, s.QueuedWaiters, other.startCount())
	}
	active.Release()
	awaitLease(t, next).Release()
}

func TestClusterFullReplicasPreferShorterModelQueue(t *testing.T) {
	c := &cluster{cfg: ClusterConfig{ReplicateOnBusy: true}}
	score := func(slots, requests, busy int) int {
		t.Helper()
		p := provider{
			node:  &peer{state: nodeState{Busy: busy}},
			offer: offer{Model: modelEntryJSON{ID: "a", Status: StatusReady}, ParallelSlots: slots, Requests: requests},
		}
		priority, load := c.score(p, false, true)
		if priority != preferQueue {
			t.Fatalf("expected full replica, got rank %d", priority)
		}
		return load
	}
	// The four-slot host has unrelated traffic but no waiters for A.
	if score(4, 4, 10) >= score(1, 2, 2) {
		t.Fatal("unrelated requests outweighed the shorter queue for model A")
	}
}

func TestClusterBusyPrefixedWorkerStaysPinned(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.PrefixWorkerModels = true
	cfg.Cluster.ReplicateOnBusy = true
	a := nativeEntry(t, "org/model", 0)
	a.Workload.Options.ParallelSlots = 1
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "pinned reply"}})
	master, front := testRouter(t, cfg, local, a)
	worker, back := testRouter(t, workerConfig(front), other, a)
	joinWorker(t, worker, back)
	host, _ := os.Hostname()
	id := workerPrefix(host, back.URL) + a.PublicID
	request := func(model string) *http.Request {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(chatBody(model, false)))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Session-ID", "same-session")
		return req
	}
	first := httptest.NewRecorder()
	master.Handler().ServeHTTP(first, request(id))
	if first.Code != 200 || !strings.Contains(first.Body.String(), "pinned reply") {
		t.Fatal("failed to bind prefixed session")
	}
	active := awaitLease(t, acquireAsync(t, worker, a, true))
	defer active.Release()
	req := request(id)
	result := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		rec := httptest.NewRecorder()
		master.Handler().ServeHTTP(rec, req)
		result <- rec
	}()
	waitMetrics(t, worker, "pinned worker queue", func(s MetricsSnapshot) bool {
		return s.InFlightRequests == 1 && s.QueuedWaiters == 1
	})
	active.Release()
	select {
	case rec := <-result:
		if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "pinned reply") || local.startCount() != 0 {
			t.Fatalf("local starts=%d response=%d %s", local.startCount(), rec.Code, rec.Body.String())
		}
	case <-time.After(2 * time.Second):
		t.Fatal("pinned worker did not resume queued request")
	}
	bare := httptest.NewRecorder()
	master.Handler().ServeHTTP(bare, request(a.PublicID))
	if bare.Code != 200 || local.startCount() != 1 {
		t.Fatal("prefixed session overrode local targeting")
	}
}

func TestClusterResidentOnlyPrefersAvailableReplica(t *testing.T) {
	for _, tc := range []struct {
		name     string
		route    inferenceRoute
		query    string
		bothFull bool
	}{
		{"free slot", inferenceRoute{path: "/completion", api: LlamaCompletion}, "?autoload=false", false},
		{"shorter queue", inferenceRoute{path: "/infill", api: LlamaInfill}, "?autoload=0", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := masterConfig()
			cfg.Cluster.ReplicateOnBusy = true
			a, b := nativeEntry(t, "a", LlamaCompletion|LlamaInfill), nativeEntry(t, "b", 0)
			a.Workload.Options.ParallelSlots = 1
			local, _ := newRecordingLoader(t, fake.LoaderConfig{})
			other, _ := newRecordingLoader(t, fake.LoaderConfig{})
			master, front := testRouter(t, cfg, local, a)
			wcfg := workerConfig(front)
			wcfg.MaxLoaded = 2
			worker, back := testRouter(t, wcfg, other, a, b)

			// Unrelated traffic makes the worker busier overall, but it
			// always has less demand for the requested model.
			defer awaitLease(t, acquireAsync(t, worker, b, true)).Release()
			defer awaitLease(t, acquireAsync(t, worker, b, true)).Release()
			workerA := awaitLease(t, acquireAsync(t, worker, a, true))
			defer workerA.Release()
			active := awaitLease(t, acquireAsync(t, master, a, true))
			defer active.Release()
			if tc.bothFull {
				next := acquireAsync(t, master, a, true)
				waitMetrics(t, master, "local queue", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })
				defer func() {
					active.Release()
					awaitLease(t, next).Release()
				}()
			} else {
				workerA.Release()
			}
			joinWorker(t, worker, back)
			req := httptest.NewRequest(http.MethodPost, tc.route.path+tc.query, nil)
			_, remote, release, ok := master.resolve(tc.route, httptest.NewRecorder(), req, a.PublicID, nil, affinityHint{})
			if !ok {
				t.Fatal("no placement")
			}
			defer release(affinityNeutral)
			if remote == nil {
				t.Error("selected the busier local replica")
			}
		})
	}
}

func TestClusterResidentOnlyDoesNotStartColdReplica(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.ReplicateOnBusy = true
	a := nativeEntry(t, "a", LlamaCompletion)
	a.Workload.Options.ParallelSlots = 1
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, cfg, local, a)
	worker, back := testRouter(t, workerConfig(front), other, a)
	joinWorker(t, worker, back)
	resp := postJSON(t, front, "/completion?autoload=false", `{"model":"a","prompt":"hello"}`)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusServiceUnavailable || local.startCount() != 0 || other.startCount() != 0 {
		t.Fatalf("status=%d local starts=%d worker starts=%d", resp.StatusCode, local.startCount(), other.startCount())
	}
}

func TestClusterMixedWorkerAndMasterDemand(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.ReplicateOnBusy = true
	a := nativeEntry(t, "mix", 0)
	a.Workload.Options.ParallelSlots = 2
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, front := testRouter(t, cfg, local, a)
	worker, back := testRouter(t, workerConfig(front), other, a)
	direct := awaitLease(t, acquireAsync(t, worker, a, true))
	defer direct.Release()
	joinWorker(t, worker, back)
	// Reserve both requests before either reaches the worker. Only the
	// first one fits beside the direct client in the last worker snapshot.
	for i := range 2 {
		_, remote, release, ok := master.resolve(inferenceRoutes[0], httptest.NewRecorder(), httptest.NewRequest("POST", "/", nil), a.PublicID, nil, affinityHint{})
		if !ok {
			t.Fatal("no placement")
		}
		defer release(affinityNeutral)
		if (remote != nil) != (i == 0) {
			t.Fatalf("request %d went to worker=%v, want first on worker and second on idle master", i+1, remote != nil)
		}
	}
}

func TestWorkerSnapshotSeparatesDirectAndForwardedWaiters(t *testing.T) {
	a := nativeEntry(t, "mix", 0)
	a.Workload.Options.ParallelSlots = 1
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	worker, _ := testRouter(t, Config{Cluster: ClusterConfig{Join: "http://localhost:8000"}}, loader, a)
	check := func(requests, direct int) {
		t.Helper()
		state := worker.localState([]CatalogEntry{a})
		o := state.Models[a.PublicID]
		if !state.valid() || o.Requests != requests || o.DirectRequests != direct || state.DirectBusy != direct || state.Busy != requests {
			t.Fatalf("got requests=%d direct=%d, want %d and %d", o.Requests, o.DirectRequests, requests, direct)
		}
	}
	first, err := worker.sched.acquire(t.Context(), a, admissionOptions{forwarded: true})
	if err != nil {
		t.Fatal(err)
	}
	defer first.Release()
	check(1, 0)
	direct := acquireAsync(t, worker, a, true)
	waitMetrics(t, worker, "direct waiter", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 1 })
	check(2, 1)
	forwarded := make(chan waiterResult, 1)
	ctx := t.Context()
	go func() {
		lease, err := worker.sched.acquire(ctx, a, admissionOptions{forwarded: true})
		forwarded <- waiterResult{lease: lease, err: err}
	}()
	waitMetrics(t, worker, "forwarded waiter", func(s MetricsSnapshot) bool { return s.QueuedWaiters == 2 })
	check(3, 1)
	first.Release()
	second := awaitLease(t, direct)
	check(2, 1)
	second.Release()
	third := awaitLease(t, forwarded)
	check(1, 0)
	third.Release()
	check(0, 0)
}

func TestClusterMixedDemandDoesNotCountReportedAssignmentsTwice(t *testing.T) {
	c := &cluster{cfg: ClusterConfig{ReplicateOnBusy: true}, pending: make(map[assignment]int)}
	p := provider{node: &peer{address: "worker"}, offer: offer{Model: modelEntryJSON{ID: "mix", Status: StatusReady}, ParallelSlots: 3, Requests: 2, DirectRequests: 1}}
	c.pending[p.key()] = 1
	if rank, _ := c.score(p, false, true); rank != preferReady {
		t.Fatal("already reported forwarded request counted twice")
	}
	c.pending[p.key()] = 2
	if rank, depth := c.score(p, false, true); rank != preferQueue || depth != 0 {
		t.Fatalf("rank=%d depth=%d, want full with no overflow", rank, depth)
	}
	p.offer.DirectRequests = 0 // Older worker without a direct count.
	if rank, _ := c.score(p, false, true); rank != preferReady {
		t.Fatal("legacy snapshot counted twice")
	}
}

func TestClusterRealtimeWorkerQueueTimeout(t *testing.T) {
	cfg := masterConfig()
	cfg.APIKey = "test"
	cfg.Cluster.PrefixWorkerModels = true
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, front := testRouter(t, cfg, loader)
	wcfg := workerConfig(front)
	wcfg.LoadTimeout = 250 * time.Millisecond
	a := nativeEntry(t, "org/voice", Realtime)
	a.Workload.Options.ParallelSlots = 1
	worker, back := testRouter(t, wcfg, loader, a)
	active := awaitLease(t, acquireAsync(t, worker, a, true))
	defer active.Release()
	joinWorker(t, worker, back)
	host, _ := os.Hostname()
	id := workerPrefix(host, back.URL) + a.PublicID
	req := realtimeRequest(front.URL)
	q := req.URL.Query()
	q.Set("model", id)
	req.URL.RawQuery = q.Encode()
	resp, err := front.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	detail := decodeError(t, body).Error
	if resp.StatusCode != 504 || detail.Code == nil || *detail.Code != "queue_timeout" || !strings.Contains(detail.Message, id) {
		t.Fatalf("expected queue timeout for %s, got %d %s", id, resp.StatusCode, body)
	}
}

func TestClusterDirectTrafficBreaksReadyReplicaTie(t *testing.T) {
	cfg := masterConfig()
	a, b := nativeEntry(t, "a", 0), nativeEntry(t, "b", 0)
	a.Workload.Options.ParallelSlots = 4
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	other, _ := newRecordingLoader(t, fake.LoaderConfig{})
	master, front := testRouter(t, cfg, local)
	wcfg := workerConfig(front)
	wcfg.MaxLoaded = 2
	worker, _ := testRouter(t, wcfg, other, a, b)
	awaitLease(t, acquireAsync(t, worker, a, true)).Release()
	defer awaitLease(t, acquireAsync(t, worker, b, true)).Release()
	defer awaitLease(t, acquireAsync(t, worker, b, true)).Release()
	state := worker.localState([]CatalogEntry{a, b})
	p := provider{node: &peer{address: "worker", state: state}, offer: state.Models["a"]}
	master.cluster.pending[p.key()] = 1
	if rank, load := master.cluster.score(p, false, true); rank != preferReady || load != 3 {
		t.Fatalf("rank=%d load=%d, want ready with two direct and one pending request", rank, load)
	}
}

func TestMeshHandoffs(t *testing.T) {
	for _, prefixed := range []bool{false, true} {
		t.Run(map[bool]string{false: "shared", true: "prefixed"}[prefixed], func(t *testing.T) {
			var nodes [3]*Router
			var servers [3]*httptest.Server
			var origins []string
			for i := range servers {
				s := httptest.NewUnstartedServer(nil)
				servers[i] = s
				origins = append(origins, "http://"+s.Listener.Addr().String())
				t.Cleanup(s.Close)
			}
			ids := []string{"one", "two", "three"}
			shared := nativeEntry(t, "shared", 0)
			shared.Workload.Options.ParallelSlots = 1
			for i, s := range servers {
				targets := []string{origins[(i+1)%3], origins[(i+2)%3]}
				cfg := Config{MaxLoaded: 2, LoadTimeout: time.Second, Host: "127.0.0.1", Cluster: ClusterConfig{MeshPeers: strings.Join(targets, ","), Token: joinSecret, PrefixWorkerModels: prefixed, ReplicateOnBusy: true}}
				loader, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: ids[i]}})
				catalog, err := NewCatalog(nativeEntry(t, ids[i], 0), shared)
				if err != nil {
					t.Fatal(err)
				}
				rt, err := NewRouter(cfg, catalog, loader)
				if err != nil {
					t.Fatal(err)
				}
				nodes[i] = rt
				t.Cleanup(func() { _ = rt.Close(context.Background()) })
				s.Config.Handler = rt.Handler()
				s.Start()
			}
			var leave func()
			for i, s := range servers {
				leave = joinWorker(t, nodes[i], s)
			}
			host, _ := os.Hostname()
			for i, s := range servers {
				status := nodes[i].ClusterStatus()
				if status.Role != "mesh" || status.Master != "" || len(status.Nodes) != 3 {
					t.Fatal(status)
				}
				want := 4
				if prefixed {
					want = 6
				}
				if list := clusterList(t, s); len(list) != want {
					t.Fatal(list)
				}
				for j, id := range ids {
					if i == j {
						continue
					}
					if prefixed {
						id = workerPrefix(host, origins[j]) + id
					}
					if reply := clusterChat(t, s, id, 200); !strings.Contains(reply, ids[j]) {
						t.Fatal(reply)
					}
					// Even a valid internal session cannot request a second handoff.
					req, err := http.NewRequest("POST", s.URL+clusterPath+"/v1/chat/completions", strings.NewReader(chatBody(id, false)))
					if err != nil {
						t.Fatal(err)
					}
					req.Header.Set("Authorization", "Bearer "+nodes[i].cluster.session)
					req.Header.Set("Content-Type", "application/json")
					resp, err := s.Client().Do(req)
					if err != nil {
						t.Fatal(err)
					}
					_ = resp.Body.Close()
					if resp.StatusCode != 404 {
						t.Fatalf("internal hop returned %d", resp.StatusCode)
					}
				}
			}
			if !prefixed {
				active := awaitLease(t, acquireAsync(t, nodes[0], shared, true))
				defer active.Release()
				if reply := clusterChat(t, servers[0], "shared", 200); strings.Contains(reply, `"content":"one"`) {
					t.Fatal(reply)
				}
			}
			leave()
			if got := nodes[0].ClusterStatus(); len(got.Nodes) != 2 {
				t.Fatal(got)
			}
		})
	}
}

func TestMeshValidation(t *testing.T) {
	for _, cfg := range []ClusterConfig{
		{MeshPeers: "http://localhost:1,http://10.0.0.1"},
		{MeshPeers: "http://localhost:1/", Master: true},
		{MeshPeers: "http://localhost:1", Join: "http://localhost:2"},
		{MeshPeers: "http://localhost:1,http://localhost:1/"},
		{MeshPeers: "http://[::1]:8080,http://[0:0:0:0:0:0:0:1]:8080"},
		{MeshPeers: "http://LOCALHOST:8080,http://localhost:8080"},
		{MeshPeers: "http://localhost:80,http://localhost"},
		{MeshPeers: "https://localhost,HTTPS://localhost:443/"},
		{MeshPeers: "http://localhost:1,https://user@localhost"},
		{MeshPeers: "http://localhost:1,"},
	} {
		if cfg.Validate("127.0.0.1", "") == nil {
			t.Fatalf("accepted invalid config %+v", cfg)
		}
	}
}

func TestMeshDemandByOrigin(t *testing.T) {
	entry := nativeEntry(t, "shared", 0)
	entry.Workload.Options.ParallelSlots = 3
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, _ := testRouter(t, Config{Cluster: ClusterConfig{MeshPeers: "http://localhost:9000", ReplicateOnBusy: true}}, loader, entry)
	for _, opts := range []admissionOptions{{forwarded: true, origin: "a"}, {forwarded: true, origin: "c"}} {
		lease, err := rt.sched.acquire(t.Context(), entry, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer lease.Release()
	}
	c := rt.cluster
	for _, tc := range []struct {
		origin, address string
		pending         int
		rank            placementRank
	}{
		{"a", "peer", 1, preferReady}, // A's assignment was already reported.
		{"a", "peer", 2, preferQueue}, // C's handoff plus two assignments from A.
		{"b", "peer", 1, preferQueue}, // Both reported handoffs came from other routers.
		{"", "", 1, preferQueue},      // Both handoffs are inbound to this node.
	} {
		var state nodeState
		if tc.address == "" {
			state = rt.localState([]CatalogEntry{entry})
		} else {
			state = rt.advertisedState(tc.origin)
		}
		p := provider{node: &peer{address: tc.address, state: state}, offer: state.Models["shared"]}
		c.pending[p.key()] = tc.pending
		if rank, load := c.score(p, false, true); rank != tc.rank || rank == preferQueue && load != 0 {
			t.Fatalf("%+v: rank=%d load=%d", tc, rank, load)
		}
	}
	// A local client now occupies the last slot. Its pending assignment
	// must not count again on top of the two inbound handoffs.
	direct := awaitLease(t, acquireAsync(t, rt, entry, true))
	defer direct.Release()
	state := rt.localState([]CatalogEntry{entry})
	local := provider{node: &peer{state: state}, offer: state.Models["shared"]}
	if rank, depth := c.score(local, false, true); rank != preferQueue || depth != 0 {
		t.Fatalf("mixed local and forwarded requests: rank=%d depth=%d", rank, depth)
	}
}

func TestMeshSlowPeerDoesNotDelayUpdates(t *testing.T) {
	blocked := make(chan struct{})
	started := make(chan struct{}, 1)
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "POST" {
			started <- struct{}{}
			<-blocked
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer slow.Close()
	updates := make(chan struct{}, 2)
	fast := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "POST" {
			updates <- struct{}{}
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer fast.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, srv := testRouter(t, Config{Cluster: ClusterConfig{MeshPeers: slow.URL + "," + fast.URL}}, loader)
	stop := rt.StartWorker(t.Context(), srv.Listener.Addr().(*net.TCPAddr).Port, nil)
	defer stop()
	defer close(blocked)
	for i, ch := range []chan struct{}{started, updates, updates} {
		if i == 2 {
			rt.sched.notifyChange()
		}
		select {
		case <-ch:
		case <-time.After(2 * time.Second):
			t.Fatalf("missing heartbeat %d", i)
		}
	}
}

func TestMeshRejectsSelfRegistration(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, srv := testRouter(t, Config{Cluster: ClusterConfig{MeshPeers: "http://localhost:9000"}}, loader)
	payload, _ := json.Marshal(heartbeat{Session: rt.cluster.session, Port: srv.Listener.Addr().(*net.TCPAddr).Port})
	resp, err := srv.Client().Post(srv.URL+clusterPath+"/heartbeat", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != 409 || len(rt.ClusterStatus().Nodes) != 1 {
		t.Fatal(resp.Status)
	}
}

func TestClusterAliasPendingPlacement(t *testing.T) {
	for _, mode := range []string{"master", "mesh"} {
		for _, scenario := range []string{"local spare", "remote busy", "distinct profiles"} {
			t.Run(mode+"/"+scenario, func(t *testing.T) {
				cfg := masterConfig()
				if mode == "mesh" {
					cfg.Cluster = ClusterConfig{MeshPeers: "http://localhost:9000", Token: joinSecret}
				}
				cfg.Cluster.ReplicateOnBusy = true
				cfg.MaxLoaded = 2
				first := nativeEntry(t, "first", 0)
				first.Workload.Options.ParallelSlots = 1
				alias := first
				alias.PublicID, alias.Workload.PublicModelID = "alias", "alias"
				if scenario == "distinct profiles" {
					alias.Workload.Options.ContextSize = 8192
				}
				other := nativeEntry(t, "other", 0)
				other.Workload.Options.ParallelSlots = 1
				local, _ := newRecordingLoader(t, fake.LoaderConfig{})
				remote, _ := newRecordingLoader(t, fake.LoaderConfig{})
				rt, front := testRouter(t, cfg, local, first, alias, other)
				workerCfg := workerConfig(front)
				workerCfg.MaxLoaded = 2
				worker, back := testRouter(t, workerCfg, remote, first, alias, other)
				firstID, secondID := "first", "alias"
				if scenario == "local spare" {
					awaitLease(t, acquireAsync(t, rt, first, true)).Release()
					defer awaitLease(t, acquireAsync(t, worker, other, true)).Release()
					firstID, secondID = "alias", "other"
				} else {
					awaitLease(t, acquireAsync(t, worker, first, true)).Release()
					if scenario == "distinct profiles" {
						awaitLease(t, acquireAsync(t, worker, alias, true)).Release()
					}
				}
				joinWorker(t, worker, back)
				check := func(id string, wantRemote bool) {
					_, dest, release, ok := rt.resolve(inferenceRoutes[0], httptest.NewRecorder(), httptest.NewRequest("POST", "/", nil), id, nil, affinityHint{})
					if !ok {
						t.Fatal("resolve", id)
					}
					t.Cleanup(func() { release(affinityNeutral) })
					if (dest != nil) != wantRemote {
						t.Fatalf("model %s remote=%v, want %v", id, dest != nil, wantRemote)
					}
				}
				check(firstID, scenario != "local spare")
				check(secondID, scenario == "distinct profiles")
			})
		}
	}
}

func TestClusterVideoInput(t *testing.T) {
	t.Parallel()
	vision := func(id string, video bool) CatalogEntry {
		e := provisionedEntry(t, id)
		e.Workload.Members = append(e.Workload.Members, adapters.ResolvedMember{
			Role: adapters.RoleMMProj, AbsPath: "/models/projector.gguf",
		})
		e.VideoInput = video
		return e
	}
	embeddings := vision("split", false)
	embeddings.EmbeddingMode = true
	front, master := testRouter(t, masterConfig(), &benchLoader{},
		vision("both", true), vision("local", true), vision("remote", false), embeddings)
	rt, worker := testRouter(t, workerConfig(master), &benchLoader{},
		vision("both", true), vision("local", false), vision("remote", true), vision("worker", true), vision("split", true))
	joinWorker(t, rt, worker)

	models := clusterList(t, master)
	if len(models) != 5 {
		t.Fatalf("got %d models, want 5", len(models))
	}
	for _, m := range models {
		want := []string{"text", "image"}
		if m.ID == "both" || m.ID == "worker" || m.ID == "split" {
			want = append(want, "video")
		}
		single := getDiscoveredModel(t, front, m.ID)
		if got := single.Architecture.InputModalities; !slices.Equal(got, want) {
			t.Errorf("%s single-model inputs = %v, want %v", m.ID, got, want)
		}
		if !slices.Equal(m.Architecture.InputModalities, want) {
			t.Errorf("%s inputs = %v, want %v", m.ID, m.Architecture.InputModalities, want)
		}
	}
}
