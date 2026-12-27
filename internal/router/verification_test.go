package router

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

func pendingEntry(t *testing.T, id string) CatalogEntry {
	t.Helper()
	e := provisionedEntry(t, id)
	e.Provisioned, e.Verifying = false, true
	return e
}

func BenchmarkCatalogVerification(b *testing.B) {
	entries := benchCatalogEntries(256)
	for i := range entries {
		entries[i].Provisioned, entries[i].Verifying = false, true
	}
	cat, err := NewCatalog(entries...)
	if err != nil {
		b.Fatal(err)
	}
	pending := cat.snap.Load()
	ready := cat.List()
	for i := range ready {
		ready[i].Provisioned, ready[i].Verifying = true, false
	}
	b.ReportAllocs()
	for b.Loop() {
		cat.snap.Store(pending)
		snap := pending
		for i := range ready {
			snap = cat.completeVerification(snap, i, ready[i])
		}
		if snap.verifyingCount != 0 || snap.provisionedCount != len(ready) {
			b.Fatal("verification did not publish every entry")
		}
	}
}

func BenchmarkClusterPending(b *testing.B) {
	entries := benchCatalogEntries(256)
	for i := range entries {
		entries[i].Provisioned, entries[i].Verifying = false, true
	}
	cat, err := NewCatalog(entries...)
	if err != nil {
		b.Fatal(err)
	}
	cfg := masterConfig()
	cfg.Host = "127.0.0.1"
	rt, err := NewRouter(cfg, cat, &benchLoader{})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = rt.Close(context.Background()) })
	b.Run("Heartbeat", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if st := rt.advertisedState(""); st.Models == nil || len(st.Models) != 0 {
				b.Fatal("expected an empty offer map")
			}
		}
	})
	b.Run("Models", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if len(rt.clusterModels(entries)) != len(entries) {
				b.Fatal("pending models missing from local list")
			}
		}
	})
}

func BenchmarkClusterForwardedResolve(b *testing.B) {
	entry := benchCatalogEntries(1)[0]
	cat, err := NewCatalog(entry)
	if err != nil {
		b.Fatal(err)
	}
	rt := &Router{catalog: cat}
	route := inferenceRoutes[0]
	req := httptest.NewRequest(route.method(), clusterPath+route.path, nil)
	req.Pattern = route.method() + " " + clusterPath + route.path
	req.Header.Set(digestHeader, clusterDigest(entry.Workload))
	rec := httptest.NewRecorder()
	b.ReportAllocs()
	for b.Loop() {
		if _, _, _, ok := rt.resolve(route, rec, req, entry.PublicID, nil, affinityHint{}); !ok {
			b.Fatal("matching replica was rejected")
		}
	}
}

func waitVerification(t *testing.T, rt *Router) {
	t.Helper()
	select {
	case <-rt.verificationDone:
	case <-time.After(5 * time.Second):
		t.Fatal("verification did not finish")
	}
}

func TestPendingCatalogAvailability(t *testing.T) {
	for _, mode := range []string{"standalone", "cluster"} {
		t.Run(mode, func(t *testing.T) {
			cfg := Config{}
			if mode == "cluster" {
				cfg = masterConfig()
			}
			cfg.MinResidency = time.Millisecond
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
			ready := provisionedEntry(t, "cold")
			rt, srv := testRouter(t, cfg, loader, pendingEntry(t, "cold"), provisionedEntry(t, "warm"))
			gate := make(chan struct{})
			rt.VerifyPending(func(ctx context.Context, id string) CatalogEntry {
				select {
				case <-ctx.Done():
				case <-gate:
				}
				return ready
			}, nil)
			list := clusterList(t, srv)
			if len(list) != 2 || list[0].ID != "cold" || !list[0].Verifying || list[0].Status != StatusLoading || len(list[0].Endpoints) != 0 {
				t.Fatalf("pending catalog: %+v", list)
			}
			if _, ok := rt.localState(rt.catalog.List()).Models["cold"]; ok {
				t.Fatal("offered an unverified model to a peer")
			}
			resp := postJSON(t, srv, "/v1/chat/completions", chatBody("cold", false))
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != 503 || resp.Header.Get("Retry-After") == "" || !strings.Contains(string(body), "model_unavailable") || strings.Contains(string(body), "pull") {
				t.Fatalf("pending request: %d %s", resp.StatusCode, body)
			}
			s := rt.MetricsSnapshot()
			if loader.startCount() != 0 || s.CatalogModelsVerifying != 1 || s.CatalogModelsProvisioned != 1 || s.QueuedWaiters != 0 {
				t.Fatalf("admitted pending model: %+v", s)
			}
			clusterChat(t, srv, "warm", http.StatusOK)
			// A rejected reload must not cancel the current verification.
			if err := rt.ReloadCatalog(ready, ready); err == nil {
				t.Fatal("accepted duplicate IDs")
			}
			close(gate)
			waitVerification(t, rt)
			s = rt.MetricsSnapshot()
			if s.CatalogModelsVerifying != 0 || s.CatalogModelsProvisioned != 2 || s.CatalogReloadsTotal != 0 {
				t.Fatalf("unexpected counters: %+v", s)
			}
			if _, ok := rt.localState(rt.catalog.List()).Models["cold"]; !ok {
				t.Fatal("verified model never offered to peer")
			}
			clusterChat(t, srv, "cold", http.StatusOK)
		})
	}
}

func TestVerifiedGPUWithoutVRAMSurvivesWarmReload(t *testing.T) {
	for _, backend := range []string{"vulkan", "sycl", "rocm", "cuda"} {
		t.Run(backend, func(t *testing.T) {
			loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
			snap := hwdetect.Snapshot{Memory: hwdetect.MemoryInfo{TotalBytes: 16 * testGib},
				CUDA: hwdetect.CUDAInfo{GPUs: []hwdetect.CUDAGPU{{Index: 0}}}}
			cfg := Config{MaxLoaded: 2, Ledger: LedgerFromSnapshot(snap, DefaultHeadroomPercent)}
			entry := ledgerEntry(t, ledgerWorkload(t, "late", backend, testGib), nil)
			rt, srv := testRouter(t, cfg, loader, pendingEntry(t, "late"))
			rt.VerifyPending(func(context.Context, string) CatalogEntry { return entry }, nil)
			waitVerification(t, rt)
			if _, ok := rt.localState(rt.catalog.List()).Models["late"]; !ok {
				t.Fatal("verified model missing from offers")
			}
			if err := rt.ReloadCatalog(entry); err != nil {
				t.Fatal(err)
			}
			if _, ok := rt.localState(rt.catalog.List()).Models["late"]; !ok {
				t.Fatal("warm reload dropped the verified model from offers")
			}
			clusterChat(t, srv, "late", http.StatusOK)
			rt.sched.mu.Lock()
			exclusive := rt.sched.hasExclusiveSlotLocked()
			rt.sched.mu.Unlock()
			if !exclusive {
				t.Fatal("unmeasured GPU must run alone with the ledger enabled")
			}
		})
	}
}

func TestPendingCatalogCannotUndoReload(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	original := provisionedEntry(t, "changed")
	rt, srv := testRouter(t, Config{}, loader, pendingEntry(t, "changed"))
	started := make(chan struct{})
	rt.VerifyPending(func(ctx context.Context, id string) CatalogEntry {
		close(started)
		<-ctx.Done()
		return original
	}, func(CatalogEntry) { t.Error("published stale result after reload") })
	<-started
	if err := rt.ReloadCatalog(); err != nil {
		t.Fatal(err)
	}
	waitVerification(t, rt)
	clusterChat(t, srv, "changed", http.StatusNotFound)
	if len(rt.catalog.List()) != 0 || rt.MetricsSnapshot().CatalogReloadsTotal != 1 {
		t.Fatal("verification resurrected a removed entry")
	}
}

func TestPendingCatalogFailureDoesNotBlockNextEntry(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	a, b := pendingEntry(t, "a"), provisionedEntry(t, "b")
	rt, srv := testRouter(t, Config{}, loader, a, pendingEntry(t, "b"))
	rt.VerifyPending(func(_ context.Context, id string) CatalogEntry {
		if id == "a" {
			a.Verifying = false
			a.ProvisionError = "private/path: digest mismatch"
			return a
		}
		return b
	}, nil)
	waitVerification(t, rt)
	list := clusterList(t, srv)
	if len(list) != 2 || list[0].Status != StatusFailed || list[0].Verifying || list[1].Status != StatusUnloaded {
		t.Fatalf("catalog after mixed verification: %+v", list)
	}
	if body := clusterChat(t, srv, "a", 503); strings.Contains(body, "private/path") {
		t.Fatal("exposed local path")
	}
	clusterChat(t, srv, "b", http.StatusOK)
}

func TestClusterLocalFailureStaysVisibleWithoutOfferingIt(t *testing.T) {
	for _, mismatch := range []bool{false, true} {
		local, _ := newRecordingLoader(t, fake.LoaderConfig{})
		entry := pendingEntry(t, "shared")
		rt, master := testRouter(t, masterConfig(), local, entry)
		rt.VerifyPending(func(_ context.Context, _ string) CatalogEntry {
			entry.Verifying = false
			entry.ModelMismatch = mismatch
			entry.ProvisionError = "private/path: model check failed"
			return entry
		}, nil)
		waitVerification(t, rt)
		if _, ok := rt.localState(rt.catalog.List()).Models["shared"]; ok {
			t.Fatal("failed model became a peer offer")
		}
		list := clusterList(t, master)
		if len(list) != 1 || list[0].ID != "shared" || list[0].Status != StatusFailed || list[0].Verifying ||
			len(list[0].Endpoints) != 0 || len(list[0].Operations) != 0 {
			t.Fatalf("local failure disappeared or advertised routes: %+v", list)
		}
		body := clusterChat(t, master, "shared", http.StatusServiceUnavailable)
		if strings.Contains(body, "private/path") || !strings.Contains(body, "catalog check shared") || local.startCount() != 0 {
			t.Fatalf("unsafe or misleading local error: %s", body)
		}
		remote, _ := newRecordingLoader(t, fake.LoaderConfig{})
		other := provisionedEntry(t, "shared")
		other.Workload.ModelSet.SetDigest = strings.Repeat("f", 64)
		worker, peer := testRouter(t, workerConfig(master), remote, other)
		joinWorker(t, worker, peer)
		clusterChat(t, master, "shared", http.StatusServiceUnavailable)
		good, _ := newRecordingLoader(t, fake.LoaderConfig{})
		match, alternate := testRouter(t, workerConfig(master), good, provisionedEntry(t, "shared"))
		joinWorker(t, match, alternate)
		clusterChat(t, master, "shared", http.StatusOK)
		if local.startCount() != 0 || remote.startCount() != 0 || good.startCount() != 1 {
			t.Fatal("expected only the matching peer to start")
		}
	}
}

func TestPendingCatalogUsesVerifiedPeer(t *testing.T) {
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	remote, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "from-peer"}})
	_, master := testRouter(t, masterConfig(), local, pendingEntry(t, "shared"))
	worker, peer := testRouter(t, workerConfig(master), remote, provisionedEntry(t, "shared"))
	joinWorker(t, worker, peer)
	if list := clusterList(t, master); len(list) != 1 || list[0].Verifying {
		t.Fatalf("verified peer hidden: %+v", list)
	}
	if reply := clusterChat(t, master, "shared", 200); !strings.Contains(reply, "from-peer") || local.startCount() != 0 {
		t.Fatalf("wrong provider: %s", reply)
	}
}

func TestClusterWithheldProvisionedModels(t *testing.T) {
	for _, mode := range []string{"master", "mesh"} {
		t.Run(mode, func(t *testing.T) {
			cfg := masterConfig()
			if mode == "mesh" {
				cfg.Cluster = ClusterConfig{MeshPeers: "http://localhost:9000", Token: joinSecret}
			}
			cfg.Ledger = mustNewLedger(t, testHostRAM(2*testGib))
			large := ledgerEntry(t, ledgerWorkload(t, "large", "cpu", testGib), &hwdetect.MemoryEstimate{TotalBytes: 4 * testGib})
			alias := large
			alias.PublicID, alias.Workload.PublicModelID = "alias", "alias"
			alias.Capabilities.Endpoints = nil
			alias.MemoryEstimate = &hwdetect.MemoryEstimate{TotalBytes: testGib}
			large.NativeAPIs = Responses
			local, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "home"}})
			rt, front := testRouter(t, cfg, local, large, alias)
			if len(rt.advertisedState("").Models) != 0 {
				t.Fatal("offered a local model without capacity or routes")
			}
			checkLocal := func() {
				t.Helper()
				models := clusterList(t, front)
				if len(models) != 2 || models[0].ID != "alias" || models[1].ID != "large" {
					t.Fatalf("missing local models: %+v", models)
				}
				for _, m := range models {
					if m.Status != StatusFailed || len(m.Endpoints)+len(m.Operations)+len(m.Capabilities) != 0 {
						t.Fatalf("advertised an unusable model: %+v", m)
					}
				}
				if body := clusterChat(t, front, "large", 503); !strings.Contains(body, "insufficient_capacity") {
					t.Fatal(body)
				}
				if body := clusterChat(t, front, "alias", 400); !strings.Contains(body, "endpoint_unsupported") {
					t.Fatal(body)
				}
			}
			checkLocal()
			if models := rt.ClusterStatus().Models; len(models) != 2 || models[0].Status != StatusFailed || models[1].Status != StatusFailed {
				t.Fatalf("operator cannot see blocked models: %+v", models)
			}
			join := func(loader *recordingLoader, digest string) func() {
				t.Helper()
				primary := provisionedEntry(t, "large")
				primary.Workload.ModelSet.SetDigest = digest
				other := primary
				other.PublicID, other.Workload.PublicModelID = "alias", "alias"
				peerCfg := workerConfig(front)
				if mode == "mesh" {
					peerCfg.Cluster = ClusterConfig{MeshPeers: front.URL, Token: joinSecret}
				}
				peer, back := testRouter(t, peerCfg, loader, primary, other)
				return joinWorker(t, peer, back)
			}
			wrong, _ := newRecordingLoader(t, fake.LoaderConfig{})
			join(wrong, strings.Repeat("f", 64))
			checkLocal()
			if models := rt.ClusterStatus().Models; len(models) != 2 || models[0].Status != StatusConflict || models[1].Status != StatusConflict {
				t.Fatalf("missing replica conflict: %+v", models)
			}
			good, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "matching-peer"}})
			leave := join(good, large.Workload.ModelSet.SetDigest)
			// Only the blocked local model supports Responses.
			resp := postJSON(t, front, "/v1/responses", `{"model":"large","input":"hi"}`)
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != 503 || !strings.Contains(string(body), "insufficient_capacity") {
				t.Fatalf("lost local capacity error behind chat-only peer: %d %s", resp.StatusCode, body)
			}
			for _, id := range []string{"alias", "large"} {
				if reply := clusterChat(t, front, id, 200); !strings.Contains(reply, "matching-peer") {
					t.Fatal(reply)
				}
			}
			if wrong.startCount() != 0 || local.startCount() != 0 || good.startCount() != 1 {
				t.Fatal("only the matching peer should start one shared engine")
			}
			leave()
			large.MemoryEstimate = &hwdetect.MemoryEstimate{TotalBytes: testGib}
			if err := rt.ReloadCatalog(large); err != nil {
				t.Fatal(err)
			}
			if reply := clusterChat(t, front, "large", 200); !strings.Contains(reply, "home") {
				t.Fatal(reply)
			}
		})
	}
}

func TestPendingCatalogNarrowerPeer(t *testing.T) {
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	remote, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, front := testRouter(t, masterConfig(), local, pendingEntry(t, "shared"))
	worker, back := testRouter(t, workerConfig(front), remote, provisionedEntry(t, "shared"))
	joinWorker(t, worker, back)
	resp := postJSON(t, front, "/v1/responses", `{"model":"shared","input":"hi"}`)
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 503 || resp.Header.Get("Retry-After") != "5" || !strings.Contains(string(body), "model_unavailable") {
		t.Fatalf("expected retry during verification: %d %s", resp.StatusCode, body)
	}
	clusterChat(t, front, "shared", 200)
	if local.startCount() != 0 || remote.startCount() != 1 {
		t.Fatal("chat should still use the matching peer")
	}
	if err := rt.ReloadCatalog(provisionedEntry(t, "shared")); err != nil {
		t.Fatal(err)
	}
	after := postJSON(t, front, "/v1/responses", `{"model":"shared","input":"hi"}`)
	_ = after.Body.Close()
	if after.StatusCode != 400 || after.Header.Get("Retry-After") != "" {
		t.Fatalf("unsupported route should stop retrying after verification: %d", after.StatusCode)
	}
}

func TestClusterForwardedVerificationDigest(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := pendingEntry(t, "shared")
	rt, _ := testRouter(t, Config{Cluster: ClusterConfig{MeshPeers: "http://localhost:9000"}}, loader, entry)
	check := func(digest string, status int, code, retry string) {
		t.Helper()
		req := httptest.NewRequest("POST", clusterPath+"/v1/chat/completions", strings.NewReader(chatBody("shared", false)))
		req.Header.Set("Authorization", "Bearer "+rt.cluster.session)
		req.Header.Set(digestHeader, digest)
		rec := httptest.NewRecorder()
		rt.Handler().ServeHTTP(rec, req)
		if rec.Code != status || rec.Header().Get("Retry-After") != retry || !strings.Contains(rec.Body.String(), code) {
			t.Fatalf("forwarded request: %d %s, want %d %s", rec.Code, rec.Body.String(), status, code)
		}
	}
	match := clusterDigest(entry.Workload)
	check(strings.Repeat("f", 64), 409, "model_changed", "")
	check(match, 503, "model_unavailable", "5")
	entry.Verifying = false
	if err := rt.ReloadCatalog(entry); err != nil {
		t.Fatal(err)
	}
	check(match, 409, "model_changed", "")
	if loader.startCount() != 0 {
		t.Fatal("forwarded an unverified workload to the loader")
	}
}

func TestPendingCatalogRejectsDifferentPeerWeights(t *testing.T) {
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	remote, _ := newRecordingLoader(t, fake.LoaderConfig{})
	rt, master := testRouter(t, masterConfig(), local, pendingEntry(t, "shared"))
	other := provisionedEntry(t, "shared")
	other.Workload.ModelSet.SetDigest = strings.Repeat("f", 64)
	worker, peer := testRouter(t, workerConfig(master), remote, other)
	joinWorker(t, worker, peer)
	list := clusterList(t, master)
	if len(list) != 1 || !list[0].Verifying || len(list[0].Endpoints) != 0 {
		t.Fatalf("advertised a different model under the pending ID: %+v", list)
	}
	clusterChat(t, master, "shared", http.StatusServiceUnavailable)
	if remote.startCount() != 0 || local.startCount() != 0 {
		t.Fatal("started an engine for a conflicting replica")
	}
	if status := rt.ClusterStatus(); len(status.Models) != 1 || status.Models[0].Status != StatusConflict {
		t.Fatalf("conflicting offer should be visible to the operator: %+v", status)
	}
	// A compatible replica should remain usable even alongside a conflict.
	good, _ := newRecordingLoader(t, fake.LoaderConfig{Server: fake.ServerConfig{ChatReply: "matching-weights"}})
	matching, alternate := testRouter(t, workerConfig(master), good, provisionedEntry(t, "shared"))
	joinWorker(t, matching, alternate)
	if reply := clusterChat(t, master, "shared", http.StatusOK); !strings.Contains(reply, "matching-weights") || remote.startCount() != 0 {
		t.Fatalf("expected only the matching peer: %s", reply)
	}
}

func TestVerifiedWorkerPublishesPrefixedModel(t *testing.T) {
	cfg := masterConfig()
	cfg.Cluster.PrefixWorkerModels = true
	local, _ := newRecordingLoader(t, fake.LoaderConfig{})
	remote, _ := newRecordingLoader(t, fake.LoaderConfig{})
	_, master := testRouter(t, cfg, local)
	worker, peer := testRouter(t, workerConfig(master), remote, pendingEntry(t, "late"))
	joinWorker(t, worker, peer)
	if list := clusterList(t, master); len(list) != 0 {
		t.Fatalf("pending worker model advertised: %+v", list)
	}
	ready := provisionedEntry(t, "late")
	worker.VerifyPending(func(context.Context, string) CatalogEntry { return ready }, nil)
	waitVerification(t, worker)
	// The change notification should arrive before the periodic heartbeat.
	deadline := time.Now().Add(heartbeatInterval / 2)
	for time.Now().Before(deadline) {
		if list := clusterList(t, master); len(list) == 1 && strings.HasSuffix(list[0].ID, "/late") {
			clusterChat(t, master, list[0].ID, http.StatusOK)
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("verified worker did not announce its new model")
}

func TestPendingReloadSerializesChecksAndHonorsCloseDeadline(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	pending := pendingEntry(t, "same")
	rt, _ := testRouter(t, Config{}, loader, pending)
	ready := provisionedEntry(t, "same")
	first, second, release := make(chan struct{}), make(chan struct{}), make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	defer unblock()
	never := func(CatalogEntry) { t.Error("published a canceled result") }
	rt.VerifyPending(func(ctx context.Context, _ string) CatalogEntry {
		close(first)
		<-ctx.Done()
		return ready
	}, never)
	<-first
	old := rt.verificationDone
	if err := rt.ReloadCatalog(pending); err != nil {
		t.Fatal(err)
	}
	rt.VerifyPending(func(context.Context, string) CatalogEntry {
		select {
		case <-old:
		default:
			t.Error("new check overlapped its predecessor")
		}
		close(second)
		<-release // simulate an outstanding filesystem read
		return ready
	}, never)
	select {
	case <-second:
	case <-time.After(5 * time.Second):
		t.Fatal("replacement verification never started")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	closed := make(chan struct{})
	go func() { defer close(closed); _ = rt.Close(ctx) }()
	select {
	case <-closed:
	case <-time.After(2 * time.Second):
		t.Fatal("shutdown waited past its deadline")
	}
	unblock()
	waitVerification(t, rt)
}

func TestVerifyPendingAfterPublishSeesPublishedSnapshot(t *testing.T) {
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	pending := pendingEntry(t, "m")
	ready := provisionedEntry(t, "m")
	rt, _ := testRouter(t, Config{}, loader, pending)

	seen := make(chan struct{})
	var beforeVerifying, afterVerifying int
	var afterProvisioned bool
	rt.VerifyPending(func(context.Context, string) CatalogEntry {
		return ready
	}, func(CatalogEntry) {
		beforeVerifying = rt.MetricsSnapshot().CatalogModelsVerifying
	}, func(CatalogEntry) {
		afterVerifying = rt.MetricsSnapshot().CatalogModelsVerifying
		if e, ok := rt.catalog.Get("m"); ok {
			afterProvisioned = e.Provisioned && !e.Verifying
		}
		close(seen)
	})
	select {
	case <-seen:
	case <-time.After(5 * time.Second):
		t.Fatal("afterPublish never ran")
	}
	waitVerification(t, rt)
	if beforeVerifying != 1 {
		t.Errorf("beforePublish CatalogModelsVerifying = %d, want 1", beforeVerifying)
	}
	if afterVerifying != 0 || !afterProvisioned {
		t.Errorf("afterPublish saw verifying=%d provisioned=%t, want 0 and true", afterVerifying, afterProvisioned)
	}
}
