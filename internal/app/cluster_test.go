package app

import (
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestRouterMetricsReusesLocalConnectionAndChecksEachKey(t *testing.T) {
	var connections atomic.Int32
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/metrics" || r.URL.Query().Get("format") != "json" || r.URL.Query().Get("cluster") != "1" {
			t.Errorf("unexpected request: %s", r.URL)
		}
		if r.Header.Get("Authorization") != "Bearer test-key" {
			http.Error(w, "wrong key", http.StatusUnauthorized)
			return
		}
		_, _ = fmt.Fprintln(w, `{"max_loaded":3}`)
	}))
	server.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			connections.Add(1)
		}
	}
	server.Start()
	defer server.Close()
	addr := server.Listener.Addr().String()
	for _, host := range []string{"localhost", "127.0.0.1", "0.0.0.0"} {
		key := "test-key"
		if host == "127.0.0.1" {
			key = "wrong-key"
		}
		snap, err := RouterMetrics(t.Context(), strings.Replace(addr, "127.0.0.1", host, 1), key)
		if key == "wrong-key" {
			if err == nil || !strings.Contains(err.Error(), "401") || strings.Contains(err.Error(), key) {
				t.Fatalf("expected a sanitized authentication error, got %v", err)
			}
		} else if err != nil || snap.MaxLoaded != 3 {
			t.Fatalf("metrics = %+v, %v", snap, err)
		}
	}
	if connections.Load() != 1 {
		t.Fatalf("three polls opened %d connections", connections.Load())
	}
}

func TestRouterMetricsRejectsRemoteAddressesAndRedirects(t *testing.T) {
	for _, addr := range []string{"example.com:80", "192.0.2.1:80", "[2001:db8::1]:80", "127.0.0.1:0", "localhost:80/leak"} {
		if _, err := RouterMetrics(t.Context(), addr, "test-key"); err == nil || strings.Contains(err.Error(), "test-key") {
			t.Errorf("%s: expected sanitized local-only error, got %v", addr, err)
		}
	}
	var leaks atomic.Int32
	decoy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		leaks.Add(1)
	}))
	defer decoy.Close()
	t.Setenv("HTTP_PROXY", decoy.URL)
	router := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, decoy.URL, http.StatusFound)
	}))
	defer router.Close()
	_, err := RouterMetrics(t.Context(), router.Listener.Addr().String(), "test-key")
	if err == nil || !strings.Contains(err.Error(), "302") || leaks.Load() != 0 {
		t.Fatalf("metrics followed a proxy or redirect, got %v", err)
	}
}

func BenchmarkRouterMetrics(b *testing.B) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = fmt.Fprintln(w, `{"max_loaded":3,"catalog_reloads_total":11}`)
	}))
	defer server.Close()
	addr := server.Listener.Addr().String()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := RouterMetrics(b.Context(), addr, "test-key"); err != nil {
			b.Fatal(err)
		}
	}
}
