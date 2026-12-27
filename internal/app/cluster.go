package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/router"
)

// ResolveCluster applies one complete role override and checks both credentials
// before binding or starting a detached process.
func ResolveCluster(saved config.ClusterConfig, override *config.ClusterConfig, host string, credentials config.RouterCredentials) (router.ClusterConfig, error) {
	if override != nil {
		saved = *override
	}
	if err := saved.Validate(); err != nil {
		return router.ClusterConfig{}, err
	}
	bindErr := router.ValidateBindPolicy(host, credentials.APIKey)
	if !saved.Role.IsClustered() {
		return router.ClusterConfig{}, bindErr
	}
	c := router.ClusterConfig{Master: saved.Role == config.ClusterRoleMaster, PrefixWorkerModels: saved.PrefixWorkerModels, ReplicateOnBusy: saved.ReplicateOnBusy, MeshPeers: saved.MeshPeers, Join: saved.Join, Token: credentials.ClusterToken}
	return c, errors.Join(bindErr, c.Validate(host, credentials.APIKey))
}

// Keep the TCP connection, never an allowlist of a host's IP addresses.
// Every new connection, including retries on a closed socket, checks the
// current interfaces before the transport can send a bearer credential.
var metricsTransport = &http.Transport{
	DialContext:         dialLocalMetrics,
	MaxIdleConns:        4,
	MaxIdleConnsPerHost: 2,
	MaxConnsPerHost:     4,
	IdleConnTimeout:     15 * time.Second,
}

func dialLocalMetrics(ctx context.Context, network, addr string) (net.Conn, error) {
	host, _, err := net.SplitHostPort(addr)
	ip := net.ParseIP(host)
	if err != nil || ip == nil {
		return nil, errors.New("use a local router IP or localhost")
	}
	dialer := net.Dialer{Timeout: 2 * time.Second}
	if !ip.IsLoopback() {
		addresses, err := net.InterfaceAddrs()
		if err != nil {
			return nil, fmt.Errorf("app: list local network addresses: %w", err)
		}
		found := false
		for _, a := range addresses {
			if v, ok := a.(*net.IPNet); ok && v.IP.Equal(ip) {
				found = true
				break
			}
		}
		if !found {
			return nil, errors.New("cluster status requires a local router address")
		}
		// Ask the kernel to bind the checked local address for this dial.
		dialer.LocalAddr = &net.TCPAddr{IP: ip}
	}
	return dialer.DialContext(ctx, network, addr)
}

// RouterMetrics fetches the local operator view, including mesh topology.
func RouterMetrics(ctx context.Context, addr, key string) (router.MetricsSnapshot, error) {
	return routerMetrics(ctx, addr, key, true)
}

// RouterMetricsSummary omits the per-node and per-model cluster view when
// only counters and gauges are needed (for example, polling for a reload).
func RouterMetricsSummary(ctx context.Context, addr, key string) (router.MetricsSnapshot, error) {
	return routerMetrics(ctx, addr, key, false)
}

func routerMetrics(ctx context.Context, addr, key string, cluster bool) (router.MetricsSnapshot, error) {
	var snap router.MetricsSnapshot
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return snap, errors.New("expected a local router address in host:port form")
	}
	if n, err := strconv.ParseUint(port, 10, 16); err != nil || n == 0 {
		return snap, errors.New("use the local router's actual port (1-65535)")
	}
	switch host {
	case "", "localhost", "0.0.0.0":
		host = "127.0.0.1"
	case "::":
		host = "::1"
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return snap, errors.New("use a local router IP or localhost")
	}
	url := "http://" + net.JoinHostPort(ip.String(), port) + "/metrics?format=json"
	if cluster {
		url += "&cluster=1"
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return snap, fmt.Errorf("app: build router metrics request: %w", err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	// A direct RoundTrip with Proxy unset never follows redirects or a
	// proxy configured in the environment.
	resp, err := metricsTransport.RoundTrip(req)
	if err != nil {
		return snap, fmt.Errorf("app: query router metrics: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		CloseRouterResponse(resp)
		return snap, fmt.Errorf("router metrics returned HTTP %d (check the router API key)", resp.StatusCode)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return snap, fmt.Errorf("app: read router metrics response: %w", err)
	}
	if err := json.Unmarshal(data, &snap); err != nil {
		return snap, fmt.Errorf("app: decode router metrics: %w", err)
	}
	return snap, nil
}

// CloseRouterResponse drains small health and error bodies so local probes
// can reuse the connection. Never read an unbounded response just for reuse.
func CloseRouterResponse(resp *http.Response) {
	_, _ = io.CopyN(io.Discard, resp.Body, 4<<10)
	_ = resp.Body.Close()
}
