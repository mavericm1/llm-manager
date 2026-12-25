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

// RouterMetrics fetches the local operator view. Never proxy or redirect a
// request carrying a router credential, even for wildcard listen addresses.
func RouterMetrics(ctx context.Context, addr, key string) (router.MetricsSnapshot, error) {
	var snap router.MetricsSnapshot
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return snap, errors.New("expected a local router address in host:port form")
	}
	if n, err := strconv.ParseUint(port, 10, 16); err != nil || n == 0 {
		return snap, errors.New("use the local router's actual port (1-65535)")
	}
	if host == "" || host == "localhost" || host == "0.0.0.0" {
		host = "127.0.0.1"
	}
	if host == "::" {
		host = "::1"
	}
	ip := net.ParseIP(host)
	if ip == nil {
		return snap, errors.New("use a local router IP or localhost")
	}
	if !ip.IsLoopback() {
		addresses, err := net.InterfaceAddrs()
		if err != nil {
			return snap, fmt.Errorf("app: list local network addresses: %w", err)
		}
		found := false
		for _, a := range addresses {
			if v, ok := a.(*net.IPNet); ok && v.IP.Equal(ip) {
				found = true
				break
			}
		}
		if !found {
			return snap, errors.New("cluster status requires a local router address")
		}
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", "http://"+net.JoinHostPort(host, port)+"/metrics?format=json&cluster=1", nil)
	if err != nil {
		return snap, fmt.Errorf("app: build router metrics request: %w", err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	transport := &http.Transport{DisableKeepAlives: true}
	resp, err := transport.RoundTrip(req)
	if err != nil {
		return snap, fmt.Errorf("app: query router metrics: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return snap, fmt.Errorf("router metrics returned HTTP %d (check the router API key)", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return snap, fmt.Errorf("app: read router metrics response: %w", err)
	}
	if err := json.Unmarshal(data, &snap); err != nil {
		return snap, fmt.Errorf("app: decode router metrics: %w", err)
	}
	return snap, nil
}
