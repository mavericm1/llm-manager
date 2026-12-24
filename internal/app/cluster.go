package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/router"
)

// ResolveCluster applies one complete role override, so a saved worker URL
// can never cause a master or standalone launch to join a cluster.
func ResolveCluster(saved config.ClusterConfig, override *config.ClusterConfig, apiKey string) (router.ClusterConfig, error) {
	if override != nil {
		saved = *override
	}
	if err := saved.Validate(); err != nil {
		return router.ClusterConfig{}, err
	}
	if saved.Role == "" || saved.Role == "standalone" {
		return router.ClusterConfig{}, nil
	}
	c := router.ClusterConfig{Master: saved.Role == "master", Join: saved.Join, Token: os.Getenv("LLMMGR_CLUSTER_TOKEN")}
	if c.Token == "" || strings.ContainsAny(c.Token, " \t\r\n,") || c.Token == apiKey {
		return router.ClusterConfig{}, errors.New("set LLMMGR_CLUSTER_TOKEN to a separate non-empty cluster credential")
	}
	return c, nil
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
			return snap, err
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
		return snap, err
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	transport := &http.Transport{DisableKeepAlives: true}
	resp, err := transport.RoundTrip(req)
	if err != nil {
		return snap, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return snap, fmt.Errorf("router metrics returned HTTP %d (check the router API key)", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return snap, err
	}
	err = json.Unmarshal(data, &snap)
	return snap, err
}
