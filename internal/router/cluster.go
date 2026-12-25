package router

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
)

const (
	clusterPath       = "/internal/cluster/v1"
	heartbeatInterval = 5 * time.Second
	peerLifetime      = 3 * heartbeatInterval
	originHeader      = "X-Llmmgr-Router-ID"
	digestHeader      = "X-Llmmgr-Model-Digest"
)

// ClusterConfig is opt-in. Workers connect directly to the master over a
// trusted network. The master derives the callback IP from the TCP peer.
type ClusterConfig struct {
	MeshPeers          string
	Master             bool
	ReplicateOnBusy    bool
	PrefixWorkerModels bool
	Join               string
	Token              string
}

type cluster struct {
	origin     string // public identifier for matching pending work, never a credential
	registered bool
	cfg        ClusterConfig
	session    string
	changed    chan struct{}
	mu         sync.Mutex
	peers      map[string]*peer
	verifying  map[string]*heartbeat
	pending    map[assignment]int
	affinity   affinityCache
}

type peer struct {
	address, session  string
	prefix            string
	observed, expires time.Time
	state             nodeState
}

func (p *peer) localID(id string) string { return strings.TrimPrefix(id, p.prefix) }

type heartbeat struct {
	Hostname string `json:"hostname,omitempty"`
	Port     int    `json:"port"`
	Session  string `json:"session"`
}

// NeedsToken reports whether registration or the listener crosses loopback.
func (cfg ClusterConfig) NeedsToken(host string) bool {
	if cfg.MeshPeers != "" {
		peers, err := config.ParseMeshPeers(cfg.MeshPeers)
		if err != nil || !IsLoopbackHost(host) {
			return true
		}
		for _, origin := range peers {
			u, _ := url.Parse(origin)
			if !IsLoopbackHost(u.Hostname()) {
				return true
			}
		}
	}
	if cfg.Join != "" {
		u, err := url.Parse(cfg.Join)
		if err != nil || !IsLoopbackHost(u.Hostname()) {
			return true
		}
	}
	return (cfg.Master || cfg.Join != "") && !IsLoopbackHost(host)
}

// ValidateClusterToken checks token syntax and separation from the router API
// key when a token is configured.
func ValidateClusterToken(token, apiKey string) error {
	if token == "" {
		return nil
	}
	if strings.ContainsAny(token, " \t\r\n,") {
		return errors.New("cluster tokens cannot contain whitespace or commas")
	}
	if token == apiKey {
		return errors.New("use a cluster token distinct from the router API key")
	}
	return nil
}

func (cfg ClusterConfig) Validate(host, apiKey string) error {
	if cfg.MeshPeers != "" {
		if cfg.Master || cfg.Join != "" {
			return errors.New("--mesh cannot be combined with --cluster-master or --join")
		}
		if _, err := config.ParseMeshPeers(cfg.MeshPeers); err != nil {
			return err
		}
	}
	if cfg.Master && cfg.Join != "" {
		return errors.New("choose either --cluster-master or --join")
	}
	if cfg.Join != "" {
		if err := config.ValidateClusterJoinURL("--join", cfg.Join); err != nil {
			return err
		}
	}
	if cfg.Token == "" && cfg.NeedsToken(host) {
		return errors.New("warning: non-loopback clustering requires a cluster token (LLMMGR_CLUSTER_TOKEN or credentials.toml)")
	}
	return ValidateClusterToken(cfg.Token, apiKey)
}

func (cfg ClusterConfig) aggregates() bool { return cfg.Master || cfg.MeshPeers != "" }

func newCluster(cfg ClusterConfig, host, apiKey string) (*cluster, error) {
	if !cfg.aggregates() && cfg.Join == "" {
		return nil, nil
	}
	if err := cfg.Validate(host, apiKey); err != nil {
		return nil, err
	}
	cfg.Join = strings.TrimSuffix(cfg.Join, "/")
	c := &cluster{cfg: cfg}
	if cfg.aggregates() {
		c.origin = rand.Text()
		c.peers = make(map[string]*peer)
		c.verifying = make(map[string]*heartbeat)
		c.pending = make(map[assignment]int)
	}
	if !cfg.Master {
		c.session = rand.Text()
		c.changed = make(chan struct{}, 1)
	}
	return c, nil
}

func clusterAuth(secret string, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		authorized := len(r.Header.Values("Authorization")) == 1 && subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+secret)) == 1
		if secret == "" {
			authorized = IsLoopbackHost(r.RemoteAddr) && len(r.Header.Values("Authorization")) == 0
		}
		if !authorized {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		next(w, r)
	}
}

func (rt *Router) registerCluster() {
	c := rt.cluster
	if c == nil {
		return
	}
	if c.cfg.aggregates() {
		for _, method := range []string{"POST", "DELETE"} {
			rt.mux.HandleFunc(method+" "+clusterPath+"/heartbeat", clusterAuth(c.cfg.Token, rt.acceptHeartbeat))
		}
	}
	if c.cfg.Master {
		return
	}
	rt.mux.HandleFunc("GET "+clusterPath+"/state", clusterAuth(c.session, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(rt.advertisedState(r.Header.Get(originHeader)))
	}))
}

// RunWorker renews membership until shutdown. Only the worker-generated
// session credential is sent on callbacks, never the shared join token.
// RoundTrip avoids following redirects with either credential.
func (rt *Router) RunWorker(ctx context.Context, port int, report func(bool)) {
	c := rt.cluster
	if c == nil || c.cfg.Master {
		return
	}
	hostname, _ := os.Hostname()
	hostname, _, _ = strings.Cut(hostname, ".")
	sendTo := func(ctx context.Context, method, origin string) bool {
		ctx, cancel := context.WithTimeout(ctx, 4*time.Second)
		defer cancel()
		data, _ := json.Marshal(heartbeat{Hostname: hostname, Port: port, Session: c.session})
		req, err := http.NewRequestWithContext(ctx, method, origin+clusterPath+"/heartbeat", bytes.NewReader(data))
		if err != nil {
			return false
		}
		if c.cfg.Token != "" {
			req.Header.Set("Authorization", "Bearer "+c.cfg.Token)
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := rt.transport.RoundTrip(req)
		if err != nil {
			return false
		}
		defer func() { _ = resp.Body.Close() }()
		return resp.StatusCode == http.StatusNoContent
	}
	targets := []string{c.cfg.Join}
	if c.cfg.MeshPeers != "" {
		targets, _ = config.ParseMeshPeers(c.cfg.MeshPeers)
	}
	// Serialize renewals per destination, independently of other peers.
	// A buffered signal preserves one update while a callback is in flight.
	type result struct {
		index  int
		online bool
	}
	results := make(chan result)
	changes := make([]chan struct{}, len(targets))
	var wg sync.WaitGroup
	for i, origin := range targets {
		changed := make(chan struct{}, 1)
		changes[i] = changed
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() {
				leave, cancel := context.WithTimeout(context.Background(), time.Second)
				defer cancel()
				sendTo(leave, http.MethodDelete, origin)
			}()
			for ctx.Err() == nil {
				ok := sendTo(ctx, http.MethodPost, origin)
				select {
				case results <- result{i, ok}:
				case <-ctx.Done():
					return
				}
				select {
				case <-changed:
				case <-ctx.Done():
					return
				}
			}
		}()
	}
	defer wg.Wait()
	ticker := time.NewTicker(heartbeatInterval)
	defer ticker.Stop()
	online := make(map[int]bool)
	var reported, last bool
	for {
		select {
		case <-ctx.Done():
			return
		case res := <-results:
			online[res.index] = res.online
			all := len(online) == len(targets)
			if !all && res.online {
				continue
			}
			for _, ok := range online {
				all = all && ok
			}
			c.mu.Lock()
			c.registered = all
			c.mu.Unlock()
			if ctx.Err() == nil && (!reported || all != last) && report != nil {
				report(all)
			}
			reported, last = true, all
			continue
		case <-ticker.C:
		case <-c.changed:
			time.Sleep(50 * time.Millisecond)
		}
		for _, changed := range changes {
			select {
			case changed <- struct{}{}:
			default:
			}
		}
	}
}

// Report admissions, releases and queue changes for explicitly bounded
// engines so the master can reuse capacity before the next heartbeat.
func (s *scheduler) notifySlotChange(limit int) {
	if limit > 0 {
		s.notifyChange()
	}
}

// Scheduler notifications are coalesced and never block admission.
func (s *scheduler) notifyChange() {
	select {
	case s.changed <- struct{}{}:
	default:
	}
}

func (rt *Router) acceptHeartbeat(w http.ResponseWriter, r *http.Request) {
	var h heartbeat
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1024))
	host, _, addrErr := net.SplitHostPort(r.RemoteAddr)
	if err != nil || addrErr != nil || net.ParseIP(host) == nil || json.Unmarshal(data, &h) != nil || h.Port < 1 || h.Port > 65535 || len(h.Session) < 26 || len(h.Session) > 128 || strings.ContainsAny(h.Session, " \r\n\t") {
		http.Error(w, "invalid heartbeat", http.StatusBadRequest)
		return
	}
	address := "http://" + net.JoinHostPort(host, strconv.Itoa(h.Port))
	c := rt.cluster
	if h.Session == c.session {
		http.Error(w, "cannot register self", http.StatusConflict)
		return
	}
	c.mu.Lock()
	if r.Method == http.MethodDelete {
		if pending := c.verifying[address]; pending != nil && pending.Session == h.Session {
			delete(c.verifying, address)
		}
		if p := c.peers[address]; p != nil && p.session == h.Session {
			delete(c.peers, address)
		}
		c.mu.Unlock()
		w.WriteHeader(http.StatusNoContent)
		return
	}
	// A leave or a newer registration can supersede this callback while
	// the network request is in flight. Only its owner may publish it.
	c.verifying[address] = &h
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		if c.verifying[address] == &h {
			delete(c.verifying, address)
		}
		c.mu.Unlock()
	}()
	// Verify the return path before advertising any models. Never accept
	// arbitrary URLs, forwarded IP headers or a worker-supplied host name.
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", address+clusterPath+"/state", nil)
	if err != nil {
		http.Error(w, "invalid address", http.StatusBadRequest)
		return
	}
	req.Header.Set("Authorization", "Bearer "+h.Session)
	if c.origin != "" {
		req.Header.Set(originHeader, c.origin)
	}
	observed := time.Now()
	resp, err := rt.transport.RoundTrip(req)
	if err != nil {
		http.Error(w, "worker unreachable", http.StatusBadGateway)
		return
	}
	defer func() { _ = resp.Body.Close() }()
	var state nodeState
	const limit = 8 << 20
	data, err = io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if resp.StatusCode != 200 || err != nil || len(data) > limit || json.Unmarshal(data, &state) != nil || !state.valid() {
		http.Error(w, "invalid worker state", http.StatusBadGateway)
		return
	}
	prefix := ""
	if c.cfg.PrefixWorkerModels {
		prefix = workerPrefix(h.Hostname, address)
		models := make(map[string]offer, len(state.Models))
		for id, o := range state.Models {
			o.Model.ID = prefix + id
			if o.AliasOf != "" {
				o.AliasOf = prefix + o.AliasOf
			}
			models[o.Model.ID] = o
		}
		state.Models = models
	}
	c.mu.Lock()
	if c.verifying[address] != &h || r.Context().Err() != nil {
		c.mu.Unlock()
		http.Error(w, "registration superseded", http.StatusConflict)
		return
	}
	c.expireLocked(time.Now())
	if prefix != "" {
		for addr, other := range c.peers {
			if addr != address && other.prefix == prefix {
				c.mu.Unlock()
				http.Error(w, "worker prefix collision", http.StatusConflict)
				return
			}
		}
	}
	c.peers[address] = &peer{prefix: prefix, address: address, session: h.Session, observed: observed, expires: time.Now().Add(peerLifetime), state: state}
	c.mu.Unlock()
	w.WriteHeader(http.StatusNoContent)
}

// The hostname is a display label only. Derive the tag from the verified
// callback address so it survives session rotation and distinguishes ports.
func workerPrefix(hostname, address string) string {
	label, _, _ := strings.Cut(hostname, ".")
	label = strings.Trim(strings.Map(func(r rune) rune {
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
			return r
		}
		return '-'
	}, strings.ToLower(label)), "-")
	if label == "" || len(label) > 63 {
		label = "worker"
	}
	sum := sha256.Sum256([]byte(address))
	return label + "-" + hex.EncodeToString(sum[:4]) + "/"
}

func (c *cluster) expireLocked(now time.Time) {
	for addr, p := range c.peers {
		if !now.Before(p.expires) {
			delete(c.peers, addr)
		}
	}
}

// A failed connection invalidates only the snapshot that was used. A
// successful renewal while a request was in flight supersedes that snapshot.
func (c *cluster) drop(p *peer) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.peers[p.address] == p {
		delete(c.peers, p.address)
	}
}

// StartWorker runs renewals outside the serving loop. Stop waits for the
// bounded leave request so a clean shutdown promptly updates the master.
func (rt *Router) StartWorker(ctx context.Context, port int, report func(bool)) func() {
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	go func() { defer close(done); rt.RunWorker(ctx, port, report) }()
	return func() { cancel(); <-done }
}
