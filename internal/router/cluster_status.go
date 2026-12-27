package router

import (
	"maps"
	"net"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
)

// ClusterStatus is the operator view. Never serialize peers or heartbeat
// payloads directly, since they include the worker session credential.
type ClusterStatus struct {
	Role       config.ClusterRole `json:"role"`
	Master     string             `json:"master,omitempty"`
	Registered bool               `json:"registered,omitempty"`
	Nodes      []ClusterNode      `json:"nodes"`
	Models     []ClusterModel     `json:"models"`
}

type ClusterNode struct {
	Address    string `json:"address"`
	AgeSeconds int    `json:"age_seconds"`
	Occupied   int    `json:"occupied"`
	MaxLoaded  int    `json:"max_loaded"`
	Active     int    `json:"active"`
	Queued     int    `json:"queued"`
}

// StatusConflict is an operator-only status. Conflicting replicas never
// appear as providers in the public catalog.
const StatusConflict ModelStatus = "conflict"

type ClusterModel struct {
	ID        string      `json:"id"`
	Status    ModelStatus `json:"status"`
	Providers []string    `json:"providers"`
	Conflicts []string    `json:"conflicts,omitempty"`
	Ready     []string    `json:"ready"`
}

// ClusterStatus uses the same expiry and replica policy as inference.
// Workers report only their own inventory and registration state.
func (rt *Router) ClusterStatus() *ClusterStatus {
	c := rt.cluster
	if c == nil {
		return nil
	}
	entries := rt.catalog.List()
	local := rt.localState(entries)
	c.mu.Lock()
	now := time.Now()
	c.expireLocked(now)
	peers := maps.Clone(c.peers)
	registered := c.registered
	c.mu.Unlock()
	snap := &ClusterStatus{Role: config.ClusterRoleMaster, Models: []ClusterModel{}}
	if c.cfg.MeshPeers != "" {
		snap.Role = config.ClusterRoleMesh
	} else if !c.cfg.Master {
		snap.Role = config.ClusterRoleWorker
		snap.Master = c.cfg.Join
		snap.Registered = registered
	}
	ids := map[string]bool{}
	local.addUnavailableIDs(ids, entries)
	add := func(address string, n nodeState, age int) {
		snap.Nodes = append(snap.Nodes, ClusterNode{Address: address, AgeSeconds: age, Occupied: n.Occupied, MaxLoaded: n.MaxLoaded, Active: n.Busy - n.Queued, Queued: n.Queued})
		for id := range n.Models {
			ids[id] = true
		}
	}
	add("local", local, 0)
	for _, addr := range slices.Sorted(maps.Keys(peers)) {
		p := peers[addr]
		add(strings.TrimPrefix(addr, "http://"), p.state, int(now.Sub(p.expires.Add(-peerLifetime))/time.Second))
	}
	for _, id := range slices.Sorted(maps.Keys(ids)) {
		m := ClusterModel{ID: id, Ready: []string{}}
		for _, p := range providers(peers, local, id) {
			name := strings.TrimPrefix(p.node.address, "http://")
			if name == "" {
				name = "local"
			}
			m.Providers = append(m.Providers, name)
			status := p.offer.Model.Status
			if m.Status == "" || statusRank(status) < statusRank(m.Status) {
				m.Status = status
			}
			if status == StatusReady {
				m.Ready = append(m.Ready, name)
			}
		}
		if len(m.Providers) == 0 {
			// Local failures have no providers. An incompatible peer offer
			// makes the identity conflict visible to the operator.
			if expected, known := local.expected[id]; known {
				e := &entries[expected.index]
				m.Status = StatusFailed
				if !e.Provisioned {
					m.Status = rt.sched.statusFor(*e)
				}
			}
			for addr, p := range peers {
				if _, ok := p.state.Models[id]; ok {
					m.Status = StatusConflict
					m.Conflicts = append(m.Conflicts, strings.TrimPrefix(addr, "http://"))
				}
			}
			slices.Sort(m.Conflicts)
		}
		snap.Models = append(snap.Models, m)
	}
	return snap
}

// Topology is available only on a direct same-host metrics request.
func localMetricsRequest(r *http.Request) bool {
	local, ok := r.Context().Value(http.LocalAddrContextKey).(*net.TCPAddr)
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	remote := net.ParseIP(host)
	return ok && err == nil && (local.IP.Equal(remote) || local.IP.IsLoopback() && remote.IsLoopback())
}
