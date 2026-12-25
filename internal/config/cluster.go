package config

import (
	"errors"
	"fmt"
	"net/netip"
	"net/url"
	"os"
	"strconv"
	"strings"
)

// ClusterRole selects whether a router runs alone, aggregates workers as a
// master, registers as a worker, or exchanges local offers with mesh peers.
type ClusterRole string

const (
	ClusterRoleStandalone ClusterRole = "standalone"
	ClusterRoleMaster     ClusterRole = "master"
	ClusterRoleMesh       ClusterRole = "mesh"
	ClusterRoleWorker     ClusterRole = "worker"
)

// Normalized treats an omitted role as standalone.
func (r ClusterRole) Normalized() ClusterRole {
	if r == "" {
		return ClusterRoleStandalone
	}
	return r
}

// IsClustered reports whether the role participates in a cluster.
func (r ClusterRole) IsClustered() bool {
	return r == ClusterRoleMaster || r == ClusterRoleWorker || r == ClusterRoleMesh
}

// ClusterConfig stores operator preferences only. Credentials are resolved
// at launch and are never part of the TOML document.
type ClusterConfig struct {
	Role               ClusterRole `toml:"role"`
	ReplicateOnBusy    bool        `toml:"replicate_on_busy,omitempty"`
	PrefixWorkerModels bool        `toml:"prefix_worker_models,omitempty"`
	MeshPeers          string      `toml:"mesh_peers,omitempty"`
	Join               string      `toml:"join,omitempty"`
}

// ValidateClusterJoinURL checks that raw is a plain http(s) origin without
// credentials, path, query, fragment or an out-of-range port.
func ValidateClusterJoinURL(field, raw string) error {
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil || (u.Path != "" && u.Path != "/") || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.Contains(raw, "#") || strings.HasSuffix(u.Host, ":") {
		return fmt.Errorf("%s requires an http(s) origin without credentials, path, query or fragment", field)
	}
	if u.Port() != "" {
		if n, err := strconv.ParseUint(u.Port(), 10, 16); err != nil || n == 0 {
			return fmt.Errorf("%s requires a port between 1 and 65535", field)
		}
	}
	return nil
}

func (c ClusterConfig) Validate() error {
	if c.Role != ClusterRoleMesh && c.MeshPeers != "" {
		return errors.New("cluster.mesh_peers requires the mesh role")
	}
	switch c.Role.Normalized() {
	case ClusterRoleMesh:
		if c.Join != "" {
			return errors.New("cluster.join requires the worker role")
		}
		_, err := ParseMeshPeers(c.MeshPeers)
		return err
	case ClusterRoleStandalone, ClusterRoleMaster:
		if c.Join != "" {
			return errors.New("cluster.join requires the worker role")
		}
	case ClusterRoleWorker:
		return ValidateClusterJoinURL("cluster.join", c.Join)
	default:
		return errors.New("cluster.role must be standalone, master, worker or mesh")
	}
	return nil
}

// APIKey resolves the same flag and environment precedence for serving,
// monitoring and reattaching. Never display or save the returned value.
func (c RouterConfig) APIKey(override string) string {
	if strings.TrimSpace(override) != "" {
		return strings.TrimSpace(override)
	}
	if v := strings.TrimSpace(os.Getenv("LLMMGR_API_KEY")); v != "" {
		return v
	}
	if v := strings.TrimSpace(os.Getenv(c.APIKeyEnv)); v != "" {
		return v
	}
	if c.APIKeyEnv == DefaultRouterAPIKeyEnv {
		return strings.TrimSpace(os.Getenv("LLMMGR_ROUTER_API_KEY"))
	}
	return ""
}

// ParseMeshPeers validates all destinations before sending any credential.
func ParseMeshPeers(raw string) ([]string, error) {
	peers := strings.Split(raw, ",")
	type destination struct {
		scheme, host string
		port         int
	}
	seen := map[destination]bool{}
	for i, v := range peers {
		origin := strings.TrimSpace(v)
		if err := ValidateClusterJoinURL("cluster.mesh_peers", origin); err != nil {
			return nil, err
		}
		origin = strings.TrimSuffix(origin, "/")
		u, _ := url.Parse(origin) // validated above
		port, _ := strconv.Atoi(u.Port())
		if port == 0 {
			port = 80
			if u.Scheme == "https" {
				port = 443
			}
		}
		host := strings.ToLower(u.Hostname())
		if ip, err := netip.ParseAddr(u.Hostname()); err == nil {
			host = ip.String()
		}
		key := destination{u.Scheme, host, port}
		if seen[key] {
			return nil, errors.New("duplicate mesh peer")
		}
		seen[key] = true
		peers[i] = origin
	}
	return peers, nil
}
