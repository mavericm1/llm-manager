package config

import (
	"errors"
	"net/url"
	"os"
	"strconv"
	"strings"
)

// ClusterConfig stores operator preferences only. Credentials are resolved
// at launch and are never part of the TOML document.
type ClusterConfig struct {
	Role string `toml:"role"`
	Join string `toml:"join,omitempty"`
}

func (c ClusterConfig) Validate() error {
	switch c.Role {
	case "standalone", "master", "":
		if c.Join != "" {
			return errors.New("cluster.join requires the worker role")
		}
	case "worker":
		u, err := url.Parse(c.Join)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil || (u.Path != "" && u.Path != "/") || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.Contains(c.Join, "#") || strings.HasSuffix(u.Host, ":") {
			return errors.New("cluster.join requires the master's http(s) URL without credentials, path, query or fragment")
		}
		if u.Port() != "" {
			if n, err := strconv.ParseUint(u.Port(), 10, 16); err != nil || n == 0 {
				return errors.New("cluster.join requires a port between 1 and 65535")
			}
		}
	default:
		return errors.New("cluster.role must be standalone, master or worker")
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
