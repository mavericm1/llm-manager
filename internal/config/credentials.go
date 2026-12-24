package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/BurntSushi/toml"
)

// RouterCredentials is stored separately from the shareable config.toml.
type RouterCredentials struct {
	APIKey       string `toml:"router_api_key,omitempty" json:"-"`
	ClusterToken string `toml:"cluster_token,omitempty" json:"-"`
}

func (RouterCredentials) String() string   { return "[redacted]" }
func (RouterCredentials) GoString() string { return "[redacted]" }

func (p Paths) CredentialsFile() string { return filepath.Join(p.ConfigHome(), "credentials.toml") }

func (p Paths) LoadCredentials() (RouterCredentials, error) {
	var c RouterCredentials
	data, err := os.ReadFile(p.CredentialsFile())
	if errors.Is(err, os.ErrNotExist) {
		return c, nil
	}
	if err != nil {
		return c, fmt.Errorf("config: read credentials.toml: %w", err)
	}
	// TOML diagnostics can include literal input. Never propagate them.
	md, err := toml.Decode(string(data), &c)
	if err != nil || len(md.Undecoded()) != 0 {
		return RouterCredentials{}, errors.New("invalid credentials.toml (expected router_api_key and/or cluster_token strings)")
	}
	c.APIKey = strings.TrimSpace(c.APIKey)
	c.ClusterToken = strings.TrimSpace(c.ClusterToken)
	return c, nil
}

func (p Paths) SaveCredentials(c RouterCredentials) error {
	data, err := toml.Marshal(c)
	if err != nil {
		return errors.New("cannot encode credentials.toml")
	}
	return WriteFileAtomicMode("credentials", p.CredentialsFile(), data, 0o600)
}

// Resolve applies launch overrides, then environment, then file defaults.
// Never persist the result, which may contain temporary credentials.
func (c RouterCredentials) Resolve(cfg RouterConfig, apiKey, token string) RouterCredentials {
	if k := cfg.APIKey(apiKey); k != "" {
		c.APIKey = k
	}
	if t := strings.TrimSpace(token); t != "" {
		c.ClusterToken = t
	} else if t := strings.TrimSpace(os.Getenv("LLMMGR_CLUSTER_TOKEN")); t != "" {
		c.ClusterToken = t
	}
	return c
}
