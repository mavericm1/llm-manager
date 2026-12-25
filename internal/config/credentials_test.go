package config

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
)

func TestRouterCredentials(t *testing.T) {
	for _, env := range []string{"LLMMGR_API_KEY", DefaultRouterAPIKeyEnv, "LLMMGR_ROUTER_API_KEY", "LLMMGR_CLUSTER_TOKEN"} {
		t.Setenv(env, "")
	}
	p := PathsFromRoot(t.TempDir())
	cfg := DefaultConfig().Router
	saved, err := p.LoadCredentials()
	if err != nil || saved.Resolve(cfg, "", "") != (RouterCredentials{}) {
		t.Fatal("expected empty defaults")
	}
	want := RouterCredentials{APIKey: "private-key", ClusterToken: "private-token"}
	if err := p.SaveCredentials(want); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(p.CredentialsFile())
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatal("expected private credentials file")
	}
	saved, err = p.LoadCredentials()
	if err != nil || saved.Resolve(cfg, "", "") != want {
		t.Fatal("file defaults unavailable")
	}
	data, err := json.Marshal(saved)
	if err != nil || strings.Contains(fmt.Sprintf("%v %#v %s", saved, saved, data), "private-") {
		t.Fatal("credential disclosure")
	}
	t.Setenv("LLMMGR_API_KEY", "env-key")
	t.Setenv("LLMMGR_CLUSTER_TOKEN", "env-token")
	if saved.Resolve(cfg, "", "") != (RouterCredentials{"env-key", "env-token"}) {
		t.Fatal("environment should win")
	}
	if saved.Resolve(cfg, "temporary-key", "temporary-token") != (RouterCredentials{"temporary-key", "temporary-token"}) {
		t.Fatal("override should win")
	}
	if err := os.WriteFile(p.CredentialsFile(), []byte("cluster_token = private-value"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := p.LoadCredentials(); err == nil || strings.Contains(err.Error(), "private-value") {
		t.Fatal("malformed TOML must fail safely")
	}
	if err := os.Remove(p.CredentialsFile()); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(p.CredentialsFile(), 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := p.LoadCredentials(); err == nil || !strings.Contains(err.Error(), "config: read credentials.toml:") {
		t.Fatalf("expected wrapped read error, got %v", err)
	}
}
