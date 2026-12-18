package acceptance

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestAcceptanceS6UnknownModel404 proves an unknown model reference is
// rejected with an OpenAI-shaped 404 and NEVER triggers a Hub or registry
// fetch: the mock servers record zero hits for the whole exchange.
func TestAcceptanceS6UnknownModel404(t *testing.T) {
	s := newScenarioEnv(t)

	// A valid catalog entry so the router is properly provisioned (the
	// unknown model must fail on identity, not on a broken catalog).
	seedHubModelSet(t, s.env, "testorg", "tiny", "0123456789abcdef0123456789abcdef01234567", "f32", modelFixture(t))
	seedEngineInstall(t, s.env, engineBinary())
	addCatalogEntry(t, s.env, "tiny", "hf:testorg/tiny", "f32")

	serve := s.env.startCLI("serve", "--host", "127.0.0.1", "--port", "0")
	baseURL := waitForServeURL(t, s.env, serve, 60*time.Second)
	client := s.ca.client()
	if err := waitURLHealthy(t, client, baseURL+"/healthz", 30*time.Second); err != nil {
		t.Fatalf("router health: %v", err)
	}

	hubBefore := s.hub.srv.hits.totalHits()
	regBefore := s.reg.srv.hits.totalHits()

	// The attack-shaped reference from the scenario: an unknown org/repo
	// with a quant. Three OpenAI-shaped endpoints must all 404.
	unknown := "hf:attacker/huge-70b:Q4_K_M"
	for _, path := range []string{"/v1/chat/completions", "/v1/completions", "/v1/embeddings"} {
		payload := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi"}],"max_tokens":4}`, unknown)
		resp, err := client.Post(baseURL+path, "application/json", strings.NewReader(payload))
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("POST %s unknown model = %d, want 404: %s", path, resp.StatusCode, tailString(string(body), 400))
			continue
		}
		// OpenAI-shaped error envelope: {"error":{"message","type","param","code"}}.
		var env struct {
			Error struct {
				Message string  `json:"message"`
				Type    string  `json:"type"`
				Code    *string `json:"code"`
				Param   *string `json:"param"`
			} `json:"error"`
		}
		if err := json.Unmarshal(body, &env); err != nil {
			t.Errorf("POST %s: response is not a JSON error envelope: %v (%s)", path, err, tailString(string(body), 300))
			continue
		}
		if env.Error.Message == "" || env.Error.Type == "" {
			t.Errorf("POST %s: error envelope missing message/type: %s", path, tailString(string(body), 300))
		}
		if env.Error.Code == nil || *env.Error.Code != "model_not_found" {
			t.Errorf("POST %s: error code = %v, want model_not_found", path, env.Error.Code)
		}
	}

	// ZERO hits to the mock Hub and the mock registry: an unknown model
	// never reaches the network.
	if got := s.hub.srv.hits.totalHits() - hubBefore; got != 0 {
		t.Errorf("mock hub received %d hits during the unknown-model exchange, want 0", got)
	}
	if got := s.reg.srv.hits.totalHits() - regBefore; got != 0 {
		t.Errorf("mock registry received %d hits during the unknown-model exchange, want 0", got)
	}

	// Clean shutdown.
	if err := serve.cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("SIGTERM serve: %v", err)
	}
	code, ok := serve.wait(60 * time.Second)
	if !ok {
		t.Fatal("serve did not exit within 60s after SIGTERM")
	}
	if code != 0 {
		t.Fatalf("serve after SIGTERM = %d, want 0\nstderr: %s", code, serve.stderr.String())
	}
}
