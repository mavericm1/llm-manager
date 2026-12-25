package router

import (
	"bytes"
	"container/list"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"net/http"
	"strings"
	"time"
)

const (
	maxBindings = 4096
	bindingTTL  = 30 * time.Minute
)

// Salt even low-entropy opening messages. Neither prompts nor client identifiers
// belong in the placement table, logs, or worker advertisements.
var affinitySalt = rand.Text()

type affinityHint struct {
	key     [32]byte
	opening bool
}

func sessionHint(r *http.Request, model string, body []byte) affinityHint {
	key := func(kind, value string) affinityHint {
		return affinityHint{key: sha256.Sum256([]byte(affinitySalt + kind + "\x00" + model + "\x00" + value))}
	}
	for _, name := range []string{"X-Session-ID", "X-Conversation-ID", "Session-ID", "Session_id"} {
		if value := strings.TrimSpace(r.Header.Get(name)); value != "" {
			return key("id", value)
		}
	}
	// Keep optional parsing independent of admission and avoid copying large
	// multimodal payloads. Explicit headers work at every body size.
	if len(body) > 128<<10 {
		return affinityHint{}
	}
	fields, err := requestFields(body)
	if err != nil {
		return affinityHint{}
	}
	for _, name := range []string{"session_id", "conversation_id", "prompt_cache_key"} {
		var value string
		if json.Unmarshal(fields[name], &value) == nil && strings.TrimSpace(value) != "" {
			return key("id", strings.TrimSpace(value))
		}
	}
	if metadata, ok := fields["metadata"]; ok {
		var ids struct {
			Session      string `json:"session_id"`
			Conversation string `json:"conversation_id"`
		}
		if json.Unmarshal(metadata, &ids) == nil {
			for _, id := range []string{ids.Session, ids.Conversation} {
				if value := strings.TrimSpace(id); value != "" {
					return key("id", value)
				}
			}
		}
	}
	// Decode only through the opening user turn, regardless of history length.
	d := json.NewDecoder(bytes.NewReader(fields["messages"]))
	if token, err := d.Token(); err != nil || token != json.Delim('[') {
		return affinityHint{}
	}
	for d.More() {
		var msg struct {
			Role    string
			Content json.RawMessage
		}
		if d.Decode(&msg) != nil {
			break
		}
		if msg.Role != "user" {
			continue
		}
		var content string
		if json.Unmarshal(msg.Content, &content) != nil || strings.TrimSpace(content) == "" {
			break
		}
		h := key("chat", content)
		// Learn on a new conversation, but never steer independent
		// openings to the same host just because they say "hello".
		h.opening = !d.More()
		return h
	}
	return affinityHint{}
}

// Protected by cluster.mu alongside pending assignments.
type affinityCache struct {
	entries map[[32]byte]*list.Element
	lru     list.List
}

type binding struct {
	key, target [32]byte
	last        time.Time
	active      int
	confirmed   bool
}

func (p provider) affinityTarget() [32]byte {
	return sha256.Sum256([]byte(p.node.address + "\x00" + p.node.session + "\x00" + p.offer.Digest + "\x00" + p.offer.residency))
}

func (a *affinityCache) remove(e *list.Element) {
	delete(a.entries, e.Value.(*binding).key)
	a.lru.Remove(e)
}

func (a *affinityCache) lookup(h affinityHint, now time.Time) *binding {
	e := a.entries[h.key]
	if e == nil || h.opening {
		return nil
	}
	b := e.Value.(*binding)
	if now.Sub(b.last) >= bindingTTL && b.active == 0 {
		a.remove(e)
		return nil
	}
	return b
}

func (b *binding) prefers(p provider, rank int, autoload bool) bool {
	if b == nil || rank >= preferDraining || p.offer.Model.Status == StatusFailed || b.target != p.affinityTarget() {
		return false
	}
	if p.offer.Model.Status == StatusReady {
		return true
	}
	// An unloaded snapshot predating a worker request may simply be stale.
	// A fresh unload means eviction, so return to normal scoring.
	return autoload && (p.offer.Model.Status == StatusLoading || b.active > 0 ||
		p.node.address != "" && p.node.observed.Before(b.last))
}

func (a *affinityCache) start(h affinityHint, p provider, now time.Time) *binding {
	if h.key == [32]byte{} {
		return nil
	}
	target := p.affinityTarget()
	if e := a.entries[h.key]; e != nil {
		b := e.Value.(*binding)
		if !h.opening && b.target == target {
			b.active++
			a.lru.MoveToFront(e)
			return b
		}
		a.remove(e)
	}
	if a.entries == nil {
		a.entries = make(map[[32]byte]*list.Element)
	}
	if len(a.entries) >= maxBindings {
		a.remove(a.lru.Back())
	}
	b := &binding{key: h.key, target: target, last: now, active: 1}
	a.entries[h.key] = a.lru.PushFront(b)
	return b
}

func (a *affinityCache) finish(b *binding, status int) {
	if b == nil {
		return
	}
	e := a.entries[b.key]
	if e == nil || e.Value != b {
		return // Evicted or rebound while this response was streaming.
	}
	b.active--
	if status >= 200 && status < 300 {
		b.confirmed = true
		b.last = time.Now()
		a.lru.MoveToFront(e)
	} else if b.active == 0 && (!b.confirmed || status == http.StatusConflict || status == http.StatusBadGateway || status == http.StatusServiceUnavailable) {
		a.remove(e)
	}
}
