package router

import (
	"container/list"
	"crypto/rand"
	"crypto/sha256"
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

type affinityKey [sha256.Size]byte
type affinityTarget [sha256.Size]byte

type affinityHint struct {
	key     affinityKey
	opening bool
}

func sessionHint(r *http.Request, model string, body []byte) affinityHint {
	for _, name := range []string{"X-Session-ID", "X-Conversation-ID", "Session-ID", "Session_id"} {
		if value := strings.TrimSpace(r.Header.Get(name)); value != "" {
			return explicitHint(model, value)
		}
	}
	return bodySessionHint(model, body)
}

// Protected by cluster.mu alongside pending assignments.
type affinityCache struct {
	entries map[affinityKey]*list.Element
	lru     list.List
}

type binding struct {
	key     affinityKey
	target  affinityTarget
	last    time.Time
	active  int
	outcome affinityOutcome
}

func (p provider) affinityTarget() affinityTarget {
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
	// Keep outstanding completions associated with the failed binding,
	// but don't steer new requests until another turn succeeds.
	if b.outcome == affinityFailed {
		return nil
	}
	return b
}

func (p provider) matchesBinding(b *binding, rank placementRank, autoload bool) bool {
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
	if h.key == (affinityKey{}) {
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
		a.entries = make(map[affinityKey]*list.Element)
	}
	if len(a.entries) >= maxBindings {
		a.remove(a.lru.Back())
	}
	b := &binding{key: h.key, target: target, last: now, active: 1}
	a.entries[h.key] = a.lru.PushFront(b)
	return b
}

type affinityOutcome uint8

const (
	affinityNeutral affinityOutcome = iota // Rejection, queue timeout or cancellation.
	affinitySuccess
	affinityFailed
)

func responseOutcome(status int, completed bool) affinityOutcome {
	switch status {
	case 0, http.StatusNotFound, http.StatusConflict, http.StatusBadGateway, http.StatusServiceUnavailable:
		return affinityFailed
	}
	if status >= 200 && status < 300 {
		if !completed {
			return affinityFailed
		}
		return affinitySuccess
	}
	return affinityNeutral
}

func (a *affinityCache) finish(b *binding, outcome affinityOutcome) {
	if b == nil {
		return
	}
	e := a.entries[b.key]
	if e == nil || e.Value != b {
		return // Evicted or rebound while this response was streaming.
	}
	b.active--
	if outcome != affinityNeutral {
		b.outcome = outcome
	}
	if outcome == affinitySuccess {
		b.last = time.Now()
		a.lru.MoveToFront(e)
	} else if b.active == 0 && b.outcome != affinitySuccess {
		a.remove(e)
	}
}
