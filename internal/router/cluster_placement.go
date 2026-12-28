package router

import (
	"encoding/hex"
	"maps"
	"net/http"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// clusterDigest returns a portable content digest for cross-node replica
// matching so identical weights imported via symlinks from different local
// paths (or pulled from Hub vs imported locally) match across machines.
func clusterDigest(w adapters.Workload) string {
	if len(w.ModelSet.Members) > 0 {
		members := make([]store.FileMember, len(w.ModelSet.Members))
		for i, m := range w.ModelSet.Members {
			m.SymlinkTarget = ""
			members[i] = m
		}
		if w.ModelSet.Format == "gguf" {
			ggufMembers := make([]store.FileMember, len(members))
			seen := make(map[[2]string]bool, len(members))
			collision := false
			for i, m := range members {
				m.RelativePath = path.Base(filepath.ToSlash(m.RelativePath))
				key := [2]string{m.Role, m.RelativePath}
				if seen[key] {
					collision = true
					break
				}
				seen[key] = true
				ggufMembers[i] = m
			}
			if !collision {
				if d, err := store.ComputeSetDigest(ggufMembers); err == nil {
					return d
				}
			}
		}
		if d, err := store.ComputeSetDigest(members); err == nil {
			return d
		}
	}
	return w.ModelSet.SetDigest
}

// Only public discovery metadata, identity and scheduling hints cross
// the wire. CatalogEntry itself contains sensitive local paths and options.
type nodeState struct {
	// A local routing lookup only builds the requested offer. Keep the
	// occupied slots separately to avoid counting active requests twice.
	resident map[string]bool
	// A local model can constrain replica identity even when this node
	// cannot offer it. Keep these constraints off the wire.
	expected    map[string]expectedModel
	MaxLoaded   int              `json:"max_loaded"`
	Queued      int              `json:"queued"`
	Models      map[string]offer `json:"models"`
	Occupied    int              `json:"occupied"`
	Busy        int              `json:"busy"`
	OriginAware bool             `json:"origin_aware,omitempty"`
	OriginBusy  int              `json:"origin_busy,omitempty"`
	DirectBusy  int              `json:"direct_busy,omitempty"`
}

type expectedModel struct {
	digest string
	index  int // index in the local entries used to build this state
}

type offer struct {
	// Local placement can use the scheduler key directly. On the wire
	// identify shared capacity by one of the exposed aliases instead.
	residency string
	AliasOf   string `json:"alias_of,omitempty"`
	// Older workers omit these hints. Zero slots means engine-managed concurrency.
	ParallelSlots  int            `json:"parallel_slots,omitempty"`
	Requests       int            `json:"requests,omitempty"`
	OriginRequests int            `json:"origin_requests,omitempty"`
	DirectRequests int            `json:"direct_requests,omitempty"`
	Model          modelEntryJSON `json:"model"`
	Digest         string         `json:"digest"`
	Fits           bool           `json:"fits_without_eviction"`
	Draining       bool           `json:"draining"`
	AliasConflict  bool           `json:"alias_conflict,omitempty"`
}

func (n nodeState) valid() bool {
	if n.Models == nil || n.Occupied < 0 || n.Queued < 0 || n.Busy < n.Queued || n.DirectBusy < 0 || n.DirectBusy > n.Busy || n.OriginBusy < 0 || n.OriginBusy > n.Busy-n.DirectBusy || n.MaxLoaded < 0 {
		return false
	}
	for id, o := range n.Models {
		if o.ParallelSlots < 0 || o.DirectRequests < 0 || o.DirectRequests > o.Requests || o.OriginRequests < 0 || o.OriginRequests > o.Requests-o.DirectRequests || id == "" || id != o.Model.ID || len(o.Digest) != 64 || o.Model.Architecture == nil {
			return false
		}
		if o.AliasOf != "" {
			primary, ok := n.Models[o.AliasOf]
			if !ok || primary.AliasOf != "" || primary.Digest != o.Digest {
				return false
			}
		}
		if _, err := hex.DecodeString(o.Digest); err != nil {
			return false
		}
		switch o.Model.Status {
		case StatusReady, StatusLoading, StatusUnloaded, StatusFailed:
		default:
			return false
		}
	}
	return true
}

func (rt *Router) localState(entries []CatalogEntry) nodeState {
	var state nodeState
	var now int64
	for i := range entries {
		e := &entries[i]
		if e.Provisioned {
			if e.Downloading {
				continue
			}
			if state.Models == nil {
				now = time.Now().Unix()
				state.Models = make(map[string]offer, len(entries))
			}
			if rt.addOffer(&state, *e, now, "") {
				continue
			}
		}
		if !e.Verifying && e.Workload.ModelSet.SetDigest == "" {
			continue
		}
		// No routes or insufficient device capacity still leave a known
		// local identity. Only a matching replica may serve this ID.
		if state.expected == nil {
			state.expected = make(map[string]expectedModel)
		}
		state.expected[e.PublicID] = expectedModel{digest: rt.catalog.clusterDigestFor(*e), index: i}
	}
	rt.addLoad(&state, "", true)
	return state
}

func (rt *Router) addOffer(state *nodeState, e CatalogEntry, now int64, origin string) bool {
	model := rt.modelEntryJSONFor(e, now)
	if len(model.Endpoints)+len(model.Operations) == 0 {
		return false
	}
	o := offer{Model: model}
	if !rt.sched.placementHint(e, &o, origin) {
		return false
	}
	o.Digest = rt.catalog.clusterDigestFor(e)
	state.Models[e.PublicID] = o
	return true
}

// Only report the requesting router's share of the current load. Local
// placement also needs the resident keys, which never cross the wire.
func (rt *Router) addLoad(state *nodeState, origin string, local bool) {
	s := rt.sched
	s.mu.Lock()
	state.Occupied = len(s.slots)
	state.MaxLoaded = s.cfg.MaxLoaded
	state.Queued = s.queuedCountLocked()
	state.Busy = state.Queued
	// Count at the scheduler level, since multiple aliases can share a slot.
	for _, g := range s.groups {
		state.DirectBusy += g.directWaiters()
		state.OriginBusy += g.originWaiters(origin)
	}
	if local && len(s.slots) != 0 && rt.cluster != nil && rt.cluster.cfg.aggregates() {
		state.resident = make(map[string]bool, len(s.slots))
	}
	for key, slot := range s.slots {
		if state.resident != nil {
			state.resident[key] = true
		}
		state.Busy += slot.inFlight
		state.DirectBusy += slot.directInFlight
		state.OriginBusy += slot.byOrigin[origin]
	}
	s.mu.Unlock()
}

// advertisedState groups aliases only within this provider. Equal weights
// with different runtime options can still occupy independent slots.
func (rt *Router) advertisedState(origin string) nodeState {
	// A heartbeat needs only eligible offers. Read a single snapshot without
	// materializing a catalog list or building local identity constraints.
	snap := rt.catalog.snap.Load()
	size := 0
	if snap != nil {
		size = snap.provisionedCount
	}
	state := nodeState{
		OriginAware: origin != "" && rt.cluster != nil && rt.cluster.cfg.MeshPeers != "",
		Models:      make(map[string]offer, size),
	}
	if size > 0 {
		now := time.Now().Unix()
		for _, record := range snap.ordered {
			if record.entry.Provisioned && !record.entry.Downloading {
				rt.addOffer(&state, record.entry, now, origin)
			}
		}
	}
	rt.addLoad(&state, origin, false)
	if len(state.Models) < 2 {
		return state
	}
	first := make(map[string]string, len(state.Models))
	for id, o := range state.Models {
		if name := first[o.residency]; name == "" || id < name {
			first[o.residency] = id
		}
	}
	for id, o := range state.Models {
		if name := first[o.residency]; name != id {
			o.AliasOf = name
			state.Models[id] = o
		}
	}
	return state
}

// directWaiters counts queued worker-local clients with the scheduler locked.
func (g *waitGroup) directWaiters() int {
	count := 0
	for _, w := range g.waiters {
		if w.directWorker {
			count++
		}
	}
	return count
}

func (g *waitGroup) originWaiters(origin string) int {
	if origin == "" {
		return 0
	}
	count := 0
	for _, w := range g.waiters {
		if w.origin == origin {
			count++
		}
	}
	return count
}

// A hint is advisory. Admission always rechecks capacity on the serving
// node under the scheduler lock, including exclusive external engines.
func (s *scheduler) placementHint(e CatalogEntry, o *offer, origin string) bool {
	key := e.Workload.ResidencyKey()
	o.residency = key
	s.mu.Lock()
	defer s.mu.Unlock()
	o.ParallelSlots = e.Workload.Options.ParallelSlots
	if g := s.groupByKey[key]; g != nil {
		o.Requests = len(g.waiters)
		o.DirectRequests = g.directWaiters()
		o.OriginRequests = g.originWaiters(origin)
	}
	if slot := s.slots[key]; slot != nil {
		o.Requests += slot.inFlight
		o.DirectRequests += slot.directInFlight
		o.OriginRequests += slot.byOrigin[origin]
		o.Draining = slot.draining || slot.state == slotStopping
		o.AliasConflict = slot.workload.PublicModelID != e.PublicID
		return true
	}
	g := s.newGroup(e, key)
	exclusive := s.effectiveExclusiveAll(g)
	o.Fits = len(s.slots) < s.cfg.MaxLoaded && !s.hasExclusiveSlotLocked() && (!exclusive || len(s.slots) == 0)
	if s.ledger != nil && (!exclusive || s.ledgerTracksBackend(g.workload.Engine.Backend)) {
		req := g.placementRequest(s.cfg)
		if _, err := PlanPlacementForCapacity(s.ledger, req); err != nil {
			return false
		}
		if o.Fits {
			_, err := PlanPlacement(s.ledger, req)
			o.Fits = err == nil
		}
	}
	return true
}

type provider struct {
	node  *peer
	offer offer
}

type assignment struct {
	address, id, digest string
	residency           string
}

func (p provider) key() assignment {
	if p.node.address == "" && p.offer.residency != "" {
		return assignment{residency: p.offer.residency}
	}
	id := p.offer.Model.ID
	if p.offer.AliasOf != "" {
		id = p.offer.AliasOf
	}
	return assignment{address: p.node.address, id: id, digest: p.offer.Digest}
}

// Local definitions take precedence over incompatible replicas. With no
// local definition, conflicting digests make the ID ambiguous and hidden.
func providers(peers map[string]*peer, local nodeState, id string) []provider {
	var out []provider
	home, defined := local.Models[id]
	expected, constrained := local.expected[id]
	if defined {
		out = append(out, provider{&peer{state: local}, home})
	}
	for _, addr := range slices.Sorted(maps.Keys(peers)) {
		p := peers[addr]
		if (defined || constrained) && p.prefix != "" {
			continue
		}
		o, ok := p.state.Models[id]
		if !ok || (constrained && o.Digest != expected.digest) {
			continue
		}
		if len(out) > 0 && o.Digest != out[0].offer.Digest {
			if defined {
				continue
			}
			return nil
		}
		out = append(out, provider{p, o})
	}
	return out
}

func mergeStrings(a, b []string) []string {
	out := slices.Clone(a)
	for _, v := range b {
		if !slices.Contains(out, v) {
			out = append(out, v)
		}
	}
	return out
}

func (n nodeState) addUnavailableIDs(ids map[string]bool, entries []CatalogEntry) {
	for id, expected := range n.expected {
		e := &entries[expected.index]
		if e.Provisioned || e.Verifying || e.ProvisionError != "" {
			ids[id] = true
		}
	}
}

func (rt *Router) clusterModels(entries []CatalogEntry) []modelEntryJSON {
	local := rt.localState(entries)
	c := rt.cluster
	c.mu.Lock()
	now := time.Now()
	c.expireLocked(now)
	var peers map[string]*peer
	if len(c.peers) != 0 {
		peers = maps.Clone(c.peers)
	}
	c.mu.Unlock()
	ids := make(map[string]bool, len(local.Models)+len(local.expected))
	// Keep the status of a known local model visible through verification
	// and failure. A matching usable replica still takes precedence.
	local.addUnavailableIDs(ids, entries)
	for id := range local.Models {
		ids[id] = true
	}
	for _, p := range peers {
		for id := range p.state.Models {
			ids[id] = true
		}
	}
	out := make([]modelEntryJSON, 0, len(ids))
	created := now.Unix()
	for _, id := range slices.Sorted(maps.Keys(ids)) {
		providers := providers(peers, local, id)
		if len(providers) == 0 {
			if expected, ok := local.expected[id]; ok {
				e := &entries[expected.index]
				if e.Provisioned {
					// A blocked workload must not advertise its engine's routes.
					m := rt.modelEntryJSONFor(CatalogEntry{PublicID: id}, created)
					m.Status = StatusFailed
					out = append(out, m)
				} else if e.Verifying || e.ProvisionError != "" {
					out = append(out, rt.modelEntryJSONFor(*e, created))
				}
			}
			continue
		}
		m := providers[0].offer.Model
		for _, p := range providers[1:] {
			other := p.offer.Model
			if statusRank(other.Status) < statusRank(m.Status) {
				m.Status = other.Status
			}
			m.Capabilities = mergeStrings(m.Capabilities, other.Capabilities)
			m.Endpoints = mergeStrings(m.Endpoints, other.Endpoints)
			m.Operations = mergeStrings(m.Operations, other.Operations)
			m.Architecture = &modelArchitectureJSON{
				InputModalities:  mergeStrings(m.Architecture.InputModalities, other.Architecture.InputModalities),
				OutputModalities: mergeStrings(m.Architecture.OutputModalities, other.Architecture.OutputModalities),
			}
		}
		// Placement selects by endpoint without inspecting message content.
		// Every eligible chat replica must therefore accept video_url.
		inputs := m.Architecture.InputModalities
		if i := slices.Index(inputs, "video"); i >= 0 && slices.ContainsFunc(providers, chatWithoutVideo) {
			m.Architecture.InputModalities = slices.Delete(inputs, i, i+1)
		}
		out = append(out, m)
	}
	return out
}

func chatWithoutVideo(p provider) bool {
	m := p.offer.Model
	return slices.Contains(m.Endpoints, "/v1/chat/completions") && !slices.Contains(m.Architecture.InputModalities, "video")
}

func statusRank(st ModelStatus) int {
	switch st {
	case StatusReady:
		return 0
	case StatusLoading:
		return 1
	case StatusUnloaded:
		return 2
	default:
		return 3
	}
}

type placementRank int

const (
	preferReady placementRank = iota
	preferResidentQueue
	preferLoading
	preferEmpty
	preferSpare
	preferQueue
	preferIdleEviction
	preferBusyEviction
	preferDraining
	preferFailed
	preferAliasConflict
)

func (c *cluster) score(p provider, aliasSensitive, allowAutoload bool) (priority placementRank, load int) {
	n := p.node.state
	occupied := n.Occupied
	sent := 0
	for k, count := range c.pending {
		if k.address != p.node.address {
			continue
		}
		sent += count
		resident := n.resident[k.residency]
		if k.address != "" {
			resident = statusRank(n.Models[k.id].Model.Status) < 2
		}
		if !resident {
			occupied++
		}
	}
	// Add pending work only to demand outside this router. On a local
	// mesh node our assignments overlap direct clients. On another mesh
	// node they overlap only handoffs from us, never a third router.
	// Legacy workers report direct demand or omit it (zero).
	otherBusy, otherRequests := n.DirectBusy, p.offer.DirectRequests
	if p.node.address == "" && c.cfg.MeshPeers != "" {
		otherBusy, otherRequests = n.Busy-n.DirectBusy, p.offer.Requests-p.offer.DirectRequests
	} else if n.OriginAware {
		otherBusy, otherRequests = n.Busy-n.OriginBusy, p.offer.Requests-p.offer.OriginRequests
	}
	load = max(sent+otherBusy, n.Busy)
	pending := c.pending[p.key()]
	demand := max(pending+otherRequests, p.offer.Requests)
	full := c.cfg.ReplicateOnBusy && p.offer.ParallelSlots > 0 && demand >= p.offer.ParallelSlots
	switch {
	case aliasSensitive && p.offer.AliasConflict:
		return preferAliasConflict, load
	case p.offer.Draining:
		return preferDraining, load
	case full && !allowAutoload && p.offer.Model.Status == StatusReady:
		// A ready copy with a queue still beats any copy requiring a load.
		return preferResidentQueue, demand - p.offer.ParallelSlots
	case full && (p.offer.Model.Status == StatusReady || p.offer.Model.Status == StatusLoading || pending > 0):
		// Compare overflow for this model, excluding unrelated workloads.
		return preferQueue, demand - p.offer.ParallelSlots
	case p.offer.Model.Status == StatusReady:
		return preferReady, load
	case p.offer.Model.Status == StatusLoading || pending > 0:
		return preferLoading, load
	case p.offer.Model.Status == StatusFailed:
		return preferFailed, load
	case occupied == 0:
		return preferEmpty, load
	case p.offer.Fits && occupied == n.Occupied:
		return preferSpare, load
	case load == 0:
		return preferIdleEviction, load
	default:
		return preferBusyEviction, load
	}
}

func (route inferenceRoute) writeVerifying(w http.ResponseWriter) {
	w.Header().Set("Retry-After", "5")
	route.writeError(w, http.StatusServiceUnavailable, errTypeServer, "model_unavailable", "model",
		"The model is temporarily unavailable while local files are verified. Retry shortly.")
}

// resolve selects and accounts for a destination atomically. Tracking
// outstanding requests bridges the gap before the next worker heartbeat.
// A nil node means local admission. The caller holds release through EOF.
func (rt *Router) resolve(route inferenceRoute, w http.ResponseWriter, r *http.Request, id string, failed *peer, hint affinityHint) (entry CatalogEntry, remote *peer, release func(affinityOutcome), ok bool) {
	entry, exists := rt.catalog.Get(id)
	c := rt.cluster
	// Internal requests terminate here, even when this peer also routes clients.
	method, routePath, internal := strings.Cut(r.Pattern, " "+clusterPath)
	forwarded := internal && method == route.method() && routePath == route.path
	if c == nil || !c.cfg.aggregates() || forwarded {
		if !exists {
			route.writeError(w, 404, errTypeInvalidRequest, "model_not_found", "model", unknownModelMessage(id))
			return
		}
		if forwarded && ((!entry.Provisioned && !entry.Verifying) || r.Header.Get(digestHeader) != rt.catalog.clusterDigestFor(entry)) {
			route.writeError(w, 409, errTypeInvalidRequest, "model_changed", "model", "Worker model changed. Refresh the model list.")
			return
		}
		if entry.Verifying {
			route.writeVerifying(w)
			return
		}
		return entry, nil, nil, true
	}
	var entries []CatalogEntry
	if exists {
		entries = []CatalogEntry{entry}
	}
	allowAutoload := true
	if route.api == LlamaCompletion || route.api == LlamaInfill {
		// Full validation and error reporting happen before forwarding.
		allowAutoload, _ = llamaAutoload(r.URL.RawQuery)
	}
	local := rt.localState(entries)
	c.mu.Lock()
	now := time.Now()
	c.expireLocked(now)
	bound := c.affinity.lookup(hint, now)
	choices := providers(c.peers, local, id)
	if failed != nil && (len(choices) == 0 || choices[0].offer.Digest != failed.state.Models[id].Digest) {
		c.mu.Unlock()
		route.writeError(w, 503, errTypeServer, "model_unavailable", "model", "The serving node disconnected.")
		return
	}
	var best provider
	var priority placementRank
	var load int
	for _, p := range choices {
		// A concurrent renewal may have replaced the failed snapshot.
		// Keep the single fallback attempt for another provider.
		if failed != nil && p.node.address == failed.address {
			continue
		}
		m := p.offer.Model
		supported := slices.Contains(m.Endpoints, route.path)
		if route.get {
			supported = slices.Contains(m.Operations, route.method()+" "+route.path)
		}
		if !supported {
			continue
		}
		rank, busy := c.score(p, route.aliasSensitive(), allowAutoload)
		if p.matchesBinding(bound, rank, allowAutoload) {
			best = p
			break
		}
		if best.node == nil || rank < priority || rank == priority && busy < load {
			best, priority, load = p, rank, busy
		}
	}
	if best.node == nil {
		c.mu.Unlock()
		if failed != nil {
			route.writeError(w, 503, errTypeServer, "model_unavailable", "model", "The serving node disconnected.")
			return
		}
		if entry.Verifying {
			route.writeVerifying(w)
			return
		}
		if _, offered := local.Models[id]; !offered && exists && entry.Provisioned && !entry.Downloading {
			// No replica serves this operation. Let local validation and
			// admission report the actual endpoint or capacity error.
			return entry, nil, nil, true
		}
		if len(choices) == 0 {
			if _, known := local.expected[id]; known && entry.ProvisionError != "" {
				return entry, nil, nil, true
			}
			route.writeError(w, 404, errTypeInvalidRequest, "model_not_found", "model", unknownModelMessage(id))
			return
		}
		code := "unsupported_endpoint"
		if route.api == 0 {
			code = "endpoint_unsupported"
		}
		route.writeError(w, 400, errTypeInvalidRequest, code, "model", "Model does not support this operation.")
		return
	}
	key := best.key()
	c.pending[key]++
	binding := c.affinity.start(hint, best, now)
	c.mu.Unlock()
	release = func(outcome affinityOutcome) {
		c.mu.Lock()
		defer c.mu.Unlock()
		c.affinity.finish(binding, outcome)
		c.pending[key]--
		if c.pending[key] == 0 {
			delete(c.pending, key)
		}
	}
	if key.address != "" {
		remote = best.node
	}
	return entry, remote, release, true
}
