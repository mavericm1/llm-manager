---
name: llm-manager-cluster
description: Set up, verify and troubleshoot multi-host llmmgr mesh or master/worker clusters, including missing models, peer prefixes, busy replicas and queue timeouts.
---

# Operate an llmmgr cluster

Start with the running topology. On each authorized host check `llmmgr --version`,
`llmmgr serve --help` and `llmmgr cluster status --json`. Use
`--address IP:PORT` with that host's actual local listener when the saved bind
differs. Status is local-only. A standalone router has no cluster snapshot.
Compare the live role with saved settings and any launch overrides before
changing configuration.

## Choose the topology

- **Mesh** lets every router serve as an entry point. Give each node a
  comma-separated list of all other origins. Node A learns about B when B
  advertises to A. Listing B on A alone sends offers in the opposite direction.
  Nodes advertise only local models. Handoffs stop after one hop.
- **Master and workers** provide one combined endpoint. Launch the master
  with `--cluster-master` and each worker with `--join http://MASTER:8080`.
  Direct worker clients see only local models.
- **Standalone** overrides a saved cluster role with `--standalone`.

Check that each provider has the exposed catalog entry, weights and engine.
A request runs entirely on one host. Joining does not transfer weights.
Use an encrypted private network with direct return paths to each source IP
and listening port. Callbacks and inference use plain HTTP. Configure a
distinct router API key per host and a separate shared cluster token via
private credentials or `LLMMGR_API_KEY` and `LLMMGR_CLUSTER_TOKEN`.
Keep secrets out of command arguments, output and shared configuration.
Any holder of the membership token can register. Peer lists control outbound
advertisements only.

For example, on 10.0.0.10 with credentials already configured, run

```sh
llmmgr serve --host 10.0.0.10 --port 8080 \
  --mesh http://10.0.0.11:8080,http://10.0.0.12:8080 --prefix-worker-models=false --replicate-on-busy
```

In **Config → C** or **Dashboard → Shift+S**, put comma-separated URLs in
`cluster.mesh_peers` for mesh mode. Leave `cluster.join` blank.
For persistent settings use **Config → C** or edit the existing `[cluster]`
table in `config.toml`. Set `role = "mesh"` and `mesh_peers` to the same URL
list as a single string. Use `join` only for a worker. Check flag availability
before writing settings to older builds. Restart for role, peer or credential
changes. SIGHUP reloads local catalogs and external definitions.

## Verify routing

1. On every entry node compare `nodes`, `models[].providers` and
   `models[].ready` with expectations. `local` means the reporting node.
   Mesh status shows incoming registrations. It omits outbound destinations
   and registration results. If B cannot see A, check A's effective peer list
   for B and inspect A's service logs, stderr or TUI events for failed
   registration. Verify the return path from B to A. Expect renewals every
   five seconds and expiry after 15 seconds without a successful renewal.
2. Compare the client's authenticated `GET /v1/models` with local
   `llmmgr catalog list --endpoints --json` on each provider. For a missing
   ID check exposure, provisioning, memory fit, endpoint and conflicts.
   With grouped IDs, a known local model can use a peer with matching
   weights and the requested route even when the local copy is unavailable.
   Incompatible remote-only copies hide the ID; an unavailable local entry
   with an incompatible peer stays visible on `/v1/models` as `loading` or
   `failed` while `cluster status` marks `conflict`. Compare member roles,
   names, sizes and hashes with `llmmgr inspect REF --json`. Give different
   quants or incompatible profiles separate IDs.
   Without a matching provider, pending file checks show `"verifying":true`
   and `"status":"loading"`. On HTTP 503 with `Retry-After: 5`, wait five
   seconds before retrying.
   Failed checks, insufficient capacity or missing routes leave a known
   local ID visible as `failed` without routes. Run `llmmgr catalog check <id>`
   on that host and check device capacity.
3. To **pin a peer**, enable `--prefix-worker-models` on the entry node
   and copy the exact ID from its discovery response. Bare IDs now select only the local node.
   Check the returned model field in JSON and streaming responses where
   supported. Prefixed requests stay pinned even with replication enabled.
4. To **load another copy**, override saved prefixes with
   `--prefix-worker-models=false` for grouped routing, enable
   `--replicate-on-busy` on each entry node and configure explicit catalog
   `--slots` on compatible replicas with the same ID and weights. Zero
   leaves concurrency to the engine. Aliases sharing an engine draw from the
   same parallel slots. Check spare residency capacity and
   memory. For clustered JSON inference, send the same opaque `X-Session-ID`
   from the first turn of a conversation through the same router and model
   ID. Follow-ups can queue on the original provider even with replication
   enabled. Use distinct session IDs to test independent conversations.
   With permission to generate load, hold one stream on a one-slot
   copy, overlap a second request and inspect active, queued and ready
   counts on each node. Confirm both requests finish and queues drain.
   Simultaneous requests at different entry nodes can race peer updates.
5. For an authorized resilience test, isolate state and ports, stop only a
   test peer, and verify surviving nodes can still route to each other.
   Clients using the stopped address must reconnect. Restore or remove test
   processes and temporary state when finished.

Distinguish `queue_timeout` (busy slots) from `load_timeout` (cold admission).
Refresh discovery on `409 model_changed`. After `504 upstream_timeout` check
the serving node before retrying. Delivery may already have occurred.
Avoid replaying uncertain requests, partial streams or WebSocket sessions.
Report which directions, models and failure cases were actually tested.
