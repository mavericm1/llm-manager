# Cluster operations

Each node runs `llmmgr serve`. The master routes a request to one
provider. Workers can also serve their own clients. Every model must fit on
one node. Provision weights, engines and external definitions on each provider.

For routing from every host, use `llmmgr serve --mesh http://PEER:8080,http://OTHER:8080`
on each host with its own reachable bind address. List all other hosts and
use the credentials below. Save `role = "mesh"` and `mesh_peers` as a
comma-separated string in `[cluster]`. Check each node like a master.
Only local offers are advertised. Handoffs stop after one hop.
Apply `--prefix-worker-models` or `--replicate-on-busy` at each entry point.

## Check the running cluster

Run these commands on the router host. Override the address when the actual
listener differs from `router.bind`, using a local IP or `localhost` and the
actual nonzero port. A standalone router has no cluster snapshot.

```sh
llmmgr cluster status
llmmgr cluster status --address 127.0.0.1:8080 --json
```

- On the master, inspect `nodes`, `models[].providers` and `models[].ready`.
  The value `local` means the master. A worker appears as `host:port`.
  Providers can serve a model even if no copies are currently loaded.
- On a worker, require `registered: true` to confirm membership. The field
  is omitted when false. Check its `master` address and registration logs.
- `GET /v1/models` on the master combines eligible offers by default.
  To target a worker, start the master with `--prefix-worker-models` or set
  `prefix_worker_models = true` in `[cluster]` and restart. Copy the full ID
  (for example `gpu01-3a85be10/org/model`) from discovery. This exposes short
  hostnames to clients. The tag changes with the worker IP or port. Local
  and direct worker IDs stay unchanged. Use `--prefix-worker-models=false`
  for grouped routing on one launch.
  `llmmgr catalog list --endpoints --json` describes the local catalog only.
  Check each provider directly when diagnosing endpoint differences.
- To load another copy of a busy shared ID, enable `--replicate-on-busy` on the master and configure explicit `--slots` on each replica. Prefixed IDs stay pinned to their worker.
- Use the local **router API key** for status. A one-time key supplied at
  launch is unavailable to a later CLI or reattached TUI. Supply the matching
  key through the environment or private credentials file. `cluster status`
  has no `--api-key` option. Never send the membership token as a client key.

## Start or change membership

Use mutually trusted hosts on an encrypted private network. Worker callbacks
and forwarded requests use plain HTTP. The master must reach each worker's
source IP and listening port. Avoid NAT, port remapping and proxies.

For network operation use a separate client API key per router and one
shared cluster token distinct from those keys. Keep the token free of
whitespace and commas. Set `LLMMGR_API_KEY` and `LLMMGR_CLUSTER_TOKEN` or
use [private credentials](config-and-state.md).
Tokenless loopback allows registration by other local processes.

With credentials supplied, use reachable private interface addresses.
Run each command on its respective host.

```sh
# Master
llmmgr serve --host 10.0.0.10 --port 8080 --cluster-master
# Worker
llmmgr serve --host 10.0.0.11 --port 8080 --join http://10.0.0.10:8080
```

Use one role override per launch. `--standalone` bypasses a saved role.
For persistent defaults use `[cluster]` in `config.toml` or TUI **Config → C**.
Only workers set `join`. Supply an HTTP(S) origin without credentials, path,
query or fragment. Restart for role, bind or credential changes. SIGHUP
reloads the local catalog and external definitions. Verify membership and
discovery again after changes.

## Keep a conversation on one provider

For clustered JSON inference, send a unique, opaque `X-Session-ID` from the
first turn. Reuse it with the same public model ID and entry router. A
follow-up can queue on the original provider even with `--replicate-on-busy`.
Use different session IDs for independent requests when testing replication.
The preference expires after 30 idle minutes, clears on restart and can
change when the original provider becomes unavailable.

## Diagnose missing IDs and unexpected placement

1. Check registration, exposure, provisioning and memory fit. Missing
   downloads can return 404. With grouped routing, a known local model
   can use a peer with the same ID, content digest and requested route
   even while the local copy is unavailable.
2. Without a matching provider, check `GET /v1/models` on the entry router.
   A linked model awaiting checks shows `"status":"loading"` and
   `"verifying":true`. HTTP 503 includes `Retry-After: 5`. Failed checks,
   insufficient capacity and models with no routes show `failed` with
   no advertised routes. Run `llmmgr catalog check <id>` on the affected
   host and check memory limits. Look for `conflict` and `conflicts` in
   `llmmgr cluster status --json`. Incompatible remote-only copies hide
   the ID from clients, while an unavailable local entry with an
   incompatible peer stays visible on `GET /v1/models` as `loading` or
   `failed` and also reports `conflict` in `cluster status`.
3. Compare `llmmgr inspect REF --json` on each provider. Replica matching
   uses the public ID and normalized member identity. Compare roles, sizes,
   SHA-256 hashes and filenames. Symlink targets are ignored. GGUF uses
   basenames when unique within each role. Safetensors and colliding GGUF
   names retain relative paths. Local `set.set_digest` values can differ
   for valid replicas. Use separate public IDs for different quants.
4. Keep context, vision and other input requirements consistent for a shared
   endpoint. Placement checks the route, so a text-only chat replica can
   receive an image request even if another replica advertises vision.
   Use separate IDs for incompatible profiles.
5. Expect ready replicas first, followed by pending loads, empty nodes and
   spare capacity. Realtime, raw completion and infill prefer providers
   without a resident alias conflict. Each node enforces its own limits.

Workers renew every five seconds and expire after 15 seconds without renewal.
A clean shutdown requests immediate removal. A failed POST dial permits one
retry with matching weights. Refresh discovery after `409 model_changed`.
On `504 upstream_timeout` the master dropped a worker while waiting for
response headers. The worker may have processed the request. Do not replay
an uncertain delivery, partial stream or WebSocket session.
