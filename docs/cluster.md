# Serve models across machines

Choose mesh mode for routing from any host or use a master to route requests to workers. A master can also run local models. Workers run the same router and continue to accept their own clients. Each request runs on one machine. A model must fit on that machine.

## Mesh mode

For agent-assisted setup and troubleshooting, see the [clustering skill](../skills/llm-manager-cluster/SKILL.md).

Each node accepts client requests, serves its own models and advertises its
local catalog to the other nodes. Use the same private network and credentials
setup described [below](#start-a-cluster). On each host, list every other
host, excluding itself. For example, run one command per machine.

```sh
llmmgr serve --host 10.0.0.10 --port 8080 --mesh http://10.0.0.11:8080,http://10.0.0.12:8080
llmmgr serve --host 10.0.0.11 --port 8080 --mesh http://10.0.0.10:8080,http://10.0.0.12:8080
llmmgr serve --host 10.0.0.12 --port 8080 --mesh http://10.0.0.10:8080,http://10.0.0.11:8080
```

In **Config → C** (saved defaults) or **Dashboard → Shift+S** (one launch),
select `mesh` for `cluster.role`. Enter the other nodes’ URLs in
`cluster.mesh_peers`, separated by commas. Leave `cluster.join` blank.
Press **Ctrl+S** to submit.

The first node’s equivalent `config.toml` settings with busy replication enabled are below.

```toml
[cluster]
role = "mesh"
mesh_peers = "http://10.0.0.11:8080,http://10.0.0.12:8080"
replicate_on_busy = true
prefix_worker_models = false
```

Send requests to any node using its own API key. Check `llmmgr cluster status`
locally on each host. The peer list controls outgoing advertisements. Any
trusted node with the cluster token can register. A node only routes to
providers that registered directly with it. Handoffs stop after one hop.
If B cannot see A, check A's launch settings and registration logs. Status
shows inbound peers and omits outbound registration results. Each peer
receives updates independently, so a slow registration does not delay
updates to other peers.
A clean departure requests immediate removal. Missed heartbeats expire
after 15 seconds. Clients connected to a failed node must reconnect to a
surviving node.

Use `--replicate-on-busy` with matching IDs, weights and explicit catalog
`--slots` to load another copy when a model fills up. Each node makes its
own placement decisions. Reports distinguish the receiving router’s handoffs
from other routers’ requests to avoid counting them twice. Simultaneous requests
at different nodes can still queue. Use `--prefix-worker-models` to select
a specific peer instead. Bare IDs select only local models and prefixed IDs stay
pinned even with replication enabled. Set these options on each client-facing
node and check its own `/v1/models` listing.

## Start a cluster

Use a trusted, encrypted private network with direct connectivity in both directions. The worker connects to the master, and the master connects back to the worker's source IP and listening port. **Callbacks and forwarded inference use plain HTTP.** Restrict access to the router ports. Avoid public networks, NAT, port remapping and HTTP proxies between nodes. Only join machines trusted with prompts and model responses.

1. Install a compatible version of llmmgr on each machine. Provision each machine's local models and engines as usual. The master can have an empty local catalog.
2. Use the same cluster token on every machine and a separate API key per router. Set them in [credentials.toml](configuration.md#credentialstoml), in the TUI, or with `LLMMGR_CLUSTER_TOKEN` and `LLMMGR_API_KEY`. Environment values take priority. All workers with the cluster secret can advertise models and receive matching requests. Use a distinct token without spaces, tabs, newlines or commas.
3. Bind to the private interface on each machine. In this example the master is `10.0.0.10` and the worker is `10.0.0.11`.

On the master run

```sh
llmmgr serve --host 10.0.0.10 --port 8080 --cluster-master
```

On the worker run

```sh
llmmgr serve --host 10.0.0.11 --port 8080 --join http://10.0.0.10:8080
```

Look for `registered with cluster master` on the worker. If registration fails, check the shared secret, outbound source address, firewall and listening port. The worker retries automatically. Repeat the worker command with each additional host's own address.

Use the master's API key from a client to inspect the combined catalog.

```sh
curl -fsS -H "Authorization: Bearer $LLMMGR_API_KEY" http://10.0.0.10:8080/v1/models
```

Send requests to the same base URL using an exact ID from the list. Client credentials stay at the master. The master uses a per-process worker credential for internal requests. Workers validate the expected model digest before local admission. Engine processes remain on loopback.

## Configure and monitor

In `llmmgr tui`, open **Config** with `0` and press `C` for **Router & Cluster**.
Choose `standalone`, `master`, `worker` or `mesh`. For a worker, enter the master's
URL in `cluster.join`. Set `router.bind` to the reachable private address.
Enter the masked `router_api_key` and `cluster_token` fields and press Ctrl+S.
The TUI saves them in a separate private `credentials.toml`. Clear a field to remove its saved value. Leave both empty for local testing on loopback with no environment overrides. For example, start `llmmgr serve --cluster-master --port 8080` and `llmmgr serve --join http://127.0.0.1:8080 --port 8081` on one machine with the default bind host. The TUI warns when a non-loopback address needs credentials. Startup fails until you supply them.

The same defaults apply to `llmmgr serve`. For example, a worker can use
this section in its existing `config.toml`.

```toml
[cluster]
role = "worker"
join = "http://10.0.0.10:8080"
```

Use `role = "master"` or `role = "standalone"` without `join` for other roles.
For one launch, override the saved role with `--standalone`, `--cluster-master`, `--mesh URL,URL`
or `--join URL`. A running router keeps its current settings until restart.
SIGHUP reloads the local catalog and `external-engines.toml`. Reload each
changed provider. Restart for changes to roles, binding or credentials.

On **Dashboard** (`1`), press `s` to start with defaults or `S` to configure one
launch. While running, `S` edits defaults for the next start.
The [Dashboard](tui.md#1-dashboard--serve-run-instances) shows live cluster
status below Router Server, or in its heading on narrow terminals.
Press `c` from Dashboard or Config to open the full monitor. Use `v`
to switch between nodes and models, Enter for details, and Esc to return.
The monitor follows the local router, including a reattached CLI process.
On the master it shows every live worker and the providers and ready copies
of each model. On a worker it shows registration and local models.

For the same snapshot in a terminal, use the local router's API key in the
environment or `credentials.toml`. Use `--address` with a local interface IP or `localhost` and a nonzero port if `router.bind` uses a hostname or an ephemeral port.

```sh
llmmgr cluster status
llmmgr cluster status --address 10.0.0.10:8080 --json
```

A one-time launch key is unavailable to a later `cluster status` command or
a reattached TUI. Supply the running router's API key in the environment or
private file. The cluster token is for membership only.

The monitor requests `GET /metrics?format=json&cluster=1` on the same host.
Remote metrics requests and ordinary API discovery omit node addresses.
Updates reflect the most recent worker report.

## Select a specific worker

By default, the master groups compatible replicas under one model ID. To
list each worker separately, start the master with
`llmmgr serve --cluster-master --prefix-worker-models` or save the setting
in **Config → C** or in the master's `config.toml` and restart.

```toml
[cluster]
role = "master"
prefix_worker_models = true
```

For example, a worker named `gpu01` serving `org/model` might appear as
`gpu01-3a85be10/org/model`. Copy the full ID from `/v1/models` into requests
to the master. Only that worker can serve the prefixed ID. When it leaves,
its entries disappear. Master-local models and direct worker requests keep
their original IDs. Avoid assigning a local model the same full ID as a
prefixed entry because the local offer takes precedence.

The master or mesh node restores the public ID in model fields of
uncompressed HTTP 200 responses. It buffers up to 4 MiB per JSON response
or 2 MiB per streaming SSE event for this rewrite. WebUI text-to-image
and image-to-image responses have a higher limit of 64 MiB per JSON
response so the router can restore `parameters.model` alongside large
images. Allow for this buffering on each concurrent image request.

Payloads above the rewrite limits can show the worker's local ID if
forwarded unchanged. The [WebUI metadata scrubber](native-apis.md#webui-client-examples)
rejects upstream replies over 64 MiB before forwarding. Generated text
and tool arguments keep their original contents.

The prefix exposes the worker's short hostname to clients. Older workers
without a hostname use `worker`. The eight hex digits come from the verified
worker IP and listening port. Keep both stable across restarts to retain the
tag. The master rejects a second live worker with an identical prefix.
Use `--prefix-worker-models=false` to restore grouping for one launch.

A prefixed ID pins requests to that worker even when replication is enabled.
Keep prefixes off to let the master load a shared model on another host.

## Keep a conversation on one host

Session affinity is always on for clustered JSON inference. Send a unique,
opaque `X-Session-ID` on every turn, including the first. Use the same public
model ID and entry router. For example, send `X-Session-ID: chat-42` with
each request in one conversation and `X-Session-ID: chat-43` in another.
Use a different ID for each conversation, even for the same user.

A follow-up waits in the original provider’s bounded queue even when
`replicate_on_busy` is enabled. A full queue returns 429 and an expired
wait returns 504. Independent conversations can still use another replica.
Explicit worker prefixes and endpoint requirements always apply. If a
provider leaves, drains, fails, changes identity or reports the model
unloaded after the last turn, normal placement can select another host.
Only a failed connection before delivery allows the usual single retry.
The router never replays a partial stream. A successful response must
finish before it confirms or refreshes the binding. An interrupted upstream
stream or a missing model (404) clears the preference.

The router checks `X-Session-ID`, `X-Conversation-ID`, `Session-ID` and
`Session_id` in order. It then checks JSON fields `session_id`,
`conversation_id`, `conversation` (a string or an object with `id`),
`prompt_cache_key`, `metadata.session_id` and `metadata.conversation_id`.
The router scans the full admitted body, even for long histories. Each JSON
identifier can use up to 16 KiB of encoded text. Body fields still go to
the engine, so use a header if the API rejects extra fields.

Without an explicit key the router matches the first user text and leading
system or developer instructions in `messages` or Responses `input`. It
recognizes strings and arrays of `text` or `input_text` blocks. New openings
use normal placement. Identical openings can overwrite each other’s
preference. Changing instructions, truncating history or including media in
the opening can prevent a match. Use an explicit header for reliable matching.

Each entry router keeps up to 4,096 bindings in memory, with a 30-minute
idle expiry and least-recently-used eviction. The table stores hashes of
the session and provider identities. Restarting clears it. Placement improves
the chance of KV cache reuse. It cannot reserve an engine slot, prevent cache
eviction or guarantee a cache hit.

## Load another replica when busy

By default the master prefers a ready or loading copy, even when all its
parallel request slots are busy. It can use replicas already loaded on other
hosts. To let it start another copy under load, set this on the master and
restart it.

```toml
[cluster]
role = "master"
replicate_on_busy = true
```

For one launch use `llmmgr serve --cluster-master --replicate-on-busy` or
`--replicate-on-busy=false`. The same switch appears in Config and the
Dashboard launch form. Turning it off leaves existing copies running until
normal eviction or idle timeout.

Aliases sharing one resident engine also share its parallel slots. The
router counts pending requests across those aliases when choosing where
to send the next request. Different runtime settings can require separate
engines even with identical weights.

Give each replica the same public ID and weights, and set an explicit
`--slots` value in its catalog entry. With `--slots 1` on two hosts, an overlapping
request from another conversation can start the other copy even during the first cold
start. The master uses ready or loading copies with free slots first, then
an empty host, then a host with room to load without eviction. If all copies
are full and no host has room, it favors the shortest queue for that model. Each host
still enforces its queue limit. A cold start can take longer than waiting.

With replication enabled, native `/completion` and `/infill` requests using
`autoload=false` prefer an available slot on a ready copy, then the shortest
queue among ready copies. If none is ready, the router returns HTTP 503
without starting an engine.

A node showing `1/1` has used its model residency capacity. That count says
nothing about available parallel requests. With `--slots 0` or a worker
that does not report slot limits, the master cannot detect saturation on
that copy and keeps the default preference. Upgrade workers to report slot
changes. Workers report direct client demand separately so the master can include its own outstanding assignments without double counting. Older workers omit this count. Reports are snapshots, so placement remains best effort.

## What to expect

For placement and forwarding, each mesh node acts like the master described
below and each directly registered peer acts like a worker. Each mesh node
also serves incoming handoffs. The last point about a single access point
applies only to master/worker deployments.

The master combines its own eligible models with offers from live workers,
including unloaded models. Joining a cluster never downloads or copies
weights. A node withholds missing downloads and unusable local copies.
With grouped IDs, the router still checks the known local content digest.
A peer with the same ID, digest and requested route can serve the request.
Discovery then shows the eligible replica's routes and status.

Without a matching provider, `GET /v1/models` keeps these local IDs visible
with no advertised routes.

| Local condition | Discovery | Request result |
| --- | --- | --- |
| Linked files under verification | `loading` with `"verifying":true` | HTTP 503 with `Retry-After: 5` |
| Failed verification or compatibility check | `failed` | HTTP 503 with a hint to run `llmmgr catalog check <id>` |
| Model exceeds device capacity | `failed` | HTTP 503 for insufficient capacity |
| No supported routes | `failed` | HTTP 400 for an unsupported operation |

- Replicas share an exact public ID and normalized content digest (computed from member roles, sizes, and SHA-256 hashes without host-local symlink targets, using GGUF basenames when unique within each role and preserving relative paths for safetensors or colliding GGUF names). Local store and residency digests remain unchanged. Use different IDs for different quantizations or runtime profiles. A provisioned local offer takes precedence over a conflicting remote digest. If only remote offers exist and their digests disagree, the master hides the ambiguous ID from clients and the CLI and TUI mark it as `conflict`. When a local catalog entry is unavailable (verifying, failed check, exceeds capacity, or no routes) and a peer offers an incompatible digest, `GET /v1/models` keeps the local `loading` or `failed` status without routes while `llmmgr cluster status` and the TUI also report `conflict` and list the incompatible peer in `models[].conflicts`. Select it in the TUI model list to see which workers disagree.
- The master filters by endpoint, favors ready replicas, then pending loads, then empty nodes, then nodes with spare capacity. It uses reported load and outstanding requests to break ties. Each node retains its own queue, memory limits, idle timeout and eviction policy. Reports are snapshots, so a node may still queue or reject a request. Discovery combines capabilities across providers. A chat endpoint on a text-only replica can receive image requests if another replica advertises vision. Keep input capabilities and context limits consistent or assign separate IDs.
- Both the master and worker enforce their own body limits and concurrent body budgets.
- For a forwarded POST, the master waits for worker response headers for the load timeout plus up to 10 seconds. Allow time for cold starts and prompt processing. If the wait expires, the master drops the worker and returns `504 upstream_timeout` without retrying. The worker may already have processed the request.
- A remote Realtime upgrade has a header deadline of the load timeout plus 10 seconds. A handshake timeout returns `502 upstream_error`. Neither header deadline limits an active stream.
- Workers renew every five seconds and signal catalog, residency and explicit parallel slot changes. The master checks the return path and reads a fresh snapshot on each renewal. A clean shutdown requests immediate removal. A lost worker expires after 15 seconds without a successful renewal. IDs served elsewhere remain listed. Registration resumes automatically after a restart. Membership lives in memory.
- A failed TCP dial for an inference POST removes the stale worker and permits one more attempt on a different provider with matching weights. Once delivery is uncertain, a failure ends the request. Streams and WebSocket sessions stay on one node and are never replayed.
- The master is a single point of access. If it goes down, direct worker APIs remain available. Start the master again at the same address to restore the combined endpoint.

## Verify placement

Run `llmmgr cluster status --json` on each mesh node or the master. Its `/v1/models` response
reports the best available status across the cluster. A model shown as
`ready` may be running entirely on a worker.

| Field | Interpretation |
| --- | --- |
| `models[].providers` | Eligible nodes, including unloaded copies. `local` means the reporting node. |
| `models[].ready` | Nodes with a ready copy at the last update. An empty list means no ready copy. |
| `models[].conflicts` | Workers with incompatible offers when no eligible local offer resolves the conflict (including when an unavailable local entry disagrees with a peer). |
| `registered` | On a worker, `true` confirms membership. The field is absent when false. |

For a placement test, give both nodes model B and load model A on the
master before joining an empty worker. Request B through the master.
Check that A still lists `local` under `ready` and B lists the worker's
address. After a clean worker shutdown, worker-only IDs should disappear
and B should still list `local` under `providers`.

For a conflict, compare member roles, paths, sizes and hashes from
`llmmgr inspect REF --json` on each provider. Different local set digests
alone do not prove the weights differ. A worker that changes weights
between selection and admission can return `409 model_changed`. Refresh
discovery and verify the intended weights before sending another request.
