# Cluster operations on cluster-capable builds

Check `llmmgr serve --help` for `--cluster-master`, `--join` and
`--standalone` on each host first. Older builds reject these flags and
the `[cluster]` config section. Keep them in standalone mode.

## Identify the serving node

- Run `llmmgr cluster status --json` on the router host. If needed, use
  `--address 127.0.0.1:8080` with the actual local listening IP and port.
  This command reads a local snapshot. On the master inspect providers,
  `models[].ready` for local or worker residency and `models[].conflicts`
  for conflicting offers. On a worker check registration.
- Inspect `GET /v1/models` on the master with its client key. That view
  combines eligible local and remote offers. `llmmgr catalog list` describes
  only the machine where it runs. The master can have no local models.
  Discovery combines modalities across providers. Keep vision support
  consistent across replicas of a chat endpoint or use separate IDs.
- Each request runs on one machine. Provision the model, engine and any
  external definition separately on each provider. Benchmark locally on
  each host. A warm replica may receive every request sent to the master.

## Start or troubleshoot membership

Use only mutually trusted hosts on an encrypted private network. Registration,
callbacks and inference use HTTP. The master must reach the worker's source
IP and listening port. Avoid NAT and port remapping. For network operation
set a distinct client API key on each router and a separate shared cluster
token. Keep values out of logs and `config.toml`. On supported builds,
`LLMMGR_API_KEY` and `LLMMGR_CLUSTER_TOKEN` override the optional private
`credentials.toml` file (plaintext, mode 0600). A tokenless loopback master
can accept registrations from other local processes.

For an authorized launch with credentials already provided, substitute each
machine's reachable private address. Use separate terminals on the two hosts.

```sh
# Master
llmmgr serve --host 10.0.0.10 --port 8080 --cluster-master
# Worker
llmmgr serve --host 10.0.0.11 --port 8080 --join http://10.0.0.10:8080
```

Use one role override per launch. `--standalone` bypasses a saved role.
Restart to apply changed roles or credentials. SIGHUP reloads the local
catalog and external definitions. Verify membership again after changes.

## Investigate missing IDs and placement

Replicas must share the public ID and model-set digest. Compare each host's
`llmmgr inspect REF --json`. Use distinct IDs for different quants or
incompatible profiles. A qualifying local offer wins a digest conflict.
When only remote offers disagree, the master hides the ID and reports
the conflict in cluster status. Check provisioning, memory limits and
endpoint support on the individual providers.

The master prefers a ready replica, then a pending load, then an empty node
before other spare capacity. Each router still applies its own limits.
Workers renew every five seconds and expire after 15 seconds without renewal.
Streams and WebSockets stay on one node. Do not replay a partially delivered
request automatically.
