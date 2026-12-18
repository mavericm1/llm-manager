# Registry fixtures (workstream 0B) — TEST-ONLY signing keys

**These are TEST-ONLY public keys.** They were generated ephemeral Minisign
(Ed25519) keypairs purely for signing the registry schema v1 fixtures in
this directory. **No private key exists in this repository** — the private
key files were generated in a temporary directory and deleted immediately
after fixture generation. Never use these keys for anything production;
production snapshots are signed by the isolated release signing workflow
(0H/0I) with keys whose private material never lives in this repo.

| File | Role |
| --- | --- |
| `test-signing.pub` | The "trusted" test public key: signs `valid/` snapshots and most `invalid/` fixtures. |
| `test-untrusted.pub` | The "untrusted"/rotation-test key: signs `invalid/untrusted-key/`; used to verify overlapping key rotation (`--pubkey trusted --pubkey untrusted`) and rejection against the trusted set alone. |

## Layout

```text
valid/
  stable-snapshot-1.json(+.minisig)   snapshot 1: llama.cpp cpu-generic,
                                      cpu-avx2, cuda12 (all mode "build",
                                      tar.zst) + mistral.rs cpu-generic
                                      (mode "prebuilt", upstream HTTPS
                                      URLs, tar.gz)
  stable-snapshot-2.json(+.minisig)   snapshot 2: monotonic bump; revoked_sha256
                                      revokes the snapshot-1 cpu-avx2 archive
                                      (cross-snapshot), the snapshot-2
                                      cpu-generic archive and the cuda12
                                      executable; re-lists unchanged cuda12
                                      and prebuilt artifacts
  experimental-snapshot-1.json(+.minisig)  experimental channel snapshot
  prior-state-1.json                  persisted channel history at snapshot 1
                                      (last_sha256 = SHA-256 of the exact raw
                                      bytes of stable-snapshot-1.json; one
                                      known revocation: the prebuilt binary
                                      digest, demonstrating preservation of
                                      known revocations across refresh
                                      failures)
  prior-state-2.json                  persisted channel history at snapshot 2
                                      with a synthetic last_sha256 that
                                      differs from every real snapshot
                                      (rollback/equivocation fixtures)
invalid/<case>/snapshot.json(+.minisig)
                                      one violation each; see
                                      registry/schema/v1/test_validate_registry.py
                                      for the expected error code per case
```

All digests, sizes, commits (except the frozen 0A llama.cpp pin) and URLs
in the fixtures are synthetic test data; the `mistral.rs` prebuilt artifact
is a plausible-but-fabricated example of a `mode = "prebuilt"` entry.

## Regenerating the fixtures

The fixtures must be re-signed whenever any JSON changes (the Minisign
signature covers the exact raw bytes). Procedure (from the repo root, Nix
dev shell):

```sh
mkdir -p /tmp/0b-keys && cd /tmp/0b-keys
minisign -GEW -f -p test-signing.pub -s test-signing.sec
minisign -GEW -f -p test-untrusted.pub -s test-untrusted.sec
# sign a fixture (example; the -c comment replaces minisign's default
# untrusted comment line):
minisign -S -m <file>.json -s test-signing.sec -x <file>.json.minisig \
    -c "llm-manager 0B test-only fixture signature"
# ... then DELETE the private keys:
rm -rf /tmp/0b-keys
```

Never hand-edit a `.minisig` file. Never commit a `.sec`/private key file
or key material of any kind.
