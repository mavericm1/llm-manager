# Trusted Registry Signing Public Keys

This directory holds the trusted Minisign (Ed25519) **public** keys embedded
into `llmmgr` (via `registry_keys_embed.go`) and used by
`.github/workflows/release-engines.yml` to verify signed channel snapshots
before publishing.

- `release-trusted.pub` — primary production release signing public key.
- **Never commit a secret key (`.sec`) anywhere in this repository.** Secret
  keys live exclusively in the protected GitHub Environment `release-signing`
  (`MINISIGN_SECRET_KEY`) and offline owner backup.
- **Key rotation (`docs/contracts/registry-schema.md` §10):**
  1. Add the next public key (e.g. `release-trusted-next.pub`) alongside
     `release-trusted.pub` and ship a `llmmgr` release — `llmmgr` embeds every
     `*.pub` file in this directory, so both keys verify during the overlap
     window.
  2. Switch `MINISIGN_SECRET_KEY` in the `release-signing` environment to the
     new secret key.
  3. Retire the old `.pub` file in a later `llmmgr` release.
