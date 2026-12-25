# Verification evidence

These records describe specific builds and test environments. For current
availability, run `llmmgr engine recipes`, `llmmgr catalog list --endpoints` and
`llmmgr catalog list --operations`.

| Question | Record |
| --- | --- |
| Which routes can clients call, and why are others deferred? | [Endpoint coverage](endpoint-coverage.md) |
| Which models, builds and protocols were tested? | [Endpoint verification](endpoint-verification.md) |
| Which engine packages and adapters passed which checks? | [Engine qualification](engine-qualification.md) |
| How were CPU instructions, linkage and runtime dependencies checked? | [Build verification](build-verification.md) |
| Which workloads ran on real hardware, and how did they perform? | [Hardware verification](hardware-verification.md) |
| Did the signed CPU packages work on a clean host? | [Generated clean-host record](0J-clean-host-proof.md) |

The [clean-host script](../../scripts/clean-host-proof.sh) writes the last
record. Its CUDA note reflects the time of that run. Consult the
[publication status](../licensing/publish-status.json) for release decisions.
For original logs and retired engine studies, use
`git log -- docs/evidence/` or `git show ded01f4:docs/evidence/README.md`.
