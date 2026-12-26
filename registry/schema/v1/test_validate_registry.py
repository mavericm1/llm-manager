#!/usr/bin/env python3
"""Unit tests for the Registry Schema v1 validator (workstream 0B).

Run via the Nix dev shell:

    nix develop --command python3 -m unittest discover \\
        -s registry/schema/v1 -v

The suite verifies:

* every valid fixture under ``testdata/registry/valid`` validates, with the
  expected snapshot digest, channel, snapshot number, revocation filtering
  (by archive ``sha256`` AND by ``executable_sha256``) and merged revocation
  list;
* idempotent re-verification of the same snapshot + hash against persisted
  state (no equivocation);
* overlapping key rotation (``--pubkey trusted --pubkey untrusted``) and
  rejection of signatures from keys not in the trusted set;
* the 4 MiB index / 4 KiB signature size bounds (SIZE_EXCEEDED);
* every invalid fixture under ``testdata/registry/invalid`` is rejected with
  the exact ``error: [<CODE>]`` line (stdout stays empty);
* the ``prebuilt-upstream`` linkage class (owner-approved Option 1
  amendment): valid prebuilt artifacts (with/without ``companions``,
  with/without ``sbom_sha256``) and rejected invalid variants — all signed
  with ephemeral in-test Minisign keys generated inside temporary
  directories and deleted immediately, so **no private key ever touches
  the repository**;
* state-file validation (STATE_INVALID) and CLI usage errors (USAGE);
* the shipped ``schema.json`` is a Draft 2020-12 schema encoding the frozen
  contract (structural sanity checks; the authoritative validator is
  validate-registry.py).

All fixtures are signed with ephemeral TEST-ONLY Minisign keys; see
testdata/registry/README.md. No private key exists in this repository.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATOR = HERE / "validate-registry.py"
SCHEMA_JSON = HERE / "schema.json"
REPO_ROOT = HERE.parents[2]
REGISTRY_DATA = REPO_ROOT / "testdata" / "registry"
VALID_DIR = REGISTRY_DATA / "valid"
INVALID_DIR = REGISTRY_DATA / "invalid"
PUB_TRUSTED = REGISTRY_DATA / "test-signing.pub"
PUB_UNTRUSTED = REGISTRY_DATA / "test-untrusted.pub"
# Committed fixtures were published on 2026-12-17 and expire on 2027-01-17;
# pin a deterministic --now so the suite stays time-invariant forever.
FIXED_NOW = "2026-12-18T00:00:00Z"


def run_validator(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(VALIDATOR), *args],
        capture_output=True,
        text=True,
    )


def trusted_args(index: Path, sig: Path | None = None, *extra: str) -> list[str]:
    if sig is None:
        sig = Path(str(index) + ".minisig")
    args = [
        "--index", str(index),
        "--sig", str(sig),
        "--pubkey", str(PUB_TRUSTED),
    ]
    if not any(arg == "--now" or arg.startswith("--now=") for arg in extra):
        args.extend(["--now", FIXED_NOW])
    args.extend(extra)
    return args


def parse_summary(stdout: str) -> dict:
    summary = json.loads(stdout)
    # The success output must be the canonical encoding: sorted keys,
    # 2-space indent, exactly one trailing newline.
    canonical = json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert stdout == canonical, "success output is not canonical JSON"
    return summary


def fixture_digests() -> dict[str, str]:
    """Synthetic digests used by the fixture generator (sha256 of labels)."""

    def digest(label: str) -> str:
        return hashlib.sha256(label.encode()).hexdigest()

    return {
        "a1_archive": digest("0b-fixture:s1:a1:archive"),
        "a2_archive": digest("0b-fixture:s1:a2:archive"),
        "a2_exec": digest("0b-fixture:s1:a2:exec"),
        "a3_exec": digest("0b-fixture:s1:a3:exec"),
        "a4_archive": digest("0b-fixture:s1:a4:archive"),
        "a4_exec": digest("0b-fixture:s1:a4:exec"),
        "b1_archive": digest("0b-fixture:s2:b1:archive"),
        "b1_exec": digest("0b-fixture:s2:b1:exec"),
    }


class TestValidSnapshots(unittest.TestCase):
    """Valid fixtures must pass and produce the expected verified summary."""

    def test_snapshot_1_without_state(self):
        result = run_validator(
            *trusted_args(VALID_DIR / "stable-snapshot-1.json")
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["schema"], 1)
        self.assertEqual(summary["channel"], "stable")
        self.assertEqual(summary["snapshot"], 1)
        self.assertEqual(summary["published_at"], "2026-12-17T00:00:00Z")
        self.assertEqual(summary["expires"], "2027-01-17T00:00:00Z")
        self.assertEqual(summary["artifact_count"], 4)
        self.assertEqual(summary["active_artifact_count"], 4)
        self.assertEqual(summary["revoked_artifacts"], [])
        self.assertEqual(summary["merged_revoked_sha256"], [])
        expected_sha = hashlib.sha256(
            (VALID_DIR / "stable-snapshot-1.json").read_bytes()
        ).hexdigest()
        self.assertEqual(summary["snapshot_sha256"], expected_sha)
        self.assertEqual(summary["next_state"]["last_snapshot"], 1)
        self.assertEqual(summary["next_state"]["last_sha256"], expected_sha)
        self.assertEqual(summary["next_state"]["known_revoked_sha256"], [])

    def test_snapshot_1_with_expected_channel(self):
        result = run_validator(
            *trusted_args(
                VALID_DIR / "stable-snapshot-1.json",
                None,
                "--channel",
                "stable",
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_snapshot_2_monotonic_bump_with_prior_state(self):
        result = run_validator(
            *trusted_args(
                VALID_DIR / "stable-snapshot-2.json",
                None,
                "--state",
                str(VALID_DIR / "prior-state-1.json"),
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["snapshot"], 2)
        self.assertEqual(summary["artifact_count"], 4)
        # B1 (cpu-generic) is revoked by its own archive sha256, B3 (cuda12)
        # by its executable_sha256, and B4 (mistral.rs prebuilt) by the
        # persisted known revocation of that exact binary from earlier
        # history. Only B2 (cpu-avx2 rev 2) stays active.
        self.assertEqual(summary["active_artifact_count"], 1)
        revoked = {(r["name"], r["variant"]) for r in summary["revoked_artifacts"]}
        self.assertEqual(
            revoked,
            {
                ("llama.cpp", "cpu-generic"),
                ("llama.cpp", "cuda12"),
                ("mistral.rs", "cpu-generic"),
            },
        )
        digests = fixture_digests()
        merged = set(summary["merged_revoked_sha256"])
        # Union of the snapshot's revocations and the persisted known list.
        self.assertEqual(
            merged,
            {
                digests["a2_archive"],  # snapshot-1 cpu-avx2 archive (cross-snapshot)
                digests["b1_archive"],  # snapshot-2 cpu-generic archive
                digests["a3_exec"],  # cuda12 executable
                digests["a4_exec"],  # persisted known revocation (prebuilt binary)
            },
        )
        self.assertEqual(summary["next_state"]["last_snapshot"], 2)
        self.assertEqual(
            summary["next_state"]["last_sha256"], summary["snapshot_sha256"]
        )
        self.assertEqual(
            summary["next_state"]["known_revoked_sha256"],
            summary["merged_revoked_sha256"],
        )

    def test_snapshot_2_without_state_filters_own_revocations(self):
        result = run_validator(
            *trusted_args(VALID_DIR / "stable-snapshot-2.json")
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["artifact_count"], 4)
        # Without the persisted known revocation, B4 stays active; B1 (by
        # archive sha256) and B3 (by executable_sha256) are filtered.
        self.assertEqual(summary["active_artifact_count"], 2)
        revoked = {(r["name"], r["variant"]) for r in summary["revoked_artifacts"]}
        self.assertEqual(
            revoked, {("llama.cpp", "cpu-generic"), ("llama.cpp", "cuda12")}
        )

    def test_idempotent_reverification_same_snapshot_same_hash(self):
        """Re-validating the exact same accepted snapshot must succeed."""
        result = run_validator(
            *trusted_args(
                VALID_DIR / "stable-snapshot-1.json",
                None,
                "--state",
                str(VALID_DIR / "prior-state-1.json"),
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["snapshot"], 1)
        # The persisted known revocation (prebuilt binary) still applies.
        self.assertEqual(summary["active_artifact_count"], 3)
        digests = fixture_digests()
        self.assertEqual(
            summary["merged_revoked_sha256"], [digests["a4_exec"]]
        )
        self.assertEqual(
            [(r["name"], r["variant"]) for r in summary["revoked_artifacts"]],
            [("mistral.rs", "cpu-generic")],
        )

    def test_experimental_snapshot_with_channel_flag(self):
        result = run_validator(
            *trusted_args(
                VALID_DIR / "experimental-snapshot-1.json",
                None,
                "--channel",
                "experimental",
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["channel"], "experimental")
        self.assertEqual(summary["artifact_count"], 1)
        self.assertEqual(summary["active_artifact_count"], 1)

    def test_experimental_snapshot_without_channel_flag(self):
        result = run_validator(
            *trusted_args(VALID_DIR / "experimental-snapshot-1.json")
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_state_without_channel_entry_is_first_snapshot(self):
        """A channel absent from persisted state starts with no history."""
        result = run_validator(
            *trusted_args(
                VALID_DIR / "experimental-snapshot-1.json",
                None,
                "--state",
                str(VALID_DIR / "prior-state-1.json"),
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["channel"], "experimental")
        self.assertEqual(summary["merged_revoked_sha256"], [])


class TestKeyRotation(unittest.TestCase):
    """Overlapping trusted public keys (key rotation) behavior."""

    def test_untrusted_key_rejected_against_trusted_set(self):
        result = run_validator(
            *trusted_args(INVALID_DIR / "untrusted-key" / "snapshot.json")
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("error: [SIG_INVALID]", result.stderr)

    def test_overlapping_rotation_accepts_either_key(self):
        result = run_validator(
            *trusted_args(
                INVALID_DIR / "untrusted-key" / "snapshot.json",
                None,
                "--pubkey",
                str(PUB_UNTRUSTED),
            )
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        parse_summary(result.stdout)

    def test_signature_verifies_with_its_own_key(self):
        result = run_validator(
            "--index",
            str(INVALID_DIR / "untrusted-key" / "snapshot.json"),
            "--sig",
            str(INVALID_DIR / "untrusted-key" / "snapshot.json.minisig"),
            "--pubkey",
            str(PUB_UNTRUSTED),
            "--now",
            FIXED_NOW,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class TestPrebuiltUpstream(unittest.TestCase):
    """``prebuilt-upstream`` linkage class (owner-approved Option 1
    amendment, ARCHITECTURE.md §5).

    Snapshots are constructed in temporary directories and signed with
    ephemeral Minisign keypairs generated INSIDE those directories and
    deleted together with them — no private key ever touches the
    repository (unlike the committed fixtures, which were signed with the
    repo's TEST-ONLY public keys whose private halves no longer exist).
    """

    FIXED_NOW = FIXED_NOW

    # Synthetic digests (sha256 of labels), same style as fixture_digests().
    def _digest(self, label: str) -> str:
        return hashlib.sha256(label.encode()).hexdigest()

    def _base_artifact(self, backend: str) -> dict:
        artifact = {
            "name": "llama.cpp",
            "variant": "prebuilt-upstream-vulkan",
            "upstream_version": "b13449",
            "commit": "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e",
            "recipe_revision": 1,
            "mode": "prebuilt",
            "adapter": "llama-server",
            "adapter_version": 1,
            "executable": "llama-server",
            "os": "linux",
            "arch": "x86_64",
            "backend": backend,
            "linkage": "prebuilt-upstream",
            "cpu_features": [],
            "formats": ["gguf"],
            "features": ["chat", "completions"],
            "glibc_min": "2.35",
            "archive_format": "tar.gz",
            "executable_path": "llama-b13449-bin-ubuntu/bin/llama-server",
            "sha256": self._digest("0b-test:pu:archive"),
            "size": 29285949,
            "executable_sha256": self._digest("0b-test:pu:exec"),
            "urls": [
                "https://github.com/ggml-org/llama.cpp/releases/download/"
                "b13449/llama-b13449-bin-ubuntu-vulkan-x64.tar.gz"
            ],
            "provenance": {
                "recipe_sha256": self._digest("0b-test:pu:recipe"),
            },
        }
        if backend == "vulkan":
            artifact["vulkan"] = {
                "min_api_version": "1.2.0",
                "loader_discovery": "linked",
            }
        elif backend == "cuda":
            artifact["cuda"] = {
                "toolkit_version": "12.4",
                "min_driver_version": "525.60.13",
                "sm_targets": ["75", "80", "86", "89", "90"],
                "ptx_targets": [],
            }
        elif backend == "sycl":
            artifact["sycl"] = {
                "runtime_version": "2026.2",
                "loader_discovery": "linked",
            }
        elif backend == "rocm":
            artifact["rocm"] = {
                "runtime_version": "6.4.4",
            }
        return artifact

    @staticmethod
    def _snapshot(artifact: dict) -> dict:
        return {
            "schema": 1,
            "channel": "stable",
            "snapshot": 1,
            "published_at": "2026-12-17T00:00:00Z",
            "expires": "2027-01-17T00:00:00Z",
            "revoked_sha256": [],
            "artifacts": [artifact],
        }

    def _run_snapshot(self, doc: dict) -> subprocess.CompletedProcess:
        """Write, sign with a fresh ephemeral key, validate; cleanup is
        automatic (the whole tempdir — including the private key — is
        deleted when the context manager exits)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pub = tmp_path / "ephemeral-test.pub"
            sec = tmp_path / "ephemeral-test.sec"
            gen = subprocess.run(
                ["minisign", "-GEW", "-f", "-p", str(pub), "-s", str(sec)],
                capture_output=True,
                text=True,
                timeout=60,
                stdin=subprocess.DEVNULL,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            index = tmp_path / "snapshot.json"
            index.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
            sig = Path(str(index) + ".minisig")
            sign = subprocess.run(
                [
                    "minisign", "-S", "-m", str(index), "-s", str(sec),
                    "-x", str(sig),
                    "-c", "llm-manager prebuilt-upstream unit-test signature",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(sign.returncode, 0, sign.stderr)
            return run_validator(
                "--index", str(index),
                "--sig", str(sig),
                "--pubkey", str(pub),
                "--now", self.FIXED_NOW,
            )

    # -- valid cases ---------------------------------------------------------

    def test_valid_prebuilt_upstream_without_sbom(self):
        """mode=prebuilt + linkage=prebuilt-upstream + glibc_min, no SBOM:
        the not-re-hosted case — sbom_sha256 may be omitted entirely."""
        result = self._run_snapshot(
            self._snapshot(self._base_artifact("vulkan"))
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["artifact_count"], 1)
        self.assertEqual(summary["active_artifact_count"], 1)

    def test_valid_prebuilt_upstream_sbom_explicit_null(self):
        """Explicit sbom_sha256: null is valid for mode=prebuilt."""
        artifact = self._base_artifact("vulkan")
        artifact["provenance"]["sbom_sha256"] = None
        result = self._run_snapshot(self._snapshot(artifact))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_valid_prebuilt_upstream_with_companion(self):
        """Companion archives (split cudart-*.tar.gz) are valid for
        mode=prebuilt; an SBOM auditing the upstream binary may still be
        recorded."""
        artifact = self._base_artifact("cuda")
        artifact["variant"] = "prebuilt-upstream-cuda-companion"
        artifact["executable_path"] = "llama-b13449-bin-ubuntu-cuda/bin/llama-server"
        artifact["companions"] = [
            {
                "urls": [
                    "https://github.com/ggml-org/llama.cpp/releases/download/"
                    "b13449/cudart-ubuntu-cuda12-x64.tar.gz"
                ],
                "sha256": self._digest("0b-test:pu:cudart"),
                "size": 104857600,
                "archive_format": "tar.gz",
            }
        ]
        artifact["provenance"]["sbom_sha256"] = self._digest("0b-test:pu:sbom")
        result = self._run_snapshot(self._snapshot(artifact))
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["artifact_count"], 1)

    def test_valid_uncompressed_tar_format(self):
        """archive_format "tar" (uncompressed tar) is valid for the primary
        asset and for companions (Step A: uncompressed tar support)."""
        artifact = self._base_artifact("vulkan")
        artifact["archive_format"] = "tar"
        artifact["companions"] = [
            {
                "urls": ["https://example.org/cudart.tar"],
                "sha256": self._digest("0b-test:pu:cudart"),
                "size": 1024,
                "archive_format": "tar",
            }
        ]
        result = self._run_snapshot(self._snapshot(artifact))
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["artifact_count"], 1)

    def test_valid_prebuilt_upstream_sycl(self):
        """mode=prebuilt + linkage=prebuilt-upstream + backend=sycl with a
        sycl block (official upstream SYCL release shape)."""
        artifact = self._base_artifact("sycl")
        artifact["variant"] = "prebuilt-sycl-fp16"
        artifact["glibc_min"] = "2.39"
        artifact["executable_path"] = "llama-b13494/llama-server"
        result = self._run_snapshot(self._snapshot(artifact))
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = parse_summary(result.stdout)
        self.assertEqual(summary["artifact_count"], 1)

    def test_valid_build_mode_rocm(self):
        """mode=build + linkage=driver-dependent + backend=rocm with a rocm
        block (from-source HIP build shape)."""
        artifact = self._base_artifact("rocm")
        artifact["variant"] = "rocm"
        artifact["mode"] = "build"
        artifact["linkage"] = "driver-dependent"
        artifact["executable_path"] = "llama-server"
        artifact["urls"] = [
            "https://example.org/llama-rocm.tar.zst"
        ]
        artifact["provenance"]["flake_lock_sha256"] = self._digest(
            "0b-test:pu:flake"
        )
        artifact["provenance"]["sbom_sha256"] = self._digest("0b-test:pu:sbom")
        result = self._run_snapshot(self._snapshot(artifact))
        self.assertEqual(result.returncode, 0, result.stderr)

    # -- invalid cases -------------------------------------------------------

    def _expect_schema_invalid(self, doc: dict) -> None:
        result = self._run_snapshot(doc)
        self.assertEqual(result.returncode, 1, "expected rejection")
        self.assertEqual(result.stdout, "")
        self.assertIn("error: [SCHEMA_INVALID]", result.stderr)

    def test_build_mode_with_prebuilt_upstream_rejected(self):
        artifact = self._base_artifact("cuda")
        artifact["mode"] = "build"
        artifact["provenance"]["flake_lock_sha256"] = self._digest(
            "0b-test:pu:flake"
        )
        artifact["provenance"]["sbom_sha256"] = self._digest("0b-test:pu:sbom")
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_prebuilt_upstream_missing_glibc_rejected(self):
        artifact = self._base_artifact("vulkan")
        del artifact["glibc_min"]
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_sycl_backend_missing_block_rejected(self):
        artifact = self._base_artifact("sycl")
        del artifact["sycl"]
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_rocm_backend_missing_block_rejected(self):
        artifact = self._base_artifact("rocm")
        del artifact["rocm"]
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_sycl_block_on_vulkan_backend_rejected(self):
        artifact = self._base_artifact("vulkan")
        artifact["sycl"] = {"runtime_version": "2026.2", "loader_discovery": "linked"}
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_sycl_bad_loader_discovery_rejected(self):
        artifact = self._base_artifact("sycl")
        artifact["sycl"]["loader_discovery"] = "dlopen"
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_rocm_empty_runtime_version_rejected(self):
        artifact = self._base_artifact("rocm")
        artifact["rocm"]["runtime_version"] = ""
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_companions_on_build_mode_rejected(self):
        artifact = self._base_artifact("cuda")
        artifact["mode"] = "build"
        artifact["linkage"] = "fully-static"
        del artifact["glibc_min"]
        artifact["provenance"]["flake_lock_sha256"] = self._digest(
            "0b-test:pu:flake"
        )
        artifact["provenance"]["sbom_sha256"] = self._digest("0b-test:pu:sbom")
        artifact["companions"] = [
            {
                "urls": ["https://example.org/cudart.tar.gz"],
                "sha256": self._digest("0b-test:pu:cudart"),
                "size": 1024,
                "archive_format": "tar.gz",
            }
        ]
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_companion_raw_archive_format_rejected(self):
        artifact = self._base_artifact("cuda")
        artifact["companions"] = [
            {
                "urls": ["https://example.org/cudart.tar.gz"],
                "sha256": self._digest("0b-test:pu:cudart"),
                "size": 1024,
                "archive_format": "raw",
            }
        ]
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_companion_missing_size_rejected(self):
        artifact = self._base_artifact("cuda")
        artifact["companions"] = [
            {
                "urls": ["https://example.org/cudart.tar.gz"],
                "sha256": self._digest("0b-test:pu:cudart"),
                "archive_format": "tar.gz",
            }
        ]
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_companion_non_https_url_rejected(self):
        artifact = self._base_artifact("cuda")
        artifact["companions"] = [
            {
                "urls": ["http://example.org/cudart.tar.gz"],
                "sha256": self._digest("0b-test:pu:cudart"),
                "size": 1024,
                "archive_format": "tar.gz",
            }
        ]
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_sbom_null_on_build_mode_rejected(self):
        artifact = self._base_artifact("cuda")
        artifact["mode"] = "build"
        artifact["linkage"] = "fully-static"
        del artifact["glibc_min"]
        artifact["provenance"]["flake_lock_sha256"] = self._digest(
            "0b-test:pu:flake"
        )
        artifact["provenance"]["sbom_sha256"] = None
        self._expect_schema_invalid(self._snapshot(artifact))

    def test_prebuilt_with_flake_lock_still_rejected(self):
        artifact = self._base_artifact("vulkan")
        artifact["provenance"]["flake_lock_sha256"] = self._digest(
            "0b-test:pu:flake"
        )
        self._expect_schema_invalid(self._snapshot(artifact))


class TestSizeBounds(unittest.TestCase):
    """The 4 MiB index / 4 KiB signature bounds are enforced before parsing."""

    def test_index_over_4mib_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "big.json"
            index.write_bytes(b"x" * (4 * 1024 * 1024 + 1))
            result = run_validator(
                *trusted_args(
                    index, INVALID_DIR / "missing-signature" / "nothing.minisig"
                )
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("error: [SIZE_EXCEEDED]", result.stderr)

    def test_signature_over_4kib_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "index.json"
            index.write_bytes((VALID_DIR / "stable-snapshot-1.json").read_bytes())
            sig = Path(str(index) + ".minisig")
            sig.write_bytes(b"y" * (4 * 1024 + 1))
            result = run_validator(*trusted_args(index, sig))
            self.assertEqual(result.returncode, 1)
            self.assertIn("error: [SIZE_EXCEEDED]", result.stderr)

    def test_index_exactly_at_bound_is_not_size_rejected(self):
        """A 4 MiB file passes the size bound (then fails signature/schema)."""
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "at-bound.json"
            index.write_bytes(b" " * (4 * 1024 * 1024))
            result = run_validator(
                *trusted_args(index, VALID_DIR / "stable-snapshot-1.json.minisig")
            )
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("SIZE_EXCEEDED", result.stderr)


class TestInvalidFixtures(unittest.TestCase):
    """Every invalid fixture must fail with its exact error code."""

    # fixture directory -> (error code, extra CLI args)
    CASES: dict[str, tuple[str, list[str]]] = {
        "tampered-body": ("SIG_INVALID", []),
        "missing-signature": ("SIG_MISSING", []),
        "untrusted-key": ("SIG_INVALID", []),
        "expired-snapshot": (
            "EXPIRED",
            ["--now", "2026-12-17T00:00:00Z"],
        ),
        "rollback": (
            "ROLLBACK",
            ["--state", str(INVALID_DIR / "rollback" / "prior-state-2.json")],
        ),
        "equivocation": (
            "EQUIVOCATION",
            ["--state", str(INVALID_DIR / "equivocation" / "prior-state-2.json")],
        ),
        "wrong-schema": ("SCHEMA_INVALID", []),
        "channel-mismatch": ("CHANNEL_MISMATCH", ["--channel", "stable"]),
        "non-https-url": ("SCHEMA_INVALID", []),
        "driver-dependent-missing-glibc": ("SCHEMA_INVALID", []),
        "fully-static-with-cuda": ("SCHEMA_INVALID", []),
        "bad-sha256": ("SCHEMA_INVALID", []),
        "unknown-field": ("SCHEMA_INVALID", []),
        "raw-executable-path-mismatch": ("SCHEMA_INVALID", []),
    }

    def test_every_case(self):
        for name, (code, extra) in self.CASES.items():
            with self.subTest(fixture=name):
                fixture_dir = INVALID_DIR / name
                index = fixture_dir / "snapshot.json"
                sig = Path(str(index) + ".minisig")
                if name == "missing-signature":
                    # The fixture deliberately ships no signature file.
                    self.assertFalse(sig.exists())
                else:
                    self.assertTrue(sig.exists(), f"{name}: fixture not signed")
                result = run_validator(*trusted_args(index, sig, *extra))
                self.assertEqual(result.returncode, 1, f"{name}: expected exit 1")
                self.assertEqual(result.stdout, "", f"{name}: stdout must stay empty")
                self.assertIn(
                    f"error: [{code}]",
                    result.stderr,
                    f"{name}: expected error code {code}",
                )

    def test_case_count_is_at_least_12(self):
        self.assertGreaterEqual(len(self.CASES), 12)


class TestStateHandling(unittest.TestCase):
    """Prior-state document validation."""

    def test_invalid_state_schema_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"schema": 2, "channels": {}}))
            result = run_validator(
                *trusted_args(
                    VALID_DIR / "stable-snapshot-1.json",
                    None,
                    "--state",
                    str(state),
                )
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("error: [STATE_INVALID]", result.stderr)

    def test_duplicate_keys_in_state_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text('{"schema": 1, "schema": 1, "channels": {}}')
            result = run_validator(
                *trusted_args(
                    VALID_DIR / "stable-snapshot-1.json",
                    None,
                    "--state",
                    str(state),
                )
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("error: [STATE_INVALID]", result.stderr)

    def test_missing_state_file(self):
        result = run_validator(
            *trusted_args(
                VALID_DIR / "stable-snapshot-1.json",
                None,
                "--state",
                "/nonexistent/prior-state.json",
            )
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("error: [IO_ERROR]", result.stderr)


class TestUsage(unittest.TestCase):
    """CLI usage errors."""

    def test_missing_required_args(self):
        result = run_validator("--index", "x.json")
        self.assertEqual(result.returncode, 1)
        self.assertIn("error: [USAGE]", result.stderr)

    def test_invalid_now(self):
        result = run_validator(
            *trusted_args(
                VALID_DIR / "stable-snapshot-1.json", None, "--now", "not-a-time"
            )
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("error: [USAGE]", result.stderr)

    def test_help_exits_zero(self):
        result = run_validator("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("validate-registry.py", result.stdout)


class TestSchemaJson(unittest.TestCase):
    """Structural sanity checks on the declarative JSON Schema."""

    def setUp(self):
        self.schema = json.loads(SCHEMA_JSON.read_text())

    def test_draft_2020_12(self):
        self.assertEqual(
            self.schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema",
        )

    def test_top_level_shape(self):
        self.assertEqual(self.schema["type"], "object")
        self.assertFalse(self.schema["additionalProperties"])
        self.assertEqual(
            set(self.schema["required"]),
            {"schema", "channel", "snapshot", "published_at", "expires",
             "revoked_sha256", "artifacts"},
        )
        self.assertEqual(
            self.schema["properties"]["channel"]["enum"],
            ["stable", "experimental"],
        )
        self.assertEqual(self.schema["properties"]["schema"]["const"], 1)

    def test_artifact_conditional_rules_present(self):
        artifact = self.schema["$defs"]["artifact"]
        self.assertFalse(artifact["additionalProperties"])
        self.assertNotIn("glibc_min", artifact["required"])
        self.assertNotIn("cuda", artifact["required"])
        self.assertNotIn("vulkan", artifact["required"])
        self.assertIn("allOf", artifact)
        # At least the linkage/backend/mode conditional branches exist.
        self.assertGreaterEqual(len(artifact["allOf"]), 7)

    def test_valid_fixtures_match_schema_required_sets(self):
        """Every valid snapshot must carry exactly the required key sets."""
        for name in (
            "stable-snapshot-1.json",
            "stable-snapshot-2.json",
            "experimental-snapshot-1.json",
        ):
            with self.subTest(fixture=name):
                doc = json.loads((VALID_DIR / name).read_text())
                self.assertEqual(set(doc), set(self.schema["required"]))
                artifact_keys = set(self.schema["$defs"]["artifact"]["required"])
                for artifact in doc["artifacts"]:
                    self.assertTrue(
                        artifact_keys.issubset(set(artifact)),
                        f"{name}: artifact missing required keys: "
                        f"{artifact_keys - set(artifact)}",
                    )
                    self.assertTrue(
                        set(artifact)
                        <= set(self.schema["$defs"]["artifact"]["properties"]),
                        f"{name}: artifact has unknown keys",
                    )


if __name__ == "__main__":
    unittest.main()
