"""An engine tag or adapter name alone cannot advertise embeddings."""

import unittest

from engine_features import EMBEDDING_BUILDS, artifact_features


class EngineFeaturesTest(unittest.TestCase):
    def test_reviewed_builds(self):
        self.assertTrue(EMBEDDING_BUILDS)
        baseline = ["chat", "completions"]
        for pin in EMBEDDING_BUILDS:
            with self.subTest(variant=pin["variant"]):
                prebuilt = "archive_sha256" in pin
                a = dict(
                    pin, name="llama.cpp", adapter="llama-server", adapter_version=1,
                    backend="cpu", executable="llama-server", os="linux", arch="x86_64",
                    formats=["gguf"], mode="prebuilt" if prebuilt else "build",
                    sha256=pin.get("archive_sha256", "a" * 64),
                )
                self.assertEqual(artifact_features(a), baseline + ["embeddings"])
                changes = dict(
                    name="fork", adapter_version=2, executable="other", backend="cuda",
                    os="darwin", arch="aarch64", commit="0" * 40, recipe_revision=999,
                    upstream_version="b99999", variant="another-variant", formats=[],
                    executable_sha256="0" * 64, mode="build" if prebuilt else "prebuilt",
                )
                if prebuilt:
                    changes.update(sha256="0" * 64, companions=[{"sha256": "a" * 64}])
                    retained = dict(a, variant=a["variant"] + "-" + a["upstream_version"])
                    self.assertEqual(artifact_features(retained), baseline + ["embeddings"])
                for key, value in changes.items():
                    self.assertEqual(artifact_features({**a, key: value}), baseline, key)
