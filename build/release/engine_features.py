"""Capabilities backed by real inference on specific release artifacts."""

import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[2] / "internal/engines/release/llama_embeddings.json"
EMBEDDING_BUILDS = json.loads(EVIDENCE.read_text(encoding="utf-8"))


def artifact_features(artifact: dict) -> list[str]:
    """Preserve existing features and add embeddings only for a tested pin."""
    features = ["chat", "completions"]
    if (artifact["name"] != "llama.cpp" or artifact["adapter"] != "llama-server"
            or artifact["adapter_version"] != 1 or artifact["executable"] != "llama-server"
            or artifact["backend"] != "cpu" or artifact["os"] != "linux"
            or artifact["arch"] != "x86_64" or "gguf" not in artifact["formats"]):
        return features

    variant = artifact["variant"]
    if variant.startswith("prebuilt-"):
        variant = variant.removesuffix("-" + artifact["upstream_version"].lower())
    for pin in EMBEDDING_BUILDS:
        if variant != pin["variant"] or any(artifact[k] != pin[k] for k in (
                "upstream_version", "commit", "recipe_revision", "linkage", "executable_sha256")):
            continue
        if pin["linkage"] == "fully-static" and artifact["mode"] == "build":
            return features + ["embeddings"]
        if (pin["linkage"] == "prebuilt-upstream" and artifact["mode"] == "prebuilt"
                and artifact["sha256"] == pin["archive_sha256"] and not artifact.get("companions")):
            return features + ["embeddings"]
    return features
