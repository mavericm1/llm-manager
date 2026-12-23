#!/usr/bin/env python3
"""Unit tests for the Recipe Schema v1 validator (workstream 0A).

Run via the Nix dev shell:

    nix develop --command python3 -m unittest discover \\
        -s recipes/schema/v1 -v

The suite verifies:

* every fixture under ``testdata/recipes/valid`` validates and its canonical
  merged JSON matches the hand-authored ``expected.json`` byte for byte;
* every fixture under ``testdata/recipes/invalid`` is rejected with exit 1
  and a specific error message on stderr (stdout stays empty);
* the canonical merged JSON always carries ``"mode"``, ``"build"`` (null
  for ``"prebuilt"``) and ``"prebuilt"`` (null for ``"build"``);
* the CLI merge modes (single variant argument with sibling auto-location,
  and explicit ``source.toml variant.toml``) behave identically;
* the shipped ``recipes/llama.cpp`` recipes validate against the frozen
  contract.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATOR = HERE / "validate-recipe.py"
REPO_ROOT = HERE.parents[2]
VALID_DIR = REPO_ROOT / "testdata" / "recipes" / "valid"
INVALID_DIR = REPO_ROOT / "testdata" / "recipes" / "invalid"
LLAMA_CPP = REPO_ROOT / "recipes" / "llama.cpp"

# The pinned upstream llama.cpp commit (tag b13449), frozen by workstream 0A.
PINNED_COMMIT = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"

# Invalid fixture directory -> substring the validator must report.
INVALID_CASES = {
    "unknown-schema-version": "unsupported schema version 2",
    "bool-schema": "'schema' must be an integer",
    "missing-arch": "missing required key 'arch'",
    "short-commit": "must be a full 40-character lowercase hex",
    "nonhex-commit": "must be a full 40-character lowercase hex",
    "ggml-native-on": "GGML_NATIVE must be OFF",
    "ggml-native-true": "GGML_NATIVE must be OFF",
    "ggml-native-one": "GGML_NATIVE must be OFF",
    "march-native": "-march=native",
    "native-in-cmake-flag": "-march=native",
    "static-with-image": "must NOT specify 'image'",
    "static-bad-toolchain": "must be 'nix:pkgsStatic' for linkage 'fully-static'",
    "driver-dependent-missing-glibc": "requires 'glibc_min'",
    "driver-dependent-with-toolchain": "must NOT specify 'toolchain'",
    "unpinned-image": "must be pinned by digest",
    "cuda-missing-cuda-object": "requires a '[compatibility.cuda]' table",
    "cuda-object-on-cpu": "must be omitted unless",
    "vulkan-missing-object": "requires a '[compatibility.vulkan]' table",
    # Intel SYCL / AMD ROCm backend extension
    "sycl-missing-object": "requires a '[compatibility.sycl]' table",
    "rocm-missing-object": "requires a '[compatibility.rocm]' table",
    "sycl-object-on-cpu": "must be omitted unless",
    "rocm-object-on-cpu": "must be omitted unless",
    "sycl-bad-loader": "'loader_discovery' must be one of",
    "patch-missing-removal-condition": "missing required key 'removal_condition'",
    "patch-bad-sha256": "'sha256' must be a 64-character lowercase hex digest",
    "patch-traversal-file": "path traversal",
    "license-traversal": "path traversal",
    "license-basename-collision": "basename collision",
    "unknown-field-build": "unknown key 'bogus'",
    "unknown-field-source-top": "unknown key 'extra'",
    "unknown-field-patch": "unknown key 'note'",
    "variant-filename-mismatch": "does not match the file name",
    "glibc-on-fully-static": "must be omitted for linkage",
    "external-linkage": "not a recipe-built linkage",
    "empty-formats": "must be a non-empty array",
    "zero-revision": "must be >= 1",
    "empty-targets": "must be a non-empty array",
    "bad-driver": "'driver' must be one of",
    "missing-build-table": "missing required table '[build]'",
    "missing-compatibility-table": "missing required table '[compatibility]'",
    "missing-package-table": "missing required table '[package]'",
    "duplicate-cpu-feature": "contains duplicate entry",
    "float-revision": "'revision' must be an integer",
    "missing-source-table": "missing required table '[source]'",
    "bad-os": "'os' must be one of",
    # mode = "prebuilt" | "build" (owner-approved prebuilt-first amendment)
    "missing-mode": "missing required key 'mode'",
    "invalid-mode-value": "'mode' must be one of 'build', 'prebuilt'",
    "build-with-prebuilt": "must NOT specify a '[prebuilt]' table",
    "prebuilt-with-build": "must NOT specify a '[build]' table",
    "prebuilt-missing-prebuilt-table": "requires a '[prebuilt]' table",
    "prebuilt-with-patches": "must not specify non-empty 'patches'",
    "prebuilt-http-url": "must be an https:// URL without whitespace",
    "prebuilt-executable-traversal": "path traversal",
    "prebuilt-bad-archive-format": "'archive_format' must be one of",
    "prebuilt-bad-sha256": "'sha256' must be a 64-character lowercase hex digest",
    # owner-approved Option 1 amendment: prebuilt-upstream linkage class
    "build-with-prebuilt-upstream": "only valid with mode",
    "prebuilt-upstream-missing-glibc": "requires 'glibc_min'",
    "prebuilt-bad-companion-url": "must be an https:// URL without whitespace",
    "prebuilt-no-license-or-upstream-license": "requires non-empty 'license_files'",
}

# Valid fixtures whose merged document must carry mode = "build" and a null
# "prebuilt" (and vice versa for the prebuilt fixtures below).
BUILD_MODE_FIXTURES = ("cpu-generic", "cpu-avx2", "cuda12", "patched", "vulkan")
PREBUILT_MODE_FIXTURES = (
    "prebuilt-cpu-static",
    "prebuilt-cuda-driver-dependent",
    "prebuilt-raw-executable",
    # owner-approved Option 1 amendment: prebuilt-upstream linkage class
    "prebuilt-upstream-llama-vulkan",
    "prebuilt-upstream-llama-cuda-companion",
    # Intel SYCL backend extension
    "prebuilt-sycl-fp16",
)


def run_validator(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(VALIDATOR), *args],
        capture_output=True,
        text=True,
    )


def variant_file(fixture_dir: Path) -> Path:
    tomls = sorted(p for p in fixture_dir.glob("*.toml") if p.name != "source.toml")
    assert len(tomls) == 1, f"{fixture_dir}: expected exactly one variant file"
    return tomls[0]


class TestValidFixtures(unittest.TestCase):
    """Every valid fixture must pass and match its expected merged JSON."""

    def test_valid_fixtures(self):
        fixtures = sorted(p for p in VALID_DIR.iterdir() if p.is_dir())
        self.assertGreaterEqual(len(fixtures), 8)
        for fixture in fixtures:
            with self.subTest(fixture=fixture.name):
                proc = run_validator(str(variant_file(fixture)))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                expected_text = (fixture / "expected.json").read_text()
                expected = json.loads(expected_text)
                # Structural match against the hand-authored expectation.
                self.assertEqual(json.loads(proc.stdout), expected)
                # Byte-exact canonical encoding (sorted keys, 2-space indent,
                # LF newlines, one trailing newline).
                self.assertEqual(proc.stdout, expected_text)

    def test_build_mode_merged_shape(self):
        """mode = "build": "build" non-null, "prebuilt" null in merged JSON."""
        for name in BUILD_MODE_FIXTURES:
            with self.subTest(fixture=name):
                fixture = VALID_DIR / name
                proc = run_validator(str(variant_file(fixture)))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                merged = json.loads(proc.stdout)
                self.assertEqual(merged["mode"], "build")
                self.assertIsNotNone(merged["build"])
                self.assertIsNone(merged["prebuilt"])

    def test_prebuilt_mode_merged_shape(self):
        """mode = "prebuilt": "prebuilt" non-null, "build" null; both keys
        always present so the merged shape is mode-independent."""
        for name in PREBUILT_MODE_FIXTURES:
            with self.subTest(fixture=name):
                fixture = VALID_DIR / name
                proc = run_validator(str(variant_file(fixture)))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                merged = json.loads(proc.stdout)
                self.assertEqual(merged["mode"], "prebuilt")
                self.assertIsNone(merged["build"])
                self.assertIsNotNone(merged["prebuilt"])
                prebuilt = merged["prebuilt"]
                self.assertTrue(prebuilt["urls"])
                self.assertRegex(
                    prebuilt["sha256"], r"^[0-9a-f]{64}$"
                )
                self.assertIn(
                    prebuilt["archive_format"],
                    ("tar.gz", "tar.zst", "tar.xz", "zip", "raw"),
                )
                self.assertFalse(prebuilt["executable_path"].startswith("/"))
                self.assertNotIn("..", prebuilt["executable_path"].split("/"))
                # Owner-approved Option 1 amendment: the canonical merged
                # JSON always carries "companions" (default []) for
                # mode = "prebuilt" recipes.
                self.assertIsInstance(prebuilt["companions"], list)
                for companion in prebuilt["companions"]:
                    self.assertTrue(companion["urls"])
                    self.assertRegex(companion["sha256"], r"^[0-9a-f]{64}$")
                    self.assertIn(
                        companion["archive_format"],
                        ("tar.gz", "tar.zst", "tar.xz", "zip"),
                    )
        # The companion fixture pins exactly one cudart-*.tar.gz companion.
        fixture = VALID_DIR / "prebuilt-upstream-llama-cuda-companion"
        proc = run_validator(str(variant_file(fixture)))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        merged = json.loads(proc.stdout)
        self.assertEqual(len(merged["prebuilt"]["companions"]), 1)


class TestValidatorCliModes(unittest.TestCase):
    def test_explicit_source_and_variant_arguments(self):
        fixture = VALID_DIR / "cpu-avx2"
        proc = run_validator(
            str(fixture / "source.toml"), str(variant_file(fixture))
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        merged = json.loads(proc.stdout)
        self.assertEqual(merged["variant"], "cpu-avx2")
        self.assertEqual(merged["source"]["commit"], PINNED_COMMIT)

    def test_single_argument_matches_two_argument_mode(self):
        fixture = VALID_DIR / "cpu-generic"
        one = run_validator(str(variant_file(fixture)))
        two = run_validator(
            str(fixture / "source.toml"), str(variant_file(fixture))
        )
        self.assertEqual(one.returncode, 0, one.stderr)
        self.assertEqual(two.returncode, 0, two.stderr)
        self.assertEqual(one.stdout, two.stdout)

    def test_no_arguments_is_a_usage_error(self):
        proc = run_validator()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("usage", proc.stderr.lower())
        self.assertEqual(proc.stdout, "")

    def test_missing_sibling_source_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            variant = Path(tmp) / "cpu-generic.toml"
            variant.write_text(
                'revision = 1\nvariant = "cpu-generic"\n', encoding="utf-8"
            )
            proc = run_validator(str(variant))
            self.assertEqual(proc.returncode, 1)
            self.assertIn("cannot locate sibling source.toml", proc.stderr)
            self.assertEqual(proc.stdout, "")

    def test_source_toml_alone_is_rejected(self):
        proc = run_validator(str(LLAMA_CPP / "source.toml"))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("variant recipe file", proc.stderr)


class TestInvalidFixtures(unittest.TestCase):
    """Every invalid fixture must fail with the documented error message."""

    def test_invalid_fixtures(self):
        fixture_dirs = {p.name for p in INVALID_DIR.iterdir() if p.is_dir()}
        self.assertEqual(
            fixture_dirs,
            set(INVALID_CASES),
            "invalid fixture directories and INVALID_CASES must stay in sync",
        )
        for name, expected_fragment in sorted(INVALID_CASES.items()):
            with self.subTest(fixture=name):
                proc = run_validator(str(variant_file(INVALID_DIR / name)))
                self.assertEqual(proc.returncode, 1, "validator must reject fixture")
                self.assertEqual(proc.stdout, "")
                self.assertIn(expected_fragment, proc.stderr)


class TestManagedPythonFormats(unittest.TestCase):
    def test_standard_model_files_only(self):
        src = VALID_DIR / "prebuilt-upstream-llama-cuda-companion"
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / src.name
            shutil.copytree(src, fixture)
            variant = variant_file(fixture)
            variant.chmod(0o644)
            text = variant.read_text().replace('linkage = "prebuilt-upstream"', 'linkage = "managed-python"')
            for formats in (["gguf"], ["safetensors"], ["gguf", "safetensors"], ["strata"], ["gguf", "basalt"]):
                with self.subTest(formats=formats):
                    variant.write_text(text.replace('formats = ["gguf"]', "formats = " + json.dumps(formats)))
                    proc = run_validator(str(variant))
                    if set(formats) <= {"gguf", "safetensors"}:
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        self.assertEqual(json.loads(proc.stdout)["compatibility"]["linkage"], "managed-python")
                    else:
                        self.assertEqual(proc.returncode, 1)
                        self.assertIn("direct GGUF or safetensors", proc.stderr)


class TestUncompressedTarFormat(unittest.TestCase):
    """archive_format "tar" (uncompressed tar) is accepted for prebuilt
    assets and companions (Step A: uncompressed tar support)."""

    def test_tar_archive_format_accepted(self):
        src = VALID_DIR / "prebuilt-upstream-llama-cuda-companion"
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / src.name
            shutil.copytree(src, fixture)
            variant = variant_file(fixture)
            # Store fixtures are read-only (0444) inside the Nix sandbox.
            variant.chmod(0o644)
            text = variant.read_text(encoding="utf-8")
            self.assertIn('archive_format = "tar.gz"', text)
            variant.write_text(
                text.replace('archive_format = "tar.gz"', 'archive_format = "tar"'),
                encoding="utf-8",
            )
            proc = run_validator(str(variant))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            merged = json.loads(proc.stdout)
            self.assertEqual(merged["prebuilt"]["archive_format"], "tar")
            self.assertEqual(len(merged["prebuilt"]["companions"]), 1)
            self.assertEqual(
                merged["prebuilt"]["companions"][0]["archive_format"], "tar"
            )


class TestShippedLlamaCppRecipes(unittest.TestCase):
    """The shipped recipes must validate against the frozen contract."""

    def _validate(self, variant_name):
        proc = run_validator(str(LLAMA_CPP / variant_name))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_cpu_generic(self):
        merged = self._validate("cpu-generic.toml")
        self.assertEqual(merged["schema"], 1)
        self.assertEqual(merged["name"], "llama.cpp")
        self.assertEqual(merged["variant"], "cpu-generic")
        self.assertEqual(merged["revision"], 1)
        # Upstream llama.cpp Linux releases ship 30+ .so files, so the
        # prebuilt-first policy resolves to a source build here.
        self.assertEqual(merged["mode"], "build")
        self.assertIsNone(merged["prebuilt"])
        self.assertEqual(merged["source"]["commit"], PINNED_COMMIT)
        self.assertEqual(merged["source"]["upstream_version"], "b13449")
        self.assertEqual(
            merged["source"]["repo"], "https://github.com/ggml-org/llama.cpp.git"
        )
        self.assertEqual(merged["compatibility"]["linkage"], "fully-static")
        self.assertEqual(merged["build"]["toolchain"], "nix:pkgsStatic")
        self.assertNotIn("image", merged["build"])
        self.assertEqual(merged["compatibility"]["cpu_features"], [])
        self.assertEqual(merged["compatibility"]["formats"], ["gguf"])
        args = merged["build"]["args"]
        self.assertIn("-DGGML_NATIVE=OFF", args)
        for flag in ("GGML_SSE42", "GGML_AVX", "GGML_AVX2", "GGML_BMI2",
                     "GGML_FMA", "GGML_F16C", "GGML_AVX512"):
            self.assertIn(f"-D{flag}=OFF", args)
        self.assertNotIn("-march=native", " ".join(args))

    def test_cpu_avx2(self):
        merged = self._validate("cpu-avx2.toml")
        self.assertEqual(merged["variant"], "cpu-avx2")
        self.assertEqual(merged["mode"], "build")
        self.assertIsNone(merged["prebuilt"])
        self.assertEqual(merged["source"]["commit"], PINNED_COMMIT)
        self.assertEqual(merged["compatibility"]["linkage"], "fully-static")
        self.assertEqual(merged["build"]["toolchain"], "nix:pkgsStatic")
        self.assertEqual(
            merged["compatibility"]["cpu_features"], ["avx2", "fma", "f16c", "bmi2"]
        )
        args = merged["build"]["args"]
        self.assertIn("-DGGML_NATIVE=OFF", args)
        self.assertIn("-DGGML_AVX2=ON", args)
        self.assertIn("-DGGML_FMA=ON", args)
        self.assertIn("-DGGML_F16C=ON", args)
        self.assertIn("-DGGML_AVX512=OFF", args)
        self.assertNotIn("-march=native", " ".join(args))

    def test_both_recipes_share_the_same_source_pin(self):
        generic = self._validate("cpu-generic.toml")["source"]
        avx2 = self._validate("cpu-avx2.toml")["source"]
        self.assertEqual(generic, avx2)


if __name__ == "__main__":
    unittest.main()
