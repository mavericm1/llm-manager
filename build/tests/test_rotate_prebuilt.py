"""Offline catalog rotation with real recipe validation and mocked release assets."""
import json
import shutil
import sys
import tomllib
import unittest
from unittest import mock

import test_update_prebuilt as fixtures

sys.path.insert(0, str(fixtures.REPO_ROOT / "build" / "release"))
import rotate_prebuilt as rotation


class RotationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.UpdatePrebuiltTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.path = self.fixture.write_family()
        self.root = self.fixture.root
        self.policy = tomllib.loads(rotation.POLICY.read_text())
        self.group = rotation.discover(self.root)["llama.cpp"]
        self.targets = {f"llama.cpp/{v}": {"status": "PUBLISH", "mode": "prebuilt"}
                        for v in rotation.variants(rotation.template(self.group))}

    def release(self, tag, day, **kwargs):
        assets = [{"name": name.replace("b200", tag)} for name in fixtures.ASSET_NAMES.values()]
        return fixtures.make_release(tag, assets, f"2026-12-{day:02}T00:00:00Z", **kwargs)

    def test_windows_pagination_pins_and_missing_companion(self):
        batch = [self.release(f"b{n}", n) for n in range(1, 13)]
        batch += [self.release("next", 14, prerelease=True), self.release("v9", 15, draft=True),
                  self.release("b500", 16)]
        batch[-1]["assets"].pop()
        api = fixtures.FakeTransport({
            fixtures.releases_url(): batch,
            fixtures.releases_url() + "&page=2": [self.release(f"v{n}", n) for n in range(1, 4)],
        })
        self.policy["engines"]["llama.cpp"]["pins"] = ["b100"]
        keep, _ = rotation.select(self.group, self.policy, api)
        self.assertEqual(keep, ["v3", "v2", "next", *[f"b{i}" for i in range(12, 3, -1)], "b100"])

    def test_incomplete_current_release_never_rolls_back(self):
        current = self.release("b100", 12)
        current["assets"].pop()
        api = fixtures.FakeTransport({fixtures.releases_url(): [current, self.release("b99", 11)]})
        with self.assertRaisesRegex(ValueError, "roll back"):
            rotation.select(self.group, self.policy, api)

    def test_rotate_then_prune_without_redownloading(self):
        api = self.fixture.transport
        download = self.fixture.asset_transport
        keep, releases = rotation.select(self.group, self.policy, api)
        self.assertEqual(keep, ["b200", "b100"])
        with mock.patch.object(rotation.updater, "_run_verify_elf") as gate:
            rotation.rotate(self.root, self.group, keep, releases, self.targets, api, download)
            self.assertEqual(gate.call_count, 3)
        self.assertEqual(len(download.calls), 4)
        group = rotation.discover(self.root)["llama.cpp"]
        self.assertEqual(rotation.template(group)["upstream_version"], "b200")
        self.assertIn("llama.cpp/prebuilt-cpu-b100", self.targets)
        rotation.rotate(self.root, group, ["b200"], releases, self.targets, api, download)
        self.assertEqual(len(download.calls), 4)
        self.assertEqual(len(self.targets), 3)
        self.assertEqual(list(rotation.discover(self.root)["llama.cpp"]), ["b200"])

    def test_failed_verification_and_hold_leave_family_untouched(self):
        before = self.fixture.snapshot(self.path)
        api = self.fixture.transport
        _, releases = rotation.select(self.group, self.policy, api)
        with mock.patch.object(rotation.updater, "_run_verify_elf",
                               side_effect=rotation.updater.UpdateError("failed gate")):
            with self.assertRaisesRegex(rotation.updater.UpdateError, "failed gate"):
                rotation.rotate(self.root, self.group, ["b200"], releases, self.targets,
                                api, self.fixture.asset_transport)
        self.assertEqual(before, self.fixture.snapshot(self.path))
        self.targets["llama.cpp/prebuilt-cpu"]["status"] = "HOLD"
        with self.assertRaisesRegex(ValueError, "PUBLISH"):
            rotation.rotate(self.root, self.group, ["b200"], releases, self.targets, api)
        self.assertEqual(before, self.fixture.snapshot(self.path))

    def test_real_catalog_layout_and_asset_templates(self):
        root = rotation.artifacts.DEFAULT_RECIPES_DIR
        groups = rotation.discover(root)
        for group in groups.values():
            base = rotation.template(group)
            for tag, family in group.items():
                actual = {a["url"].split("/")[-1] for a in rotation.upstream.build_asset_plan(family)}
                expected = {rotation.upstream.expected_name(a, tag)
                            for a in rotation.upstream.build_asset_plan(base)}
                self.assertEqual(actual, expected)
        self.assertEqual(rotation.upstream.expected_name(
            {"template": rotation.upstream.asset_template("sd-master-123abcd-bin-linux.zip",
                                                           "master-15-123abcd")},
            "master-16-00aabbc"), "sd-master-00aabbc-bin-linux.zip")

    def test_shared_bootstraps_use_distinct_verified_locks(self):
        root = rotation.artifacts.DEFAULT_RECIPES_DIR
        rotation.check_unique_artifacts(root)
        family = shutil.copytree(root / "vllm", self.root / "vllm")
        duplicate = shutil.copytree(family, self.root / "vllm-copy")
        with self.assertRaisesRegex(ValueError, "duplicate archive"):
            rotation.check_unique_artifacts(self.root)
        shutil.rmtree(duplicate)
        cpu = family / "prebuilt-cpu.toml"
        cpu.write_text(cpu.read_text().replace("SHA-256: ", "SHA-256: invalid-"))
        with self.assertRaisesRegex(rotation.artifacts.PrebuiltArtifactError, "wheel lock"):
            rotation.check_unique_artifacts(self.root)

    def test_duplicate_native_archive_still_rejected(self):
        recipe = next(self.path.glob("prebuilt-*.toml"))
        shutil.copyfile(recipe, self.path / "duplicate.toml")
        with self.assertRaisesRegex(ValueError, "duplicate archive"):
            rotation.check_unique_artifacts(self.root)

    def test_manual_gpu_families_stay_outside_general_rotation(self):
        root = rotation.artifacts.DEFAULT_RECIPES_DIR
        rotated = {f["dir"] for group in rotation.discover(root).values() for f in group.values()}
        for name in self.policy["manual_families"]:
            family = rotation.upstream.load_family(root / name)
            self.assertNotIn(name, rotated)
            self.assertTrue(rotation.variants(family))
            self.assertEqual(family["mode"], "prebuilt")

    def test_mixed_build_source_is_never_bumped(self):
        build = self.path / "cpu-generic.toml"
        build.write_text('variant = "cpu-generic"\nmode = "build"\n')
        src = (self.path / "source.toml").read_bytes()
        group = rotation.discover(self.root)["llama.cpp"]
        api = self.fixture.transport
        keep, releases = rotation.select(group, self.policy, api)
        with mock.patch.object(rotation.updater, "_run_verify_elf"):
            rotation.rotate(self.root, group, keep, releases, self.targets,
                            api, self.fixture.asset_transport)
        self.assertEqual((self.path / "source.toml").read_bytes(), src)
        self.assertTrue(build.is_file())
        self.assertEqual(rotation.upstream.load_family(self.path)["mode"], "build")

    def test_dry_run_and_apply_existing_releases(self):
        # Start with a newer release already staged under its versioned name.
        # The live catalog may retire any particular release on the next update.
        old, new = fixtures.OLD_TAG, fixtures.NEW_TAG
        staged = self.root / f"{fixtures.FAMILY}-{new}"
        self.fixture.write_family(pinned_tag=new, pinned_commit=fixtures.NEW_COMMIT)
        rotation.render(self.path, staged, "", "-" + new)
        self.fixture.write_family()
        targets = {**self.targets, **{f"{key}-{new}": value for key, value in self.targets.items()}}
        status = self.root / "status.json"
        status.write_text(json.dumps({"targets": targets}))
        releases = [self.release(new, 2), self.release(old, 1)]

        def snapshot():
            return {path.relative_to(self.root): path.read_bytes()
                    for path in self.root.rglob("*") if path.is_file()}

        with mock.patch.object(rotation.artifacts, "DEFAULT_RECIPES_DIR", self.root), \
                mock.patch.object(rotation.artifacts, "DEFAULT_PUBLISH_STATUS", status), \
                mock.patch.object(rotation.upstream.HttpTransport, "get_json", return_value=releases), \
                mock.patch.object(sys, "argv", ["rotate"]) as argv:
            before = snapshot()
            self.assertEqual(rotation.main(), 0)
            self.assertEqual(snapshot(), before)

            argv.append("--apply")
            self.assertEqual(rotation.main(), 0)
            group = rotation.discover(self.root)["llama.cpp"]
            self.assertEqual(rotation.template(group)["upstream_version"], new)
            self.assertEqual(group[old]["dir"], f"{fixtures.FAMILY}-{old}")
            expected = set(self.targets) | {f"{key}-{old}" for key in self.targets}
            self.assertEqual(set(json.loads(status.read_text())["targets"]), expected)

            saved = snapshot()
            self.assertEqual(rotation.main(), 0)
            self.assertEqual(snapshot(), saved)

    def test_pagination_stops_at_max_pages_for_nightly_only_repo(self):
        # A nightly-only repo never fills keep_stable; pagination must stop at
        # max_pages instead of exhausting the repository's entire history.
        page1 = [self.release(f"b{200 - i}", max(1, 20 - i)) for i in range(15)]
        page2 = [self.release(f"b{185 - i}", 1) for i in range(15)]
        calls = []

        class CountingTransport:
            def get_json(self, url):
                calls.append(url)
                if "page=2" in url:
                    return page2
                return page1

        self.policy["defaults"]["max_pages"] = 2
        keep, _ = rotation.select(self.group, self.policy, CountingTransport())
        self.assertEqual(len(calls), 2)
        self.assertEqual(keep[:3], ["b200", "b199", "b198"])
