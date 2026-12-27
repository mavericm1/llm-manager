"""Exercise the prebuilt CI merge step offline with a stand-in for gh."""

import json
import os
import subprocess
import textwrap
import unittest
from pathlib import Path


WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
CI = (WORKFLOWS / "ci.yml").read_text()
MERGE = CI.split("  merge-prebuilt:\n", 1)[1].split("\n  publish-prebuilt:", 1)[0]
SCRIPT = textwrap.dedent(MERGE.split("        run: |\n", 1)[1])
SHA = "a" * 40
PR = {
    "number": 123,
    "draft": False,
    "user": {"login": "github-actions[bot]"},
    "head": {"repo": {"full_name": "owner/project"}, "sha": SHA},
}

# Never execute a real GitHub request, even when running inside Actions.
FAKE_GH = """
gh() {
    echo "$*" >&2
    case "$3" in
        GET) echo "$PRS" ;;
        PUT) echo "$RESPONSE" ;;
        *) return 1 ;;
    esac
}
"""


class PrebuiltCI(unittest.TestCase):
    def run_merge(self, prs, merged=True):
        return subprocess.run(
            ["bash", "-ec", FAKE_GH + SCRIPT],
            env={
                "PATH": os.environ["PATH"],
                "PRS": json.dumps(prs),
                "RESPONSE": json.dumps({"merged": merged}),
                "BASE": "main",
                "GITHUB_REPOSITORY": "owner/project",
                "GITHUB_REPOSITORY_OWNER": "owner",
                "GITHUB_SHA": SHA,
                "GITHUB_REF_NAME": "automation/prebuilt-42-1",
            },
            capture_output=True,
            text=True,
        )

    def test_merge_requires_all_checks_and_verified_dispatch(self):
        self.assertIn("needs: [check, docker, macos-arm64]", MERGE)
        self.assertIn("github.event_name == 'workflow_dispatch'", MERGE)
        self.assertIn("github.actor == 'github-actions[bot]'", MERGE)
        self.assertIn("inputs.prebuilt_sha == github.sha", MERGE)
        self.assertIn("needs: merge-prebuilt", CI)
        updater = (WORKFLOWS / "update-prebuilt-engines.yml").read_text()
        self.assertIn("needs.update.result == 'success' && needs.update.outputs.sha", updater)

    def test_merge_pins_head_and_filters_open_pr(self):
        result = self.run_merge([PR])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-f state=open -f base=main -f head=owner:automation/prebuilt-42-1", result.stderr)
        self.assertIn(f"PUT repos/owner/project/pulls/123/merge -f sha={SHA}", result.stderr)

    def test_wrong_or_ambiguous_pr_never_merges(self):
        for prs in (
            [],
            [PR, PR],
            [dict(PR, draft=True)],
            [dict(PR, user={"login": "human"})],
            [dict(PR, head=dict(PR["head"], sha="b" * 40))],
            [dict(PR, head=dict(PR["head"], repo={"full_name": "fork/project"}))],
        ):
            with self.subTest(prs=prs):
                result = self.run_merge(prs)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("PUT", result.stderr)

    def test_rejected_merge_blocks_release(self):
        result = self.run_merge([PR], merged=False)
        self.assertIn("PUT", result.stderr)
        self.assertNotEqual(result.returncode, 0)
