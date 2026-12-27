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
exec 3>&2
sleep() { echo "sleep $*" >&2; }
gh() {
    echo "$*" >&3
    case "$3" in
        GET) echo "$PRS" ;;
        PUT)
            if (( pending > 0 )); then
                pending=$((pending - 1))
                echo 'gh: Repository rule violations found' >&2
                echo 'Required status check "flake check + lint + tests + release smoke" is in progress.' >&2
                echo ' (HTTP 405)' >&2
                return 1
            fi
            echo "$RESPONSE" ;;
        *) return 1 ;;
    esac
}
"""


class PrebuiltCI(unittest.TestCase):
    def run_merge(self, prs, merged=True, pending=0):
        return subprocess.run(
            ["bash", "-ec", FAKE_GH + SCRIPT],
            env={
                "PATH": os.environ["PATH"],
                "PRS": json.dumps(prs),
                "pending": str(pending),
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

    def test_pending_required_check_retries_same_head(self):
        result = self.run_merge([PR], pending=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr.count(f"PUT repos/owner/project/pulls/123/merge -f sha={SHA}"), 2)

    def test_pending_check_timeout_blocks_release(self):
        result = self.run_merge([PR], pending=100)
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(result.stderr.count("PUT"), 100)

    def test_rejected_merge_blocks_release(self):
        result = self.run_merge([PR], merged=False)
        self.assertEqual(result.stderr.count("PUT"), 1)
        self.assertNotEqual(result.returncode, 0)
