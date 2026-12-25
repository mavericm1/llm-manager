"""Exercise the tuning skill's streaming checks without a model or network."""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills/llm-manager-tune/scripts"))
import probe_chat


def event(content="", finish=None):
    choice = {"delta": {"content": content}, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"


class ProbeTest(unittest.TestCase):
    def run_case(self, stream):
        response = io.BytesIO(stream)
        response.status = 200
        argv = ["probe_chat", "--model", "tune", "--port", "12345"]
        case = io.StringIO('{"prompt":"19+23?","expected":"42"}\n')
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(sys, "stdin", case), \
             patch.object(sys, "stdout", out), patch.object(sys, "stderr", err), \
             patch("http.client.HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            code = probe_chat.main()
            connection.assert_called_once_with("127.0.0.1", 12345, timeout=120)
            connection.return_value.close.assert_called_once()
        return code, out.getvalue(), err.getvalue()

    def test_first_visible_text_and_exact_answer(self):
        stream = b": keepalive\n\n" + event(" ") + event("4") + event("2", "stop") + DONE
        with patch("time.monotonic", side_effect=[0, 0.01, 0.025]):
            code, output, errors = self.run_case(stream)
        self.assertEqual(code, 0, errors)
        result = json.loads(output)
        self.assertTrue(result["matched"])
        self.assertEqual(result["ttft_ms"], 10)
        self.assertEqual(result["elapsed_ms"], 25)

    def test_mismatch_or_unconfirmed_completion_fails(self):
        for text, reason in [("43", "stop"), ("42", "length"), ("42", None), ("42", "content_filter")]:
            with self.subTest(text=text, reason=reason):
                code, output, _ = self.run_case(event(text, reason) + DONE)
                self.assertEqual(code, 1)
                self.assertEqual(json.loads(output)["finish_reason"], reason)

    def test_stream_failure_cannot_produce_a_measurement(self):
        for stream in [event("42", "stop"), DONE, b'data: {"error":"failed"}\n\n' + DONE]:
            with self.subTest(stream=stream):
                code, output, errors = self.run_case(stream)
                self.assertEqual(code, 1)
                self.assertFalse(output)
                self.assertTrue(errors)
