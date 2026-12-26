"""Offline tests of the optional real-binary embedding check."""

import base64
import http.client
import json
from pathlib import Path
import struct
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import verify_embeddings as check


def response(first, second):
    return {"data": [{"index": 0, "embedding": first}, {"index": 1, "embedding": second}]}


class EmbeddingCheckTest(unittest.TestCase):
    a = [1.0] + [0.0] * (check.DIMENSIONS - 1)
    b = list(reversed(a))

    def test_reject_bad_vectors(self):
        swapped = response(self.a, self.b)
        swapped["data"].reverse()
        for body in (swapped, response(self.a, self.a), response(self.a, self.b[:-1]),
                     response(self.a, [float("nan")] * check.DIMENSIONS),
                     response(self.a, [0.0] * check.DIMENSIONS)):
            with self.assertRaises(ValueError):
                check.vectors(body, "float")

    def test_check_both_encodings_and_reversed_input(self):
        def encode(v):
            return base64.b64encode(struct.pack(f"<{check.DIMENSIONS}f", *v)).decode()

        def reply(body):
            return 200, {}, json.dumps(body).encode()

        normal = reply(response(self.a, self.b))
        encoded = reply(response(encode(self.a), encode(self.b)))
        reverse = reply(response(self.b, self.a))
        with patch.object(check, "http_request", side_effect=[normal, encoded, reverse]) as request:
            self.assertEqual(check.probe("http://127.0.0.1")["order_delta"], 0)
            payloads = [json.loads(call.args[1]) for call in request.call_args_list]
            self.assertEqual(payloads[1]["encoding_format"], "base64")
            self.assertEqual(payloads[2]["input"], payloads[0]["input"][::-1])
        with patch.object(check, "http_request", side_effect=[normal, encoded, normal]):
            with self.assertRaisesRegex(ValueError, "order mismatch"):
                check.probe("http://127.0.0.1")

    def test_verify_retries_transient_http_errors_and_preserves_primary_error(self):
        proc = MagicMock()
        proc.poll.return_value = None
        proc.wait.return_value = 0

        health_side_effects = [
            http.client.RemoteDisconnected("startup reset"),
            ConnectionResetError("peer reset"),
            (200, {}, b"{}"),
        ]
        with patch.object(check, "sha256_file", side_effect=[check.BGE_SHA256, "exe-digest"]), \
                patch.object(check, "pick_free_port", return_value=18080), \
                patch.object(check.subprocess, "Popen", return_value=proc), \
                patch.object(check, "http_request", side_effect=health_side_effects), \
                patch.object(check, "probe", return_value={"dimensions": check.DIMENSIONS}), \
                patch.object(check.time, "sleep"):
            out = check.verify(Path("/bin/true"), Path("/tmp/model.gguf"))
        self.assertEqual(out["executable_sha256"], "exe-digest")
        proc.terminate.assert_called_once()

        # When probe raises and shutdown wait also times out, kill the server
        # without masking the probe failure with TimeoutExpired.
        hung = MagicMock()
        hung.poll.return_value = None
        hung.wait.side_effect = [subprocess.TimeoutExpired(cmd="llama-server", timeout=10), 0]
        with patch.object(check, "sha256_file", side_effect=[check.BGE_SHA256, "exe-digest"]), \
                patch.object(check, "pick_free_port", return_value=18080), \
                patch.object(check.subprocess, "Popen", return_value=hung), \
                patch.object(check, "http_request", return_value=(200, {}, b"{}")), \
                patch.object(check, "probe", side_effect=ValueError("bad embeddings")):
            with self.assertRaisesRegex(ValueError, "bad embeddings"):
                check.verify(Path("/bin/true"), Path("/tmp/model.gguf"))
        hung.kill.assert_called_once()

        # When probe succeeds but shutdown wait times out, report the timeout.
        hung_ok = MagicMock()
        hung_ok.poll.return_value = None
        hung_ok.wait.side_effect = [subprocess.TimeoutExpired(cmd="llama-server", timeout=10), 0]
        with patch.object(check, "sha256_file", side_effect=[check.BGE_SHA256, "exe-digest"]), \
                patch.object(check, "pick_free_port", return_value=18080), \
                patch.object(check.subprocess, "Popen", return_value=hung_ok), \
                patch.object(check, "http_request", return_value=(200, {}, b"{}")), \
                patch.object(check, "probe", return_value={"dimensions": check.DIMENSIONS}):
            with self.assertRaises(subprocess.TimeoutExpired):
                check.verify(Path("/bin/true"), Path("/tmp/model.gguf"))
        hung_ok.kill.assert_called_once()
