"""Offline tests of the optional real-binary embedding check."""

import base64
import json
import struct
import unittest
from unittest.mock import patch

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
