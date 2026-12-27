"""Optional release check for one trusted llama-server and the pinned BGE fixture.

This performs real inference on loopback. It neither downloads models nor
edits the reviewed pins. Run before adding an executable to llama_embeddings.json.
"""

import argparse
import base64
import http.client
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from urllib.error import URLError

from gates import http_request, pick_free_port, sha256_file

BGE_SHA256 = "ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514"
DIMENSIONS = 384
INPUTS = ["The river flows through the valley.", "A violin plays in a concert hall."]


def vectors(body: dict, encoding: str) -> list:
    rows = body["data"]
    if [row["index"] for row in rows] != [0, 1]:
        raise ValueError("expected one ordered embedding per input")
    result = []
    for row in rows:
        v = row["embedding"]
        if encoding == "base64":
            v = struct.unpack(f"<{DIMENSIONS}f", base64.b64decode(v, validate=True))
        if len(v) != DIMENSIONS or not any(v) or not all(math.isfinite(x) for x in v):
            raise ValueError("invalid or empty embedding")
        result.append(v)
    if result[0] == result[1]:
        raise ValueError("different inputs produced the same embedding")
    return result


def probe(url: str) -> dict:
    def run(texts, encoding):
        request = {"model": "bge", "input": texts, "encoding_format": encoding}
        status, _, raw = http_request(url + "/v1/embeddings", json.dumps(request).encode())
        if status != 200:
            raise ValueError(f"{encoding} embeddings returned HTTP {status}")
        return vectors(json.loads(raw), encoding)

    expected = run(INPUTS, "float")

    def compare(actual):
        return max(abs(x - y) for a, b in zip(expected, actual) for x, y in zip(a, b))

    encoding_delta = compare(run(INPUTS, "base64"))
    order_delta = compare(run(INPUTS[::-1], "float")[::-1])
    if encoding_delta > 1e-5 or order_delta > 1e-4:
        raise ValueError(f"encoding or order mismatch: {encoding_delta=}, {order_delta=}")
    return {"dimensions": DIMENSIONS, "encoding_delta": encoding_delta, "order_delta": order_delta}


def verify(executable: Path, model: Path) -> dict:
    if sha256_file(model) != BGE_SHA256:
        raise ValueError("expected the BGE small Q8_0 fixture in docs/embeddings.md")
    digest = sha256_file(executable)
    port = pick_free_port()
    url = f"http://127.0.0.1:{port}"
    command = [
        str(executable.resolve()), "--host", "127.0.0.1", "--port", str(port),
        "--model", str(model.resolve()), "--alias", "bge", "--embeddings",
        "--threads", "2", "--parallel", "1", "--ctx-size", "512", "--no-webui",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.Popen(command, cwd=tmp, env={"HOME": tmp, "PATH": "/nonexistent"},
                                stdout=subprocess.DEVNULL)
        succeeded = False
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with status {proc.returncode}")
                try:
                    ready = http_request(url + "/health", timeout=2)[0] == 200
                except (URLError, TimeoutError, http.client.HTTPException, OSError):
                    ready = False
                if ready:
                    result = {"executable_sha256": digest, "model_sha256": BGE_SHA256, **probe(url)}
                    succeeded = True
                    return result
                time.sleep(0.1)
            raise TimeoutError("llama-server was not ready within 60 seconds")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                if succeeded:
                    raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.executable, args.model), sort_keys=True))
