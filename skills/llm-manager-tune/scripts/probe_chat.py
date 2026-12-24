"""Measure serial chat requests on an llmmgr run loopback endpoint."""

import argparse
import http.client
import json
import sys
import time


def probe(args, case):
    if not isinstance(case, dict) or not isinstance(case.get("prompt"), str):
        raise ValueError("expected an object with a string prompt")
    if "expected" in case and not isinstance(case["expected"], str):
        raise ValueError("expected must be a string")
    body = json.dumps({
        "model": args.model,
        "messages": [{"role": "user", "content": case["prompt"]}],
        "temperature": 0, "max_tokens": args.max_tokens, "stream": True,
    })
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
    chunks = []
    first = finish = None
    try:
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", body, {
            "Content-Type": "application/json", "Accept": "text/event-stream",
        })
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError("server reported a stream error")
            for choice in event.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if text:
                    if first is None and text.strip():
                        first = time.monotonic()
                    chunks.append(text)
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("stream ended without [DONE]")
        end = time.monotonic()
    finally:
        conn.close()
    if first is None:
        raise ValueError("no visible answer")
    answer = "".join(chunks).strip()
    result = {
        "ttft_ms": round((first - start) * 1000, 3),
        "elapsed_ms": round((end - start) * 1000, 3),
        "finish_reason": finish, "answer": answer,
    }
    if "expected" in case:
        result["matched"] = answer == case["expected"].strip()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.max_tokens < 1:
        parser.error("provide a valid port and positive token limit")
    seen = failed = False
    for number, line in enumerate(sys.stdin, 1):
        if not line.strip():
            continue
        seen = True
        try:
            result = probe(args, json.loads(line))
        except (ValueError, OSError, http.client.HTTPException, AttributeError, TypeError) as exc:
            print(f"case {number}: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"case": number, **result}), flush=True)
        if result.get("matched") is False or result["finish_reason"] != "stop":
            failed = True
    if not seen:
        parser.error("supply one JSON object per line on stdin")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
