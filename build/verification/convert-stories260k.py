#!/usr/bin/env python3
"""Convert the MIT-licensed karpathy/tinyllamas stories260K checkpoint into a
GGUF v3 file loadable by llama.cpp (workstream 0G test fixture tooling).

Inputs (both MIT, from https://huggingface.co/karpathy/tinyllamas, commit
0bd21da7698eaf29a0d7de3992de8a46ef624add):

  * ``stories260K/stories260K.bin`` — 260K-parameter TinyStories model
    checkpoint in karpathy's custom binary format.
  * ``stories260K/tok512.model`` — sentencepiece ModelProto (protobuf) with
    the 512-token BPE vocabulary (pieces, scores, types).

``stories260K.bin`` layout (reverse-engineered for this converter and
verified by exact full-float matching of every tensor against the ggml-org
reference test model ``ggml-org/test-model-stories260K``):

  bytes [0:28)    header: 7 little-endian i32s —
                  dim=64, ffn_dim=172, n_layers=5, n_heads=8, n_kv_heads=4,
                  then two i32s that are both 512 (vocab_size and
                  max_seq_len; indistinguishable and not weight-relevant).
  bytes [28:...)  f32 little-endian weights, grouped by tensor kind across
                  all layers (NOT per-layer interleaved):

                    token_embd   (dim, vocab)            [tied with output]
                    attn_norm    x n_layers  (dim each)
                    attn_q       x n_layers  (dim, dim)
                    attn_k       x n_layers  (dim, kdim)   kdim = dim/n_heads*n_kv_heads
                    attn_v       x n_layers  (dim, kdim)
                    attn_output  x n_layers  (dim, dim)
                    ffn_norm     x n_layers  (dim each)
                    ffn_gate     x n_layers  (dim, ffn_dim)
                    ffn_down     x n_layers  (ffn_dim, dim)
                    ffn_up       x n_layers  (dim, ffn_dim)
                    output_norm  (dim)
  tail            4096 f32 = precomputed RoPE cos/sin cache for
                  max_seq_len x head_dim (512 x 8). A runtime artifact of
                  karpathy's C sampler, not model weights; llama.cpp
                  computes RoPE frequencies itself, so it is excluded.

GGUF output mirrors the ggml-org reference conversion (same 19 metadata KV
pairs, same 48 tensors, F32, 32-byte data alignment): ``output.weight`` is
tied to ``token_embd.weight`` (identical data). Tokenizer KV is derived
solely from tok512.model: pieces and scores verbatim (including the
-0.0 score at index 259); token types verbatim where the sentencepiece
entry carries one, UNKNOWN(1) where it does not.

Usage:
  convert-stories260k.py --bin stories260K.bin --tokenizer tok512.model \
      --out stories260K-f32.gguf

Stdlib-only; deterministic output (no timestamps). Exits 0 on success.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys

# GGUF KV value type ids (ggml-org/gguf-py).
GGUF_TYPE_U32 = 4
GGUF_TYPE_I32 = 5
GGUF_TYPE_F32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGUF tensor data type id for 32-bit floats (a separate enum from KV types:
# tensor F32 = 0).
GGML_TYPE_F32 = 0

EXPECTED_HEADER = (64, 172, 5, 8, 4, 512, 512)
ROPE_CACHE_FLOATS = 512 * 8  # max_seq_len x head_dim, excluded from GGUF


from typing import NoReturn


def fail(msg: str) -> NoReturn:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# stories260K.bin parsing
# --------------------------------------------------------------------------


def parse_bin(path: str):
    """Return (tensors dict name->(dims, floats), header). Fails loudly on
    any deviation from the documented layout."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 28:
        fail(f"{path}: file too short for a header")
    header = struct.unpack_from("<7i", data, 0)
    if header != EXPECTED_HEADER:
        fail(f"{path}: unexpected header {header}, expected {EXPECTED_HEADER}")
    dim, ffn, layers, heads, kv_heads, vocab, _seq = header
    kdim = dim // heads * kv_heads

    off = 28
    taken: dict[str, tuple[tuple[int, ...], list[float]]] = {}

    def take(name: str, dims: tuple[int, ...]) -> None:
        nonlocal off
        n = 1
        for d in dims:
            n *= d
        if off + 4 * n > len(data):
            fail(f"{path}: truncated while reading {name} at float offset {(off - 28) // 4}")
        floats = list(struct.unpack_from("<" + "f" * n, data, off))
        taken[name] = (dims, floats)
        off += 4 * n

    take("token_embd.weight", (dim, vocab))
    groups = [
        ("attn_norm", (dim,)),
        ("attn_q", (dim, dim)),
        ("attn_k", (dim, kdim)),
        ("attn_v", (dim, kdim)),
        ("attn_output", (dim, dim)),
        ("ffn_norm", (dim,)),
        ("ffn_gate", (dim, ffn)),
        ("ffn_down", (ffn, dim)),
        ("ffn_up", (dim, ffn)),
    ]
    for kind, dims in groups:
        for layer in range(layers):
            take(f"blk.{layer}.{kind}.weight", dims)
    take("output_norm.weight", (dim,))

    remaining = len(data) - off
    if remaining != 4 * ROPE_CACHE_FLOATS:
        fail(
            f"{path}: expected {ROPE_CACHE_FLOATS} trailing RoPE-cache floats "
            f"after weights, found {remaining // 4}"
        )
    return taken, header


# --------------------------------------------------------------------------
# sentencepiece ModelProto (tok512.model) parsing
# --------------------------------------------------------------------------


def _read_varint(data: bytes, off: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if off >= len(data):
            fail("tok512.model: truncated varint")
        b = data[off]
        off += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, off
        shift += 7


def parse_sentencepiece_vocab(path: str) -> list[tuple[str, float, "int | None"]]:
    """Parse field-1 VocabEntry records (piece, score, optional type) from a
    sentencepiece ModelProto file. Returns [(piece, score, type_or_None)]."""
    with open(path, "rb") as f:
        data = f.read()
    entries: list[tuple[str, float, "int | None"]] = []
    off = 0
    n = len(data)
    while off < n:
        tag, off = _read_varint(data, off)
        field, wt = tag >> 3, tag & 7
        if wt == 0:
            _, off = _read_varint(data, off)
        elif wt == 1:
            off += 8
        elif wt == 2:
            ln, off = _read_varint(data, off)
            if off + ln > n:
                fail(f"{path}: truncated LEN field")
            if field == 1:
                entry = data[off : off + ln]
                piece = None
                score = None
                etype = None
                eo = 0
                while eo < len(entry):
                    t2, eo = _read_varint(entry, eo)
                    f2, w2 = t2 >> 3, t2 & 7
                    if w2 == 2:
                        l2, eo = _read_varint(entry, eo)
                        if f2 == 1:
                            piece = entry[eo : eo + l2].decode("utf-8")
                        eo += l2
                    elif w2 == 5:
                        if f2 == 2:
                            score = struct.unpack_from("<f", entry, eo)[0]
                        eo += 4
                    elif w2 == 0:
                        v, eo = _read_varint(entry, eo)
                        if f2 == 3:
                            etype = v
                    else:
                        fail(f"{path}: unexpected wire type {w2} in VocabEntry")
                if piece is None or score is None:
                    fail(f"{path}: VocabEntry missing piece or score")
                entries.append((piece, score, etype))
            off += ln
        elif wt == 5:
            off += 4
        else:
            fail(f"{path}: unknown wire type {wt}")
    if len(entries) != 512:
        fail(f"{path}: parsed {len(entries)} vocab entries, expected 512")
    if entries[0][0] != "<unk>" or entries[1][0] != "<s>" or entries[2][0] != "</s>":
        fail(f"{path}: unexpected first vocab entries: {entries[:3]}")
    return entries


# --------------------------------------------------------------------------
# GGUF v3 serialization
# --------------------------------------------------------------------------


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", required=True, help="stories260K.bin checkpoint")
    ap.add_argument("--tokenizer", required=True, help="tok512.model sentencepiece file")
    ap.add_argument("--out", required=True, help="output .gguf path")
    args = ap.parse_args()

    tensors, header = parse_bin(args.bin)
    vocab_entries = parse_sentencepiece_vocab(args.tokenizer)
    dim, ffn, layers, heads, kv_heads, vocab, _seq = header

    # --- tokenizer KV (derived solely from tok512.model) ---
    tokens = [p for p, _s, _t in vocab_entries]
    scores = [s for _p, s, _t in vocab_entries]
    # sentencepiece type where present; UNKNOWN(1) where the entry omits it.
    token_types = [t if t is not None else 1 for _p, _s, t in vocab_entries]

    # --- tensor order and shapes (mirrors the ggml-org reference) ---
    # output.weight is tied to token_embd.weight (same data, separate entry).
    tensor_order: list[tuple[str, tuple[int, ...]]] = [
        ("token_embd.weight", (dim, vocab)),
        ("output_norm.weight", (dim,)),
        ("output.weight", (dim, vocab)),
    ]
    for layer in range(layers):
        for kind in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_norm",
                     "ffn_gate", "ffn_down", "ffn_up", "ffn_norm"):
            name = f"blk.{layer}.{kind}.weight"
            tensor_order.append((name, tensors[name][0]))

    # --- KV metadata (same keys, order and value types as the reference) ---
    kv: list[tuple[str, int, object]] = [
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.scores", GGUF_TYPE_ARRAY, (GGUF_TYPE_F32, scores)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_I32, token_types)),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "llama"),
        ("general.architecture", GGUF_TYPE_STRING, "llama"),
        ("general.name", GGUF_TYPE_STRING, "llama"),
        ("tokenizer.ggml.unknown_token_id", GGUF_TYPE_U32, 0),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_U32, 1),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_U32, 2),
        ("tokenizer.ggml.seperator_token_id", GGUF_TYPE_U32, 0xFFFFFFFF),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_U32, 0xFFFFFFFF),
        ("llama.context_length", GGUF_TYPE_U32, 2048),
        ("llama.embedding_length", GGUF_TYPE_U32, dim),
        ("llama.feed_forward_length", GGUF_TYPE_U32, ffn),
        ("llama.attention.head_count", GGUF_TYPE_U32, heads),
        ("llama.attention.head_count_kv", GGUF_TYPE_U32, kv_heads),
        ("llama.block_count", GGUF_TYPE_U32, layers),
        ("llama.rope.dimension_count", GGUF_TYPE_U32, dim // heads),
        ("llama.attention.layer_norm_rms_epsilon", GGUF_TYPE_F32, 1e-5),
    ]

    def write_value(vtype: int, value: object) -> bytes:
        if vtype == GGUF_TYPE_STRING:
            return _gguf_str(value)  # type: ignore[arg-type]
        if vtype == GGUF_TYPE_U32:
            return struct.pack("<I", value)  # type: ignore[arg-type]
        if vtype == GGUF_TYPE_I32:
            return struct.pack("<i", value)  # type: ignore[arg-type]
        if vtype == GGUF_TYPE_F32:
            return struct.pack("<f", value)  # type: ignore[arg-type]
        if vtype == GGUF_TYPE_ARRAY:
            elem_type, elems = value  # type: ignore[misc]
            out = struct.pack("<IQ", elem_type, len(elems))
            for e in elems:
                out += write_value(elem_type, e)
            return out
        fail(f"internal: unsupported KV type {vtype}")

    # File layout: "GGUF" magic (4) + version u32 (4) + body.
    # body = tensor_count u64 + kv_count u64 + KV entries + tensor info
    #        + padding + tensor data. Tensor data must start 32-byte aligned
    #        relative to the start of the file.
    body = bytearray()
    body += struct.pack("<QQ", len(tensor_order), len(kv))
    for key, vtype, value in kv:
        body += _gguf_str(key)
        body += struct.pack("<I", vtype)
        body += write_value(vtype, value)
    tensor_info_start = len(body)  # body-relative
    for name, dims in tensor_order:
        body += _gguf_str(name)
        body += struct.pack("<I", len(dims))
        body += struct.pack("<" + "Q" * len(dims), *dims)
        body += struct.pack("<I", GGML_TYPE_F32)  # tensor data type: F32
        body += struct.pack("<Q", 0)  # offset patched below
    align = 32
    file_header_len = 8  # magic + version
    pad = (-(file_header_len + len(body))) % align
    body += b"\x00" * pad

    # patch tensor offsets (body-relative) and append data
    pos = tensor_info_start
    data_off = 0
    for name, dims in tensor_order:
        off_field = pos + len(_gguf_str(name)) + 4 + 8 * len(dims) + 4
        struct.pack_into("<Q", body, off_field, data_off)
        if name == "output.weight":
            _dims, floats = tensors["token_embd.weight"]  # tied
        else:
            _dims, floats = tensors[name]
        body += struct.pack("<" + "f" * len(floats), *floats)
        data_off += 4 * len(floats)
        pos = off_field + 8

    with open(args.out, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))  # version 3
        f.write(bytes(body))

    print(f"wrote {args.out}")
    print(f"  tensors: {len(tensor_order)} (output.weight tied to token_embd.weight)")
    print(f"  vocab entries: {len(tokens)}")
    print(f"  input bin sha256:     {sha256_file(args.bin)}")
    print(f"  input tokenizer sha256: {sha256_file(args.tokenizer)}")
    print(f"  output sha256: {sha256_file(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
