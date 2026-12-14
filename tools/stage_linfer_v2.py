#!/usr/bin/env python3
"""Stage Monolith v2 safetensors ([512] -> [1, 512] RMSNorm headers) and generate .linfer plans.

Verifies the source model.safetensors SHA-256 digest against the frozen v2 manifest
and asserts that the raw tensor byte payload is 100% byte-identical after header staging.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

EXPECTED_SAFETENSORS_SHA256 = "e6915ab6037b7cd6ed3dc75cb94178bc974396aa136301febbdf054512a9fa63"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_plans(cfg: dict, out_dir: Path) -> None:
    h = cfg["hidden_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    interm = cfg["intermediate_size"]
    n_layers = cfg["num_hidden_layers"]
    vocab = cfg["vocab_size"]

    for fmt in ("f32", "hq8Tile"):
        tensors = []

        def add(name: str, layer: int, rows: int, cols: int) -> None:
            is_norm = rows == 1
            assert is_norm or (rows % 64 == 0 and cols % 64 == 0)
            tensors.append(
                {
                    "src": name,
                    "name": name,
                    "layer": layer,
                    "rows": rows,
                    "cols": cols,
                    "fmt": "f32" if is_norm else fmt,
                    "hadBlock": 0,
                }
            )

        add("model.embed_tokens.weight", 0, vocab, h)
        for i in range(n_layers):
            p = f"model.layers.{i}."
            for a, r in (("q", h), ("k", kv), ("v", kv), ("o", h)):
                add(f"{p}self_attn.{a}_proj.weight", i, r, h)
            for a, r, c in (("gate", interm, h), ("up", interm, h), ("down", h, interm)):
                add(f"{p}mlp.{a}_proj.weight", i, r, c)
            for a in ("input_layernorm", "post_attention_layernorm"):
                add(f"{p}{a}.weight", i, 1, h)
        add("model.norm.weight", n_layers - 1, 1, h)

        assert len(tensors) == 74 or len(tensors) == 2 + 9 * n_layers
        plan_path = out_dir / f"{fmt}.json"
        plan_path.write_text(json.dumps({"tensors": tensors}, indent=2) + "\n", encoding="utf-8")


def stage_safetensors(src_safetensors: Path, dst_safetensors: Path, verify_v2_sha: bool = True) -> dict:
    raw = src_safetensors.read_bytes()
    src_sha = sha256_bytes(raw)
    if verify_v2_sha and src_sha != EXPECTED_SAFETENSORS_SHA256:
        raise ValueError(
            f"Source safetensors SHA-256 mismatch: got {src_sha}, expected {EXPECTED_SAFETENSORS_SHA256}"
        )

    hdr_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = raw[8 + hdr_len :]
    payload_sha = sha256_bytes(payload)

    reshaped_norms = 0
    new_header = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        entry = dict(v)
        if len(entry["shape"]) == 1:
            entry["shape"] = [1, entry["shape"][0]]
            reshaped_norms += 1
        new_header[k] = entry

    hdr_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    staged = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload
    staged_hdr_len = struct.unpack("<Q", staged[:8])[0]
    assert sha256_bytes(staged[8 + staged_hdr_len :]) == payload_sha

    dst_safetensors.parent.mkdir(parents=True, exist_ok=True)
    dst_safetensors.write_bytes(staged)
    return {
        "source_sha256": src_sha,
        "payload_sha256": payload_sha,
        "staged_sha256": sha256_bytes(staged),
        "reshaped_norms": reshaped_norms,
        "tensor_count": len(new_header),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True, help="Path to hf_final directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Staging output directory")
    ap.add_argument("--no-verify-v2-sha", action="store_true", help="Allow non-v2 checkpoints (e.g. C4 6L)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.hf_dir / "config.json").read_text(encoding="utf-8"))
    build_plans(cfg, args.out_dir)
    receipt = stage_safetensors(
        args.hf_dir / "model.safetensors",
        args.out_dir / "staged.safetensors",
        verify_v2_sha=not args.no_verify_v2_sha,
    )
    (args.out_dir / "staging_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
