#!/usr/bin/env python3
"""
C1b PyTorch/Transformers FP32 golden reference extractor for Monolith Keyboard v2.

Verifies `hf_final/model.safetensors` SHA-256 against the frozen v2 digest, loads
`LlamaForCausalLM` in FP16 then casts `.to(torch.float32)` in `eval()` mode with
eager IEEE-754 attention, and captures:
  - exact `embed_tokens` output (first/last 16 dims + L2 norm)
  - `layers[0..7]` true post-block hidden states via forward hooks (prior to final `model.norm`)
  - `model.norm` output (first/last 16 dims + L2 norm)
  - top-16 `(token_id, logit)` pairs
  - 2-step incremental KV-cache decode parity against full-sequence prefill
  - full candidate log-softmax scores and forked KV-cache branch parity
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
import transformers
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

EXPECTED_SAFETENSORS_SHA256 = "e6915ab6037b7cd6ed3dc75cb94178bc974396aa136301febbdf054512a9fa63"
EXPECTED_TENSOR_COUNT = 74
EXPECTED_PARAM_COUNT = 33_563_136


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_safetensors_header(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    dtypes = sorted({v["dtype"] for v in tensors.values()})
    matrices_64x64_aligned = True
    matrix_count = 0
    norm_vec_count = 0
    for name, meta in tensors.items():
        shape = meta["shape"]
        if len(shape) == 2:
            matrix_count += 1
            if shape[0] % 64 != 0 or shape[1] % 64 != 0:
                matrices_64x64_aligned = False
        elif len(shape) == 1:
            norm_vec_count += 1
    return {
        "tensor_count": len(tensors),
        "dtypes": dtypes,
        "matrix_count": matrix_count,
        "norm_vector_count": norm_vec_count,
        "all_matrices_64x64_aligned": matrices_64x64_aligned,
    }


def summarize_vec(vec: torch.Tensor) -> Dict[str, Any]:
    """Summarize a 1D FP32 hidden vector (dim=512) with first 16, last 16, and L2 norm."""
    v = vec.detach().to(torch.float32).cpu()
    assert v.ndim == 1, f"Expected 1D vector, got shape {tuple(v.shape)}"
    return {
        "first_16": [round(float(x), 8) for x in v[:16].tolist()],
        "last_16": [round(float(x), 8) for x in v[-16:].tolist()],
        "l2_norm": round(float(torch.linalg.vector_norm(v, ord=2).item()), 8),
    }


def topk_logits(logits_1d: torch.Tensor, tok: PreTrainedTokenizerFast, k: int = 16) -> List[Dict[str, Any]]:
    v = logits_1d.detach().to(torch.float32).cpu()
    logprobs = F.log_softmax(v, dim=-1)
    vals, idxs = torch.topk(v, k=k, largest=True, sorted=True)
    out = []
    for tid, logit in zip(idxs.tolist(), vals.tolist()):
        out.append(
            {
                "token_id": int(tid),
                "token": tok.convert_ids_to_tokens(int(tid)),
                "logit": round(float(logit), 8),
                "logprob": round(float(logprobs[tid].item()), 8),
            }
        )
    return out


class LayerCapture:
    """Captures exact FP32 outputs of embed_tokens, each decoder block 0..L-1, and model.norm."""

    def __init__(self, model: LlamaForCausalLM):
        self.model = model
        self.embed_out: torch.Tensor | None = None
        self.layer_outs: List[torch.Tensor | None] = [None] * len(model.model.layers)
        self.norm_out: torch.Tensor | None = None
        self._handles: List[Any] = []

    def __enter__(self) -> "LayerCapture":
        def embed_hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            self.embed_out = t.detach().clone()

        self._handles.append(self.model.model.embed_tokens.register_forward_hook(embed_hook))

        for idx, layer in enumerate(self.model.model.layers):

            def make_layer_hook(i: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    self.layer_outs[i] = t.detach().clone()

                return _hook

            self._handles.append(layer.register_forward_hook(make_layer_hook(idx)))

        def norm_hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            self.norm_out = t.detach().clone()

        self._handles.append(self.model.model.norm.register_forward_hook(norm_hook))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def forward_with_cache(
    model: LlamaForCausalLM,
    input_ids: torch.Tensor,
    past_kv: Any = None,
    use_cache: bool = True,
) -> Tuple[torch.Tensor, Any, torch.Tensor, List[torch.Tensor], torch.Tensor]:
    with LayerCapture(model) as cap, torch.no_grad():
        kwargs: Dict[str, Any] = {"input_ids": input_ids, "use_cache": use_cache}
        if past_kv is not None:
            kwargs["past_key_values"] = past_kv
        out = model(**kwargs)
    assert cap.embed_out is not None and cap.norm_out is not None
    layer_tensors = []
    for i, t in enumerate(cap.layer_outs):
        assert t is not None, f"Missing layer {i} activation"
        layer_tensors.append(t)
    pkv = getattr(out, "past_key_values", None)
    return out.logits, pkv, cap.embed_out, layer_tensors, cap.norm_out


def extract_prompt_trace(
    model: LlamaForCausalLM,
    tok: PreTrainedTokenizerFast,
    prompt_id: str,
    description: str,
    token_ids: List[int],
) -> Tuple[Dict[str, Any], Any, torch.Tensor]:
    inp = torch.tensor([token_ids], dtype=torch.long)
    logits, pkv, embed_out, layer_outs, norm_out = forward_with_cache(model, inp, past_kv=None, use_cache=True)

    # Incremental 2-step greedy decode parity against full-sequence forward
    pkv_inc = copy.deepcopy(pkv)
    steps_trace = []
    running_ids = list(token_ids)
    cur_last_logits = logits[0, -1]

    for step_idx in (1, 2):
        next_tid = int(torch.argmax(cur_last_logits).item())
        running_ids.append(next_tid)

        inc_inp = torch.tensor([[next_tid]], dtype=torch.long)
        inc_logits, pkv_inc, inc_embed, inc_layers, inc_norm = forward_with_cache(
            model, inc_inp, past_kv=pkv_inc, use_cache=True
        )

        full_inp = torch.tensor([running_ids], dtype=torch.long)
        full_logits, _, _, full_layers, full_norm = forward_with_cache(
            model, full_inp, past_kv=None, use_cache=False
        )

        max_logit_diff = float((inc_logits[0, -1] - full_logits[0, -1]).abs().max().item())
        max_norm_diff = float((inc_norm[0, -1] - full_norm[0, -1]).abs().max().item())
        max_layer_diff = max(
            float((inc_layers[i][0, -1] - full_layers[i][0, -1]).abs().max().item())
            for i in range(len(inc_layers))
        )

        steps_trace.append(
            {
                "step": step_idx,
                "input_token_id": next_tid,
                "input_token": tok.convert_ids_to_tokens(next_tid),
                "position_id": len(running_ids) - 1,
                "embed_tokens": summarize_vec(inc_embed[0, -1]),
                "model_norm": summarize_vec(inc_norm[0, -1]),
                "top_8_logits": topk_logits(inc_logits[0, -1], tok, k=8),
                "parity_vs_full_prefill": {
                    "max_abs_layer_hidden_diff": round(max_layer_diff, 10),
                    "max_abs_norm_diff": round(max_norm_diff, 10),
                    "max_abs_logit_diff": round(max_logit_diff, 10),
                },
            }
        )
        cur_last_logits = inc_logits[0, -1]

    trace = {
        "id": prompt_id,
        "description": description,
        "token_ids": token_ids,
        "tokens": [tok.convert_ids_to_tokens(t) for t in token_ids],
        "decoded_text": tok.decode(token_ids, skip_special_tokens=False),
        "embed_tokens": {
            "first_token": summarize_vec(embed_out[0, 0]),
            "last_token": summarize_vec(embed_out[0, -1]),
            "per_token_l2": [
                round(float(torch.linalg.vector_norm(embed_out[0, i], ord=2).item()), 8)
                for i in range(embed_out.size(1))
            ],
        },
        "layers_post_block_last_token": [
            {"layer": i, **summarize_vec(layer_outs[i][0, -1])} for i in range(len(layer_outs))
        ],
        "model_norm_last_token": summarize_vec(norm_out[0, -1]),
        "top_16_logits": topk_logits(logits[0, -1], tok, k=16),
        "incremental_kv_decode_2step": steps_trace,
    }
    return trace, pkv, logits


def extract_candidate_scoring(
    model: LlamaForCausalLM,
    tok: PreTrainedTokenizerFast,
    context: str,
    candidates: List[str],
    prefix_pkv: Any,
    prefix_last_logits: torch.Tensor,
    prefix_ids: List[int],
) -> Dict[str, Any]:
    """Score full candidate continuations by log_softmax and verify forked KV-cache branch parity."""
    trimmed_ctx = context.rstrip(" ")
    results = []
    prefix_last_logprobs = F.log_softmax(prefix_last_logits.to(torch.float32), dim=-1)

    for cand in candidates:
        piece = (" " + cand) if trimmed_ctx else cand
        cand_ids = tok.encode(piece, add_special_tokens=False)
        full_ids = prefix_ids + cand_ids
        retok_ids = [tok.bos_token_id] + tok.encode(context + cand, add_special_tokens=False)
        assert full_ids == retok_ids, f"Boundary retokenization mismatch for {cand}: {full_ids} vs {retok_ids}"

        # 1) Full sequence prefill scoring (matches train_bilingual_lm.py evaluate_bilingual_sanity)
        full_inp = torch.tensor([full_ids], dtype=torch.long)
        full_logits, _, _, _, full_norm = forward_with_cache(model, full_inp, past_kv=None, use_cache=False)
        full_logprobs = F.log_softmax(full_logits[0].to(torch.float32), dim=-1)

        start = len(prefix_ids) - 1
        token_scores = []
        for i, cid in enumerate(cand_ids):
            pos = start + i
            token_scores.append(
                {
                    "step": i,
                    "predicting_from_pos": pos,
                    "token_id": int(cid),
                    "token": tok.convert_ids_to_tokens(int(cid)),
                    "logit": round(float(full_logits[0, pos, cid].item()), 8),
                    "log_softmax": round(float(full_logprobs[pos, cid].item()), 8),
                }
            )
        lp_sum = sum(float( full_logprobs[start + i, cand_ids[i]].item() ) for i in range(len(cand_ids)))
        lp_mean = lp_sum / len(cand_ids)

        # 2) Forked KV-cache branch scoring starting from prefix_pkv
        branch_lp_sum = float(prefix_last_logprobs[cand_ids[0]].item())
        max_logit_diff = float((prefix_last_logits - full_logits[0, start]).abs().max().item())
        if len(cand_ids) > 1:
            branch_pkv = copy.deepcopy(prefix_pkv)
            sub_inp = torch.tensor([cand_ids[:-1]], dtype=torch.long)
            sub_logits, _, _, _, _ = forward_with_cache(model, sub_inp, past_kv=branch_pkv, use_cache=False)
            sub_logprobs = F.log_softmax(sub_logits[0].to(torch.float32), dim=-1)
            for i in range(1, len(cand_ids)):
                branch_lp_sum += float(sub_logprobs[i - 1, cand_ids[i]].item())
                diff = float((sub_logits[0, i - 1] - full_logits[0, start + i]).abs().max().item())
                if diff > max_logit_diff:
                    max_logit_diff = diff

        results.append(
            {
                "candidate": cand,
                "encoded_piece": piece,
                "candidate_token_ids": cand_ids,
                "candidate_tokens": [tok.convert_ids_to_tokens(c) for c in cand_ids],
                "full_token_ids": full_ids,
                "boundary_retokenization_identical": True,
                "token_scores": token_scores,
                "logprob_sum": round(lp_sum, 8),
                "logprob_mean": round(lp_mean, 8),
                "forked_kv_branch_parity": {
                    "forked_logprob_sum": round(branch_lp_sum, 8),
                    "abs_logprob_sum_diff": round(abs(branch_lp_sum - lp_sum), 10),
                    "max_abs_vocab_logit_diff": round(max_logit_diff, 10),
                },
                "final_token_norm": summarize_vec(full_norm[0, -1]),
            }
        )

    ranked = sorted(results, key=lambda r: r["logprob_sum"], reverse=True)
    for rank_idx, item in enumerate(ranked, start=1):
        for r in results:
            if r["candidate"] == item["candidate"]:
                r["rank"] = rank_idx

    return {
        "context": context,
        "trimmed_context": trimmed_ctx,
        "shared_prefix_token_ids": prefix_ids,
        "winner": ranked[0]["candidate"],
        "margin_over_second": round(ranked[0]["logprob_sum"] - ranked[1]["logprob_sum"], 8),
        "candidates": results,
    }


def build_golden_payload(hf_dir: Path) -> Dict[str, Any]:
    safetensors_path = hf_dir / "model.safetensors"
    config_path = hf_dir / "config.json"
    tokenizer_path = hf_dir / "tokenizer.json"

    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Missing materialized safetensors at {safetensors_path}")

    actual_sha = sha256_file(safetensors_path)
    if actual_sha != EXPECTED_SAFETENSORS_SHA256:
        raise ValueError(
            f"model.safetensors SHA-256 mismatch: expected {EXPECTED_SAFETENSORS_SHA256}, got {actual_sha}"
        )

    st_info = inspect_safetensors_header(safetensors_path)
    if st_info["tensor_count"] != EXPECTED_TENSOR_COUNT:
        raise ValueError(f"Expected {EXPECTED_TENSOR_COUNT} tensors, got {st_info['tensor_count']}")

    # Disable TF32 and run pure CPU IEEE-754 FP32 after loading FP16 weights
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tok = PreTrainedTokenizerFast.from_pretrained(str(hf_dir))
    model = LlamaForCausalLM.from_pretrained(
        str(hf_dir),
        dtype=torch.float16,
        attn_implementation="eager",
    )
    model = model.to(dtype=torch.float32, device="cpu").eval()

    param_count = sum(p.numel() for p in model.parameters())
    if param_count != EXPECTED_PARAM_COUNT:
        raise ValueError(f"Expected {EXPECTED_PARAM_COUNT} parameters, got {param_count}")

    tied_ok = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr() or torch.equal(
        model.lm_head.weight, model.model.embed_tokens.weight
    )
    if not tied_ok:
        raise ValueError("Expected tied embed_tokens and lm_head weights")

    # Prompt 1: bilingual mixed UTF-8 accents + English tech word
    p1_ids = [1, 1411, 1443, 2255, 15418, 10535]
    p1_trace, _, _ = extract_prompt_trace(
        model,
        tok,
        prompt_id="prompt_1_bilingual_utf8",
        description="Fixed bilingual FR/EN sequence with UTF-8 accent ('<s>je suis ici keyboard café')",
        token_ids=p1_ids,
    )

    # Prompt 2: literal reserved special-token string "<s>" encoded as ordinary text [31, 86, 33] after BOS=1
    literal_bos_ids = tok.encode("<s>", add_special_tokens=False, split_special_tokens=True)
    p2_ids = [1, 31, 86, 33]
    assert [tok.bos_token_id] + literal_bos_ids == p2_ids, f"Literal <s> policy mismatch: {literal_bos_ids}"
    p2_trace, _, _ = extract_prompt_trace(
        model,
        tok,
        prompt_id="prompt_2_literal_special_token",
        description="BOS=1 followed by literal '<s>' split as ordinary characters [31, 86, 33]",
        token_ids=p2_ids,
    )

    # Prompt 3: shared context prefix + 3 French candidates
    ctx = "je trouve le clavier beaucoup plus "
    cands = ["agréable", "ageable", "agressif"]
    p3_prefix_ids = [tok.bos_token_id] + tok.encode(ctx.rstrip(" "), add_special_tokens=False)
    p3_trace, p3_pkv, p3_logits = extract_prompt_trace(
        model,
        tok,
        prompt_id="prompt_3_candidate_scoring_prefix",
        description="Shared context prefix for 'je trouve le clavier beaucoup plus ' + ['agréable', 'ageable', 'agressif']",
        token_ids=p3_prefix_ids,
    )
    p3_trace["candidate_scoring"] = extract_candidate_scoring(
        model=model,
        tok=tok,
        context=ctx,
        candidates=cands,
        prefix_pkv=p3_pkv,
        prefix_last_logits=p3_logits[0, -1],
        prefix_ids=p3_prefix_ids,
    )

    return {
        "schema_version": "monolith-c1b-golden-fp32-v1",
        "source_model": {
            "hf_dir": "training/runs/monolith-fr-en-34m-v2/hf_final",
            "safetensors_sha256": actual_sha,
            "config_sha256": sha256_file(config_path),
            "tokenizer_sha256": sha256_file(tokenizer_path),
            "safetensors_header": st_info,
            "parameter_count": param_count,
            "tied_word_embeddings": True,
            "architecture": {
                "model_type": "llama",
                "vocab_size": int(model.config.vocab_size),
                "hidden_size": int(model.config.hidden_size),
                "intermediate_size": int(model.config.intermediate_size),
                "num_hidden_layers": int(model.config.num_hidden_layers),
                "num_attention_heads": int(model.config.num_attention_heads),
                "num_key_value_heads": int(model.config.num_key_value_heads),
                "head_dim": int(model.config.hidden_size // model.config.num_attention_heads),
                "rms_norm_eps": float(model.config.rms_norm_eps),
                "rope_theta": float(
                    getattr(model.config, "rope_theta", None)
                    or (getattr(model.config, "rope_parameters", None) or {}).get("rope_theta")
                    or json.loads(config_path.read_text(encoding="utf-8"))["rope_theta"]
                ),
                "max_position_embeddings": int(model.config.max_position_embeddings),
                "bos_token_id": int(model.config.bos_token_id),
                "eos_token_id": int(model.config.eos_token_id),
                "pad_token_id": int(model.config.pad_token_id),
            },
        },
        "reference_runtime": {
            "load_procedure": "LlamaForCausalLM.from_pretrained(hf_dir, dtype=torch.float16, attn_implementation='eager').to(torch.float32).eval()",
            "execution_device": "cpu (IEEE-754 FP32, no TF32)",
            "layer_hook_note": "layers_post_block_last_token[0..7] are true pre-final-norm decoder layer outputs captured via forward hooks (in HF LlamaModel, hidden_states[-1] is post-model.norm).",
            "host_arch": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
        "prompts": [p1_trace, p2_trace, p3_trace],
    }


def format_json_compact_arrays(obj: Any, indent: int = 0) -> str:
    """Pretty-print JSON objects with 2-space indentation while keeping flat scalar lists inline."""
    pad = "  " * indent
    inner_pad = "  " * (indent + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        if len(obj) <= 6 and all(not isinstance(v, (dict, list)) for v in obj.values()):
            return "{" + ", ".join(f"{json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}" for k, v in obj.items()) + "}"
        items = [f"{inner_pad}{json.dumps(k, ensure_ascii=False)}: {format_json_compact_arrays(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(not isinstance(x, (dict, list)) for x in obj):
            return "[" + ", ".join(json.dumps(x, ensure_ascii=False) for x in obj) + "]"
        items = [f"{inner_pad}{format_json_compact_arrays(v, indent + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj, ensure_ascii=False)


def main() -> int:
    here = Path(__file__).resolve().parent
    default_hf_dir = here.parents[1] / "hf_final"
    default_out = here / "golden_fp32.json"

    ap = argparse.ArgumentParser(description="Extract or verify C1b FP32 golden reference vectors.")
    ap.add_argument("--hf-dir", type=Path, default=default_hf_dir)
    ap.add_argument("--out", type=Path, default=default_out)
    ap.add_argument("--verify", action="store_true", help="Verify existing golden_fp32.json matches freshly extracted vectors")
    args = ap.parse_args()

    payload = build_golden_payload(args.hf_dir)
    serialized = format_json_compact_arrays(payload) + "\n"
    encoded = serialized.encode("utf-8")

    if len(encoded) >= 45_000:
        raise RuntimeError(f"golden_fp32.json exceeds 45 KB limit: {len(encoded)} bytes")

    if args.verify:
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        if existing["prompts"] != payload["prompts"] or existing["source_model"] != payload["source_model"]:
            print("[FAIL] golden_fp32.json mismatch against live extraction", file=sys.stderr)
            return 1
        print(f"[OK] Verified {args.out} ({len(encoded)} bytes, safetensors={payload['source_model']['safetensors_sha256']})")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(encoded)
    print(f"[OK] Wrote {args.out} ({len(encoded)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
