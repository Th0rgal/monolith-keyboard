#!/usr/bin/env python3
"""
Train a compact ~33.6M bilingual FR/EN LlamaForCausalLM keyboard language model,
evaluate FR/EN autocorrect & held-out shard perplexity, and support:
  - clean streaming generator / PyArrow teardown (exit code strictly 0, no SIGABRT)
  - versioned document-aware pretokenized binary shards (--shard-dir) with pinned
    document SHA-256 hashes and zero train/val leakage
  - true atomic pretraining checkpoint save & resume (--resume-ckpt) restoring model,
    optimizer, step, tokens_seen, scheduler config, Python/NumPy/PyTorch/CUDA RNG
    states, and exact shard cursor
  - backward-compatible --init-from / --resume-from for post-pretraining fine-tuning
"""

from __future__ import annotations

import os

# Set before cuBLAS handle initialization so --deterministic is always supported on CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

SHARD_FORMAT_VERSION = "monolith-doc-shards-v1"
SHARD_MAGIC = b"MLSHRD01"
SHARD_HEADER_STRUCT = struct.Struct("<8sIIQQ")  # magic, version(1), dtype_bytes(2|4), num_tokens, num_docs
CKPT_SCHEMA_VERSION = "monolith-pretrain-ckpt-v1"

# Realistic FR + EN + franglais conversational/tech snippets to ensure smooth code-switching
CODE_SWITCH_TECH_PHRASES = [
    "j'ai push le fix sur github",
    "le build fail sur android",
    "c'est super clean comme architecture",
    "on peut merger la PR demain",
    "je vais debug le kernel ce soir",
    "j'ai rebase la branche main",
    "est-ce que le test passe en CI",
    "il faut refactor ce module",
    "je t'envoie le screenshot sur telegram",
    "le clavier est beaucoup plus smooth",
    "j'ai configuré le ssh sur le téléphone",
    "can we sync demain matin",
    "c'est un quick win pour la v1",
    "je check les logs sur le serveur",
    "le latency est sous 10 ms",
    "j'ai déployé le nouveau build",
    "on fait un benchmark avant de ship",
    "c'est complètement offline et zéro télémétrie",
]

CLEAN_WS_RE = re.compile(r"[ \t]+")
MULTI_NL_RE = re.compile(r"\n{3,}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fsync_file(path: Path) -> None:
    with path.open("rb") as f:
        os.fsync(f.fileno())


def fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def close_iterator(it: Any, collect_gc: bool = False) -> None:
    """Deterministic generator/stream teardown before PyArrow/C++ runtime finalization."""
    if it is None:
        return
    close_fn = getattr(it, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except (RuntimeError, GeneratorExit, StopIteration):
            pass
    if collect_gc:
        gc.collect()


def canonicalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CLEAN_WS_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text).strip()
    return text


def normalize_text(text: str, rng: random.Random) -> str:
    text = canonicalize_text(text)
    if not text:
        return ""
    # Phone typing is frequently lowercase (chat/messages) as well as standard cased
    if rng.random() < 0.40:
        text = text.lower()
    return text


def canonical_doc_hash(text: str) -> str:
    """Case-folded canonical SHA-256 so lowercase variants route to the exact same split."""
    canon = canonicalize_text(text).lower()
    return sha256_bytes(canon.encode("utf-8"))


def _iter_hf_streaming_dataset(ds: Any) -> Iterator[Dict[str, Any]]:
    """Iterate an HF IterableDataset and force synchronous closure of inner PyArrow fragments."""
    it = iter(ds)
    try:
        for row in it:
            yield row
    finally:
        close_iterator(it)
        del it
        gc.collect()


def stream_dataset_texts(spec: str, lang: str, max_docs: int) -> Iterator[str]:
    """Stream text documents from reliable public HuggingFace datasets with clean teardown."""
    count = 0
    ds = None
    try:
        if spec == "fineweb_en":
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            min_len, filter_lang = 80, False
        elif spec == "fineweb_fr":
            ds = load_dataset("HuggingFaceFW/fineweb-2", name="fra_Latn", split="train", streaming=True)
            min_len, filter_lang = 80, False
        elif spec == "wiki_fr":
            ds = load_dataset("wikimedia/wikipedia", name="20231101.fr", split="train", streaming=True)
            min_len, filter_lang = 100, False
        elif spec == "wiki_en":
            ds = load_dataset("wikimedia/wikipedia", name="20231101.en", split="train", streaming=True)
            min_len, filter_lang = 100, False
        elif spec == "oasst2":
            ds = load_dataset("OpenAssistant/oasst2", split="train", streaming=True)
            min_len, filter_lang = 30, True
        else:
            raise ValueError(f"Unknown dataset spec: {spec}")

        row_iter = _iter_hf_streaming_dataset(ds)
        try:
            for row in row_iter:
                if filter_lang and row.get("lang") not in ("fr", "en"):
                    continue
                txt = row.get("text", "")
                if len(txt) > min_len:
                    yield txt
                    count += 1
                    if count >= max_docs:
                        return
        finally:
            close_iterator(row_iter)
    finally:
        del ds
        gc.collect()


def mixed_bilingual_stream(seed: int, total_docs: int) -> Iterator[str]:
    rng = random.Random(seed)
    sources: List[Dict[str, Any]] = []
    try:
        # Try FineWeb-2 FR + FineWeb-Edu EN + OASST2 conversational; fallback to Wikipedia if needed
        for spec, lang, weight in [
            ("fineweb_fr", "fr", 0.42),
            ("fineweb_en", "en", 0.42),
            ("oasst2", "multi", 0.16),
        ]:
            it = None
            try:
                it = stream_dataset_texts(spec, lang, max_docs=total_docs)
                first = next(it)
                sources.append({"spec": spec, "weight": weight, "it": it, "buf": first})
                print(f"[data] Connected stream: {spec}", flush=True)
            except Exception as e:
                close_iterator(it)
                print(f"[data] Fallback needed for {spec}: {e}", flush=True)
                fallback = "wiki_fr" if lang == "fr" else "wiki_en"
                fb_it = None
                try:
                    fb_it = stream_dataset_texts(fallback, lang, max_docs=total_docs)
                    first = next(fb_it)
                    sources.append({"spec": fallback, "weight": weight, "it": fb_it, "buf": first})
                    print(f"[data] Connected fallback stream: {fallback}", flush=True)
                except Exception as e2:
                    close_iterator(fb_it)
                    print(f"[data] Failed fallback {fallback}: {e2}", flush=True)

        if not sources:
            raise RuntimeError("No training data sources could be opened!")

        weights = [s["weight"] for s in sources]
        fr_buf: List[str] = []
        en_buf: List[str] = []

        yielded = 0
        while yielded < total_docs and sources:
            idx = rng.choices(range(len(sources)), weights=weights, k=1)[0]
            src = sources[idx]
            if src["buf"] is not None:
                raw = src["buf"]
                src["buf"] = None
            else:
                try:
                    raw = next(src["it"])
                except StopIteration:
                    popped = sources.pop(idx)
                    close_iterator(popped["it"])
                    weights.pop(idx)
                    continue

            # Take a short natural chunk (1-3 paragraphs) for mobile-like sequence diversity
            paras = [p.strip() for p in raw.split("\n") if len(p.strip()) > 25]
            if not paras:
                continue
            chunk = "\n".join(paras[: rng.randint(1, 3)])[:1400]
            chunk = normalize_text(chunk, rng)
            if not chunk:
                continue

            if "fr" in src["spec"]:
                if len(fr_buf) < 256:
                    fr_buf.append(chunk[:280])
                else:
                    fr_buf[rng.randrange(len(fr_buf))] = chunk[:280]
            elif "en" in src["spec"]:
                if len(en_buf) < 256:
                    en_buf.append(chunk[:280])
                else:
                    en_buf[rng.randrange(len(en_buf))] = chunk[:280]

            # 12% synthetic bilingual code-switching sequences so FR<->EN transitions have smooth perplexity
            if rng.random() < 0.12 and fr_buf and en_buf:
                s_fr = fr_buf[rng.randrange(len(fr_buf))].split(".")[0].strip()
                s_en = en_buf[rng.randrange(len(en_buf))].split(".")[0].strip()
                tech = CODE_SWITCH_TECH_PHRASES[rng.randrange(len(CODE_SWITCH_TECH_PHRASES))]
                if rng.random() < 0.5:
                    yield f"{s_fr}. {s_en}. {tech}."
                else:
                    yield f"{s_en}. {s_fr}. {tech}."
                yielded += 1
                continue

            yield chunk
            yielded += 1
    finally:
        while sources:
            src = sources.pop()
            close_iterator(src.get("it"))
        gc.collect()


def load_or_train_tokenizer(
    tok_dir: Path,
    vocab_size: int,
    sample_docs: int,
    seed: int,
    existing_tokenizer_dir: Optional[Path] = None,
) -> Tuple[PreTrainedTokenizerFast, Path]:
    if existing_tokenizer_dir is not None:
        src_tok = existing_tokenizer_dir / "tokenizer.json"
        if not src_tok.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in --tokenizer-dir {existing_tokenizer_dir}")
        hf_tok = PreTrainedTokenizerFast.from_pretrained(str(existing_tokenizer_dir))
        tok_dir.mkdir(parents=True, exist_ok=True)
        if tok_dir.resolve() != existing_tokenizer_dir.resolve():
            hf_tok.save_pretrained(str(tok_dir))
            shutil.copy2(src_tok, tok_dir / "tokenizer.json")
        return hf_tok, tok_dir / "tokenizer.json"

    tok_path = tok_dir / "tokenizer.json"
    if tok_path.exists():
        print(f"[tokenizer] Reusing existing tokenizer at {tok_path}", flush=True)
        return (
            PreTrainedTokenizerFast(
                tokenizer_file=str(tok_path),
                bos_token="<s>",
                eos_token="</s>",
                unk_token="<unk>",
                pad_token="<pad>",
            ),
            tok_path,
        )

    print(f"[tokenizer] Training ByteLevel BPE tokenizer (vocab={vocab_size}) on {sample_docs} docs...", flush=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=3,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def batch_iter() -> Iterator[List[str]]:
        buf: List[str] = []
        stream = mixed_bilingual_stream(seed=seed + 101, total_docs=sample_docs)
        try:
            for doc in stream:
                buf.append(doc)
                if len(buf) >= 256:
                    yield buf
                    buf = []
            if buf:
                yield buf
        finally:
            close_iterator(stream, collect_gc=True)

    with contextlib.closing(batch_iter()) as b_it:
        tok.train_from_iterator(b_it, trainer=trainer)

    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        model_max_length=256,
    )
    hf_tok.save_pretrained(str(tok_dir))
    print(f"[tokenizer] Saved tokenizer (size={len(hf_tok)}) to {tok_dir}", flush=True)
    return hf_tok, tok_path


def token_batch_generator(
    tokenizer: PreTrainedTokenizerFast,
    seq_len: int,
    batch_size: int,
    seed: int,
    total_tokens: int,
) -> Iterator[torch.Tensor]:
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    buf: List[int] = []
    emitted = 0
    stream = mixed_bilingual_stream(seed=seed, total_docs=5_000_000)

    needed = batch_size * (seq_len + 1)
    try:
        while emitted < total_tokens:
            while len(buf) < needed:
                try:
                    doc = next(stream)
                except StopIteration:
                    close_iterator(stream)
                    stream = mixed_bilingual_stream(seed=seed + emitted, total_docs=5_000_000)
                    doc = next(stream)
                ids = tokenizer.encode(doc, add_special_tokens=False)
                if ids:
                    buf.append(bos_id)
                    buf.extend(ids)
                    buf.append(eos_id)
            chunk = buf[:needed]
            del buf[:needed]
            t = torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len + 1)
            emitted += batch_size * seq_len
            yield t
    finally:
        close_iterator(stream, collect_gc=True)


# ---------------------------------------------------------------------------
# Versioned Document-Aware Pretokenized Binary Shards (--shard-dir)
# ---------------------------------------------------------------------------


def _write_binary_shard(
    bin_path: Path,
    idx_path: Path,
    token_chunks: Sequence[np.ndarray],
    doc_records: Sequence[Dict[str, Any]],
    dtype_bytes: int,
) -> Dict[str, Any]:
    np_dtype = np.uint16 if dtype_bytes == 2 else np.uint32
    if token_chunks:
        all_tokens = np.concatenate(token_chunks).astype(np_dtype, copy=False)
    else:
        all_tokens = np.zeros((0,), dtype=np_dtype)

    num_tokens = int(all_tokens.shape[0])
    num_docs = len(doc_records)
    header = SHARD_HEADER_STRUCT.pack(SHARD_MAGIC, 1, dtype_bytes, num_tokens, num_docs)

    tmp_bin = bin_path.parent / f".{bin_path.name}.tmp.{os.getpid()}"
    with tmp_bin.open("wb") as f:
        f.write(header)
        f.write(all_tokens.tobytes(order="C"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_bin, bin_path)

    doc_hashes_concat = "\n".join(r["doc_sha256"] for r in doc_records).encode("utf-8")
    doc_hashes_sha256 = sha256_bytes(doc_hashes_concat)

    idx_payload = {
        "format_version": SHARD_FORMAT_VERSION,
        "shard_file": bin_path.name,
        "num_tokens": num_tokens,
        "num_docs": num_docs,
        "dtype_bytes": dtype_bytes,
        "doc_hashes_sha256": doc_hashes_sha256,
        "documents": list(doc_records),
    }
    tmp_idx = idx_path.parent / f".{idx_path.name}.tmp.{os.getpid()}"
    tmp_idx.write_text(json.dumps(idx_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fsync_file(tmp_idx)
    os.replace(tmp_idx, idx_path)

    return {
        "file": bin_path.name,
        "index_file": idx_path.name,
        "sha256": sha256_file(bin_path),
        "index_sha256": sha256_file(idx_path),
        "doc_hashes_sha256": doc_hashes_sha256,
        "num_tokens": num_tokens,
        "num_docs": num_docs,
        "dtype_bytes": dtype_bytes,
    }


def read_binary_shard_tokens(bin_path: Path) -> Tuple[np.ndarray, Dict[str, int]]:
    raw = bin_path.read_bytes()
    if len(raw) < SHARD_HEADER_STRUCT.size:
        raise ValueError(f"Corrupt shard (too short): {bin_path}")
    magic, ver, dtype_bytes, num_tokens, num_docs = SHARD_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SHARD_MAGIC or ver != 1:
        raise ValueError(f"Unsupported shard header in {bin_path}: magic={magic!r} ver={ver}")
    np_dtype = np.dtype("<u2") if dtype_bytes == 2 else np.dtype("<u4")
    expected_bytes = SHARD_HEADER_STRUCT.size + num_tokens * dtype_bytes
    if len(raw) != expected_bytes:
        raise ValueError(f"Shard byte length mismatch in {bin_path}: expected {expected_bytes}, got {len(raw)}")
    arr = np.frombuffer(raw, dtype=np_dtype, offset=SHARD_HEADER_STRUCT.size).copy()
    return arr, {"version": ver, "dtype_bytes": dtype_bytes, "num_tokens": num_tokens, "num_docs": num_docs}


def build_document_shards(
    shard_dir: Path,
    tokenizer: PreTrainedTokenizerFast,
    tokenizer_json_path: Path,
    documents: Sequence[Tuple[str, str]],
    seed: int = 907,
    val_fraction: float = 0.05,
    max_tokens_per_shard: int = 8_000_000,
    code_switch_rate: float = 0.12,
    code_switch_phrases: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Build versioned document-aware pretokenized binary shards with strict zero train/val leakage.

    `documents` is a sequence of `(lang, raw_text)` pairs (`lang` in `{"fr", "en", "multi"}`).
    1. Canonical case-folded SHA-256 deduplicates every input document before split routing.
    2. Deterministic hash routing (`int(doc_hash[:8], 16) / 2**32 < val_fraction`) partitions
       base documents into disjoint `train` and `val` pools.
    3. Synthetic code-switching documents are constructed strictly WITHIN each split pool so no
       sentence or fragment ever crosses the train/val boundary.
    4. Asserts `len(train_doc_hashes & val_doc_hashes) == 0` and writes `manifest.json` + `SHA256SUMS`.
    """
    if not (0.0 < val_fraction < 0.5):
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")

    shard_dir.mkdir(parents=True, exist_ok=True)
    tok_sha = sha256_file(tokenizer_json_path)
    vocab_size = len(tokenizer)
    dtype_bytes = 2 if vocab_size <= 65535 else 4
    np_dtype = np.uint16 if dtype_bytes == 2 else np.uint32
    bos_id = int(tokenizer.bos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    rng = random.Random(seed)
    seen_canonical_hashes: set[str] = set()
    split_raw_docs: Dict[str, List[Tuple[str, str, str]]] = {"train": [], "val": []}

    for lang, raw_text in documents:
        canon = canonicalize_text(raw_text)
        if len(canon) < 16:
            continue
        chash = canonical_doc_hash(canon)
        if chash in seen_canonical_hashes:
            continue
        seen_canonical_hashes.add(chash)
        bucket = int(chash[:8], 16) / float(1 << 32)
        split = "val" if bucket < val_fraction else "train"
        normed = canon.lower() if rng.random() < 0.40 else canon
        exact_hash = sha256_bytes(normed.encode("utf-8"))
        split_raw_docs[split].append((lang, normed, exact_hash))

    # Fallback guarantee for tiny synthetic test corpora so neither split is ever empty
    if not split_raw_docs["val"] and len(split_raw_docs["train"]) >= 2:
        split_raw_docs["val"].append(split_raw_docs["train"].pop())
    if not split_raw_docs["train"] and len(split_raw_docs["val"]) >= 2:
        split_raw_docs["train"].append(split_raw_docs["val"].pop())

    if not split_raw_docs["train"] or not split_raw_docs["val"]:
        raise ValueError("Insufficient distinct documents to populate disjoint train and val splits")

    cs_phrases = list(code_switch_phrases) if code_switch_phrases is not None else list(CODE_SWITCH_TECH_PHRASES)
    # Partition code-switch templates disjointly by hash too so even templates don't cross train/val!
    split_cs_templates: Dict[str, List[str]] = {"train": [], "val": []}
    for p in cs_phrases:
        ph = canonical_doc_hash(p)
        target = "val" if (int(ph[:8], 16) % 5 == 0) else "train"
        split_cs_templates[target].append(p)
    if not split_cs_templates["val"] and len(split_cs_templates["train"]) >= 2:
        split_cs_templates["val"].append(split_cs_templates["train"].pop())

    final_split_docs: Dict[str, List[Tuple[str, str, str]]] = {"train": [], "val": []}
    split_canonical_sets: Dict[str, set[str]] = {"train": set(), "val": set()}

    for split in ("train", "val"):
        split_rng = random.Random(seed + (17 if split == "train" else 31))
        base_docs = list(split_raw_docs[split])
        split_rng.shuffle(base_docs)
        fr_pool: List[str] = []
        en_pool: List[str] = []
        templates = split_cs_templates[split]

        for lang, text, exact_hash in base_docs:
            ch = canonical_doc_hash(text)
            split_canonical_sets[split].add(ch)
            final_split_docs[split].append((lang, text, exact_hash))

            if lang == "fr":
                fr_pool.append(text[:280])
            elif lang == "en":
                en_pool.append(text[:280])

            if code_switch_rate > 0 and fr_pool and en_pool and templates and split_rng.random() < code_switch_rate:
                s_fr = fr_pool[split_rng.randrange(len(fr_pool))].split(".")[0].strip()
                s_en = en_pool[split_rng.randrange(len(en_pool))].split(".")[0].strip()
                tech = templates[split_rng.randrange(len(templates))]
                cs_text = f"{s_fr}. {s_en}. {tech}." if split_rng.random() < 0.5 else f"{s_en}. {s_fr}. {tech}."
                cs_canon = canonical_doc_hash(cs_text)
                if cs_canon not in split_canonical_sets[split]:
                    split_canonical_sets[split].add(cs_canon)
                    final_split_docs[split].append(("code_switch", cs_text, sha256_bytes(cs_text.encode("utf-8"))))

    overlap_canonical = split_canonical_sets["train"] & split_canonical_sets["val"]
    if overlap_canonical:
        raise AssertionError(f"Train/val leakage detected: {len(overlap_canonical)} overlapping doc hashes!")

    shards_meta: List[Dict[str, Any]] = []
    split_totals: Dict[str, Dict[str, int]] = {
        "train": {"num_docs": 0, "num_tokens": 0, "num_shards": 0},
        "val": {"num_docs": 0, "num_tokens": 0, "num_shards": 0},
    }
    lang_token_counts: Dict[str, Dict[str, int]] = {"train": {}, "val": {}}

    for split in ("train", "val"):
        shard_idx = 0
        cur_chunks: List[np.ndarray] = []
        cur_records: List[Dict[str, Any]] = []
        cur_tokens = 0

        for lang, text, doc_sha in final_split_docs[split]:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            framed = np.empty((len(ids) + 2,), dtype=np_dtype)
            framed[0] = bos_id
            framed[1:-1] = np.asarray(ids, dtype=np_dtype)
            framed[-1] = eos_id
            doc_len = int(framed.shape[0])

            if cur_tokens > 0 and cur_tokens + doc_len > max_tokens_per_shard:
                bin_path = shard_dir / f"{split}_shard_{shard_idx:04d}.bin"
                idx_path = shard_dir / f"{split}_shard_{shard_idx:04d}.idx.json"
                meta = _write_binary_shard(bin_path, idx_path, cur_chunks, cur_records, dtype_bytes)
                meta["split"] = split
                shards_meta.append(meta)
                split_totals[split]["num_shards"] += 1
                shard_idx += 1
                cur_chunks = []
                cur_records = []
                cur_tokens = 0

            cur_records.append(
                {
                    "doc_sha256": doc_sha,
                    "canonical_sha256": canonical_doc_hash(text),
                    "lang": lang,
                    "token_offset": cur_tokens,
                    "token_length": doc_len,
                }
            )
            cur_chunks.append(framed)
            cur_tokens += doc_len
            split_totals[split]["num_docs"] += 1
            split_totals[split]["num_tokens"] += doc_len
            lang_token_counts[split][lang] = lang_token_counts[split].get(lang, 0) + doc_len

        if cur_chunks:
            bin_path = shard_dir / f"{split}_shard_{shard_idx:04d}.bin"
            idx_path = shard_dir / f"{split}_shard_{shard_idx:04d}.idx.json"
            meta = _write_binary_shard(bin_path, idx_path, cur_chunks, cur_records, dtype_bytes)
            meta["split"] = split
            shards_meta.append(meta)
            split_totals[split]["num_shards"] += 1

    train_exact_hashes = {
        rec["doc_sha256"]
        for m in shards_meta
        if m["split"] == "train"
        for rec in json.loads((shard_dir / m["index_file"]).read_text(encoding="utf-8"))["documents"]
    }
    val_exact_hashes = {
        rec["doc_sha256"]
        for m in shards_meta
        if m["split"] == "val"
        for rec in json.loads((shard_dir / m["index_file"]).read_text(encoding="utf-8"))["documents"]
    }
    assert len(train_exact_hashes & val_exact_hashes) == 0, "Exact doc_sha256 overlap between train and val!"

    manifest = {
        "format_version": SHARD_FORMAT_VERSION,
        "seed": seed,
        "val_fraction": val_fraction,
        "tokenizer_sha256": tok_sha,
        "vocab_size": vocab_size,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "dtype_bytes": dtype_bytes,
        "leakage_audit": {
            "train_unique_docs": len(train_exact_hashes),
            "val_unique_docs": len(val_exact_hashes),
            "exact_hash_overlap_count": len(train_exact_hashes & val_exact_hashes),
            "canonical_hash_overlap_count": len(overlap_canonical),
            "zero_leakage_verified": True,
        },
        "splits": split_totals,
        "language_token_counts": lang_token_counts,
        "shards": shards_meta,
    }

    manifest_path = shard_dir / "manifest.json"
    tmp_manifest = shard_dir / f".manifest.json.tmp.{os.getpid()}"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fsync_file(tmp_manifest)
    os.replace(tmp_manifest, manifest_path)

    sums_lines = [f"{sha256_file(manifest_path)}  manifest.json"]
    for m in shards_meta:
        sums_lines.append(f"{m['sha256']}  {m['file']}")
        sums_lines.append(f"{m['index_sha256']}  {m['index_file']}")
    sums_path = shard_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    fsync_file(sums_path)
    fsync_dir(shard_dir)
    return manifest


def verify_shard_dir(shard_dir: Path, expected_tokenizer_sha256: Optional[str] = None) -> Dict[str, Any]:
    manifest_path = shard_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing shard manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != SHARD_FORMAT_VERSION:
        raise ValueError(f"Unsupported shard format version: {manifest.get('format_version')}")
    if expected_tokenizer_sha256 and manifest["tokenizer_sha256"] != expected_tokenizer_sha256:
        raise ValueError(
            f"Shard tokenizer SHA-256 mismatch: shard has {manifest['tokenizer_sha256']}, "
            f"expected {expected_tokenizer_sha256}"
        )
    if not manifest.get("leakage_audit", {}).get("zero_leakage_verified"):
        raise ValueError("Shard manifest failed zero_leakage_verified gate")

    for m in manifest["shards"]:
        bp = shard_dir / m["file"]
        if sha256_file(bp) != m["sha256"]:
            raise ValueError(f"Shard digest mismatch for {bp}")
    return manifest


class ShardBatchLoader:
    """
    Deterministic, seekable binary shard batch loader with exact cursor serialization.
    """

    def __init__(
        self,
        shard_dir: Path,
        split: str,
        seq_len: int,
        batch_size: int,
        expected_tokenizer_sha256: Optional[str] = None,
    ):
        self.shard_dir = shard_dir
        self.split = split
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.manifest_path = shard_dir / "manifest.json"
        self.manifest = verify_shard_dir(shard_dir, expected_tokenizer_sha256=expected_tokenizer_sha256)
        self.manifest_sha256 = sha256_file(self.manifest_path)

        split_shards = [m for m in self.manifest["shards"] if m["split"] == split]
        if not split_shards:
            raise ValueError(f"No '{split}' shards found in {shard_dir}")

        self.shard_files = [m["file"] for m in split_shards]
        self.arrays: List[np.ndarray] = []
        for m in split_shards:
            arr, hdr = read_binary_shard_tokens(shard_dir / m["file"])
            if hdr["num_tokens"] != m["num_tokens"]:
                raise ValueError(f"Token count mismatch in {m['file']}")
            self.arrays.append(arr)

        self.total_split_tokens = sum(int(a.shape[0]) for a in self.arrays)
        if self.total_split_tokens < 2:
            raise ValueError(f"Split '{split}' in {shard_dir} has too few tokens ({self.total_split_tokens})")

        self.shard_idx = 0
        self.token_offset = 0
        self.epoch = 0
        self.batches_emitted = 0
        self.tokens_emitted = 0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format_version": SHARD_FORMAT_VERSION,
            "manifest_sha256": self.manifest_sha256,
            "split": self.split,
            "seq_len": self.seq_len,
            "batch_size": self.batch_size,
            "shard_idx": self.shard_idx,
            "token_offset": self.token_offset,
            "epoch": self.epoch,
            "batches_emitted": self.batches_emitted,
            "tokens_emitted": self.tokens_emitted,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state.get("manifest_sha256") != self.manifest_sha256:
            raise ValueError(
                f"Shard manifest changed across resume: ckpt={state.get('manifest_sha256')} "
                f"current={self.manifest_sha256}"
            )
        if state.get("seq_len") != self.seq_len or state.get("batch_size") != self.batch_size:
            raise ValueError(
                f"Batch shape changed across resume: ckpt=({state.get('batch_size')}, {state.get('seq_len')}) "
                f"current=({self.batch_size}, {self.seq_len})"
            )
        self.shard_idx = int(state["shard_idx"])
        self.token_offset = int(state["token_offset"])
        self.epoch = int(state["epoch"])
        self.batches_emitted = int(state["batches_emitted"])
        self.tokens_emitted = int(state["tokens_emitted"])

    def next_batch(self) -> torch.Tensor:
        needed = self.batch_size * (self.seq_len + 1)
        out = np.empty((needed,), dtype=np.int64)
        filled = 0
        while filled < needed:
            cur_arr = self.arrays[self.shard_idx]
            avail = int(cur_arr.shape[0]) - self.token_offset
            if avail <= 0:
                self.shard_idx += 1
                self.token_offset = 0
                if self.shard_idx >= len(self.arrays):
                    self.shard_idx = 0
                    self.epoch += 1
                continue
            take = min(needed - filled, avail)
            out[filled : filled + take] = cur_arr[self.token_offset : self.token_offset + take]
            self.token_offset += take
            filled += take
            if self.token_offset >= int(cur_arr.shape[0]):
                self.shard_idx += 1
                self.token_offset = 0
                if self.shard_idx >= len(self.arrays):
                    self.shard_idx = 0
                    self.epoch += 1

        self.batches_emitted += 1
        self.tokens_emitted += self.batch_size * self.seq_len
        return torch.from_numpy(out).view(self.batch_size, self.seq_len + 1)

    def __iter__(self) -> "ShardBatchLoader":
        return self

    def __next__(self) -> torch.Tensor:
        return self.next_batch()

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# RNG State Preservation & Atomic Checkpoint Save / Resume
# ---------------------------------------------------------------------------


def capture_rng_states() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_states(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda_all") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


@contextlib.contextmanager
def preserve_rng_states() -> Iterator[None]:
    """Isolate evaluation/checkpoint hooks so they never perturb training RNG trajectories."""
    saved = capture_rng_states()
    try:
        yield
    finally:
        restore_rng_states(saved)


def save_atomic_checkpoint(
    ckpt_dir: Path,
    model: LlamaForCausalLM,
    tokenizer: PreTrainedTokenizerFast,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    running_loss: float,
    scheduler_config: Dict[str, Any],
    rng_states: Dict[str, Any],
    shard_cursor: Optional[Dict[str, Any]],
    metrics_log: List[Dict[str, Any]],
    step_trace: List[Dict[str, Any]],
    source_tokenizer_json: Optional[Path] = None,
) -> Path:
    """
    Atomically write a complete pretraining checkpoint via sibling temp directory + fsync + os.replace.
    """
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}_{int(time.time() * 1e6)}"
    tmp_dir = ckpt_dir.parent / f".{ckpt_dir.name}.tmp.{nonce}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        # 1. Save HF-compatible FP32 weights + tokenizer so checkpoint is also directly inspectable
        model.save_pretrained(str(tmp_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(tmp_dir))
        if source_tokenizer_json is not None and source_tokenizer_json.is_file():
            shutil.copy2(source_tokenizer_json, tmp_dir / "tokenizer.json")

        # 2. Save full trainer state (exact FP32 model state_dict, optimizer, RNGs, scheduler, shard cursor)
        trainer_payload = {
            "schema_version": CKPT_SCHEMA_VERSION,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "running_loss": float(running_loss),
            "scheduler_config": scheduler_config,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_states": rng_states,
            "shard_cursor": shard_cursor,
            "metrics_log": list(metrics_log),
            "step_trace": list(step_trace),
        }
        trainer_state_path = tmp_dir / "trainer_state.pt"
        torch.save(trainer_payload, trainer_state_path)

        manifest = {
            "schema_version": CKPT_SCHEMA_VERSION,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "has_shard_cursor": shard_cursor is not None,
            "files": {
                "model.safetensors": sha256_file(tmp_dir / "model.safetensors"),
                "trainer_state.pt": sha256_file(trainer_state_path),
            },
        }
        manifest_path = tmp_dir / "checkpoint_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        for f in tmp_dir.iterdir():
            if f.is_file():
                fsync_file(f)
        fsync_dir(tmp_dir)

        # POSIX atomic directory placement
        prev_dir: Optional[Path] = None
        if ckpt_dir.exists():
            if ckpt_dir.is_symlink() or ckpt_dir.is_file():
                ckpt_dir.unlink()
            else:
                prev_dir = ckpt_dir.parent / f".{ckpt_dir.name}.prev.{nonce}"
                os.replace(ckpt_dir, prev_dir)

        try:
            os.replace(tmp_dir, ckpt_dir)
        except Exception:
            if prev_dir is not None and prev_dir.exists() and not ckpt_dir.exists():
                os.replace(prev_dir, ckpt_dir)
            raise
        finally:
            if prev_dir is not None and prev_dir.exists():
                shutil.rmtree(prev_dir, ignore_errors=True)

        fsync_dir(ckpt_dir.parent)
        return ckpt_dir
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def load_atomic_checkpoint(ckpt_dir: Path) -> Dict[str, Any]:
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    trainer_state_path = ckpt_dir / "trainer_state.pt"
    if not manifest_path.is_file() or not trainer_state_path.is_file():
        raise FileNotFoundError(f"Incomplete or missing atomic pretraining checkpoint at {ckpt_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CKPT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema: {manifest.get('schema_version')}")

    for rel_name, expected_sha in manifest["files"].items():
        actual_sha = sha256_file(ckpt_dir / rel_name)
        if actual_sha != expected_sha:
            raise ValueError(f"Checkpoint file integrity failure for {rel_name}: {actual_sha} != {expected_sha}")

    return torch.load(trainer_state_path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_val_shards(
    model: LlamaForCausalLM,
    shard_dir: Path,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    max_batches: int = 32,
) -> Dict[str, float]:
    """Evaluate exact token-level cross-entropy loss and perplexity on held-out val shards."""
    was_training = model.training
    model.eval()
    loader = ShardBatchLoader(shard_dir=shard_dir, split="val", seq_len=seq_len, batch_size=batch_size)
    avail_batches = max(1, loader.total_split_tokens // (batch_size * (seq_len + 1)))
    n_batches = min(max_batches, avail_batches)

    total_nll = 0.0
    total_toks = 0
    for _ in range(n_batches):
        batch = loader.next_batch().to(device, non_blocking=True)
        x = batch[:, :-1]
        y = batch[:, 1:]
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16 if use_bf16 else torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(input_ids=x, use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_toks += int(y.numel())

    val_loss = total_nll / max(1, total_toks)
    val_ppl = math.exp(min(val_loss, 20.0))
    if was_training:
        model.train()
    return {"val_loss": val_loss, "val_ppl": val_ppl, "val_tokens": total_toks}


def evaluate_bilingual_sanity(model: LlamaForCausalLM, tok: PreTrainedTokenizerFast, device: torch.device) -> dict:
    """Quick contextual ranking test on realistic FR, EN, and franglais keyboard typos."""
    was_training = model.training
    model.eval()
    tests = [
        ("je trouve le clavier beaucoup plus ", ["agréable", "ageable", "agressif"]),
        ("j'ai déjà fini de ", ["manger", "manager", "mangé"]),
        ("c'est vraiment très ", ["bien", "bein", "bain"]),
        ("il était une fois dans un ", ["pays", "paye", "paya"]),
        ("on se voit demain matin pour le ", ["café", "cafe", "cage"]),
        ("I think this keyboard feels much ", ["better", "bettre", "butter"]),
        ("please send me the ", ["file", "fiel", "fill"]),
        ("we should ship the ", ["release", "relaese", "realise"]),
        ("j'ai push le fix sur ", ["github", "githbu", "git"]),
        ("le clavier est beaucoup plus ", ["smooth", "smoth", "smoot"]),
        ("don't forget to ", ["check", "chcek", "cheek"]),
        ("je suis allé à la ", ["maison", "maiosn", "mison"]),
    ]

    correct = 0
    details = []
    with torch.no_grad():
        for ctx, cands in tests:
            scores = []
            trimmed_ctx = ctx.rstrip(" ")
            ctx_ids = [tok.bos_token_id] + tok.encode(trimmed_ctx, add_special_tokens=False)
            for cand in cands:
                piece = (" " + cand) if trimmed_ctx else cand
                cand_ids = tok.encode(piece, add_special_tokens=False)
                full_ids = ctx_ids + cand_ids
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                logits = model(inp, use_cache=False).logits[0]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                start = len(ctx_ids) - 1
                lp = sum(log_probs[start + i, cand_ids[i]].item() for i in range(len(cand_ids)))
                scores.append((cand, lp))
            best = max(scores, key=lambda x: x[1])[0]
            ok = best == cands[0]
            correct += int(ok)
            details.append({"ctx": ctx, "best": best, "expected": cands[0], "ok": ok, "scores": scores})
    acc = correct / len(tests)
    if was_training:
        model.train()
    return {"accuracy": acc, "correct": correct, "total": len(tests), "details": details}


def export_to_gguf(hf_dir: Path, gguf_dir: Path, llama_cpp_dir: Path) -> None:
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_dir / "monolith-bilingual-fr-en-f16.gguf"
    q8_path = gguf_dir / "monolith-bilingual-fr-en-q8_0.gguf"
    q4_path = gguf_dir / "monolith-bilingual-fr-en-q4_k_m.gguf"

    conv_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quant_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"

    print(f"[gguf] Converting HF checkpoint {hf_dir} -> {f16_path}", flush=True)
    subprocess.run(
        [sys.executable, str(conv_script), str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
    print(f"[gguf] Quantizing -> Q8_0 ({q8_path})", flush=True)
    subprocess.run([str(quant_bin), str(f16_path), str(q8_path), "Q8_0"], check=True)
    print(f"[gguf] Quantizing -> Q4_K_M ({q4_path})", flush=True)
    subprocess.run([str(quant_bin), str(f16_path), str(q4_path), "Q4_K_M"], check=True)

    for p in (f16_path, q8_path, q4_path):
        print(f"[gguf] Ready: {p} ({p.stat().st_size / (1024*1024):.2f} MiB)", flush=True)


def _load_documents_from_jsonl(jsonl_path: Path) -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        lang = str(obj.get("lang", "multi"))
        txt = str(obj.get("text", "")).strip()
        if txt:
            docs.append((lang, txt))
    return docs


def _collect_documents_from_hf_streams(seed: int, max_docs: int) -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    per_spec = [
        ("fineweb_fr", "fr", max(1, int(max_docs * 0.42))),
        ("fineweb_en", "en", max(1, int(max_docs * 0.42))),
        ("oasst2", "multi", max(1, max_docs - 2 * int(max_docs * 0.42))),
    ]
    for spec, lang, quota in per_spec:
        it = None
        try:
            it = stream_dataset_texts(spec, lang, max_docs=quota)
            for raw in it:
                paras = [p.strip() for p in raw.split("\n") if len(p.strip()) > 25]
                if paras:
                    docs.append((lang, "\n".join(paras[:3])[:1400]))
        finally:
            close_iterator(it, collect_gc=True)
    rng = random.Random(seed)
    rng.shuffle(docs)
    return docs


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("work/monolith-lm"))
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Reuse an existing HF tokenizer directory")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--hidden-size", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--intermediate-size", type=int, default=1536)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--total-tokens", type=int, default=500_000_000)
    ap.add_argument("--max-steps", type=int, default=None, help="Optional step cap while keeping full cosine schedule")
    ap.add_argument("--tokenizer-docs", type=int, default=80_000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"], help="Override device selection")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile (default for deterministic runs)")
    ap.add_argument("--deterministic", action="store_true", help="Enable bit-identical deterministic algorithms")

    # C4 binary shards & atomic pretraining resume
    ap.add_argument("--shard-dir", type=Path, default=None, help="Directory of versioned document-aware binary shards")
    ap.add_argument("--shard-source-jsonl", type=Path, default=None, help="Build shards from JSONL if manifest missing")
    ap.add_argument("--shard-docs", type=int, default=40_000, help="Number of streamed docs if building shards online")
    ap.add_argument("--shard-val-fraction", type=float, default=0.05)
    ap.add_argument("--build-shards-only", action="store_true", help="Build/verify --shard-dir and exit cleanly")
    ap.add_argument(
        "--resume-ckpt",
        type=Path,
        default=None,
        help="Atomic pretraining checkpoint directory to resume from (if present) and save into",
    )

    # Backward-compatible fine-tuning / export flags
    ap.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Existing HF checkpoint directory to initialize weights and skip pretraining (for fine-tuning)",
    )
    ap.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Backward-compatible alias for --init-from (skips pretraining and runs fine-tuning directly)",
    )
    ap.add_argument("--llama-cpp-dir", type=Path, default=None)
    ap.add_argument("--export-gguf", action="store_true", help="Export GGUF if --llama-cpp-dir is available")
    ap.add_argument("--personal-jsonl", type=Path, default=None, help="Optional personal_finetune.jsonl for adaptation")
    ap.add_argument("--personal-epochs", type=int, default=3)
    ap.add_argument("--personal-lr", type=float, default=5e-5)
    args = ap.parse_args(argv)

    seed_everything(args.seed, deterministic=args.deterministic)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(
        f"[init] device={device} bf16={use_bf16} "
        f"cuda_name={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = args.out_dir / "tokenizer"
    hf_dir = args.out_dir / "hf_final"
    gguf_dir = args.out_dir / "gguf"

    if args.build_shards_only:
        if args.shard_dir is None:
            raise ValueError("--build-shards-only requires --shard-dir")
        tokenizer, tok_json = load_or_train_tokenizer(
            tok_dir, args.vocab_size, args.tokenizer_docs, args.seed, existing_tokenizer_dir=args.tokenizer_dir
        )
        if not (args.shard_dir / "manifest.json").is_file():
            if args.shard_source_jsonl is not None:
                docs = _load_documents_from_jsonl(args.shard_source_jsonl)
            else:
                docs = _collect_documents_from_hf_streams(args.seed, args.shard_docs)
            manifest = build_document_shards(
                shard_dir=args.shard_dir,
                tokenizer=tokenizer,
                tokenizer_json_path=tok_json,
                documents=docs,
                seed=args.seed,
                val_fraction=args.shard_val_fraction,
            )
            print(
                f"[shards] Built {args.shard_dir}: train_tokens={manifest['splits']['train']['num_tokens']:,} "
                f"val_tokens={manifest['splits']['val']['num_tokens']:,}",
                flush=True,
            )
        else:
            manifest = verify_shard_dir(args.shard_dir, expected_tokenizer_sha256=sha256_file(tok_json))
            print(f"[shards] Verified existing {args.shard_dir}", flush=True)
        return 0

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    total_steps = 0
    tokens_seen = 0
    metrics_log: List[Dict[str, Any]] = []
    step_trace: List[Dict[str, Any]] = []

    ft_init_dir = args.init_from or args.resume_from
    resuming_pretrain = (
        args.resume_ckpt is not None
        and (args.resume_ckpt / "checkpoint_manifest.json").is_file()
        and (args.resume_ckpt / "trainer_state.pt").is_file()
    )

    if ft_init_dir and ft_init_dir.is_dir() and not resuming_pretrain:
        print(f"[init-from] Loading base HF checkpoint from {ft_init_dir} (skipping pretraining)...", flush=True)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(ft_init_dir))
        model = LlamaForCausalLM.from_pretrained(str(ft_init_dir)).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] Loaded Monolith Bilingual FR/EN Llama: {n_params / 1e6:.2f}M params", flush=True)
    else:
        if resuming_pretrain:
            assert args.resume_ckpt is not None
            ckpt_state = load_atomic_checkpoint(args.resume_ckpt)
            tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.resume_ckpt))
            tok_json = args.resume_ckpt / "tokenizer.json"
            if not tok_json.is_file() and args.tokenizer_dir is not None:
                tok_json = args.tokenizer_dir / "tokenizer.json"
            cfg = LlamaConfig.from_pretrained(str(args.resume_ckpt))
            model = LlamaForCausalLM(cfg).to(device)
            model.load_state_dict(ckpt_state["model_state_dict"])
            n_params = sum(p.numel() for p in model.parameters())
            print(
                f"[resume-ckpt] Loaded atomic checkpoint from {args.resume_ckpt} at step={ckpt_state['step']} "
                f"tokens_seen={ckpt_state['tokens_seen']:,}",
                flush=True,
            )
        else:
            ckpt_state = None
            tokenizer, tok_json = load_or_train_tokenizer(
                tok_dir, args.vocab_size, args.tokenizer_docs, args.seed, existing_tokenizer_dir=args.tokenizer_dir
            )
            # Re-seed right before model weight initialization so tokenizer caching never alters init weights
            seed_everything(args.seed, deterministic=args.deterministic)
            config = LlamaConfig(
                vocab_size=len(tokenizer),
                hidden_size=args.hidden_size,
                intermediate_size=args.intermediate_size,
                num_hidden_layers=args.layers,
                num_attention_heads=args.heads,
                num_key_value_heads=args.kv_heads,
                max_position_embeddings=args.seq_len,
                rms_norm_eps=1e-5,
                rope_theta=10000.0,
                tie_word_embeddings=True,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                attention_bias=False,
                mlp_bias=False,
            )
            model = LlamaForCausalLM(config).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            print(f"[model] Monolith Bilingual FR/EN Llama: {n_params / 1e6:.2f}M params", flush=True)

        if args.shard_dir is not None and not (args.shard_dir / "manifest.json").is_file():
            with preserve_rng_states():
                if args.shard_source_jsonl is not None:
                    docs = _load_documents_from_jsonl(args.shard_source_jsonl)
                else:
                    docs = _collect_documents_from_hf_streams(args.seed, args.shard_docs)
                build_document_shards(
                    shard_dir=args.shard_dir,
                    tokenizer=tokenizer,
                    tokenizer_json_path=tok_json,
                    documents=docs,
                    seed=args.seed,
                    val_fraction=args.shard_val_fraction,
                )

        use_compile = bool(args.compile and not args.no_compile and not args.deterministic and device.type == "cuda")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = not args.deterministic
            torch.backends.cudnn.allow_tf32 = not args.deterministic
            if use_compile:
                try:
                    compiled_model: Any = torch.compile(model)
                except Exception as e:
                    print(f"[model] torch.compile skipped: {e}", flush=True)
                    compiled_model = model
            else:
                compiled_model = model
        else:
            compiled_model = model

        if ckpt_state is not None:
            sched_cfg = ckpt_state["scheduler_config"]
            total_steps = int(sched_cfg["total_steps"])
            warmup_steps = int(sched_cfg["warmup_steps"])
            base_lr = float(sched_cfg["lr"])
            min_lr = float(sched_cfg["min_lr"])
            start_step = int(ckpt_state["step"]) + 1
            tokens_seen = int(ckpt_state["tokens_seen"])
            running_loss = float(ckpt_state.get("running_loss", 0.0))
            metrics_log = list(ckpt_state.get("metrics_log", []))
            step_trace = list(ckpt_state.get("step_trace", []))
        else:
            total_steps = max(1, args.total_tokens // tokens_per_step)
            warmup_steps = args.warmup_steps
            base_lr = args.lr
            min_lr = args.min_lr
            start_step = 1
            tokens_seen = 0
            running_loss = 0.0
            sched_cfg = {
                "lr": base_lr,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "total_steps": total_steps,
                "tokens_per_step": tokens_per_step,
                "grad_accum": args.grad_accum,
                "seq_len": args.seq_len,
                "batch_size": args.batch_size,
            }

        stop_step = min(total_steps, args.max_steps) if args.max_steps is not None else total_steps
        print(
            f"[train] total_tokens={args.total_tokens:,} tokens_per_step={tokens_per_step:,} "
            f"start_step={start_step} stop_step={stop_step} total_steps={total_steps:,}",
            flush=True,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            betas=(0.9, 0.95),
            weight_decay=0.1,
            fused=(device.type == "cuda"),
        )
        if ckpt_state is not None:
            optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])

        def get_lr(step_num: int) -> float:
            if step_num < warmup_steps:
                return base_lr * (step_num + 1) / max(1, warmup_steps)
            progress = min(1.0, (step_num - warmup_steps) / max(1, total_steps - warmup_steps))
            return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

        shard_loader: Optional[ShardBatchLoader] = None
        batch_iter: Optional[Iterator[torch.Tensor]] = None

        try:
            if args.shard_dir is not None:
                expected_tok_sha = sha256_file(tok_json) if tok_json.is_file() else None
                shard_loader = ShardBatchLoader(
                    shard_dir=args.shard_dir,
                    split="train",
                    seq_len=args.seq_len,
                    batch_size=args.batch_size,
                    expected_tokenizer_sha256=expected_tok_sha,
                )
                if ckpt_state is not None:
                    if ckpt_state.get("shard_cursor") is None:
                        raise ValueError("Resuming with --shard-dir requires shard_cursor in checkpoint")
                    shard_loader.load_state_dict(ckpt_state["shard_cursor"])
                batch_iter = shard_loader
            else:
                if ckpt_state is not None:
                    raise ValueError("Exact pretraining resume (--resume-ckpt) requires --shard-dir")
                batch_iter = token_batch_generator(
                    tokenizer, args.seq_len, args.batch_size, args.seed, args.total_tokens + tokens_per_step * 4
                )

            if ckpt_state is not None:
                restore_rng_states(ckpt_state["rng_states"])

            t0 = time.time()
            steps_this_session = 0
            log_every = max(1, args.log_every)

            model.train()
            for step in range(start_step, stop_step + 1):
                lr = get_lr(step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                batch_hasher = hashlib.sha256()

                for _ in range(args.grad_accum):
                    cpu_batch = next(batch_iter)
                    batch_hasher.update(cpu_batch.numpy().astype("<i8", copy=False).tobytes())
                    batch = cpu_batch.to(device, non_blocking=True)
                    x = batch[:, :-1]
                    y = batch[:, 1:]
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16 if use_bf16 else torch.float16,
                        enabled=(device.type == "cuda"),
                    ):
                        out = compiled_model(input_ids=x)
                        loss = (
                            F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), y.reshape(-1))
                            / args.grad_accum
                        )
                    loss.backward()
                    step_loss += float(loss.item())

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tokens_seen += tokens_per_step
                steps_this_session += 1
                running_loss += step_loss

                step_trace.append(
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "lr": lr,
                        "loss": step_loss,
                        "loss_hex": float(step_loss).hex(),
                        "batch_sha256": batch_hasher.hexdigest(),
                    }
                )

                if step % log_every == 0 or step == 1 or step == stop_step:
                    elapsed = time.time() - t0
                    tps = (steps_this_session * tokens_per_step) / max(elapsed, 1e-6)
                    denom = 1 if step == 1 else (step % log_every or log_every)
                    avg_loss = running_loss / denom
                    running_loss = 0.0
                    ppl = math.exp(min(avg_loss, 20.0))
                    eta_min = (total_steps - step) * tokens_per_step / max(tps, 1.0) / 60.0
                    print(
                        f"[step {step:>6}/{total_steps}] loss={avg_loss:.4f} ppl={ppl:.2f} lr={lr:.2e} "
                        f"tok/s={tps:,.0f} tokens={tokens_seen/1e6:.1f}M ETA={eta_min:.1f}m",
                        flush=True,
                    )

                if step % args.eval_every == 0 or step == total_steps:
                    with preserve_rng_states():
                        res = evaluate_bilingual_sanity(model, tokenizer, device)
                        eval_entry: Dict[str, Any] = {
                            "step": step,
                            "tokens": tokens_seen,
                            "sanity_acc": res["accuracy"],
                        }
                        if args.shard_dir is not None:
                            val_res = evaluate_val_shards(
                                model, args.shard_dir, args.seq_len, args.batch_size, device, use_bf16
                            )
                            eval_entry.update(val_res)
                            print(
                                f"[eval step={step}] val_loss={val_res['val_loss']:.4f} "
                                f"val_ppl={val_res['val_ppl']:.2f} "
                                f"sanity_acc={res['correct']}/{res['total']} ({res['accuracy']*100:.1f}%)",
                                flush=True,
                            )
                        else:
                            print(
                                f"[eval step={step}] sanity_acc={res['correct']}/{res['total']} "
                                f"({res['accuracy']*100:.1f}%)",
                                flush=True,
                            )
                        metrics_log.append(eval_entry)

                should_save_periodic = step % args.save_every == 0 and step < total_steps
                should_save_stop = args.resume_ckpt is not None and step == stop_step
                if should_save_periodic or should_save_stop:
                    live_rng = capture_rng_states()
                    cursor = shard_loader.state_dict() if shard_loader is not None else None
                    with preserve_rng_states():
                        if should_save_periodic:
                            step_ckpt = args.out_dir / f"ckpt_{step}"
                            save_atomic_checkpoint(
                                ckpt_dir=step_ckpt,
                                model=model,
                                tokenizer=tokenizer,
                                optimizer=optimizer,
                                step=step,
                                tokens_seen=tokens_seen,
                                running_loss=running_loss,
                                scheduler_config=sched_cfg,
                                rng_states=live_rng,
                                shard_cursor=cursor,
                                metrics_log=metrics_log,
                                step_trace=step_trace,
                                source_tokenizer_json=tok_json,
                            )
                            print(f"[ckpt] Saved atomic checkpoint {step_ckpt}", flush=True)
                        if args.resume_ckpt is not None and (should_save_periodic or should_save_stop):
                            save_atomic_checkpoint(
                                ckpt_dir=args.resume_ckpt,
                                model=model,
                                tokenizer=tokenizer,
                                optimizer=optimizer,
                                step=step,
                                tokens_seen=tokens_seen,
                                running_loss=running_loss,
                                scheduler_config=sched_cfg,
                                rng_states=live_rng,
                                shard_cursor=cursor,
                                metrics_log=metrics_log,
                                step_trace=step_trace,
                                source_tokenizer_json=tok_json,
                            )
                            print(f"[ckpt] Updated atomic resume checkpoint {args.resume_ckpt} (step={step})", flush=True)
        finally:
            close_iterator(batch_iter, collect_gc=True)
            batch_iter = None
            shard_loader = None

        trace_path = args.out_dir / "train_trace.jsonl"
        trace_path.write_text(
            "".join(json.dumps(row) + "\n" for row in step_trace),
            encoding="utf-8",
        )

        # If stopped early via --max-steps before total_steps, skip final FP16 export so full FP32 resume is clean
        if stop_step < total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            print(f"[pause] Stopped cleanly at step {stop_step}/{total_steps}; ready to resume.", flush=True)
            return 0

    if args.personal_jsonl and args.personal_jsonl.exists():
        raw_texts = []
        for line in args.personal_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                t = str(obj.get("text", "")).strip()
                if len(t) >= 4:
                    raw_texts.append(t)
            except Exception:
                continue
        if raw_texts:
            print(
                f"[personal-ft] Fine-tuning on {len(raw_texts)} personal samples "
                f"for {args.personal_epochs} epochs (lr={args.personal_lr})...",
                flush=True,
            )
            ft_opt = torch.optim.AdamW(model.parameters(), lr=args.personal_lr, betas=(0.9, 0.95), weight_decay=0.05)
            model.train()
            rng_ft = random.Random(args.seed + 999)
            for ep in range(1, args.personal_epochs + 1):
                rng_ft.shuffle(raw_texts)
                ep_loss = 0.0
                ep_steps = 0
                for i in range(0, len(raw_texts), 16):
                    batch_texts = raw_texts[i : i + 16]
                    enc = tokenizer(
                        batch_texts,
                        truncation=True,
                        max_length=args.seq_len,
                        padding=True,
                        return_tensors="pt",
                    )
                    ids = enc["input_ids"].to(device)
                    if ids.size(1) < 2:
                        continue
                    x_ft = ids[:, :-1]
                    y_ft = ids[:, 1:].clone()
                    y_ft[y_ft == tokenizer.pad_token_id] = -100
                    ft_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16 if use_bf16 else torch.float16,
                        enabled=(device.type == "cuda"),
                    ):
                        out_ft = model(input_ids=x_ft)
                        loss_ft = F.cross_entropy(
                            out_ft.logits.reshape(-1, out_ft.logits.size(-1)),
                            y_ft.reshape(-1),
                            ignore_index=-100,
                        )
                    loss_ft.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    ft_opt.step()
                    ep_loss += float(loss_ft.item())
                    ep_steps += 1
                print(f"[personal-ft] epoch {ep}/{args.personal_epochs} avg_loss={ep_loss / max(1, ep_steps):.4f}", flush=True)

    # Save exact FP32 final weights snapshot AND standard FP16 hf_final checkpoint
    fp32_final_path = args.out_dir / "final_fp32_state.pt"
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, fp32_final_path)

    hf_dir.mkdir(parents=True, exist_ok=True)
    model_fp16 = copy_state_to_fp16_model(model)
    model_fp16.save_pretrained(str(hf_dir), safe_serialization=True)
    del model_fp16
    tokenizer.save_pretrained(str(hf_dir))

    final_eval = evaluate_bilingual_sanity(model.to(torch.float32), tokenizer, device)
    summary_payload: Dict[str, Any] = {
        "params": n_params,
        "total_tokens": tokens_seen if tokens_seen > 0 else total_steps * tokens_per_step,
        "final_eval": final_eval,
        "history": metrics_log,
    }
    if args.shard_dir is not None and (args.shard_dir / "manifest.json").is_file():
        summary_payload["final_val"] = evaluate_val_shards(
            model, args.shard_dir, args.seq_len, args.batch_size, device, use_bf16
        )
    (args.out_dir / "eval_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[done] Saved final HF model to {hf_dir}. Final eval: {final_eval['correct']}/{final_eval['total']}", flush=True)

    llama_dir = args.llama_cpp_dir
    if llama_dir is None and args.export_gguf:
        default_llama = Path(__file__).resolve().parents[1] / "engine" / "third_party" / "llama.cpp"
        if default_llama.is_dir():
            llama_dir = default_llama
    if llama_dir and llama_dir.exists():
        export_to_gguf(hf_dir, gguf_dir, llama_dir)

    if device.type == "cuda":
        torch.cuda.synchronize()
    gc.collect()
    return 0


def copy_state_to_fp16_model(model: LlamaForCausalLM) -> LlamaForCausalLM:
    """Create a clean FP16 CPU copy for HF serialization without mutating the live FP32 model."""
    cfg = copy.deepcopy(model.config)
    m16 = LlamaForCausalLM(cfg).to(dtype=torch.float16, device="cpu")
    state16 = {k: v.detach().to(device="cpu", dtype=torch.float16) for k, v in model.state_dict().items()}
    m16.load_state_dict(state16)
    return m16


if __name__ == "__main__":
    raise SystemExit(main())
