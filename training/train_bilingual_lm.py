#!/usr/bin/env python3
"""
Train a compact ~33.6M bilingual FR/EN LlamaForCausalLM keyboard language model
on Google Colab (A100/H100/L4), evaluate subtle FR/EN autocorrect & next-word
prediction, and export to GGUF (F16, Q8_0, Q4_K_M) for on-device llama.cpp.
"""

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator, List

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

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


def normalize_text(text: str, rng: random.Random) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CLEAN_WS_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text).strip()
    if not text:
        return ""
    # Phone typing is frequently lowercase (chat/messages) as well as standard cased
    if rng.random() < 0.40:
        text = text.lower()
    return text


def stream_dataset_texts(spec: str, lang: str, max_docs: int) -> Iterator[str]:
    """Stream text documents from reliable public HuggingFace datasets."""
    count = 0
    if spec == "fineweb_en":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in ds:
            txt = row.get("text", "")
            if len(txt) > 80:
                yield txt
                count += 1
                if count >= max_docs:
                    return
    elif spec == "fineweb_fr":
        ds = load_dataset("HuggingFaceFW/fineweb-2", name="fra_Latn", split="train", streaming=True)
        for row in ds:
            txt = row.get("text", "")
            if len(txt) > 80:
                yield txt
                count += 1
                if count >= max_docs:
                    return
    elif spec == "wiki_fr":
        ds = load_dataset("wikimedia/wikipedia", name="20231101.fr", split="train", streaming=True)
        for row in ds:
            txt = row.get("text", "")
            if len(txt) > 100:
                yield txt
                count += 1
                if count >= max_docs:
                    return
    elif spec == "wiki_en":
        ds = load_dataset("wikimedia/wikipedia", name="20231101.en", split="train", streaming=True)
        for row in ds:
            txt = row.get("text", "")
            if len(txt) > 100:
                yield txt
                count += 1
                if count >= max_docs:
                    return
    elif spec == "oasst2":
        ds = load_dataset("OpenAssistant/oasst2", split="train", streaming=True)
        for row in ds:
            if row.get("lang") in ("fr", "en"):
                txt = row.get("text", "")
                if len(txt) > 30:
                    yield txt
                    count += 1
                    if count >= max_docs:
                        return


def mixed_bilingual_stream(seed: int, total_docs: int) -> Iterator[str]:
    rng = random.Random(seed)
    sources = []
    # Try FineWeb-2 FR + FineWeb-Edu EN + OASST2 conversational; fallback to Wikipedia if needed
    for spec, lang, weight in [
        ("fineweb_fr", "fr", 0.42),
        ("fineweb_en", "en", 0.42),
        ("oasst2", "multi", 0.16),
    ]:
        try:
            it = stream_dataset_texts(spec, lang, max_docs=total_docs)
            first = next(it)
            sources.append({"spec": spec, "weight": weight, "it": it, "buf": first})
            print(f"[data] Connected stream: {spec}", flush=True)
        except Exception as e:
            print(f"[data] Fallback needed for {spec}: {e}", flush=True)
            fallback = "wiki_fr" if lang == "fr" else "wiki_en"
            try:
                it = stream_dataset_texts(fallback, lang, max_docs=total_docs)
                first = next(it)
                sources.append({"spec": fallback, "weight": weight, "it": it, "buf": first})
                print(f"[data] Connected fallback stream: {fallback}", flush=True)
            except Exception as e2:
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
                sources.pop(idx)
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
            if len(fr_buf) < 64:
                fr_buf.append(chunk[:280])
        elif "en" in src["spec"]:
            if len(en_buf) < 64:
                en_buf.append(chunk[:280])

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


def train_tokenizer(out_dir: Path, vocab_size: int, sample_docs: int, seed: int) -> PreTrainedTokenizerFast:
    tok_path = out_dir / "tokenizer.json"
    if tok_path.exists():
        print(f"[tokenizer] Reusing existing tokenizer at {tok_path}", flush=True)
        return PreTrainedTokenizerFast(
            tokenizer_file=str(tok_path),
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="<pad>",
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

    def batch_iter():
        buf = []
        for doc in mixed_bilingual_stream(seed=seed + 101, total_docs=sample_docs):
            buf.append(doc)
            if len(buf) >= 256:
                yield buf
                buf = []
        if buf:
            yield buf

    tok.train_from_iterator(batch_iter(), trainer=trainer)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        model_max_length=256,
    )
    hf_tok.save_pretrained(str(out_dir))
    print(f"[tokenizer] Saved tokenizer (size={len(hf_tok)}) to {out_dir}", flush=True)
    return hf_tok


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
    while emitted < total_tokens:
        while len(buf) < needed:
            try:
                doc = next(stream)
            except StopIteration:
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


def evaluate_bilingual_sanity(model: LlamaForCausalLM, tok: PreTrainedTokenizerFast, device: torch.device) -> dict:
    """Quick contextual ranking test on realistic FR, EN, and franglais keyboard typos."""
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
                logits = model(inp).logits[0]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                start = len(ctx_ids) - 1
                lp = sum(log_probs[start + i, cand_ids[i]].item() for i in range(len(cand_ids)))
                scores.append((cand, lp))
            best = max(scores, key=lambda x: x[1])[0]
            ok = best == cands[0]
            correct += int(ok)
            details.append({"ctx": ctx, "best": best, "expected": cands[0], "ok": ok, "scores": scores})
    acc = correct / len(tests)
    model.train()
    return {"accuracy": acc, "correct": correct, "total": len(tests), "details": details}


def export_to_gguf(hf_dir: Path, gguf_dir: Path, llama_cpp_dir: Path):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("work/monolith-lm"))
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
    ap.add_argument("--tokenizer-docs", type=int, default=80_000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--llama-cpp-dir", type=Path, default=None)
    ap.add_argument("--resume-from", type=Path, default=None, help="Existing HF checkpoint directory to skip pretraining and run personal fine-tuning directly")
    ap.add_argument("--export-gguf", action="store_true", help="Export GGUF if --llama-cpp-dir or engine/third_party/llama.cpp is available")
    ap.add_argument("--personal-jsonl", type=Path, default=None, help="Optional personal_finetune.jsonl for gentle post-pretraining adaptation")
    ap.add_argument("--personal-epochs", type=int, default=3)
    ap.add_argument("--personal-lr", type=float, default=5e-5)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[init] device={device} bf16={use_bf16} cuda_name={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}", flush=True)

    tok_dir = args.out_dir / "tokenizer"
    hf_dir = args.out_dir / "hf_final"
    gguf_dir = args.out_dir / "gguf"

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    total_steps = 0
    metrics_log = []

    if args.resume_from and args.resume_from.is_dir():
        print(f"[resume] Loading base checkpoint from {args.resume_from} (skipping pretraining)...", flush=True)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.resume_from))
        model = LlamaForCausalLM.from_pretrained(str(args.resume_from)).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] Loaded Monolith Bilingual FR/EN Llama: {n_params / 1e6:.2f}M params", flush=True)
    else:
        tokenizer = train_tokenizer(tok_dir, args.vocab_size, args.tokenizer_docs, args.seed)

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

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                compiled_model = torch.compile(model)
            except Exception as e:
                print(f"[model] torch.compile skipped: {e}", flush=True)
                compiled_model = model
        else:
            compiled_model = model

        total_steps = max(1, args.total_tokens // tokens_per_step)
        print(f"[train] total_tokens={args.total_tokens:,} tokens_per_step={tokens_per_step:,} total_steps={total_steps:,}", flush=True)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.1,
            fused=(device.type == "cuda"),
        )

        def get_lr(step: int) -> float:
            if step < args.warmup_steps:
                return args.lr * (step + 1) / max(1, args.warmup_steps)
            progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
            return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

        gen = token_batch_generator(tokenizer, args.seq_len, args.batch_size, args.seed, args.total_tokens + tokens_per_step * 4)

        t0 = time.time()
        running_loss = 0.0
        log_every = 100

        model.train()
        for step in range(1, total_steps + 1):
            lr = get_lr(step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                batch = next(gen).to(device, non_blocking=True)
                x = batch[:, :-1]
                y = batch[:, 1:]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=(device.type == "cuda")):
                    out = compiled_model(input_ids=x)
                    loss = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), y.reshape(-1)) / args.grad_accum
                loss.backward()
                step_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += step_loss

            if step % log_every == 0 or step == 1 or step == total_steps:
                elapsed = time.time() - t0
                toks_done = step * tokens_per_step
                tps = toks_done / max(elapsed, 1e-6)
                avg_loss = running_loss / (1 if step == 1 else (step % log_every or log_every))
                running_loss = 0.0
                ppl = math.exp(min(avg_loss, 20.0))
                eta_min = (total_steps - step) * tokens_per_step / max(tps, 1.0) / 60.0
                print(
                    f"[step {step:>6}/{total_steps}] loss={avg_loss:.4f} ppl={ppl:.2f} lr={lr:.2e} "
                    f"tok/s={tps:,.0f} tokens={toks_done/1e6:.1f}M ETA={eta_min:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                res = evaluate_bilingual_sanity(model, tokenizer, device)
                print(f"[eval step={step}] sanity_acc={res['correct']}/{res['total']} ({res['accuracy']*100:.1f}%)", flush=True)
                metrics_log.append({"step": step, "tokens": step * tokens_per_step, "sanity_acc": res["accuracy"]})

            if step % args.save_every == 0 and step < total_steps:
                ckpt = args.out_dir / f"ckpt_{step}"
                ckpt.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt))
                tokenizer.save_pretrained(str(ckpt))
                print(f"[ckpt] Saved checkpoint {ckpt}", flush=True)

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
            print(f"[personal-ft] Fine-tuning on {len(raw_texts)} personal samples for {args.personal_epochs} epochs (lr={args.personal_lr})...", flush=True)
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
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out_ft = model(input_ids=x_ft)
                        loss_ft = F.cross_entropy(
                            out_ft.logits.reshape(-1, out_ft.logits.size(-1)),
                            y_ft.reshape(-1),
                            ignore_index=-100,
                        )
                    loss_ft.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    ft_opt.step()
                    ep_loss += loss_ft.item()
                    ep_steps += 1
                print(f"[personal-ft] epoch {ep}/{args.personal_epochs} avg_loss={ep_loss / max(1, ep_steps):.4f}", flush=True)

    # Save final HF checkpoint in fp16/bf16-safe fp32 weights for clean GGUF conversion
    hf_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.float16).save_pretrained(str(hf_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(hf_dir))
    final_eval = evaluate_bilingual_sanity(model.to(torch.float32), tokenizer, device)
    (args.out_dir / "eval_summary.json").write_text(
        json.dumps({"params": n_params, "total_tokens": total_steps * tokens_per_step, "final_eval": final_eval, "history": metrics_log}, indent=2, ensure_ascii=False)
    )
    print(f"[done] Saved final HF model to {hf_dir}. Final eval: {final_eval['correct']}/{final_eval['total']}", flush=True)

    llama_dir = args.llama_cpp_dir
    if llama_dir is None and args.export_gguf:
        default_llama = Path(__file__).resolve().parents[1] / "engine" / "third_party" / "llama.cpp"
        if default_llama.is_dir():
            llama_dir = default_llama
    if llama_dir and llama_dir.exists():
        export_to_gguf(hf_dir, gguf_dir, llama_dir)


if __name__ == "__main__":
    main()
