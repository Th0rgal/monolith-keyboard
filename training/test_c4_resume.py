#!/usr/bin/env python3
"""
Checkpoint C4 tests for `training/train_bilingual_lm.py`:
  1. Reproduces the post-save unclosed HF/PyArrow streaming generator teardown bug
     (cause of `terminate called without an active exception` / late `_generate_tables`
     finalization during `Py_FinalizeEx`) and verifies clean exit (`rc == 0`, zero stderr)
     with deterministic stream closure.
  2. Verifies versioned document-aware binary shards (`--shard-dir`) pin document hashes
     and enforce zero train/val leakage (including case-folded duplicates and synthetic
     code-switching).
  3. Verifies continuous 20-step training vs stop-at-10 + atomic `--resume-ckpt` to 20
     produces bit-identical batch IDs, bit-identical step losses, and bit-identical final
     parameter tensors, exiting cleanly (`rc == 0`).
  4. Verifies backward-compatible `--init-from` / `--resume-from` fine-tuning path.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

TRAINING_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAINING_DIR.parent
TRAIN_SCRIPT = TRAINING_DIR / "train_bilingual_lm.py"
V2_HF_DIR = TRAINING_DIR / "runs" / "monolith-fr-en-34m-v2" / "hf_final"

sys.path.insert(0, str(TRAINING_DIR))
import train_bilingual_lm as tbl  # noqa: E402


def _make_synthetic_bilingual_corpus(path: Path, n_pairs: int = 160) -> None:
    rows = []
    for i in range(n_pairs):
        fr = (
            f"Document français numéro {i}: aujourd'hui nous testons la reprise atomique du clavier "
            f"bilingue sur mobile avec une latence très faible et une ponctuation soignée ({i * 17 + 3})."
        )
        en = (
            f"English document number {i}: deterministic token shard caching ensures zero train-val "
            f"leakage and exact cursor restoration across pretraining interruptions ({i * 29 + 7})."
        )
        rows.append({"lang": "fr", "text": fr})
        rows.append({"lang": "en", "text": en})
        # Deliberately inject exact and case-folded duplicates to test deduplication before split routing
        if i % 15 == 0:
            rows.append({"lang": "fr", "text": fr.upper()})
            rows.append({"lang": "en", "text": en.lower()})
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class TestC4ResumeAndTeardown(unittest.TestCase):
    def test_streaming_pyarrow_teardown_diagnosis_and_clean_exit(self) -> None:
        """
        Reproduce why unclosed HF streaming Parquet generators fail during interpreter teardown
        (late finalization of `Parquet._generate_tables` / Arrow `ParquetFragment` C++ threads,
        apache/arrow#45214) and prove `_iter_hf_streaming_dataset` + `close_iterator` exits
        cleanly with rc == 0 and empty stderr.
        """
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            parquet_files = []
            for k in range(3):
                pf = td_path / f"stream_{k}.parquet"
                table = pa.table(
                    {
                        "text": [
                            f"stream={k} row={i} " + ("clavier bilingue keyboard latency offline " * 12)
                            for i in range(512)
                        ]
                    }
                )
                pq.write_table(table, pf, row_group_size=64)
                parquet_files.append(str(pf))

            # 1) Unclosed streaming iterators left alive at interpreter shutdown (prior bug pattern)
            unclosed_code = (
                "from datasets import load_dataset\n"
                f"files = {parquet_files!r}\n"
                "iters = [iter(load_dataset('parquet', data_files=f, split='train', streaming=True)) for f in files]\n"
                "for it in iters:\n"
                "    next(it)\n"
                "# Deliberately exit main without closing iterators\n"
            )
            bad_proc = subprocess.run([sys.executable, "-c", unclosed_code], capture_output=True, text=True)
            # In PyArrow <=24 this aborts via SIGABRT (`terminate called without an active exception`);
            # in PyArrow >=25 `_generate_tables` raises ignored finalization exception at module teardown.
            self.assertTrue(
                bad_proc.returncode != 0 or "_generate_tables" in bad_proc.stderr,
                f"Expected teardown defect when streaming iterators are left unclosed; got rc={bad_proc.returncode}, stderr={bad_proc.stderr!r}",
            )

            # 2) Fixed lifecycle using train_bilingual_lm._iter_hf_streaming_dataset + close_iterator
            fixed_code = (
                f"import sys; sys.path.insert(0, {str(TRAINING_DIR)!r})\n"
                "from datasets import load_dataset\n"
                "import train_bilingual_lm as tbl\n"
                f"files = {parquet_files!r}\n"
                "iters = [tbl._iter_hf_streaming_dataset(load_dataset('parquet', data_files=f, split='train', streaming=True)) for f in files]\n"
                "try:\n"
                "    for it in iters:\n"
                "        row = next(it)\n"
                "        assert len(row['text']) > 20\n"
                "finally:\n"
                "    while iters:\n"
                "        tbl.close_iterator(iters.pop(), collect_gc=True)\n"
            )
            good_proc = subprocess.run([sys.executable, "-c", fixed_code], capture_output=True, text=True)
            self.assertEqual(good_proc.returncode, 0, msg=good_proc.stderr)
            self.assertNotIn("terminate called", good_proc.stderr)
            self.assertNotIn("Exception ignored", good_proc.stderr)
            self.assertEqual(good_proc.stderr.strip(), "")

    def test_versioned_shards_zero_leakage_and_doc_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corpus_jsonl = td_path / "corpus.jsonl"
            _make_synthetic_bilingual_corpus(corpus_jsonl, n_pairs=120)
            shard_dir = td_path / "shards"

            tok, tok_json = tbl.load_or_train_tokenizer(
                tok_dir=td_path / "tok",
                vocab_size=16384,
                sample_docs=100,
                seed=907,
                existing_tokenizer_dir=V2_HF_DIR,
            )
            docs = tbl._load_documents_from_jsonl(corpus_jsonl)
            manifest = tbl.build_document_shards(
                shard_dir=shard_dir,
                tokenizer=tok,
                tokenizer_json_path=tok_json,
                documents=docs,
                seed=907,
                val_fraction=0.15,
                max_tokens_per_shard=4096,
            )

            self.assertEqual(manifest["format_version"], tbl.SHARD_FORMAT_VERSION)
            self.assertTrue(manifest["leakage_audit"]["zero_leakage_verified"])
            self.assertEqual(manifest["leakage_audit"]["exact_hash_overlap_count"], 0)
            self.assertEqual(manifest["leakage_audit"]["canonical_hash_overlap_count"], 0)
            self.assertGreater(manifest["splits"]["train"]["num_shards"], 1)
            self.assertGreaterEqual(manifest["splits"]["val"]["num_shards"], 1)

            # Independently audit all index files for zero exact or canonical doc hash overlap
            train_canon, val_canon = set(), set()
            for s in manifest["shards"]:
                idx_data = json.loads((shard_dir / s["index_file"]).read_text(encoding="utf-8"))
                target = train_canon if s["split"] == "train" else val_canon
                for rec in idx_data["documents"]:
                    target.add(rec["canonical_sha256"])
            self.assertEqual(len(train_canon & val_canon), 0)

            # Verify SHA256SUMS inside shard_dir
            chk = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=shard_dir, capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, msg=chk.stderr + chk.stdout)

            # Reject mismatched tokenizer digest
            with self.assertRaises(ValueError):
                tbl.verify_shard_dir(shard_dir, expected_tokenizer_sha256="0" * 64)

    def test_continuous_20_vs_stop_10_resume_20_bit_identical(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corpus_jsonl = td_path / "corpus.jsonl"
            _make_synthetic_bilingual_corpus(corpus_jsonl, n_pairs=200)
            shard_dir = td_path / "shards"

            device = "cuda" if torch.cuda.is_available() else "cpu"
            seq_len = 32
            batch_size = 4
            grad_accum = 2
            tokens_per_step = seq_len * batch_size * grad_accum  # 256 tokens/step
            total_steps = 20
            total_tokens = total_steps * tokens_per_step  # 5,120 tokens

            # Step 0: pre-build deterministic shards once
            build_cmd = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--out-dir",
                str(td_path / "shard_build"),
                "--tokenizer-dir",
                str(V2_HF_DIR),
                "--shard-dir",
                str(shard_dir),
                "--shard-source-jsonl",
                str(corpus_jsonl),
                "--shard-val-fraction",
                "0.10",
                "--seed",
                "907",
                "--build-shards-only",
            ]
            p_build = subprocess.run(build_cmd, capture_output=True, text=True)
            self.assertEqual(p_build.returncode, 0, msg=p_build.stderr)

            common_args = [
                "--tokenizer-dir",
                str(V2_HF_DIR),
                "--shard-dir",
                str(shard_dir),
                "--hidden-size",
                "128",
                "--intermediate-size",
                "384",
                "--layers",
                "2",
                "--heads",
                "4",
                "--kv-heads",
                "2",
                "--seq-len",
                str(seq_len),
                "--batch-size",
                str(batch_size),
                "--grad-accum",
                str(grad_accum),
                "--total-tokens",
                str(total_tokens),
                "--warmup-steps",
                "4",
                "--lr",
                "6e-4",
                "--min-lr",
                "6e-5",
                "--eval-every",
                "10",
                "--save-every",
                "10",
                "--log-every",
                "5",
                "--seed",
                "907",
                "--device",
                device,
                "--no-compile",
                "--deterministic",
            ]

            # 1) Continuous 20-step run
            out_cont = td_path / "run_continuous"
            p_cont = subprocess.run(
                [sys.executable, str(TRAIN_SCRIPT), "--out-dir", str(out_cont), *common_args],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_cont.returncode, 0, msg=f"stdout:\n{p_cont.stdout}\nstderr:\n{p_cont.stderr}")
            self.assertNotIn("terminate called", p_cont.stderr)
            self.assertNotIn("Exception ignored", p_cont.stderr)

            # 2) Stop-at-10 run saving atomic resume checkpoint
            out_res = td_path / "run_resumed"
            ckpt_resume = out_res / "ckpt_atomic"
            p_part1 = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN_SCRIPT),
                    "--out-dir",
                    str(out_res),
                    "--resume-ckpt",
                    str(ckpt_resume),
                    "--max-steps",
                    "10",
                    *common_args,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_part1.returncode, 0, msg=f"stdout:\n{p_part1.stdout}\nstderr:\n{p_part1.stderr}")
            self.assertNotIn("terminate called", p_part1.stderr)
            self.assertTrue((ckpt_resume / "checkpoint_manifest.json").is_file())
            self.assertTrue((ckpt_resume / "trainer_state.pt").is_file())
            # Verify no leftover temporary directories after atomic rename
            leftovers = [p.name for p in out_res.iterdir() if ".tmp." in p.name or ".prev." in p.name]
            self.assertEqual(leftovers, [])

            # 3) Resume from step 10 -> 20
            p_part2 = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN_SCRIPT),
                    "--out-dir",
                    str(out_res),
                    "--resume-ckpt",
                    str(ckpt_resume),
                    *common_args,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_part2.returncode, 0, msg=f"stdout:\n{p_part2.stdout}\nstderr:\n{p_part2.stderr}")
            self.assertNotIn("terminate called", p_part2.stderr)
            self.assertNotIn("Exception ignored", p_part2.stderr)

            # Compare per-step traces across all 20 steps
            trace_cont = [
                json.loads(line) for line in (out_cont / "train_trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            trace_res = [
                json.loads(line) for line in (out_res / "train_trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(trace_cont), 20)
            self.assertEqual(len(trace_res), 20)

            for row_c, row_r in zip(trace_cont, trace_res):
                self.assertEqual(row_c["step"], row_r["step"])
                self.assertEqual(row_c["tokens_seen"], row_r["tokens_seen"])
                self.assertEqual(row_c["lr"], row_r["lr"])
                self.assertEqual(
                    row_c["batch_sha256"],
                    row_r["batch_sha256"],
                    f"Batch IDs diverged at step {row_c['step']}",
                )
                self.assertEqual(
                    row_c["loss_hex"],
                    row_r["loss_hex"],
                    f"Step loss diverged at step {row_c['step']}: {row_c['loss']} vs {row_r['loss']}",
                )

            # Compare final FP32 parameter tensors bit-for-bit AND final FP16 safetensors digest
            state_cont = torch.load(out_cont / "final_fp32_state.pt", map_location="cpu", weights_only=True)
            state_res = torch.load(out_res / "final_fp32_state.pt", map_location="cpu", weights_only=True)
            self.assertEqual(set(state_cont.keys()), set(state_res.keys()))
            for name in state_cont:
                self.assertTrue(
                    torch.equal(state_cont[name], state_res[name]),
                    f"Parameter tensor {name} is not bit-identical after resume!",
                )

            sha_cont = tbl.sha256_file(out_cont / "hf_final" / "model.safetensors")
            sha_res = tbl.sha256_file(out_res / "hf_final" / "model.safetensors")
            self.assertEqual(sha_cont, sha_res)

    def test_backward_compatible_init_from_and_resume_from_finetune(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            base_dir = td_path / "base_hf"
            tok, _ = tbl.load_or_train_tokenizer(
                tok_dir=td_path / "tok",
                vocab_size=16384,
                sample_docs=10,
                seed=42,
                existing_tokenizer_dir=V2_HF_DIR,
            )
            cfg = tbl.LlamaConfig(
                vocab_size=len(tok),
                hidden_size=64,
                intermediate_size=192,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=32,
                tie_word_embeddings=True,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
            )
            tbl.LlamaForCausalLM(cfg).to(torch.float16).save_pretrained(str(base_dir), safe_serialization=True)
            tok.save_pretrained(str(base_dir))

            personal_jsonl = td_path / "personal.jsonl"
            personal_jsonl.write_text(
                '{"text": "on merge le correctif demain matin"}\n'
                '{"text": "let us ship the offline keyboard build"}\n',
                encoding="utf-8",
            )

            for flag in ("--resume-from", "--init-from"):
                out_ft = td_path / f"ft_{flag.lstrip('-')}"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(TRAIN_SCRIPT),
                        "--out-dir",
                        str(out_ft),
                        flag,
                        str(base_dir),
                        "--personal-jsonl",
                        str(personal_jsonl),
                        "--personal-epochs",
                        "1",
                        "--seq-len",
                        "32",
                        "--device",
                        "cpu",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertTrue((out_ft / "hf_final" / "model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
