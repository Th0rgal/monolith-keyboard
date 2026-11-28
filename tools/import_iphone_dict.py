#!/usr/bin/env python3
"""
Extract personal vocabulary & text replacements from an iPhone / macOS iCloud export
into Monolith Keyboard's `personal_lexicon.tsv` format.

Supported inputs (pass one or more):
  --local-dict     Path to macOS/iOS LocalDictionary (~/Library/Spelling/LocalDictionary)
  --text-repl-db   Path to iOS/macOS TextReplacements.db (~/Library/KeyboardServices/TextReplacements.db)
  --plist          Path to GlobalPreferences / com.apple.HIToolbox / Keyboard plist
  --words-txt      Plain newline-separated list of custom words (e.g. exported notes/names)
  --out            Output TSV path (default: personal_lexicon.tsv)
"""

import argparse
import plistlib
import re
import sqlite3
from pathlib import Path
from typing import Set

WORD_RE = re.compile(r"^[a-zA-ZÀ-ÖØ-öø-ÿœŒæÆ][a-zA-Z0-9À-ÖØ-öø-ÿœŒæÆ'\-]{1,31}$")


def extract_from_local_dict(path: Path) -> Set[str]:
    words: Set[str] = set()
    if not path.exists():
        return words
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        w = line.strip()
        if WORD_RE.match(w):
            words.add(w)
    return words


def extract_from_text_repl_db(path: Path) -> Set[str]:
    words: Set[str] = set()
    if not path.exists():
        return words
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tbl in tables:
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()]
            target_cols = [c for c in cols if "PHRASE" in c.upper() or "SHORTCUT" in c.upper() or "WORD" in c.upper()]
            if not target_cols:
                continue
            for row in cur.execute(f"SELECT {', '.join(target_cols)} FROM {tbl}"):
                for val in row:
                    if isinstance(val, str):
                        for tok in re.split(r"\s+", val.strip()):
                            if WORD_RE.match(tok):
                                words.add(tok)
    finally:
        conn.close()
    return words


def extract_from_plist(path: Path) -> Set[str]:
    words: Set[str] = set()
    if not path.exists():
        return words
    with path.open("rb") as f:
        data = plistlib.load(f)

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("phrase", "replace", "with", "shortcut") and isinstance(v, str):
                    for tok in re.split(r"\s+", v.strip()):
                        if WORD_RE.match(tok):
                            words.add(tok)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dict", type=Path, default=None)
    ap.add_argument("--text-repl-db", type=Path, default=None)
    ap.add_argument("--plist", type=Path, default=None)
    ap.add_argument("--words-txt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("personal_lexicon.tsv"))
    args = ap.parse_args()

    vocab: Set[str] = set()
    if args.local_dict:
        vocab |= extract_from_local_dict(args.local_dict)
    if args.text_repl_db:
        vocab |= extract_from_text_repl_db(args.text_repl_db)
    if args.plist:
        vocab |= extract_from_plist(args.plist)
    if args.words_txt and args.words_txt.exists():
        for line in args.words_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            for tok in re.split(r"\s+", line.strip()):
                if WORD_RE.match(tok):
                    vocab.add(tok)

    sorted_words = sorted(vocab, key=lambda s: s.lower())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("# Monolith Keyboard personal vocabulary (imported from iPhone/macOS)\n")
        for w in sorted_words:
            f.write(f"{w}\tiphone\n")

    print(f"[iphone-import] Exported {len(sorted_words)} personal words -> {args.out}")
    print("Push to Razr with:")
    print(f"  adb push {args.out} /sdcard/Download/personal_lexicon.tsv")
    print("  adb shell su -c 'cp /sdcard/Download/personal_lexicon.tsv /data/data/md.th0rgal.monolithkeyboard/files/personal_lexicon.tsv && chmod 600 /data/data/md.th0rgal.monolithkeyboard/files/personal_lexicon.tsv'")


if __name__ == "__main__":
    main()
