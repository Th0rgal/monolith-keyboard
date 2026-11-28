#!/usr/bin/env python3
"""
Extract personal vocabulary & text replacements from an iPhone / macOS iCloud export
into Monolith Keyboard's `personal_lexicon.tsv` format.

Supported inputs (pass one or more):
  --iphone-backup  Path to an unencrypted iOS backup dir (contains Manifest.db) created via
                   `idevicebackup2 backup ./iphone-backup` (Linux/NixOS) or Finder/iTunes.
                   Automatically extracts `dynamic-text.dat`, `TextReplacements.db`, and
                   `UserDictionary.sqlite`.
  --dynamic-text   Direct path to iOS `Library/Keyboard/dynamic-text.dat`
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
# Matches UTF-8 letter/apostrophe runs inside Apple's binary dynamic-text.dat
DYN_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÖØ-öø-ÿœŒæÆ][a-zA-Z0-9À-ÖØ-öø-ÿœŒæÆ'\-]{2,31}")
DYN_NOISE = {
    "DynamicDictionary", "Apple", "NSKeyedArchiver", "bplist00", "com", "apple",
    "fr_FR", "en_US", "en_GB", "UTF", "NULL", "TRUE", "FALSE",
}


def extract_from_local_dict(path: Path) -> Set[str]:
    words: Set[str] = set()
    if not path.exists():
        return words
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        w = line.strip()
        if WORD_RE.match(w):
            words.add(w)
    return words


def extract_from_dynamic_text(path: Path) -> Set[str]:
    """Parse Apple's iOS `Library/Keyboard/dynamic-text.dat` (contains learned words as UTF-8/UTF-16 runs)."""
    words: Set[str] = set()
    if not path.exists():
        return words
    raw = path.read_bytes()

    # Decode both UTF-8 and UTF-16LE slices (iOS versions use UTF-8 null-terminated entries, some tables UTF-16)
    for text in (raw.decode("utf-8", errors="ignore"), raw.decode("utf-16-le", errors="ignore")):
        for chunk in re.split(r"[\x00-\x1f\x7f]+", text):
            chunk = chunk.strip()
            if not chunk or len(chunk) > 40:
                continue
            for m in DYN_TOKEN_RE.findall(chunk):
                if m in DYN_NOISE:
                    continue
                # Skip binary-looking all-caps gibberish or excessive digit mixes
                digits = sum(c.isdigit() for c in m)
                if digits > 2:
                    continue
                if WORD_RE.match(m):
                    words.add(m)
    return words


def extract_shortcuts_from_db(path: Path) -> dict[str, str]:
    shortcuts: dict[str, str] = {}
    if not path.exists():
        return shortcuts
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for tbl in tables:
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()]
            sc_col = next((c for c in cols if "SHORTCUT" in c.upper()), None)
            ph_col = next((c for c in cols if "PHRASE" in c.upper()), None)
            if not sc_col or not ph_col:
                continue
            for sc, ph in cur.execute(f"SELECT {sc_col}, {ph_col} FROM {tbl}"):
                if isinstance(sc, str) and isinstance(ph, str):
                    sc_s, ph_s = sc.strip(), ph.strip()
                    if sc_s and ph_s and "\t" not in sc_s and "\n" not in ph_s:
                        shortcuts[sc_s] = ph_s
    finally:
        conn.close()
    return shortcuts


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
            target_cols = [c for c in cols if any(k in c.upper() for k in ("PHRASE", "SHORTCUT", "WORD", "TOKEN"))]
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


def resolve_backup_file(backup_dir: Path, file_id: str) -> Path | None:
    # Modern iOS backups store blobs under <backup_dir>/<first2>/<fileID>, older directly at <backup_dir>/<fileID>
    p1 = backup_dir / file_id[:2] / file_id
    if p1.exists():
        return p1
    p2 = backup_dir / file_id
    if p2.exists():
        return p2
    return None


def extract_from_iphone_backup(backup_dir: Path) -> tuple[Set[str], dict[str, str]]:
    words: Set[str] = set()
    shortcuts: dict[str, str] = {}
    manifest = backup_dir / "Manifest.db"
    if not manifest.exists():
        # If user passed parent folder containing <UDID>/Manifest.db, auto-descend
        subs = [p for p in backup_dir.iterdir() if p.is_dir() and (p / "Manifest.db").exists()]
        if len(subs) == 1:
            backup_dir = subs[0]
            manifest = backup_dir / "Manifest.db"
        else:
            raise FileNotFoundError(
                f"Manifest.db not found in {backup_dir}. Ensure the backup is unencrypted and points to the UDID folder."
            )

    conn = sqlite3.connect(f"file:{manifest}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT fileID, domain, relativePath FROM Files
            WHERE relativePath LIKE '%Keyboard%dynamic-text.dat'
               OR relativePath LIKE '%TextReplacements.db'
               OR relativePath LIKE '%UserDictionary.sqlite'
               OR relativePath LIKE '%LocalDictionary'
            """
        ).fetchall()
    finally:
        conn.close()

    print(f"[iphone-import] Found {len(rows)} keyboard file(s) in {backup_dir.name}/Manifest.db")
    for file_id, domain, rel_path in rows:
        blob = resolve_backup_file(backup_dir, file_id)
        if not blob:
            continue
        before = len(words)
        if rel_path.endswith("dynamic-text.dat"):
            words |= extract_from_dynamic_text(blob)
        elif rel_path.endswith(".db") or rel_path.endswith(".sqlite"):
            words |= extract_from_text_repl_db(blob)
            shortcuts.update(extract_shortcuts_from_db(blob))
        else:
            words |= extract_from_local_dict(blob)
        print(f"  + {domain}:{rel_path} -> +{len(words) - before} words")
    return words, shortcuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iphone-backup", type=Path, default=None)
    ap.add_argument("--dynamic-text", type=Path, default=None)
    ap.add_argument("--local-dict", type=Path, default=None)
    ap.add_argument("--text-repl-db", type=Path, default=None)
    ap.add_argument("--plist", type=Path, default=None)
    ap.add_argument("--words-txt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("personal_lexicon.tsv"))
    ap.add_argument("--shortcuts-out", type=Path, default=Path("shortcuts.tsv"))
    args = ap.parse_args()

    vocab: Set[str] = set()
    shortcuts: dict[str, str] = {}
    if args.iphone_backup:
        bw, bs = extract_from_iphone_backup(args.iphone_backup)
        vocab |= bw
        shortcuts.update(bs)
    if args.dynamic_text:
        vocab |= extract_from_dynamic_text(args.dynamic_text)
    if args.local_dict:
        vocab |= extract_from_local_dict(args.local_dict)
    if args.text_repl_db:
        vocab |= extract_from_text_repl_db(args.text_repl_db)
        shortcuts.update(extract_shortcuts_from_db(args.text_repl_db))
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
    if shortcuts:
        args.shortcuts_out.parent.mkdir(parents=True, exist_ok=True)
        with args.shortcuts_out.open("w", encoding="utf-8") as f:
            f.write("# Monolith Keyboard personal text replacements (shortcut\\tphrase)\n")
            for k in sorted(shortcuts.keys(), key=str.lower):
                f.write(f"{k}\t{shortcuts[k]}\n")
        print(f"[iphone-import] Exported {len(shortcuts)} shortcuts -> {args.shortcuts_out}")
    print("Push to Razr with:")
    print(f"  adb push {args.out} /sdcard/Download/personal_lexicon.tsv")
    print("  adb shell su -c 'cp /sdcard/Download/personal_lexicon.tsv /data/data/md.th0rgal.monolithkeyboard/files/personal_lexicon.tsv && chmod 600 /data/data/md.th0rgal.monolithkeyboard/files/personal_lexicon.tsv'")


if __name__ == "__main__":
    main()
