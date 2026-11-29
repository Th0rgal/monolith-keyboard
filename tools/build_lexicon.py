#!/usr/bin/env python3
"""
Build the compact binary bilingual FR + EN + Tech lexicon (monolith_lexicon.bin)
for Monolith Keyboard.

Binary format (little-endian, version 1):
  Header (16 bytes):
    magic: 4 bytes ("MLK1")
    version: u32 (1)
    entry_count: u32
    reserved: u32 (0)
  Entries sorted by (folded_ascii, -freq_score):
    folded_len: u8
    word_len: u8      (UTF-8 byte length)
    flags: u8         (bit0=FR, bit1=EN, bit2=PERSONAL, bit3=TECH, bit4=HAS_ACCENT_OR_APOS)
    reserved: u8
    log_freq: f32     (normalized negative log probability, higher = more common, range ~[-15, 0])
    folded_bytes[folded_len]
    word_bytes[word_len]
"""

import argparse
import math
import re
import struct
import unicodedata
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

FR_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/fr/fr_50k.txt"
EN_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt"

FLAG_FR = 1 << 0
FLAG_EN = 1 << 1
FLAG_PERSONAL = 1 << 2
FLAG_TECH = 1 << 3
FLAG_ACCENT_OR_APOS = 1 << 4

# Essential French contractions, elisions & accented words that frequency lists sometimes split
CURATED_FR = [
    ("c'est", 8_000_000), ("j'ai", 6_000_000), ("qu'il", 3_500_000), ("qu'elle", 2_000_000),
    ("qu'on", 2_500_000), ("d'un", 4_000_000), ("d'une", 3_500_000), ("l'on", 1_500_000),
    ("n'est", 4_500_000), ("n'ai", 1_800_000), ("n'a", 2_500_000), ("s'il", 2_000_000),
    ("s'est", 2_000_000), ("m'a", 1_800_000), ("t'as", 1_800_000), ("t'es", 1_500_000),
    ("j'en", 1_400_000), ("j'y", 1_100_000), ("j'suis", 600_000), ("j'vais", 500_000),
    ("aujourd'hui", 2_200_000), ("quelqu'un", 1_400_000), ("jusqu'à", 1_600_000),
    ("peut-être", 2_000_000), ("est-ce", 2_200_000), ("c'était", 2_500_000),
    ("j'avais", 1_500_000), ("j'étais", 1_500_000), ("qu'est-ce", 1_800_000),
    ("d'accord", 2_000_000), ("d'ailleurs", 1_300_000), ("d'abord", 1_400_000),
    ("l'écran", 900_000), ("l'app", 800_000), ("l'iphone", 700_000), ("l'autre", 1_200_000),
    ("l'heure", 1_400_000), ("l'idée", 1_100_000), ("déjà", 3_500_000), ("être", 4_500_000),
    ("était", 3_500_000), ("été", 3_500_000), ("très", 4_500_000), ("après", 2_800_000),
    ("agréable", 900_000), ("français", 2_200_000), ("française", 1_200_000),
    ("téléphone", 1_600_000), ("télémétrie", 500_000), ("données", 1_400_000),
    ("amélioration", 800_000), ("spécialement", 700_000), ("préfère", 1_000_000),
    ("problème", 1_800_000), ("système", 1_500_000), ("génial", 900_000), ("voilà", 2_000_000),
    ("ça", 6_500_000), ("là", 4_500_000), ("où", 3_500_000), ("à", 12_000_000),
    ("plutôt", 1_500_000), ("bientôt", 1_200_000), ("sûr", 1_800_000), ("biensûr", 300_000),
    ("coût", 800_000), ("goût", 700_000), ("août", 700_000), ("cœur", 900_000), ("sœur", 700_000),
    ("œuvre", 700_000), ("vœu", 400_000), ("œuf", 500_000), ("café", 1_300_000),
    ("réseau", 1_000_000), ("sécurité", 1_100_000), ("clavier", 1_100_000), ("écran", 1_200_000),
]

CURATED_EN = [
    ("don't", 7_000_000), ("it's", 6_500_000), ("I'm", 7_000_000), ("I've", 3_000_000),
    ("I'll", 3_000_000), ("I'd", 2_500_000), ("can't", 4_500_000), ("won't", 3_000_000),
    ("didn't", 3_500_000), ("doesn't", 3_200_000), ("isn't", 3_000_000), ("aren't", 2_000_000),
    ("wasn't", 2_500_000), ("weren't", 1_500_000), ("haven't", 2_200_000), ("hasn't", 1_800_000),
    ("wouldn't", 2_000_000), ("shouldn't", 1_800_000), ("couldn't", 2_200_000),
    ("that's", 5_000_000), ("there's", 3_500_000), ("we're", 3_000_000), ("you're", 4_000_000),
    ("they're", 3_000_000), ("what's", 3_000_000), ("let's", 3_000_000), ("who's", 1_800_000),
    ("he's", 3_000_000), ("she's", 2_500_000), ("we've", 1_800_000), ("you've", 2_000_000),
    ("they've", 1_500_000), ("we'll", 1_800_000), ("you'll", 1_800_000),
]

CURATED_TECH = [
    "github", "gitlab", "android", "iphone", "ios", "macos", "linux", "nixos", "nix",
    "hyprland", "wayland", "systemd", "kernel", "magisk", "zygisk", "lsposed", "adb",
    "ssh", "wireguard", "tailscale", "kotlin", "gradle", "cmake", "rust", "cargo",
    "python", "pytorch", "cuda", "colab", "gguf", "llama", "transformer", "lora",
    "quantization", "sqlite", "postgres", "pgvector", "docker", "kubernetes", "nginx",
    "lean", "mathlib", "ethereum", "starknet", "solidity", "verity", "maxwell",
    "paloma", "monolith", "sidesystem", "scribe", "murmure", "omarchnix", "orb",
    "motorola", "razr", "snapdragon", "qualcomm", "haptic", "taptic", "qwerty", "azerty",
    "autocorrect", "telemetry", "offline", "firewall", "iptables", "bitwarden", "restic",
    "backblaze", "remarkable", "airdrop", "telegram", "signal", "whatsapp", "gmail",
    "commit", "rebase", "merge", "branch", "push", "pull", "deploy", "build", "debug",
    "benchmark", "latency", "apk", "ndk", "jni", "api", "cli", "sdk", "gpu", "cpu", "npu",
    "vllm", "mlx", "onnx", "huggingface", "dataset", "tokenizer", "finetune", "checkpoint",
    "franglais", "screenshot", "trackpad", "hitbox", "hitboxes", "multitouch", "rollover",
]

VALID_WORD_RE = re.compile(r"^[a-zA-ZÀ-ÖØ-öø-ÿœŒæÆ'\-]+$")


def fold_ascii(word: str) -> str:
    w = word.lower().replace("œ", "oe").replace("æ", "ae")
    nfd = unicodedata.normalize("NFD", w)
    out = []
    for ch in nfd:
        if unicodedata.category(ch) == "Mn":
            continue
        if ch in ("'", "-", "’"):
            continue
        if "a" <= ch <= "z":
            out.append(ch)
    return "".join(out)


def fetch_freq_list(url: str, cache_path: Path, max_words: int) -> list[Tuple[str, int]]:
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[lexicon] Downloading {url} -> {cache_path}", flush=True)
        urllib.request.urlretrieve(url, cache_path)
    out = []
    with cache_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            word, cnt_s = parts
            if len(word) < 1 or len(word) > 28:
                continue
            if not VALID_WORD_RE.match(word):
                continue
            try:
                cnt = int(cnt_s)
            except ValueError:
                continue
            out.append((word, cnt))
            if len(out) >= max_words:
                break
    return out


# Common OpenSubtitles unaccented/unapostrophized noise tokens that are NOT valid FR or EN words
NOISE_DROP = {
    "cest", "jai", "quil", "quon", "quelle", "cetait", "javais", "jetais",
    "aujourdhui", "quelquun", "jusqua", "peutetre", "daccord", "dailleurs",
    "deja", "etre", "etait", "agreable", "francais", "francaise", "telephone",
    "telemetrie", "donnees", "amelioration", "specialement", "prefere",
    "probleme", "systeme", "genial", "voila", "plutot", "bientot",
    "didnt", "doesnt", "isnt", "arent", "wasnt", "werent", "havent", "hasnt",
    "wouldnt", "shouldnt", "couldnt", "thats", "theres", "youre", "theyre",
    "whats", "whos", "cant", "wont", "im", "ive",
}


def build_lexicon(out_path: Path, cache_dir: Path, personal_path: Path | None, max_per_lang: int):
    # Track per-language normalized mass so subtitle cross-bleed (e.g. "really" in FR subs) doesn't pollute language flags
    entries: Dict[str, list] = {}  # word -> [fr_mass, en_mass, extra_flags]

    def add_word(word: str, count: float, flag: int, allow_noise: bool = False):
        w = word.replace("’", "'").strip()
        if not w or len(w.encode("utf-8")) > 40:
            return
        if not allow_noise and w.lower() in NOISE_DROP:
            return
        folded = fold_ascii(w)
        if not folded or len(folded) > 32:
            return
        rec = entries.get(w)
        if rec is None:
            rec = [0.0, 0.0, 0]
            entries[w] = rec
        if flag & FLAG_FR:
            rec[0] = max(rec[0], count)
        if flag & FLAG_EN:
            rec[1] = max(rec[1], count)
        rec[2] |= (flag & (FLAG_PERSONAL | FLAG_TECH))

    fr_list = fetch_freq_list(FR_URL, cache_dir / "fr_50k.txt", max_per_lang)
    en_list = fetch_freq_list(EN_URL, cache_dir / "en_50k.txt", max_per_lang)

    # Normalize FR and EN scales so neither language dominates purely due to corpus size
    fr_max = max((c for _, c in fr_list), default=1)
    en_max = max((c for _, c in en_list), default=1)
    scale = 10_000_000.0

    # Keep "quelle" (valid French word!) while dropping non-word subtitle noise
    NOISE_DROP.discard("quelle")
    for w, c in fr_list:
        add_word(w, c * (scale / fr_max), FLAG_FR)
    for w, c in en_list:
        add_word(w, c * (scale / en_max), FLAG_EN)

    for w, c in CURATED_FR:
        add_word(w, float(c), FLAG_FR, allow_noise=True)
    for w, c in CURATED_EN:
        add_word(w, float(c), FLAG_EN, allow_noise=True)
    for w in CURATED_TECH:
        add_word(w, 650_000.0, FLAG_TECH | FLAG_FR | FLAG_EN, allow_noise=True)

    if personal_path and personal_path.exists():
        for line in personal_path.read_text(encoding="utf-8").splitlines():
            w = line.strip().split("\t")[0].strip()
            if w and VALID_WORD_RE.match(w):
                add_word(w, 1_500_000.0, FLAG_PERSONAL | FLAG_FR | FLAG_EN, allow_noise=True)

    final_entries: Dict[str, Tuple[int, float]] = {}
    for w, (fr_m, en_m, extra) in entries.items():
        folded = fold_ascii(w)
        has_special = (w.lower() != folded)
        flags = extra | (FLAG_ACCENT_OR_APOS if has_special else 0)
        # Only assign a language flag if it has meaningful share (>= 5% of the stronger language)
        if fr_m > 0.0 and fr_m >= 0.05 * en_m:
            flags |= FLAG_FR
        if en_m > 0.0 and en_m >= 0.05 * fr_m:
            flags |= FLAG_EN
        total_c = max(fr_m, en_m) + 0.15 * min(fr_m, en_m)
        final_entries[w] = (flags, total_c)

    total_mass = sum(c for _, c in final_entries.values()) + 1.0

    records = []
    dropped_short_noise = 0
    for word, (flags, count) in final_entries.items():
        folded = fold_ascii(word)
        log_freq = math.log((count + 1.0) / total_mass)
        # Filter out OpenSubtitles short-token typo noise (e.g. "ui", "jr", "lr", "ti")
        # while preserving all real common 2-3 letter words and personal/tech entries
        is_protected = (flags & (FLAG_PERSONAL | FLAG_TECH)) != 0
        if not is_protected:
            if len(folded) == 2 and log_freq < -10.2:
                dropped_short_noise += 1
                continue
            if len(folded) == 3 and log_freq < -12.0:
                dropped_short_noise += 1
                continue
        records.append((folded, word, flags, log_freq))
    print(f"[lexicon] Filtered {dropped_short_noise:,} short subtitle noise tokens", flush=True)

    # Sort by folded_ascii ascending, then highest frequency first
    records.sort(key=lambda r: (r[0], -r[3]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<4sIII", b"MLK1", 1, len(records), 0))
        for folded, word, flags, log_freq in records:
            fb = folded.encode("ascii")
            wb = word.encode("utf-8")
            f.write(struct.pack("<BBBBf", len(fb), len(wb), flags, 0, log_freq))
            f.write(fb)
            f.write(wb)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[lexicon] Built {out_path}: {len(records):,} entries ({size_kb:.1f} KiB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("android/app/src/main/assets/monolith_lexicon.bin"))
    ap.add_argument("--cache-dir", type=Path, default=Path(".cache/lexicon"))
    ap.add_argument("--personal", type=Path, default=None)
    ap.add_argument("--max-per-lang", type=int, default=45000)
    args = ap.parse_args()
    build_lexicon(args.out, args.cache_dir, args.personal, args.max_per_lang)


if __name__ == "__main__":
    main()
