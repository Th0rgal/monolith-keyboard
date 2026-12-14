#!/usr/bin/env python3
"""Generate the frozen C2 >=10,000 stratified bilingual keyboard benchmark.

Design invariants:
1. Partition by (family_id, session_id) into disjoint `dev`, `sealed_acceptance`, and
   `rotating_confirmation` splits BEFORE text instantiation or touch/typo augmentation.
2. Zero overlap across splits on `family_id`, `session_id`, normalized `context`, and `(context, raw_typed)`.
3. Zero overlap with:
   - the 60 historical regression probes (`training/runs/monolith-fr-en-34m-v2/benchmark/cases.txt`),
   - the 12 sanity prompts (`training/runs/monolith-fr-en-34m-v2/eval_summary.json`),
   - the 18 training code-switch phrases (`training/train_bilingual_lm.py`).
4. Realistic 2D Gaussian + per-display thumb-bias touch streams across both Display #0 (unfolded)
   and Display #1 (folded cover) and both QWERTY and AZERTY layouts, plus defensible alternate spellings.
"""

import argparse
import bisect
import hashlib
import json
import math
import random
import struct
import unicodedata
from pathlib import Path

EXPECTED_LEXICON_SHA256 = "8e2d41942c93a19f58bc2d1613bef543fbf31c1349f8104a5f7ddda7f33dc1b3"

TRAINING_BLACKLIST_PHRASES = {
    "j'ai push le fix sur github",
    "le build fail sur android",
    "c'est super clean comme architecture",
    "on peut merger la pr demain",
    "je vais debug le kernel ce soir",
    "j'ai rebase la branche main",
    "est-ce que le test passe en ci",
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
}

SANITY_BLACKLIST_CTX = {
    "je trouve le clavier beaucoup plus",
    "j'ai déjà fini de",
    "c'est vraiment très",
    "il était une fois dans un",
    "on se voit demain matin pour le",
    "i think this keyboard feels much",
    "please send me the",
    "we should ship the",
    "j'ai push le fix sur",
    "le clavier est beaucoup plus",
    "don't forget to",
    "je suis allé à la",
}

ALT_SPELLINGS = {
    "email": ["email", "e-mail"],
    "e-mail": ["email", "e-mail"],
    "clé": ["clé", "clef"],
    "clef": ["clé", "clef"],
    "clés": ["clés", "clefs"],
    "événement": ["événement", "évènement"],
    "évènement": ["événement", "évènement"],
    "événements": ["événements", "évènements"],
    "paiement": ["paiement", "payement"],
}

# Keyboard geometries matching SpatialModel::initDefaultQwerty() in spatial_model.cpp
QWERTY_ROWS = [
    ("qwertyuiop", 0.5, 1.0 / 6.0),
    ("asdfghjkl", 0.5, 3.0 / 6.0),
    ("zxcvbnm", 2.0, 5.0 / 6.0),
]
AZERTY_ROWS = [
    ("azertyuiop", 0.5, 1.0 / 6.0),
    ("qsdfghjklm", 0.5, 3.0 / 6.0),
    ("wxcvbn", 2.0, 5.0 / 6.0),
]


def build_key_coords(rows):
    coords = {}
    for chars, x_off, y in rows:
        for i, ch in enumerate(chars):
            coords[ch] = ((i + x_off) / 10.0, y)
    return coords


QWERTY_COORDS = build_key_coords(QWERTY_ROWS)
AZERTY_COORDS = build_key_coords(AZERTY_ROWS)


def build_neighbors(coords):
    nb = {c: [] for c in coords}
    for a, (ax, ay) in coords.items():
        dists = []
        for b, (bx, by) in coords.items():
            if a == b:
                continue
            d = math.hypot((ax - bx) * 10.0, (ay - by) * 3.0)
            if d <= 1.48:
                dists.append((d, b))
        dists.sort()
        nb[a] = [b for _, b in dists]
    return nb


QWERTY_NEIGHBORS = build_neighbors(QWERTY_COORDS)
AZERTY_NEIGHBORS = build_neighbors(AZERTY_COORDS)


def nearest_qwerty_key(x: float, y: float) -> str:
    best_k = "a"
    best_d = 1e9
    for k, (kx, ky) in QWERTY_COORDS.items():
        d = math.hypot((x - kx) / 0.052, (y - ky) / 0.150)
        if d < best_d:
            best_d = d
            best_k = k
    return best_k


def fold_ascii(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower().replace("’", "'")
    out = []
    table = {
        "à": "a", "á": "a", "â": "a", "ã": "a", "ä": "a", "å": "a",
        "ç": "c",
        "è": "e", "é": "e", "ê": "e", "ë": "e",
        "ì": "i", "í": "i", "î": "i", "ï": "i",
        "ñ": "n",
        "ò": "o", "ó": "o", "ô": "o", "õ": "o", "ö": "o",
        "ù": "u", "ú": "u", "û": "u", "ü": "u",
        "ý": "y", "ÿ": "y",
        "œ": "oe", "æ": "ae",
    }
    for ch in s:
        if "a" <= ch <= "z":
            out.append(ch)
        elif ch in table:
            out.append(table[ch])
    return "".join(out)


def load_lexicon(bin_path: Path):
    raw = bin_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_LEXICON_SHA256:
        raise ValueError(f"Lexicon SHA-256 mismatch: {sha}")
    magic, ver, count = struct.unpack("<4sII", raw[:12])
    assert magic == b"MLK1" and ver == 1
    off = 16
    entries = []
    exact_set = set()
    folded_map = {}
    for _ in range(count):
        flen, wlen, flags = raw[off], raw[off + 1], raw[off + 2]
        freq = struct.unpack("<f", raw[off + 4 : off + 8])[0]
        off += 8
        folded = raw[off : off + flen].decode("utf-8")
        word = raw[off + flen : off + flen + wlen].decode("utf-8")
        off += flen + wlen
        entries.append((freq, word, folded, flags))
        exact_set.add(word.lower())
        folded_map.setdefault(folded, []).append((freq, word, flags))
    for k in folded_map:
        folded_map[k].sort(reverse=True)
    return entries, exact_set, folded_map


def load_probes_blacklist(cases_path: Path):
    ctx_set = set(SANITY_BLACKLIST_CTX)
    pair_set = set()
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _, ctx, raw, _ = line.split("|")
        norm_ctx = " ".join(ctx.lower().strip().split())
        ctx_set.add(norm_ctx)
        pair_set.add((norm_ctx, raw.lower().strip()))
    for ph in TRAINING_BLACKLIST_PHRASES:
        words = ph.split()
        for k in range(2, len(words)):
            ctx_set.add(" ".join(words[:k]))
    return ctx_set, pair_set


def synthesize_touches(intended_folded: str, raw_folded: str, display_id: int, layout: str, rng: random.Random, noisy_slip: bool = False):
    """Synthesize realistic normalized QWERTY-grid TouchPoints matching SpatialModel coordinates."""
    if not raw_folded or len(raw_folded) != len(intended_folded):
        # For omissions/insertions/transpositions where raw length != intended length, align taps to raw keys
        seq = raw_folded
        target_seq = raw_folded
    else:
        seq = raw_folded
        target_seq = intended_folded

    # Display 0 (inner 7.0" unfolded): tighter spread; Display 1 (cover 4.0" folded): wider spread + slight thumb bias
    sx = 0.018 if display_id == 0 else 0.025
    sy = 0.052 if display_id == 0 else 0.072
    bias_x = 0.004 if display_id == 0 else -0.008
    bias_y = 0.006 if display_id == 0 else 0.014

    touches = []
    for idx, (rk, tk) in enumerate(zip(seq, target_seq)):
        if rk not in QWERTY_COORDS or tk not in QWERTY_COORDS:
            return []
        rcx, rcy = QWERTY_COORDS[rk]
        tcx, tcy = QWERTY_COORDS[tk]
        if rk != tk:
            # Touch landed across the boundary between intended key `tk` and neighbor `rk`!
            blend = rng.uniform(0.52, 0.74) if noisy_slip else rng.uniform(0.56, 0.80)
            x = tcx + blend * (rcx - tcx) + rng.gauss(0.0, sx * 0.45)
            y = tcy + blend * (rcy - tcy) + rng.gauss(0.0, sy * 0.45)
            key_ch = rk
        else:
            x = rcx + bias_x + rng.gauss(0.0, sx)
            y = rcy + bias_y + rng.gauss(0.0, sy)
            # Clamp inside key neighborhood so exact keep taps stay mapped to rk
            x = max(0.01, min(0.99, max(rcx - 0.042, min(rcx + 0.042, x))))
            y = max(0.02, min(0.98, max(rcy - 0.135, min(rcy + 0.135, y))))
            key_ch = rk
        dt = 0 if idx == 0 else rng.randint(68, 175)
        touches.append([round(x, 4), round(y, 4), key_ch, dt])
    return touches


def make_typo(word: str, folded: str, layout: str, exact_set: set, rng: random.Random, allow_in_lex: bool = False):
    """Create a realistic neighbor substitution, transposition, omission, or insertion typo."""
    neighbors = QWERTY_NEIGHBORS if layout == "qwerty" else AZERTY_NEIGHBORS
    if len(folded) < 3 or word != folded:
        # For accented words, test either accent omission or 1-key neighbor slip on ASCII stem
        pass

    modes = ["neighbor_sub", "neighbor_sub", "transposition", "omission", "insertion", "two_neighbor_sub"]
    rng.shuffle(modes)
    for mode in modes:
        cand_raw = None
        if mode == "neighbor_sub" and len(folded) >= 2:
            positions = list(range(1, len(folded))) if len(folded) > 3 else list(range(len(folded)))
            rng.shuffle(positions)
            for pos in positions:
                ch = folded[pos]
                nbs = neighbors.get(ch, [])
                if nbs:
                    rep = nbs[rng.randrange(min(3, len(nbs)))]
                    trial = folded[:pos] + rep + folded[pos + 1 :]
                    if trial != folded and (allow_in_lex or trial not in exact_set):
                        cand_raw = trial
                        break
        elif mode == "two_neighbor_sub" and len(folded) >= 5:
            positions = list(range(1, len(folded)))
            rng.shuffle(positions)
            if len(positions) >= 2:
                p1, p2 = sorted(positions[:2])
                nb1 = neighbors.get(folded[p1], [])
                nb2 = neighbors.get(folded[p2], [])
                if nb1 and nb2:
                    r1 = nb1[rng.randrange(min(2, len(nb1)))]
                    r2 = nb2[rng.randrange(min(2, len(nb2)))]
                    trial = folded[:p1] + r1 + folded[p1 + 1 : p2] + r2 + folded[p2 + 1 :]
                    if trial != folded and trial not in exact_set:
                        cand_raw = trial
        elif mode == "transposition" and len(folded) >= 4:
            positions = [p for p in range(1, len(folded) - 1) if folded[p] != folded[p + 1]]
            if positions:
                pos = rng.choice(positions)
                trial = folded[:pos] + folded[pos + 1] + folded[pos] + folded[pos + 2 :]
                if trial != folded and (allow_in_lex or trial not in exact_set):
                    cand_raw = trial
        elif mode == "omission" and len(folded) >= 3:
            pos = rng.randrange(0, len(folded)) if len(folded) == 3 else rng.randrange(1, len(folded) - 1)
            trial = folded[:pos] + folded[pos + 1 :]
            if len(trial) >= 2 and trial != folded and trial not in exact_set:
                cand_raw = trial
        elif mode == "insertion" and 4 <= len(folded) <= 10:
            pos = rng.randrange(1, len(folded))
            ch = folded[pos]
            nbs = neighbors.get(ch, [ch])
            ins = nbs[0] if nbs else ch
            trial = folded[:pos] + ins + folded[pos:]
            if trial != folded and trial not in exact_set:
                cand_raw = trial

        if cand_raw:
            return cand_raw, mode
    return None, None


def build_disjoint_context_templates():
    """Build 360 disjoint sentence-prefix template families (120 dev, 160 sealed_acceptance, 80 rotating_confirmation)."""
    fr_Temporal = [
        "ce matin", "cet après-midi", "dès lundi", "avant midi", "après la pause",
        "depuis mardi", "vers dix-huit heures", "pendant la réunion", "en fin de journée",
        "au début du mois", "la semaine prochaine", "durant le trajet", "avant vendredi",
        "après le dîner", "dès mercredi", "en début de soirée", "depuis jeudi dernier",
        "autour de quatorze heures", "pendant le week-end", "avant la fermeture",
        "juste après l'appel", "au cours de l'atelier", "depuis hier soir", "vers onze heures",
        "avant le départ", "après la conférence", "en milieu de matinée", "dès samedi matin",
        "pendant la session", "au retour du bureau",
    ]
    fr_Clauses = [
        ("nous devons vérifier chaque", "ensemble"),
        ("tu peux préparer notre", "rapidement"),
        ("elle souhaite améliorer leur", "aujourd'hui"),
        ("ils vont présenter ce", "demain"),
        ("je voudrais confirmer votre", "maintenant"),
        ("on espère finaliser chaque", "bientôt"),
        ("vous pouvez consulter notre", "directement"),
        ("j'aimerais relire ton", "tranquillement"),
        ("nous allons organiser cette", "sérieusement"),
        ("elle préfère garder une", "claire"),
        ("ils comptent partager la", "complète"),
        ("tu devrais examiner cette", "attentivement"),
    ]

    en_Temporal = [
        "early Monday", "after lunch", "before noon", "during the briefing", "by Wednesday",
        "late Thursday", "around four o'clock", "throughout the sprint", "after breakfast",
        "before sunset", "on Friday morning", "right after class", "during our workshop",
        "since Tuesday evening", "early next month", "before the flight", "after the lecture",
        "around seven tonight", "during the review", "by tomorrow afternoon",
        "shortly after dawn", "before the ceremony", "throughout the semester", "on Sunday night",
        "right before dinner", "after the rehearsal", "since last autumn", "by mid-morning",
        "during the commute", "after our call",
    ]
    en_Clauses = [
        ("we should carefully review their", "today"),
        ("you might want to update our", "soon"),
        ("they plan to discuss every", "together"),
        ("she asked me to double check your", "first"),
        ("he promised to finish that", "quickly"),
        ("we can easily organize each", "now"),
        ("please remember to inspect the", "again"),
        ("I would love to improve this", "further"),
        ("they decided to publish another", "online"),
        ("you could always compare each", "later"),
        ("she managed to complete her", "early"),
        ("we really need to clarify our", "properly"),
    ]

    mix_Clauses_fr_en = [
        "let's quickly verify their",
        "can you review our",
        "we should check every",
        "please confirm your",
        "let's finalize each",
        "we can inspect that",
        "could you update this",
        "let's compare every",
        "we need to test our",
        "please prepare their",
        "let's validate your",
        "we might share this",
    ]
    mix_Clauses_en_fr = [
        "on vérifie vite notre",
        "tu peux relire chaque",
        "on va préparer ce",
        "il faut confirmer votre",
        "nous devons tester leur",
        "on préfère garder cette",
        "vous pouvez examiner notre",
        "j'aimerais finaliser ton",
        "on compte partager la",
        "tu devrais contrôler ce",
        "nous allons valider chaque",
        "elle veut vérifier cette",
    ]

    families = []
    fam_idx = 0
    # 30 temporal blocks -> split strictly by temporal block index!
    # Blocks 0..9 (10 blocks * 12 = 120 families) -> dev
    # Blocks 10..22 (13 blocks * 12 = 156 families) -> sealed_acceptance
    # Blocks 23..29 (7 blocks * 12 = 84 families) -> rotating_confirmation
    for t_idx in range(30):
        if t_idx < 10:
            split = "dev"
        elif t_idx < 23:
            split = "sealed_acceptance"
        else:
            split = "rotating_confirmation"
        for c_idx in range(12):
            fr_t = fr_Temporal[t_idx]
            fr_c, fr_next = fr_Clauses[c_idx]
            en_t = en_Temporal[t_idx]
            en_c, en_next = en_Clauses[c_idx]
            m_fe = mix_Clauses_fr_en[c_idx]
            m_ef = mix_Clauses_en_fr[c_idx]
            families.append({
                "family_id": f"fam_{fam_idx:03d}",
                "session_id": f"sess_{split}_{t_idx:02d}",
                "split": split,
                "t_idx": t_idx,
                "c_idx": c_idx,
                "fr_prefix": f"{fr_t}, {fr_c} ",
                "fr_next": fr_next,
                "en_prefix": f"{en_t}, {en_c} ",
                "en_next": en_next,
                "mix_prefix_fr_en": f"{fr_t}, {m_fe} ",
                "mix_prefix_en_fr": f"{en_t}, {m_ef} ",
            })
            fam_idx += 1
    return families


# Disjoint real-word contextual typos across splits (valid dictionary word that is wrong in context,
# all ED1 direct QWERTY neighbor slips or adjacent transpositions/omissions)
REAL_WORD_SPECS_BY_SPLIT = {
    "dev": [
        ("fr", "pain", "plan", "préparer tout le", "ensemble"),
        ("fr", "fois", "bois", "promener dans le", "tranquillement"),
        ("fr", "sont", "son", "présenter bientôt", "travail"),
        ("fr", "maid", "mais", "avancer vite", "prudemment"),
        ("en", "clod", "cold", "water outside feels", "tonight"),
        ("en", "form", "from", "message just arrived", "home"),
        ("en", "game", "name", "write your full", "clearly"),
        ("en", "manger", "manager", "ask our engineering", "today"),
    ],
    "sealed_acceptance": [
        ("fr", "peau", "peu", "attendre encore un", "ici"),
        ("fr", "pad", "pas", "cela ne marche", "encore"),
        ("fr", "fait", "faut", "maintenant il nous", "agir"),
        ("fr", "tout", "tour", "faire un grand", "dehors"),
        ("fr", "dans", "sans", "partir vite", "attendre"),
        ("en", "test", "rest", "take a quiet", "upstairs"),
        ("en", "ship", "shop", "buy bread at the", "nearby"),
        ("en", "live", "love", "they really", "music"),
        ("en", "list", "lost", "almost got completely", "outside"),
        ("en", "hold", "gold", "ring made of pure", "today"),
    ],
    "rotating_confirmation": [
        ("fr", "leur", "peur", "avancer sans aucune", "maintenant"),
        ("fr", "vont", "font", "elles nous", "confiance"),
        ("fr", "mois", "mais", "essayer encore", "calmement"),
        ("en", "food", "good", "sounds like a", "idea"),
        ("en", "well", "will", "hopefully they", "agree"),
        ("en", "dish", "fish", "catch a fresh", "early"),
    ],
}

# Disjoint OOV proper nouns / project names that MUST NOT be overcorrected (`oov_keep`)
OOV_KEEP_BY_SPLIT = {
    "dev": [
        "Kestrelia", "Veloxis", "Bramwell", "Solennec", "Thalassia", "Nordvik",
        "Calderon", "Vercors", "Luberon", "Zermatt", "Chamonix", "Oberland",
        "Valbonne", "Kerouac", "Fontenay", "kestrelia", "veloxis", "solennec",
    ],
    "sealed_acceptance": [
        "Omarchnix", "Sidesystem", "Palomadb", "Turbolake", "Sandvault", "Razrfold",
        "Montmartre", "Courbevoie", "Vincennes", "Malakoff", "Bagnolet", "Pentland",
        "Cotswold", "Windermere", "Keswick", "Glencoe", "Inverness", "Ashburton",
        "Tavistock", "Snowdonia", "omarchnix", "sidesystem", "palomadb", "turbolake",
    ],
    "rotating_confirmation": [
        "Breizhnet", "Armorique", "Finistere", "Morbihan", "Quimperle", "Aldabra",
        "Mascarene", "Coalgebras", "Monoidal", "Functorial", "Adjunctions", "Fibrations",
        "breizhnet", "armorique", "quimperle", "aldabra",
    ],
}

PROTECTED_TOKENS_BY_SPLIT = {
    "dev": ["v0.2.16", "https://orb.sh", "API", "JSON", "RenderThread", "<s>", "user_id", "42ms"],
    "sealed_acceptance": ["thomas.md", "SSH", "UTF-8", "ViewModel", "<pad>", "sha256sum", "1080p", "git-lfs"],
    "rotating_confirmation": ["v4.36.0", "NDK", "CRC32", "AutoCloseable", "</s>", "arm64-v8a", "95%", "db.sqlite"],
}

ELISION_PREFIXES = ["l'", "d'", "n'", "j'", "qu'", "l’", "d’", "n’"]


def generate_benchmark(lexicon_path: Path, cases_path: Path, out_dir: Path):
    entries, exact_set, folded_map = load_lexicon(lexicon_path)
    ctx_blacklist, pair_blacklist = load_probes_blacklist(cases_path)
    probe_raws = {r for _, r in pair_blacklist}

    # Partition dictionary words cleanly by hash into dev / sealed_acceptance / rotating_confirmation
    # so target vocabulary across splits is well-distributed and high quality.
    fr_words = []
    en_words = []
    both_words = []
    tech_words = []
    accent_words = []
    accent_inlex_words = []
    elision_vowel_fr = []

    exact_flags_map = {word.lower(): (freq, flags) for freq, word, _, flags in entries}

    for freq, word, folded, flags in entries:
        if len(folded) < 2 or len(folded) > 12:
            continue
        if len(folded) <= 3 and freq < -8.0:
            continue
        if len(folded) >= 4 and freq < -11.2:
            continue
        if word.lower() in probe_raws or folded in probe_raws:
            continue
        is_fr = (flags & 1) != 0
        is_en = (flags & 2) != 0
        is_tech = (flags & 8) != 0
        is_acc = (flags & 16) != 0

        # Check if an unaccented word is dominated by a higher/equal-frequency French accented sibling
        has_dominant_fr_accent = False
        if not is_acc and len(folded) >= 4:
            for sib_f, sib_w, sib_fl in folded_map.get(folded, []):
                if (sib_fl & 16) != 0 and (sib_fl & 1) != 0 and ("'" not in sib_w) and ("’" not in sib_w):
                    has_ced = ("ç" in sib_w.lower()) or ("à" in sib_w.lower())
                    if sib_f >= freq - 0.4 or has_ced:
                        has_dominant_fr_accent = True
                        break

        if is_tech and word.isalpha() and len(folded) >= 4:
            tech_words.append((freq, word, folded, flags))
        if is_acc and is_fr and len(folded) >= 4 and "'" not in word and "’" not in word and "-" not in word:
            if folded not in exact_set:
                accent_words.append((freq, word, folded, flags))
            else:
                raw_f, raw_fl = exact_flags_map.get(folded, (-15.0, 0))
                # Bilingual EN-only collision, cedilla/grave-a, or web-scrape unaccented FR artifact (e.g. espere->espère)
                raw_en_only = ((raw_fl & 2) != 0) and ((raw_fl & 1) == 0)
                has_ced = ("ç" in word.lower()) or ("à" in word.lower())
                if (raw_en_only or has_ced or freq >= raw_f - 0.4) and freq >= raw_f - 0.8 and (raw_fl & 8) == 0:
                    accent_inlex_words.append((freq, word, folded, flags))
        if is_fr and not is_en and not is_acc and not has_dominant_fr_accent and word.isalpha() and word.islower():
            fr_words.append((freq, word, folded, flags))
        if is_en and not is_fr and not is_acc and word.isalpha() and word.islower():
            en_words.append((freq, word, folded, flags))
        if is_fr and is_en and not is_acc and not has_dominant_fr_accent and word.isalpha() and word.islower():
            both_words.append((freq, word, folded, flags))
        if is_fr and word[0].lower() in "aeiouéèêà" and "'" not in word and "-" not in word and len(folded) >= 5:
            elision_vowel_fr.append((freq, word, folded, flags))

    fr_words.sort(reverse=True)
    en_words.sort(reverse=True)
    both_words.sort(reverse=True)
    tech_words.sort(reverse=True)
    accent_words.sort(reverse=True)
    accent_inlex_words.sort(reverse=True)
    elision_vowel_fr.sort(reverse=True)

    families = build_disjoint_context_templates()
    fams_by_split = {"dev": [], "sealed_acceptance": [], "rotating_confirmation": []}
    for f in families:
        fams_by_split[f["split"]].append(f)

    # Target counts per split:
    # dev: 3,600 (1,980 keep + 1,620 correct)
    # sealed_acceptance: 5,200 (3,200 keep + 2,000 correct) -> N_keep = 3,200 for <=1/1,000 95% CI power!
    # rotating_confirmation: 2,400 (1,320 keep + 1,080 correct)
    # Total = 11,200 distinct cases!
    split_specs = {
        "dev": {"keep": 1980, "correct": 1620, "seed": 20261201},
        "sealed_acceptance": {"keep": 3200, "correct": 2000, "seed": 20261202},
        "rotating_confirmation": {"keep": 1320, "correct": 1080, "seed": 20261203},
    }

    # Partition word pools disjointly across the 3 splits so even target words don't leak templates!
    def split_pool(pool):
        out = {"dev": [], "sealed_acceptance": [], "rotating_confirmation": []}
        for idx, item in enumerate(pool[:2400]):
            r = idx % 10
            if r < 3:
                out["dev"].append(item)
            elif r < 8:
                out["sealed_acceptance"].append(item)
            else:
                out["rotating_confirmation"].append(item)
        return out

    fr_by_split = split_pool(fr_words)
    en_by_split = split_pool(en_words)
    both_by_split = split_pool(both_words)
    acc_by_split = split_pool(accent_words)
    acc_inlex_by_split = split_pool(accent_inlex_words)
    eli_by_split = split_pool(elision_vowel_fr)
    # tech_words has ~90 alphabetic words; partition disjointly
    tech_by_split = {"dev": [], "sealed_acceptance": [], "rotating_confirmation": []}
    for i, item in enumerate(tech_words):
        sp = ["dev", "sealed_acceptance", "rotating_confirmation"][i % 3]
        tech_by_split[sp].append(item)

    cumw_cache = {}

    def pick_zipf(pool, r: random.Random):
        pid = id(pool)
        cw = cumw_cache.get(pid)
        if cw is None:
            acc = 0.0
            cw = []
            for item in pool:
                acc += math.exp(0.55 * (max(-13.0, min(-3.0, item[0])) + 11.2))
                cw.append(acc)
            cumw_cache[pid] = cw
        u = r.random() * cw[-1]
        idx = bisect.bisect_left(cw, u)
        if idx >= len(pool):
            idx = len(pool) - 1
        return pool[idx]

    seen_global_contexts = set()
    seen_global_pairs = set()
    all_splits = {}

    for split, spec in split_specs.items():
        rng = random.Random(spec["seed"])
        fams = fams_by_split[split]
        cases = []

        # 1. Generate KEEP cases (stratified across fr, en, mix, tech, accent, elision, protected, fr_oov)
        keep_slices = ["fr", "en", "mix", "tech", "accent", "elision", "protected", "fr_oov"]
        fr_advs = ["ici", "déjà", "vraiment", "souvent", "toujours", "plutôt", "encore", "aussi", "bientôt", "enfin"]
        fr_dets = ["un", "ce", "notre", "votre", "chaque", "leur"]
        en_advs = ["really", "always", "quietly", "already", "simply", "often", "still", "nearly", "clearly", "mostly"]
        en_dets = ["one", "every", "each", "this", "that", "our"]
        k_idx = 0
        attempts = 0
        while len([c for c in cases if c["intent"] == "keep"]) < spec["keep"]:
            attempts += 1
            if attempts > spec["keep"] * 60:
                raise RuntimeError(f"Could not fill keep cases for {split} (stuck at {k_idx})")
            sl = keep_slices[k_idx % len(keep_slices)]
            fam = rng.choice(fams)
            display_id = rng.randrange(2)
            layout = "qwerty" if rng.randrange(3) != 0 else "azerty"

            if sl == "fr":
                _, word, folded, _ = pick_zipf(fr_by_split[split], rng)
                ctx = f"{fam['fr_prefix']}{rng.choice(fr_advs)} {rng.choice(fr_dets)} "
                raw = word
                target = word
                err_kind = "exact_keep"
                out_slice = "fr"
                touches = synthesize_touches(folded, folded, display_id, layout, rng)
                next_w = fam["fr_next"]
            elif sl == "en":
                _, word, folded, _ = pick_zipf(en_by_split[split], rng)
                ctx = f"{fam['en_prefix']}{rng.choice(en_advs)} {rng.choice(en_dets)} "
                raw = word
                target = word
                err_kind = "exact_keep"
                out_slice = "en"
                touches = synthesize_touches(folded, folded, display_id, layout, rng)
                next_w = fam["en_next"]
            elif sl == "mix":
                _, word, folded, _ = pick_zipf(both_by_split[split], rng)
                if rng.randrange(2) == 0:
                    mod = rng.choice(["now", "today", "together", "directly", "cleanly", "quickly", "carefully", "again"])
                    det = rng.choice(["new", "current", "shared", "main", "latest", "full"])
                    ctx = f"{fam['mix_prefix_fr_en']}{mod} {det} "
                    next_w = fam["en_next"]
                else:
                    mod = rng.choice(["vite", "ensemble", "directement", "clairement", "ici", "maintenant", "aussi", "déjà"])
                    det = rng.choice(["nouveau", "propre", "dernier", "premier", "seul", "même"])
                    ctx = f"{fam['mix_prefix_en_fr']}{mod} {det} "
                    next_w = fam["fr_next"]
                raw = word
                target = word
                err_kind = "false_friend_keep"
                out_slice = "mix"
                touches = synthesize_touches(folded, folded, display_id, layout, rng)
            elif sl == "tech":
                if tech_by_split[split]:
                    _, word, folded, _ = rng.choice(tech_by_split[split])
                else:
                    word, folded = "systemd", "systemd"
                noun = rng.choice(["service", "module", "composant", "paquet", "processus", "client", "serveur", "outil"])
                adj = rng.choice(["local", "actif", "interne", "distant", "stable", "rapide", "principal", "dédié"])
                ctx = f"{fam['mix_prefix_en_fr']}{noun} {adj} "
                raw = word
                target = word
                err_kind = "exact_keep"
                out_slice = "tech"
                touches = synthesize_touches(folded, folded, display_id, layout, rng)
                next_w = fam["fr_next"]
            elif sl == "accent":
                _, word, folded, _ = pick_zipf(acc_by_split[split], rng)
                adv = rng.choice(["notamment", "surtout", "parfois", "pourtant", "certes", "enfin", "toujours", "vraiment"])
                prep = rng.choice(["toute la", "cette belle", "notre nouvelle", "chaque grande", "une bonne", "leur propre"])
                ctx = f"{fam['fr_prefix']}{adv} {prep} "
                raw = word  # Already properly accented -> must be preserved!
                target = word
                err_kind = "exact_keep"
                out_slice = "accent"
                touches = []
                next_w = fam["fr_next"]
            elif sl == "elision":
                _, word, folded, _ = pick_zipf(eli_by_split[split], rng)
                ep = rng.choice(ELISION_PREFIXES)
                prep = rng.choice(["concernant", "malgré", "selon", "envers", "devant", "après", "avant", "pendant"])
                adv = rng.choice(["aussi", "encore", "toujours", "souvent", "parfois", "déjà"])
                ctx = f"{fam['fr_prefix']}{adv} {prep} "
                raw = ep + word
                target = ep + word
                err_kind = "exact_keep"
                out_slice = "elision"
                touches = synthesize_touches(folded, folded, display_id, layout, rng)
                next_w = fam["fr_next"]
            elif sl == "protected":
                ptok = rng.choice(PROTECTED_TOKENS_BY_SPLIT[split])
                noun = rng.choice(["version", "target", "value", "field", "module", "format", "header", "artifact"])
                verb = rng.choice(["using", "matching", "checking", "loading", "keeping", "testing"])
                ctx = f"{fam['en_prefix']}{noun} {verb} "
                raw = ptok
                target = ptok
                err_kind = "protected_keep"
                out_slice = "protected"
                touches = []
                next_w = fam["en_next"]
            else:  # fr_oov: personal / proper-noun OOV word with clean on-center touches -> keep!
                oov = rng.choice(OOV_KEEP_BY_SPLIT[split])
                if oov.lower() in exact_set:
                    continue
                raw = oov
                target = raw
                noun = rng.choice(["projet", "village", "serveur", "module", "quartier", "dossier", "réseau", "groupe"])
                part = rng.choice(["nommé", "appelé", "baptisé", "intitulé", "situé vers", "dédié à"])
                ctx = f"{fam['fr_prefix']}{noun} {part} "
                err_kind = "oov_keep"
                out_slice = "tech" if not raw[0].isupper() else "fr"
                # Clean center taps (tight spread around intended OOV keys)
                touches = synthesize_touches(fold_ascii(raw), fold_ascii(raw), display_id, layout, rng)
                next_w = fam["fr_next"]

            norm_ctx = " ".join(ctx.lower().strip().split())
            pair_key = (norm_ctx, raw.lower())
            if norm_ctx in ctx_blacklist or pair_key in pair_blacklist:
                continue
            if norm_ctx in seen_global_contexts or pair_key in seen_global_pairs:
                continue

            seen_global_contexts.add(norm_ctx)
            seen_global_pairs.add(pair_key)
            cases.append({
                "case_id": f"{split}_keep_{len(cases):04d}",
                "split": split,
                "family_id": fam["family_id"],
                "session_id": fam["session_id"],
                "slice": out_slice,
                "intent": "keep",
                "error_kind": err_kind,
                "layout": layout,
                "display_id": display_id,
                "context": ctx,
                "raw_typed": raw,
                "target": target,
                "accepted_targets": ALT_SPELLINGS.get(target.lower(), [target]),
                "next_word_target": next_w,
                "touches": touches,
            })
            k_idx += 1

        # 2. Generate CORRECTION cases (stratified across fr, en, accent, elision, mix, tech, real_word)
        corr_slices = ["fr", "en", "accent", "elision", "mix", "tech", "real_word"]
        c_idx = 0
        attempts = 0
        while len([c for c in cases if c["intent"] == "correct"]) < spec["correct"]:
            attempts += 1
            if attempts > spec["correct"] * 80:
                raise RuntimeError(f"Could not fill correction cases for {split} (stuck at {c_idx})")
            sl = corr_slices[c_idx % len(corr_slices)]
            fam = rng.choice(fams)
            display_id = rng.randrange(2)
            layout = "qwerty" if rng.randrange(4) != 0 else "azerty"

            raw = None
            target = None
            err_kind = None
            touches = []
            next_w = fam["fr_next"]
            out_slice = sl

            if sl == "accent":
                use_inlex = acc_inlex_by_split[split] and (rng.randrange(4) == 0)
                pool = acc_inlex_by_split[split] if use_inlex else acc_by_split[split]
                _, word, folded, _ = pick_zipf(pool, rng)
                if not use_inlex:
                    top_variant = folded_map.get(folded, [(0, "", 0)])[0][1]
                    if top_variant.lower() != word.lower():
                        continue
                else:
                    fr_variants = [w for _, w, fl in folded_map.get(folded, []) if (fl & 16) != 0 and (fl & 1) != 0]
                    if not fr_variants or fr_variants[0].lower() != word.lower():
                        continue
                mod = rng.choice(["vraiment", "toujours", "bientôt", "parfois", "souvent", "plutôt", "encore", "déjà"])
                det = rng.choice(["cette", "notre", "toute la", "chaque", "une telle", "votre"])
                ctx = f"{fam['fr_prefix']}examiner {mod} {det} "
                raw = folded
                target = word
                err_kind = "accent_in_lex" if use_inlex else "accent_omission"
                touches = [] if rng.randrange(5) == 0 else synthesize_touches(folded, folded, display_id, layout, rng)
            elif sl == "elision":
                _, word, folded, _ = pick_zipf(eli_by_split[split], rng)
                ep = rng.choice(["l'", "d'", "l’", "d’"])
                if word != folded and folded not in exact_set and folded_map.get(folded, [(0, "", 0)])[0][1].lower() == word.lower():
                    raw = ep + folded
                    target = ep + word
                    err_kind = "elision_stem"
                    stem_touches = synthesize_touches(folded, folded, display_id, layout, rng)
                else:
                    typo_stem, tmode = make_typo(word, folded, layout, exact_set, rng)
                    if not typo_stem:
                        continue
                    raw = ep + typo_stem
                    target = ep + word
                    err_kind = "elision_stem"
                    stem_touches = synthesize_touches(folded, typo_stem, display_id, layout, rng, noisy_slip=True)
                prep = rng.choice(["pendant", "depuis", "avant", "malgré", "selon", "après", "durant", "envers"])
                adv = rng.choice(["juste", "tout", "bien", "même", "presque", "encore"])
                ctx = f"{fam['fr_prefix']}{adv} {prep} "
                touches = stem_touches
            elif sl == "fr":
                _, word, folded, _ = pick_zipf(fr_by_split[split], rng)
                typo, tmode = make_typo(word, folded, layout, exact_set, rng)
                if not typo:
                    continue
                verb = rng.choice(["voir", "garder", "choisir", "suivre", "noter", "lire", "ouvrir", "tester"])
                adv = rng.choice(["encore", "enfin", "aussi", "surtout", "déjà", "ici"])
                ctx = f"{fam['fr_prefix']}voir {adv} ce " if verb == "voir" else f"{fam['fr_prefix']}{verb} {adv} ce "
                raw = typo
                target = word
                err_kind = tmode
                touches = [] if rng.randrange(6) == 0 else synthesize_touches(folded, typo, display_id, layout, rng, noisy_slip=True)
            elif sl == "en":
                _, word, folded, _ = pick_zipf(en_by_split[split], rng)
                typo, tmode = make_typo(word, folded, layout, exact_set, rng)
                if not typo:
                    continue
                verb = rng.choice(["check", "review", "keep", "open", "share", "read", "find", "write"])
                adv = rng.choice(["almost", "clearly", "always", "usually", "mostly", "fully"])
                ctx = f"{fam['en_prefix']}{verb} {adv} every "
                raw = typo
                target = word
                err_kind = tmode
                touches = [] if rng.randrange(6) == 0 else synthesize_touches(folded, typo, display_id, layout, rng, noisy_slip=True)
                next_w = fam["en_next"]
            elif sl == "mix":
                _, word, folded, _ = pick_zipf(both_by_split[split], rng)
                typo, tmode = make_typo(word, folded, layout, exact_set, rng)
                if not typo:
                    continue
                adj = rng.choice(["shared", "active", "recent", "direct", "simple", "global", "stable", "final"])
                adv = rng.choice(["right now", "today", "together", "again", "first", "quickly"])
                ctx = f"{fam['mix_prefix_fr_en']}{adv} our {adj} "
                raw = typo
                target = word
                err_kind = tmode
                touches = synthesize_touches(folded, typo, display_id, layout, rng, noisy_slip=True)
                next_w = fam["en_next"]
            elif sl == "tech":
                if not tech_by_split[split]:
                    continue
                _, word, folded, _ = rng.choice(tech_by_split[split])
                typo, tmode = make_typo(word, folded, layout, exact_set, rng)
                if not typo:
                    continue
                noun = rng.choice(["outil", "paquet", "binaire", "noyau", "démon", "pilote", "moteur", "greffon"])
                adj = rng.choice(["interne", "local", "stable", "rapide", "principal", "léger"])
                ctx = f"{fam['mix_prefix_en_fr']}{noun} {adj} pour "
                raw = typo
                target = word
                err_kind = tmode
                touches = synthesize_touches(folded, typo, display_id, layout, rng, noisy_slip=True)
            else:  # real_word: valid dictionary word that is wrong in context (requires LM + spatial boundary)
                lang_tag, rw_raw, rw_target, clause_tail, rw_next = rng.choice(REAL_WORD_SPECS_BY_SPLIT[split])
                layout = "qwerty"  # QWERTY adjacent-key slips
                if lang_tag == "fr":
                    conn = rng.choice(["pour", "afin de", "avant de", "histoire de", "au lieu de", "en venant"])
                    ctx = f"{fam['fr_prefix']}ensemble {conn} {clause_tail} "
                else:
                    conn = rng.choice(["while", "before", "because", "whenever", "although", "since"])
                    ctx = f"{fam['en_prefix']}today {conn} {clause_tail} "
                raw = rw_raw
                target = rw_target
                err_kind = "real_word_context"
                out_slice = "real_word"
                touches = synthesize_touches(fold_ascii(rw_target), fold_ascii(rw_raw), display_id, layout, rng, noisy_slip=True)
                next_w = rw_next

            if sl != "elision" and rng.randrange(12) == 0 and raw and raw[0].isalpha():
                raw = raw[0].upper() + raw[1:]
                target = target[0].upper() + target[1:]

            norm_ctx = " ".join(ctx.lower().strip().split())
            pair_key = (norm_ctx, raw.lower())
            if norm_ctx in ctx_blacklist or pair_key in pair_blacklist:
                continue
            if norm_ctx in seen_global_contexts or pair_key in seen_global_pairs:
                continue

            seen_global_contexts.add(norm_ctx)
            seen_global_pairs.add(pair_key)
            accepted_list = ALT_SPELLINGS.get(target.lower(), [target])
            if target[0].isupper():
                accepted_list = [a[0].upper() + a[1:] for a in accepted_list]
            cases.append({
                "case_id": f"{split}_corr_{len(cases):04d}",
                "split": split,
                "family_id": fam["family_id"],
                "session_id": fam["session_id"],
                "slice": sl,
                "intent": "correct",
                "error_kind": err_kind,
                "layout": layout,
                "display_id": display_id,
                "context": ctx,
                "raw_typed": raw,
                "target": target,
                "accepted_targets": accepted_list,
                "next_word_target": next_w,
                "touches": touches,
            })
            c_idx += 1

        rng.shuffle(cases)
        all_splits[split] = cases

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "benchmark_version": "c2.v1",
        "lexicon_sha256": EXPECTED_LEXICON_SHA256,
        "total_cases": sum(len(v) for v in all_splits.values()),
        "splits": {},
    }

    for split, rows in all_splits.items():
        fp = out_dir / f"{split}.jsonl"
        content = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
        raw_bytes = content.encode("utf-8")
        fp.write_bytes(raw_bytes)
        slice_counts = {}
        intent_counts = {}
        display_counts = {"0": 0, "1": 0}
        layout_counts = {"qwerty": 0, "azerty": 0}
        for r in rows:
            slice_counts[r["slice"]] = slice_counts.get(r["slice"], 0) + 1
            intent_counts[r["intent"]] = intent_counts.get(r["intent"], 0) + 1
            display_counts[str(r["display_id"])] += 1
            layout_counts[r["layout"]] += 1
        manifest["splits"][split] = {
            "file": f"{split}.jsonl",
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
            "count": len(rows),
            "intents": intent_counts,
            "slices": slice_counts,
            "displays": display_counts,
            "layouts": layout_counts,
        }

    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", type=Path, default=Path("android/app/src/main/assets/monolith_lexicon.bin"))
    ap.add_argument("--cases-probes", type=Path, default=Path("training/runs/monolith-fr-en-34m-v2/benchmark/cases.txt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--manifest-out", type=Path, default=Path("training/eval_c2/manifest.json"))
    args = ap.parse_args()

    manifest = generate_benchmark(args.lexicon, args.cases_probes, args.out_dir)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
