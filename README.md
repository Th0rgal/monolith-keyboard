# Monolith Keyboard

Clavier Android QWERTY bilingue **FR / EN** conçu from scratch pour le **Motorola Razr 60 Ultra** (Android 15, `arm64-v8a`) :
- **Zéro télémétrie tierce** : aucune permission `android.permission.INTERNET` dans le Manifest (uniquement `VIBRATE`).
- **Autocorrection bilingue subtile (style iOS)** : moteur natif C++17 (modèle spatial gaussien 2D par touche + lexique FR/EN/tech ~74k entrées filtré des bruits courts + reranker Transformer bilingue local **33.6M Llama Q8_0 GGUF** via `llama.cpp`, entraîné sur `dgx-spark` sur 200M tokens FR/EN), restauration douce des accents/apostrophes sur QWERTY (`agreable → agréable`, `cest → c'est`, `deja → déjà`), correction des fautes courtes à 2 lettres (`ui → qui`, `jr → je`), protection stricte des mots valides / acronymes (`UI`, `SSH`) / termes tech, annulation instantanée au Backspace.
- **Correcteur orthographique système bilingue FR/EN offline** : `MonolithSpellCheckerService` (lexique seul, < 3 Mo de RAM, gère les élisions françaises `l'`, `d'`, `c'`, `qu'`) remplaçant le correcteur anglais-seul d'Android.
- **Ergonomie Razr 60 Ultra** :
  - Rendu custom `Canvas` sub-frame avec icônes vectorielles nettes (**Shift** contour/plein/Caps Lock, **Backspace**, **Entrée** contextuel), multi-touch *rollover*, touche apostrophe `'` dédiée sur la 2ᵉ rangée à droite du `l` (au-dessus de Backspace, grille 10 colonnes alignée avec le modèle spatial 2D), popups d'accents en appui long (français en 1ʳᵉ position + portugais `ã õ á í ó ú ç` + pan-européens), trackpad barre espace (`FR · EN`), swipe-gauche sur Backspace pour supprimer un mot.
  - Double profil d'affichage : `Display #0` (écran interne `1224×2992`, proportions iOS) & `Display #1` (écran externe `1080×1272`, mode compact respectant la zone des caméras).
  - Palette **Material You dynamique Light / Dark** alignée sur Gboard (Android 12–15), double-tap sur l'app compagnon pour masquer le clavier, synchronisation live des réglages.
  - Haptique calibrée en amplitude (`VibrationEffect.createOneShot`, 6–22 ms, amplitude 32–255).
- **Collecte privée locale & boucle de calibration perso** : SQLite local (automatiquement coupé sur mots de passe, OTP, incognito, Bitwarden, Wallet et banques), export JSONL explicite pour recalibrer les hitboxes 2D et fine-tuner le Transformer.

**Modèle expérimental :** [Monolith LM v2 — FR/EN 34M](training/runs/monolith-fr-en-34m-v2/) (450 M de tokens, poids FP16 via Git LFS). Ce point de contrôle ne remplace pas le modèle installé sur le téléphone.

## Architecture

```
monolith-keyboard/
├── engine/          # Moteur C++17 (spatial_model, lexicon, autocorrect_engine, llama_reranker, JNI)
├── android/         # IME Kotlin (QwertyKeyboardView Canvas, MonolithImeService, DisplayProfile, Telemetry)
├── training/        # Entraînement Transformer bilingue FR/EN (~33.6M Llama) sur Colab A100 -> GGUF
└── tools/           # build_lexicon.py, import_iphone_dict.py, calibrate_from_logs.py, deploy_razr.sh
```

## Build & Déploiement sur Razr 60 Ultra

```bash
# 1. Reconstruire le lexique bilingue si besoin
python3 tools/build_lexicon.py --out android/app/src/main/assets/monolith_lexicon.bin

# 2. Cloner llama.cpp (utilisé par CMake NDK)
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git engine/third_party/llama.cpp

# 3. Compiler l'APK ARM64 (avec le GGUF optionnel dans android/app/src/main/assets/)
cd android && ./gradlew assembleRelease

# 4. Installer et activer sur le Razr 60 Ultra
cd .. && bash tools/deploy_razr.sh
```

## Export depuis l'iPhone / macOS iCloud

Pour importer ton vocabulaire personnel et tes remplacements de texte iOS :
```bash
python3 tools/import_iphone_dict.py \
  --local-dict ~/Library/Spelling/LocalDictionary \
  --text-repl-db ~/Library/KeyboardServices/TextReplacements.db \
  --out personal_lexicon.tsv
```

## Recalibration à partir de tes logs privés

1. Dans l'app **Monolith Keyboard** sur le Razr, clique sur **Exporter logs JSONL**.
2. Récupère `touch_events.jsonl` et `correction_events.jsonl` via `adb pull` / SSH `lean-mesh`.
3. Lance la calibration :
```bash
python3 tools/calibrate_from_logs.py --in-dir ./telemetry_export --out-dir ./calibrated
```
Cela recalcule tes gaussiennes 2D par touche (`spatial_cal_d0.json` / `spatial_cal_d1.json`), affiche ton taux d'annulation Backspace et les top faux positifs, et prépare `personal_finetune.jsonl` pour un micro fine-tune Colab.
