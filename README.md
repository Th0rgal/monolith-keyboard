# Monolith Keyboard

Clavier Android QWERTY bilingue **FR / EN** conçu from scratch pour le **Motorola Razr 60 Ultra** (Android 15, `arm64-v8a`) :
- **Zéro télémétrie tierce** : aucune permission `android.permission.INTERNET` dans le Manifest.
- **Autocorrection bilingue subtile (style iOS)** : moteur natif C++17 (modèle spatial gaussien 2D par touche + lexique FR/EN/tech ~76k entrées + reranker Transformer bilingue local via `llama.cpp` GGUF), restauration douce des accents/apostrophes sur QWERTY (`agreable → agréable`, `cest → c'est`, `deja → déjà`), protection stricte des mots valides et termes tech, annulation instantanée au Backspace.
- **Ergonomie Razr 60 Ultra** :
  - Rendu custom `Canvas` sub-frame (multi-touch *rollover*, popups d'accents français en appui long, trackpad barre espace, swipe-gauche sur Backspace pour supprimer un mot).
  - Double profil d'affichage : `Display #0` (écran interne `1224×2992`, proportions iOS) & `Display #1` (écran externe `1080×1272`, mode compact respectant la zone des caméras).
  - Haptique Taptic-like via `VibrationEffect.Composition.PRIMITIVE_CLICK`.
  - Parité Light (Alabaster) / Dark (Obsidian) + icône adaptative *Orb Monolith*.
- **Collecte privée locale & boucle de calibration perso** : SQLite local (automatiquement coupé sur mots de passe, OTP, incognito, Bitwarden, Wallet et banques), export JSONL explicite pour recalibrer les hitboxes 2D et fine-tuner le Transformer sur Google Colab.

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
