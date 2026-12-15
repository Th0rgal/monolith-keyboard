# Monolith Keyboard (`v0.2.16`)

Clavier Android QWERTY bilingue **FR / EN** conçu sur mesure pour le **Motorola Razr 60 Ultra** (Android 15, Snapdragon 8 Elite `arm64-v8a`), **100 % hors-ligne** et **zéro télémétrie**.

## Points clés (`C1b–C6` complétés & déployés)

- **Zéro permission réseau (`0` egress)** : `INTERNET` et `ACCESS_NETWORK_STATE` sont explicitement retirés du Manifest fusionné (`VIBRATE` et `SYSTEM_ALERT_WINDOW` optionnel pour l'aperçu flottant uniquement). Aucune donnée de frappe ne quitte jamais le téléphone.
- **Inférence neuronale locale in-process via [`lean-infer`](https://github.com/Th0rgal/lean-infer/tree/7ff756ed72b0788fbdba0c1bf02309bdbe13c480)** :
  - Remplacement complet de `llama.cpp` / GGUF par un moteur C++17 in-process (`engine/src/linfer_scorer.{h,cpp}`) exécutant notre modèle dense **Monolith LM v2 (`33,563,136` paramètres, 8 couches Llama, `512d`, `8Q/4KV` GQA, `1536` SwiGLU, vocabulaire BPE `16 384` lié)** packé en **HQ8 (`33,0 MiB`, `monolith-v2-hq8.linfer`)** avec `ARMv8.2-A SDOT` et arbre de préfixes partagés (*shared-prefix branch trie*, `14,97×` plus rapide).
  - Parité exacte `540/540` IDs de tokens et couche par couche contre PyTorch / Transformers (`golden_fp32.json`), avec repli atomique instantané (*fail-closed*) sur le lexique binaire (`73 963` entrées FR/EN/tech) si un modèle est absent, annulé ou corrompu.
  - Latence mesurée sur **Razr 60 Ultra** (UID applicatif standard) : **`p50 = 5,6–8,1 ms`**, **`p95 = 9,35 ms`**, **`p99 = 9,6–10,8 ms`** par validation de mot (cible `≤ 22 ms`), chargement à froid `~291–474 ms`, `VmRSS ≈ 222–244 MiB`.
- **Ranker appris monotone `[20 → 64 → 16 → 1]` (`C2 & C3`)** :
  - Entraîné avec masquage des candidats inéligibles et projection monotone par différence de sous-réseaux ReLU ($\partial \text{logit}/\partial x_j \ge 0$ sur les scores spatiaux, fréquentiels et `lean-infer`), parité Python↔C++ bit-exacte (`max_abs_logit_diff = 0.0` sur `3 972` logits).
  - Sur le benchmark scellé `sealed_acceptance` (`5 200` cas stratifiés FR/EN/franglais/tech/élisions/accents) : **`16,25 / 1 000`** changements non désirés (contre `41,25 / 1 000` règles seules et `53,44 / 1 000` règles + LM, IC 95 % `[-30,94, -19,06] / 1k`) et **`82,95 %`** de récupération des fautes (`0 / 400` violations sur les champs/acronymes protégés).
- **Personnalisation locale nocturne opt-in (`C5`)** :
  - `LocalPersonalizationJobService` (`JobScheduler` natif Android avec `NETWORK_TYPE_NONE`, **opt-in désactivé par défaut**, activable dans l'onglet **Stats**) s'exécute uniquement lorsque le téléphone est **en charge, au repos (écran éteint / inactif) et frais (`< 37,5 °C`)**, et s'interrompt immédiatement en cas de débranchement, d'activité utilisateur ou de chauffe.
  - Adapte hors-ligne : (1) les gaussiennes spatiales 2D par écran (`Display #0` interne & `Display #1` externe), (2) le vocabulaire personnel à décroissance temporelle (demi-vie 14 jours, ignorant strictement mots de passe, OTP, incognito, Bitwarden, Wallet et banques), et (3) une tête linéaire personnelle de **17 paramètres** au sommet du ranker C3 (le Transformer `33,6M` reste figé en lecture seule). Promotion atomique uniquement si l'évaluation sur holdout chronologique local ne dégrade aucun mot gardé, avec restauration `.last_good` et effacement en 1 tap.
- **Design Warm Paper / Obsidian & ergonomie Razr 60 Ultra** :
  - App compagnon éditoriale Warm Paper (`#FBFAF6`) / Obsidian (`#141414`), typographies `Michelangelus` + `IBM Plex Sans` + `Lilex`, barre pilule dépolie évitant les caméras de l'écran externe (`Display #1`), icône adaptative Light/Dark/Monochrome en touche mécanique, synchronisation `UiModeManager` sur Razr, aperçu flottant des touches et barre d'outils de sélection au double-tap.

## Architecture du dépôt

```
monolith-keyboard/
├── engine/          # Moteur C++17 (spatial_model, lexicon, linfer_tokenizer, linfer_scorer,
│                    #               candidate_ranker [20->64->16->1], local_personalizer, hexagon_probe, JNI)
├── android/         # IME Kotlin (QwertyKeyboardView, MonolithImeService, MainActivity, LocalPersonalizationWorker,
│                    #             buildType side-by-side .canary + CanaryValidationActivity)
├── training/        # train_bilingual_lm.py (33.6M Llama + reprise atomique + ablations C4 Muon/6L),
│                    # eval_c2/ (benchmark 11 200 cas, train_c3_ranker.py, reçus Razr 60 Ultra)
└── tools/           # build_lexicon.py, train_c3_fast.cpp, c2_c3_runner.cpp, validate_razr_canary.sh
```

## Vérification & Build

```bash
# 1. Tests natifs C++17 (moteur, parité lean-infer F32/HQ8, parité ranker C3, personnalisation C5, fallback C6)
cmake -S engine -B build-host -DCMAKE_BUILD_TYPE=Release -DMONOLITH_BUILD_TESTS=ON
cmake --build build-host -j

# 2. Compiler les APKs ARM64 (Canary côte-à-côte & Release signée) avec le pack lean-infer v2 HQ8 embarqué
cd android
./gradlew -Pmonolith.bundleModelDir=/chemin/vers/apk-model-assets \
  :app:testDebugUnitTest :app:assembleCanary :app:lintVitalRelease :app:assembleRelease

# 3. Validation physique sans perte de données sur Razr 60 Ultra (package .canary isolé)
./tools/validate_razr_canary.sh app-canary.apk 0 ./razr-receipts
```

Voir le registre complet des PRs signées et des reçus matériels dans [`training/eval_c2/razr_validation/FINAL_CAMPAIGN_LEDGER.md`](training/eval_c2/razr_validation/FINAL_CAMPAIGN_LEDGER.md) et [`training/eval_c2/RESULTS.md`](training/eval_c2/RESULTS.md).
