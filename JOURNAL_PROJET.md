# Journal du projet UC-Vision AI

Ce fichier résume tout ce qui a été fait, appris et décidé sur le projet : résultats, choix techniques, pièges rencontrés et prochaines étapes. Les détails d'utilisation sont dans [README.md](README.md) (commandes) et [GUIDE_GPU.md](GUIDE_GPU.md) (Kaggle et Colab).

---

## 1. Le problème

- **Tâche :** prédire le **score de Mayo endoscopique (0 à 3)** à partir d'images de coloscopie de rectocolite hémorragique.
- **Données :** LIMUC. Le dossier `train_and_validation_sets.zip` (1.6 Go) fournit **7549 images d'entraînement et 2025 de validation**, découpées **par patient** (aucun patient commun). Le test set officiel compte **1686 images**, de **86 patients** jamais vus. Les images font 352×288.
- **Classes déséquilibrées.** Sur le test : Mayo 0 = 925, Mayo 1 = 464, Mayo 2 = 177, Mayo 3 = 120.
- **Métrique principale : macro-F1.** On suit aussi le QWK (kappa quadratique, standard pour les scores ordinaux), la balanced accuracy et l'accuracy.
- **Plafond réaliste : environ 0.76 à 0.78 de macro-F1 sur le test.** Au-delà, on se heurte au désaccord entre experts eux-mêmes, surtout entre Mayo 0 et 1.

## 2. Historique des résultats

| Étape | Modèle | Val F1 | Test F1 | Test QWK |
|---|---|---|---|---|
| Exp. 1 à 5 (archivées) | DenseNet121, dernier bloc dégelé, CrossEntropy, 224×224 | ≈ 0.67 (plafond) | — | — |
| Exp. 6 | **DenseNet121 ordinal** graine 42, CPU, époque 10 | 0.7211 | 0.727 (argmax) / **0.746** (seuils) | 0.870 |
| | DenseNet121 ordinal graine 1 / graine 2 | — / 0.7220 | — / 0.742 (argmax) | — / 0.868 |
| | Ensemble des 3 DenseNet (seuils) | — | 0.748 | 0.877 |
| GPU Kaggle | ConvNeXt-Tiny, réglages DenseNet (avant correction EMA) | 0.7336 (ép. 2) | — | — |
| | ConvNeXt-Tiny, EMA corrigée, réglages DenseNet | 0.7336 (ép. 2) | 0.708 / 0.718 | 0.857 |
| | **ConvNeXt-Tiny régularisé** (`convnext_reg`) | 0.7302 (ép. 4) | **0.732** / 0.727 | 0.869 |
| | **Ensemble convnext_reg + DenseNet graine 2** | — | **0.7645** (argmax) / 0.751 (seuils) | **0.879** |
| | ConvNeXt régularisé graine 42 (ré-entraîné, reproduit à l'identique) / graine 1 / graine 2 | 0.7302 / 0.7238 / 0.7222 | 0.732 / 0.745 / 0.729 (argmax) | 0.869 / 0.869 / 0.862 |
| | Ensemble 3 ConvNeXt régularisés | — | 0.741 (argmax) / 0.744 (seuils) | 0.873 |
| | Ensemble 3 ConvNeXt + DenseNet graine 2 | — | 0.749 (argmax) / 0.753 (seuils) | 0.877 |
| CPU | **Ensemble 3 DenseNet + 3 ConvNeXt** (tous les modèles) | — | 0.753 (argmax) / **0.761** (seuils) | **0.880** |

**Résultat de référence actuel : macro-F1 0.761, balanced accuracy 0.774, QWK 0.880 sur le test**, avec l'ensemble des 6 modèles (3 DenseNet + 3 ConvNeXt régularisés) et les seuils réglés sur la validation (`results/eval_ensemble6_cpu.log`). Rien n'y a été choisi en regardant le test, c'est donc le chiffre honnête à annoncer. Le 0.7645 (convnext_reg + DenseNet graine 2, argmax) est plus haut, mais le couple et la règle ont été choisis après avoir vu le test : il est optimiste.

## 3. Pourquoi les anciens essais plafonnaient à 0.67

- La CrossEntropy ignore l'ordre 0 < 1 < 2 < 3.
- Seul le dernier bloc était entraîné, avec la BatchNorm gelée et un learning rate trop bas.
- Les images étaient écrasées en 224×224, donc déformées.
- Il n'y avait pas (ou peu) d'augmentation.

## 4. La recette du modèle actuel (`src/train_ordinal.py`)

**Architecture :** un backbone pré-entraîné sur ImageNet, une tête linéaire à 4 sorties, puis un softmax.
- `densenet121` : 8 M de paramètres, tête `Dropout(0.3) → Linear(1024 → 4)`.
- `convnext_tiny` : 28 M de paramètres, stages [3, 3, 9, 3] blocs, tête `LayerNorm → Linear(768 → 4)`.
- `efficientnet_v2_s` : disponible, pas encore testé.

**Perte ordinale :** CrossEntropy pondérée (poids = racine de l'inverse des fréquences, label smoothing 0.05) + **CDW-CE** (class distance weighted CE, alpha = 2). Une erreur 0 → 3 coûte beaucoup plus qu'une erreur 0 → 1.

**Entraînement :**
- Tout le réseau est fine-tuné, BatchNorm comprise.
- AdamW avec 2 learning rates : backbone 1e-4, tête 1e-3.
- 1 époque de warmup, puis une descente du LR en cosinus, mise à jour à chaque batch.
- Gradient clipping à 5, early stopping avec `PATIENCE = 6`.
- AMP (float16) automatique sur GPU.

**Images :** 240×288 par défaut pour DenseNet sur CPU, 288×352 (pleine résolution) sur GPU. Les proportions sont toujours respectées.

**Augmentations :** recadrage aléatoire, retournements horizontal et vertical, rotation de 20°, variations de couleur.

**EMA des poids :** une moyenne glissante, évaluée à partir de l'époque 3. Sa décroissance a un échauffement, `decay = min(0.999, (1+n)/(10+n))`.

**Décision :**
- TTA sur 3 vues (originale, retournement horizontal, retournement vertical).
- Deux règles possibles :
  - (a) **argmax** ;
  - (b) **seuils ordinaux** appliqués à `E[y] = Σ k·p_k`, réglés sur la validation et enregistrés dans le `.pth`.
- Le **choix du meilleur modèle** se fait sur le F1 argmax de validation (le F1 avec seuils est optimiste en validation).

**Ensemble :** moyenne des probabilités et des seuils de plusieurs `.pth`. Chaque checkpoint garde son backbone et sa taille d'image, donc on peut mélanger les architectures.

**Options de la ligne de commande :** `--smoke`, `--seed`, `--epochs`, `--backbone`, `--image-size H W`, `--batch-size`, `--name`, `--backbone-lr`, `--weight-decay`, `--drop-path`.

**Réglage ConvNeXt qui marche :**
```
--backbone convnext_tiny --image-size 288 352 --batch-size 32 --epochs 15
--backbone-lr 5e-5 --weight-decay 0.05 --drop-path 0.2
```

## 5. Ce qu'on a appris (leçons importantes)

1. **Le GPU ne rend pas le modèle meilleur à lui seul,** il permet de tester beaucoup plus d'idées. Une époque prend environ 32 min sur ton CPU, contre environ 2.4 min sur une T4 Kaggle.
2. **Bug de l'EMA avec un decay fixe de 0.999.** Avec un batch de 32, il n'y a que 235 pas par époque. À l'époque 3, l'EMA contenait encore environ 50 % des poids de départ, et le F1 tombait de 0.73 à 0.45. La décroissance avec échauffement a corrigé le problème.
3. **ConvNeXt sur-apprend avec les réglages de DenseNet.** Avec ces réglages, le pic arrivait à l'époque 2 et le test était décevant (0.708 contre 0.734 en validation). En passant à un LR de 5e-5, un weight decay de 0.05 et un drop path de 0.2, le pic arrive à l'époque 4 et le test atteint 0.732, autant que la validation.
4. **Mélanger les familles rapporte plus qu'empiler des graines.** DenseNet + ConvNeXt fait +2.3 points sur le meilleur modèle seul (couple choisi sur le test, donc optimiste), surtout grâce à Mayo 2 (F1 de 0.64 à 0.71). À l'inverse, 3 graines ConvNeXt ne font que +1 point sur une seule (0.744 contre 0.732, avec seuils), et ajouter ensuite un DenseNet redonne +1 point (0.753).
5. **Les erreurs restantes sont presque toutes entre grades voisins** (0↔1 et 2↔3). Le modèle ne confond presque jamais 0 et 3.
6. **Rigueur méthodologique.**
   - Les seuils sont réglés sur la validation, jamais sur le test.
   - Ne pas choisir la règle de décision (argmax ou seuils) ni la composition de l'ensemble **en regardant le test** : sinon le score annoncé est optimiste. Il faut fixer une règle unique pour le rapport et choisir l'ensemble sur la validation.
7. **Dropout et Drop Path.**
   - Le Dropout éteint des neurones de la tête. Il est en place sur DenseNet, mais absent de la tête de ConvNeXt.
   - Le Drop Path saute des blocs résiduels entiers. C'est la bonne régularisation pour ConvNeXt.
   - Le Dropout classique dans les convolutions est déconseillé.

## 6. Workflow Kaggle (et pièges déjà rencontrés)

**Dataset Kaggle privé `test-set-ucvision`.** Il contient :
- `code_et_csv.zip` : le code et les CSV, à refaire après chaque modification du code (commande dans GUIDE_GPU.md) ;
- `train_and_validation_sets.zip` ;
- `test_set.zip` ;
- `ordinal_seed2_best_model.pth`.

**Les cellules du notebook :**
1. Installation : cherche les fichiers dans `/kaggle/input`, décompresse, crée des liens symboliques vers `/kaggle/working/UC_Vision_AI`.
2. `--smoke` : vérification rapide, qui écrit `smoke_best_model.pth` et n'écrase donc rien.
3. Entraînement + `evaluate_ordinal.py`.
4. Copie des `.pth` et des `.csv` à la racine de `/kaggle/working`, et suppression de `data/` et `_unzipped/`.

**Lancement :** **Save Version → Save & Run All (Commit)**. Seul un commit enregistre l'*Output*. Une session interactive n'y laisse rien, et ses fichiers se téléchargent depuis le panneau de droite.

**Pièges déjà rencontrés et leur solution :**

| Symptôme | Cause | Solution |
|---|---|---|
| `forbidden character in name ('\')` | `Compress-Archive` écrit des `\` | zipper avec Python (`p.as_posix()`) |
| ZIP introuvable | Kaggle décompresse les ZIP | le code accepte aussi le dossier décompressé |
| `NameResolutionError` avec pip | Internet désactivé | Settings → Internet ON (téléphone vérifié) |
| `FileExistsError` avec symlink | cellule 1 relancée | fonction `link()` qui remplace le lien |
| `Weights only load failed` | PyTorch ≥ 2.6 et nombres numpy dans le `.pth` | `weights_only=False` + métriques enregistrées en float |
| Smoke test qui écrase `ordinal_best_model.pth` | pas de nom dédié | `--smoke` écrit maintenant `smoke_best_model.pth` |
| Output « empty » | probablement une session non commitée | commit, ou téléchargement depuis le panneau |

**Message sans gravité :** le warning `lr_scheduler.step() before optimizer.step()` vient du GradScaler (AMP) au premier pas.

## 7. Prochaines étapes (par ordre d'intérêt)

1. ✅ *(fait le 10 déc. 2026)* Les 3 `.pth` ConvNeXt sont dans `models/` (le navigateur les avait renommés en `.zip` : ce sont bien les `.pth`, il suffit de renommer), les historiques dans `results/`, et l'ensemble des 6 modèles est évalué : 0.761 avec seuils.
2. ✅ *(fait le 10 déc. 2026)* **Application web** `app/app.py` (Streamlit) + `src/gradcam.py`.
   - Dépôt d'images, score de Mayo (ensemble des 6 modèles, seuils), estimation continue E[y], probabilités, export CSV.
   - Carte Grad-CAM rouge : gradient de E[y] sur la sortie de `model.features`, moyenne des 6 modèles.
   - Opacité × min(1, E/1.5), pour qu'une image saine reste presque sans rouge ; caches noirs masqués.
   - Environ 10 s par image sur CPU. Testée dans le navigateur sur des images Mayo 0, 2 et 3 du test.
   - Piège : le ReLU *inplace* de DenseNet après `features`. Le hook renvoie une copie (`output.clone()`) pour garder les activations intactes.
   - Pistes : déploiement sur Hugging Face Spaces (prévoir les .pth hors GitHub), comparer Grad-CAM++ ou des cartes par classe.
3. **Alléger l'Output Kaggle** : la cellule de copie fait `cp`, donc les modèles sont en double (≈ 750 Mo au lieu de 335). Utiliser `mv` et supprimer `UC_Vision_AI/` à la fin. Télécharger les fichiers un par un, pas « tout ».
4. **Ajouter `--split val` à `evaluate_ordinal.py`** pour choisir l'ensemble sur la validation, puis faire une seule évaluation finale sur le test.
5. **Tester EfficientNetV2-S régularisé,** une 3e famille pour la diversité.
6. **Entraîner sur train + validation** avec un nombre d'époques fixe (≈ 5), soit 25 % de données en plus.
7. En option : Dropout dans la tête de ConvNeXt, Mixup / CutMix, réglage de `CDW_ALPHA` et `CDW_WEIGHT`.

## 8. Organisation des fichiers

- `src/` : le code actuel (`train_ordinal.py`, `evaluate_ordinal.py`, `gradcam.py`, `dataset.py`, `preparation/`).
- `app/app.py` : l'application web Streamlit (`.venv\Scripts\streamlit.exe run app/app.py`).
- `models/` : les `.pth`, non versionnés dans git car trop lourds.
- `results/` : historiques, logs, métriques et prédictions sur le test.
- `anciens_essais/` : expériences 1 à 5.
- `kaggle_upload/` : le zip envoyé à Kaggle.
- `data/raw/` : LIMUC, non versionné. `data/processed/` : les CSV de métadonnées.
- `../images/` (dans AI RCH) : copie identique de `data/raw` (4.2 Go). On peut la supprimer, mais pas encore fait.
- `notebooks/kaggle_train.ipynb` : le notebook Kaggle complet (installation, smoke, entraînement, évaluation, préparation de l'Output).

## 9. Dépôt git

- Dépôt git local dans `UC_Vision_AI/` (branche `main`), destiné à un dépôt **privé** sur GitHub.
- **Exclus** par `.gitignore` : `.venv/`, `data/raw/`, `*.pth`, `kaggle_upload/`, `results/smoke_*`.
- `requirements.txt` donne les versions exactes (Python 3.11.9, torch 2.15.0, torchvision 0.29.2).
- LIMUC : Zenodo, doi:10.5281/zenodo.5827695, licence CC BY 4.0. La source et les citations sont dans le README.
- Fichiers vides retirés : `data/annotations/`. `src/gradcam.py` et `app/app.py` ont été ré-écrits pour de vrai (application web).
- Dépôt GitHub privé : `Kaanakbas-eth-cse/UC_VISION_AI` (renommé sur GitHub ; remote local mis à jour). Chaque commit écrit avec Claude porte la mention « Co-Authored-By: Claude », et le README le remercie aussi (section « Remerciements ») : choix de transparence de l’auteur.
- **Risque :** le projet est dans OneDrive (Bureau synchronisé), qui peut corrompre `.git`. Il est conseillé de le déplacer, par exemple dans `C:\Projets\UC_Vision_AI`, et de recréer le `.venv`.
