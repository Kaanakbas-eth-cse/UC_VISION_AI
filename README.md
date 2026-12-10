# UC-Vision AI : score de Mayo endoscopique (LIMUC)

Classification automatique du **score de Mayo endoscopique (0 à 3)** sur des images de coloscopie de rectocolite hémorragique, avec le dataset LIMUC.

## Meilleur résultat (test set officiel : 1686 images, 86 patients jamais vus)

| Modèle | Macro-F1 | Balanced acc. | Accuracy | QWK |
|---|---|---|---|---|
| Anciens essais (DenseNet121, dernier bloc dégelé) | ~0.67 *(validation)* | ~0.67 | ~0.74 | ~0.80 |
| DenseNet121 ordinal, 1 modèle, seuils | 0.746 | 0.751 | 0.793 | 0.870 |
| Ensemble de 3 DenseNet ordinaux, seuils | 0.748 | 0.759 | 0.797 | 0.877 |
| ConvNeXt-Tiny régularisé (GPU), argmax | 0.732 | 0.732 | 0.795 | 0.869 |
| Ensemble 3 ConvNeXt régularisés (graines 42/1/2), seuils | 0.744 | 0.760 | 0.790 | 0.873 |
| Ensemble 3 ConvNeXt régularisés + DenseNet graine 2, seuils | 0.753 | 0.768 | 0.799 | 0.877 |
| Ensemble ConvNeXt régularisé + DenseNet graine 2, argmax *(choisi sur le test, optimiste)* | 0.7645 | 0.758 | 0.813 | 0.879 |
| **Ensemble 3 DenseNet + 3 ConvNeXt régularisés, seuils** | **0.761** | **0.774** | **0.805** | **0.880** |

Le résultat de référence est la dernière ligne : **tous** les modèles entraînés, et la règle des seuils fixée à l'avance (réglés sur la validation). Rien n'y a été choisi en regardant le test. La ligne 0.7645 est plus haute, mais le couple et la règle argmax ont été choisis après avoir vu le test : ce score est optimiste.

L'historique complet, les leçons et les prochaines étapes sont dans [JOURNAL_PROJET.md](JOURNAL_PROJET.md).

Les seuils de décision sont réglés sur la **validation**, puis appliqués tels quels sur le test.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

## Données

Le dataset **LIMUC** (*Labeled Images for Ulcerative Colitis*, 11 276 images, 564 patients, licence CC BY 4.0) n'est **pas inclus** dans ce dépôt. Il se télécharge sur Zenodo : <https://doi.org/10.5281/zenodo.5827695>.

Place les fichiers ainsi (le code lit le ZIP d'entraînement sans le décompresser) :

```
data/raw/LIMUC/
├── train_and_validation_sets.zip     (1.6 Go, tel quel)
└── test_set/                         (test_set.zip décompressé : dossiers "Mayo 0" ... "Mayo 3")
```

Les CSV de `data/processed/` (chemins des images, patient, score Mayo et découpage train/validation par patient) sont déjà dans le dépôt : pas besoin de relancer `src/preparation/`.

**À citer si tu utilises ce travail :**
- Polat G. et al., *Improving the Computer-Aided Estimation of Ulcerative Colitis Severity According to Mayo Endoscopic Score by Using Regression-Based Deep Learning*, Inflammatory Bowel Diseases 29(9), 2023. doi:10.1093/ibd/izac226
- Polat G. et al., *Class Distance Weighted Cross-Entropy Loss for Ulcerative Colitis Severity Estimation*, MIUA 2022. doi:10.1007/978-3-031-12053-4_12 (la perte CDW-CE utilisée ici)

## Organisation du dossier

```
UC_Vision_AI/
├── README.md               <- ce fichier
├── GUIDE_GPU.md            <- comment entraîner sur GPU (Colab / Kaggle) et quoi essayer
├── JOURNAL_PROJET.md       <- historique des essais, résultats, leçons, prochaines étapes
├── requirements.txt        <- versions exactes des bibliothèques
├── notebooks/
│   └── kaggle_train.ipynb      notebook prêt à importer dans Kaggle (GPU)
│
├── src/                    <- CODE DU MEILLEUR MODELE
│   ├── dataset.py              lecture des images directement dans le ZIP LIMUC
│   ├── train_ordinal.py        entraînement (perte ordinale, EMA, seuils...)
│   ├── evaluate_ordinal.py     évaluation finale sur le test set (1 modèle ou ensemble)
│   └── preparation/            préparation et audit des données (déjà exécutés)
│       ├── prepare_metadata.py        1. liste les images du ZIP -> limuc_metadata.csv
│       ├── split_patients.py          2. découpage train/validation PAR PATIENT
│       ├── create_clean_metadata.py   3. retire les images problématiques -> *_clean.csv
│       ├── verify_clean_metadata.py   4. vérifie : aucun patient commun train/val
│       └── audit_*.py, check_official_duplicates.py   contrôles de qualité
│
├── models/                 <- MODELES (.pth, NON versionnés : trop lourds pour GitHub)
│   ├── ordinal_best_model.pth          DenseNet graine 42
│   ├── ordinal_seed1_best_model.pth    DenseNet graine 1
│   ├── ordinal_seed2_best_model.pth    DenseNet graine 2
│   └── convnext_reg*_best_model.pth    ConvNeXt régularisé (entraînés sur Kaggle)
│
├── results/                <- RESULTATS DU MEILLEUR MODELE
│   ├── ordinal*_history.csv            courbes d'entraînement (1 ligne par époque)
│   ├── train_seed*.log                 logs complets des entraînements
│   ├── test_metrics_*.csv              scores finaux sur le test set
│   └── test_predictions_*.csv          prédiction pour chaque image du test
│
├── anciens_essais/         <- expériences 1 à 5 (code, modèles, résultats), voir son README
├── data/
│   ├── raw/LIMUC/          images LIMUC (NON versionnées, voir « Données »)
│   └── processed/          CSV de métadonnées (chemin image, patient, score Mayo)
└── kaggle_upload/          code_et_csv.zip pour Kaggle (généré, non versionné)
```

## Commandes

Toutes les commandes se lancent depuis le dossier `src/`.

```powershell
cd src
..\.venv\Scripts\python.exe train_ordinal.py --smoke                 # vérification rapide (~1 min)
..\.venv\Scripts\python.exe train_ordinal.py                         # entraînement complet (~32 min/époque sur CPU)
..\.venv\Scripts\python.exe train_ordinal.py --seed 1 --epochs 12    # autre modèle pour l'ensemble
..\.venv\Scripts\python.exe evaluate_ordinal.py                      # test du modèle principal
..\.venv\Scripts\python.exe evaluate_ordinal.py ordinal_best_model.pth ordinal_seed1_best_model.pth ordinal_seed2_best_model.pth
```

## Ce qui a amélioré le modèle (de 0.67 à 0.75)

1. **Perte ordinale (CE + CDW-CE)** : une erreur de 0 → 3 est pénalisée bien plus qu'une erreur de 0 → 1.
2. **Fine-tuning de tout le réseau**, BatchNorm compris.
3. **Images non déformées** : 288×240 au lieu de 224×224.
4. **Augmentations** : retournements, rotations, recadrage, couleurs.
5. **EMA des poids** : la validation est plus stable.
6. **Seuils ordinaux** réglés en validation : environ +2 points de macro-F1.
7. **Ensemble de 3 graines** : résultat plus stable.

**Erreurs restantes :** elles sont presque toutes entre grades voisins (0↔1 et 2↔3). C'est aussi là que les experts eux-mêmes sont souvent en désaccord.

## Remerciements

Projet réalisé avec l'assistance de **Claude** (Anthropic), utilisé pour l'écriture et la révision d'une partie du code (entraînement, évaluation, notebook Kaggle) et de la documentation. Les choix d'expériences, les entraînements et l'analyse des résultats ont été menés par l'auteur.
