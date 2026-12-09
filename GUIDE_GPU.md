# Entraîner sur GPU pour améliorer le modèle

Sur ton CPU, une époque prend environ **32 minutes**. Sur un GPU (même gratuit), elle prend **quelques minutes**. Le GPU ne rend pas le modèle meilleur à lui seul : il permet de **tester beaucoup plus d'idées**, et c'est ça qui fait gagner des points.

## 1. Quel GPU utiliser ?

| Option | Coût | GPU | Remarques |
|---|---|---|---|
| **Kaggle Notebooks** | gratuit | T4 ×2 ou P100 | Quota d'environ 30 h de GPU par semaine. Sessions jusqu'à 12 h, qui peuvent continuer en arrière-plan. **Recommandé pour commencer.** |
| **Google Colab** (gratuit) | gratuit | T4 | Très simple, mais la session peut se couper (inactivité, limite de quelques heures) et le GPU n'est pas toujours disponible. |
| **Colab Pro** | ~10 €/mois | T4 / L4 / A100 | Plus stable et plus rapide. |
| **Cluster de ton université** | souvent gratuit pour les étudiants | variable | Renseigne-toi auprès de ton labo ou du service informatique. |
| RunPod, Vast.ai, Lambda | ~0.3 à 1 €/h | au choix | Payé à l'heure, il faut savoir utiliser un terminal Linux. |

Le code fonctionne tel quel sur GPU. `train_ordinal.py` détecte CUDA tout seul et active la précision mixte (environ 2× plus rapide).

## 2. Ce qu'il faut envoyer

Seuls ces fichiers sont nécessaires (environ 2.1 Go). Il ne faut **pas** envoyer `.venv/`, qui ne marche que sous Windows, ni `anciens_essais/`.

```
UC_Vision_AI/
├── src/                                     (tout le dossier)
├── data/processed/                          (les CSV)
├── data/raw/LIMUC/train_and_validation_sets.zip   (1.6 Go)
├── data/raw/LIMUC/test_set.zip              (à créer, voir ci-dessous)
└── models/ordinal*_best_model.pth           (seulement pour comparer ou faire un ensemble)
```

Pour zipper le test set, **n'utilise pas `Compress-Archive`**. Il écrit les chemins avec des `\`, et Kaggle les refuse avec l'erreur *"forbidden character in name"*. Utilise plutôt Python, qui écrit des `/` :

```powershell
cd "C:\Users\kaan7\OneDrive\Desktop\AI RCH\UC_Vision_AI\data\raw\LIMUC"; ..\..\..\.venv\Scripts\python.exe -c "import zipfile,pathlib; z=zipfile.ZipFile('test_set.zip','w',zipfile.ZIP_DEFLATED); [z.write(p,p.as_posix()) for p in sorted(pathlib.Path('test_set').rglob('*')) if p.is_file()]; z.close()"
```

Le fichier `test_set.zip` de 302 Mo a déjà été recréé de cette façon. `train_and_validation_sets.zip` utilise déjà des `/`, il n'y a rien à faire.

- **Colab** : mets le dossier `UC_Vision_AI` (avec seulement le contenu ci-dessus) dans ton Google Drive, dans `MyDrive/UC_Vision_AI`.
- **Kaggle** : onglet *Datasets* → *New Dataset*, puis glisse les mêmes fichiers. Le dataset doit rester **privé** : LIMUC a sa propre licence. Il sera disponible dans `/kaggle/input/<nom-du-dataset>/`.

## 3. Cellules du notebook (Colab)

Dans Colab, va dans *Exécution* → *Modifier le type d'exécution* → **GPU T4**.

```python
# Cellule 1 : vérifier le GPU
!nvidia-smi
```

```python
# Cellule 2 : récupérer le projet depuis Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Copier sur le disque local de Colab : lire le ZIP depuis Drive est très lent
!rsync -a --exclude 'models' /content/drive/MyDrive/UC_Vision_AI/ /content/UC_Vision_AI/
!mkdir -p /content/UC_Vision_AI/models
!cp /content/drive/MyDrive/UC_Vision_AI/models/*.pth /content/UC_Vision_AI/models/ 2>/dev/null || true
!cd /content/UC_Vision_AI/data/raw/LIMUC && unzip -q -o test_set.zip
!pip -q install iterative-stratification
```

```python
# Cellule 3 : vérification rapide (1 minute)
%cd /content/UC_Vision_AI/src
!python train_ordinal.py --smoke
```

```python
# Cellule 4 : un vrai entraînement (exemple : ConvNeXt-Tiny en pleine résolution)
!python train_ordinal.py --backbone convnext_tiny --image-size 288 352 --batch-size 32 --epochs 15
```

```python
# Cellule 5 : SAUVEGARDER dans Drive (tout ce qui est sur /content est effacé à la fin de la session)
!mkdir -p /content/drive/MyDrive/UC_Vision_AI/models /content/drive/MyDrive/UC_Vision_AI/results
!cp /content/UC_Vision_AI/models/*.pth /content/drive/MyDrive/UC_Vision_AI/models/
!cp /content/UC_Vision_AI/results/* /content/drive/MyDrive/UC_Vision_AI/results/
```

## 3 bis. Cellules du notebook (Kaggle)

Dans le panneau de droite, choisis *Accelerator* → **GPU T4 x2** (ou P100), puis *Add Input* → ton dataset.

**Kaggle décompresse souvent les ZIP envoyés** : `train_and_validation_sets.zip` peut arriver sous forme de dossier. Le code gère les deux cas. S'il ne trouve pas le ZIP, il lit les images dans le dossier `data/raw/LIMUC/train_and_validation_sets/`. La cellule 1 place donc les données au bon endroit, quel que soit le format.

```python
# Cellule 1 : installer le projet dans /kaggle/working (le seul dossier modifiable)
import glob, os, shutil
import zipfile
INP = '/kaggle/input'                          # cherche dans TOUS les datasets ajoutés en input
UNZ = '/kaggle/working/_unzipped'              # ZIP que Kaggle n'aurait pas décompressés
W = '/kaggle/working/UC_Vision_AI'
LIMUC = f'{W}/data/raw/LIMUC'
os.makedirs(LIMUC, exist_ok=True); os.makedirs(f'{W}/models', exist_ok=True)

def search(pattern):                           # cherche partout (input + ZIP décompressés ici)
    return sorted(glob.glob(f'{INP}/**/{pattern}', recursive=True)
                  + glob.glob(f'{UNZ}/**/{pattern}', recursive=True), key=len)

def link(src, dst):                            # crée un raccourci ; relançable sans erreur
    if os.path.islink(dst): os.remove(dst)
    os.symlink(src, dst)

# Petits ZIP restés compressés (code, test set) -> on les décompresse nous-mêmes
for name in ['code_et_csv.zip', 'test_set.zip']:
    for z in search(name):
        if os.path.isfile(z): zipfile.ZipFile(z).extractall(UNZ)

# 1. Code + CSV
shutil.copytree(search('src')[0], f'{W}/src', dirs_exist_ok=True)
shutil.copytree(search('processed')[0], f'{W}/data/processed', dirs_exist_ok=True)

# 2. Données d'entraînement : le ZIP tel quel, OU le dossier décompressé par Kaggle
z = [p for p in search('train_and_validation_sets.zip') if os.path.isfile(p)]
if z:
    link(z[0], f'{LIMUC}/train_and_validation_sets.zip')
else:
    d = [p for p in search('Mayo 0') if 'train_and_validation_sets' in p and 'test_set' not in p]
    link(os.path.dirname(d[0]), f'{LIMUC}/train_and_validation_sets')

# 3. Test set : un dossier "test_set" qui contient "Mayo 0" ... "Mayo 3"
t = [p for p in search('test_set') if os.path.isdir(f'{p}/Mayo 0')]
if t: link(t[0], f'{LIMUC}/test_set')

# 4. Modèles déjà entraînés (optionnel, pour comparer / faire un ensemble)
for m in search('*.pth'): shutil.copy(m, f'{W}/models/')

!pip -q install iterative-stratification
!ls -la {W}/src {W}/data/processed {LIMUC} {W}/models
!ls "{LIMUC}/test_set" 2>/dev/null; ls "{LIMUC}/train_and_validation_sets" 2>/dev/null
```

**Fichiers à mettre dans ton dataset Kaggle**, tous dans le même dataset ou dans plusieurs, la cellule cherche partout :
- `kaggle_upload/code_et_csv.zip` : le code et les CSV (190 Ko, déjà préparé) ;
- `data/raw/LIMUC/train_and_validation_sets.zip` (1.6 Go) ;
- `data/raw/LIMUC/test_set.zip` ;
- optionnel : `models/*.pth`.

Si tu modifies le code sur ton PC, refais `code_et_csv.zip` et envoie une nouvelle version du dataset.

```python
# Cellule 2 : vérification rapide, puis entraînement
%cd /kaggle/working/UC_Vision_AI/src
!python train_ordinal.py --smoke
!python train_ordinal.py --backbone convnext_tiny --image-size 288 352 --batch-size 32 --epochs 15
```

À la fin, les modèles et les résultats sont dans `/kaggle/working/UC_Vision_AI/models` et `/results`. Pour les récupérer, utilise l'onglet *Output* du notebook, ou *Save Version* → *Save & Run All* : les sorties restent alors disponibles même après la fin de la session.

## 4. Quoi essayer, dans l'ordre

Pour chaque essai, compare le **macro-F1 de validation** affiché à chaque époque, et le QWK. Ne regarde **pas** le test set pour choisir. Le test ne sert qu'**une fois, à la fin**.

| # | Commande | Idée | Gain espéré |
|---|---|---|---|
| 0 | `python train_ordinal.py --epochs 12 --name gpu_ref` | Vérifier qu'on retrouve environ 0.72 en validation sur GPU | référence |
| 1 | `... --image-size 288 352 --name densenet_fullres` | Pleine résolution (aucune perte de détails) | +0 à 1 pt |
| 2 | `... --backbone convnext_tiny --image-size 288 352 --batch-size 32` | Réseau plus moderne | +1 à 3 pts |
| 2 bis | `... --backbone convnext_tiny --image-size 288 352 --batch-size 32 --backbone-lr 5e-5 --weight-decay 0.05 --drop-path 0.2 --name convnext_reg` | ConvNeXt régularisé : avec les réglages par défaut, il sur-apprend dès l'époque 2 (val 0.734, test 0.708) | à mesurer |
| 3 | `... --backbone efficientnet_v2_s --image-size 288 352 --batch-size 32` | Autre réseau fort | +1 à 2 pts |
| 4 | Changer `CDW_ALPHA` (1, 2, 3) et `CDW_WEIGHT` (0.5, 1, 2) en haut de `train_ordinal.py` | Régler la perte ordinale | +0 à 1 pt |
| 5 | Prendre le meilleur réglage avec 3 à 5 graines (`--seed 1`, `--seed 2`, ...) | Ensemble | +1 à 2 pts |
| 6 | Mélanger backbones différents dans l'ensemble | Plus de diversité = meilleur ensemble | +0.5 à 1 pt |

Pour évaluer un ensemble à la fin, tu peux mélanger des backbones. Chaque `.pth` contient son backbone et sa taille d'image :

```python
!python evaluate_ordinal.py ordinal_best_model.pth ordinal_convnext_tiny_seed42_best_model.pth ordinal_efficientnet_v2_s_seed42_best_model.pth
```

**Objectif réaliste :** un macro-F1 d'environ **0.76 à 0.78** sur le test. Au-delà, on touche aux désaccords entre experts eux-mêmes (surtout Mayo 0 contre 1). Un modèle "parfait" n'existe pas sur ce problème.

## 5. Conseils

- **Donne toujours un `--name` aux essais DenseNet.** Sans `--name` ni `--seed`, le script écrit dans `ordinal_best_model.pth` et **écrase ton meilleur modèle**. La cellule 5 le recopierait ensuite dans Drive.
- **Note chaque essai** (commande + F1 de validation) dans un tableau. C'est la base de ton rapport.
- **Ne change qu'une chose à la fois**, sinon tu ne sais pas ce qui a aidé.
- **Si la mémoire GPU déborde** ("CUDA out of memory"), divise `--batch-size` par 2.
- **Si le GPU attend les données** (utilisation faible dans `nvidia-smi`), c'est le décodage des images qui limite. C'est normal sur Colab, qui n'a que 2 cœurs CPU.
- **Les modèles ConvNeXt et EfficientNet ne tournent pas sur ton CPU** en un temps raisonnable. Entraîne-les sur GPU, puis tu peux les évaluer sur ton PC (seule l'évaluation est rapide).
