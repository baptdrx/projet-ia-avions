# Détection et classification d'avions sur images satellites

Projet du module « Introduction à l'IA » (IPSA Toulouse).

L'application localise les avions dans une image satellite, puis détermine leur type (20 classes, `A1` à `A20`).

Auteurs : **Baptiste Darroux**, **Thomas Duprat** et **Matthias Delarue**


## Architecture

Deux modèles enchaînés :

```
image 800x800
   |
   v
Faster R-CNN (ResNet50-FPN)  ->  boîtes des avions (une seule classe : "avion")
   |
   v
découpe carrée de chaque boîte (marge de 15 % de chaque côté, redimensionnée en 224x224)
   |
   v
ResNet50  ->  type d'avion (A1 à A20) + confiance
   |
   v
JSON au format demandé / image annotée / interface Streamlit
```

| Brique | Choix | Pourquoi |
|---|---|---|
| Détection | Faster R-CNN ResNet50-FPN, poids COCO (Transfer Learning), 2 classes (fond, avion) | détecteur *two-stage* précis, le FPN aide pour les petits objets (~100 px) |
| Classification | ResNet50, poids ImageNet, nouvelle couche à 20 sorties | Transfer Learning : le jeu d'entraînement est petit |
| Données | split 70 % / 30 % **par image**, stratifié sur la classe la plus rare de l'image (graine 42) | éviter qu'un même avion ou une même image soit en entraînement et en évaluation |

Entraînement :

- **Détection** : 15 epochs, batch 4, SGD (lr 0,005, momentum 0,9, weight decay 5e-4), montée progressive du learning rate (200 itérations) puis décroissance cosinus, retournements horizontal et vertical, précision mixte.
- **Classification** : deux phases (tête seule : 5 epochs à 1e-3, puis fine-tuning de tout le réseau : 10 epochs à 1e-4), Adam, batch 32, perte pondérée par classe (déséquilibre de 107 à 785 exemplaires), augmentation (retournements, rotations quelconques, luminosité et contraste).
- Dans les deux cas, on garde le **dernier** modèle (pas de sélection sur le jeu d'évaluation).
- Les deux scripts enregistrent, à chaque epoch, la perte (et l'accuracy pour le classifieur) sur l'entraînement et sur les 400 images d'évaluation, dans `resultats/historique_classification.csv` et `resultats/historique_detection.csv`. Ces images ne servent qu'à tracer les courbes d'apprentissage.
- Environnement : Python 3.12, PyTorch avec CUDA, GPU RTX 4060 (8 Go). Environ 2 minutes par epoch pour la détection et 10 minutes au total pour la classification.

## Structure du dépôt

```
common.py                  fonctions partagées (lecture des annotations, split, découpe, modèles, inférence)
detection_train.py         entraîne le détecteur          (images + XML -> models/detection.pt)
detection_eval.py          évalue le détecteur            (modèle + images -> JSON, précision / rappel / F1)
classification_train.py    entraîne le classifieur        (images + XML -> models/classification.pt)
classification_eval.py     évalue le classifieur          (modèle + images -> JSON, précision / rappel / F1)
pipeline_predict.py        chaîne complète                (images -> JSON au format du prof)
analyse_donnees.py         analyse du corpus
courbes_apprentissage.py   trace les courbes d'apprentissage (historiques CSV -> images)
app.py                     interface Streamlit
Dockerfile, requirements.txt, .dockerignore
models/                    detection.pt, classification.pt  (Git LFS)
resultats/                 JSON de prédictions, matrice de confusion, courbes d'apprentissage, capture de la page de validation
rapport/                   rapport du projet (PDF)
```

## Récupérer le dépôt et les modèles (Git LFS)

Les modèles (`models/*.pt`) sont stockés avec Git LFS. Il faut l'installer avant de cloner :

```bash
git lfs install
git clone https://github.com/baptdrx/projet-ia-avions.git
```

Si les fichiers `.pt` ne font que quelques octets après le clonage, ce sont des pointeurs LFS : lancer `git lfs pull` dans le dépôt pour télécharger les vrais modèles.

## Installation

Python 3.12 recommandé.

```bash
pip install -r requirements.txt
```

Pour utiliser un GPU NVIDIA, installer PyTorch avec CUDA (voir pytorch.org), par exemple :

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### Données

Les données ne sont pas versionnées. Structure attendue :

```
student-dataset 2/
  images/         images .jpg
  annotations/    annotations Pascal VOC (.xml)
```

Les chemins peuvent être changés avec les variables d'environnement `IMAGES_DIR` et `XML_DIR`, ou avec les options `--images` et `--xml` des scripts.

Le dossier `eval-dataset/` (2 511 images, **sans annotations**) sert uniquement de jeu de test : on lui applique la chaîne complète et on envoie le JSON obtenu à la page de validation de l'enseignant.

## Utilisation

```bash
# Entraînement
python detection_train.py
python classification_train.py

# Courbes d'apprentissage (à partir des historiques enregistrés pendant l'entraînement)
python courbes_apprentissage.py

# Évaluation (écrit un JSON au format du prof et affiche précision, rappel, F1)
python detection_eval.py
python classification_eval.py

# Chaîne complète sur un dossier d'images -> JSON au format du prof
python pipeline_predict.py --images "eval-dataset/images" --out resultats/annotations_predites.json

# Interface graphique
python -m streamlit run app.py
```

L'option `--xml` des scripts d'évaluation accepte un dossier de XML ou un fichier JSON au format du prof, avec `--subset all` pour utiliser toutes les images.

## Format des JSON

```json
{
  "1.jpg": [
    {"class": "A2", "coordinates": {"xmin": 485, "ymin": 427, "xmax": 554, "ymax": 500}}
  ]
}
```

- `detection_eval.py` : la classe est `"avion"` (le détecteur ne connaît pas le type).
- `classification_eval.py` : boîtes de la vérité terrain, classe prédite.
- `pipeline_predict.py` : boîtes détectées, classes prédites (c'est le fichier à envoyer à la page de validation).

## Docker

```bash
docker build -t avions-app .
docker run --rm -p 8501:8501 -v "<dossier du dataset>:/data" avions-app
```

L'application est ensuite disponible sur http://localhost:8501. L'image contient le code et les deux modèles, PyTorch en version processeur ; le dataset est monté au lancement (`/data/images`, `/data/annotations`). Les modèles étant sur Git LFS, il faut les avoir récupérés (`git lfs pull`) avant `docker build`.

## Résultats

### Évaluation interne (400 images, 2 331 avions, jamais vues à l'entraînement)

| | Précision | Rappel | F1 |
|---|---|---|---|
| Détection (IoU >= 0,5, score >= 0,5) | 0,988 | 0,993 | 0,991 |
| Classification (boîtes annotées) | accuracy 0,958 | | F1 macro 0,933 |
| Chaîne complète | | | classification 0,948, global 0,939 |

### Jeu de test (2 511 images, 14 471 avions)

| | Valeur |
|---|---|
| Overall F1 | **0,7726** |
| Détection : précision / rappel / F1 | 0,9878 / 0,9730 / **0,9804** |
| Classification : précision / rappel / F1 | 0,7940 / 0,7821 / **0,7880** |

Classes les plus difficiles sur le jeu de test :

| Classe | Précision | Rappel | F1 | Remarque |
|---|---|---|---|---|
| A5 | 0,47 | 0,86 | 0,61 | 792 faux positifs |
| A13 | 0,87 | 0,46 | 0,61 | 584 faux négatifs |
| A16 | 0,91 | 0,56 | 0,69 | 818 faux négatifs |
| A15 | 0,58 | 0,52 | 0,55 | classe rare, confondue avec A5 |

Fichiers de résultats (dossier `resultats/`) :

- `annotations_predites.json` : prédictions de la chaîne complète sur le jeu de test (même contenu que `annotations_test.json`) ;
- `confusion_classification.png` : matrice de confusion du classifieur sur l'évaluation interne ;
- `historique_classification.csv`, `historique_detection.csv` : perte et accuracy à chaque epoch (entraînement et évaluation interne) ;
- `courbe_classification.png`, `courbe_detection.png` : courbes d'apprentissage tracées avec `courbes_apprentissage.py` ;
- `predictions_detection.json`, `predictions_classification.json` : sorties des scripts d'évaluation interne ;
- `validation_page_v1.png` : capture de la page de validation de l'enseignant.

### Courbes d'apprentissage

Ces courbes viennent d'une réexécution des deux entraînements avec les mêmes paramètres (les résultats ci-dessus sont ceux des modèles d'origine ; la réexécution donne une accuracy de 0,950 contre 0,958 en évaluation interne). Durée : 10 minutes pour le classifieur (15 epochs, environ 40 s par epoch) et 30 minutes pour le détecteur (15 epochs, environ 2 min par epoch).

- **Classifieur** : en phase 1 (dernière couche seule), l'accuracy d'évaluation monte jusqu'à 0,73 ; dès la phase 2 (tout le réseau), elle passe à 0,90 puis reste entre 0,94 et 0,95. La perte d'évaluation ne baisse plus après l'epoch 9 (0,20) alors que la perte d'entraînement descend jusqu'à 0,016 : début de sur-apprentissage.
- **Détecteur** : la perte passe de 0,48 à 0,13 à l'entraînement et de 0,32 à 0,19 à l'évaluation. Les deux courbes restent proches : peu de sur-apprentissage.

![Courbes d'apprentissage du classifieur](resultats/courbe_classification.png)

![Courbes d'apprentissage du détecteur](resultats/courbe_detection.png)

## Analyse et limites

- La **détection généralise très bien** (F1 de 0,98 sur des images nouvelles).
- La **classification chute** de 0,95 (nos images) à 0,79 (jeu de test). Notre évaluation interne était trop optimiste : nos images d'évaluation sont probablement proches de celles d'entraînement (mêmes scènes), alors que le jeu de test en contient de nouvelles. Par exemple, A13 a un rappel de 0,99 en interne et de 0,46 sur le jeu de test, et A16 de 0,96 contre 0,56. Cette explication reste une hypothèse.
- Les types **A15 et A5** sont confondus de façon systématique (A15 : rappel de 0,52 et F1 de 0,55 sur le jeu de test), probablement parce que les avions se ressemblent.
- Pistes non réalisées : réduire la marge de découpe pour limiter l'influence du fond, augmentation de données plus forte, entraînement sur toutes les images, test-time augmentation.
