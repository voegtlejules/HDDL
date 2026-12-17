# Partie Vision : avancement

État au 13 décembre 2026 (fin d'après-midi). Ce document résume ce qui a été mis en place pour la partie Vision (CIFAR-10) : données, code, entraînements lancés, choix faits et prochaines étapes.

---

## 1. Rappel de l'objectif

Question du projet : **combien de données faut-il vraiment ?** Côté vision, on entraîne un **ResNet-18** sur des sous-ensembles de CIFAR-10 choisis de différentes façons. On compare ensuite ces sous-ensembles au tirage aléatoire et au modèle entraîné sur toutes les données.

La sélection se fait en deux étapes :

```
45 000 images du pool ──► encodeur ──► 45 000 vecteurs z (d = 128) ──► sélection géométrique ──► k indices ──► ResNet-18
                         (CNN aléatoire / AE / VAE)                    (k-Center, K-means, GMM)
```

L'hypothèse du README : à 20 % des données (9 000 images), une sélection géométrique dans l'espace latent d'un VAE bat nettement le tirage aléatoire. Les méthodes qui couvrent tout l'espace évitent aussi l'effondrement que provoque la sélection d'images atypiques.

---

## 2. Organisation du code

```
src/hddl/                 paquet Python installé par `uv sync` (import hddl)
├── data.py               téléchargement de CIFAR-10, splits figés, transformations
├── loaders.py            chargement en mémoire, sous-ensembles aléatoires, images du pool pour les encodeurs
├── models.py             ResNet-18 adapté aux images 32×32
├── encoders.py           CNN aléatoire, AE et VAE (convolutifs et MLP)
└── utils.py              seed, choix du device, lecture de config, écriture JSON
splits/                   indices pool / val commités (identiques pour tout le groupe)
configs/
├── default.yaml          recette du classifieur
└── encoders.yaml         recette des AE / VAE
scripts/
├── train_classifier.py   entraîne le ResNet-18 sur un sous-ensemble du pool
├── train_encoder.py      entraîne un AE ou un VAE sur le pool
├── compute_embeddings.py calcule les vecteurs z du pool pour un encodeur
└── gmm_launch.sh         lance un entraînement du classifieur en arrière-plan sur le serveur
outputs/                  (ignoré par git) runs, encodeurs, embeddings, logs
```

---

## 3. Données et découpage

Le découpage est fait par `src/hddl/data.py`. Il est **figé et commité** dans `splits/` pour que tout le monde utilise exactement les mêmes images.

| Split | Taille | Rôle |
|---|---|---|
| `pool` | 45 000 (4 500 par classe) | entraîner les encodeurs, calculer les vecteurs z, sélectionner les sous-ensembles, entraîner le classifieur |
| `val` | 5 000 (500 par classe, tirage stratifié, seed 0) | régler les hyperparamètres du classifieur, uniquement |
| `test` | 10 000 (test officiel) | évaluation finale uniquement, calculée une seule fois à la fin de chaque entraînement |

- `pool` et `val` sont deux parties disjointes du train officiel de 50 000 images.
- **Tous les indices** (pool, val, sous-ensembles sélectionnés) sont des positions dans ce train officiel de 50 000 images.
- Vérification : l'empreinte `pool_idx_sha1` doit valoir `ec438db0feea…`. Elle a été vérifiée en local et sur le serveur.
- « 100 % » désigne désormais **le pool complet, soit 45 000 images**, et « 20 % » désigne 9 000 images.
- La normalisation utilise l'écart-type réel par canal, `(0.2470, 0.2435, 0.2616)`, et non les valeurs `(0.2023, 0.1994, 0.2010)` qu'on voit souvent mais qui sont fausses.

Préparer les données (une seule fois) :

```bash
uv run python -m hddl.data
```

---

## 4. Le classifieur : ResNet-18

### Architecture (`src/hddl/models.py`)

C'est un ResNet-18 classique, adapté aux images 32×32 :
- la première convolution est en 3×3, avec un pas de 1 ;
- il n'y a pas de max-pooling au début ;
- la suite comporte 4 étages de 2 blocs résiduels (64, 128, 256 et 512 canaux), une moyenne globale, puis une couche linéaire vers 10 classes.

Il n'y a **aucun pré-entraînement**, pour isoler l'effet du volume et du choix des données.

### Recette (`configs/default.yaml`)

| Paramètre | Valeur |
|---|---|
| Epochs | 200 |
| Batch | 256 |
| Optimiseur | SGD, momentum 0,9, Nesterov |
| Learning rate | 0,1, décroissance en cosinus jusqu'à 0, à chaque pas |
| Weight decay | 5e-4 |
| Augmentation | recadrage aléatoire avec 4 px de bord + miroir horizontal |
| Validation | toutes les 5 epochs, plus à la fin |
| Test | une seule fois, à la fin |

On garde **le même nombre d'epochs** pour tous les sous-ensembles. Un sous-ensemble plus petit fait donc moins de pas d'optimisation. Ce choix reste à confirmer, voir la section 9.

### Chargement en mémoire (`src/hddl/loaders.py`)

Le serveur n'a pas de GPU. Le DataLoader classique de torchvision, qui transforme chaque image avec PIL, limitait la vitesse à environ 180 à 230 images/s. Désormais :
- les images du split sont gardées **en mémoire dans un seul tenseur** ;
- l'augmentation (recadrage et miroir) est faite **sur tout le batch d'un coup**.

Le résultat a été vérifié : chaque image augmentée est bien un recadrage, éventuellement retourné, de l'image d'origine. Un garde-fou empêche aussi qu'un sous-ensemble d'entraînement contienne des images de validation.

### Utilisation

```bash
python scripts/train_classifier.py                         # 100 % du pool
python scripts/train_classifier.py --fraction 0.2 --seed 1  # 20 % du pool tiré au hasard
python scripts/train_classifier.py --subset chemin/vers/indices.npy
```

Sorties dans `outputs/runs/<nom>/` :
- `history.json` : pertes, accuracy, accuracy de validation et temps, à chaque epoch ;
- `results.json` : accuracy de validation et de test finales, accuracy par classe, temps total ;
- `model.pt` : les poids ;
- `train_indices.npy` : les indices utilisés.

---

## 5. Les encodeurs (`src/hddl/encoders.py`)

Les cinq encodeurs transforment une image (pixels dans [0, 1], sans normalisation ni augmentation) en un vecteur z de **dimension d = 128**. Ils sont entraînés **sur le pool uniquement, sans étiquettes**.

| Encodeur | Architecture | Entraînement | Ce que la comparaison isole |
|---|---|---|---|
| `random_conv` | encodeur convolutif | aucun (poids aléatoires, seed fixe) | référence à coût nul |
| `ae_conv` | encodeur + décodeur convolutifs | reconstruction des pixels (MSE) | avec `random_conv` : l'apport de l'apprentissage |
| `ae_mlp` | encodeur + décodeur entièrement connectés | reconstruction (MSE) | avec `ae_conv` : l'apport de la structure spatiale |
| `vae_conv` | comme `ae_conv`, avec un espace latent gaussien | reconstruction + β·KL | avec `ae_conv` : l'apport de la régularisation KL |
| `vae_mlp` | comme `ae_mlp`, avec un espace latent gaussien | reconstruction + β·KL | |

**Architectures :**
- **Convolutif** (environ 0,9 M de paramètres) :
  - encodeur : 3×32×32 → 32×16×16 → 64×8×8 → 128×4×4 → couche linéaire vers d ;
  - décodeur : le chemin inverse, avec des convolutions transposées et une sigmoïde à la fin.
- **MLP** (environ 7,5 M de paramètres) : 3 072 → 1 024 → 512 → d, et le décodeur fait le chemin inverse.
- **VAE :** une seconde tête calcule la log-variance. On échantillonne z pendant l'entraînement, et on utilise la moyenne μ pour calculer les vecteurs z.

**Point important :** `random_conv` est *exactement* l'encodeur de `ae_conv` à l'initialisation. Les deux ont la même architecture, la même dimension d, et donnent des sorties identiques à seed égale (vérifié). Seule la présence de l'entraînement change.

**Recette** (`configs/encoders.yaml`) : 50 epochs, Adam avec lr 1e-3, batchs de 256, β = 1.

### Utilisation

```bash
python scripts/train_encoder.py --model vae --arch conv           # -> outputs/encoders/vae_conv_d128_b1_s0/
python scripts/compute_embeddings.py --encoder random_conv --seed 0
python scripts/compute_embeddings.py --encoder vae_conv --checkpoint outputs/encoders/vae_conv_d128_b1_s0/model.pt
```

- `train_encoder.py` écrit `model.pt`, `history.json`, `results.json` et `recon.png`, qui montre des images d'origine au-dessus de leurs reconstructions.
- `compute_embeddings.py` écrit `outputs/embeddings/<nom>.npy`, une matrice de 45 000 × 128. Un fichier `<nom>.idx.npy` à côté donne, pour chaque ligne, l'indice de l'image dans le train officiel de 50 000 images.

---

## 6. Le serveur GMM

- **Accès :** `ssh gmm`, c'est-à-dire `srv-gmmcalcul21`. Il faut le **VPN INSA**, et la connexion se fait par la clé `~/.ssh/id_ed25519_gmm`, sans mot de passe.
- **Pas de GPU :** 64 cœurs CPU et 251 Go de RAM, partagés avec d'autres utilisateurs.
- **Environnement :** `~/venv`, qui contient PyTorch en version CPU et pyyaml. CIFAR-10 est dans `~/data`.
- **Code :** `~/hddl_projet`. C'est une copie du repo envoyée directement, pas un clone git. `data` y est un lien vers `~/data`.
- **Vitesse mesurée :** une epoch de ResNet-18 sur les 45 000 images, avec des batchs de 256 et 48 threads, prend environ 200 s. Les 200 epochs prennent donc environ 11 h quand la machine n'est pas chargée.

Lancer un entraînement du classifieur en arrière-plan (il continue même si la connexion SSH coupe) :

```bash
cd ~/hddl_projet
bash scripts/gmm_launch.sh cpu --threads 48                  # ResNet-18, 100 % du pool
bash scripts/gmm_launch.sh cpu --threads 16 --fraction 0.2   # sous-ensemble aléatoire de 20 %
tail -f outputs/logs/<date>_cpu.log
```

**Attention :** si le total des threads lancés dépasse les 64 cœurs, tous les jobs ralentissent. C'est ce qui arrive en ce moment : le ResNet est passé d'environ 200 s à environ 330 s par epoch pendant que les encodeurs tournent.

---

## 7. Entraînements en cours

| Run | Lancé | Configuration | État au 13/12, 17:50 |
|---|---|---|---|
| ResNet-18, 100 % du pool, seed 0 | 13/12, 16:21 | 200 epochs, 48 threads | epoch 25/200 ; accuracy d'entraînement 90 %, validation 78 à 83 % (elle fluctue tant que le learning rate est élevé) ; fin prévue vers 4 h 30 le 14/12 |
| `ae_conv` | 13/12, 17:39 | 50 epochs, 3 threads | epoch 18/50, MSE par pixel 0,0059 |
| `ae_mlp` | 13/12, 17:39 | 50 epochs, 3 threads | epoch 23/50, MSE par pixel 0,0118 |
| `vae_conv` | 13/12, 17:39 | 50 epochs, 3 threads, β = 1 | epoch 16/50, MSE par pixel 0,0179, KL 21,3 |
| `vae_mlp` | 13/12, 17:39 | 50 epochs, 3 threads, β = 1 | epoch 22/50, MSE par pixel 0,0228, KL 13,7 |

Premières observations :
- **Le convolutif reconstruit nettement mieux que le MLP** : environ deux fois moins d'erreur, avec 8 fois moins de paramètres.
- **Les deux VAE utilisent bien leur variable latente** : la KL est loin de 0. Il faudra vérifier en fin d'entraînement qu'elle ne retombe pas.

Résultats sur le serveur :
- logs : `~/hddl_projet/outputs/logs/` ;
- classifieur : `outputs/runs/resnet18_random_1_s0/` ;
- encodeurs : `outputs/encoders/<nom>/`.

---

## 8. Décisions prises

| Décision | Raison |
|---|---|
| Découpage pool / val / test, figé et commité | aucun réglage fait en regardant le test, et des données identiques pour tout le groupe |
| 200 epochs pour le classifieur | recette standard, proche de 95 % ; choisie plutôt que 50 epochs malgré le coût sur CPU |
| Batchs de 256 et chargement en mémoire | environ 2,5 fois plus rapide sur CPU qu'un DataLoader avec des batchs de 128 |
| Test calculé une seule fois, à la fin | le score rapporté est celui de la dernière epoch, pas le meilleur obtenu sur le test |
| Même dimension d = 128 pour tous les encodeurs | une comparaison équitable des espaces latents |
| `random_conv` égal à l'encodeur de `ae_conv` à l'initialisation | isoler l'effet de l'entraînement |
| AE et VAE entraînés sans la validation | le README réserve la validation au classifieur |
| Pas d'encodeur pré-entraîné pour l'instant | il a vu des données extérieures, parfois avec des étiquettes, ce qui brouillerait la question « combien de données ? » ; il pourrait servir plus tard de borne haute, à présenter comme telle |

---

## 9. Prochaines étapes

### Calculer les vecteurs z

Calculer les vecteurs z des 45 000 images pour les 5 encodeurs, dès que les AE/VAE ont fini. Pour `random_conv`, faire plusieurs seeds.

### Coder la sélection

Chaque méthode doit produire un fichier `.npy` d'indices pris dans le pool. Les vecteurs sont **standardisés** avant de calculer des distances.

| Méthode | Principe | Variantes |
|---|---|---|
| Aléatoire | tirage uniforme dans le pool | — (déjà disponible dans `train_classifier.py`) |
| k-Center Greedy | ajouter à chaque fois le point le plus éloigné de ceux déjà choisis | — |
| K-means | regrouper les 45 000 vecteurs, puis piocher dans chaque groupe | même nombre d'images par groupe, puis dans chaque groupe : au hasard, centre (`centroid_distance` + `lowest`, prototypes), bord (`centroid_distance` + `highest`, atypiques) |
| GMM (mélange de gaussiennes) | regrouper avec des ellipses ; donne une densité p(z) et des probabilités d'appartenance | même nombre d'images par groupe, puis dans chaque groupe : au hasard, densité forte (`low_density` + `lowest`), densité faible (`low_density` + `highest`) ; *optionnel :* tirage proportionnel à 1/p(z)^α |
| Ambiguïté (GMM et K-means) | écart entre les deux groupes les plus probables, ou rapport des distances aux deux centres les plus proches | les plus ambiguës (`posterior_margin`, `posterior_entropy` ou `distance_ratio` + `highest`) ; *optionnel :* tirage par strates d'ambiguïté |

**K = 10 groupes** (le nombre de classes) pour K-means comme pour le GMM.

Pour le GMM : faire d'abord une ACP vers 32 dimensions, puis un GMM à covariance **`full`** : une matrice de covariance complète **par groupe**, donc chaque groupe a sa propre forme et sa propre orientation. C'est le défaut de `fit_gmm` dans `src/hddl/clustering.py`. `scikit-learn` est maintenant dans les dépendances.

Ce choix a été fait sur les vrais embeddings (K = 10, `n_init` = 10, seed 0 ; l'ACP explique 92 % de la variance pour `vae_conv`, 76 % pour `ae_conv`), en comparant avec `tied` (une seule covariance partagée par tous les groupes) :

| | `vae_conv` tied | `vae_conv` **full** | `ae_conv` tied | `ae_conv` **full** |
|---|---|---|---|---|
| BIC (plus bas = mieux) | 4 652 045 | **4 436 028** | 5 088 572 | **4 785 952** |
| Taille des groupes (min → max) | 530 → 33 126 | 2 419 → 6 854 | 732 → 18 128 | 2 646 → 8 829 |
| Pureté | 0,152 | **0,262** | 0,213 | **0,250** |

`tied` met une grande partie du pool dans un seul groupe (jusqu'à 74 %), ce qui fausse l'allocation uniforme. `full` est meilleur au BIC, qui pénalise pourtant ses paramètres supplémentaires. Le BIC ne sert qu'à comparer des fits **d'un même embedding**, car chaque encodeur donne un espace différent. Le choix est confirmé sur les 5 encodeurs et 3 seeds : `full` gagne au BIC dans 15 cas sur 15 (section 2 du notebook `Computer_Vision/clustering_diagnostics.ipynb`).

`n_init` = 10 relances (défaut de `fit_kmeans` et `fit_gmm`) : chaque fit est au moins aussi bon qu'avec 3 relances, et les groupes de `random_conv` deviennent stables entre seeds. Pour les autres encodeurs, deux seeds peuvent encore donner des découpages différents de qualité quasi égale : il faut **2 à 3 seeds par configuration** (section 6 du notebook).

Premières observations sur ces deux encodeurs :
- les groupes correspondent mal aux classes (pureté de 0,15 à 0,26, contre environ 0,10 pour un regroupement au hasard). Les encodeurs entraînés à reconstruire les pixels regroupent plutôt par couleur et par fond que par objet ;
- la sélection par distance au centre (K-means `centroid_distance`) déséquilibre fortement les classes : il faut toujours regarder `class_counts` ;
- `distance_ratio` est tassé vers 1 (médiane 0,93) et départage mal les images. Les scores d'ambiguïté du GMM (`posterior_margin`) sont plus exploitables.

### Lancer les expériences

- les références aléatoires à 5, 10, 20 et 50 % du pool, avec plusieurs seeds ;
- chaque combinaison encodeur × méthode, à 20 % en priorité.

### Diagnostics

- la pureté des groupes par rapport aux vraies classes, et l'équilibre des classes dans chaque sous-ensemble ;
- la vraisemblance du GMM sur chaque espace latent : on s'attend à ce que le VAE soit le mieux décrit par des gaussiennes ;
- la corrélation de rang entre l'ambiguïté mesurée dans l'espace latent et la confiance du ResNet entraîné sur 100 % : retrouve-t-on la difficulté des images sans étiquettes ?

### Questions encore ouvertes

- **Epochs des sous-ensembles :** garder le même nombre d'epochs, ou le même nombre de pas d'optimisation qu'avec 100 % ?
- **β du VAE :** faut-il en tester plusieurs ?
- **Ordonnancement sur le serveur :** organiser les runs pour ne pas dépasser 64 threads au total.
