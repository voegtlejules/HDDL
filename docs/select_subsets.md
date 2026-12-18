# Script `scripts/select_subsets.py` : ce qu'il reste à coder

Ce document décrit le script qui transforme les vecteurs z d'un encodeur en **fichiers de sous-ensembles** prêts à être passés au classifieur. Toutes les briques de calcul existent déjà et sont testées. Le script ne fait que les enchaîner, gérer les fichiers et écrire les diagnostics.

---

## 1. Rôle du script

```
compute_embeddings.py ──► outputs/embeddings/<emb>.npy (+ .idx.npy)
                                   │
                                   ▼
                     scripts/select_subsets.py   ◄── À CODER
                     standardisation → clustering (en cache) → score éventuel → sélection
                                   │
                                   ▼
                     outputs/subsets/<...>.npy (+ .json)
                                   │
                                   ▼
               train_classifier.py --subset outputs/subsets/<...>.npy
```

Pour **un** embedding, **une** méthode (K-means ou GMM) et **une** règle de choix, le script produit un sous-ensemble par couple (proportion, seed).

Le tirage aléatoire de référence n'est **pas** concerné : `train_classifier.py --fraction` le fait déjà.

---

## 2. Les briques déjà disponibles (à appeler, pas à réécrire)

| Fonction | Fichier | Rôle |
|---|---|---|
| `standardize(emb, min_var, robust)` → `(x, keep)` | `src/hddl/selection_for_clustering_methods.py` | moyenne 0 et variance 1 par dimension ; retire les dimensions presque constantes |
| `budget_from_fraction(fraction, n)` | idem | nombre d'images, avec la même formule que `random_subset` |
| `cluster_sampling(fit, budget, seed, score, take)` → `(pos, info)` | idem | même nombre d'images par groupe, puis choix dans chaque groupe |
| `to_absolute(pos, idx, budget)` | idem | positions → indices du train de 50k, triés et vérifiés |
| `FITS["kmeans" \| "gmm"](x, k, seed, ...)` → `ClusterFit` | `src/hddl/clustering.py` | `fit_kmeans(x, k, seed, n_init=10)`, `fit_gmm(x, k, seed, pca_dim=32, covariance_type="full", n_init=10)` |
| `ClusterFit.save(stem)` / `ClusterFit.load(stem)` | idem | cache : écrit `<stem>.npz` et `<stem>.json` |
| `SCORES[nom](fit)` → `(N,)` | idem | scores de difficulté (voir la section « SCORES PAR IMAGE » du fichier) |
| `purity(fit, y)` | idem | diagnostic : pureté des groupes par rapport aux vraies classes |
| `load_split("pool")`, `get_cifar10(True).targets` | `src/hddl/data.py` | indices du pool, vraies classes (pour les diagnostics uniquement) |
| `save_json(obj, path)` | `src/hddl/utils.py` | écriture JSON (crée le dossier) |

---

## 3. Entrées et sorties

### Entrées (écrites par `compute_embeddings.py`)
- `outputs/embeddings/<emb>.npy` : float32 de forme (45 000, d) ; la ligne i est l'image i du pool.
- `outputs/embeddings/<emb>.idx.npy` : int64 de forme (45 000,), l'indice absolu de chaque ligne.
- `outputs/embeddings/<emb>.json` : encodeur, checkpoint, d.

### Sorties
**Le cache des clusterings**, un par (embedding, réglages du clustering, seed) :
```
outputs/clusterings/<emb>__<tag>_s<seed>.npz / .json
```

**Les sous-ensembles**, un par (clustering, règle, proportion, seed) :
```
outputs/subsets/<emb>__<tag>__<règle>_f<fraction>_s<seed>.npy / .json
```

- `<tag>` décrit **tous** les réglages qui changent le clustering (voir le piège 1, section 6). Exemples : `kmeans10_ni10`, `gmm10_pca32_full_ni10`, `gmm10_pca32_full_mv0.01_ni10` (VAE). `_ni<n_init>` est toujours présent ; `_robust` / `_mv<min_var>` sont ajoutés quand la standardisation n'est pas celle par défaut.
- `<règle>` vaut `random`, ou `<score>-<take>`, par exemple `centroid_distance-lowest` ou `low_density-highest`.
- `<fraction>` s'écrit avec `f"{fraction:g}"` : `0.05`, `0.2`, `0.5`.

Exemple complet :
```
outputs/subsets/vae_conv_d128_b1_s0__gmm10_pca32_full_mv0.01_ni10__low_density-highest_f0.2_s0.npy
```

### Contenu du JSON d'un sous-ensemble
Il doit suffire pour l'analyse, sans rien recalculer :

| Clé | Contenu |
|---|---|
| `embedding`, `method`, `k`, `seed`, `fraction`, `budget` | l'identité du sous-ensemble |
| `score`, `take` | la règle de choix (`null` / `"random"` sans difficulté) |
| `standardize` | `{"min_var": ..., "robust": ..., "dims_kept": int(keep.sum()), "dims_in": d}` |
| `fit_info` | `fit.info` : inertie ou BIC, variance expliquée par l'ACP, temps du clustering… |
| `per_cluster` | le quota de chaque groupe (renvoyé par `cluster_sampling`) |
| `class_counts` | le nombre d'images par vraie classe dans le sous-ensemble (**diagnostic d'équilibre des classes**) |
| `purity` | la pureté du clustering (diagnostic) |
| `selection_time_s` | le temps de la sélection seule (le coût de la méthode) |

---

## 4. Arguments en ligne de commande

| Argument | Défaut | Rôle |
|---|---|---|
| `--embedding` | obligatoire | nom de l'embedding (le nom de fichier sans extension) |
| `--method` | obligatoire | `kmeans` ou `gmm` |
| `--k` | obligatoire | nombre de groupes : **10** (= nombre de classes) pour K-means comme pour le GMM |
| `--fractions` | `0.05 0.1 0.2 0.5` | proportions du pool (plusieurs valeurs possibles) |
| `--seeds` | `0` | seeds (plusieurs valeurs possibles) ; chacune donne un clustering et un tirage |
| `--take` | `random` | `random`, `lowest` ou `highest` |
| `--score` | aucun | nom dans `SCORES` ; **obligatoire** si `--take` n'est pas `random` |
| `--min-var` | `0` | seuil de `standardize` (0,01 pour le VAE uniquement) |
| `--robust` | désactivé | standardisation robuste |
| `--pca-dim` | `32` | GMM uniquement |
| `--covariance` | `full` | GMM uniquement (`full` choisi au BIC, voir `docs/avancement_vision.md`) |
| `--n-init` | `10` | nombre de relances du K-means / GMM depuis des points de départ différents (on garde la meilleure) ; à inclure dans `<tag>` (`_ni10`) |
| `--threads` | aucun | limite de threads pour scikit-learn (serveur : ne pas dépasser 64 au total) |
| `--refit` | désactivé | refaire le clustering même s'il est en cache |
| `--overwrite` | désactivé | réécrire un sous-ensemble qui existe déjà |
| `--allow-partial` | désactivé | accepter un embedding qui ne couvre pas tout le pool (calculé avec `--limit`, pour les tests uniquement) |
| `--embeddings-dir`, `--output-dir` | `outputs/embeddings`, `outputs` | dossiers |

Reprendre le même début de fichier que les autres scripts :
```python
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # fallback if the hddl package is not installed
```

---

## 5. Déroulé du script

```python
def main():
    args = parse_args()
    # 0. Vérifier les arguments AVANT tout calcul
    #    - take != "random" sans --score -> erreur
    #    - score incompatible avec la méthode (ex. centroid_distance avec gmm) -> erreur
    #      (petit dict SCORE_METHOD = {"centroid_distance": "kmeans", ..., "low_density": "gmm"})

    # 1. Charger et vérifier les entrées
    emb = np.load(emb_dir / f"{args.embedding}.npy")
    idx = np.load(emb_dir / f"{args.embedding}.idx.npy")
    #    - len(emb) == len(idx), pas de NaN
    #    - np.array_equal(idx, load_split("pool")), sinon erreur
    #      (embedding calculé avec --limit : n'accepter que si --allow-partial)

    # 2. Standardiser une seule fois
    x, keep = standardize(emb, args.min_var, args.robust)

    # 3. Vraies classes : UNIQUEMENT pour les diagnostics, jamais passées à la sélection
    y = np.asarray(get_cifar10(True).targets)[idx]

    for seed in args.seeds:
        # 4. Clustering : charger depuis le cache, ou le calculer puis le sauvegarder
        stem = out / "clusterings" / f"{args.embedding}__{tag}_s{seed}"
        if Path(f"{stem}.npz").exists() and not args.refit:
            fit = ClusterFit.load(stem)          # + vérifier que fit.info contient les mêmes réglages
        else:
            with threadpool_limits(args.threads):
                fit = FITS[args.method](x, args.k, seed, **fit_kwargs)
            fit.info.update(purity=purity(fit, y), standardize=..., embedding=args.embedding)
            fit.save(stem)

        # 5. Score éventuel, calculé une fois par clustering
        score = SCORES[args.score](fit) if args.score else None

        for fraction in args.fractions:
            # 6. Sélection
            budget = budget_from_fraction(fraction, len(idx))
            t0 = time.time()
            pos, info = cluster_sampling(fit, budget, seed, score, args.take)
            sel = to_absolute(pos, idx, budget)
            # 7. Écrire le .npy et le .json (section 3), puis une ligne de résumé :
            #    nom du fichier, budget, quotas min/max par groupe, classes min/max
```

`threadpool_limits` vient de `threadpoolctl`, qui est installé avec scikit-learn.

---

## 6. Pièges à éviter

1. **La clé du cache doit contenir tous les réglages.** Un clustering fait avec `--robust` ou `--pca-dim 16` ne doit **jamais** être relu pour une commande sans ces options : ce serait une erreur silencieuse. Donc mettre tous ces réglages dans `<tag>` **et** les écrire dans `fit.info`. Au rechargement, comparer, et lever une erreur s'ils diffèrent.
2. **Les indices viennent de `<emb>.idx.npy`.** Ne jamais refaire la correspondance avec `load_split("pool")` : c'est le fichier écrit avec les embeddings qui garantit l'ordre des lignes. `load_split` sert seulement à **vérifier**.
3. **Aucune vraie classe dans la sélection.** `y` ne sert qu'à `purity` et `class_counts`. Il ne doit jamais être passé à `cluster_sampling`.
4. **Une seule seed pour tout.** La même seed sert au clustering et au tirage. À l'entraînement, utiliser la même seed (`train_classifier.py --seed`) pour garder des noms de runs cohérents.
5. **`fraction = 1.0` est inutile** : toutes les méthodes renvoient alors le pool entier. La refuser, ou la sauter avec un message.
6. **Ne pas réécrire en silence.** Si le `.npy` existe déjà et que `--overwrite` n'est pas donné, le sauter en le signalant.
7. **Reproductibilité entre machines.** K-means et le GMM peuvent donner des résultats très légèrement différents selon le nombre de threads. Pour que tout le groupe entraîne sur **exactement** les mêmes images, générer les sous-ensembles **une seule fois** (sur le serveur) et partager les `.npy`. Ils sont légers : 9 000 indices font environ 70 ko. `outputs/` est ignoré par git ; s'il faut les versionner, décider ensemble d'un dossier commité (comme `splits/`).

---

## 7. Comment vérifier que le script marche

1. **Test rapide sur un petit embedding** :
   ```bash
   uv run python scripts/compute_embeddings.py --encoder random_conv --seed 0 --limit 2000 --name smoke
   uv run python scripts/select_subsets.py --embedding smoke --method gmm --k 10 --fractions 0.2 --allow-partial
   ```
2. **Contrôles sur les fichiers produits :**
   - taille du `.npy` = `budget` ; indices triés, sans doublon, tous dans le pool, aucun dans la validation ;
   - dans le JSON, `sum(class_counts) == budget` et `sum(per_cluster) == budget` ;
   - relancer la même commande avec `--overwrite` donne **exactement** le même fichier (comparer avec `np.array_equal`) ;
   - un clustering en cache est bien relu (le temps chute), et `--robust` crée un **nouveau** cache.
3. **Chaîne complète :**
   ```bash
   python scripts/train_classifier.py --subset outputs/subsets/<...>.npy --epochs 1
   ```
   `get_loaders` refuse tout sous-ensemble qui touche la validation : c'est un dernier garde-fou.

Les tests de la sélection, qui passent sur `selection_for_clustering_methods.py`, peuvent servir de modèle pour un `tests/test_select_subsets.py`.

---

## 8. Commandes attendues une fois le script écrit

```bash
# GMM, tirage au hasard dans chaque groupe, 4 proportions, 3 seeds
python scripts/select_subsets.py --embedding vae_conv_d128_b1_s0 --method gmm --k 10 --seeds 0 1 2

# K-means : centre (prototypes) et bord (atypiques), à 20 % d'abord
python scripts/select_subsets.py --embedding vae_conv_d128_b1_s0 --method kmeans --k 10 \
    --fractions 0.2 --score centroid_distance --take lowest
python scripts/select_subsets.py --embedding vae_conv_d128_b1_s0 --method kmeans --k 10 \
    --fractions 0.2 --score centroid_distance --take highest

# GMM : images les plus ambiguës
python scripts/select_subsets.py --embedding vae_conv_d128_b1_s0 --method gmm --k 10 \
    --fractions 0.2 --score posterior_margin --take highest
```

Puis l'entraînement sur chaque sous-ensemble produit. Sur le serveur, `scripts/gmm_launch.sh` lance `train_classifier.py` en arrière-plan :
```bash
for f in outputs/subsets/vae_conv_d128_b1_s0__gmm10_pca32_full_mv0.01_ni10__random_f0.2_s*.npy; do
    s=${f##*_s}; s=${s%.npy}
    bash scripts/gmm_launch.sh cpu --threads 16 --subset "$f" --seed "$s"
done
```
Attention à ne pas dépasser 64 threads au total sur le serveur (4 runs × 16 threads).

La sélection elle-même est rapide (de quelques secondes à quelques minutes par embedding). Elle peut tourner directement avec `nohup`, sans passer par `gmm_launch.sh`, qui ne lance que le classifieur.

---

## 9. Plus tard (hors du script de base)

- **k-Center Greedy** est codé (`src/hddl/kcenter.py`) et n'utilise pas de clustering. Le plus simple pour le script : appeler `select_subset(method, emb, idx, fraction=..., seed=..., ...)` de `src/hddl/selection.py`, qui couvre `random`, `kcenter`, `kmeans` et `gmm` (vérification des arguments, standardisation, sélection, indices absolus) ; on peut lui passer un `ClusterFit` en cache avec `fit=`. Pour `kcenter`, `info["radius"]` (rayon de couverture) est à écrire dans le JSON.
- **Les tirages optionnels** (pondéré ∝ 1/p(z)^α, par strates), décrits au point 7 de la section « SCORES PAR IMAGE » de `clustering.py`, se brancheront via `--take weighted --alpha ...`.

---

## 10. Liste de contrôle

- [ ] arguments de la section 4, avec les vérifications de l'étape 0
- [ ] chargement et vérification de l'embedding et de `.idx.npy`
- [ ] clustering en cache, avec une clé complète et une vérification des réglages au rechargement
- [ ] sélection pour chaque (seed, proportion), avec écriture du `.npy` et du `.json`
- [ ] diagnostics : `purity`, `class_counts`, `per_cluster`, temps
- [ ] test rapide sur `--limit 2000`, puis contrôles de la section 7
- [ ] `train_classifier.py --subset ... --epochs 1` sur un fichier produit
- [ ] ajouter le script à l'arbre de la section 2 de `docs/avancement_vision.md`
