"""Clusterings of the pool embeddings (K-means, GMM), with every per-image quantity kept.

A fit is computed once per (embedding, method, K, seed) and cached: selection only needs the
hard labels, but the distances / probabilities are stored too, so that difficulty and ambiguity
based selections (and the diagnostics) can be computed later without refitting.

    K-means : dist  (N, K)  Euclidean distance of every image to every centroid
    GMM     : resp  (N, K)  membership probabilities p(k | z), rows sum to 1
              log_density (N,) log p(z) under the mixture

Row i always refers to the i-th row of the embedding matrix (= pool image i). Inputs are
expected to be standardised already (hddl.selection_for_clustering_methods.standardize).

Difficulty / ambiguity scores: see the section "SCORES PAR IMAGE" below (guide in French).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_ARRAYS = ("labels", "dist", "resp", "log_density")


@dataclass
class ClusterFit:
    method: str                              # "kmeans" | "gmm"
    k: int
    seed: int
    labels: np.ndarray                       # (N,) hard assignment in [0, K)
    dist: np.ndarray | None = None           # kmeans: (N, K)
    resp: np.ndarray | None = None           # gmm: (N, K)
    log_density: np.ndarray | None = None    # gmm: (N,)
    info: dict = field(default_factory=dict)

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=self.k)

    def save(self, stem: str | Path) -> None:
        """Writes <stem>.npz (arrays + metadata) and <stem>.json (metadata, human-readable)."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        meta = {"method": self.method, "k": self.k, "seed": self.seed, "info": self.info}
        arrays = {name: getattr(self, name) for name in _ARRAYS if getattr(self, name) is not None}
        np.savez(f"{stem}.npz", meta=json.dumps(meta), **arrays)
        Path(f"{stem}.json").write_text(json.dumps({**meta, "sizes": self.sizes.tolist()}, indent=2))

    @classmethod
    def load(cls, stem: str | Path) -> "ClusterFit":
        with np.load(f"{stem}.npz") as z:
            meta = json.loads(str(z["meta"]))
            arrays = {name: z[name] for name in _ARRAYS if name in z.files}
        return cls(meta["method"], meta["k"], meta["seed"], info=meta["info"], **arrays)


# --------------------------------------------------------------------------- fits

# n_init: number of restarts from different random starting points; the best one is kept
# (lowest inertia for K-means, highest likelihood for the GMM). Both algorithms stop at a local
# optimum, so more restarts = more chances that different seeds reach the same solution.
def fit_kmeans(x: np.ndarray, k: int, seed: int, n_init: int = 10) -> ClusterFit:
    from sklearn.cluster import KMeans

    t0 = time.time()
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(x)
    return ClusterFit(
        "kmeans", k, seed,
        labels=km.labels_.astype(np.int64),
        dist=km.transform(x).astype(np.float32),
        info={"dim": int(x.shape[1]), "n_init": n_init, "inertia": float(km.inertia_),
              "n_iter": int(km.n_iter_), "fit_time_s": time.time() - t0},
    )


def fit_gmm(x: np.ndarray, k: int, seed: int, pca_dim: int | None = 32,
            covariance_type: str = "full", n_init: int = 10) -> ClusterFit:
    """GMM, after a PCA to `pca_dim` dimensions.

    Default "full": one full covariance per component (each cluster has its own shape and
    orientation). Chosen over "tied" on the real embeddings (K=10, seed 0): much lower BIC on
    vae_conv and ae_conv, balanced cluster sizes, better purity; "tied" put ~50 % of the pool
    in a single component. Other choices: "tied", "diag", "spherical"; compare with info["bic"]
    (only between fits of the same embedding).
    """
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture

    t0 = time.time()
    info = {"dim_in": int(x.shape[1]), "pca_dim": None}
    if pca_dim and pca_dim < x.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=seed).fit(x)
        x = pca.transform(x)
        info.update(pca_dim=pca_dim, pca_explained_variance=float(pca.explained_variance_ratio_.sum()))
    gmm = GaussianMixture(k, covariance_type=covariance_type, n_init=n_init, random_state=seed).fit(x)
    resp = gmm.predict_proba(x)
    log_density = gmm.score_samples(x)
    info.update(covariance_type=covariance_type, n_init=n_init, converged=bool(gmm.converged_),
                n_iter=int(gmm.n_iter_), bic=float(gmm.bic(x)),
                mean_log_density=float(log_density.mean()), fit_time_s=time.time() - t0)
    return ClusterFit(
        "gmm", k, seed,
        labels=resp.argmax(1).astype(np.int64),
        resp=resp.astype(np.float32),
        log_density=log_density.astype(np.float32),
        info=info,
    )


FITS = {"kmeans": fit_kmeans, "gmm": fit_gmm}


# ###########################################################################################
# ##                                                                                       ##
# ##   SCORES PAR IMAGE  =  la partie "DIFFICULTÉ"                                         ##
# ##   C'est ici qu'on définit et qu'on ajoute les scores de difficulté / d'ambiguïté.     ##
# ##                                                                                       ##
# ###########################################################################################
#
# 1. QU'EST-CE QU'UN SCORE ?
#    Une fonction  score(fit) -> np.ndarray de forme (N,)  : une valeur par image du pool,
#    la ligne i correspondant à la ligne i des embeddings (même ordre que <emb>.idx.npy).
#    CONVENTION : PLUS LE SCORE EST GRAND, PLUS L'IMAGE EST DIFFICILE / ATYPIQUE / AMBIGUË.
#    Les scores n'utilisent JAMAIS les vraies classes (étude label-free).
#
# 2. SUR QUELLES DONNÉES ? (déjà calculées et sauvegardées dans le ClusterFit, rien à refitter)
#    K-means : fit.dist         (N, K)  distance de chaque image à chaque centre
#    GMM     : fit.resp         (N, K)  probabilités d'appartenance p(k | z), lignes de somme 1
#              fit.log_density  (N,)    log p(z), densité du mélange au point z
#    Les deux : fit.labels      (N,)    groupe de chaque image (argmax de resp pour le GMM)
#    -> _require(fit, "dist") renvoie le tableau, ou une erreur claire si la méthode ne l'a pas.
#
# 3. COMMENT UN SCORE SERT À SÉLECTIONNER (src/hddl/selection_for_clustering_methods.py)
#    cluster_sampling(fit, budget, seed, score, take) prend LE MÊME NOMBRE d'images dans chaque
#    groupe, puis, DANS chaque groupe :
#        take="random"  : au hasard (pas de score)              -> sélection "plain"
#        take="lowest"  : les plus petits scores (faciles, prototypes, zones denses)
#        take="highest" : les plus grands scores (difficiles, bord, ambiguës, isolées)
#    Exemple :
#        from hddl.clustering import ClusterFit, SCORES
#        from hddl.selection_for_clustering_methods import cluster_sampling, to_absolute
#        idx = np.load("outputs/embeddings/<emb>.idx.npy")        # ligne i -> indice absolu
#        fit = ClusterFit.load("outputs/clusterings/<emb>__kmeans10_ni10_s0")
#        s = SCORES["centroid_distance"](fit)
#        pos, info = cluster_sampling(fit, 9000, seed=0, score=s, take="lowest")   # "center"
#        sel = to_absolute(pos, idx, 9000)                                         # -> .npy
#
# 4. SCORES DISPONIBLES
#    nom                 méthode  formule                       plage    bas = ...      haut = ...
#    centroid_distance   K-means  d(z, son centre)              [0, ∞)   prototype      bord
#    distance_ratio      K-means  d(1er centre) / d(2e centre)  [0, 1]   net            entre 2 groupes (ambigue)
#    posterior_entropy   GMM      H(p(.|z)) / log K             [0, 1]   sûr            ~uniforme (README) (très ambigue)
#    posterior_margin    GMM      1 - (p_1er - p_2e)            [0, 1]   sûr            hésite entre 2 (ambigue)
#    low_density         GMM      -log p(z)                     ℝ        zone dense     zone vide/outlier (difficile)
#
#    Variantes prévues (README / docs/avancement_vision.md) :
#        K-means "center" = centroid_distance + lowest     K-means "border" = ... + highest
#        GMM "ambiguës"   = posterior_entropy + highest    GMM densité forte / faible = low_density + lowest / highest
#
# 5. AJOUTER UN SCORE (4 étapes)
#    a. écrire  def mon_score(fit: ClusterFit) -> np.ndarray  ci-dessous, en récupérant les
#       tableaux avec _require(fit, "...") ; respecter la convention "grand = difficile" ;
#    b. l'ajouter au dictionnaire SCORES (le nom sert dans les noms de fichiers des sous-ensembles) ;
#    c. vérifier : forme (N,), pas de NaN, et lowest / highest donnent des sous-ensembles disjoints ;
#    d. regarder sa distribution (np.percentile(s, [0, 10, 50, 90, 100])) sur les VRAIS embeddings.
#
# 6. PIÈGES
#    - Les scores vivent dans l'espace du fit : K-means sur les embeddings standardisés (d=128),
#      GMM après ACP (32 dims). Comparer des CLASSEMENTS entre encodeurs, pas des valeurs brutes.
#    - En grande dimension les p(k | z) saturent à 0 / 1 : posterior_entropy peut valoir ~0 pour
#      presque toutes les images. Vérifier la distribution avant de l'utiliser ; sinon
#      posterior_margin ou low_density.
#    - Les ex aequo sont départagés de façon stable (argsort kind="stable") : résultat reproductible.
#
# 7. RESTE À CODER POUR LA DIFFICULTÉ
#    - Le script scripts/select_subsets.py (pas encore écrit) devra prendre --score et --take.
#
#    - OPTIONNEL (noté dans le README) : TIRAGE PONDÉRÉ ∝ 1 / p(z)^α.
#      Ce n'est pas un top-k : on tire au hasard, mais les images des zones vides ont plus de
#      chances d'être prises. C'est un compromis entre take="random" (α = 0) et
#      take="highest" (α très grand). À ajouter comme take="weighted", avec un paramètre `alpha`
#      dans pick_per_cluster et cluster_sampling (selection_for_clustering_methods.py) :
#          s = score[members]                                  # score = low_density(fit)
#          w = np.exp(alpha * (s - s.max()))                   # 1/p(z)^α ; soustraire le max évite l'overflow
#          chosen.append(rng.choice(members, size=n_c, replace=False, p=w / w.sum()))
#      Attention : si α est très grand, beaucoup de poids tombent à 0 et rng.choice échoue
#      ("fewer non-zero entries in p than size") ; dans ce cas, utiliser take="highest".
#
#    - OPTIONNEL (noté dans le README) : TIRAGE PAR STRATES DE DIFFICULTÉ / D'AMBIGUÏTÉ.
#      Couvrir toute la gamme de difficulté plutôt qu'un extrême : dans chaque groupe, découper
#      le score en S quantiles (strates) et prendre le même nombre d'images dans chaque strate.
#      allocate() se réutilise tel quel, en traitant les strates comme des groupes :
#          s = score[members]
#          edges = np.quantile(s, np.linspace(0, 1, S + 1)[1:-1])
#          strata = np.searchsorted(edges, s)                  # strate 0 .. S-1 de chaque membre
#          n_per_strate = allocate(np.bincount(strata, minlength=S), n_c)
#          puis un tirage au hasard de n_per_strate[j] membres dans chaque strate j.
# ###########################################################################################

def _require(fit: ClusterFit, attr: str) -> np.ndarray:
    """Renvoie fit.<attr>, ou une erreur claire si cette méthode ne le fournit pas (ex. dist pour un GMM)."""
    value = getattr(fit, attr)
    if value is None:
        raise ValueError(f"score needs `{attr}`, which a {fit.method} fit does not have")
    return value


def centroid_distance(fit: ClusterFit) -> np.ndarray:
    """K-means. Distance de chaque image au centre de SON groupe.
    Bas = proche du centre = prototype (facile) ; haut = loin du centre = bord (atypique)."""
    dist = _require(fit, "dist")                       # (N, K)
    return dist[np.arange(len(dist)), fit.labels]      # pour chaque ligne i : dist[i, labels[i]]


def distance_ratio(fit: ClusterFit) -> np.ndarray:
    """K-means, ambiguïté. d(centre le plus proche) / d(2e centre le plus proche), dans [0, 1].
    Proche de 0 = nettement dans un groupe ; 1 = à mi-chemin entre deux groupes."""
    d = np.sort(_require(fit, "dist"), axis=1)         # distances triées par ligne : d[:, 0] <= d[:, 1]
    return d[:, 0] / np.maximum(d[:, 1], 1e-12)        # max(..., 1e-12) : pas de division par 0


def posterior_entropy(fit: ClusterFit) -> np.ndarray:
    """GMM, ambiguïté (la notion du README). Entropie de p(k | z) divisée par log K, dans [0, 1].
    0 = sûr de son groupe ; 1 = probabilités uniformes sur tous les groupes."""
    p = _require(fit, "resp").astype(np.float64)       # (N, K), lignes de somme 1
    h = -(p * np.log(np.clip(p, 1e-12, None))).sum(1)  # clip : log(0) -> 0 * log(1e-12) = 0
    return h / np.log(fit.k)                           # log K = entropie maximale -> ramène dans [0, 1]


def posterior_margin(fit: ClusterFit) -> np.ndarray:
    """GMM, ambiguïté. 1 - (p du 1er groupe - p du 2e), dans [0, 1].
    0 = un groupe domine ; 1 = égalité entre les deux groupes les plus probables.
    """
    p = np.sort(_require(fit, "resp"), axis=1)         # tri croissant : p[:, -1] = la plus grande
    return 1.0 - (p[:, -1] - p[:, -2])


def low_density(fit: ClusterFit) -> np.ndarray:
    """GMM. -log p(z) : bas = région dense de l'espace latent (typique) ; haut = région vide (outlier).
    C'est aussi la base du tirage pondéré ∝ 1 / p(z)^α (voir point 7 ci-dessus)."""
    return -_require(fit, "log_density")


# Registre des scores : nom -> fonction. Ajouter ici tout nouveau score.
SCORES = {
    "centroid_distance": centroid_distance,
    "distance_ratio": distance_ratio,
    "posterior_entropy": posterior_entropy,
    "posterior_margin": posterior_margin,
    "low_density": low_density,
}


# --------------------------------------------------------------------------- diagnostics

def purity(fit: ClusterFit, y: np.ndarray) -> float:
    """Share of images whose class is the majority class of their cluster (labels: diagnostics only)."""
    counts = np.zeros((fit.k, int(y.max()) + 1), dtype=np.int64)
    np.add.at(counts, (fit.labels, y), 1)
    return float(counts.max(1).sum() / len(y))
