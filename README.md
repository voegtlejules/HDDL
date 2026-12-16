# Data Pruning via Geometric Coverage in Latent Space

Deep Learning research project investigating the question: **"How much data does a deep learning model actually need?"**

---

## 1. Scientific Framing & Hypotheses

### Research Sub-Question
> *To what extent can geometric subsampling in an unsupervised latent space preserve the performance of a classifier trained on the full dataset, and how do the encoder architecture and selection strategy affect the minimum required data threshold?*

### Operational Definitions
* **Reference Dataset (Vision):** CIFAR-10 ($50,000$ training images of size $32 \times 32$ across $10$ balanced classes; $10,000$ test images). The official training set is split once into a **pool** of $45,000$ images (where encoders are trained and subsets are selected) and a stratified **validation** set of $5,000$ images ($500$ per class, hyper-parameter tuning only). The **test** set is used only for the final evaluation (see [Data](#data)).
* **Retention ratio:** fraction of the pool kept, e.g. $20\% = 9,000$ images; $100\%$ means the full pool.
* **Target Architecture:** ResNet-18 adapted for $32 \times 32$ images, trained without external pre-training to isolate the pure effect of data volume and selection.

### Falsifiable Hypothesis
> *At a fixed retention ratio (specifically 20\%, i.e., 9,000 images out of the 45,000-image pool), geometric selection in a VAE latent space significantly outperforms random sampling and achieves the similar-performance. In high-pruning regimes (20%), preserving global space coverage (uniform sampling per cluster or k-Center) and central prototypes prevents the performance collapse caused by outlier selection.*

---

## 2. Literature Positioning

Following the unifying taxonomy proposed by **Moser et al. (Jan. 2026)** (building upon the **DeepCore** benchmark, Guo et al., 2022), coreset selection strategies divide into *training-free* (random, geometric), *training-oriented* (uncertainty/difficulty scoring, decision boundary, submodular, gradient matching, bilevel), and *label-free* paradigms:

1. **Failure of Difficulty Scoring at High Pruning Rates:** Moser et al. (2026) and Zheng et al. (ICLR 2023) highlight that scoring methods (*GraNd*, *EL2N*, *DeepFool*) degrade severely when retaining $\le 20%$ of the data, as they over-select outliers and collapse distributional coverage (reducing the Effective Sample Size).
2. **Geometric Coverage & Prototypicality:** Geometry-based methods (*k-Center Greedy*, Sener & Savarese, 2018) bound generalization error via the covering radius $\delta$, while latent clustering (*K-means*, Sorscher et al., 2022) navigates the trade-off between central prototypes (easy examples) and boundary points (hard examples).
3. **Research Gap Investigated:** Moser et al. note that training-free and label-free geometric selectors depend heavily on embedding quality (typically relying on supervised or foundation backbones). We isolate this dependency by comparing **Convolutional projections, Auto-Encoders (AE), and Variational Auto-Encoders (VAE)** as unsupervised latent spaces prior to *k-Center Greedy* and *K-means* selection.

---

## 3. Experimental Pipeline

The protocol consists of 4 reproducible stages:

1. **Reference Models (Upper & Lower Baselines):**
   * Training a ResNet-18 on $100\%$ of the pool ($45,000$ images).
   * Training the same architecture on uniformly random subsets of the pool ($5\%, 10\%, 20\%, 50\%$, i.e. $2,250$ / $4,500$ / $9,000$ / $22,500$ images).
   * Classifier hyper-parameters are tuned once on the validation set, then frozen for every subset.
2. **Latent Space Construction (Fixed latent dimension $d$, encoders trained and applied on the pool only):**
   * **Convolutional Projection:** Feature extraction via untrained convolutional layers (zero-cost geometric baseline).
   * **Auto-Encoder (AE):** Non-linear compression optimized solely via pixel reconstruction loss ($\text{MSE}$).
   * **Variational Auto-Encoder (VAE):** Latent space regularized via KL divergence (isotropic Gaussian prior favoring Euclidean $L_2$ distances).
3. **Subset Selection Algorithms:**
   * **k-Center Greedy:** Greedy minimization of the covering radius $\delta$ in latent space.
   * **Global K-means (without difficulty):** Clustering on all $45,000$ latent vectors of the pool followed by random intra-cluster sampling, comparing **proportional** (to cluster size) vs. **uniform** (equal samples per cluster) allocation.
   * **Global K-means (with difficulty):** Deterministic selection based on distance to cluster centroids (**center** / easy prototypes vs. **border** / atypical examples).
   * **GMM density based selection:** fitting GMM of 10 gaussians model and selecting subset based on the clustering obtained, notion of difficulty iff an image attribution is close to a uniform distribution across clusters (Or none).
   * ***Optional* within-cluster variants (if time permits):** **weighted sampling** with probability $\propto 1/p(z)^\alpha$ (interpolates between random sampling, $\alpha = 0$, and lowest-density selection, large $\alpha$), and **stratified sampling** over difficulty / ambiguity quantiles (equal number of images per stratum, covering the whole difficulty range rather than one extreme).
4. **Evaluation & Analysis:**
   * Training ResNet-18 on each generated subset, logging accuracy on the untouched official test set ($10,000$ images) and wall-clock training time across multiple random seeds.
   * Latent geometry diagnostics (cluster purity with respect to ground-truth labels, *a posteriori* class balance).

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) (Python is installed automatically if needed).

```bash
git clone <repo-url> && cd <repo-name>
uv sync                      # creates .venv/ with the exact versions pinned in uv.lock
```

`uv sync` also installs the project code (`src/hddl/`) as the `hddl` package in editable mode: `import hddl` works from any folder (scripts, notebooks in subfolders), and edits to the code are picked up without reinstalling. In VS Code / Jupyter, select the `.venv` kernel.

All commands are run through `uv run ...`, so there is no need to activate the virtual environment manually.

> On Linux, `torch` and `torchvision` are installed from the PyTorch CPU index (see `[tool.uv.sources]` in `pyproject.toml`) to avoid downloading the CUDA libraries. On macOS, the standard wheels are used and support Apple Silicon (MPS).

## Data

```bash
uv run python -m hddl.data
```

This downloads CIFAR-10 (~170 MB, MD5-checked by torchvision) into `data/` and loads the fixed splits from `splits/`. If `splits/` does not exist yet, the script creates it; it must then be committed once (`git add splits/`) so that everyone uses the same splits. Never use `--force` after that.

| Split | Size | Used for |
|---|---|---|
| `pool` | 45,000 (4,500 per class) | training the encoders (Conv / AE / VAE), computing embeddings, selecting the pruned subsets, training the classifier on them |
| `val` | 5,000 (500 per class) | tuning the classifier's hyper-parameters (never used for encoders or selection) |
| `test` | 10,000 (official test set) | final evaluation only |

`pool` and `val` are disjoint subsets of the official 50,000-image training set (stratified, seed 0).

- `data/` is git-ignored. `splits/` (index files and `cifar10_split_info.json`) is committed, so every team member uses exactly the same splits.
- Check that the `pool_idx_sha1` printed by the script matches the one in `splits/cifar10_split_info.json`.
- All pruning selections are stored as indices into the official 50,000-image CIFAR-10 training set, whose order is fixed.
- To store the images somewhere else (e.g. shared storage on a server):

  ```bash
  CIFAR10_DIR=/path/to/cifar10 uv run python -m hddl.data
  ```

### Loading the data in code

```python
from torch.utils.data import Subset
from hddl.data import get_cifar10, load_split

pool_idx = load_split("pool")                            # indices into the 50k training set
train_ae = Subset(get_cifar10(True, "ae"), pool_idx)     # raw pixels in [0, 1] for the AE / VAE
train_cls = get_cifar10(True, "cls_train")               # augmentation + normalisation
subset = Subset(train_cls, selected_idx)                 # selected_idx = output of a pruning method
test = get_cifar10(False, "cls_eval")

# Or everything at once: (train_ae, train_cls, val_cls, test), restricted to the pool / val splits
from hddl.data import get_cifar10_datasets
train_ae, train_cls, val_cls, test = get_cifar10_datasets()
```

## Trained models (GitHub releases)

Trained models are not committed: they are published as zip files in the [GitHub releases](https://github.com/voegtlejules/HDDL/releases) of the repository.

| Release | Contents (extracted into) |
|---|---|
| `encoders-v1` | `outputs/encoders/`: `ae_conv`, `ae_mlp`, `vae_conv`, `vae_mlp` (d = 128, seed 0), each with `model.pt`, `history.json`, `results.json` and a reconstruction image |
| `resnet18-baseline-v1` | `outputs/runs/resnet18_random_1_s0/`: ResNet-18 trained on 100% of the pool (upper baseline) |

The archives already contain the `outputs/...` paths: extract them **from the repository root**.

```bash
# Linux / macOS / server
for t in encoders-v1 resnet18-baseline-v1; do
    curl -L -o "$t.zip" "https://github.com/voegtlejules/HDDL/releases/download/$t/$t.zip"
    unzip -o "$t.zip" && rm "$t.zip"
done
```

```powershell
# Windows (PowerShell)
foreach ($t in "encoders-v1", "resnet18-baseline-v1") {
    Invoke-WebRequest "https://github.com/voegtlejules/HDDL/releases/download/$t/$t.zip" -OutFile "$t.zip"
    Expand-Archive "$t.zip" -DestinationPath . -Force
    Remove-Item "$t.zip"
}
```

- `outputs/` is git-ignored. `-o` / `-Force` **overwrite** files with the same name: back up any model you retrained locally first.
- When a new release is published, add its tag to the loop above and to the table.
- To publish one, zip the folders **from the repository root** so that the archive keeps the `outputs/...` paths.

## Managing dependencies

```bash
uv add <package>             # then commit pyproject.toml and uv.lock
uv sync                      # after a git pull that changed uv.lock
```