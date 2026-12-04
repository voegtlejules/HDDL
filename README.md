# Data Pruning via Geometric Coverage in Latent Space

Deep Learning research project investigating the question: **"How much data does a deep learning model actually need?"**

---

## 1. Scientific Framing & Hypotheses

### Research Sub-Question
> *To what extent can geometric subsampling in an unsupervised latent space preserve the performance of a classifier trained on the full dataset, and how do the encoder architecture and selection strategy affect the minimum required data threshold?*

### Operational Definitions
* **Reference Dataset (Vision):** CIFAR-10 ($50,000$ training images of size $32 \times 32$ across $10$ balanced classes; $10,000$ test images).
* **Target Architecture:** ResNet-18 adapted for $32 \times 32$ images, trained without external pre-training to isolate the pure effect of data volume and selection.

### Falsifiable Hypothesis
> *At a fixed retention ratio (specifically 20\%, i.e., 10,000 images), geometric selection in a VAE latent space significantly outperforms random sampling and achieves the similar-performance. In high-pruning regimes (20%), preserving global space coverage (uniform sampling per cluster or k-Center) and central prototypes prevents the performance collapse caused by outlier selection.*

---

## 2. Literature Positioning

Following the unifying taxonomy proposed by **Moser et al. (Jan. 2026)** (building upon the **DeepCore** benchmark, Guo et al., 2022), coreset selection strategies divide into *training-free* (random, geometric), *training-oriented* (uncertainty/difficulty scoring, decision boundary, submodular, gradient matching, bilevel), and *label-free* paradigms:

1. **Failure of Difficulty Scoring at High Pruning Rates:** Moser et al. (2026) and Zheng et al. (ICLR 2023) highlight that scoring methods (*GraNd*, *EL2N*, *DeepFool*) degrade severely when retaining $\le 20\%$ of the data, as they over-select outliers and collapse distributional coverage (reducing the Effective Sample Size).
2. **Geometric Coverage & Prototypicality:** Geometry-based methods (*k-Center Greedy*, Sener & Savarese, 2018) bound generalization error via the covering radius $\delta$, while latent clustering (*K-means*, Sorscher et al., 2022) navigates the trade-off between central prototypes (easy examples) and boundary points (hard examples).
3. **Research Gap Investigated:** Moser et al. note that training-free and label-free geometric selectors depend heavily on embedding quality (typically relying on supervised or foundation backbones). We isolate this dependency by comparing **Convolutional projections, Auto-Encoders (AE), and Variational Auto-Encoders (VAE)** as unsupervised latent spaces prior to *k-Center Greedy* and *K-means* selection.

---

## 3. Experimental Pipeline

The protocol consists of 4 reproducible stages:

1. **Reference Models (Upper & Lower Baselines):**
   * Training a ResNet-18 on $100\%$ of CIFAR-10.
   * Training the same architecture on uniformly random subsets ($5\%, 10\%, 20\%, 50\%$).
2. **Latent Space Construction (Fixed latent dimension $d$):**
   * **Convolutional Projection:** Feature extraction via untrained convolutional layers (zero-cost geometric baseline).
   * **Auto-Encoder (AE):** Non-linear compression optimized solely via pixel reconstruction loss ($\text{MSE}$).
   * **Variational Auto-Encoder (VAE):** Latent space regularized via KL divergence (isotropic Gaussian prior favoring Euclidean $L_2$ distances).
3. **Subset Selection Algorithms:**
   * **k-Center Greedy:** Greedy minimization of the covering radius $\delta$ in latent space.
   * **Global K-means (without difficulty):** Clustering on all $50,000$ latent vectors followed by random intra-cluster sampling, comparing **proportional** (to cluster size) vs. **uniform** (equal samples per cluster) allocation.
   * **Global K-means (with difficulty):** Deterministic selection based on distance to cluster centroids (**center** / easy prototypes vs. **border** / atypical examples).
4. **Evaluation & Analysis:**
   * Training ResNet-18 on each generated subset, logging full test-set accuracy ($10,000$ images) and wall-clock training time across multiple random seeds.
   * Latent geometry diagnostics (cluster purity with respect to ground-truth labels, *a posteriori* class balance).
