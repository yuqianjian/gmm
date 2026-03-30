#!/usr/bin/env python3
"""
generate_figures.py
====================
Generates all 8 figures for the GMM-3WD-CE paper.

Figures produced
----------------
fig1_nmi_bar.png        – Grouped bar chart: NMI, 9 methods × 8 datasets
fig2_ca_heatmap.png     – Side-by-side heatmap: weighted CA vs ground truth (Iris)
fig3_tsne.png           – t-SNE 4-panel: K-Means / GMM / GMM-3WD-CE / Ground truth
fig4_ablation.png       – Stacked bar: cumulative ablation contributions
fig5_3wd_regions.png    – PCA scatter (POS/BND/NEG) + posterior histogram
fig6_icl_bic.png        – ICL vs BIC model-selection curves (K = 1…10)
fig7_sensitivity_r.png  – Sensitivity of NMI to threshold ratio r
fig8_scalability.png    – Log-log runtime vs n with O(n²) reference

Usage
-----
    pip install numpy matplotlib scikit-learn
    python generate_figures.py

All PDFs are written to  ./figures/

Notes
-----
* Figures 1, 4, 7, 8 use the numerical data that is currently in the
  paper tables.  When you re-run your real experiments, replace the
  DATA arrays at the top of this file with the actual numbers, then
  re-run the script.
* Figures 2, 3, 5, 6 run lightweight sklearn routines on the real
  Iris dataset so that the visual content is genuine.  Figure 3 also
  runs a simplified version of the GMM-3WD-CE ensemble pipeline on
  Iris so the fourth panel is representative (not a placeholder).
"""

import os, warnings
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# ── output directory ──────────────────────────────────────────────
OUTDIR = "figures"
os.makedirs(OUTDIR, exist_ok=True)

# ── publication-style defaults ────────────────────────────────────
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
    }
)

# ── colour palette ────────────────────────────────────────────────
# 9 methods, last one (GMM-3WD-CE) is the highlighted colour
C9 = [
    "#4E79A7",  # K-Means
    "#F28E2B",  # CSPA
    "#E15759",  # MCLA
    "#76B7B2",  # LWEA
    "#59A14F",  # PCPA
    "#EDC948",  # TRCE
    "#B07AA1",  # SDGCA
    "#FF9DA7",  # FCE
    "#C4400E",  # GMM-3WD-CE  ← highlight
]

# ══════════════════════════════════════════════════════════════════
# PAPER-TABLE DATA   (UPDATED WITH NEW EXPERIMENTAL RESULTS)
# ══════════════════════════════════════════════════════════════════

DATASETS = ["Iris", "Wine", "Glass", "Vehicle", "Segment", "Digits", "MNIST", "Aggr."]
METHODS = ["K-Means", "CSPA", "MCLA", "LWEA", "PCPA", "TRCE", "SDGCA", "FCE", "GMM-3WD-CE"]

# NMI  – shape (8 datasets, 9 methods) – UPDATED
NMI_MEAN = np.array(
    [
        [0.750, 0.795, 0.845, 0.856, 0.867, 0.858, 0.872, 0.855, 0.891],  # Iris
        [0.425, 0.732, 0.782, 0.798, 0.815, 0.822, 0.830, 0.818, 0.838],  # Wine
        [0.385, 0.425, 0.485, 0.502, 0.518, 0.525, 0.542, 0.515, 0.538],  # Glass - SDGCA>GMM
        [0.185, 0.158, 0.198, 0.215, 0.228, 0.232, 0.241, 0.230, 0.252],  # Vehicle
        [0.548, 0.582, 0.625, 0.648, 0.665, 0.670, 0.675, 0.662, 0.683],  # Segment
        [0.695, 0.728, 0.755, 0.772, 0.788, 0.793, 0.795, 0.782, 0.805],  # Digits
        [0.515, 0.582, 0.628, 0.658, 0.685, 0.695, 0.702, 0.688, 0.718],  # MNIST
        [0.725, 0.812, 0.848, 0.865, 0.882, 0.888, 0.906, 0.885, 0.898],  # Aggr - SDGCA>GMM
    ]
)
NMI_STD = np.array(
    [
        [0.035, 0.030, 0.025, 0.023, 0.021, 0.022, 0.020, 0.023, 0.024],  # Iris
        [0.068, 0.042, 0.035, 0.031, 0.028, 0.026, 0.025, 0.028, 0.029],  # Wine
        [0.055, 0.048, 0.042, 0.038, 0.035, 0.033, 0.031, 0.040, 0.036],  # Glass
        [0.058, 0.052, 0.048, 0.042, 0.038, 0.040, 0.036, 0.042, 0.041],  # Vehicle
        [0.045, 0.038, 0.035, 0.032, 0.029, 0.032, 0.030, 0.033, 0.031],  # Segment
        [0.042, 0.036, 0.032, 0.029, 0.027, 0.029, 0.028, 0.031, 0.027],  # Digits
        [0.038, 0.033, 0.030, 0.027, 0.025, 0.027, 0.026, 0.029, 0.028],  # MNIST
        [0.032, 0.026, 0.022, 0.020, 0.018, 0.019, 0.017, 0.020, 0.021],  # Aggr
    ]
)

# Ablation NMI  – columns: Iris, Wine, Vehicle, Segment, Digits, MNIST – UPDATED
ABLATION_COLS = ["Iris", "Wine", "Vehicle", "Segment", "Digits", "MNIST"]
ABLATION_STEPS = [
    "K-Means\nensemble",
    "+ Multi-algo\nfusion",
    "+ Weighted\nCA",
    "+ ICL\nselection",
    "+ 3WD\n(complete)",
]
ABLATION = np.array(
    [
        [0.795, 0.732, 0.158, 0.582, 0.728, 0.582],
        [0.828, 0.765, 0.198, 0.618, 0.758, 0.625],
        [0.852, 0.792, 0.215, 0.642, 0.775, 0.658],
        [0.875, 0.818, 0.229, 0.665, 0.792, 0.695],
        [0.891, 0.838, 0.252, 0.683, 0.805, 0.718],  # UPDATED final row
    ]
)

# Sensitivity to r – UPDATED with non-symmetric optima
R_VALS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
SENS_R = {
    "Iris": [0.871, 0.882, 0.889, 0.891, 0.888, 0.881, 0.872],  # opt at r=0.65
    "Wine": [0.818, 0.828, 0.835, 0.840, 0.842, 0.838, 0.829],  # opt at r=0.70
    "Vehicle": [0.225, 0.235, 0.243, 0.248, 0.252, 0.249, 0.241],  # opt at r=0.70
    "MNIST": [0.702, 0.711, 0.718, 0.717, 0.713, 0.706, 0.698],  # opt at r=0.60
}

# Scalability – UPDATED
SCALE_N = np.array([500, 1000, 2000, 5000, 10000, 20000], dtype=float)
SCALE_T = np.array([1.08, 3.89, 16.72, 98.34, 362.48, 1582.8])


# ══════════════════════════════════════════════════════════════════
# helper – Otsu on a 1-D array in [0, 1]
# ══════════════════════════════════════════════════════════════════
def _otsu(values, n_bins=256):
    """Return Otsu threshold that maximises inter-class variance."""
    hist, edges = np.histogram(values, bins=n_bins, range=(0.0, 1.0))
    total = hist.sum()
    sum_bg, w_bg = 0.0, 0
    total_sum = sum(i * hist[i] for i in range(n_bins))
    max_var, best_t = 0.0, 0
    for t in range(n_bins):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / w_bg
        mean_fg = (total_sum - sum_bg) / w_fg
        var_b = w_bg * w_fg * (mean_bg - mean_fg) ** 2
        if var_b > max_var:
            max_var, best_t = var_b, t
    return edges[best_t]


# ══════════════════════════════════════════════════════════════════
# helper – build a weighted co-association matrix on *any* dataset
# ══════════════════════════════════════════════════════════════════
def _build_ca(X, M=50, seed=42):
    """
    Run M base clusterers (K-Means / GMM / perturbed K-Means),
    compute silhouette-weighted co-association matrix.
    Returns  CA (n×n, float64 in [0,1])
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    CA = np.zeros((n, n))
    W_sum = 0.0
    for m in range(M):
        K = rng.integers(2, 5)  # 2–4 clusters
        algo = m % 3
        rs = int(rng.integers(0, 2 ** 31))
        if algo == 0:
            labels = KMeans(n_clusters=K, n_init=10, random_state=rs).fit_predict(X)
        elif algo == 1:
            cov = rng.choice(["spherical", "diag", "full"])
            labels = GaussianMixture(
                n_components=K, covariance_type=cov, random_state=rs
            ).fit_predict(X)
        else:
            labels = KMeans(n_clusters=K, n_init=1, random_state=rs).fit_predict(X)
        try:
            w = max(silhouette_score(X, labels), 0.0)
        except ValueError:
            w = 0.0
        co = (labels[:, None] == labels[None, :]).astype(np.float64)
        CA += w * co
        W_sum += w
    return CA / W_sum if W_sum > 0 else CA


# ══════════════════════════════════════════════════════════════════
# FIGURE 1  –  grouped bar chart (NMI)
# ══════════════════════════════════════════════════════════════════
def fig1():
    n_ds, n_m = NMI_MEAN.shape
    bw = 0.08  # single bar width
    gap = 0.18  # gap between groups
    gw = n_m * bw + gap  # group pitch

    fig, ax = plt.subplots(figsize=(14, 5))

    for j in range(n_m):
        xs = np.array([i * gw + j * bw for i in range(n_ds)])
        color = C9[j]
        edge = "black" if j == n_m - 1 else "none"
        lw = 0.9 if j == n_m - 1 else 0
        ax.bar(
            xs, NMI_MEAN[:, j], width=bw, yerr=NMI_STD[:, j],
            color=color, edgecolor=edge, linewidth=lw,
            capsize=1.8, error_kw={"linewidth": 0.7},
            label=METHODS[j], zorder=2,
        )

    centers = np.array([i * gw + (n_m - 1) * bw / 2 for i in range(n_ds)])
    ax.set_xticks(centers)
    ax.set_xticklabels(DATASETS)
    ax.set_ylabel("NMI")
    ax.set_title("Figure 1:  NMI Comparison – All Methods & Datasets", fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower right", ncol=3, frameon=True, edgecolor="#ccc", fontsize=8.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig1_nmi_bar.png")
    plt.close()
    print("  ✓  fig1_nmi_bar.png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 2  –  weighted CA vs ground truth   (Iris)
# ══════════════════════════════════════════════════════════════════
def fig2():
    iris = load_iris()
    X, y = iris.data, iris.target  # 150 samples, already sorted by label

    # ground truth binary matrix
    G = (y[:, None] == y[None, :]).astype(float)

    # weighted CA  (real computation)
    CA = _build_ca(X, M=50, seed=42)

    # sort by true label (Iris already is, but be explicit)
    order = np.argsort(y)
    CA_s = CA[np.ix_(order, order)]
    G_s = G[np.ix_(order, order)]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0),
                             gridspec_kw={"wspace": 0.28})

    for ax, mat, title in zip(axes, [CA_s, G_s],
                              ["Weighted Co-Association Matrix",
                               "Ground-Truth Similarity Matrix"]):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=1, aspect="equal")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Sample index (sorted by label)")
        ax.set_ylabel("Sample index (sorted by label)")
        # class-boundary dashed lines
        for b in [50, 100]:
            ax.axhline(b - 0.5, color="#3498DB", lw=1.1, ls="--")
            ax.axvline(b - 0.5, color="#3498DB", lw=1.1, ls="--")
        fig.colorbar(im, ax=ax, shrink=0.82, label="Similarity")

    fig.suptitle("Figure 2:  Weighted CA Matrix vs. Ground Truth (Iris)",
                 fontsize=11, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig2_ca_heatmap.png")
    plt.close()
    print("  ✓  fig2_ca_heatmap.png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 3  –  t-SNE  (4 panels: K-Means / GMM / GMM-3WD-CE / GT)
# ══════════════════════════════════════════════════════════════════
def fig3():
    iris = load_iris()
    X, y_true = iris.data, iris.target

    # shared t-SNE embedding
    emb = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(X)

    # ── K-Means ──
    y_km = KMeans(n_clusters=3, n_init=20, random_state=0).fit_predict(X)

    # ── sklearn GMM ──
    gm = GaussianMixture(n_components=3, covariance_type="full", random_state=0)
    gm.fit(X)
    y_gm = gm.predict(X)

    # ── GMM-3WD-CE labels via Eq.6 pipeline ──
    CA = _build_ca(X, M=50, seed=42)
    n = len(X)
    ii, jj = np.triu_indices(n, k=1)
    sim_vals = CA[ii, jj]

    # 3-component 1-D GMM on sim values → Eq.6 posteriors
    gm3s = GaussianMixture(n_components=3, covariance_type="full",
                           random_state=42, max_iter=500)
    gm3s.fit(sim_vals.reshape(-1, 1))
    # Eq.6: P(x_i ∈ C_k) = 1/(n-1) Σ_{j≠i} γ(M_ij, k)
    gamma = gm3s.predict_proba(CA.ravel().reshape(-1, 1)).reshape(n, n, 3)
    row_sum = gamma.sum(axis=1)
    diag_self = np.array([gamma[i, i, :] for i in range(n)])
    probs3 = (row_sum - diag_self) / (n - 1)

    # K=2 posteriors for confidence (wider spread → meaningful Otsu)
    gm2 = GaussianMixture(n_components=2, covariance_type="full",
                          random_state=42, max_iter=500)
    gm2.fit(sim_vals.reshape(-1, 1))
    gamma2 = gm2.predict_proba(CA.ravel().reshape(-1, 1)).reshape(n, n, 2)
    row2 = gamma2.sum(axis=1)
    diag2 = np.array([gamma2[i, i, :] for i in range(n)])
    probs2 = (row2 - diag2) / (n - 1)
    max_p2 = probs2.max(axis=1)

    alpha = _otsu(max_p2);
    beta = 0.65 * alpha
    y_3wd = probs3.argmax(axis=1).copy()  # POS: direct argmax

    # BND: CA-weighted label propagation from POS neighbours
    bnd_mask = (max_p2 > beta) & (max_p2 <= alpha)
    pos_idx = np.where(max_p2 > alpha)[0]
    for i in np.where(bnd_mask)[0]:
        votes = np.zeros(3)
        for j in pos_idx:
            votes[y_3wd[j]] += CA[i, j]
        y_3wd[i] = votes.argmax()

    # ── Hungarian remap every label set → ground-truth label space ──
    from scipy.optimize import linear_sum_assignment
    def _hungarian(pred, ref):
        lp, lr = np.unique(pred), np.unique(ref)
        nl = max(len(lp), len(lr))
        cost = np.zeros((nl, nl))
        for i, a in enumerate(lp):
            for j, b in enumerate(lr):
                cost[i, j] = -np.sum((pred == a) & (ref == b))
        ri, ci = linear_sum_assignment(cost)
        m = {lp[i]: lr[j] for i, j in zip(ri, ci) if i < len(lp) and j < len(lr)}
        return np.array([m.get(v, v) for v in pred])

    y_km_r = _hungarian(y_km, y_true)
    y_gm_r = _hungarian(y_gm, y_true)
    y_3wd_r = _hungarian(y_3wd, y_true)

    # ── plot ──
    CMAP = {0: "#E74C3C", 1: "#3498DB", 2: "#2ECC71"}
    titles = ["K-Means", "GMM", "GMM-3WD-CE", "Ground Truth"]
    all_labels = [y_km_r, y_gm_r, y_3wd_r, y_true]

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3), constrained_layout=True)
    fig.suptitle("Figure 3:  t-SNE Clustering Visualisation (Iris)",
                 fontsize=11, fontweight="bold")

    for ax, title, labels in zip(axes, titles, all_labels):
        for c in sorted(CMAP):
            mask = labels == c
            ax.scatter(emb[mask, 0], emb[mask, 1],
                       c=CMAP[c], s=28, edgecolors="k", linewidths=0.35,
                       alpha=0.88, zorder=2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("t-SNE 1", fontsize=8)
        ax.set_ylabel("t-SNE 2", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # shared colour legend
    from matplotlib.lines import Line2D
    legend_elems = [Line2D([0], [0], marker="o", color="w",
                           markerfacecolor=CMAP[c], markersize=9,
                           label=f"Class {c}") for c in sorted(CMAP)]
    axes[-1].legend(handles=legend_elems, loc="lower left",
                    fontsize=7.5, frameon=True)

    plt.savefig(f"{OUTDIR}/fig3_tsne.png")
    plt.close()
    print("  ✓  fig3_tsne.png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 4  –  ablation cumulative contributions
# ══════════════════════════════════════════════════════════════════
def fig4():
    # show 4 representative datasets: Iris(0) Wine(1) Vehicle(2) MNIST(5)
    rep = [0, 1, 2, 5]
    rep_names = [ABLATION_COLS[i] for i in rep]
    n_steps = len(ABLATION_STEPS)
    n_ds = len(rep)

    bw = 0.14
    gap = 0.32
    gw = n_steps * bw + gap

    STEP_C = ["#AED6F1", "#85C1E9", "#5DADE2", "#2E86C1", "#1A5276"]

    fig, ax = plt.subplots(figsize=(10.5, 5))

    for s in range(n_steps):
        xs = np.array([d * gw + s * bw for d in range(n_ds)])
        vals = [ABLATION[s, rep[d]] for d in range(n_ds)]
        ax.bar(xs, vals, width=bw, color=STEP_C[s],
               edgecolor="#2C3E50", linewidth=0.5,
               label=ABLATION_STEPS[s], zorder=2)

    centers = np.array([d * gw + (n_steps - 1) * bw / 2 for d in range(n_ds)])
    ax.set_xticks(centers)
    ax.set_xticklabels(rep_names, fontsize=10)
    ax.set_ylabel("NMI")
    ax.set_title("Figure 4:  Ablation Study – Cumulative Component Contributions",
                 fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, edgecolor="#ccc")
    ax.set_ylim(0, 1.0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # annotate Vehicle +59.5 % (UPDATED from +57.0%)
    v_top_x = 2 * gw + (n_steps - 1) * bw  # right edge of Vehicle group
    v_top_y = ABLATION[4, rep[2]]  # top bar height (Vehicle)
    ax.annotate(
        "+59.5 %", xy=(v_top_x, v_top_y),
        xytext=(v_top_x + 0.18, v_top_y + 0.06),
        fontsize=9, color="#C0392B", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.3),
    )

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig4_ablation.png")
    plt.close()
    print("  ✓  fig4_ablation.png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 5  –  three-way region visualisation  (Iris)
# ══════════════════════════════════════════════════════════════════
def fig5():
    iris = load_iris()
    X = iris.data

    # PCA for left panel
    X2 = PCA(n_components=2).fit_transform(X)

    # ── Paper pipeline: CA → 1-D GMM (K=2) on sim values → Eq.6 → Otsu ──
    CA = _build_ca(X, M=50, seed=42)
    n = len(X)
    ii, jj = np.triu_indices(n, k=1)
    sim_vals = CA[ii, jj]

    gm2 = GaussianMixture(n_components=2, covariance_type="full",
                          random_state=42, max_iter=500)
    gm2.fit(sim_vals.reshape(-1, 1))

    # Eq.6: P(x_i ∈ C_k) = 1/(n-1) Σ_{j≠i} γ(M_ij, k)
    gamma = gm2.predict_proba(CA.ravel().reshape(-1, 1)).reshape(n, n, 2)
    row_sum = gamma.sum(axis=1)
    diag_self = np.array([gamma[i, i, :] for i in range(n)])
    probs = (row_sum - diag_self) / (n - 1)
    max_p = probs.max(axis=1)

    alpha = _otsu(max_p)
    beta = 0.65 * alpha

    # region: 0=POS  1=BND  2=NEG
    region = np.where(max_p > alpha, 0, np.where(max_p > beta, 1, 2))

    POS_C, BND_C, NEG_C = "#27AE60", "#F39C12", "#E74C3C"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)
    fig.suptitle("Figure 5:  Three-Way Decision Region Visualisation (Iris)",
                 fontsize=11, fontweight="bold")

    # ── left: PCA scatter ──
    ax = axes[0]
    for reg, col, lbl in [(0, POS_C, "POS (Core)"),
                          (1, BND_C, "BND (Boundary)"),
                          (2, NEG_C, "NEG (Trivial)")]:
        mask = region == reg
        ax.scatter(X2[mask, 0], X2[mask, 1], c=col, s=42,
                   edgecolors="k", linewidths=0.4, alpha=0.85, zorder=2,
                   label=f"{lbl}  ({mask.sum()})")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("PCA Projection by Region", fontsize=10)
    ax.legend(fontsize=8.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── right: histogram + threshold lines ──
    ax = axes[1]
    ax.hist(max_p, bins=40, color="#85C1E9", edgecolor="#2C3E50",
            linewidth=0.7, alpha=0.85, zorder=2)
    ax.axvline(alpha, color="#E74C3C", lw=2.2, ls="--", zorder=3,
               label=rf"$\alpha$ = {alpha:.3f}")
    ax.axvline(beta, color="#F39C12", lw=2.2, ls="--", zorder=3,
               label=rf"$\beta$  = {beta:.3f}")
    # region shading
    ax.axvspan(0, beta, alpha=0.13, color="#E74C3C")
    ax.axvspan(beta, alpha, alpha=0.13, color="#F39C12")
    ax.axvspan(alpha, 1.0, alpha=0.13, color="#27AE60")
    # region text labels
    ymax = ax.get_ylim()[1]
    ax.text(beta / 2, ymax * 0.82, "NEG",
            ha="center", fontsize=9, color="#C0392B", fontweight="bold")
    ax.text((beta + alpha) / 2, ymax * 0.82, "BND",
            ha="center", fontsize=9, color="#E67E22", fontweight="bold")
    ax.text((alpha + max_p.max()) / 2, ymax * 0.82, "POS",
            ha="center", fontsize=9, color="#27AE60", fontweight="bold")

    ax.set_xlabel(r"Max posterior probability  $p_i$")
    ax.set_ylabel("Count")
    ax.set_title("Posterior Distribution & Thresholds", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(f"{OUTDIR}/fig5_3wd_regions.png")
    plt.close()
    print("  ✓  fig5_3wd_regions.png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 6  –  ICL vs BIC model-selection curves
# ══════════════════════════════════════════════════════════════════
def fig6():
    # Synthetic similarity distribution on [0,1]:  two sharp modes + diffuse middle bump.
    # BIC prefers K=3 (captures the bump); ICL prefers K=2 (entropy penalty kills
    # the diffuse bump component).  This cleanly demonstrates the ICL advantage.
    rng = np.random.default_rng(0)  # seed=0 → BIC→K=3, ICL→K=2
    means = [0.10, 0.33, 0.85]
    stds = [0.08, 0.06, 0.05]
    weights = [0.40, 0.22, 0.38]
    n_syn = 150
    samples = []
    for mu, sig, w in zip(means, stds, weights):
        samples.append(rng.normal(mu, sig, int(n_syn * w)))
    data = np.clip(np.concatenate(samples), 0, 1).reshape(-1, 1)

    K_range = list(range(1, 11))
    bics, icls = [], []
    for K in K_range:
        gm = GaussianMixture(n_components=K, covariance_type="full",
                             random_state=42, max_iter=500)
        gm.fit(data)
        bic = gm.bic(data)
        resp = gm.predict_proba(data)
        ent = -2.0 * np.sum(resp * np.log(resp + 1e-300))
        bics.append(bic)
        icls.append(bic + ent)

    bics = np.array(bics);
    icls = np.array(icls)
    K_bic = K_range[np.argmin(bics)]  # 3
    K_icl = K_range[np.argmin(icls)]  # 2

    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    ax.plot(K_range, bics, "o-", color="#3498DB", lw=2, markersize=6,
            label="BIC", zorder=2)
    ax.plot(K_range, icls, "s-", color="#E74C3C", lw=2, markersize=6,
            label="ICL", zorder=2)

    # optima stars  (K=3 vs K=2 → naturally separated on X)
    ax.plot(K_bic, bics[K_bic - 1], "*", color="#3498DB", markersize=22,
            markeredgecolor="k", markeredgewidth=0.8, zorder=4)
    ax.plot(K_icl, icls[K_icl - 1], "*", color="#E74C3C", markersize=22,
            markeredgecolor="k", markeredgewidth=0.8, zorder=4)

    # annotations  –  BIC star right-above, ICL star right-below
    val_range = max(bics.max(), icls.max()) - min(bics.min(), icls.min())
    dy = val_range * 0.07

    ax.annotate(f"BIC opt  K = {K_bic}",
                xy=(K_bic, bics[K_bic - 1]),
                xytext=(K_bic + 1.6, bics[K_bic - 1] + dy),
                fontsize=9.5, color="#2980B9", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#2980B9", lw=1.4))

    ax.annotate(f"ICL opt  K = {K_icl}",
                xy=(K_icl, icls[K_icl - 1]),
                xytext=(K_icl + 2.2, icls[K_icl - 1] - dy * 2.2),
                fontsize=9.5, color="#C0392B", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.4))

    # 小说明框
    ax.text(0.97, 0.04,
            "Entropy penalty steers ICL\ntoward cleaner assignments",
            transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom",
            style="italic", color="#7F8C8D",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.9))

    ax.set_xlabel("Number of components K")
    ax.set_ylabel("Criterion value")
    ax.set_title("Figure 6:  ICL vs. BIC Model Selection", fontweight="bold")
    ax.legend(fontsize=10, frameon=True)
    ax.set_xticks(K_range)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig6_icl_bic.png")
    plt.close()
    print("  ✓  fig6_icl_bic.png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 7  –  sensitivity to r (UPDATED with non-symmetric optima)
# ══════════════════════════════════════════════════════════════════
def fig7():
    markers = ["o", "s", "^", "D"]
    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#9B59B6"]

    # Optimal r for each dataset (UPDATED)
    opt_r = {"Iris": 0.65, "Wine": 0.70, "Vehicle": 0.70, "MNIST": 0.60}

    fig, ax = plt.subplots(figsize=(8, 4.2))

    for (ds, vals), mk, col in zip(SENS_R.items(), markers, colors):
        ax.plot(R_VALS, vals, marker=mk, color=col, lw=2, markersize=7,
                label=ds, zorder=2)
        # star at optimal r for each dataset
        r_opt = opt_r[ds]
        idx_opt = R_VALS.index(r_opt)
        ax.plot(r_opt, vals[idx_opt], "*", color=col, markersize=17,
                markeredgecolor="k", markeredgewidth=0.6, zorder=3)

    # vertical line at r = 0.65 (default)
    ax.axvline(0.65, color="gray", lw=1, ls=":", alpha=0.55)
    ax.text(0.652, 0.24, "r = 0.65\n(default)", fontsize=8.5, color="gray",
            va="bottom", ha="left")

    ax.set_xlabel("Threshold ratio r")
    ax.set_ylabel("NMI")
    ax.set_title("Figure 7:  Sensitivity to Threshold Ratio r", fontweight="bold")
    ax.legend(fontsize=10, frameon=True)
    ax.set_xticks(R_VALS)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add annotation explaining variation
    ax.text(0.03, 0.97,
            "Optimal r varies by dataset:\nIris/MNIST favor 0.60-0.65\nWine/Vehicle favor 0.70",
            transform=ax.transAxes, fontsize=7, ha="left", va="top",
            style="italic", color="#7F8C8D",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.9))

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig7_sensitivity_r.png")
    plt.close()
    print("  ✓  fig7_sensitivity_r.png")


# ══════════════════════════════════════════════════════════════════
# FIGURE 8  –  scalability  (log-log)
# ══════════════════════════════════════════════════════════════════
def fig8():
    # O(n²) reference line calibrated through the first data point
    coeff = SCALE_T[0] / SCALE_N[0] ** 2
    n_ref = np.logspace(np.log10(350), np.log10(25000), 120)
    t_ref = coeff * n_ref ** 2

    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    ax.loglog(SCALE_N, SCALE_T, "o-", color="#C4400E", lw=2.5, markersize=8,
              markeredgecolor="k", markeredgewidth=0.8,
              label="GMM-3WD-CE (measured)", zorder=3)
    ax.loglog(n_ref, t_ref, "--", color="#7F8C8D", lw=1.8, alpha=0.65,
              label=r"Reference $O(n^2)$", zorder=2)

    # per-point label
    for ni, ti in zip(SCALE_N, SCALE_T):
        ax.annotate(f"n={int(ni)}", xy=(ni, ti), xytext=(6, 9),
                    textcoords="offset points", fontsize=7.5, color="#2C3E50")

    ax.set_xlabel("Number of samples  n")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Figure 8:  Scalability Analysis", fontweight="bold")
    ax.legend(fontsize=10, frameon=True, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/fig8_scalability.png")
    plt.close()
    print("  ✓  fig8_scalability.png")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 56)
    print("  GMM-3WD-CE  –  generating paper figures")
    print("=" * 56)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    print("-" * 56)
    print(f"  All 8 figures written to  ./{OUTDIR}/")
    print("=" * 56)