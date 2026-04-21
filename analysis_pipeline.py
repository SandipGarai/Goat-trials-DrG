"""
================================================================================
  Feeding Trial Data Analysis Pipeline
  --------------------------------------------------------------------
  Comprehensive statistical analysis for a 2-treatment feeding trial
  (n = 18; 9 per treatment, balanced for gender).

  Machine-learning models were intentionally excluded because n = 18 is too
  small to validate any supervised learner in a way that supports inference
  beyond the training data. All conclusions rely on classical non-parametric
  statistics and rank/permutation-based multivariate methods.

  Structure:
    Cell  1  Imports & configuration
    Cell  2  Data loading, variable grouping, data-integrity checks
    Cell  3  Assumption checks (Shapiro-Wilk, Levene) -> parametric vs non-param
    Cell  4  Power / effect-size analysis
    Cell  5  Descriptive statistics (overall + stratified by Gender)
    Cell  6  Non-parametric group comparisons (Mann-Whitney, Brunner-Munzel,
             Cliff's delta, Hodges-Lehmann) + volcano plot
    Cell  7  Multivariate: PCA, PERMANOVA, hierarchical + k-means clustering
    Cell  8  Correlation structure (within- and between-group) with
             significance stars in heatmaps
    Cell  9  Canonical Correlation Analysis between variable groups
    Cell 10  Weekly trend analysis: BW, DMI, Feeding cost
             (mixed ANOVA, per-animal slopes, feed efficiency)
    Cell 11  (Intentionally empty - ML removed by design)
    Cell 12  Top-line summary report
================================================================================
"""

# %% ============================================================================
# Cell 1 — Imports & configuration
# ================================================================================
from matplotlib.patches import Ellipse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import CCA

import scikit_posthocs as sp
import pingouin as pg

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# --- Paths -------------------------------------------------------------------
BASE = Path(__file__).resolve(
).parent if "__file__" in globals() else Path("/home/project")
# New parent results folder
RESULTS_DIR = BASE / "results_v1"

# Update all subfolders under results_v1
DATA_PATH = "data.csv"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"
OUT_DIR = RESULTS_DIR / "outputs"

# Create all directories
for d in (RESULTS_DIR, FIG_DIR, TAB_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Plot styling (publication-quality, color-blind friendly) ----------------
sns.set_theme(style="whitegrid", context="paper")
mpl.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,   # editable text in vector output
    "ps.fonttype": 42,
})
# Color palette — Okabe-Ito (color-blind friendly)
PALETTE = {"T1": "#0072B2", "T2": "#D55E00",
           "Male": "#009E73", "Female": "#CC79A7"}
TREAT_COLORS = [PALETTE["T1"], PALETTE["T2"]]

# Reproducibility
RNG = np.random.default_rng(42)
SEED = 42

print("Setup complete. Outputs will be written to:", BASE)

# %% ============================================================================
# Cell 2 — Load data, define variable groups, integrity checks
# ================================================================================
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape[0]} animals x {df.shape[1]} variables")

# Impute single missing value (Glucose) with treatment-group median
if df["Glucose"].isna().any():
    df["Glucose"] = df.groupby("Treat")["Glucose"].transform(
        lambda s: s.fillna(s.median()))

# Recode categorical variables for readability
df["Treat_label"] = df["Treat"].map({1: "T1", 2: "T2"})
df["Gender_label"] = df["Gender"].map({1: "Male", 2: "Female"})

# -----------------------------------------------------------------------------
# Variable groups (per user's column-range definitions)
# -----------------------------------------------------------------------------
VAR_GROUPS = {
    # C-R: primary intake & digestibility (17 vars)
    "intake_digestibility": [
        "DMD%", "OMD%", "CPD%", "EED%", "TCHOD%", "NDFD%", "ADFD%",
        "Conc_int", "Roughage_int", "DMI", "OMI", "CPI", "EEI",
        "TCHOI", "NDFI", "ADFI",
    ],
    # S-Y: intake as % body weight (7 vars)
    "intake_per_BW": [
        "DMI_%BW", "OMI_%BW", "CPI_%BW", "EEI_%BW",
        "TCHOI_%BW", "NDFI_%BW", "ADFI_%BW",
    ],
    # Z-AF: intake per metabolic body weight (7 vars)
    "intake_per_MBW": [
        "DMI_BW^0.75kg", "OMI_BW^0.75kg", "CPI_BW^0.75kg", "EEI_BW^0.75kg",
        "TCHOI_BW^0.75kg", "NDFI_BW^0.75kg", "ADFI_BW^0.75kg",
    ],
    # AG-AU: derived energy/nutrient variables
    "derived_nutrients": [
        "DCPi", "DEEi", "DTCHOi", "TDNi", "MEj(ARC)", "ME(Mcal/kgDM)",
        "MEI(tdn)", "MEI(arc)", "DCPi_BW^0.75kg", "DEEi_BW^0.75kg",
        "DTCHOi_BW^0.75kg", "TDNi_BW^0.75kg", "DOMi", "DOMi_BW^0.75kg",
        "MEi_^BW0.75",
    ],
    # AV-BD: serum biochemistry (10 vars)
    "biochemistry": [
        "Urea", "Creat", "SGOT", "SGPT", "ALP", "Total_protein",
        "Albumin", "Globulin", "Cholesterol", "Glucose",
    ],
    # BE-BR: haematology (13 vars)
    "haematology": [
        "WBC", "WOC", "LYM%", "MON%", "NEU%", "EOS%", "BASO%",
        "RBC", "HGB", "HCT", "MCV", "MCH", "MCHC",
    ],
    # BS-BV: weekly body weight, BS-CM weekly-calculated values
    "weekly_BW": [f"BW_Week_{i}" for i in range(1, 11)],
    "weekly_DMI": [f"DMI_Week_{i}" for i in range(1, 11)],
    "weekly_cost": [f"Feeding_cost_week_{i}" for i in range(1, 11)],
    "summary": ["BW gain"],
}

PRIMARY_GROUPS = ["intake_digestibility", "biochemistry", "haematology"]
DERIVED_GROUPS = ["intake_per_BW", "intake_per_MBW", "derived_nutrients"]
WEEKLY_GROUPS = ["weekly_BW", "weekly_DMI", "weekly_cost"]

# Sanity check that all columns are present
all_listed = [c for grp in VAR_GROUPS.values() for c in grp]
missing = [c for c in all_listed if c not in df.columns]
assert not missing, f"Columns missing from data: {missing}"
print(f"All {len(all_listed)} catalogued variables are present.")

# Persist variable catalogue
pd.DataFrame(
    [(grp, v) for grp, vs in VAR_GROUPS.items() for v in vs],
    columns=["group", "variable"],
).to_csv(TAB_DIR / "variable_catalogue.csv", index=False)

# %% ============================================================================
# Cell 3 — Assumption checks: parametric feasibility
# ================================================================================
#
# Rationale (to be cited in the manuscript):
#  * n = 9 per treatment group is below the conventional threshold (n >= 15-20)
#    for CLT-based robustness of parametric tests.
#  * With such small samples, Shapiro-Wilk normality tests have very low power;
#    a non-significant p-value does NOT justify the normality assumption.
#  * Levene's test for homogeneity of variance is also unreliable at this size.
#  * Consensus in recent small-N animal/biomedical literature (Thiel et al.
#    2024; Konietschke et al. 2021) favors RANK-BASED non-parametric
#    procedures (Mann-Whitney U and Brunner-Munzel) plus resampling, because
#    they control Type-I error better at small sample sizes.
#
# We still run the diagnostic tests and report the proportion of variables
# that flag non-normality or variance heterogeneity, to *document* the
# decision.
# ------------------------------------------------------------------------------

NUMERIC_VARS = [c for c in df.columns
                if c not in ("Treat", "Gender", "Treat_label", "Gender_label")
                and pd.api.types.is_numeric_dtype(df[c])]

assumption_rows = []
for v in NUMERIC_VARS:
    x1 = df.loc[df["Treat"] == 1, v].dropna()
    x2 = df.loc[df["Treat"] == 2, v].dropna()
    if len(x1) < 3 or len(x2) < 3:
        continue
    # Shapiro-Wilk within each group
    try:
        sw_p1 = stats.shapiro(x1).pvalue
        sw_p2 = stats.shapiro(x2).pvalue
    except Exception:
        sw_p1 = sw_p2 = np.nan
    # Levene's test (median-based; robust to non-normality)
    try:
        lev_p = stats.levene(x1, x2, center="median").pvalue
    except Exception:
        lev_p = np.nan
    assumption_rows.append({
        "variable": v,
        "shapiro_p_T1": sw_p1,
        "shapiro_p_T2": sw_p2,
        "levene_p": lev_p,
        "normal_T1": sw_p1 > 0.05,
        "normal_T2": sw_p2 > 0.05,
        "equal_var": lev_p > 0.05,
    })

assumptions_df = pd.DataFrame(assumption_rows)
pct_normal = (assumptions_df["normal_T1"] &
              assumptions_df["normal_T2"]).mean() * 100
pct_equal_var = assumptions_df["equal_var"].mean() * 100
print(f"Variables normal in BOTH groups : {pct_normal:.1f}%")
print(f"Variables with equal variances  : {pct_equal_var:.1f}%")
print("=> Non-parametric analysis justified.")

assumptions_df.to_csv(TAB_DIR / "Table_S1_assumption_checks.csv", index=False)

# %% ============================================================================
# Cell 4 — Power / effect size analysis
# ================================================================================
#
# Given n1 = n2 = 9, we can detect only LARGE effect sizes with adequate power.
# Minimum detectable effect size (Cohen's d) at alpha = 0.05, power = 0.80:
#   Using pingouin.power_ttest2n, solve for d.
# ------------------------------------------------------------------------------


def min_detectable_d(n1=9, n2=9, alpha=0.05, power=0.80):
    """Find minimum Cohen's d detectable with given n, alpha, power."""
    ds = np.linspace(0.1, 3.0, 2001)
    for d in ds:
        p = pg.power_ttest2n(nx=n1, ny=n2, d=d, alpha=alpha,
                             alternative="two-sided")
        if p >= power:
            return d
    return np.nan


mdd_overall = min_detectable_d(9, 9)
# worst case stratified (T1xMale=3, T2xMale=3)
mdd_gender = min_detectable_d(3, 3)
mdd_gender_f = min_detectable_d(6, 6)  # T1xFemale=6, T2xFemale=6

print(f"Minimum detectable Cohen's d at n = 9 vs 9: {mdd_overall:.2f}")
print(
    f"Minimum detectable Cohen's d at n = 6 vs 6 (female stratum): {mdd_gender_f:.2f}")
print(
    f"Minimum detectable Cohen's d at n = 3 vs 3 (male stratum): {mdd_gender:.2f}")

# Curve of power vs effect size
ds_curve = np.linspace(0.1, 3.0, 60)
power_9 = [pg.power_ttest2n(nx=9, ny=9, d=d, alpha=0.05) for d in ds_curve]
power_6 = [pg.power_ttest2n(nx=6, ny=6, d=d, alpha=0.05) for d in ds_curve]
power_3 = [pg.power_ttest2n(nx=3, ny=3, d=d, alpha=0.05) for d in ds_curve]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(ds_curve, power_9, label="n = 9 vs 9 (overall)",
        color=PALETTE["T1"], lw=2.5)
ax.plot(ds_curve, power_6, label="n = 6 vs 6 (female stratum)",
        color=PALETTE["T2"], lw=2.5)
ax.plot(ds_curve, power_3, label="n = 3 vs 3 (male stratum)",
        color=PALETTE["Male"], lw=2.5)
ax.axhline(0.80, color="grey", ls="--", lw=1, label="80% power")
ax.axhline(0.50, color="grey", ls=":", lw=1, label="50% power")
ax.set(xlabel="Cohen's d (effect size)", ylabel="Statistical power (1 - \u03B2)",
       title="Power analysis for two-sample comparisons", ylim=(0, 1.02))
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_01_power_analysis.png", dpi=300)
plt.close()
print("Saved: Fig_01_power_analysis.png")

pd.DataFrame({
    "stratum": ["overall", "female-only", "male-only"],
    "n_per_group": [9, 6, 3],
    "min_detectable_d_80pwr": [mdd_overall, mdd_gender_f, mdd_gender],
}).to_csv(TAB_DIR / "Table_01_power_analysis.csv", index=False)

# %% ============================================================================
# Cell 5 — Descriptive statistics (overall + stratified by Gender)
# ================================================================================


def descriptive_table(data, varlist, group_col, label_col):
    rows = []
    for v in varlist:
        row = {"variable": v}
        for lab, g in data.groupby(label_col):
            vals = g[v].dropna()
            row[f"{lab}_median_IQR"] = f"{vals.median():.2f} ({vals.quantile(.25):.2f}-{vals.quantile(.75):.2f})"
            row[f"{lab}_mean_SD"] = f"{vals.mean():.2f} \u00b1 {vals.std():.2f}"
            row[f"{lab}_n"] = vals.shape[0]
        rows.append(row)
    return pd.DataFrame(rows)


# Overall descriptive (both genders combined)
all_analysis_vars = [v for grp in VAR_GROUPS.values()
                     for v in grp if v in df.columns]
desc_overall = descriptive_table(
    df, all_analysis_vars, "Treat_label", "Treat_label")
desc_overall.to_csv(
    TAB_DIR / "Table_02a_descriptives_overall.csv", index=False)

# Stratified by gender
desc_male = descriptive_table(
    df[df["Gender"] == 1], all_analysis_vars, "Treat_label", "Treat_label")
desc_male.to_csv(TAB_DIR / "Table_02b_descriptives_male.csv", index=False)
desc_female = descriptive_table(
    df[df["Gender"] == 2], all_analysis_vars, "Treat_label", "Treat_label")
desc_female.to_csv(TAB_DIR / "Table_02c_descriptives_female.csv", index=False)
print(f"Descriptives written ({len(all_analysis_vars)} variables x 3 strata).")

# %% ============================================================================
# Cell 6 — Non-parametric group comparisons
#   Mann-Whitney U:        tests for stochastic difference
#   Brunner-Munzel:        robust for unequal variances (preferred for small n)
#   Cliff's delta:         non-parametric effect size
#   Hodges-Lehmann estimator: robust location shift
# ================================================================================


def cliffs_delta(x, y):
    """Cliff's delta effect size: -1 <= d <= 1. |d|: small .147, medium .33, large .474"""
    x = np.asarray(x)
    y = np.asarray(y)
    n1, n2 = len(x), len(y)
    greater = sum(xi > yj for xi in x for yj in y)
    less = sum(xi < yj for xi in x for yj in y)
    return (greater - less) / (n1 * n2)


def hodges_lehmann(x, y):
    """Median of pair-wise differences x_i - y_j."""
    diffs = np.subtract.outer(np.asarray(x), np.asarray(y)).ravel()
    return np.median(diffs)


def nonparam_compare(data, varlist, grp="Treat"):
    rows = []
    for v in varlist:
        x1 = data.loc[data[grp] == 1, v].dropna().values
        x2 = data.loc[data[grp] == 2, v].dropna().values
        if len(x1) < 2 or len(x2) < 2:
            continue
        # Mann-Whitney
        u_stat, mw_p = stats.mannwhitneyu(x1, x2, alternative="two-sided")
        # Brunner-Munzel (robust to unequal variance)
        try:
            bm_stat, bm_p = stats.brunnermunzel(
                x1, x2, alternative="two-sided")
        except Exception:
            bm_stat, bm_p = np.nan, np.nan
        # Effect sizes
        delta = cliffs_delta(x1, x2)
        hl = hodges_lehmann(x1, x2)
        rows.append({
            "variable": v,
            "T1_median": np.median(x1), "T2_median": np.median(x2),
            "MW_U": u_stat, "MW_p": mw_p,
            "BM_stat": bm_stat, "BM_p": bm_p,
            "Cliffs_delta": delta,
            "abs_delta": abs(delta),
            "HL_shift": hl,
        })
    out = pd.DataFrame(rows)
    # BH-FDR correction on Mann-Whitney p-values
    if len(out):
        out["MW_p_BH"] = pg.multicomp(out["MW_p"].values, method="bh")[1]
    return out


# Overall
npres_overall = nonparam_compare(df, all_analysis_vars)
npres_overall["stratum"] = "overall"
# Stratified by gender
npres_male = nonparam_compare(df[df["Gender"] == 1], all_analysis_vars)
npres_male["stratum"] = "male"
npres_female = nonparam_compare(df[df["Gender"] == 2], all_analysis_vars)
npres_female["stratum"] = "female"
npres_all = pd.concat(
    [npres_overall, npres_male, npres_female], ignore_index=True)
npres_all.to_csv(TAB_DIR / "Table_03_nonparam_comparisons.csv", index=False)

# Significant variables (after FDR) in overall analysis
sig_overall = npres_overall[npres_overall["MW_p_BH"]
                            < 0.05].sort_values("MW_p_BH")
print(f"Significant after FDR (overall): {len(sig_overall)}")
print(sig_overall[["variable", "T1_median", "T2_median", "MW_p",
      "MW_p_BH", "Cliffs_delta"]].head(15).to_string(index=False))

# --- Visualization: volcano-style plot of effect size vs significance --------
fig, ax = plt.subplots(figsize=(10, 6.5))
npo = npres_overall.copy()
npo["neg_log_p"] = -np.log10(npo["MW_p_BH"].clip(lower=1e-4))
colors = ["#D55E00" if (p < 0.05 and abs(d) >= 0.474)
          else "#E69F00" if p < 0.05
          else "#BBBBBB"
          for p, d in zip(npo["MW_p_BH"], npo["Cliffs_delta"])]
ax.scatter(npo["Cliffs_delta"], npo["neg_log_p"], c=colors, s=55, alpha=0.85,
           edgecolor="white", linewidth=0.8)

# Smart labelling: stagger significant hits vertically to avoid overlap
sig = npo[npo["MW_p_BH"] < 0.05].sort_values("Cliffs_delta")
y_offsets = np.linspace(0.05, 0.35, len(sig)) if len(sig) else []
for (_, r), yoff in zip(sig.iterrows(), y_offsets):
    ax.annotate(
        r["variable"], xy=(r["Cliffs_delta"], r["neg_log_p"]),
        xytext=(r["Cliffs_delta"] - 0.35, r["neg_log_p"] + 0.05 + yoff),
        fontsize=8, ha="right",
        arrowprops=dict(arrowstyle="-", color="grey", lw=0.5, alpha=0.6),
    )
ax.axhline(-np.log10(0.05), color="grey", ls="--", lw=1, label="FDR = 0.05")
ax.axvline(0, color="grey", lw=0.5)
ax.axvline(0.474, color="grey", ls=":", lw=1, label="|\u03B4| = 0.474 (large)")
ax.axvline(-0.474, color="grey", ls=":", lw=1)
ax.set(xlabel="Cliff's \u03B4 (T1 \u2192 T2;  negative means T2 > T1)",
       ylabel="-log10(BH-adjusted p)",
       title="Volcano plot: effect size vs statistical significance",
       xlim=(-1.3, 1.1))
ax.legend(loc="center right", fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_02_volcano.png")
plt.close()

# %% ============================================================================
# Cell 7 — Multivariate: PCA, PERMANOVA, clustering
# ================================================================================
# Use only PRIMARY variables (avoid perfect correlation with derived ones)
primary_vars = VAR_GROUPS["intake_digestibility"] + \
    VAR_GROUPS["biochemistry"] + VAR_GROUPS["haematology"]
X = df[primary_vars].fillna(df[primary_vars].median()).values
Xz = StandardScaler().fit_transform(X)

# --- PCA ---------------------------------------------------------------------
pca = PCA(n_components=min(10, Xz.shape[1]))
scores = pca.fit_transform(Xz)
expl = pca.explained_variance_ratio_

# Scree + cumulative
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(range(1, len(expl) + 1), expl * 100, color=PALETTE["T1"], alpha=0.85)
ax[0].set(xlabel="Component", ylabel="% variance explained",
          title="PCA scree plot")
ax[1].plot(range(1, len(expl) + 1), np.cumsum(expl)
           * 100, "o-", color=PALETTE["T2"], lw=2)
ax[1].axhline(80, color="grey", ls="--", lw=1)
ax[1].set(xlabel="Component", ylabel="Cumulative % variance",
          title="Cumulative variance")
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_03_pca_scree.png")
plt.close()

# PCA biplot with treatment & gender labels
fig, ax = plt.subplots(figsize=(8, 7))
for lab, marker in [("T1", "o"), ("T2", "s")]:
    for gen, edge in [("Male", "#333333"), ("Female", "#333333")]:
        mask = (df["Treat_label"] == lab) & (df["Gender_label"] == gen)
        ax.scatter(scores[mask, 0], scores[mask, 1],
                   c=PALETTE[lab], marker=marker, s=150,
                   edgecolor=edge, linewidth=1.5 if gen == "Female" else 0.5,
                   label=f"{lab} ({gen})", alpha=0.9)
ax.axhline(0, color="grey", lw=0.5)
ax.axvline(0, color="grey", lw=0.5)
ax.set(xlabel=f"PC1 ({expl[0]*100:.1f}%)", ylabel=f"PC2 ({expl[1]*100:.1f}%)",
       title="PCA of primary variables (intake/digestibility + biochem + haem)")
ax.legend(loc="best", fontsize=8)
# confidence ellipses
for lab in ["T1", "T2"]:
    mask = df["Treat_label"].values == lab
    pts = scores[mask, :2]
    if len(pts) > 2:
        cov = np.cov(pts.T)
        mean = pts.mean(axis=0)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        w, h = 2 * np.sqrt(5.991 * vals)  # 95% chi2 2df
        ell = Ellipse(xy=mean, width=w, height=h, angle=theta,
                      edgecolor=PALETTE[lab], facecolor="none", lw=1.6, ls="--")
        ax.add_patch(ell)
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_04_pca_biplot.png")
plt.close()

# --- PERMANOVA (permutational MANOVA) ---------------------------------------


def permanova(X, groups, permutations=9999, metric="euclidean", seed=42):
    """Simple PERMANOVA (Anderson 2001) for two-group test."""
    rng = np.random.default_rng(seed)
    D = squareform(pdist(X, metric=metric))
    n = D.shape[0]
    unique = np.unique(groups)

    def pseudo_F(g):
        total_ss = (D ** 2).sum() / (2 * n)
        wss = 0
        for u in unique:
            idx = np.where(g == u)[0]
            nu = len(idx)
            if nu < 2:
                continue
            sub = D[np.ix_(idx, idx)]
            wss += (sub ** 2).sum() / (2 * nu)
        bss = total_ss - wss
        a = len(unique)
        return (bss / (a - 1)) / (wss / (n - a))
    F_obs = pseudo_F(np.asarray(groups))
    perm_F = np.empty(permutations)
    g = np.asarray(groups).copy()
    for i in range(permutations):
        rng.shuffle(g)
        perm_F[i] = pseudo_F(g)
    p = (np.sum(perm_F >= F_obs) + 1) / (permutations + 1)
    return F_obs, p


F_pm, p_pm = permanova(Xz, df["Treat"].values)
print(f"PERMANOVA (Treatment): F = {F_pm:.3f}, p = {p_pm:.4f}")
F_pm_g, p_pm_g = permanova(Xz, df["Gender"].values)
print(f"PERMANOVA (Gender):    F = {F_pm_g:.3f}, p = {p_pm_g:.4f}")

pd.DataFrame({
    "factor": ["Treatment", "Gender"],
    "pseudo_F": [F_pm, F_pm_g],
    "p_value": [p_pm, p_pm_g],
    "n_permutations": [9999, 9999],
}).to_csv(TAB_DIR / "Table_04_permanova.csv", index=False)

# --- Hierarchical clustering + dendrogram -----------------------------------
Z = linkage(Xz, method="ward")
clusters_2 = fcluster(Z, t=2, criterion="maxclust")
clusters_3 = fcluster(Z, t=3, criterion="maxclust")

# agreement with treatment


def purity(clusters, labels):
    from collections import Counter
    total = 0
    for c in np.unique(clusters):
        mask = clusters == c
        total += Counter(labels[mask]).most_common(1)[0][1]
    return total / len(labels)


purity2 = purity(clusters_2, df["Treat"].values)
purity3 = purity(clusters_3, df["Treat"].values)

fig, ax = plt.subplots(figsize=(11, 5))
labels = [f"{t}-{g[0]}{i}" for i,
          (t, g) in enumerate(zip(df["Treat_label"], df["Gender_label"]))]
dend = dendrogram(Z, labels=labels, leaf_rotation=90, ax=ax,
                  color_threshold=Z[-2, 2], above_threshold_color="grey")
ax.set(title=f"Hierarchical clustering (Ward, Euclidean). Purity vs Treatment k=2: {purity2:.2f}",
       xlabel="Animal (Treatment-GenderIndex)", ylabel="Ward distance")
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_05_dendrogram.png")
plt.close()

# k-means
km = KMeans(n_clusters=2, random_state=SEED, n_init=20).fit(Xz)
km_purity = purity(km.labels_, df["Treat"].values)
print(f"k-means k=2 purity vs Treatment: {km_purity:.2f}")

# Record clustering results
df["hc_cluster_k2"] = clusters_2
df["hc_cluster_k3"] = clusters_3
df["km_cluster_k2"] = km.labels_
pd.DataFrame({
    "method": ["Hierarchical (Ward) k=2", "Hierarchical (Ward) k=3", "k-means k=2"],
    "purity_vs_Treat": [purity2, purity3, km_purity],
}).to_csv(TAB_DIR / "Table_05_clustering_purity.csv", index=False)


# %% ============================================================================
# Cell 8 — Correlation structure with significance stars
# ================================================================================
# Use Spearman (non-parametric) for all correlations.
# Derived variables are analyzed separately from their primary counterparts.
#
# Heatmap annotations are SIGNIFICANCE STARS (not raw r values), per request.
# Color encodes magnitude and direction of rho.
#
# Convention:
#   - WITHIN-group heatmaps (same variables on both axes) are plotted as
#     LOWER-TRIANGULAR matrices only; the upper triangle mirrors the lower
#     triangle and is masked out to remove redundancy.
#   - BETWEEN-group heatmaps (different variables on each axis) are plotted
#     as full rectangular matrices -- they are not symmetric and every cell
#     carries unique information.

def sig_stars(p):
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def corr_with_stars(data, cols, method="spearman"):
    R = data[cols].corr(method=method)
    P = pd.DataFrame(np.ones_like(R.values), index=R.index, columns=R.columns)
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i >= j:
                if i == j:
                    P.iloc[i, j] = np.nan
                continue
            x = data[a].dropna()
            y = data[b].dropna()
            idx = x.index.intersection(y.index)
            if len(idx) < 4:
                P.iloc[i, j] = P.iloc[j, i] = np.nan
                continue
            rho, p = stats.spearmanr(x.loc[idx], y.loc[idx])
            P.iloc[i, j] = P.iloc[j, i] = p
    stars = P.map(sig_stars)
    return R, P, stars


def plot_corr_heatmap(R, stars, title, path, cmap="RdBu_r"):
    """
    Render a LOWER-TRIANGULAR correlation heatmap.
    Both axes here share the same variables, so the upper triangle is a mirror
    image of the lower triangle and is masked out to remove visual redundancy.
    The diagonal (which is trivially 1.0) is also masked.
    """
    n = len(R)
    fig_size = max(6, n * 0.4)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # Mask strictly upper triangle + diagonal -> show lower triangle only
    mask = np.triu(np.ones_like(R, dtype=bool), k=0)

    sns.heatmap(R, mask=mask, annot=stars, fmt="", cmap=cmap,
                center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.4, linecolor="white",
                cbar_kws={"shrink": 0.6, "label": "Spearman \u03C1"},
                annot_kws={"fontsize": 9, "color": "black", "weight": "bold"}, ax=ax)

    # Drop the last x-tick and first y-tick -- they sit on empty masked cells
    # in a strict lower-triangular layout and look dangling.
    ax.set_xticks(ax.get_xticks()[:-1])
    ax.set_yticks(ax.get_yticks()[1:])

    ax.set_title(title, pad=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"))
    plt.close()


# (a) Within-group correlations for each PRIMARY group
for g in PRIMARY_GROUPS:
    R, P, S = corr_with_stars(df, VAR_GROUPS[g])
    plot_corr_heatmap(R, S, f"Within-group Spearman correlations: {g.replace('_', ' ')}",
                      FIG_DIR / f"Fig_06_corr_within_{g}")
    R.to_csv(TAB_DIR / f"corr_within_{g}_r.csv")
    P.to_csv(TAB_DIR / f"corr_within_{g}_p.csv")

# (b) Within-group correlations for DERIVED groups
for g in DERIVED_GROUPS:
    R, P, S = corr_with_stars(df, VAR_GROUPS[g])
    plot_corr_heatmap(R, S, f"Within-group Spearman correlations: {g.replace('_', ' ')}",
                      FIG_DIR / f"Fig_06_corr_within_{g}")

# (c) Between-group correlations: intake_digestibility vs biochem + haem


def between_group_heatmap(data, cols_a, cols_b, title, path):
    rows = []
    P_mat = pd.DataFrame(index=cols_a, columns=cols_b, dtype=float)
    R_mat = pd.DataFrame(index=cols_a, columns=cols_b, dtype=float)
    for a in cols_a:
        for b in cols_b:
            x = data[a].dropna()
            y = data[b].dropna()
            idx = x.index.intersection(y.index)
            if len(idx) < 4:
                continue
            rho, p = stats.spearmanr(x.loc[idx], y.loc[idx])
            R_mat.loc[a, b] = rho
            P_mat.loc[a, b] = p
    S_mat = P_mat.map(sig_stars)
    fig, ax = plt.subplots(
        figsize=(max(6, len(cols_b) * 0.5), max(5, len(cols_a) * 0.35)))
    sns.heatmap(R_mat.astype(float), annot=S_mat, fmt="", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, linewidths=0.4, linecolor="white",
                cbar_kws={"shrink": 0.6, "label": "Spearman \u03C1"},
                annot_kws={"fontsize": 9, "weight": "bold"}, ax=ax)
    ax.set_title(title, pad=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"))
    plt.close()
    return R_mat, P_mat


R_ib, P_ib = between_group_heatmap(
    df, VAR_GROUPS["intake_digestibility"], VAR_GROUPS["biochemistry"],
    "Between-group correlations: Intake/digestibility vs Biochemistry",
    FIG_DIR / "Fig_07_corr_between_intake_biochem")
R_ib.to_csv(TAB_DIR / "corr_between_intake_biochem_r.csv")

R_ih, P_ih = between_group_heatmap(
    df, VAR_GROUPS["intake_digestibility"], VAR_GROUPS["haematology"],
    "Between-group correlations: Intake/digestibility vs Haematology",
    FIG_DIR / "Fig_07_corr_between_intake_haem")

R_bh, P_bh = between_group_heatmap(
    df, VAR_GROUPS["biochemistry"], VAR_GROUPS["haematology"],
    "Between-group correlations: Biochemistry vs Haematology",
    FIG_DIR / "Fig_07_corr_between_biochem_haem")

# %% ============================================================================
# Cell 9 — Canonical Correlation Analysis between variable groups
# ================================================================================


def canonical_corr(data, cols_a, cols_b, n_comp=2):
    X = StandardScaler().fit_transform(
        data[cols_a].fillna(data[cols_a].median()))
    Y = StandardScaler().fit_transform(
        data[cols_b].fillna(data[cols_b].median()))
    n_comp = min(n_comp, X.shape[1], Y.shape[1])
    cca = CCA(n_components=n_comp)
    cca.fit(X, Y)
    Xc, Yc = cca.transform(X, Y)
    corrs = [np.corrcoef(Xc[:, i], Yc[:, i])[0, 1] for i in range(n_comp)]
    # permutation test for first canonical correlation
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(999):
        Yp = Y[rng.permutation(len(Y))]
        try:
            c = CCA(n_components=1).fit(X, Yp)
            xc, yc = c.transform(X, Yp)
            null.append(np.corrcoef(xc[:, 0], yc[:, 0])[0, 1])
        except Exception:
            null.append(0)
    p1 = (np.sum(np.array(null) >= corrs[0]) + 1) / (len(null) + 1)
    return cca, Xc, Yc, corrs, p1


pairs = [
    ("intake_digestibility", "biochemistry"),
    ("intake_digestibility", "haematology"),
    ("biochemistry",         "haematology"),
]
cca_results = []
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (A, B) in zip(axes, pairs):
    cca, Xc, Yc, corrs, p1 = canonical_corr(
        df, VAR_GROUPS[A], VAR_GROUPS[B], n_comp=2)
    cca_results.append({"group_A": A, "group_B": B,
                        "CC1": corrs[0], "CC2": corrs[1] if len(corrs) > 1 else np.nan,
                        "perm_p_CC1": p1})
    for lab, color in [("T1", PALETTE["T1"]), ("T2", PALETTE["T2"])]:
        mask = df["Treat_label"].values == lab
        ax.scatter(Xc[mask, 0], Yc[mask, 0], c=color, s=110, edgecolor="white",
                   label=lab, alpha=0.9)
    ax.plot([Xc[:, 0].min(), Xc[:, 0].max()], [Yc[:, 0].min(), Yc[:, 0].max()],
            color="grey", ls="--", lw=1)
    ax.set(xlabel=f"{A} canonical var 1",
           ylabel=f"{B} canonical var 1",
           title=f"{A[:12]} vs {B[:12]}\nr = {corrs[0]:.2f}, perm-p = {p1:.3f}")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_08_cca.png")
plt.close()
pd.DataFrame(cca_results).to_csv(
    TAB_DIR / "Table_06_canonical_correlation.csv", index=False)
print("CCA results:", cca_results)

# %% ============================================================================
# Cell 10 — Weekly trend analysis: BW, DMI, Feeding cost
# ================================================================================
# Reshape weekly data to long format


def to_long(df, week_cols, varname):
    long = df[["Treat", "Treat_label", "Gender",
               "Gender_label"] + week_cols].copy()
    long = long.reset_index().rename(columns={"index": "animal_id"})
    long = long.melt(id_vars=["animal_id", "Treat", "Treat_label", "Gender", "Gender_label"],
                     value_vars=week_cols, var_name="week_label", value_name=varname)
    long["week"] = long["week_label"].str.extract(r"(\d+)$").astype(int)
    return long


bw_long = to_long(df, VAR_GROUPS["weekly_BW"], "BW")
dmi_long = to_long(df, VAR_GROUPS["weekly_DMI"], "DMI")
cost_long = to_long(df, VAR_GROUPS["weekly_cost"], "cost")

# --- Mixed-effects model: BW ~ Treat * Week + (1|animal) --------------------


def fit_lmm(long_df, yvar):
    model = pg.mixed_anova(data=long_df, dv=yvar, within="week",
                           between="Treat_label", subject="animal_id")
    return model


bw_mm = fit_lmm(bw_long,  "BW")
dmi_mm = fit_lmm(dmi_long, "DMI")
cost_mm = fit_lmm(cost_long, "cost")
pd.concat([bw_mm.assign(outcome="BW"),
           dmi_mm.assign(outcome="DMI"),
           cost_mm.assign(outcome="cost")]).to_csv(TAB_DIR / "Table_07_mixed_anova_weekly.csv", index=False)
print("\nMixed ANOVA (BW):")
print(bw_mm)
print("\nMixed ANOVA (DMI):")
print(dmi_mm)

# --- Growth-rate: per-animal linear slope of BW on Week (kg/week) -----------


def slopes(long_df, yvar):
    slopes = []
    for aid, sub in long_df.groupby("animal_id"):
        slope, intercept, r, p, se = stats.linregress(sub["week"], sub[yvar])
        slopes.append({"animal_id": aid, "Treat_label": sub["Treat_label"].iloc[0],
                       "Gender_label": sub["Gender_label"].iloc[0],
                       "slope": slope, "intercept": intercept, "R2": r**2})
    return pd.DataFrame(slopes)


bw_slopes = slopes(bw_long, "BW")
bw_slopes["outcome"] = "BW"
dmi_slopes = slopes(dmi_long, "DMI")
dmi_slopes["outcome"] = "DMI"
cost_slopes = slopes(cost_long, "cost")
cost_slopes["outcome"] = "cost"
all_slopes = pd.concat([bw_slopes, dmi_slopes, cost_slopes])
all_slopes.to_csv(TAB_DIR / "Table_08_weekly_slopes.csv", index=False)

# Compare slopes between treatments (Mann-Whitney)
slope_tests = []
for out in ["BW", "DMI", "cost"]:
    s = all_slopes[all_slopes["outcome"] == out]
    x1 = s.loc[s["Treat_label"] == "T1", "slope"]
    x2 = s.loc[s["Treat_label"] == "T2", "slope"]
    u, p = stats.mannwhitneyu(x1, x2, alternative="two-sided")
    slope_tests.append({"outcome": out, "T1_median_slope": x1.median(),
                        "T2_median_slope": x2.median(), "U": u, "p": p})
pd.DataFrame(slope_tests).to_csv(
    TAB_DIR / "Table_09_slope_comparison.csv", index=False)
print("Weekly slope comparison:", slope_tests)

# --- Visualization: weekly trends with 95% CI band ---------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharex=True)
for ax, (long_df, yvar, ylab) in zip(
    axes,
    [(bw_long, "BW", "Body weight (kg)"),
     (dmi_long, "DMI", "DMI (kg/d or g/d)"),
     (cost_long, "cost", "Feeding cost (units)")],
):
    for lab, color in [("T1", PALETTE["T1"]), ("T2", PALETTE["T2"])]:
        sub = long_df[long_df["Treat_label"] == lab]
        g = sub.groupby("week")[yvar].agg(["mean", "sem"]).reset_index()
        ax.plot(g["week"], g["mean"], "-o", color=color,
                lw=2, label=lab, markersize=6)
        ax.fill_between(g["week"], g["mean"] - 1.96 * g["sem"],
                        g["mean"] + 1.96 * g["sem"], color=color, alpha=0.2)
    ax.set(xlabel="Week", ylabel=ylab,
           title=f"{ylab.split('(')[0].strip()} over time")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_09_weekly_trends.png")
plt.close()

# --- Feed efficiency (ADG / DMI) and cost-per-kg-gain ---
bw_gain_10w = df["BW_Week_10"] - df["BW_Week_1"]
avg_dmi = df[VAR_GROUPS["weekly_DMI"]].mean(axis=1)
total_cost = df[VAR_GROUPS["weekly_cost"]].sum(axis=1)
# DMI per unit daily gain (10 weeks = 70 days approx)
fcr = avg_dmi / (bw_gain_10w / 70)
cost_per_kg_gain = total_cost / bw_gain_10w.replace(0, np.nan)

eff_df = pd.DataFrame({
    "animal_id": range(len(df)), "Treat_label": df["Treat_label"],
    "Gender_label": df["Gender_label"], "BW_gain_10w": bw_gain_10w.values,
    "Avg_DMI": avg_dmi.values, "Total_cost": total_cost.values,
    "FCR": fcr.values, "Cost_per_kg_gain": cost_per_kg_gain.values,
})
eff_df.to_csv(TAB_DIR / "Table_10_feed_efficiency.csv", index=False)

# Efficiency plot
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, col, title in zip(
    axes,
    ["BW_gain_10w", "FCR", "Cost_per_kg_gain"],
    ["10-week BW gain (kg)", "Feed conversion ratio (kg DMI / kg gain)",
     "Total feeding cost per kg gain"],
):
    sns.boxplot(data=eff_df, x="Treat_label", y=col, palette=TREAT_COLORS,
                ax=ax, width=0.45, fliersize=0)
    sns.stripplot(data=eff_df, x="Treat_label", y=col, hue="Gender_label",
                  palette={"Male": PALETTE["Male"],
                           "Female": PALETTE["Female"]},
                  dodge=True, ax=ax, size=8, edgecolor="white", linewidth=1)
    ax.set(xlabel="Treatment", ylabel=title, title=title.split("(")[0].strip())
    if ax != axes[0]:
        ax.legend_.remove() if ax.legend_ else None
plt.tight_layout()
plt.savefig(FIG_DIR / "Fig_10_feed_efficiency.png")
plt.close()

# %% ============================================================================
# Cell 11 — (Machine learning section intentionally removed)
# ================================================================================
# With n = 18 animals, supervised machine learning cannot be validated in a way
# that would support inference about generalization. Even Leave-One-Out CV
# produces highly variable estimates at this sample size, and permutation
# importance is dominated by the sampling scheme rather than signal.
# We therefore rely exclusively on classical non-parametric statistics and
# multivariate methods (PCA, PERMANOVA, hierarchical clustering, CCA).
# ------------------------------------------------------------------------------
print("ML section skipped by design (n = 18 is too small for supervised ML).")

# %% ============================================================================
# Cell 12 — Top-line summary report
# ================================================================================
summary = {
    "n_animals": len(df),
    "n_treatments": df["Treat"].nunique(),
    "n_per_treatment": df.groupby("Treat").size().to_dict(),
    "n_variables_total": df.shape[1],
    "n_variables_analyzed": len(all_analysis_vars),
    "pct_variables_normal_in_both_groups": round(pct_normal, 1),
    "min_detectable_d_overall": round(mdd_overall, 2),
    "PERMANOVA_Treatment_F": round(F_pm, 3),
    "PERMANOVA_Treatment_p": round(p_pm, 4),
    "n_significant_after_FDR_overall": int((npres_overall["MW_p_BH"] < 0.05).sum()),
    "clustering_purity_k2_Ward": round(purity2, 2),
    "first_canonical_corr_intake_biochem": round(cca_results[0]["CC1"], 3),
}
pd.DataFrame([summary]).T.to_csv(
    TAB_DIR / "Table_00_topline_summary.csv", header=["value"])
print("\n=========== TOP-LINE SUMMARY ===========")
for k, v in summary.items():
    print(f"{k:45s}: {v}")

# Save cleaned/processed dataset with cluster & efficiency columns
df_out = df.copy()
df_out["BW_gain_10w"] = bw_gain_10w.values
df_out["FCR"] = fcr.values
df_out["Cost_per_kg_gain"] = cost_per_kg_gain.values
df_out.to_csv(OUT_DIR / "data_processed.csv", index=False)
print("\nProcessed data saved to outputs/data_processed.csv")
print("All tables in tables/, figures in figures/")
