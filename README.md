# Feeding Trial Data Analysis Pipeline

A reproducible, non-parametric statistical analysis pipeline for a two-treatment
feeding trial with **n = 18 animals** (9 per treatment, balanced for gender).

The pipeline produces publication-ready tables and figures covering
assumption checks, power analysis, descriptive statistics, group comparisons,
multivariate structure, correlation analysis, canonical correlation, and
weekly longitudinal trends.

---

## Why non-parametric

With 9 animals per treatment group, the sample is below the conventional
threshold (n ≥ 15–20) at which the central limit theorem makes parametric
tests robust. Shapiro–Wilk and Levene's tests also have very low power at
this sample size — a non-significant p-value from either does **not** justify
the usual assumptions. The pipeline therefore relies on:

- Rank-based tests (Mann–Whitney U, Brunner–Munzel)
- Non-parametric effect sizes (Cliff's δ, Hodges–Lehmann shift)
- Permutation-based multivariate procedures (PERMANOVA, permuted CCA)
- BH–FDR correction across the full variable set

Machine-learning models are **intentionally excluded** — at n = 18 even
leave-one-out cross-validation produces highly variable estimates and
permutation importance is dominated by sampling noise rather than signal.

---

## Pipeline structure

The pipeline is a single script organised as twelve cells (Jupyter-style
`# %%` markers, so it runs top-to-bottom as a plain `.py` file or
cell-by-cell inside VS Code / Jupyter):

| Cell | Purpose                                                         | Key outputs                                                                   |
| ---- | --------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| 1    | Imports & configuration                                         | —                                                                             |
| 2    | Load data, variable grouping, integrity checks                  | `variable_catalogue.csv`                                                      |
| 3    | Assumption checks (Shapiro–Wilk, Levene)                        | `Table_S1_assumption_checks.csv`                                              |
| 4    | Power / effect-size analysis                                    | `Fig_01_power_analysis.png`, `Table_01_power_analysis.csv`                    |
| 5    | Descriptive statistics (overall + stratified by gender)         | `Table_02a–c_descriptives_*.csv`                                              |
| 6    | Non-parametric group comparisons + volcano plot                 | `Fig_02_volcano.png`, `Table_03_nonparam_comparisons.csv`                     |
| 7    | Multivariate: PCA, PERMANOVA, hierarchical + k-means clustering | `Fig_03–05_*.png`, `Table_04_permanova.csv`, `Table_05_clustering_purity.csv` |
| 8    | Correlation structure (within- and between-group Spearman)      | `Fig_06_corr_within_*.png`, `Fig_07_corr_between_*.png`                       |
| 9    | Canonical Correlation Analysis between variable groups          | `Fig_08_cca.png`, `Table_06_canonical_correlation.csv`                        |
| 10   | Weekly trends: mixed ANOVA, per-animal slopes, feed efficiency  | `Fig_09–10_*.png`, `Table_07–10_*.csv`                                        |
| 11   | (Intentionally empty — ML removed by design)                    | —                                                                             |
| 12   | Top-line summary report                                         | `Table_00_topline_summary.csv`, `outputs/data_processed.csv`                  |

A two-slide editable PowerPoint flowchart is also provided at
`docs/analysis_pipeline_flowchart.pptx`.

---

## Repository layout

```
.
├── analysis_pipeline.py                    # Main script (run top-to-bottom)
├── data.csv                                # Input data (not committed — see below)
├── docs/
│   └── analysis_pipeline_flowchart.pptx    # Editable flowchart of the pipeline
├── results_v1/                             # Auto-generated on first run
│   ├── figures/                            # PNG figures at 300 dpi
│   ├── tables/                             # CSV tables (one per analysis step)
│   └── outputs/                            # Processed dataset + artefacts
├── README.md
└── requirements.txt
```

The `results_v1/` directory is created automatically the first time the
script runs.

---

## Installation

### Requirements

- Python **3.10+**
- The packages listed in `requirements.txt` (see below)

### Setup

```bash
# Clone the repo
git clone https://github.com/SandipGarai/Goat-trials-DrG.git
cd <Goat-trials-DrG>

# Create a fresh virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### `requirements.txt`

```
numpy>=1.24
pandas>=2.0
scipy>=1.11
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.13
pingouin>=0.5.4
scikit-posthocs>=0.8.0
plotly>=5.18
```

---

## Input data format

The pipeline expects a single file named `data.csv` in the repository root.
Each row is one animal; required columns include:

| Column                                                                                                   | Type  | Notes                            |
| -------------------------------------------------------------------------------------------------------- | ----- | -------------------------------- |
| `Treat`                                                                                                  | int   | `1` = T1, `2` = T2               |
| `Gender`                                                                                                 | int   | `1` = Male, `2` = Female         |
| `DMD%`, `OMD%`, `CPD%`, `EED%`, `TCHOD%`, `NDFD%`, `ADFD%`                                               | float | Digestibility (%)                |
| `Conc_int`, `Roughage_int`, `DMI`, `OMI`, `CPI`, `EEI`, `TCHOI`, `NDFI`, `ADFI`                          | float | Intake                           |
| `DMI_%BW`, …, `ADFI_%BW`                                                                                 | float | Intake as % body weight          |
| `DMI_BW^0.75kg`, …, `ADFI_BW^0.75kg`                                                                     | float | Intake per metabolic body weight |
| `DCPi`, `DEEi`, `DTCHOi`, `TDNi`, `MEj(ARC)`, `ME(Mcal/kgDM)`, `MEI(tdn)`, `MEI(arc)`, …                 | float | Derived energy/nutrient metrics  |
| `Urea`, `Creat`, `SGOT`, `SGPT`, `ALP`, `Total_protein`, `Albumin`, `Globulin`, `Cholesterol`, `Glucose` | float | Serum biochemistry               |
| `WBC`, `WOC`, `LYM%`, `MON%`, `NEU%`, `EOS%`, `BASO%`, `RBC`, `HGB`, `HCT`, `MCV`, `MCH`, `MCHC`         | float | Haematology                      |
| `BW_Week_1` … `BW_Week_10`                                                                               | float | Weekly body weight (kg)          |
| `DMI_Week_1` … `DMI_Week_10`                                                                             | float | Weekly DMI                       |
| `Feeding_cost_week_1` … `Feeding_cost_week_10`                                                           | float | Weekly feeding cost              |
| `BW gain`                                                                                                | float | Summary gain                     |

The full, authoritative list is declared in the `VAR_GROUPS` dictionary at
the top of the script and is checked against the CSV header on every run —
the script will raise an `AssertionError` naming any missing column.

### Missing values

A single imputation is hard-coded: if `Glucose` has one missing value, it is
filled with the treatment-group median. Any other missing values should be
addressed before running the pipeline.

---

## Running the pipeline

```bash
python analysis_pipeline.py
```

Run time is typically under a minute on a modern laptop. On completion, all
figures, tables, and the processed dataset are written under `results_v1/`.

You can also run the script cell-by-cell in VS Code, Jupyter, or Spyder —
the `# %%` markers delimit executable cells.

---

## Reproducibility

- A single random seed (`SEED = 42`) drives PERMANOVA permutations, the
  permuted CCA null, and k-means initialisation.
- PERMANOVA uses **9 999 permutations**; the CCA permutation test uses **999**.
- BH-FDR correction is applied across the Mann–Whitney p-values of the full
  variable set.
- The color palette is the Okabe–Ito color-blind-safe set; all figures are
  saved at **300 dpi** with `pdf.fonttype = 42` (editable text in vector
  output).

---

## Statistical conventions

- **Within-group correlation heatmaps** — where both axes carry the same
  variables — are rendered as **lower-triangular** matrices only. The upper
  triangle mirrors the lower and is masked out to eliminate redundancy.
- **Between-group correlation heatmaps** — where the two axes carry
  different variable sets — are rendered as full rectangular matrices,
  because each cell carries unique information.
- Significance stars on heatmaps follow the common convention:
  `*` p < 0.05, `**` p < 0.01, `***` p < 0.001.
- Cliff's δ thresholds: |δ| ≥ 0.147 small, ≥ 0.33 medium, ≥ 0.474 large.

---

## Outputs reference

### Figures

| File                         | Content                                                       |
| ---------------------------- | ------------------------------------------------------------- |
| `Fig_01_power_analysis.png`  | Power curves at n = 9/9, 6/6, 3/3                             |
| `Fig_02_volcano.png`         | Cliff's δ vs –log₁₀(FDR-adjusted p)                           |
| `Fig_03_pca_scree.png`       | PCA scree + cumulative variance                               |
| `Fig_04_pca_biplot.png`      | PC1–PC2 biplot with treatment/gender labels and 95 % ellipses |
| `Fig_05_dendrogram.png`      | Ward hierarchical clustering dendrogram                       |
| `Fig_06_corr_within_*.png`   | Lower-triangular Spearman heatmaps, one per variable group    |
| `Fig_07_corr_between_*.png`  | Rectangular Spearman heatmaps between variable groups         |
| `Fig_08_cca.png`             | CCA scatter plots with first canonical variates               |
| `Fig_09_weekly_trends.png`   | Weekly BW / DMI / cost with 95 % CI bands                     |
| `Fig_10_feed_efficiency.png` | BW gain, FCR, cost-per-kg-gain by treatment                   |

### Tables

| File                                 | Content                              |
| ------------------------------------ | ------------------------------------ |
| `Table_00_topline_summary.csv`       | Single-row headline summary          |
| `Table_01_power_analysis.csv`        | Minimum detectable effect sizes      |
| `Table_02a–c_descriptives_*.csv`     | Descriptives (overall, male, female) |
| `Table_03_nonparam_comparisons.csv`  | MW-U, BM, Cliff's δ, HL shift, FDR   |
| `Table_04_permanova.csv`             | PERMANOVA for Treatment and Gender   |
| `Table_05_clustering_purity.csv`     | Ward-k2 / Ward-k3 / k-means purity   |
| `Table_06_canonical_correlation.csv` | CC1, CC2, permutation p for CC1      |
| `Table_07_mixed_anova_weekly.csv`    | Mixed ANOVA for BW / DMI / cost      |
| `Table_08_weekly_slopes.csv`         | Per-animal linear slopes             |
| `Table_09_slope_comparison.csv`      | Between-treatment slope tests        |
| `Table_10_feed_efficiency.csv`       | FCR and cost per kg gain             |
| `Table_S1_assumption_checks.csv`     | Shapiro-Wilk and Levene outputs      |

### Processed dataset

`outputs/data_processed.csv` — the input dataset augmented with:

- `hc_cluster_k2`, `hc_cluster_k3` — hierarchical-clustering assignments
- `km_cluster_k2` — k-means assignment
- `BW_gain_10w`, `FCR`, `Cost_per_kg_gain` — derived efficiency metrics

---

## Interpretation notes

- With only 9 animals per treatment group, the minimum detectable Cohen's
  _d_ at 80 % power and α = 0.05 is approximately 1.3. Only **large**
  effects can be detected reliably — absence of a significant result is
  not evidence of equivalence.
- The gender-stratified analyses (n = 3 vs 3 in the male stratum) are
  exploratory only; the stratum is underpowered for anything but the
  largest effects.
- FDR-significant findings should always be interpreted alongside the
  effect-size columns (Cliff's δ and Hodges–Lehmann shift), not p-values
  alone.

---

## Citation

If this pipeline contributes to a publication, please cite both the data
source and the methodology:

```bibtex
@misc{garai_feeding_pipeline_2026,
  title        = {Feeding Trial Data Analysis Pipeline},
  author       = {Garai, Sandip},
  year         = {2026},
  howpublished = {\url{https://github.com/SandipGarai/Goat-trials-DrG}},
}
```

Key methodological references:

- Anderson, M. J. (2001). _A new method for non-parametric multivariate
  analysis of variance._ Austral Ecology, 26, 32–46. (PERMANOVA)
- Brunner, E. & Munzel, U. (2000). _The nonparametric Behrens–Fisher
  problem: asymptotic theory and a small-sample approximation._
  Biometrical Journal, 42(1), 17–25.
- Konietschke, F., Schwab, K. & Pauly, M. (2021). _Small-sample inference
  in factorial designs._ Psychological Methods.
- Benjamini, Y. & Hochberg, Y. (1995). _Controlling the false discovery
  rate._ JRSS-B, 57(1), 289–300.

---

## License

This work is provided for academic and research purposes only.

Permission is granted to use, reproduce, and adapt this pipeline for non-commercial research, provided that appropriate credit is given to the author (Garai, Sandip).

Commercial use requires explicit permission from the author.

---

## Contact

Questions, bug reports, and suggestions are welcome via GitHub Issues.
