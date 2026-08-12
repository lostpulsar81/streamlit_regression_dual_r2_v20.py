# Interactive Regression Analysis — v20

This Streamlit app provides two analysis modes:

1. **Dose-response** regression across concentration levels.
2. **Parameter vs parameter** regression between two paired measured variables.

## Installation

Create a virtual environment if desired, then install the dependencies:

```bash
pip install -r requirements.txt
```

Run the app with:

```bash
streamlit run streamlit_regression_dual_r2_v20.py
```

---

# Excel file format

The required Excel layout depends on the selected **Analysis mode**.

## 1. Dose-response mode

Use a **wide-format table**.

- Row 1 contains the numeric concentration values only.
- Each column corresponds to one concentration.
- Rows below contain replicate measurements.
- Do not write units such as `mg C/L` inside the concentration cells.
- Blank replicate cells are allowed.

Example:

| 0 | 1 | 2 | 4 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|
| 82.8 | 88.0 | 92.0 | 79.7 | 75.7 | 65.0 |
| 85.9 | 87.0 | 91.0 | 77.0 | 75.0 | 66.0 |
| 83.0 | 94.9 | 90.0 | 75.0 | 79.4 | 68.0 |

The app interprets all values below each concentration as replicates belonging to that concentration.

### Dose-response features

- Linear or polynomial regression.
- Fit on **group means** or **raw replicates**.
- SD or SEM error bars.
- Optional SEM- or SD-weighted regression on group means.
- R² on fit basis, means, and raw data.
- Global polynomial-model F test and p-value.
- Estimated **X opt**.
- **Best observed concentration**.
- Automatic warning when no reliable internal optimum is supported.
- Omit one or more concentration levels.
- Show/hide regression curve, X opt, and best observed concentration.
- Line or bar-chart display.

### SD versus SEM

**SD** describes the spread of individual replicate values around the mean and is generally the preferred error bar when the goal is to show biological or experimental variability.

**SEM** describes the uncertainty of the estimated group mean and is calculated as:

`SEM = SD / sqrt(n)`

When fitting **group means with weights**, SEM is generally more appropriate than SD because it represents the uncertainty associated with each mean. A useful setup for many biological datasets is therefore:

- display **mean ± SD** on the graph;
- use **SEM** for weighting the regression on group means.

---

## 2. Parameter vs parameter mode

Use a **tidy / paired table**.

- Row 1 contains column names.
- Each subsequent row represents one observation.
- The X and Y values on the same row must belong to the same sample, subject, replicate, or experimental unit.
- Additional columns can contain sample names, treatment groups, concentrations, sites, dates, or other grouping information.
- Rows with missing X or Y values are excluded from the paired regression.

Example:

| Sample | Parameter_X | Parameter_Y | Treatment |
|---|---:|---:|---|
| P1 | 1.20 | 10.4 | Control |
| P2 | 1.80 | 13.1 | Control |
| P3 | 2.40 | 18.8 | Treatment A |
| P4 | 3.10 | 24.2 | Treatment A |

In the app:

- select `Parameter_X` as the **X parameter**;
- select `Parameter_Y` as the **Y parameter**;
- optionally choose `Treatment` as **Group / color by**.

Do not average X and Y independently before fitting unless the scientific question explicitly concerns group means. Keeping the original paired observations preserves the real relationship between the two measured variables.

### Available relationship models

- **Linear** — straight-line relationship.
- **Quadratic** — one curved bend; useful for U-shaped or inverted-U patterns.
- **Cubic** — more flexible curvature but more prone to overfitting.
- **Exponential** — accelerating increase or decay.
- **Logarithmic** — rapid initial change followed by flattening; requires X > 0.
- **Power** — scaling relationship `y = a*x^b`; requires X > 0.
- **Michaelis-Menten (saturation)** — saturating relationship approaching a plateau; requires X >= 0.

If a grouping column is selected, the app can either:

- fit **one curve to all paired observations**, while coloring points by group; or
- calculate a **separate fit for each group**.

---

# Interpreting parameter-vs-parameter results

## R²

R² is the fraction of variability in Y explained by the fitted model on the paired observations. A larger R² indicates that the model describes more of the observed variation, but a high R² alone does not prove that the chosen model is scientifically correct.

## RMSE

RMSE is the typical residual prediction error expressed in the original units of Y. Lower RMSE indicates smaller residual errors when comparing fits for the same Y variable and dataset.

## AICc

AICc is the Akaike Information Criterion corrected for small sample sizes. It is especially useful for comparing competing models fitted to the **same observations**.

- Lower AICc is preferred.
- A difference of roughly 2 begins to favor the lower-AICc model.
- Larger differences provide stronger support.
- Do not compare AICc values calculated from different subsets of observations.

AICc helps avoid selecting an unnecessarily complicated model simply because it has a slightly larger R².

## Pearson r and p-value

Pearson correlation measures **linear** association between X and Y. Its p-value tests whether the linear correlation differs from zero. It is not a general test of nonlinear model quality.

## Spearman rho and p-value

Spearman correlation measures **monotonic** association using ranks. It is less dependent on a straight-line relationship than Pearson correlation, but it can still miss relationships that change direction, such as a strong U-shaped curve.

Neither Pearson nor Spearman correlation establishes causality.

---

# Model-selection guidance

For nonlinear parameter relationships, do not select a model only because it has the highest R². Consider together:

- visual agreement between curve and scatter;
- R²;
- RMSE;
- AICc;
- number of observations;
- residual structure;
- model complexity;
- scientific plausibility.

Prefer the simpler model when two models describe the same dataset similarly well.

---

# Output

Plots can be downloaded directly from the app.

- PNG export uses a **transparent background**.
- The output filename is generated automatically as:

`<Excel sheet name>_regression.png`

or the selected image format equivalent.
