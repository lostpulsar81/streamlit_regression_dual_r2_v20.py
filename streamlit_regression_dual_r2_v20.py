import io
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from scipy.optimize import curve_fit

st.set_page_config(layout="wide")
st.title("Interactive Regression Analysis")
st.caption(
    "Dose-response regression or nonlinear regression between two measured parameters, with publication-ready plots and interpretation help."
)


# -----------------------------
# Shared helpers
# -----------------------------
def poly(x, *coeffs):
    x = np.asarray(x, dtype=float)
    return sum(c * x**i for i, c in enumerate(coeffs))


def format_equation(coeffs):
    parts = []
    for i, c in enumerate(coeffs):
        if i == 0:
            parts.append(f"{c:.6g}")
        elif i == 1:
            parts.append(f"{c:+.6g}·x")
        else:
            parts.append(f"{c:+.6g}·x^{i}")
    return "y = " + " ".join(parts)


def compute_r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0:
        return np.nan
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan


def compute_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        return np.nan
    residuals = y_true[mask] - y_pred[mask]
    return float(np.sqrt(np.mean(residuals**2)))


def compute_aicc(y_true, y_pred, n_params):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = y_true.size
    if n == 0:
        return np.nan
    rss = float(np.sum((y_true - y_pred) ** 2))
    if rss <= 0:
        rss = np.finfo(float).tiny
    aic = n * np.log(rss / n) + 2 * n_params
    if n <= n_params + 1:
        return np.nan
    return float(aic + (2 * n_params * (n_params + 1)) / (n - n_params - 1))


def overall_model_test(y_true, y_pred, predictors):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    n = len(y_true)
    denom_df = n - (predictors + 1)

    if predictors <= 0 or denom_df <= 0:
        return np.nan, np.nan
    if ss_res <= 0:
        return np.inf, 0.0

    f_stat = ((ss_tot - ss_res) / predictors) / (ss_res / denom_df)
    p_value = 1 - stats.f.cdf(f_stat, predictors, denom_df)
    return f_stat, p_value


def fit_model(x, y, degree, sigma=None, absolute_sigma=False):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    p0 = np.ones(degree + 1, dtype=float)
    params, cov = curve_fit(
        lambda xx, *a: poly(xx, *a),
        x,
        y,
        p0=p0,
        sigma=sigma,
        absolute_sigma=absolute_sigma,
        maxfev=20000,
    )
    param_errors = np.sqrt(np.diag(cov)) if cov is not None else np.full(len(params), np.nan)
    y_pred = poly(x, *params)
    return params, param_errors, y_pred


def safe_output_stem(sheet_name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(sheet_name).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return f"{cleaned or 'sheet'}_regression"


def add_confined_annotation(ax, x, y, text, font_size, color="orange"):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_rel = 0.5 if x1 == x0 else (x - x0) / (x1 - x0)
    y_rel = 0.5 if y1 == y0 else (y - y0) / (y1 - y0)
    dx = -14 if x_rel > 0.78 else 14
    dy = -14 if y_rel > 0.86 else 14
    ha = "right" if dx < 0 else "left"
    va = "top" if dy < 0 else "bottom"
    ann = ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=max(font_size, 8),
        color=color,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, alpha=0.8),
        arrowprops=dict(arrowstyle="-", color=color, lw=1),
        annotation_clip=True,
        zorder=6,
    )
    ann.set_clip_on(True)
    return ann


def add_notice_below_legend(ax, fig, legend, text, font_size, color="crimson"):
    if legend is None:
        x_axes, y_axes = 0.98, 0.78
    else:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox_disp = legend.get_window_extent(renderer=renderer)
        bbox_axes = bbox_disp.transformed(ax.transAxes.inverted())
        x_axes = min(0.98, bbox_axes.x1)
        y_axes = max(0.08, bbox_axes.y0 - 0.03)
    txt = ax.text(
        x_axes,
        y_axes,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=max(font_size, 9),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, alpha=0.92),
        color=color,
        zorder=7,
    )
    txt.set_clip_on(False)
    return txt


def interpret_fit_quality(p_value, r2_fit_basis, fit_basis_label):
    if not np.isfinite(p_value) or not np.isfinite(r2_fit_basis):
        return (
            "Interpretation unavailable.",
            "The global model test or R² could not be computed from the current data and model settings.",
            "The p-value tests whether the fitted polynomial model improves over a flat no-effect model.",
            "R² shows how much variability is explained on the chosen fit basis.",
        )

    if p_value < 0.001:
        p_text = "very strong statistical evidence that the fitted model improves over a flat no-effect model"
    elif p_value < 0.05:
        p_text = "statistical evidence that the fitted model improves over a flat no-effect model"
    elif p_value < 0.10:
        p_text = "weak or borderline statistical evidence that the fitted model improves over a flat no-effect model"
    else:
        p_text = "no clear statistical evidence that the fitted model improves over a flat no-effect model"

    if r2_fit_basis < 0.10:
        r2_text = "very low explanatory power"
    elif r2_fit_basis < 0.30:
        r2_text = "low explanatory power"
    elif r2_fit_basis < 0.50:
        r2_text = "moderate explanatory power"
    elif r2_fit_basis < 0.75:
        r2_text = "good explanatory power"
    else:
        r2_text = "strong explanatory power"

    if p_value < 0.05 and r2_fit_basis < 0.20:
        headline = "Significant trend, but weak explanatory power."
        detail = (
            f"On the selected fit basis ({fit_basis_label}), the model detects a statistically significant trend, "
            "but it explains only a small part of the total variability. Treat the curve mainly as descriptive/interpolative."
        )
    elif p_value < 0.05 and r2_fit_basis < 0.50:
        headline = "Significant trend with modest explanatory power."
        detail = (
            f"On the selected fit basis ({fit_basis_label}), the model captures a real trend and explains a moderate fraction "
            "of the variability. The fit is useful, but predictions and X opt should still be interpreted with caution."
        )
    elif p_value < 0.05:
        headline = "Significant trend with strong explanatory power."
        detail = (
            f"On the selected fit basis ({fit_basis_label}), the model is statistically significant and explains a large fraction "
            "of the variability. This supports a relatively strong fitted relationship in the current dataset."
        )
    elif r2_fit_basis >= 0.50:
        headline = "Reasonable curve shape, but not statistically supported."
        detail = (
            f"On the selected fit basis ({fit_basis_label}), the curve follows the data reasonably well, but the global model test "
            "is not statistically significant. Avoid over-interpreting X opt unless supported by other analyses."
        )
    else:
        headline = "Weak support for the fitted relationship."
        detail = (
            f"On the selected fit basis ({fit_basis_label}), the model is not statistically significant and explains little variability. "
            "This fit should be treated as exploratory only."
        )

    return headline, detail, f"p-value: {p_text}.", f"R²: {r2_text} on the selected fit basis."


# -----------------------------
# Dose-response helpers
# -----------------------------
def build_raw_vectors(concentrations, data_df):
    x_blocks, y_blocks = [], []
    for idx, conc in enumerate(concentrations):
        vals = pd.to_numeric(data_df.iloc[:, idx], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size:
            x_blocks.append(np.full(vals.shape, float(conc), dtype=float))
            y_blocks.append(vals)
    if not x_blocks:
        return np.array([], dtype=float), np.array([], dtype=float)
    return np.concatenate(x_blocks), np.concatenate(y_blocks)


def choose_vector(option_name, std_values, sem_values):
    if option_name == "SD":
        return std_values
    if option_name == "SEM":
        return sem_values
    return None


def get_numeric_bar_width(concentrations):
    unique_sorted = np.unique(np.asarray(concentrations, dtype=float))
    if unique_sorted.size > 1:
        diffs = np.diff(unique_sorted)
        positive_diffs = diffs[diffs > 0]
        if positive_diffs.size:
            return 0.6 * float(np.min(positive_diffs))
    x_range = float(np.max(unique_sorted) - np.min(unique_sorted)) if unique_sorted.size else 1.0
    return max(1.0, 0.08 * x_range if x_range > 0 else 1.0)


def build_display_mapping(concentrations, mode):
    concentrations = np.asarray(concentrations, dtype=float)
    if mode == "Categorical (equal spacing, visual only)":
        positions = np.arange(len(concentrations), dtype=float)

        def mapper(values):
            values = np.asarray(values, dtype=float)
            return np.interp(values, concentrations, positions)

        return positions, mapper, 0.6

    positions = concentrations.astype(float)

    def mapper(values):
        return np.asarray(values, dtype=float)

    return positions, mapper, get_numeric_bar_width(concentrations)


def format_concentration_label(value):
    value = float(value)
    if np.isclose(value, round(value)):
        return str(int(round(value)))
    return f"{value:g}"


def get_omit_options(excel_file, sheet_name):
    try:
        header_df = pd.read_excel(excel_file, sheet_name=sheet_name, header=None, nrows=1)
        if header_df.empty:
            return []
        concentrations = pd.to_numeric(header_df.iloc[0, :], errors="coerce").dropna().to_numpy(dtype=float)
        return [format_concentration_label(v) for v in concentrations]
    except Exception:
        return []


def assess_xopt_confidence(p_value, r2_raw, threshold=0.20):
    if not np.isfinite(p_value) or not np.isfinite(r2_raw):
        return "X opt: confidence unavailable", "Confidence in X opt could not be assessed.", False
    if p_value >= 0.05 or r2_raw < threshold:
        return (
            "X opt: low-confidence estimate",
            (
                f"X opt is low-confidence because p-value is {'≥' if p_value >= 0.05 else '<'} 0.05 and/or "
                f"R² (raw) is {'<' if r2_raw < threshold else '≥'} {threshold:.2f}. Replicate variability is high relative to the fitted trend."
            ),
            True,
        )
    return (
        "X opt: supported estimate",
        f"X opt is reasonably supported because p-value < 0.05 and R² (raw) ≥ {threshold:.2f}.",
        False,
    )


def assess_internal_optimum(max_concentration, concentrations, p_value, r2_raw, threshold=0.20):
    concentrations = np.asarray(concentrations, dtype=float)
    x_min, x_max = float(np.min(concentrations)), float(np.max(concentrations))
    x_span = x_max - x_min
    tol = max(1e-9, 0.01 * x_span)
    boundary_optimum = abs(max_concentration - x_min) <= tol or abs(max_concentration - x_max) <= tol
    if boundary_optimum:
        reasons = ["the fitted maximum falls at the edge of the tested concentration range rather than at an internal concentration"]
        if not np.isfinite(p_value) or p_value >= 0.05:
            reasons.append("the global model test is not statistically significant")
        if not np.isfinite(r2_raw) or r2_raw < threshold:
            reasons.append("replicate variability is high relative to the fitted trend")
        return (
            "No reliable internal optimum detected within tested range",
            "No reliable internal optimum detected within the tested range because " + "; ".join(reasons) + ".",
            True,
            True,
        )
    if (not np.isfinite(p_value)) or (not np.isfinite(r2_raw)) or p_value >= 0.05 or r2_raw < threshold:
        return (
            "Internal optimum detected, but with weak support",
            "The fitted maximum lies within the tested range, but replicate variability and/or the global model test provide weak support. Treat X opt as a low-confidence estimate.",
            True,
            False,
        )
    return (
        "Reliable internal optimum detected within tested range",
        "The fitted maximum lies within the tested range and the regression support is acceptable for interpreting an internal optimum.",
        False,
        False,
    )


# -----------------------------
# Parameter-vs-parameter helpers
# -----------------------------
def relationship_function(model_name):
    if model_name == "Linear":
        return lambda x, a, b: a + b * x
    if model_name == "Quadratic":
        return lambda x, a, b, c: a + b * x + c * x**2
    if model_name == "Cubic":
        return lambda x, a, b, c, d: a + b * x + c * x**2 + d * x**3
    if model_name == "Exponential":
        return lambda x, a, b, c: a * np.exp(np.clip(b * x, -700, 700)) + c
    if model_name == "Logarithmic":
        return lambda x, a, b: a + b * np.log(x)
    if model_name == "Power":
        return lambda x, a, b: a * np.power(x, b)
    if model_name == "Michaelis-Menten (saturation)":
        return lambda x, vmax, km: vmax * x / (km + x)
    raise ValueError(f"Unsupported model: {model_name}")


def relationship_initial_guess(model_name, x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    span_x = max(float(np.ptp(x)), 1e-9)
    span_y = max(float(np.ptp(y)), 1e-9)

    if model_name == "Linear":
        slope, intercept = np.polyfit(x, y, 1)
        return [intercept, slope], (-np.inf, np.inf)
    if model_name == "Quadratic":
        c2, c1, c0 = np.polyfit(x, y, 2)
        return [c0, c1, c2], (-np.inf, np.inf)
    if model_name == "Cubic":
        c3, c2, c1, c0 = np.polyfit(x, y, 3)
        return [c0, c1, c2, c3], (-np.inf, np.inf)
    if model_name == "Exponential":
        corr = np.corrcoef(x, y)[0, 1] if x.size > 1 else 0.0
        sign = 1.0 if np.isfinite(corr) and corr >= 0 else -1.0
        return [span_y, sign / span_x, float(np.min(y))], (-np.inf, np.inf)
    if model_name == "Logarithmic":
        if np.any(x <= 0):
            raise ValueError("Logarithmic regression requires all X values to be > 0.")
        slope, intercept = np.polyfit(np.log(x), y, 1)
        return [intercept, slope], (-np.inf, np.inf)
    if model_name == "Power":
        if np.any(x <= 0):
            raise ValueError("Power regression requires all X values to be > 0.")
        if np.all(y > 0):
            slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
            return [float(np.exp(intercept)), float(slope)], (-np.inf, np.inf)
        return [float(np.nanmedian(y)) if np.nanmedian(y) != 0 else 1.0, 1.0], (-np.inf, np.inf)
    if model_name == "Michaelis-Menten (saturation)":
        if np.any(x < 0):
            raise ValueError("Michaelis-Menten regression requires X values to be ≥ 0.")
        positive_x = x[x > 0]
        km0 = float(np.median(positive_x)) if positive_x.size else 1.0
        vmax0 = float(np.max(y)) if np.max(y) != 0 else 1.0
        return [vmax0, km0], ([-np.inf, 1e-12], [np.inf, np.inf])
    raise ValueError(f"Unsupported model: {model_name}")


def fit_relationship(x, y, model_name):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3:
        raise ValueError("At least 3 paired observations are required.")
    if np.unique(x).size < 2:
        raise ValueError("X must contain at least two distinct values.")

    func = relationship_function(model_name)
    p0, bounds = relationship_initial_guess(model_name, x, y)
    min_points = len(p0) + 1
    if x.size < min_points:
        raise ValueError(f"{model_name} requires at least {min_points} paired observations for a stable fit.")

    params, cov = curve_fit(func, x, y, p0=p0, bounds=bounds, maxfev=100000)
    pred = func(x, *params)
    se = np.sqrt(np.diag(cov)) if cov is not None else np.full(len(params), np.nan)
    return func, np.asarray(params), np.asarray(se), pred


def format_relationship_equation(model_name, p):
    if model_name == "Linear":
        return f"y = {p[0]:.6g} {p[1]:+.6g}·x"
    if model_name == "Quadratic":
        return f"y = {p[0]:.6g} {p[1]:+.6g}·x {p[2]:+.6g}·x²"
    if model_name == "Cubic":
        return f"y = {p[0]:.6g} {p[1]:+.6g}·x {p[2]:+.6g}·x² {p[3]:+.6g}·x³"
    if model_name == "Exponential":
        return f"y = {p[0]:.6g}·exp({p[1]:.6g}·x) {p[2]:+.6g}"
    if model_name == "Logarithmic":
        return f"y = {p[0]:.6g} {p[1]:+.6g}·ln(x)"
    if model_name == "Power":
        return f"y = {p[0]:.6g}·x^{p[1]:.6g}"
    if model_name == "Michaelis-Menten (saturation)":
        return f"y = ({p[0]:.6g}·x) / ({p[1]:.6g} + x)"
    return ""


def get_numeric_columns(df, min_numeric=3):
    cols = []
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() >= min_numeric:
            cols.append(col)
    return cols


def paired_xy(df, x_col, y_col):
    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")
    mask = x.notna() & y.notna()
    return x[mask].to_numpy(dtype=float), y[mask].to_numpy(dtype=float), mask


def association_stats(x, y):
    if len(x) < 3:
        return np.nan, np.nan, np.nan, np.nan
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_rho, spearman_p = stats.spearmanr(x, y)
    return pearson_r, pearson_p, spearman_rho, spearman_p


def interpret_relationship(r2, rmse, aicc, pearson_p, spearman_p, model_name):
    if not np.isfinite(r2):
        return "Fit quality could not be interpreted."
    if r2 < 0.20:
        strength = "weak"
    elif r2 < 0.50:
        strength = "modest"
    elif r2 < 0.75:
        strength = "good"
    else:
        strength = "strong"
    assoc = []
    if np.isfinite(pearson_p):
        assoc.append(f"Pearson p {'<' if pearson_p < 0.05 else '≥'} 0.05")
    if np.isfinite(spearman_p):
        assoc.append(f"Spearman p {'<' if spearman_p < 0.05 else '≥'} 0.05")
    assoc_text = "; ".join(assoc) if assoc else "association tests unavailable"
    return (
        f"The {model_name} model shows {strength} explanatory power (R² = {r2:.3f}). "
        f"RMSE = {rmse:.3g}; AICc = {aicc:.3g} if defined. {assoc_text}. "
        "Use R² to judge explained variability, RMSE to judge prediction error in Y units, and AICc mainly to compare competing models fitted to the same paired dataset."
    )


# -----------------------------
# Sidebar / controls
# -----------------------------
excel_file = None
sheet_name = None
parameter_df = None
omitted_concentration_labels = []

left_col, right_col = st.columns([1, 2])

with left_col:
    with st.container(border=True):
        st.subheader("Data")
        analysis_mode = st.selectbox(
            "Analysis mode",
            ["Dose-response", "Parameter vs parameter"],
            index=0,
            help="Dose-response expects concentrations across columns. Parameter vs parameter expects one observation per row with named columns.",
        )
        uploaded_file = st.file_uploader("Upload Excel file", type=["xlsx", "xls"])

        if uploaded_file is not None:
            try:
                excel_file = pd.ExcelFile(uploaded_file)
                available_sheets = excel_file.sheet_names
                if not available_sheets:
                    st.error("The uploaded Excel file does not contain any visible sheets.")
                    st.stop()
                sheet_name = st.selectbox("Sheet name", available_sheets, index=0)

                if analysis_mode == "Dose-response":
                    omit_options = get_omit_options(excel_file, sheet_name)
                    omitted_concentration_labels = st.multiselect(
                        "Omit concentrations",
                        options=omit_options,
                        default=[],
                        help="Exclude selected concentration levels from the regression, summary statistics, and graph.",
                    )
                else:
                    parameter_df = pd.read_excel(excel_file, sheet_name=sheet_name, header=0)
                    numeric_cols = get_numeric_columns(parameter_df)
                    if len(numeric_cols) < 2:
                        st.error("Parameter vs parameter mode requires at least two numeric columns with headers in row 1.")
                        st.stop()
                    x_parameter = st.selectbox("X parameter", numeric_cols, index=0)
                    y_candidates = [c for c in numeric_cols if c != x_parameter]
                    y_parameter = st.selectbox("Y parameter", y_candidates, index=0)
                    group_candidates = ["None"] + [str(c) for c in parameter_df.columns if c not in {x_parameter, y_parameter}]
                    group_parameter = st.selectbox(
                        "Group / color by",
                        group_candidates,
                        index=0,
                        help="Optional column used to color points by treatment, concentration, sample class, etc.",
                    )
            except Exception as exc:
                st.error(f"Unable to read the Excel file or its sheet names: {exc}")
                st.stop()
        else:
            st.text_input("Sheet name", value="", disabled=True, placeholder="Upload a file to load the first sheet automatically")

    with st.container(border=True):
        st.subheader("Model")
        line_color = st.color_picker("Regression curve color", value="#1f77b4")

        if analysis_mode == "Dose-response":
            chart_type = st.selectbox("Chart type", ["Line", "Bar"])
            x_display_mode = st.selectbox(
                "X-axis display",
                ["Numeric (true spacing)", "Categorical (equal spacing, visual only)"],
                index=0,
                help="Numeric keeps the real concentration spacing. Categorical spreads labels evenly only for display, while the fit still uses the true concentration values.",
            )
            model_type = st.selectbox("Regression type", ["Linear", "Polynomial"], index=1)
            degree = 1 if model_type == "Linear" else st.slider("Polynomial degree", 2, 10, 2)
            fit_basis = st.selectbox(
                "Fit based on",
                ["Group means", "Raw replicates"],
                help="Group means fits one mean value per concentration. Raw replicates fits all individual replicate values.",
            )
            if "show_raw_points" not in st.session_state:
                st.session_state.show_raw_points = False
            if fit_basis == "Raw replicates":
                st.session_state.show_raw_points = True
            display_error_type = st.selectbox(
                "Error bars shown on mean points",
                ["SD", "SEM"],
                index=0,
                help="SD shows the spread of replicate values. SEM shows the uncertainty of the mean.",
            )
            weight_basis = st.selectbox(
                "Weights for mean fit",
                ["None", "SEM", "SD"],
                index=1,
                disabled=(fit_basis == "Raw replicates"),
                help="Used only when fitting group means. Recommended: show SD on the graph, but weight the mean fit with SEM.",
            )
            show_raw_points = st.checkbox(
                "Show raw replicate points",
                key="show_raw_points",
                disabled=(fit_basis == "Raw replicates"),
                help="Automatically enabled when the fit is based on raw replicates.",
            )
            show_regression_curve = st.checkbox("Show regression curve", value=True)
            show_xopt_marker = st.checkbox("Show X opt", value=True, disabled=(not show_regression_curve))
            show_best_observed_marker = st.checkbox("Show best observed concentration", value=False)
        else:
            relationship_model = st.selectbox(
                "Relationship model",
                ["Linear", "Quadratic", "Cubic", "Exponential", "Logarithmic", "Power", "Michaelis-Menten (saturation)"],
                index=1,
                help="Choose the functional form to fit between the two measured parameters.",
            )
            if uploaded_file is not None and parameter_df is not None and group_parameter != "None":
                fit_scope = st.selectbox(
                    "Fit scope",
                    ["All data", "Separate fit by group"],
                    index=0,
                    help="Fit one curve across all paired observations or a separate curve within each group.",
                )
            else:
                fit_scope = "All data"
            show_regression_curve = st.checkbox("Show regression curve", value=True)
            show_parameter_stats_box = st.checkbox("Show statistics box", value=True)

    with st.container(border=True):
        st.subheader("Text")
        if analysis_mode == "Dose-response":
            default_title = f"{sheet_name} regression" if sheet_name else "Regression analysis"
            default_y = sheet_name if sheet_name else "Response variable"
            default_x = ""
        else:
            xnm = str(x_parameter) if uploaded_file is not None and parameter_df is not None else "X parameter"
            ynm = str(y_parameter) if uploaded_file is not None and parameter_df is not None else "Y parameter"
            default_title = f"{ynm} vs {xnm}" if uploaded_file is not None else "Parameter vs parameter regression"
            default_y = ynm
            default_x = xnm
        title = st.text_input("Plot title", default_title)
        x_label_override = st.text_input("X-axis label", default_x)
        y_label = st.text_input("Y-axis label", default_y)

    with st.container(border=True):
        st.subheader("Fonts")
        font_size_legend = st.slider("Legend font size", 6, 24, 10)
        font_size_tick = st.slider("Axis tick font size", 6, 24, 10)
        font_size_axis_titles = st.slider("Axis title font size", 6, 24, 12)
        font_size_title = st.slider("Plot title font size", 6, 30, 14)
        font_size_stats_box = st.slider("Stats box font size", 6, 24, 9)

    with st.container(border=True):
        st.subheader("Saving")
        save_format = st.selectbox("Format", ["png", "jpg"], index=0)
        if sheet_name:
            st.caption(f"Output file name: {safe_output_stem(sheet_name)}.{save_format}")


# -----------------------------
# Help
# -----------------------------
with right_col:
    with st.expander("Help: Excel file layout and recommended use", expanded=False):
        st.markdown("### 1) Dose-response mode")
        st.write(
            "Use a **wide table**. The first row contains only numeric concentrations. Each column is one concentration, and the rows below contain replicate measurements. Do not include units in the concentration cells. Blank replicate cells are allowed."
        )
        st.code(
            "0\t1\t2\t4\t8\t16\n"
            "82.8\t88.0\t92.0\t79.7\t75.7\t65.0\n"
            "85.9\t87.0\t91.0\t77.0\t75.0\t66.0\n"
            "83.0\t94.9\t90.0\t75.0\t79.4\t68.0",
            language="text",
        )
        st.write(
            "**Interpretation:** concentrations are read from row 1; all values below a concentration are treated as replicates for that concentration."
        )

        st.markdown("### 2) Parameter vs parameter mode")
        st.write(
            "Use a **tidy/paired table**. Row 1 contains column names. Each subsequent row represents one paired observation. The X and Y values on the same row must come from the same sample, subject, replicate, or experimental unit."
        )
        st.code(
            "Sample\tParameter_X\tParameter_Y\tTreatment\n"
            "P1\t1.20\t10.4\tControl\n"
            "P2\t1.80\t13.1\tControl\n"
            "P3\t2.40\t18.8\tTreatment A\n"
            "P4\t3.10\t24.2\tTreatment A",
            language="text",
        )
        st.write(
            "Select **Parameter_X** as X and **Parameter_Y** as Y. The optional **Group / color by** column can contain treatments, concentrations, sample classes, sites, dates, or any other grouping variable. Rows with a missing X or Y value are excluded from the paired regression."
        )
        st.info(
            "For parameter-vs-parameter regression, do not average X and Y separately before fitting unless the scientific question specifically concerns group means. Keeping paired raw observations preserves the actual relationship between the two measured variables."
        )

        st.markdown("### Model guidance")
        st.write(
            "- **Linear**: approximately straight relationship.\n"
            "- **Quadratic**: one curved bend; useful for U-shaped or inverted-U relationships.\n"
            "- **Cubic**: more flexible curvature, but easier to overfit.\n"
            "- **Exponential**: accelerating increase or decay.\n"
            "- **Logarithmic**: rapid early change followed by flattening; requires X > 0.\n"
            "- **Power**: scaling relationship of the form y = a·x^b; requires X > 0.\n"
            "- **Michaelis-Menten (saturation)**: saturating response approaching a plateau; requires X ≥ 0."
        )
        st.write(
            "In parameter-vs-parameter mode, **R²** describes explained variability, **RMSE** gives residual error in Y units, and **AICc** is useful for comparing different models fitted to the exact same paired dataset. Lower AICc is better."
        )

        st.markdown("### SD versus SEM in dose-response mode")
        st.write(
            "**SD** describes the spread of individual replicates around the mean and is usually the better choice for showing biological/experimental variability. **SEM** describes the precision of the estimated mean (SEM = SD/√n). When fitting group means with weights, SEM is generally the more appropriate weighting quantity because it reflects uncertainty of the mean."
        )


# -----------------------------
# Dose-response analysis
# -----------------------------
if analysis_mode == "Dose-response":
    with right_col:
        if uploaded_file and sheet_name:
            try:
                raw_df = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
                if raw_df.shape[0] < 2 or raw_df.shape[1] < 2:
                    st.error("The selected sheet must contain concentrations in row 1 and replicate data below.")
                    st.stop()

                concentrations = pd.to_numeric(raw_df.iloc[0, :], errors="raise").to_numpy(dtype=float)
                data_df = raw_df.iloc[1:, :].apply(pd.to_numeric, errors="coerce").dropna(how="all")
                if data_df.empty:
                    st.error("No replicate data found below the concentration row.")
                    st.stop()

                if omitted_concentration_labels:
                    omitted_set = set(omitted_concentration_labels)
                    keep_mask = np.array([format_concentration_label(v) not in omitted_set for v in concentrations], dtype=bool)
                    concentrations = concentrations[keep_mask]
                    data_df = data_df.loc[:, keep_mask]

                if len(concentrations) < 2:
                    st.error("At least two non-omitted concentration levels are required.")
                    st.stop()

                order = np.argsort(concentrations)
                concentrations = concentrations[order]
                data_df = data_df.iloc[:, order]

                mean_heights = data_df.mean().to_numpy(dtype=float)
                std_heights = data_df.std(ddof=1).to_numpy(dtype=float)
                counts = data_df.count().to_numpy(dtype=float)
                sem_heights = np.divide(std_heights, np.sqrt(counts), out=np.full_like(std_heights, np.nan), where=counts > 0)
                x_raw, y_raw = build_raw_vectors(concentrations, data_df)
                displayed_error_values = choose_vector(display_error_type, std_heights, sem_heights)
                x_label = x_label_override.strip() if x_label_override.strip() else "Concentration"

                fit_on_means = fit_basis == "Group means"
                sigma = None
                absolute_sigma = False
                weighting_description = "unweighted"
                effective_weight_basis = weight_basis if fit_on_means else "Ignored (raw replicate fit)"

                if fit_on_means:
                    x_fit_data, y_fit_data = concentrations, mean_heights
                    if weight_basis != "None":
                        sigma = choose_vector(weight_basis, std_heights, sem_heights)
                        if sigma is None or np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
                            st.error(f"For weighted regression on means, all {weight_basis} values must be finite and > 0.")
                            st.stop()
                        absolute_sigma = True
                        weighting_description = f"weighted by {weight_basis}"
                else:
                    x_fit_data, y_fit_data = x_raw, y_raw

                params, _, y_pred_fit_basis = fit_model(x_fit_data, y_fit_data, degree, sigma=sigma, absolute_sigma=absolute_sigma)
                x_fit = np.linspace(float(np.min(concentrations)), float(np.max(concentrations)), 600)
                y_fit = poly(x_fit, *params)
                y_pred_means = poly(concentrations, *params)
                y_pred_raw = poly(x_raw, *params)

                r2_fit_basis = compute_r2(y_fit_data, y_pred_fit_basis)
                r2_means = compute_r2(mean_heights, y_pred_means)
                r2_raw = compute_r2(y_raw, y_pred_raw)
                f_stat, p_value = overall_model_test(y_fit_data, y_pred_fit_basis, degree)

                max_index = int(np.argmax(y_fit))
                max_concentration = float(x_fit[max_index])
                max_height = float(y_fit[max_index])
                equation = format_equation(params)
                max_data_index = int(np.argmax(mean_heights))
                max_data_concentration = float(concentrations[max_data_index])
                max_data_height = float(mean_heights[max_data_index])

                display_positions, display_mapper, bar_width = build_display_mapping(concentrations, x_display_mode)
                x_plot_means = display_mapper(concentrations)
                x_plot_raw = display_mapper(x_raw)
                x_plot_fit = display_mapper(x_fit)
                x_plot_max = float(display_mapper(np.array([max_concentration]))[0])

                fig, ax = plt.subplots(figsize=(11 if x_display_mode.startswith("Categorical") else 12, 6.5))
                rng = np.random.default_rng(0)
                if chart_type == "Bar":
                    ax.bar(x_plot_means, mean_heights, width=bar_width, yerr=displayed_error_values, capsize=5,
                           color="#d9d9d9", edgecolor="black", linewidth=1,
                           label=f"Mean ± error ({display_error_type})", zorder=2)
                    if show_raw_points:
                        jitter = 0.18 * bar_width
                        ax.scatter(x_plot_raw + rng.uniform(-jitter, jitter, size=x_raw.size), y_raw, alpha=0.35, s=24, label="Raw replicates", zorder=3)
                else:
                    if show_raw_points:
                        jitter = 0.045 if x_display_mode.startswith("Categorical") else 0.0
                        raw_x_plot = x_plot_raw + rng.uniform(-jitter, jitter, size=x_raw.size) if jitter else x_plot_raw
                        ax.scatter(raw_x_plot, y_raw, alpha=0.25, s=28, label="Raw replicates", zorder=2)
                    ax.errorbar(x_plot_means, mean_heights, yerr=displayed_error_values, fmt="o", capsize=5,
                                color="black", markersize=6, label=f"Mean ± error ({display_error_type})", zorder=4)

                fit_basis_label = "means" if fit_on_means else "raw replicates"
                fit_headline, fit_detail, fit_p_explanation, fit_r2_explanation = interpret_fit_quality(p_value, r2_fit_basis, fit_basis_label)
                xopt_headline, xopt_detail, xopt_low_confidence = assess_xopt_confidence(p_value, r2_raw)
                optimum_headline, optimum_detail, _, no_internal_optimum_box = assess_internal_optimum(max_concentration, concentrations, p_value, r2_raw)
                xopt_legend_prefix = "X opt (low confidence est.)" if xopt_low_confidence else "X opt"

                if show_regression_curve:
                    ax.plot(x_plot_fit, y_fit, color=line_color, label="Regression curve", linewidth=2, zorder=5)
                if show_regression_curve and show_xopt_marker:
                    ax.axvline(x=x_plot_max, linestyle="--", color="orange",
                               label=f"{xopt_legend_prefix}: {max_concentration:.1f} {x_label}", zorder=4)
                    ax.scatter(x_plot_max, max_height, color="orange", zorder=6)
                if x_display_mode.startswith("Categorical"):
                    x_margin = 0.5
                else:
                    x_range = float(np.ptp(concentrations))
                    x_margin = max(0.05 * x_range, 0.75 * bar_width if chart_type == "Bar" else 0.0, 1.0)
                ax.set_xlim(float(np.min(x_plot_means) - x_margin), float(np.max(x_plot_means) + x_margin))

                upper = [mean_heights + displayed_error_values, y_fit]
                lower = [mean_heights - displayed_error_values, y_fit]
                if show_raw_points:
                    upper.append(y_raw); lower.append(y_raw)
                y_upper = float(np.nanmax(np.concatenate(upper)))
                y_lower = float(np.nanmin(np.concatenate(lower)))
                y_range = y_upper - y_lower
                ax.set_ylim(y_lower - (0.08 * y_range if y_range > 0 else 1), y_upper + (0.16 * y_range if y_range > 0 else 1))

                if show_regression_curve and show_xopt_marker:
                    add_confined_annotation(ax, x_plot_max, max_height,
                                             f"{xopt_legend_prefix}: {max_concentration:.1f} {x_label}", font_size_tick, color="orange")
                if show_best_observed_marker:
                    x_best = float(display_mapper(np.array([max_data_concentration]))[0])
                    ax.axvline(x=x_best, linestyle=":", color="green",
                               label=f"Best observed concentration: {max_data_concentration:.1f} {x_label}", zorder=4)
                    ax.scatter(x_best, max_data_height, color="green", zorder=6)
                    add_confined_annotation(ax, x_best, max_data_height,
                                             f"Best observed concentration: {max_data_concentration:.1f} {x_label}", font_size_tick, color="green")

                stats_text = (
                    f"Fit basis: {fit_basis_label} ({weighting_description})\n"
                    f"R² (fit basis): {r2_fit_basis:.4f}\nR² (means): {r2_means:.4f}\nR² (raw): {r2_raw:.4f}\n"
                    f"p-value: {p_value:.4g}\n{xopt_legend_prefix}: {max_concentration:.2f} {x_label}\n{equation}"
                )
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=font_size_stats_box,
                        va="top", ha="left", bbox=dict(boxstyle="round", facecolor="white", alpha=0.88))
                ax.set_xlabel(x_label, fontsize=font_size_axis_titles)
                ax.set_ylabel(y_label, fontsize=font_size_axis_titles)
                ax.set_title(title, fontsize=font_size_title)
                ax.tick_params(axis="both", labelsize=font_size_tick)
                ax.set_xticks(x_plot_means)
                ax.set_xticklabels([f"{c:g}" for c in concentrations])
                legend = ax.legend(loc="upper right", fontsize=font_size_legend, frameon=True)
                if show_regression_curve and no_internal_optimum_box:
                    add_notice_below_legend(
                        ax, fig, legend,
                        "No reliable internal optimum detected within tested range\nHigh variability among replicates relative to the fitted trend",
                        font_size_stats_box, color="crimson"
                    )
                ax.grid(True, alpha=0.35, zorder=1)
                fig.tight_layout()

                output_stem = safe_output_stem(sheet_name)
                img_buffer = io.BytesIO()
                kwargs = dict(format=save_format, dpi=300, bbox_inches="tight")
                if save_format == "png":
                    kwargs["transparent"] = True
                fig.savefig(img_buffer, **kwargs)
                img_buffer.seek(0)
                st.pyplot(fig, clear_figure=False)
                _, download_col = st.columns([5, 1])
                with download_col:
                    st.download_button(f"Download plot ({save_format.upper()})", data=img_buffer,
                                       file_name=f"{output_stem}.{save_format}",
                                       mime=f"image/{'jpeg' if save_format == 'jpg' else 'png'}")

                st.subheader("Results")
                c1, c2, c3 = st.columns([1, 1.2, 1.1])
                with c1:
                    with st.container(border=True):
                        st.markdown("**Results**")
                        st.write(f"**Fit basis:** {fit_basis_label} ({weighting_description})")
                        st.write(f"**Displayed error bars:** {display_error_type}")
                        st.write(f"**Weights for mean fit:** {effective_weight_basis}")
                        st.write(f"**Equation:** {equation}")
                        st.write(f"**R² (fit basis):** {r2_fit_basis:.6f}")
                        st.write(f"**R² (means):** {r2_means:.6f}")
                        st.write(f"**R² (raw):** {r2_raw:.6f}")
                        st.write(f"**p-value:** {p_value:.6g}")
                        st.write(f"**F statistic:** {f_stat:.6g}" if np.isfinite(f_stat) else "**F statistic:** not available")
                        st.write(f"**{xopt_headline}:** {max_concentration:.3f} {x_label}")
                        st.write(f"**Best observed concentration:** {max_data_concentration:.3f} {x_label}")
                        st.markdown("**Automatic interpretation**")
                        st.write(f"**Summary:** {fit_headline}")
                        st.write(fit_detail)
                        st.write(f"**How to read p-value:** {fit_p_explanation}")
                        st.write(f"**How to read R²:** {fit_r2_explanation}")
                        st.write(f"**How to read X opt:** {xopt_detail}")
                        st.write(f"**Internal optimum check:** {optimum_detail}")
                with c2:
                    with st.container(border=True):
                        st.markdown("**Definitions**")
                        st.write("- **X opt** = concentration of the maximum predicted by the fitted regression curve within the tested X range.")
                        st.write("- **Best observed concentration** = tested concentration with the highest observed group mean.")
                        st.write("- **R² (fit basis)** = fit quality on the data used to estimate the model.")
                        st.write("- **R² (means)** = how well the curve follows concentration means.")
                        st.write("- **R² (raw)** = how well the same curve explains individual replicates.")
                        st.write("- **SD** represents replicate dispersion; **SEM** represents precision of the mean.")
                        st.write("- When fitting means with weights, SEM is usually more appropriate than SD.")
                with c3:
                    with st.container(border=True):
                        st.markdown("**Interpretation help**")
                        st.write("Use ANOVA/post hoc for which tested dose performs best statistically. Use X opt as an interpolated estimate only when the fitted relationship is adequately supported.")
                        st.write(f"- **{xopt_headline}**: {xopt_detail}")
                        st.write(f"- **{optimum_headline}**: {optimum_detail}")
                        st.write("- A high R² (means) with a lower R² (raw) means the average trend is clearer than the replicate-level relationship.")
            except Exception as e:
                st.error(f"Error while loading or analyzing the file: {e}")
        else:
            st.info("Upload an Excel file to load the first sheet automatically and display the plot.")


# -----------------------------
# Parameter-vs-parameter analysis
# -----------------------------
else:
    with right_col:
        if uploaded_file and sheet_name and parameter_df is not None:
            try:
                x_all, y_all, paired_mask = paired_xy(parameter_df, x_parameter, y_parameter)
                if x_all.size < 3:
                    st.error("At least 3 rows with paired numeric X and Y values are required.")
                    st.stop()

                paired_df = parameter_df.loc[paired_mask].copy()
                paired_df["__X__"] = x_all
                paired_df["__Y__"] = y_all

                x_label = x_label_override.strip() if x_label_override.strip() else str(x_parameter)
                y_axis_label = y_label.strip() if y_label.strip() else str(y_parameter)
                fig, ax = plt.subplots(figsize=(11, 6.5))
                result_rows = []
                fit_errors = []

                if group_parameter != "None":
                    group_series = paired_df[group_parameter].astype(str).fillna("Missing")
                    paired_df["__GROUP__"] = group_series
                    groups = list(pd.unique(group_series))
                    group_colors = {}
                    for grp in groups:
                        gd = paired_df[paired_df["__GROUP__"] == grp]
                        sc = ax.scatter(gd["__X__"], gd["__Y__"], s=34, alpha=0.72, label=str(grp), zorder=3)
                        if len(sc.get_facecolors()):
                            group_colors[grp] = sc.get_facecolors()[0]
                else:
                    groups = []
                    ax.scatter(x_all, y_all, s=34, alpha=0.72, label="Paired observations", zorder=3)

                if fit_scope == "All data":
                    func, params, param_se, y_pred = fit_relationship(x_all, y_all, relationship_model)
                    r2 = compute_r2(y_all, y_pred)
                    rmse = compute_rmse(y_all, y_pred)
                    aicc = compute_aicc(y_all, y_pred, len(params))
                    pearson_r, pearson_p, spearman_rho, spearman_p = association_stats(x_all, y_all)
                    equation = format_relationship_equation(relationship_model, params)

                    if show_regression_curve:
                        x_curve = np.linspace(float(np.min(x_all)), float(np.max(x_all)), 600)
                        y_curve = func(x_curve, *params)
                        ax.plot(x_curve, y_curve, color=line_color, linewidth=2.2, label=f"{relationship_model} fit", zorder=5)

                    if show_parameter_stats_box:
                        stats_text = (
                            f"Model: {relationship_model}\n"
                            f"R²: {r2:.4f}\nRMSE: {rmse:.4g}\nAICc: {aicc:.4g}\n"
                            f"Pearson r: {pearson_r:.4f} (p={pearson_p:.4g})\n"
                            f"Spearman ρ: {spearman_rho:.4f} (p={spearman_p:.4g})\n"
                            f"{equation}"
                        )
                        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=font_size_stats_box,
                                va="top", ha="left", bbox=dict(boxstyle="round", facecolor="white", alpha=0.88))

                    result_rows.append({
                        "Fit": "All data", "Model": relationship_model, "n": len(x_all), "R²": r2,
                        "RMSE": rmse, "AICc": aicc, "Pearson r": pearson_r, "Pearson p": pearson_p,
                        "Spearman rho": spearman_rho, "Spearman p": spearman_p, "Equation": equation,
                    })
                    overall_interpretation = interpret_relationship(r2, rmse, aicc, pearson_p, spearman_p, relationship_model)

                else:
                    overall_interpretation = "Separate fits were calculated within each selected group. Compare R² and RMSE within groups; compare AICc only between alternative models fitted to the same group's data."
                    for grp in groups:
                        gd = paired_df[paired_df["__GROUP__"] == grp]
                        gx = gd["__X__"].to_numpy(dtype=float)
                        gy = gd["__Y__"].to_numpy(dtype=float)
                        try:
                            func, params, param_se, y_pred = fit_relationship(gx, gy, relationship_model)
                            r2 = compute_r2(gy, y_pred)
                            rmse = compute_rmse(gy, y_pred)
                            aicc = compute_aicc(gy, y_pred, len(params))
                            pearson_r, pearson_p, spearman_rho, spearman_p = association_stats(gx, gy)
                            equation = format_relationship_equation(relationship_model, params)
                            if show_regression_curve:
                                x_curve = np.linspace(float(np.min(gx)), float(np.max(gx)), 300)
                                y_curve = func(x_curve, *params)
                                curve_color = group_colors.get(grp, None)
                                ax.plot(x_curve, y_curve, linewidth=2, color=curve_color, zorder=5)
                            result_rows.append({
                                "Fit": str(grp), "Model": relationship_model, "n": len(gx), "R²": r2,
                                "RMSE": rmse, "AICc": aicc, "Pearson r": pearson_r, "Pearson p": pearson_p,
                                "Spearman rho": spearman_rho, "Spearman p": spearman_p, "Equation": equation,
                            })
                        except Exception as exc:
                            fit_errors.append(f"{grp}: {exc}")

                ax.set_xlabel(x_label, fontsize=font_size_axis_titles)
                ax.set_ylabel(y_axis_label, fontsize=font_size_axis_titles)
                ax.set_title(title, fontsize=font_size_title)
                ax.tick_params(axis="both", labelsize=font_size_tick)
                ax.legend(loc="best", fontsize=font_size_legend, frameon=True)
                ax.grid(True, alpha=0.35, zorder=1)
                fig.tight_layout()

                output_stem = safe_output_stem(sheet_name)
                img_buffer = io.BytesIO()
                kwargs = dict(format=save_format, dpi=300, bbox_inches="tight")
                if save_format == "png":
                    kwargs["transparent"] = True
                fig.savefig(img_buffer, **kwargs)
                img_buffer.seek(0)
                st.pyplot(fig, clear_figure=False)
                _, download_col = st.columns([5, 1])
                with download_col:
                    st.download_button(f"Download plot ({save_format.upper()})", data=img_buffer,
                                       file_name=f"{output_stem}.{save_format}",
                                       mime=f"image/{'jpeg' if save_format == 'jpg' else 'png'}")

                if fit_errors:
                    st.warning("Some group-specific fits could not be calculated:\n- " + "\n- ".join(fit_errors))

                st.subheader("Results")
                c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
                results_df = pd.DataFrame(result_rows)

                with c1:
                    with st.container(border=True):
                        st.markdown("**Results**")
                        st.write(f"**X parameter:** {x_parameter}")
                        st.write(f"**Y parameter:** {y_parameter}")
                        st.write(f"**Model:** {relationship_model}")
                        st.write(f"**Fit scope:** {fit_scope}")
                        if group_parameter != "None":
                            st.write(f"**Group / color by:** {group_parameter}")
                        if len(results_df) == 1:
                            row = results_df.iloc[0]
                            st.write(f"**n paired observations:** {int(row['n'])}")
                            st.write(f"**R²:** {row['R²']:.6f}")
                            st.write(f"**RMSE:** {row['RMSE']:.6g}")
                            st.write(f"**AICc:** {row['AICc']:.6g}" if np.isfinite(row['AICc']) else "**AICc:** not available")
                            st.write(f"**Pearson r:** {row['Pearson r']:.6f} (p = {row['Pearson p']:.6g})")
                            st.write(f"**Spearman ρ:** {row['Spearman rho']:.6f} (p = {row['Spearman p']:.6g})")
                            st.write(f"**Equation:** {row['Equation']}")
                        else:
                            st.dataframe(results_df, use_container_width=True, hide_index=True)

                with c2:
                    with st.container(border=True):
                        st.markdown("**Definitions**")
                        st.write("- **R²** = fraction of Y variability explained by the fitted model on the paired observations.")
                        st.write("- **RMSE** = typical residual error expressed in the original units of Y; lower is better for the same outcome variable.")
                        st.write("- **AICc** = information criterion corrected for small samples; use it to compare different models fitted to the same paired dataset. Lower AICc is preferred.")
                        st.write("- **Pearson r** tests linear association between X and Y; its p-value is not a general test of nonlinear fit quality.")
                        st.write("- **Spearman ρ** tests monotonic association based on ranks and is less dependent on linearity.")
                        st.write("- A statistically significant Pearson or Spearman association does not prove causation.")
                        st.write("- For nonlinear models, judge adequacy using the curve shape, residual error, R², AICc, sample size, and scientific plausibility together.")

                with c3:
                    with st.container(border=True):
                        st.markdown("**Interpretation help**")
                        st.write(overall_interpretation)
                        st.write("- Compare **AICc only across models fitted to exactly the same rows**. A difference of ~2 or more begins to favor the lower-AICc model; larger differences provide stronger support.")
                        st.write("- Prefer simpler models when fit quality is similar. A higher-order polynomial can increase R² simply by adding flexibility.")
                        st.write("- If the scatter shows distinct groups, inspect both the overall fit and group-specific fits before concluding that one relationship applies to all observations.")

            except Exception as e:
                st.error(f"Error while loading or analyzing the file: {e}")
        else:
            st.info("Upload an Excel file to load the first sheet automatically, then choose the X and Y parameters.")
